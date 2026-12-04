"""Bounded CUDA experiments using ONLY the fixed repository-generated clip.

Process-local instrumentation; does not modify production models or checkpoints.
RAM and cached-preprocessing cases are ceilings, not deployable speedup claims.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from kukkiri import detector_backends, mask_review
from scripts.benchmark_detection_prefetch_gpu import Capture, Telemetry, compare


def detect_batched_download(detector, images, batch_size=16, integer_masks=False):
    """Benchmark prototype: identical native masks, two D2H copies per batch.

    Deliberately limited to equally sized generated frames and fixed batches.
    Production needs OOM retry and arbitrary-source handling before adoption.
    """
    from kukkiri.detector import Detection
    with torch.inference_mode():
        predictions = detector.model.predict(images, conf=detector.threshold, imgsz=640,
            device=detector.device, retina_masks=True, half=True,
            classes=list(detector.class_map), save=False, show=False, verbose=False, max_det=100)
    nonempty = [p for p in predictions if p.masks is not None]
    if not nonempty:
        return [[] for _ in images]
    boxes = torch.cat([p.boxes.data[:, :6] for p in nonempty]).cpu().numpy()
    masks = torch.cat([p.masks.data for p in nonempty]).cpu().numpy()
    result = []
    offset = 0
    for image, prediction in zip(images, predictions):
        found = []
        h, w = image.shape[:2]
        count = len(prediction.boxes) if prediction.masks is not None else 0
        for row, mask in zip(boxes[offset:offset+count], masks[offset:offset+count]):
            x0, y0, x1, y1, score, cid = row
            label = detector.class_map.get(int(cid))
            if label is None or score < detector.threshold:
                continue
            bounds = (max(0, min(w-1, int(x0))), max(0, min(h-1, int(y0))),
                      min(w, max(1, int(np.ceil(x1)))), min(h, max(1, int(np.ceil(y1)))))
            if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                continue
            assert mask.shape == (h, w) and max(h, w) <= 4096
            mask = mask > 0 if integer_masks else mask > .5
            if mask.any():
                found.append(Detection(bounds, float(score), label, mask))
        offset += count
        result.append(found)
    return result


def records(detections):
    return [[dict(label=d.label, box=d.box, mask=np.packbits(d.mask), shape=d.mask.shape)
             for d in frame] for frame in detections]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=240)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--prototypes-only', action='store_true',
                        help='Append bounded prototype measurements, skipping repeated full scans')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'docs/benchmarks/2026-12-04-detection-stages-gpu.json')
    args = parser.parse_args()
    if not 64 <= args.frames <= 240 or not 1 <= args.repeats <= 5:
        parser.error('Use 64–240 generated frames and 1–5 repeats')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA hardware is required')
    source = ROOT/'test-videos/generated-detection-stress-1080p60.mp4'
    frames = []
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(source))
    try:
        for _ in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Generated fixture ended early')
            frames.append(frame)
    finally:
        cap.release()
    decode_s = time.perf_counter()-started
    detector = detector_backends.create('lada-v4-fast', threshold=.05, device='cuda')
    detector_backends.configure_review_batch(detector, 16)
    detector.detect_frames(frames[:16])  # Initialize/warm predictor outside measurement.
    predictor = detector.model.predictor
    from ultralytics.utils import ops
    original_time = ops.Profile.time
    original_preprocess = predictor.preprocess
    original_transform = predictor.pre_transform
    original_predict = detector.model.predict
    original_construct = predictor.construct_results
    state = dict(letterbox_s=0., predict_s=0., preprocess_s=0., inference_s=0., postprocess_s=0.)
    tensor_cache = {}
    cpu_futures = {}

    def prepare_cpu(images):
        transformed = original_transform(images)
        result = np.stack(transformed)[..., ::-1].transpose((0, 3, 1, 2))
        return np.ascontiguousarray(result)

    def construct_batched(preds, img, orig_imgs, protos):
        from ultralytics.engine.results import Results
        shape = orig_imgs[0].shape[:2]
        assert all(image.shape[:2] == shape for image in orig_imgs)
        lows, bounds, counts = [], [], []
        for pred, proto in zip(preds, protos):
            counts.append(len(pred))
            if len(pred):
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], shape)
                c, mh, mw = proto.shape
                lows.append((pred[:, 6:] @ proto.float().view(c, -1)).view(-1, mh, mw))
                bounds.append(pred[:, :4])
        if not lows:
            return original_construct(preds, img, orig_imgs, protos)
        masks = ops.scale_masks(torch.cat(lows)[None], shape)[0]
        masks = ops.crop_mask(masks, torch.cat(bounds)).gt_(0.).byte()
        # One small validity transfer instead of scalar CUDA decisions per image.
        valid = (masks.amax((-2, -1)) > 0).cpu().tolist()
        offset = 0
        results = []
        for pred, image, path, count in zip(preds, orig_imgs, predictor.batch[0], counts):
            selected = masks[offset:offset+count] if count else None
            keep = valid[offset:offset+count]
            if count and not all(keep):
                keep_tensor = torch.tensor(keep, device=pred.device, dtype=torch.bool)
                pred, selected = pred[keep_tensor], selected[keep_tensor]
            results.append(Results(image, path=path, names=predictor.model.names, boxes=pred[:, :6], masks=selected))
            offset += count
        return results

    def transform(images):
        begin = time.perf_counter()
        result = original_transform(images)
        state['letterbox_s'] += time.perf_counter()-begin
        return result

    def preprocess(images):
        key = tuple(id(frame) for frame in images)
        if state.get('cached_preprocess'):
            return tensor_cache[key]
        if state.get('threaded_preprocess'):
            prepared = cpu_futures[key].result()
            tensor = torch.from_numpy(prepared).to(predictor.device)
            return (tensor.half() if predictor.model.fp16 else tensor.float())/255
        result = original_preprocess(images)
        if state.get('build_cache'):
            tensor_cache[key] = result
        return result

    def predict(*a, **kw):
        begin = time.perf_counter()
        result = original_predict(*a, **kw)
        state['predict_s'] += time.perf_counter()-begin
        if not state.get('no_sync'):
            for item in result:
                for stage, value in item.speed.items():
                    state[stage+'_s'] += value/1000
        return result

    predictor.pre_transform = transform
    predictor.preprocess = preprocess
    detector.model.predict = predict
    rows = []
    report = dict(generated_only=True, gpu=torch.cuda.get_device_name(), batch=16,
                  frames=len(frames), source=source.name, decode_once_s=decode_s,
                  ram_frames_bytes=sum(frame.nbytes for frame in frames), results=rows,
                  note='Medians of warmed runs. No production code changed. Cached GPU preprocessing is an upper-bound experiment. Native timings require normal synchronized Profile; disabled in no_sync cases.')
    if args.prototypes_only and args.output.exists():
        previous = json.loads(args.output.read_text(encoding='utf-8'))
        rows.extend(r for r in previous['results'] if 'prototype' not in r['mode'])

    def save(row):
        rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(row), flush=True)

    try:
        # This whole-scan control includes scene cuts, tracking and mask packing.
        from kukkiri import detection_scan, detection_checkpoint
        original_capture = detection_scan.FFmpegCapture
        original_journal = detection_checkpoint.Journal

        class RamCapture:
            def __init__(self, source, project, first, stop):
                self.position = first
                self.stop = stop
            def set(self, prop, value):
                self.position = int(value)
            def read(self):
                if self.position >= self.stop:
                    return False, None
                frame = frames[self.position]
                self.position += 1
                return True, frame
            def release(self):
                pass

        class RamJournal(original_journal):
            def __init__(self, *a, **kw):
                import sqlite3
                super().__init__(*a, **kw)
                memory = sqlite3.connect(':memory:')
                self.connection.backup(memory)
                self.connection.close()
                self.connection = memory

        controls = () if args.prototypes_only else ('opencv', 'ffmpeg', 'decoded_ram', 'decoded_ram_disk_journal', 'decoded_ram_memory_journal')
        for control in controls:
            decoder = 'opencv' if control == 'opencv' else 'ffmpeg'
            detection_scan.FFmpegCapture = RamCapture if 'ram' in control else original_capture
            detection_checkpoint.Journal = RamJournal if 'memory_journal' in control else original_journal
            state.update(letterbox_s=0., predict_s=0., preprocess_s=0., inference_s=0., postprocess_s=0.)
            scan_runs = []
            capture = Capture(detector)
            with tempfile.TemporaryDirectory(prefix='generated-stage-journal-', dir=ROOT/'.devdeps') as folder:
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    project = mask_review.scan(source, capture, threshold=.05, duration_s=len(frames)/60,
                                               separate_instances=True, decoder=decoder, resume=False,
                                               checkpoint_dir=Path(folder) if 'journal' in control else None)
                    torch.cuda.synchronize()
                    assert project['scan_status']['complete']
                    scan_runs.append(dict(seconds=time.perf_counter()-begin, timing=capture.last_scan_timing))
            median = sorted(scan_runs, key=lambda r:r['seconds'])[len(scan_runs)//2]
            save(dict(dataset='generated_sparse', mode='full_scan_'+control, seconds=median['seconds'],
                      fps=len(frames)/median['seconds'], runs=scan_runs))
        detection_scan.FFmpegCapture = original_capture
        detection_checkpoint.Journal = original_journal

        positive = []
        for first in range(0, len(frames), 16):
            detections = detector.detect_frames(frames[first:first+16])
            positive.extend(frame for frame, found in zip(frames[first:first+16], detections) if found)
        if not positive:
            raise RuntimeError('Generated fixture needs at least one positive frame')
        report['positive_source_frames'] = len(positive)
        dense = [positive[i % len(positive)] for i in range(len(frames))]
        for name, images in (('generated_sparse', frames), ('generated_dense', dense)):
            batches = [images[first:first+16] for first in range(0, len(images), 16)]
            reference = None
            tensor_cache.clear()
            modes = ('prototype_reference', 'prototype_integer_masks', 'prototype_batched_native',
                     'prototype_cached_preprocess_batched_native', 'prototype_threaded_preprocess_batched_native') if args.prototypes_only else (
                         'ram_default', 'ram_no_profile_sync', 'ram_batched_download',
                         'ram_cached_preprocess_no_profile_sync', 'ram_cached_preprocess_batched_download')
            for mode in modes:
                no_sync = mode != 'ram_default'
                ops.Profile.time = (lambda self: time.perf_counter()) if no_sync else original_time
                state.update(letterbox_s=0., predict_s=0., preprocess_s=0., inference_s=0., postprocess_s=0.,
                             no_sync=no_sync, cached_preprocess=False, build_cache=True, threaded_preprocess=False)
                predictor.construct_results = construct_batched if 'batched_native' in mode else original_construct
                for batch in batches:
                    detector.detect_frames(batch)
                state.update(cached_preprocess='cached_preprocess' in mode, build_cache=False,
                             threaded_preprocess='threaded' in mode)
                run_detect = (lambda batch: detect_batched_download(detector, batch, integer_masks='prototype' in mode)) if (
                    'batched_download' in mode or ('prototype' in mode and 'reference' not in mode)) else detector.detect_frames
                runs = []
                validation = None
                with Telemetry() as telemetry:
                    for repeat in range(args.repeats):
                        for key in ('letterbox_s', 'predict_s', 'preprocess_s', 'inference_s', 'postprocess_s'):
                            state[key] = 0.
                        torch.cuda.synchronize()
                        begin = time.perf_counter()
                        executor = None
                        if state['threaded_preprocess']:
                            from concurrent.futures import ThreadPoolExecutor
                            executor = ThreadPoolExecutor(max_workers=3)
                            cpu_futures.update({tuple(id(f) for f in b):executor.submit(prepare_cpu, b) for b in batches})
                        outputs = []
                        for batch in batches:
                            outputs.extend(run_detect(batch))
                        if executor is not None:
                            executor.shutdown(wait=True)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-begin
                        row = dict(seconds=elapsed, fps=len(images)/elapsed,
                                   predict_s=state['predict_s'], adapter_s=elapsed-state['predict_s'],
                                   letterbox_s=state['letterbox_s'])
                        if not no_sync:
                            row['native_stages_s'] = {k:state[k+'_s'] for k in ('preprocess','inference','postprocess')}
                        runs.append(row)
                        if repeat == 0:
                            packed = records(outputs)
                            if reference is None:
                                reference = packed
                            validation = compare(reference, packed)
                            validation['detections'] = sum(map(len, outputs))
                            assert validation['exact_boxes_and_masks'], validation
                        del outputs
                median = sorted(runs, key=lambda r:r['seconds'])[len(runs)//2]
                save(dict(dataset=name, mode=mode, **median, validation=validation,
                          telemetry=telemetry.report(), runs=runs))
        gc.collect()
    finally:
        ops.Profile.time = original_time
        predictor.pre_transform = original_transform
        predictor.preprocess = original_preprocess
        predictor.construct_results = original_construct
        detector.model.predict = original_predict
        detection_scan.FFmpegCapture = original_capture
        detection_checkpoint.Journal = original_journal
    print(f'Saved generated-only CUDA stage measurements: {args.output}', flush=True)


if __name__ == '__main__':
    main()
