"""Measure bulk/overlapped Lada transfers on fixed generated clips, batch 16."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from kukkiri import detection_pipeline as pipeline, detector_backends, mask_review
from kukkiri.device import half_broken
from scripts.benchmark_detection_pipeline_gpu import stable_ids

BATCH = 16
CHUNKS = (16, 64, 128, 256)


class DetectionScan:
    """Benchmark-only scheduling adapter. No model weights or operator changes."""

    def __init__(self, detector, chunk, mode, record):
        self.detector = detector
        self.review_batch_size = chunk
        self.mode = mode
        self.record = record
        self.digest = hashlib.sha256()
        self.upload_stream = torch.cuda.Stream() if mode == 'overlap' else None
        self.download_stream = torch.cuda.Stream() if mode == 'overlap' else None
        self.device_events = {'upload': [], 'predict': [], 'download': []}
        self.origin = self.mark()
        self.origin.synchronize()
        self.upload_bytes = 0
        self.download_bytes = 0
        self.pin_s = 0.
        self.adapter_s = 0.
        self.sync_wait_s = 0.

    def __getattr__(self, name):
        return getattr(self.detector, name)

    @staticmethod
    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def scan_preparer(self, *, fast_input=False):
        prepare = self.detector.scan_preparer(fast_input=fast_input)
        if self.upload_stream is None:
            return prepare

        def prepare_and_upload(frames):
            batch = prepare.prepare(frames)
            assert batch.images is not None, 'Benchmark requires warm uniform input size'
            batch.host_input, batch.device_input, batch.uploaded = self.upload(batch.images)
            return batch

        return SimpleNamespace(prepare=prepare_and_upload, close=prepare.close, workers=prepare.workers)

    def scan_submitter(self, *, remaining_frames):
        if self.mode!='native':
            return None
        submitter=self.detector.scan_submitter(remaining_frames=remaining_frames)
        if submitter is None:
            return None

        def submit(frames,batch_size):
            finish=submitter.submit(frames,batch_size)

            def record():
                output=finish()
                self.record_frames(output)
                return output

            return record

        def close():
            submitter.close()
            wrapper.graph_capture_s=submitter.graph_capture_s
            wrapper.graph_replays=submitter.graph_replays

        wrapper=SimpleNamespace(submit=submit,close=close)
        return wrapper

    def upload(self, images):
        started = perf_counter()
        host = torch.from_numpy(images).pin_memory()
        self.pin_s += perf_counter()-started
        stream = torch.cuda.stream(self.upload_stream) if self.upload_stream is not None else nullcontext()
        with stream:
            first = self.mark()
            data = host.to(self.device, non_blocking=True)
            last = self.mark()
        self.device_events['upload'].append((first, last))
        self.upload_bytes += host.numel()*host.element_size()
        return host, data, last

    def queue_download(self, predictions):
        # Match production's 64 MiB groups and metadata dtype. Buffers stay
        # owned until the marker has completed and CPU has read their contents.
        valid = [p for p in predictions if p.masks is not None]
        if not valid:
            return None, []
        rows = torch.cat([p.boxes.data[:, :6] for p in valid])
        packed = []
        group, size = [], 0
        limit = 64*2**20
        for prediction in valid:
            masks = prediction.masks.data
            count = masks.numel()*masks.element_size()
            if group and (size+count>limit or masks.shape[1:]!=group[0].masks.data.shape[1:]):
                packed.append((group, torch.cat([p.masks.data for p in group])))
                group, size = [], 0
            if count>limit:
                packed.append(([prediction],masks))
            else:
                group.append(prediction)
                size += count
        if group:
            packed.append((group,torch.cat([p.masks.data for p in group])))
        ready = torch.cuda.Event()
        ready.record()
        stream = self.download_stream or torch.cuda.current_stream()
        copies = []
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            first = self.mark()
            for source in [rows]+[data for _,data in packed]:
                target = torch.empty_like(source,device='cpu',pin_memory=True)
                target.copy_(source,non_blocking=True)
                source.record_stream(stream)
                copies.append(target)
                self.download_bytes += source.numel()*source.element_size()
            last = self.mark()
        self.device_events['download'].append((first,last))
        return last, (copies, [group for group,_ in packed])

    def finish_download(self, pending):
        event, scheduled = pending
        if event is None:
            return {}
        started = perf_counter()
        event.synchronize()
        self.sync_wait_s += perf_counter()-started
        copies, groups = scheduled
        rows = copies[0].numpy()
        output, row = {}, 0
        for group, tensor in zip(groups, copies[1:], strict=True):
            masks, offset = tensor.numpy(), 0
            for p in group:
                count = len(p.boxes)
                output[id(p)] = rows[row:row+count],masks[offset:offset+count]
                row += count
                offset += count
        return output

    def adapt(self, frames, predictions, pending):
        downloaded = self.finish_download(pending)
        started = perf_counter()
        output = self.detector.adapt_predictions(frames,predictions,downloaded)
        self.adapter_s += perf_counter()-started
        return output

    def detect_frames(self, frames, batch_size=BATCH):
        if self.mode == 'native':
            output = self.detector.detect_frames(frames,batch_size=BATCH)
        else:
            output = self.detect_chunk(frames)
        self.record_frames(output)
        return output

    def record_frames(self, output):
        if self.record:
            for frame in output:
                self.digest.update(len(frame).to_bytes(4,'little'))
                for d in frame:
                    self.digest.update(np.asarray([*d.box,d.label,*d.mask.shape],np.int32).tobytes())
                    self.digest.update(np.float64(d.score).tobytes())
                    self.digest.update(np.packbits(d.mask).tobytes())

    def detect_chunk(self, frames, queue=None):
        assert frames.images is not None
        if self.upload_stream is not None:
            device,uploaded=frames.device_input,frames.uploaded
        else:
            host,device,uploaded=self.upload(frames.images)
        torch.cuda.current_stream().wait_event(uploaded)
        predictor=self.detector.model.predictor
        drain_at_end=queue is None
        if drain_at_end:
            queue=deque()
        output=[]

        def ready():
            output.extend(self.adapt(*queue.popleft()))

        for start in range(0,len(frames),BATCH):
            batch=frames[start:start+BATCH]
            inputs=device[start:start+len(batch)]

            def preprocess(images):
                assert tuple(map(id,images))==tuple(map(id,batch))
                tensor=inputs.half() if predictor.model.fp16 else inputs.float()
                return tensor/255

            first=self.mark()
            with torch.inference_mode(), patch.object(predictor,'preprocess',preprocess):
                predictions=self.detector.model.predict(batch,conf=self.threshold,imgsz=640,device=self.device,
                    retina_masks=True,half=not half_broken(),classes=list(self.class_map),save=False,
                    show=False,verbose=False,max_det=100)
                last=self.mark()
                pending=self.queue_download(predictions)
            self.device_events['predict'].append((first,last))
            queue.append((batch,predictions,pending))
            if self.download_stream is None or len(queue)>=2:
                ready()
        if drain_at_end:
            while queue:
                ready()
        return output

    def timing(self):
        # Event pairs span CUDA stream time, including host submission gaps
        # between their markers. They are not a measure of kernel occupancy.
        intervals={key:[(self.origin.elapsed_time(a),self.origin.elapsed_time(b)) for a,b in pairs]
                   for key,pairs in self.device_events.items()}

        def overlap(left,right):
            return sum(max(0.,min(b,d)-max(a,c)) for a,b in left for c,d in right)

        return dict(upload_count=len(intervals['upload']),upload_bytes=self.upload_bytes,
                    download_count=len(intervals['download']),download_bytes=self.download_bytes,
                    predict_count=len(intervals['predict']),pin_s=self.pin_s,adapter_s=self.adapter_s,
                    download_wait_s=self.sync_wait_s,predict_stream_ms=sum(b-a for a,b in intervals['predict']),
                    upload_ms=sum(b-a for a,b in intervals['upload']),download_ms=sum(b-a for a,b in intervals['download']),
                    upload_predict_overlap_ms=overlap(intervals['upload'],intervals['predict']),
                    download_predict_overlap_ms=overlap(intervals['download'],intervals['predict']))


def stream_profile_time(profile):
    if profile.cuda:
        torch.cuda.current_stream(profile.device).synchronize()
    return perf_counter()


def measure_prepared_input(detector, source, args):
    """Isolate the detector from decode, journal, and large-chunk fill latency."""
    from kukkiri.detection_scan import FFmpegCapture
    from ultralytics.utils import ops

    info = mask_review.inspect_source(source)
    count = min(384, info['frames'])
    capture = FFmpegCapture(source,info,0,count)
    try:
        frames = []
        for _ in range(count):
            ok,frame = capture.read()
            assert ok
            frames.append(frame)
    finally:
        capture.release()
    preparer = detector.scan_preparer()
    try:
        prepared = preparer.prepare(frames)
    finally:
        preparer.close()
    configs=[('native',BATCH)]+[(mode,chunk) for mode in ('bulk','overlap') for chunk in CHUNKS]
    output=ROOT/'.devdeps/detection-transfers-prepared-gpu.json'
    rows={}
    report=dict(generated_only=True,fixture=source.name,frames=count,batch=BATCH,configs=rows)

    def run(mode,chunk,record):
        scan = DetectionScan(detector,chunk,mode,record)
        chunks = [pipeline.PreparedFrames(frames[first:first+chunk],prepared.images[first:first+chunk])
                  for first in range(0,count,chunk)]

        def upload(batch):
            batch.host_input,batch.device_input,batch.uploaded=scan.upload(batch.images)

        guard = nullcontext() if mode=='native' else patch.object(ops.Profile,'time',stream_profile_time)
        torch.cuda.synchronize()
        start = perf_counter()
        emitted=0
        pending=deque()
        with guard:
            if mode=='overlap': upload(chunks[0])
            for index,batch in enumerate(chunks):
                if mode=='overlap' and index+1<len(chunks): upload(chunks[index+1])
                if mode=='overlap':
                    detections=scan.detect_chunk(batch,pending)
                    scan.record_frames(detections)
                    # The forward and native masks are complete. The pending
                    # download uses its own result tensors, not these inputs.
                    del batch.host_input,batch.device_input,batch.uploaded
                else:
                    detections=scan.detect_frames(batch)
                emitted+=len(detections)
            while pending:
                detections=scan.adapt(*pending.popleft())
                scan.record_frames(detections)
                emitted+=len(detections)
        assert emitted==count
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        return scan.digest.hexdigest(),dict(seconds=elapsed,fps=count/elapsed,transfers=scan.timing())

    reference=None
    for mode,chunk in configs:
        digest,_=run(mode,chunk,True)
        if reference is None: reference=digest
        assert digest==reference,(mode,chunk,'Prepared-input raw detection differs')
        rows[f'{mode}-{chunk}']=dict(raw_sha256=digest,runs=[])
    order=random.Random(59)
    for _ in range(args.repeats):
        for mode,chunk in order.sample(configs,len(configs)):
            _,data=run(mode,chunk,False)
            rows[f'{mode}-{chunk}']['runs'].append(data)
        output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('prepared only',{k:round(statistics.median(r['fps'] for r in v['runs']),1) for k,v in rows.items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--smoke',action='store_true',help='Use 80 frames and two configurations')
    parser.add_argument('--prepared-only',action='store_true',help='Read a generated clip once into RAM to isolate transfers')
    args=parser.parse_args()
    if args.repeats<1 or args.repeats>5:
        parser.error('repeats must be from 1 to 5')
    os.environ.update(KUKKIRI_DETECT_PIPELINE='1',KUKKIRI_DETECT_CPU_WORKERS='2',
                      KUKKIRI_DETECT_NATIVE_DECODE='1',KUKKIRI_DETECT_NVDEC='0',KUKKIRI_DETECT_PREFETCH='1')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output=ROOT/'.devdeps'/('detection-transfers-smoke.json' if args.smoke else 'detection-transfers-gpu.json')
    output.parent.mkdir(exist_ok=True)
    report=dict(generated_only=True,gpu=torch.cuda.get_device_name(),model='lada-v4-fast',batch=BATCH,results={})
    confidence=.05
    detector=detector_backends.create('lada-v4-fast',threshold=confidence,device='cuda')
    from ultralytics.utils import ops
    if args.prepared_only:
        source=ROOT/'test-videos/generated-pipeline-dense-1080p60.mp4'
        mask_review.scan(source,detector,threshold=confidence,decoder='ffmpeg',duration_s=.55)
        measure_prepared_input(detector,source,args)
        return
    fixtures=('dense',) if args.smoke else ('dense','h264')
    for name in fixtures:
        source=ROOT/f'test-videos/generated-pipeline-{name}-1080p60.mp4'
        info=mask_review.inspect_source(source)
        frames=min(info['frames'],80) if args.smoke else info['frames']
        mask_review.scan(source,detector,threshold=confidence,decoder='ffmpeg',duration_s=.55)
        results={}
        report['results'][name]=dict(frames=frames,configs=results)
        all_configs=[('native',BATCH)]+[(mode,chunk) for mode in ('bulk','overlap') for chunk in CHUNKS]
        configs=[('native',BATCH),('bulk',64),('overlap',64)] if args.smoke else all_configs
        reference=None
        raw_reference=None

        def run(mode,chunk,record=False):
            with tempfile.TemporaryDirectory(prefix='generated-transfer-bench-',dir=output.parent) as tmp:
                tmp=Path(tmp)
                scan=DetectionScan(detector,chunk,mode,record)
                profile=nullcontext() if mode=='native' else patch.object(ops.Profile,'time',stream_profile_time)
                torch.cuda.synchronize()
                started=perf_counter()
                with profile,stable_ids():
                    project=mask_review.scan(source,scan,threshold=confidence,decoder='ffmpeg',object_slots=2,
                                             separate_instances=True,duration_s=frames/info['fps'],
                                             checkpoint_dir=tmp/'progress',resume=False)
                mask_review.save(project,tmp/'generated.json')
                torch.cuda.synchronize()
                elapsed=perf_counter()-started
                assert project['scan_status']['complete'] and project['scan_status']['completed_stop']==frames
                assert not scan.last_scan_timing['checkpoint_frames']
                data=dict(seconds=elapsed,fps=frames/elapsed,stages=scan.last_scan_timing,transfers=scan.timing())
                return project,scan.digest.hexdigest(),data

        for mode,chunk in configs:
            result,digest,_=run(mode,chunk,record=True)
            if reference is None:
                reference,raw_reference=result,digest
            assert digest==raw_reference,(name,mode,chunk,'Per-frame detection bytes differ')
            assert result==reference,(name,mode,chunk,'Project differs')
            results[f'{mode}-{chunk}']=dict(raw_sha256=digest,exact_project=True,runs=[])
            print(name,mode,chunk,'exact raw detections and output project',flush=True)
        rounds=1 if args.smoke else args.repeats
        order=random.Random(74)
        for _ in range(rounds):
            for mode,chunk in order.sample(configs,len(configs)):
                result,_,data=run(mode,chunk)
                assert result==reference,(name,mode,chunk,'Timed result differs')
                results[f'{mode}-{chunk}']['runs'].append(data)
                print(name,mode,chunk,round(data['fps'],1),data['transfers']['upload_count'],flush=True)
                output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(name,{k:round(statistics.median(r['fps'] for r in v['runs']),1) for k,v in results.items()},flush=True)


if __name__=='__main__':
    main()
