"""Validate real kiyo clip reuse and exact blending replay on generated tensors.

This script accepts model/software paths only. It never opens an input image or
video, and does not write restored media. Reports contain timing and hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch

from kukkiri import geometry, streaming
from kukkiri.render_cache import ClipCache
from kukkiri.restorer import VideoRestorer
from kukkiri.tracker import Track
from kukkiri.weights import default_dir, restorer_weights


class GeneratedFrames:
    fps = 30.
    hw = (160, 256)
    device = "cuda"

    def __init__(self, count):
        rng = np.random.default_rng(8302)
        small = rng.integers(30, 150, (20, 32, 3), dtype=np.uint8)
        texture = cv2.resize(small, (256, 160), interpolation=cv2.INTER_LINEAR)
        self.values = [torch.from_numpy(np.roll(texture, fi % 5, axis=1).copy()).cuda()
                       for fi in range(count)]

    def __getitem__(self, frame):
        return self.values[frame]

    def __len__(self):
        return len(self.values)

    def release(self, frame):
        pass


class CountingRestorer(VideoRestorer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_calls = 0

    def restore_canvases(self, clips):
        self.model_calls += len(clips)
        return super().restore_canvases(clips)


def run(model, count, cache, namespace, *, edited=False):
    frames = GeneratedFrames(count)
    tr = Track(0)
    for fi in range(count):
        tr.boxes[fi] = (56, 40, 168, 124)
        mask = np.zeros(frames.hw, bool)
        mask[40:124, 56:168] = True
        if edited and fi == min(12, count - 1):
            mask[65:88, 90:120] = False
            erased = np.zeros_like(mask)
            erased[65:88, 90:120] = True
            tr.erase_masks[fi] = erased
        tr.masks[fi] = mask
    spans = geometry.clip_spans(0, count - 1)
    source = streaming.JobSource(count)
    for span, weights in zip(spans, geometry.clip_weights(spans)):
        source.put((span[-1], tr, span, weights))
    source.close(count)
    output = []
    before_calls = model.model_calls
    before_stats = dict(cache.stats) if cache is not None else {}
    torch.cuda.synchronize()
    started = time.perf_counter()
    touched = streaming.restore_stream(source, frames, model,
        lambda fi, frame: output.append(frame.cpu().numpy().copy()), min_ahead=1,
        temporal_smoothing=.6, clip_cache=cache, cache_namespace=namespace)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    assert touched == set(range(count)) and len(output) == count
    digest = hashlib.sha256()
    for frame in output:
        digest.update(frame.tobytes())
    stats = {key: value - before_stats.get(key, 0) for key, value in cache.stats.items()
             if isinstance(value, (int, float))} if cache is not None else {}
    return {"seconds": elapsed, "fps": count / elapsed, "frames": count,
            "model_clips_executed": model.model_calls - before_calls,
            "cache": stats, "all_frames_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None, help="installed kiyo model directory")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--torch", action="store_true", help="use PyTorch instead of cached TensorRT steps")
    parser.add_argument("--output", type=Path, default=Path("test-videos/generated-render-cache-benchmark/report.json"))
    args = parser.parse_args()
    if args.frames < 2 or args.frames > 200:
        parser.error("--frames must be between 2 and 200")
    if not torch.cuda.is_available():
        parser.error("this real-model benchmark needs CUDA")
    os.environ["KUKKIRI_PRIMARY_BATCH"] = "1"
    os.environ["KUKKIRI_DEVICE"] = "cuda"
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    weights_dir = args.weights or default_dir()
    checkpoint = restorer_weights(weights_dir)
    if not checkpoint.is_file():
        parser.error("restoration weights are not installed; use --weights with an existing model directory")
    checksum = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b""):
            checksum.update(chunk)
    namespace = {"benchmark": "generated-render-cache-v1", "weights_sha256": checksum.hexdigest(),
                 "backend": "torch" if args.torch else "trt_steps", "fp16": True, "batch": 1}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache_root = args.output.parent / "cache"
    cache = ClipCache(cache_root, max_bytes=512 * 2**20)
    cache.clear()
    model = CountingRestorer(checkpoint, device="cuda", fp16=True, cuda_graph=False,
                            trt_steps=not args.torch, engine_dir=weights_dir)
    preparing = time.perf_counter()
    model.warm(streaming.CANVAS_SIZE, batches=[1])
    preparation_s = time.perf_counter() - preparing
    print("warming the generated full pipeline (excluded from measurements)", flush=True)
    warmup = run(model, args.frames, None, namespace)
    records = {}
    for label, active_cache, edited in (("uncached", None, False), ("cold", cache, False),
                                        ("warm", cache, False), ("edited_warm", cache, True),
                                        ("edited_uncached", None, True)):
        if label == "warm":
            active_cache = cache = ClipCache(cache_root, max_bytes=512 * 2**20)
        print("starting", label, flush=True)
        records[label] = run(model, args.frames, active_cache, namespace, edited=edited)
        print(label, json.dumps(records[label]), flush=True)
    assert records["warm"]["model_clips_executed"] == records["edited_warm"]["model_clips_executed"] == 0
    assert records["cold"]["all_frames_sha256"] == records["warm"]["all_frames_sha256"] == records["uncached"]["all_frames_sha256"]
    assert records["edited_warm"]["all_frames_sha256"] == records["edited_uncached"]["all_frames_sha256"]
    assert records["edited_warm"]["all_frames_sha256"] != records["warm"]["all_frames_sha256"]
    report = {"generated_tensors_only": True, "real_neural_restoration": True,
              "gpu": torch.cuda.get_device_name(), "weights_sha256": checksum.hexdigest(),
              "preparation_s": preparation_s, "excluded_pipeline_warmup_s": warmup["seconds"], "records": records,
              "identical_cold_warm_frames": True, "identical_edited_replay_frames": True}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("validated cold/warm and edited replay equivalence", flush=True)


if __name__ == "__main__":
    main()
