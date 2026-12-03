"""Generate an entirely synthetic mask-tracking demo and measure its accuracy.

Run with the local runtime. No user media or model weights are read.
The adjacent sidecar starts with four manual correction anchors; the tracked
project is saved separately so the editor can exercise propagation itself.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri import mask_review as masks
from kukkiri.mask_propagation import propagate


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "generated-propagation-demo.mp4"
    rng = np.random.default_rng(9375)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 192))
    if not writer.isOpened():
        raise RuntimeError("Could not create generated video")
    truth, bases = {}, {}
    for shot in range(2):
        background = rng.integers(20 + 80*shot, 50 + 80*shot, (192, 320, 3), dtype=np.uint8)
        tiles = cv2.resize(rng.integers(40, 245, (10, 12, 3), dtype=np.uint8), (72, 60), interpolation=cv2.INTER_NEAREST)
        background[60:120, 80:152] = tiles
        mosaic, patch = np.zeros((192, 320), np.uint8), np.zeros((192, 320), np.uint8)
        mosaic[60:120, 80:152], patch[80:100, 110:130] = 1, 1
        for local in range(48):
            fi = shot*48 + local
            transform = cv2.getRotationMatrix2D((116, 90), local * (.6 if shot == 0 else -.5), 1 + local*.002)
            transform[:, 2] += (local * .8, local * .25)
            frame = cv2.warpAffine(background, transform, (320, 192), borderMode=cv2.BORDER_REFLECT)
            target = cv2.warpAffine(patch, transform, (320, 192), flags=cv2.INTER_NEAREST).astype(bool)
            full = cv2.warpAffine(mosaic, transform, (320, 192), flags=cv2.INTER_NEAREST).astype(bool)
            writer.write(frame)
            truth[fi], bases[fi] = target, full & ~target
    writer.release()
    project = masks.inspect_source(path)
    project["cuts"] = [48]
    samples = {}
    for fi, base in bases.items():
        x0, y0, x1, y1 = masks.mask_bounds(base)
        samples[str(fi)] = {"box": [x0/320, y0/192, x1/320, y1/192], "mask": masks.pack_mask(base), "score": .8}
    region = {"id": "generated-region", "label": "mosaic", "enabled": True, "start": 0, "end": 95,
              "samples": samples, "keyframes": []}
    project["regions"] = [region]
    project["original_masks"] = masks.original_snapshot(project)
    for anchor in (8, 40, 56, 88):
        masks.set_brush(region, anchor, truth[anchor], np.zeros((192, 320), bool))
    sidecar = path.with_suffix(".kukkiri-masks.json")
    masks.save(project, sidecar)
    return path, project, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "test-videos" / "generated-propagation")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    path, project, truth = generate(args.output_dir)
    started = time.perf_counter()
    region, report = propagate(path, project, "generated-region", 0, 96)
    elapsed = time.perf_counter() - started
    scores = []
    for frame, edit in region["brushes"].items():
        if not edit.get("propagated"):
            continue
        predicted = masks.unpack_mask(edit["add"])
        expected = truth[int(frame)]
        scores.append(float((predicted & expected).sum() / max(1, (predicted | expected).sum())))
    tracked = dict(project, regions=[region])
    masks.save(tracked, args.output_dir / "generated-propagation-tracked.json")
    report.update(elapsed_s=round(elapsed, 3), generated_frames=96, manual_anchor_count=4,
                  mean_correction_iou=round(float(np.mean(scores)), 4) if scores else 0,
                  min_correction_iou=round(min(scores), 4) if scores else 0,
                  input_project_unchanged=all(not b.get("propagated") for b in project["regions"][0]["brushes"].values()))
    (args.output_dir / "generated-propagation-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["frames"] != 92 or report["mean_correction_iou"] < .85:
        raise SystemExit("Generated tracking validation failed")


if __name__ == "__main__":
    main()
