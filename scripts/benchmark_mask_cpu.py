"""CPU-only timings on generated masks. Takes no media paths or model weights."""
from __future__ import annotations

import argparse
import statistics
import time

import cv2
import numpy as np

from kukkiri import mask_review as masks


def coordinate_bounds(mask):
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)) if len(xs) else None


def elapsed_ms(call, iterations):
    call()
    samples = []
    for _ in range(3):
        started = time.perf_counter()
        for _ in range(iterations):
            call()
        samples.append((time.perf_counter() - started) * 1000 / iterations)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    cv2.setNumThreads(1)
    hw = (1080,1920)
    mask = np.zeros(hw, bool)
    mask[200:850,300:1500] = True
    region = {"start": 0, "end": 0, "keyframes": [], "samples": {}, "brushes": {}}
    masks.set_brush(region, 0, mask, np.zeros_like(mask))
    fast_bounds = masks.mask_bounds
    assert fast_bounds(mask) == coordinate_bounds(mask)
    reference = masks.region_at(region, 0, hw)
    for label, call in (("bounds", lambda: masks.mask_bounds(mask)),
                        ("reviewed frame", lambda: masks.region_at(region, 0, hw))):
        masks.mask_bounds = coordinate_bounds
        old = elapsed_ms(call, args.iterations)
        masks.mask_bounds = fast_bounds
        new = elapsed_ms(call, args.iterations)
        print(f"{label}: coordinate arrays {old:.3f} ms -> bounded scan {new:.3f} ms ({old/new:.2f}x)")
    result = masks.region_at(region, 0, hw)
    assert reference.box == result.box
    np.testing.assert_array_equal(reference.mask, result.mask)
    print("Mask pixels and crop bounds match. These are CPU timings, not end-to-end GPU speedups.")


if __name__ == "__main__":
    main()
