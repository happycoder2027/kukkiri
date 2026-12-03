# Temporal smoothing for restoration

The existing LTX path supplies prior restored frames as clip conditioning and combines overlapping
outputs, but it has no adjustable frame-to-frame output history weight. The new optional postprocessor
adds this control after clip accumulation and local color matching, before the final mask composite.
It applies to cropped, staged-LTX replay and whole-picture restoration.

In Advanced, **Temporal smoothing / 时序平滑** ranges from Off to 90%, in 5-point increments. Start at
40%; use a lower value if details become soft, or try 60% for stronger flicker reduction. The value is
remembered. CLI: `--temporal-smoothing 0.4`. This changes restoration output and requires re-exporting;
existing reviewed mask projects can be reused without rescanning detection.

For each region, the new output combines the current restoration with a warped version of the previous
stabilized restoration. The configured weight is a maximum: forward/backward motion consistency, source
appearance agreement, current mask coverage and previous mask coverage reduce it where history is
unreliable. Thus 60% means up to 60% history, rather than mixing 60% everywhere. The original pixelated
source is used for motion guidance, not as the texture being averaged into the restoration.

Motion is estimated with bidirectional OpenCV DIS (fast preset) on a source guide capped at a 640-pixel
long edge. Guidance is captured before any regions are composited. Torch grid sampling maps history in
original-video coordinates, accounting for moving or resized crop rectangles. Alpha masks prevent old
pixels from being carried into erased or newly exposed areas. History is keyed by track and requires
consecutive frames; it resets at track changes, gaps, size changes and detected scene changes. Whole-
picture mode uses the same postprocessor with a full-frame mask. Split workers reset history between
parts. With smoothing off, no postprocessor is created and the original output path is used.

History retains one previous crop and its alpha per active region, with a 128 MiB aggregate limit,
plus motion/sampling working buffers. Completed tracks release history. If a region exceeds the history
budget, its current output is used. If optional processing runs out of GPU memory or optical flow fails,
the postprocessor logs the failure, releases its history and disables smoothing for the remainder of
the pass, allowing restoration to continue. Smoothing-off split-job identities remain compatible with
jobs created before this feature; an enabled weight is included in the resume identity.

This is output stabilization, not a retrained model or a new LTX conditioning strength. It can reduce
short-term texture variation but cannot recover true hidden texture or guarantee stable hallucinated
geometry. Repeated resampling and high history weights may soften detail. In textureless regions,
occlusion or rapid motion, flow can be wrong even when confidence checks accept it. Compare a short
export at 0%, 40% and 60% before selecting a stronger setting.

## Generated validation

All test frames and videos are generated geometric data. No personal media was opened or processed.
Unit tests cover exact off behavior, recurrent weighting, actual motion alignment, cuts, gaps, track
changes, mask changes, erasures, local disappearance, history limits and safe fallback after optional
processing errors. Integration tests exercise the masked crop/blend path, whole-picture output and
actual encoding/remuxing with a deterministic stand-in restorer. CUDA/CPU agreement is checked separately.

`scripts/benchmark_temporal.py --device cuda` generates a 72-frame, 640×360, 24 fps moving-texture example
with deliberately simulated +/-20-level restoration flicker, writes source/raw/smoothed MP4s and measures
error against its known clean texture before video encoding. The model is not run in this benchmark.
At weight 0.6, the tested fast-flow implementation reduced mean error from 20 to about 6.26 levels
(about 69%) and added about 14.5 ms per frame on the RTX 5090 machine with one OpenCV CPU thread. These
results describe this synthetic example; real restoration quality and overhead depend on resolution,
motion, mask size, device and content. Final numeric measurements are saved in the benchmark JSON.

Validation: **467 tests passed, 8 skipped** in the CPU regression run. The skipped CUDA agreement test
was run separately on the RTX 5090 and passed. Other skips require unavailable platform/multi-GPU
arrangements or opt-in tests from unrelated features.

```powershell
.\.local-runtime\python.exe scripts/benchmark_temporal.py --device cuda
```

Generated artifacts are under `test-videos/generated-temporal/`; the script accepts an output directory
but no input-media path. Cropped GUI/CLI restoration writes the enabled postprocessor's numeric counters
inside the `temporal` object in the performance report.
