# Verified optimization pass — December 3, 2026

Hardware: RTX 5090, approximately 32 GB VRAM, Windows, Python 3.12.10, PyTorch 2.14.0+cu130,
TensorRT 11.3, Triton Windows 3.8, ltx-core/pipelines 1.6.2. Tests used generated SFW geometric
clips and arrays only. No personal input/output media was opened or processed.

## Detection

The A/B ran the same 720 frames (12 seconds, 1920x1080, 60 fps) through the same warmed detector.
The baseline proxy used the old four-frame/default-stream submission pattern. Both arms retained
the new mask-compression cache, making this a conservative batching/preprocessing comparison.

| Metric | Four-frame baseline | Optimized |
|---|---:|---:|
| Complete scan wall time | 5.936 s | 2.295 s |
| TensorRT submissions | 180 | 23 |
| Complete editable projects | Identical | Identical |

Measured complete-scan speedup: **2.59x**. Filling a fixed batch reduces executions by up to 8x;
that must not be advertised as an 8x end-to-end speedup. Input upload moved into the GPU histogram
stage, so individual stage times should not be compared without accounting for that change.

The final long test processed **3,600/3,600 frames** at 1080p60 in 113 batches. Decode, histogram/upload,
inference and tracking counters totalled approximately 11.8 seconds, excluding process/model startup,
validation and project writing. The earlier unexplained user detection failure was **not reproduced**.
CLI tracebacks and independent GUI worker logs now survive window closure for future diagnosis.

## Restoration

The warm-model A/B used the same 240-frame, 4-second 1080p60 clip, saved region mask, original model
weights, two diffusion steps, full frame rate and three LTX crops. Models/engines were warmed once
in the same process. Baseline disabled fused int8 helpers and bypassed the blend cache.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Complete restore/encode/mux | 10.8 s | 6.8 s |
| Restore/encode portion | 10.7 s | 6.6 s |
| LTX wall time | 9.554 s | 5.980 s |
| Blend wall time | 4.024 s | 0.647 s |
| Frames restored | 240 | 240 |

Measured complete warm-job speedup: **1.59x**. Threaded stage counters overlap and are not additive.
First-process model loading still dominates very short jobs: separate cold runs took about 42 seconds
before and 33 seconds after optimization. Neither result establishes real-time operation on arbitrary
videos. Blend-cache gains depend on consecutive masks/crops actually being identical.

Pixel validation decoded only these generated outputs. Both the cold baseline/final pair and the warm
baseline/optimized pair matched exactly over all 240 frames: **zero differing decoded channel values**
out of 1,492,992,000 per comparison.

## Changes

- Fill TensorRT batches; reuse a non-default inference stream and uploaded source pixels.
- Compress new/repaired tracker samples instead of repeatedly compressing unchanged lookback masks.
- Find painted-mask bounds without coordinate arrays; omit empty erase projections.
- Fuse int8 row quantization and rescaling while preserving eager rounding/casts. Automatic eager fallback.
- Cache one blend tensor per track with content-based invalidation and completed-track cleanup.
- Persist detection tracebacks, worker exit/import errors and performance counters.
- Make existing test failure executables/os.nice mocks portable to Windows; allow the deliberately
  nonstandard .mp4.part HLS test URI with recent ffmpeg security options.

## Validation

- Complete CPU/offscreen suite: **394 passed, 7 skipped**, 53.18 seconds.
- Explicit CUDA helper/cache checks: **6 passed**, including four BF16/FP16 exactness cases that are
  skipped in the CPU run. The other three skipped tests require unavailable platform/GPU arrangements.
- Real detector A/B: identical mask projects.
- Real long detector stress test: successful, every frame processed.
- Real LTX restoration/encoder/mux A/B: every reviewed frame restored; decoded outputs identical.
- `git diff --check`: clean.

Installed OpenImageIO emits nanobind shutdown-leak warnings; tests and benchmark processes returned
success. Compiler warnings about bundled libdevice did not affect these integer/multiply/cast kernels;
GPU equality tests and full output comparisons were exact.

Reproduction scripts: `scripts/benchmark_detection_gpu.py`, `scripts/benchmark_restoration_gpu.py`,
`scripts/benchmark_int8.py`, `scripts/benchmark_mask_cpu.py`. Generated clips/results live in ignored
`test-videos/`; full test XML/text live in ignored `.devdeps/`. Selected numeric results are committed
under `docs/benchmarks/`.

Further major gains would require a separate measured pass on persistent model workers, VAE/attention
kernels or model/precision/temporal tradeoffs. These were not enabled without validation; this pass
preserves the tested output and restoration settings.
