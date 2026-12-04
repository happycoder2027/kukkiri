# Export coverage and Lada performance

The green editor mask is the saved detection/manual shape. Extra mask expansion is an export setting:
it enlarges the restoration crop margin and the final blend mask without changing saved detections.
The AI receives a rectangular context crop, including pixels beyond the green mask, even at padding 0.

The editor now has **Export mask coverage / 导出蒙版覆盖范围** near the top of its sidebar. Turn on
**Preview export coverage (orange)** or adjust its extra-expansion value. Orange shows the blend alpha
outside the green shapes, including normal feathering and extra expansion. It uses the processing
resolution and configured size cap, effective object ownership and erased-pixel exclusions. The
display image is downsampled; temporal confidence, overlap fade weights and generated colors are not
predicted. Preview updates after a stroke, and coverage is cached between cursor repaints. Save attaches
the masks and returns the chosen expansion setting to the main window.

Named objects are clipped to their visible owned masks, and active motion-key masks carry exact-shape
exclusions. Expansion therefore does not paint outside those outlines or back into erased areas. It can
still enlarge their context crop. To enlarge an exact silhouette, edit the silhouette itself. This behavior
predates the preview; the preview exposes the actual coverage rule.

## Optimizations and measurements

All measurements use generated geometric footage or generated arrays. Personal media is not opened.

- Lada's previous adapter limited batches to 4. CUDA now uses up to 16, with smaller-batch retry after
  memory pressure, without skipping the failed frames. CPU/MPS keep the smaller batch.
- Detection-only scans use CUDA for scene-cut histograms when available, with CPU fallback on memory
  pressure. The original TensorRT detector already used GPU preprocessing.
- Large elliptical mask dilation can dominate blending when source-resolution masks change each frame.
  CUDA now computes the exact same OpenCV ellipse footprint using binary convolution; the existing CPU
  distance-transform feather is retained. Small kernels, large radii and CPU work keep OpenCV; memory
  pressure also falls back to OpenCV. No lower-resolution mask or simpler footprint is substituted.

RTX 5090 measurements:

| Generated workload | Before | After | Ratio |
|---|---:|---:|---:|
| Warmed Lada inference, 96 frames, median of 3 | 349 fps | 658 fps | 1.89× |
| Detection scan with decoding/tracking, 120 frames | 135 fps | 212 fps | 1.57× |
| Blending with changing 900×900 masks and temporal smoothing | 30.2 fps | 49.3 fps | 1.63× |

The last row uses simulated restored tensors, not a neural restoration benchmark. The final blended
frame's SHA-256 matched exactly between implementations. CUDA parity tests additionally compare
empty/full/sparse/holey masks at radii 12, 30 and 64, complete feathered alpha and CPU fallback. Generated
scene transitions have matching CPU/CUDA cut flags. Lada batch-size changes can produce small FP16
differences: the inference comparison retained counts/classes and integer boxes, with minimum mask IoU
0.9999826. It does not establish quality on real footage.

Reproduction scripts: `scripts/benchmark_lada_gpu.py` and `scripts/benchmark_lada_pipeline.py`. They only
read the repository's own `test-videos/generated-detection-stress-1080p60.mp4`; they accept no input-media
path. They require the optional detector runtime, installed presets, and CUDA. Start from the existing
generated test fixture; outputs go under ignored `test-videos/`.

A user's export can spend more time blending than running LTX. A faster detector alone therefore does
not imply the same speedup for the complete export. These changes keep the original restoration model
and temporal blending rules.
