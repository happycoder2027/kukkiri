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

## 对象区间强制放大

蒙版编辑器 → **渲染 → 对象区间强制放大**：

1. 选择一个命名对象；普通检测区域需先关联到对象。
2. 拖动播放滑块，分别点 **将当前帧设为起点 / 终点**，或输入源视频帧号。包含两端，独立于对象可见区间及检查片段范围。
3. 选择期望额外倍数 2×、3× 或 4×，点 **应用到所选对象**，保存蒙版，再重新渲染。
4. 已设置区间显示在列表中；选择后可移除，支持撤销及保存后重新打开。重叠设置会覆盖相交部分，其他区间保留。

此设置绕过自动小目标尺寸门槛；主窗口自动增强关闭时仍然有效。
保留当前修复模型，包括 LTX。使用更紧的局部背景裁剪，在同一模型画布中给对象更多像素，
不会先放大整段视频，也不会改变对象分配或隐藏帧。完整对象和必要背景必须保留，因此实际
额外倍数可能小于期望；满画幅对象可能完全没有可缩紧的空间。查看覆盖范围里的预计倍数，
悬停可见期望倍数、实际输入尺寸及限制原因。这不是保证恢复出原始纹理。

只有配置改变处会拆分 AI 片段，区间两侧仍保留同一个对象和时间平滑身份。
由于模型使用多帧片段，片段边界及邻近片段的缓存也可能需要重算，不能承诺只重算填写的帧。

## Many inactive objects: ownership overhead

Reviewed-mask exports and rendered-preview sidecars both resolve visible object ownership.
Previously every object allocated and scanned full mask grids on every frame, even outside
its source-frame range. The resolver now allocates buffers only for contributing parts.
Animation precedence is resolved before hidden parts are skipped, retaining occlusion,
layer order, identities and exact masks. An object-count cap is not required for this optimization.

A generated 1920×1080 metadata project with 217 identities and one visible object measured
283.392 ms/frame before and 2.859 ms/frame after (120 iterations, one CPU thread), with
identical object metadata, boxes and ownership pixels. This is a 99.12× improvement for this
step, not for neural inference or complete export. No personal media or GPU was used.
Reproduce with `python scripts/benchmark_object_ownership.py` in the local runtime.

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
