# Alternative detectors and mask-project variants

The original RF-DETR remains available. The optional backends use Lada's mosaic-trained YOLO
segmentation checkpoints, through Ultralytics 8.4.4. They change detection, not the selected kiyo/LTX
restoration model. A better result on a particular clip must be checked by the user; the integration
tests do not establish detection quality on personal footage.

| Backend | Checkpoint download | Initial confidence at normal sensitivity |
|---|---:|---:|
| RF-DETR | existing kukkiri weights | 0.20 below 720 pixels high, otherwise 0.35 |
| Lada v4 Fast | 6.0 MB | 0.15 |
| Lada v4 Accurate | 45.1 MB | 0.15 |
| Lada v3.1 Fast | 6.0 MB | 0.15 |
| Lada v3.1 Accurate | 20.5 MB | 0.15 |
| Custom YOLO segmentation | local `.pt` | 0.15 |

High/low sensitivity scales the initial confidence. The existing custom confidence control overrides
that value: lower thresholds admit more uncertain detections and more false positives. Keep confidence,
gap and review period the same when comparing models. The Fast/Accurate names are upstream labels,
not measurements against RF-DETR on this machine.

## Setup

On this Windows checkout, run `setup-detectors.ps1` after the local runtime has been created by
`run-local.ps1`, then restart the GUI. Optional packages go into `.local-runtime/detector-deps`.
The script pins Ultralytics, its THOP helper and Polars without replacing Torch, CUDA, NumPy or OpenCV.
Normal Python installations can install the `kukkiri[detectors]` extra instead.

Presets download on first use into the model root's `detectors` directory. Downloads have a pinned
Hugging Face revision, file size and SHA-256 check, a per-file lock and atomic promotion after validation.
The downloaded weights are cached and do not download a restoration model. Loading, inference and
scan progress appear in the normal detection log.

Custom models must be YOLO segmentation `.pt` checkpoints trained to detect mosaics. Class names
containing mosaic/censor/pixelation map to mosaic masks. Head/face classes map to excluded face masks;
watermark and uncensored classes are ignored. Generic COCO and detection-only models are rejected.
This adapter does not load RF-DETR, ONNX, TensorRT or arbitrary network architectures as custom YOLOs.
Flat video is supported; VR keeps the original detector.

## Compare without overwriting masks

### 扩展到整段视频，保留已编辑片段

“检测”页按 **检测任务 → 检测参数 → 恢复原检测结果** 排列，只有一个检测执行按钮。
在“检测任务”的 **操作** 选择默认的 **补全未检测帧（保留编辑）**，
**范围** 选择“指定时间段”“当前帧”或“当前检查片段/整个视频”，再点击 **开始补全未检测帧**。
如果当前只打开了剪辑片段，还可以选择 **整个源视频**，无需改变检查或导出裁剪范围。

要重新检测已经编辑过的一段，操作选择 **重新检测（覆盖范围内的编辑）**，
范围选 **指定时间段**，输入开始/结束时间，点 **重新检测并覆盖编辑**。
支持秒、`mm:ss`、`hh:mm:ss`；包含开始时刻，不含结束时刻。
可先把播放滑块移到目标帧，点击 **从当前帧开始 / 到当前帧为止**，后者会包含当前帧。
界面同时显示对应的源帧号和总帧数；原检测结果恢复仍使用自己的独立时间范围，不运行检测器。

此前已检测的区间（包括没有检测到任何对象的帧）不会重新解码或覆盖。
已有对象、手绘、图层、锚点和原始检测基线保留；新增结果仍需保存，合并可撤销。
旧项目如果缺少区间记录，会至少保护已有检测样本、手绘和动画；没有记录的旧空白帧无法可靠推断，可能补检。
保护范围以当前蒙版项目为准；先前片段须保存在这个项目中。

新增连续区间独立建立对象身份，不会猜测它与已编辑对象是同一个。
固定对象数量也作用于每个新增连续区间，之后可由用户确认再关联，避免错误纹理继承。
确实要用新检测器或参数重跑已有帧时，选择“重新检测”操作。当前帧也使用明确的操作选择：
“补全”保留已有结果，“重新检测”替换当前帧，均支持撤销。

### 中断续扫、fps 和预计时间

“检测参数”中默认开启 **从已保存的检测进度继续**。每个成功完成推理的批次都会事务性保存到
`<源视频文件名>.kukkiri-cache/detection-progress-v1/`。包括空白检测结果；仅解码、尚未完成推理
的帧不算完成。取消、关闭或进程异常后，以相同源视频、范围、模型和参数再启动，会先重放
已保存的检测结果重建跟踪与场景状态，然后只对剩余帧运行模型。重放也显示进度，恢复帧不计入新检测 fps。
进度按批次保存，不反复重写整个小时的视频蒙版项目；取消后最后一个尚未提交的批次可能需要重跑。
取消勾选续扫可以清除本次对应的进度，从头检测；源视频、权重、批量或兼容性代码变化使用另一份缓存。
完成后仍需“保存”才能将合并后的蒙版项目附加到任务。旧版已经丢弃、没有缓存的失败检测不能从日志恢复。

检测状态显示百分比、fps、已用时间、预计剩余时间、恢复帧数。100% 后如果仍在生成对象或写文件，
会明确显示“正在整理并保存检测结果”，最终完成消息也保留速度和耗时。

GUI 检测使用严格 FFmpeg 软件读取，准确定位到指定时间，捕获解码诊断；
H.264 缺失参考帧、切片错误等导致读取失败时，会报告源帧位置并保留之前完成的批次，
不把未读区间记成“没有马赛克”。正常文件末尾但元数据帧数偏大仍保留已完成前缀并报告未覆盖尾段。
这不会修复源视频损坏的码流。CLI 可用 `--decoder opencv` 对照；
FFmpeg 的严格错误处理和准确定位规则见 [格式文档](https://ffmpeg.org/ffmpeg-formats.html)及
[定位说明](https://ffmpeg.org/ffmpeg.html#Main-options)。

### 检测批量与流水线

“检测批量上限”提供自动、8、16、32、64。同一个模型批量推理，不拆分时间线给多个
独立检测器，因此跟踪仍按源帧顺序进行。YOLO 可尝试 32/64；显存不足时缩小批量并从
同一批源帧重试，不跳帧。TensorRT 引擎保持其编译时的固定批量，此选项不会重建引擎。
自动值保持原有 YOLO CUDA 16 / CPU 4 和 RF-DETR PyTorch 4 的设置。

一个 CPU 解码线程预取下一批，和当前批的推理、跟踪重叠，最多保留当前和下一批解码帧。
`KUKKIRI_DETECT_PREFETCH=0` 可用于关闭预取进行对照；蒙版、帧号及场景切分规则不变。
常驻检测日志现包含解码、等待解码、场景切分、推理、跟踪/压缩、结果整理及保存耗时。
阶段耗时有重叠，不能直接相加；`decode_wait_s` 是消费者真正等待下一批解码的时间。
显存占用低不代表瓶颈在模型容量，也不保证开多个模型实例更快。

实测（2026-12-04，RTX 5090，Lada v4 Fast）：项目生成的 1920×1080 几何视频，
240 帧，置信度 0.05，每组预热后测三次取中位数，完整运行解码、推理、跟踪、压缩和结果整理。
此表是启用严格读取及逐批进度落盘之前的 OpenCV 路径测量，用于隔离预取和批量的影响；
当前任务的实际速度以界面 fps 为准。

| 模式 | 批量 | 检测速度 | 相对旧串行流程 | Torch 峰值分配显存 |
| --- | ---: | ---: | ---: | ---: |
| 串行解码 | 16 | 234.8 fps | 基准 | 0.250 GiB |
| 解码预取 | 16 | 311.0 fps | +32.5% | 0.250 GiB |
| 解码预取 | 32 | 322.5 fps | +37.4% | 0.447 GiB |
| 解码预取 | 64 | 310.6 fps | +32.3% | 0.840 GiB |

预取将实际等待解码从 414.5 ms 降至 44.8 ms（批量 16），而不是消除了全部解码成本。
四组均读完 240 帧，得到 19 个原始检测；预取前后批量 16 的检测框和蒙版逐像素一致。
批量 32/64 的数量和类别一致，但浮点批量变化带来最多 1 像素的框差异，最低蒙版 IoU
分别为 0.997389 / 0.996753。因此保留自动批量 16，32 作为用户可选的小幅额外提速。

NVML 采样平均 GPU 利用率分别为 18.2%、26.3%、26.0%、24.8%；批量 64 并没有更快。
整卡峰值显存分别为 2.70、2.72、3.19、3.62 GiB，包含桌面及驱动等其他占用。
这些是生成素材的实测，不代表对象很多或不同编码视频会获得同样速度，
也未测量同时运行多个独立模型的吞吐量。
复现脚本：`scripts/benchmark_detection_prefetch_gpu.py`；
完整原始记录：`docs/benchmarks/2026-12-04-detection-prefetch-gpu.json`。

### Compare detector variants

1. Open **Review masks / 检查蒙版** on the short cut you want to compare. Save the existing masks.
2. In **Detection settings / 检测参数**, choose a different **Mosaic detector / 马赛克检测器**.
3. Choose **Redetect — replace edits in range** under **Operation** to replace already detected frames.
   Rerun detection for the review period, inspect, and click **Save**. A backend change selects a new
   filename such as `clip.lada-v4-fast.kukkiri-masks.json`. Existing names get a numeric suffix, so the
   old experiment is preserved. A changed custom checkpoint also creates a new variant.
4. In **Mask project variants / 蒙版方案**, select another saved file to compare or restore with it.
   The filename underneath identifies the active project; its tooltip gives the full path. Unsaved
   changes trigger the usual discard prompt when switching files.
5. For different settings with the same detector, click **Save mask project as… / 蒙版另存为…** before
   redetecting. Use a descriptive name, for example `clip.lada-v4-fast-conf010.kukkiri-masks.json`.
   Save as writes a separate copy and stays in the editor. **Save** closes and attaches it to the queue.

With the Redetect operation, rerunning the same detector replaces the active project's masks and customizations
inside the selected period. Other periods are preserved. A scan with a different backend also preserves
outside-period masks, so use the whole review period when making a full model comparison. Reset uses
each project's own original-detection baseline. Failed or cancelled scans keep the previous file binding.
Switching detectors in the dropdown without redetecting does not change existing mask contents.

Sibling files named `clip.*.kukkiri-masks.json` appear automatically in the picker. **Open mask project**
can attach a file stored elsewhere. The main window remembers the last project attached with **Save**,
per source file, along with the independent cut range. Removing and re-adding the video or restarting
the GUI restores that choice. A missing selected file falls back to the original default sidecar.

Restoration with a saved mask project uses its masks and does not run the selected detector again.
Without a saved project, the main window's detector selection applies to automatic restoration. Alternate
backends bypass the RF-DETR-only initial mosaic gate so the default detector cannot veto their findings.

CLI example:

```powershell
.\run-local.ps1 -Cli detect generated.mp4 -o generated.lada-v4-fast.kukkiri-masks.json --detector lada-v4-fast
.\run-local.ps1 -Cli restore generated.mp4 --mask-project generated.lada-v4-fast.kukkiri-masks.json
```

CLI output paths remain explicit; choose different `-o` filenames to preserve comparisons.

## Validation

CUDA detectors now use batches of up to 16, reducing batch size and retrying the same frames if memory
is tight. CPU/MPS keep batches of 4. Detection-only Lada scans also compute scene-cut histograms on the
GPU when available. Native source-aligned masks, confidence, model resolution and face-class mapping
remain the same. Batch changes can cause small FP16 numerical differences at mask boundaries; on the
generated stress clip, batch 16 retained all detection counts/classes, unchanged integer boxes and
minimum mask IoU 0.9999826 against batch 4.

On the RTX 5090, a generated 120-frame 1080p scan improved from 135 to 212 fps (1.57×); warmed model
inference alone improved from 349 to 658 fps (1.89×). These are synthetic integration measurements,
not representative detection-quality or full-video restoration benchmarks. See
[coverage-and-performance.md](coverage-and-performance.md) for export/blending behavior and measurements.

`scripts/validate_detectors_generated.py` creates its own 72-frame geometric clip, runs all four real
checkpoints, saves four independent projects and reloads/validates each. It takes no input-media argument.
The generated square is not representative training footage: at smoke-test confidence 0.01, all four
produced one excluded head-class track and zero enabled mosaic tracks. This checks model loading,
inference, class mapping and project round trips, not useful detection recall or relative speed. Timings
include the first prediction and are not comparable benchmark results.

An additional actual CLI run scanned exactly the requested 24-frame interval. The adapter retains native
source-aligned segmentation, including holes, limits batch size, honors the existing FP32 override and
finishes NMS for every frame. Ultralytics' default prediction-time NMS deadline can otherwise leave the
tail of a slow batch empty; the offline adapter disables that deadline while retaining its detection cap.
Mocked-model tests also check positive mosaic masks, excluded faces, invalid model rejection, download
verification, variant isolation, failed scans, switching and remembered project selection.

No personal media is used in these tests.

## Long scans ending before the reported frame count

Detection scans retain completed results when the decoder reaches EOF before the container's
reported frame count. This may be a metadata overestimate or early decoder termination; the
warning does not guess which. `scan_status` and `scanned_ranges` record the completed prefix.
The unread tail is explicitly unscanned, not reported as a negative detection. Replacing a
period changes only successfully read frames and preserves any prior masks in the unread tail.
Zero readable frames and inconsistent prediction batch lengths still fail visibly.

The editor shows a bounded plain-text status with detailed errors in the tooltip and logs,
so a long traceback/path cannot expand the window. Older failed scans that discarded all
results did not save a recoverable mask project; those need to be scanned again.

## Sources and optional component notices

- [Lada YOLO11 segmentation wrapper](https://github.com/ladaapp/lada/blob/main/lada/models/yolo/yolo11_segmentation_model.py)
- [Lada model files and model card](https://huggingface.co/ladaapp/lada/tree/main) — AGPL-3.0 model license.
  Preset revision: `bcf461d46d9a98981fc64b815df5178f42215cdf`.
- [Ultralytics prediction API](https://docs.ultralytics.com/modes/predict/) — NumPy BGR input and native masks.
  The optional Ultralytics runtime is AGPL-3.0. These optional components keep their upstream licenses;
  they are downloaded separately, not copied into this repository.
