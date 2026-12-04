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

1. Open **Review masks / 检查蒙版** on the short cut you want to compare. Save the existing masks.
2. In **Detection confidence**, choose a different **Mosaic detector / 马赛克检测器**.
3. Rerun detection for the review period, inspect, and click **Save**. A backend change selects a new
   filename such as `clip.lada-v4-fast.kukkiri-masks.json`. Existing names get a numeric suffix, so the
   old experiment is preserved. A changed custom checkpoint also creates a new variant.
4. In **Mask project variants / 蒙版方案**, select another saved file to compare or restore with it.
   The filename underneath identifies the active project; its tooltip gives the full path. Unsaved
   changes trigger the usual discard prompt when switching files.
5. For different settings with the same detector, click **Save mask project as… / 蒙版另存为…** before
   redetecting. Use a descriptive name, for example `clip.lada-v4-fast-conf010.kukkiri-masks.json`.
   Save as writes a separate copy and stays in the editor. **Save** closes and attaches it to the queue.

Rerunning the same detector intentionally replaces the active project's masks and customizations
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
