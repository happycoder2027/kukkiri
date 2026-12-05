<img src="docs/media/logo.png" width="96" alt="kukkiri logo">

# kukkiri

Restore mosaic-censored video. kukkiri finds the pixelated areas in every frame, follows them through the scene and
rebuilds what is under them, then writes the result back into the original video with its sound. It streams the
video, so a two-hour film needs no more memory than a two-minute clip.

It also works the other way: [`kukkiri add-mosaic`](#add-mosaics) adds a block mosaic over the areas that are
normally censored.

> **kukkiri is in beta.** Please expect some issues and regular updates.

[![original, mosaic and kukkiri side by side](docs/media/strawberry.webp)](docs/media/strawberry.mp4)

*Left to right: original, mosaic, kukkiri (kiyo-ltx-v1, `--sensitivity high`). An AI-generated clip with a synthetic mosaic; click for the full-quality video.*

## Requirements

- An NVIDIA GTX 16-series / RTX 20-series or newer GPU (compute capability 7.5+) and driver 580 or newer, or an
  Apple Silicon Mac ([experimental](#mac-apple-silicon-experimental))
- With pip: Python 3.10+ and `ffmpeg` on the `PATH` (the Windows app includes both)

## Install

### Windows

Download the installer, [kukkiri-setup.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup.exe)
(about 3 GB), and follow the [Windows guide](docs/windows.md), which walks through installing and using the app with
screenshots.

On Windows, use the installer rather than pip: a working pip setup needs NVIDIA's package index
(`--extra-index-url https://pypi.nvidia.com`), PyTorch's CUDA 13 builds, ffmpeg on the `PATH` and the CUDA 12 runtime
next to PyNvVideoCodec, all of which the installer brings with it. A plain `pip install` can pick a CPU-only PyTorch
or versions that do not work together.

### Linux

```
git clone https://github.com/treehog2/kukkiri && cd kukkiri
./install.sh            # add --gui for the desktop app
```

Or with Docker (NVIDIA Container Toolkit, driver 580 or newer):

```
docker run --rm --gpus all -v "$PWD:/data" -v "$PWD/weights:/weights" -e KUKKIRI_LOG_DIR=/data/logs \
    ghcr.io/treehog2/kukkiri restore /data/input.mp4 -o /data/restored.mp4 --weights /weights
```

Details, the desktop app, several GPUs and memory settings: [Linux guide](docs/linux.md).

### Mac (Apple Silicon, experimental)

```
brew install ffmpeg
git clone https://github.com/treehog2/kukkiri && cd kukkiri
python3 -m venv .venv && source .venv/bin/activate    # Python 3.10 or newer
pip install .
kukkiri restore input.mp4
```

- `restore` with kiyo-v4 and `add-mosaic` work; kiyo-ltx and VR need an NVIDIA GPU.
- A 2-minute 720p film takes about 2 minutes on a high-end chip; smaller chips will be slower.
- It uses about 3 GB of memory at 1080p and 9 GB at 4K; `--max-1080p` lowers that.

### ComfyUI

[ComfyUI-kukkiri](https://github.com/treehog2/ComfyUI-kukkiri) adds Kukkiri Mosaic Restore and Kukkiri Mosaic Add
nodes (they run an installed kukkiri), plus a core-nodes workflow for the kiyo-ltx LoRA alone.

## Models

| | kiyo-v4 (default) | kiyo-ltx-v1 |
|---|---|---|
| Best for | speed | the clearest detail on larger mosaics |
| GPU memory | 6 GB or more (videos above 1080p are restored at 1080p below 8 GB) | 8 GB or more (slower below 32 GB) |
| First-use download | about 450 MB | about 15 GB |
| Speed on a high-end GPU | a 2-minute 720p film in about 20 seconds | a 10-second 1080p clip in about 45 seconds, including loading the model |

Smaller GPUs are slower. The weights are downloaded on first use ([where they go](docs/weights.md)), and the first run
on a machine takes a few extra minutes to prepare the GPU. kiyo-ltx sends small mosaics to kiyo and the larger ones to
Lightricks' LTX-2.5 video model, fine-tuned to restore mosaics; its memory modes, system memory needs and licence are
in [docs/kiyo-ltx.md](docs/kiyo-ltx.md).

## Usage

```
kukkiri restore input.mp4 -o restored.mp4
kukkiri restore input.mp4 --model kiyo-ltx-v1
kukkiri restore movies/ extra.mkv -o restored/                       # several files and folders, one after another
kukkiri restore input.mp4 -o section.mp4 --start 37:45 --duration 30   # only part of a video
```

Without `-o` the result goes next to the input as `<name>.kukkiri-<model>.mp4`. Before restoring, kukkiri samples the
file and skips it when there is nothing to restore (already uncensored or already processed). In a batch, a file that
is declined or fails is reported and the rest go on; earlier kukkiri outputs in those folders are left out. Inputs the
GPU decoder cannot read directly (AVI, WMV, MPEG-TS, ...) are converted to MP4 first.

The output can be played while it is written (`<name>.part`, renamed when done; in the app, **Watch** opens it in VLC,
except with kiyo-ltx on GPUs under 15 GB, or under 20 GB for video above 1080p, which write the video only in their last pass). On an NVIDIA GPU, a video of 15
minutes or more is restored in parts, kept in a `<output>.kukkiri-job` folder until it is done: if the restore is
interrupted, run the same command again and it carries on from the last finished part. The folder needs up to about
twice the output's size on the output's disk.

| Option | |
|---|---|
| `--model` | `kiyo-v4` (default), `kiyo-ltx-v1` or `kiyo-v3` |
| `--sensitivity high` / `low` | `high` also finds faint or small mosaics (and may touch things that are not mosaics), `low` makes fewer false finds |
| `--gap 12` | bridge up to 12 missed frames between matching detections (default 6, range 0–120); masks move between the detections; scene cuts are never bridged |
| `--min-track-length 1` | keep even single-frame finds (default 2, range 1–30; track length includes filled gaps) |
| `--mask-padding 12` | expand the restore mask by 12 extra pixels at processing resolution (default 0, range 0–256), to cover mosaic edges |
| `--no-render-cache` | disable persistent reuse of unchanged AI restoration clips (enabled by default) |
| `--render-cache-gb 10` | lossless AI clip-cache budget in GiB per source video; `--render-cache-dir` overrides its folder |
| `--checkpoint-seconds 120` | reviewed-mask recovery interval in processing seconds (10–3600); enabled by default with AI caching |
| `--no-checkpoints` | disable new reviewed-mask recovery checkpoints |
| `--max-1080p` | restore sources above 1080p (4K) at 1080p: faster, smaller files |
| `--keep-fps` | kiyo-ltx: keep sources above 30 fps at their full rate (about twice as slow; by default 59.94 becomes 29.97) |
| `--full-frame` | kiyo-ltx: redraw the whole picture, for mosaics that are not found otherwise (see Limitations) |
| `--no-ltx-compile` | kiyo-ltx: skip compilation and blank-clip warmup for faster preparation; processing can be slower |
| `--vr sbs` | side-by-side 180° VR video ([details](docs/vr.md)) |
| `--codec hevc` | HEVC output: about a third smaller at the same quality (`h264`, the default, plays everywhere) |
| `--quality smaller` / `higher` | Output size and quality: `same` (the default) is about the source's bitrate, `smaller` about 0.7x (a little softer), `higher` about 1.5x |
| `--gpu 1` | restore on another NVIDIA GPU (numbered as `nvidia-smi` lists them) |
| `--gpus 0,1` / `all` | split each video across several NVIDIA GPUs |
| `--restart` | start an interrupted restore over instead of resuming it |
| `--previews` | also write up to three watermarked before/after clips |
| `--skip-check` | restore even if the input looks uncensored |
| `kukkiri check` | test the GPU, driver, disk, model files and ffmpeg |

### Projects

The app works in a **project**: one folder that keeps everything kukkiri makes for a set of videos, so
nothing is written next to the videos. The project button in the top bar creates, opens and switches
projects; the app reopens the last one (the first is `Documents\kukkiri\My project.kukkiri`).

```
Holiday clips.kukkiri/
  project.json         the queue: each video's path and size/date, cut range, chosen mask file,
                       its own detection settings, and the project's export settings
  masks/<video>/       mask files and variants
  cache/<video>/       reused AI clips, detection progress and review previews
  checkpoints/<video>/ recovery checkpoints
  work/                split-job folders while a restore runs
  output/              restored videos, unless an output folder is set
```

- **Export settings** (model, format, quality, output folder, cache and recovery) belong to the project.
  Language, theme, GPU and memory limits and model folders are app-wide.
- **Detection settings** in the main window and Settings are defaults for videos you have not reviewed.
  **Review masks** saves the detector, sensitivity, confidence, gap and mask expansion with that video.
- Reopening a project shows finished videos as done until their masks change.
- A moved video shows as missing; right-click it and choose **Locate moved video**. Its masks and caches
  keep working because they are stored by the project, not by file location.
- **Move old files beside videos into this project** takes over `.kukkiri-masks.json`,
  `.kukkiri-cache` and `.kukkiri-checkpoints` files from earlier versions, after asking.

The command line keeps the old behaviour unless given a project:
`kukkiri --project "Holiday clips.kukkiri" restore clip.mp4`.

### Tuning restoration coverage

To test this checkout on Windows using an existing kukkiri installation, run
`powershell -ExecutionPolicy Bypass -File E:\kukkiri\run-local.ps1` (adjust the checkout path if needed).
The launcher creates an ignored `.local-runtime` folder, loads this checkout in both the GUI and its workers,
and reuses the installed dependencies and model locations. It does not replace installed application files.
Use `-RuntimeDir "C:\path\to\kukkiri"` for an installation in a different location, or `-Cli restore --help`
for command-line usage.

To retry a completed video with new settings, select its **Done** row and click **Queue again /
重新排队** while the queue is idle. It returns to **Waiting**, keeping its cut start/duration and
reviewed masks. Adjust settings (for example, temporal smoothing from 40% to 60%) and press **Start**.
Multiple completed rows can be selected. The next run writes a new numbered output when the previous
filename exists, so earlier results remain available for comparison.

Cut ranges are saved automatically **per source video**, including across app restarts and removing/
re-adding the file. **Clear cut / 清除截取** clears the selected videos' ranges and their saved defaults,
returns them to Waiting and makes the next export full length. Reviewed masks and previous outputs are
kept. The button is available while the queue is idle. A replaced/changed source file starts with no
saved cut rather than inheriting a range from its old contents.

In the desktop app, open **Advanced** and adjust **Detection sensitivity**, **Fill detection gaps (frames)**,
**Minimum track length (frames)** and **Extra mask expansion (pixels)**. The settings are remembered for later runs.
Expansion is applied during restoration to crop margins and final blending; it does not rewrite saved
detection masks. In **Review masks**, **Export mask coverage / 导出蒙版覆盖范围** previews the additional
coverage in orange and lets you adjust expansion. Orange includes normal feathering as well as extra
pixels. Erased areas remain protected; named objects and animated masks retain their exact outlines.
For those strict masks, extra padding can enlarge model context without painting outside the outline.

**Reuse restored AI clips** is enabled by default with a **10 GiB** disk budget per source video.
Each video has its own cache folder in the project (`cache/<video>/`; without a project the CLI uses
`clip.mp4.kukkiri-cache/` beside the source). All cuts of that video
share its cache. After editing masks,
save and process again: unchanged AI clip outputs are reused, while refinement, overlap and temporal
blending replay in order to rebuild the correct history. Changing crops or LTX reference pixels causes
the affected model jobs to be computed again. This works in both normal and staged LTX restoration;
whole-picture and VR runs currently bypass it. **Advanced → Cache details** shows disk usage and saved mask projects.
From that window, **Clear render and detection caches** clears AI clips and detection progress for the selected videos and refreshes the displayed totals. Saved masks and exported videos are kept. Finished rows can use **Queue again** to retain their cuts
and reviewed masks. Before Start, select one reviewed video and click **Check cache reuse / 检查缓存复用**
to estimate reusable, new and unknown AI clips and processing frames from saved masks. The check uses
CPU metadata planning without decoding video or loading models. Existing caches need one render with
this version to record layouts; actual cache hits are verified during rendering. Blending and encoding
still run. In the mask editor, select a named object, seek to a frame and click
**Start fresh restoration here / 从此处重新开始修复** to reset only its AI and blending history. Its name
and masks remain intact; purple timeline marks show resets. Save before checking cache reuse or rendering.
See [incremental-restoration-cache.md](docs/incremental-restoration-cache.md) for
the actual dependencies, cache location, validation and remaining work.

**Save recovery checkpoints / 保存恢复检查点** keeps interrupted reviewed-mask runs recoverable.
In Advanced, **Recovery interval** defaults to 120 seconds of processing time. Resume with the same
source, cut, saved masks and render settings; the log shows the saved frame boundary. Recovery files
live in the project's `checkpoints/<video>/` (without a project, `<filename>.kukkiri-checkpoints/` beside the
source) and are kept when clearing caches.
Completed encoded segments, exact smoothing state and protected boundary AI clips are retained; a
damaged newest checkpoint falls back to the previous valid one. Large recovery data is removed only
after final output verification. This initial feature requires reviewed flat video, AI caching,
single-pass restoration and constant frame timing; staged LTX, explicit split jobs, automatic detection,
VR, whole-picture mode and repaired/transcoded decoder inputs are excluded. Partial resume still
rebuilds/decodes the source prefix, while skipping its AI, blending and encoding. Recovery storage is
additional to the ordinary cache budget. See the cache document's recovery section for limits.
For example, to retain short detections, bridge longer gaps and cover more of the mosaic edges:

```
kukkiri restore input.mp4 --sensitivity high --gap 12 --min-track-length 1 --mask-padding 12
```

At 30 fps, 12 missed frames is 0.4 seconds; for kiyo-ltx, the count uses its processing frame rate
(normally capped at 30 fps unless `--keep-fps` is set). Expansion uses the processing resolution after any
downscaling, or the per-eye resolution for VR. Larger values can restore unrelated areas or alter surrounding
detail. Gap filling requires matching detections on both sides: it does not invent tracks before the first
detection or after the last, cross scene cuts, or cover regions the detector never finds. Review the result;
these controls improve coverage but cannot guarantee that every mosaic is removed.

**Temporal smoothing / 时序平滑** in Advanced controls how much the preceding restored output influences
the current frame. It defaults to **Off**; start at **40%**, and try **60%** if texture still flickers.
The previous patch is aligned to the current source motion before blending, with less influence at
uncertain motion, changed appearances, new mask coverage and erased areas. This works with saved masks,
ordinary cropped restoration and whole-picture mode; no detection rerun or extra model download is needed.
Higher values can soften fine detail or retain incorrect texture longer, and add processing time.

```powershell
.\run-local.ps1 -Cli restore "input.mp4" --temporal-smoothing 0.4
```

The CLI weight ranges from `0` (off) to `0.9`. For ordinary regions, known track boundaries, frame gaps and
detected scene changes reset history. Named objects can retain appearance across hidden gaps, as described
below. Full-image blending without motion alignment would leave trails behind moving objects;
this option uses source-guided optical flow and blends inside each restoration mask after overlapping
clips have been combined. Very fast motion, textureless mosaics and occlusions can still cause errors.
See [temporal smoothing validation](docs/temporal-smoothing.md) for generated test clips, measured cost
and limitations.

For synthetic test clips such as a mosaic over a coffee cup, automatic detection can mistake the mosaic for
a face and leave the track untouched. In **Advanced**, choose **kiyo-ltx-v1**, set **VR video** to **No** and
enable **Restore whole picture**. This is the GUI equivalent of `--full-frame`: it redraws the entire picture,
including faces and areas outside the mosaic, so use it deliberately. Detection tuning is disabled in this mode.
The initial-check and compilation checkboxes are automatically cleared while this mode is enabled.

For short automatic tests, leave **Compile LTX** off (the GUI default). This skips compilation and blank-clip
warmup. Enable it for longer automatic runs when processing speed matters more than preparation time.
Whole-picture mode already skips compilation. Model weights still load on each new run; the log and queue
status now name the current preparation step.

Whole-picture restoration keeps the source resolution and uses shorter overlapping windows for larger frames
(17 frames at 1080p, instead of 96). Above a 1024-pixel side it encodes and decodes the VAE in overlapping
spatial tiles to reduce peak GPU memory. The decoder buffer is also capped for this mode. The log reports
the active frame range, encoding, denoising and decoding, with a health update every 30 seconds during long
operations. Full-picture restoration at high resolution can still take substantial time.

### Review detection and edit masks before restoring

Use **Review masks / 检查蒙版** after selecting one queued video. This opens a local timeline with the
original RF-DETR masks and confidence scores. **Redetect review period — replace edits / 重新检测整个检查时段（替换编辑）**
loads the detector without loading restoration models. Fresh detection **replaces every customization
inside the review period**, including painted masks, exclusions, object assignments and hidden intervals.
Masks outside the period are preserved. One Undo restores the previous state; Save keeps the replacement.
It is disabled while another restoration is using the GPU.

The preview keeps most of the editor's height for brushing. Drag the divider to resize the preview
and side controls, or maximize the window. Hover controls for their explanations; hover the continuity
strip for detailed history, source ranges and its color legend. The **?** button shows keyboard
shortcuts. Merge controls are beside the region list. Brush and animation hints update in the tool
and brush-size tooltips instead of adding paragraphs below the image.
Use the wheel over the image to zoom around the pointer; hold the right or middle mouse button and
drag to pan in any tool. Right-click without dragging still opens the object menu or finishes a polygon;
Alt+right-drag still temporarily erases. **Reset view / 重置视图** restores fit-to-window. Zoom/pan survive frame navigation, do not edit
masks, and leave brush diameter measured in source pixels. Preview mask buffers stay bounded at high zoom.
Hold **Ctrl** while scrolling over the canvas to change brush diameter by **5 source pixels per tick**;
plain wheel still zooms. In paint/erase mode with the canvas focused, **Tab / Shift+Tab** cycles forward /
backward through enabled named objects with masks on this frame. Ordinary regions are used when there
are no eligible named objects. The owner color/name updates; input fields retain normal Tab navigation.

**Rendered review / 渲染结果检查** adds a source/final-result switch and saved render snapshots. After
one reviewed render, choose **Last rendered result / 已渲染结果** to inspect final composited pixels
with editable masks. Existing AI clips alone are not final previews. Seek to the desired inclusive end
frame on the main playback slider, then **Render review through current cursor / 渲染检查片段至当前帧**:
it captures that endpoint, saves the masks, rebuilds blending from the
review start, reuses eligible AI clips and follows available frames. **Stop review render** stops at a
completed frame after the current AI batch; completed previews/cache remain and editing unlocks.
Review renders use one GPU and do not resume encoded checkpoints; final queue exports retain checkpointing.
**Follow rendered frames** moves the view without changing the endpoint. Render warnings remain visible
after completion. The playback slider estimates AI-cache reuse through the current cursor: green for
reusable inference, red for new inference, yellow for uncertain and gray for no AI work/outside the period.
Green still requires compositing/encoding to preserve temporal state.

The sidebar keeps the object list visible and groups controls into **Objects / 对象**, **Keyframes /
关键帧**, **Detect / 检测**, **Render / 渲染** and **Project / 项目** task pages. Each page keeps its own
scroll position; controls need no expanding/collapsing. Names, layers and linking are under Objects;
movement, shape and occlusion under Keyframes; detector selection, rescan and reset under Detect;
cached review, anchors and history resets under Render; mask files and model memory under Project.

To preserve a cup's chosen texture through partial coverage and shrinking, keep Cup and Bill as separate
named objects, with Bill in front. Keep Cup's full estimated silhouette underneath it; foreground ownership
clips covered pixels. On a good pre-coverage rendered frame, select Cup and click **Keep this rendered
appearance / 保留此帧的渲染外观**. For printed/static appearance choose **Keep fixed appearance**.
For stirring/changing texture, choose **Recover after occlusion, then fade / 遮挡恢复后渐退**:
only newly revealed pixels borrow the selected reference, then fade back to normal restoration over
the configured time (default 1 second). Continuously visible pixels keep changing; the anchor is not
fed back into short-term history. New anchors default to recovery mode; old anchors retain fixed mode.
Its frozen, portable reference is applied only to currently visible
owned pixels and is downsampled when Cup becomes smaller. **Show anchor alignment / 预览锚点对齐**
previews the current alignment; motion keys correct position/size. Strength defaults to 90%; this works
even with temporal smoothing off. Disable/remove it or replace it from another rendered frame as needed.
Each object has one anchor, active from its source frame until a scene cut or object-history reset.
Anchor support/reveal boundaries use inward distance feathering and smoothly varying spatial
weights, keeping the reference texture sharp and protecting other objects. Rerender old previews
to see the updated blend; eligible AI clips can still be reused.
This is texture reuse after model inference, not learned 3D tracking; substantial rotation/deformation
can stretch the reference and needs a new anchor or lower strength. Unseen reference pixels stay generated.
See [rendered review and appearance anchors](docs/rendered-review-and-anchors.md) for storage and limitations.

For tiny targets with remaining blocks, **Advanced → Enhance small objects (local zoom) /
高级 → 增强小目标修复（局部放大）** is enabled by default in the GUI. It uses tighter, motion-smoothed
crops with surrounding context to enlarge small primary-model targets up to 4× inside the same
256×256 model input. The model runs the same number of passes; large/LTX crops and VR keep their
previous layout. This changes input sampling, not detector masks, and cannot recreate missing true
detail. The first boosted render regenerates affected small-object AI clips; unmodified large clips
can retain their cache hits. Preview rendering and cache estimates use the same crop policy.
For CLI use `--small-object-boost`. If an old anchor already contains visible blocks, compare a
boosted render with that anchor disabled and approve a cleaner replacement afterward.
Select a mask in the editor and pause briefly: its canvas label shows **Planned boost ×N /
预计增强 ×N** when the current review plan actually enlarges it. **Render → Export mask coverage**
shows the status/reason; hover for processing dimensions, target size in the model input, AI-clip
range and route. This reports the current plan through the cursor, not an older saved render.
A clip sharing any object extent of at least 128 processing pixels on its longer side stays on the
normal crop path, even if the selected frame is smaller. LTX and context-limited cases are labelled.

**Custom confidence / 自定义置信度** is available in Advanced and in the mask editor's **Detection
confidence / 检测置信度** group. Enable it and try `0.15` initially; lower values accept more uncertain
regions and can increase false detections. It overrides the Normal/High/Low preset. Run detection again
to update masks: changing the cutoff does not change an already saved mask project, and restoring a
reviewed project uses its saved masks. The editor can also change its own sensitivity preset.

**Redetect a frame range / 重新检测指定帧区间** has independent source-frame start/end controls,
including both endpoints, plus buttons to use the current frame as either endpoint. Only this interval
is replaced; review/export cuts and outside edits remain. Redetection clears custom masks, object
assignments and anchors in the interval; Undo can restore them.

**Keep overlapping detections as separate objects / 将重叠的检测保留为不同对象** bypasses tracker
mask unions during review detection. In the same range panel, set **Persistent object slots / 此区间的固定对象数量**
to `2` for exactly two editable identities across that scan range, including empty placeholders when
undetected. Missing frames do not create new IDs or synthetic masks. Partial rescans inside that slot
group retain its identities/names/layers; mask edits are replaced. The list shows one row per slot,
even when a rescan internally divides its time range. `0` allows unlimited detector tracks.

Object annotations show **name · L#** on the canvas and in the list/dropdown. **Object layer / 对象图层**
sets order: layer 1 is back, the largest number is front. Overlapping rectangles do not combine identities;
only shared mask pixels are owned by the front object. Bring-to-front/send-to-back and layer changes
support Undo and Save/reopen. A disconnected mask can be split into empty existing slots on the current
frame. For touching shapes, select the other slot, brush its silhouette and place it in front.

Fixed-slot association uses masks and motion, not semantic object recognition. A joined blob can be
partitioned from recent masks; those and disconnected-component splits are labelled **Estimated split**.
A connected blob at the very beginning has no known boundary, so an unused slot stays empty until
you define it. A low cap can omit real detections, and ambiguous crossings/reappearances need review.
See [separate objects and fixed slots](docs/object-slots-and-layers.md).
**Keep detector loaded between scans / 在多次检测间保留模型** retains one detector in an isolated worker,
on GPU with CUDA, until switching to restoration or closing the editor. Confidence/range changes reuse
it; different backend/weights or changed weight files replace it. Disable this to use a fresh isolated
process per scan. In **Model memory / 模型内存**, **Eject GPU weights to system RAM / 将 GPU 权重移至系统内存**
keeps CPU weights but drops GPU model allocations; the next scan uploads/recreates GPU resources.
**Release all model memory / 释放全部模型内存** terminates the workers, releasing GPU context and RAM too.
First-load compilation/warmup still costs time. Windows may already cache weight-file bytes, but a
resident worker additionally saves Python/model construction work. It does not make every inference
faster by a constant factor.
**Keep restoration weights in GPU memory / 保留 GPU 中的修复模型** similarly retains weights and warm
engines between preview renders in the same editor. LTX warmup is skipped for already-warm shapes.
Manual CPU ejection drops GPU graphs/engines; next render rebuilds them from RAM weights. Switching
back to detection releases the restoration worker. Staged LTX retains its phase-based memory policy,
parking LTX in RAM during the primary pass. Closing the editor releases all model memory; final queue
exports still run independently. These controls do not delete saved masks, AI cache or preview frames.
The editor footer now shows the same system-wide GPU/VRAM/CPU/RAM telemetry as the home window, including
used/total RAM and percentages. It updates every two seconds and includes other programs' resource use.
The CLI supports the same override for both `detect` and `restore`, for example:

```powershell
.\run-local.ps1 -Cli detect "input.mp4" -o "input.kukkiri-masks.json" --threshold 0.15
```

If the queued video has a start time or duration set with **✂**, review opens at that time and limits the
timeline, playback, frame stepping and detection to the selected period. The display shows both section
time and original-source time. Frame numbers and saved masks remain anchored to the original video;
redetection preserves cached masks outside it and replaces edits inside it.

The **continuity strip** above the timeline shows the selected region's source-frame mask coverage:
**green** is a linked run with one region identity, **amber** marks the start of history, **gray** is a
missing mask, and **red** is a known scene cut. Click the strip to seek. The label gives the linked frame
range and whether the current frame starts history or is eligible to reuse previous restored output.
An excluded region is marked as excluded. The current export smoothing setting is shown too.

Matching **R1/R2/...** tags identify selected boxes, list items and the continuity label. Paint/erase on
the same selected region keeps its identity across frames; F is optional. Masks need coverage on each
consecutive frame for an uninterrupted source-frame run. Drawing a new rectangle/polygon creates a
new region, with its own identity, unless **Paint/draw into this object** is enabled. Merging can join separately drawn frame masks into one identity;
missing frames and cuts still split its history. This strip shows mask continuity, not a measured
blending weight: output frame sampling and motion confidence still determine effective smoothing.

1. Run detection, then scrub the timeline or step frame by frame. Green regions are enabled; red regions are
   excluded. Face detections start excluded. Checking one explicitly approves that region for restoration.
2. Uncheck false detections. Use **Add region**, then drag a rectangle or click polygon vertices (right-click
   finishes a polygon). Drag the yellow handles to correct a selected mask. Editing a detected box replaces
   its segmentation with your polygon.
3. Set the start/end frames for a region. Draw another mask at a later frame to create a keyframe; matching
   vertices interpolate linearly between keyframes, and the first/last shape holds to the region's range ends.
   Use separate regions at scene cuts or when motion changes abruptly. Undo/redo and keyframe deletion are available.
4. Save. The queue attaches the mask project and turns off whole-picture mode. **Start** now restores only
   the enabled regions, using the original cropped-clip pipeline. It reuses your saved masks and does not run
   detection again. Start with **kiyo-v4** for a quick test; kiyo-ltx can still refine the cropped regions.

Use **Left/Right** or **A/D** to step frames (hold **Shift** for 10 frames); stepping pauses playback.
**Ctrl+Left/Right** also works while a numeric field has focus. **J/L** jump to the selected object's previous/next
key, and **, / .** to the previous/next frame where it appears or is last seen. Landing where it appears presets the
hidden interval to that appearance, so a false detection is hidden with one click. On the object tracks, red markers
flag very short appearances (often false detections) and short gaps (often missed detections; bridge them with motion
keys). With the preview focused the tool keys follow image editors: **V** select and move, **T** move/resize,
**R** rectangle, **P** polygon, **B/E** paint/erase; **[ / ]** decrease/increase brush diameter by **5 px**,
**Space** plays/pauses, and **Ctrl+Z/Y** undoes/redoes edits. Each tool button shows its key. Drawing a
rectangle/polygon creates a new current-frame component; use V to edit an existing outline. Outline edits on automatic/merged regions affect only that frame,
listed as **Shape frame** entries. Deleting one restores that frame's original outline.

To reposition a mask, select it with **V** and drag inside its box; dragging a yellow vertex still
changes its outline. Moving translates the actual irregular mask and its erased holes, rather than
filling the bounding rectangle. Only the active region on the current frame moves; its identity and
other frames/regions stay intact. The preview follows the cursor and stops at the image edges to keep
the mask inside. Release to apply, **Esc** to cancel the drag, or **Undo** to reverse it. Save keeps the
move. Use F, Shift+F or motion tracking afterward to carry the adjusted mask to other frames.

For position/size/shape animation, select the mask and use **Start key here / 在此设置起始关键帧**
to explicitly capture the current frame as the start. Jump to another frame and press **K**; move it
with **M**, resize with **T**, or paint/erase its outline. Position, size and silhouette interpolate
between keys. Editing a generated frame adds an intermediate key and updates both neighboring spans.
The sidebar shows the source start/end frames and whether the current frame is a start, end,
intermediate key or generated frame. Use its key picker and previous/next buttons to navigate.
K on a named object's later fragment continues its existing animation. Inside the keyed interval,
that animation replaces older masks of the same object; other objects stay independent.
The keyframe list supports seeking/deleting keys, Undo/Redo and Save/reopen.
This works with automatic, merged and named-object masks, including missed detector frames. See
[motion-key workflow and generated tests](docs/mask-motion.md).

**Delete** removes the active region or named object, with Undo available. Right-click the canvas or
region list for Delete/Rename. Named objects also have an **Object name / 对象名称** field and
**Rename object / 重命名对象** button. Right-click in brush mode opens the menu; **Alt+right-click**
temporarily erases. Unfocused numeric inputs and dropdowns now scroll their parent panel instead of
changing value on hover. Click/focus the input before adjusting it with the wheel.

The **Carry mode / 沿用方式** dropdown beside F/Shift+F selects what to carry in either direction:

- **Correction only / 仅沿用手动修正** applies the recorded drawing/erasing patch to the destination's
  mask, preserving its automatic coverage. Choose this when you want only your previous drawing part.
- **Selected mask exactly / 完整复制所选蒙版** replaces that region's destination mask with the complete
  visible source mask, including its holes. Other regions remain unchanged.
- **Auto (existing behavior)** retains the previous mix of full-mask copies and ordinary manual corrections.

The main GUI remembers your choice. New brush edits and carries preserve correction history separately
from full-mask copies, including after save/reload, moving/resizing and linking. Some older flattened
copies have no recoverable drawing history: Correction only shows a message instead of copying the whole
region. Editing them now records your new correction without needing to redraw the existing mask.

In Auto/Exact mode, **F / Carry edit forward** carries the selected region forward. You can select an **unedited automatic
detection**, press **D** to step forward, then press **F** to copy its complete mask onto the displayed
frame. Pressing F while still on the source frame copies to the next frame and moves there. Repeated F
continues forward. A complete mask copy replaces only that region's mask on the destination frame;
other regions are preserved. It keeps the same region/object ID and does not link a different region
that happens to overlap it. Status text names the source and destination frames.

In Auto mode, ordinary painted/erased corrections or drawn shapes retain the existing correction-only behavior:
it applies the selected source's correction to the destination segmentation without copying its automatic
baseline. Named-object masks and complete mask copies retain their full-mask behavior on subsequent carries.
Selecting a different region takes priority over an older edit on another region. F does not estimate
motion; adjust with the brush. Each carry is undoable and Save keeps the changes.

**Shift+F / Carry mask backward / 复制蒙版到上一帧** copies the selected region's **complete mask** onto
the preceding frame and moves there. It also works on an unedited detector mask: select a good detection
on frame 1, then press Shift+F to cover a missed frame 0. If you first step or seek to an earlier frame,
Shift+F applies the selected region's last visible mask to **the displayed frame**, including frame 0,
without stepping past it. The status names both source and destination frames. Repeat to carry it farther backward within the
review period. Other regions are preserved, named objects retain their identity, and each copy is undoable.
This is a static copy; adjust for movement with the brush. Save to keep it. For motion-aware backward
tracking over a longer interval, use **Track corrections forward / backward** with a manually edited anchor.

For motion-aware propagation, use **Track manual corrections / 跟踪手动修正**:

1. Select a region and paint/erase its mask on a few frames. Keep the same region selected when making
   additional anchors. A manually drawn polygon or edited outline can also be an anchor.
2. Enter **Track start (included) / 跟踪起点（包含）** and **Track end (excluded) / 跟踪终点（不包含）**
   using original-video times: seconds, `mm:ss` or `hh:mm:ss`. These controls are independent of reset,
   review and export periods.
3. Choose **All manually edited frames in interval / 区间内所有手动编辑帧** to track from the nearest
   correction anchor in each shot. Alternatively, **Current edited frame only / 仅当前编辑帧** tracks
   the displayed manual anchor forward/backward and stops before other explicit manual edits.
4. Click **Track corrections forward / backward / 向前 / 向后跟踪修正**. Review the resulting **Tracked
   frame / 跟踪帧** entries, add another manual correction where needed, and run tracking again. Save
   before starting restoration. One Undo reverses the entire tracking run.

Tracking moves the selected region's manual additions and erasures, preserving each frame's automatic
segmentation and other regions. It uses CPU optical flow, with no extra model download. Polygon-only
regions move without leaving their old shape behind. Explicit manual anchors are protected; generated
frames become new anchors only when edited manually. Scene cuts and unreliable motion stop tracking,
with the stopping frame/time shown in the status. Only successfully reached frames are updated; previous
masks elsewhere are kept. Long intervals, occlusions and textureless areas can still drift: review the
result and add closer anchors. Cancellation or a decode failure commits no changes.

For two objects that overlap, split apart or disappear temporarily, use **Moving object identity / 移动对象身份**:

1. Select the first object's detector region(s), enter a name and click **New object / copy selected masks**.
   It copies their masks into a persistent object identity. Original detector regions remain available and enabled.
   Uncheck ordinary detector regions when you want to restore only your defined objects.
2. Keep **Paint/draw into this object / 涂抹 / 绘制到此对象** checked. **Redraw object mask: this frame**
   clears the copied blob on this frame; brush or draw the object's estimated full extent, including where
   another named object covers it. Redrawing subsequent frames keeps the same object ID. Use **F** to copy
   that object mask without motion estimation, or **Track corrections forward / backward** for optical-flow
   propagation between manual anchors. Named-object propagation replaces the inherited blob and stops at hidden intervals.
3. Create a separate named object for the other moving object. Its mask may overlap the first.
   **Bring this object to front** determines ownership of shared pixels throughout the project.
   Only the front object's visible pixels are blended there; object extents keep restoration crops from
   shrinking to small visible fragments. Different object identities cannot be merged together.
4. For full occlusion, seek its first hidden frame, set **Hidden interval end frame (included)** and click
   **Hidden from current frame through end**. At reappearance, select the same object and redraw its mask,
   or choose the target in **Selected object / 所选对象** first, Ctrl-click the later detector fragments,
   then click **Link selected masks to this object / 将所选蒙版关联到此对象**.
   Linking absorbs the selected ordinary tracks into one editable object in the review period, removing
   their separate source rows there. Outside-period masks, Undo and original detections remain available.
   It preserves explicit object edits and missing frames; it does not guess the object's hidden path.
   To update an older copy-based link, select the remaining source rows and Link again.
5. Enable **Temporal smoothing** for export. **Retain appearance across hidden gaps** defaults to 5 seconds
   and accepts 0–120 seconds. A cyan dashed bridge in the continuity strip shows an eligible reconnection;
   hidden frames themselves remain unpainted. Known scene cuts break these bridges.

Named-object appearance reuse aligns prior restored patches using the object's position and size, rather
than matching changing mosaic blocks. It keeps a more complete recent reference during partial occlusion.
Reuse after a gap has a lower, decaying weight; it is bounded by the memory limit and 128 MiB history budget.
This is a user-defined identity and appearance prior: it does not add a learned object detector, reconstruct
hidden frames, or carry LTX's internal model state across separate visible episodes. Rotation, deformation,
incorrect masks or changing foreground order can still cause artifacts; correct masks or reduce smoothing.
The strip shows eligibility, not the measured weight. Runtime logs include `object_mean_weight` and
`object_gap_reuses`. See [object-mask workflow and generated validation](docs/object-tracks.md).

If you already merged masks for one physical object, select that merged region and create a named object
from it; you do not need to redraw everything. **Merge** unions shapes into an ordinary region throughout
the review period, with missing masks and scene cuts still interrupting its history. **Link** assigns later
fragments to a chosen named object, enabling appearance reuse across eligible gaps. Keep different moving
objects as separate named identities even when their masks overlap. Neither action fills missing frames
automatically; use carry or motion tracking for coverage.

To try crossing objects with a hidden interval using only generated geometric footage:

```powershell
.\.local-runtime\python.exe scripts/generate_object_tracking_sample.py
```

Open `test-videos/generated-objects/generated-objects-source.mp4` in the queue and review its adjacent
mask project. It includes simulated detector merge/split masks and two editable named objects. The script's
raw/stable output videos use simulated restoration noise to validate blending; they are not AI restorations.

To try this without personal media, run:

```powershell
.\.local-runtime\python.exe scripts/generate_propagation_sample.py
```

This creates `test-videos/generated-propagation/generated-propagation-demo.mp4` and an adjacent editable
mask project with four correction anchors. Its simulated missed regions have known ground truth; they
are not predictions from the mosaic detector. A separate tracked project and numeric accuracy report
are also saved. See [tracking validation](docs/mask-propagation.md).

Paint and erase edit the actual segmentation, preserving its irregular outline instead of replacing it
with a rectangle. Select a region, choose **Paint mask / 画笔** or **Erase mask / 橡皮**, and drag; Alt+right-click
temporarily erases. Without a selected region, painting can create a new current-frame mask. Diameter is
in source pixels and defaults to **65 px**. Brush edits affect only the current frame and keep the region's
enabled/excluded state. Erasing targets current-frame coverage: if the selected track no longer covers the brush after
navigation or forwarding, the eraser selects the mask underneath it. An eraser drag can start outside
the mask and sweep into it. When masks overlap, the selected mask retains priority. Painting can still
extend the selected region into uncovered areas. Brush corrections are stored as compressed add/erase
layers in the mask project. They appear as **Painted frame** entries
in the keyframe list, where deleting an entry restores that frame's unpainted mask. Polygon keyframes
continue to interpolate separately. The detector itself predicts a lower-resolution segmentation grid;
the displayed outline is not a guarantee of exact source-pixel accuracy.

With a named object selected, both painting and erasing stay locked to that object across B/E toggles.
The cursor uses its color and displays **Paint: object name** or **Erase: object name**; in-progress
paint uses the same color. Erasing outside that object's mask does nothing, including over another
object. Hidden objects must be made visible before brushing. Ordinary unassigned regions retain the
automatic eraser selection behavior described above. During animation, brush edits update a motion key.

A rectangle around an automatic detection is its bounding box, not a filled restoration mask. The region
is cropped with extra context for the model; the result is blended back through the colored mask and a
soft edge. Drawing a new rectangle explicitly creates a filled rectangular mask. One list item is one
logical region, which the pipeline may process in several temporal clips.

Polygon keyframes control shape over time: a mask at frame 10 and another at frame 30 interpolate through
the frames between them. A single keyframe holds its shape throughout that region's start/end range.
**Painted frame** entries are different: they are current-frame brush corrections, not motion keyframes.

Outside named-object editing, drawing a new overlapping region creates another region; brushing modifies only the active one. The
overlay now displays one uniform green layer regardless of overlap, with a warning when enabled regions
overlap. Separate ordinary regions can still cause duplicate restoration work or different blends in the shared area.
Named objects use distinct colors and foreground ownership instead.
Ctrl/Shift-click the intended **enabled** regions and choose **Merge selected regions (this period)** to
union their masks into one region for the review period. It preserves their shapes and unpainted gaps;
it does not fill the entire enclosing rectangle. Masks outside the period are preserved, and merging is undoable.

You can also **Ctrl+click boxes directly on the video** to add/remove them from the selection, including
while using paint/erase/drawing tools. All selected boxes get yellow outlines. Selection can span frames:
select one box, step forward, Ctrl-click another, then merge. The visible **Merge selection** count shows
what will be merged; checkboxes only enable restoration. At least two selected regions are required.
Unchecked selected regions produce an explicit merge message. When box edges coincide, repeated
Ctrl-clicks can select another overlapping region. The region list remains available for precise selection.

Use **Rerun detection: this frame / 重新检测当前帧** to detect just the current frame again and replace
that frame's edits. The editor's **Reset masks in a time interval / 按时间范围重置蒙版** section has its own
**Reset start (included)** and **Reset end (excluded)** fields. Enter original-video times in seconds,
`mm:ss` or `hh:mm:ss` (fractional seconds are supported), then click **Reset interval to original masks /
将指定范围恢复为原始蒙版** and Save. For example, start `00:12` and end `00:15` restores original detections
from 12 seconds up to, but not including, 15 seconds. The reset can target any interval in the source,
including outside the currently displayed review period. It does not change the queue's review/export
period. Empty, reversed or out-of-source intervals are rejected without changing masks. No model rerun
is needed. Original detections are stored in saved mask projects.
Older projects without originals fall back to the masks as opened; rerun detection for fresh originals.
Reset, frame redetection and whole-period redetection are undoable and leave other source periods intact.
Redetection also updates the stored original baseline for its interval. Original snapshots
are excluded from restoration-job data so they do not add work to the restoration pass.

The source video is not modified. A `.kukkiri-masks.json` project stores compressed detector masks and
normalized polygon keyframes, tied to the source file's path, size and modification time. Reopen **Review masks**
to edit it later. To attach a project from another path, use **Open mask project** in the editor.
Redetection replaces all masks and customizations in its interval. Mask projects currently support flat video.
Re-adding a video automatically attaches its last chosen mask project and retains its cut range, including
after restarting the GUI. The default sidecar is used if no saved selection is available.
Project loading and saving run in a background worker with a progress indicator. Validation checks the
compressed masks without allocating full pixel arrays, including the stored original baseline.
Each save keeps the previous file as `.kukkiri-masks.json.bak`. Invalid existing projects produce an
error instead of silently opening an empty replacement. Save and restore logs include matching mask
fingerprints. Restoration checks that every scheduled reviewed frame was processed; skipped reviewed
frames cause an error instead of a successful result.
Trimmed sections, processing frame-rate changes and split jobs map masks back to the original source timeline.
For frame-exact trimming of variable-frame-rate sources, first export a constant-frame-rate copy and review
that copy; the section offset currently uses the source's nominal frame rate.

CLI equivalents:

```
kukkiri detect input.mp4 -o masks.json --weights /path/to/installed/weights
kukkiri restore input.mp4 --mask-project masks.json
```

`detect --device cpu` runs detection without occupying the GPU. RF-DETR weights must be installed first;
the optional Lada presets download their detector weights on first use. Projects with changed masks
invalidate saved split-job resumes, so old parts are not reused incorrectly.

### Alternative detectors and separate mask projects

Choose **Mosaic detector / 马赛克检测器** in Advanced settings or in the mask editor's detection-confidence
section. RF-DETR remains the default. Alternatives are **Lada v4 Fast / Accurate**, **Lada v3.1 Fast / Accurate**,
and a custom mosaic-trained YOLO segmentation `.pt` file. Detector and restoration model are independent.
These alternatives currently support flat video. Head/face detections remain excluded by default.

For this Windows checkout, run `powershell -ExecutionPolicy Bypass -File .\setup-detectors.ps1` once,
then restart `run-local.ps1`. This installs the optional runtime locally without replacing bundled
Torch/CUDA/OpenCV. A normal Python installation can use `pip install 'kukkiri[detectors]'`.

In **Review masks / 检查蒙版**, choose a detector, rerun detection, review the results, then **Save**.
Changing detector creates a new filename, such as `clip.lada-v4-fast.kukkiri-masks.json`, leaving the old
project intact. Existing names get `-2`, `-3`, etc. The **Mask project variants / 蒙版方案** picker switches
between files. **Save mask project as… / 蒙版另存为…** makes another experiment with the same detector
(for example, a different confidence threshold). The active filename is displayed there.

Rerunning the same detector replaces the current project's selected period, including manual edits;
use **Save as** first to preserve an experiment. Changing the dropdown alone does not redetect saved masks.
See [alternative-detectors.md](docs/alternative-detectors.md) for comparison steps, model sources and tests.

For self-contained SFW tests, `scripts/generate_mask_review_samples.py` generates two geometric clips in
`test-videos/`, clean references and known mask projects. The second clip has a scene cut. No real people or
external footage are used.

Mask review fills the detector's fixed TensorRT batch (normally 32 frames) instead of submitting four
frames per execution. It still detects every frame at the same resolution and threshold, and retains
the same tracking/gap rules. Unchanged masks in the tracker's lookback are compressed once; repaired
masks are encoded again. Painted-mask bounds use a bounded scan rather than allocating coordinates for
every painted pixel, and paint-only edits skip empty eraser projections during restoration.

Detection logs include batch counts and decode, scene-cut, inference and tracking wall times. The first
inference batch may include TensorRT engine preparation. Restoration logs include a `performance:` line
with primary-model and LTX wall times, clip counts, blending/encoding-submission times and pipeline waits.
These counters overlap across threads and should not be added together as total elapsed time. Use them
to locate the bottleneck before changing quality settings. To benchmark CPU mask overhead without model
weights or media files, run `python -m scripts.benchmark_mask_cpu`; it generates mask arrays in memory.
Its component timings do not predict an end-to-end GPU speedup.

CUDA review detection reuses the uploaded source pixels for scene histograms and model preprocessing
on a non-default stream. Set `KUKKIRI_DETECT_GPU_PREPROCESS=0` to use CPU scene histograms when diagnosing
device-specific issues. Detection failures now retain tracebacks and GUI-worker logs after the editor
closes, including failures while importing detection results.

LTX uses small fused int8 activation-quantization/rescaling kernels on supported CUDA installations.
Eager division rounding and intermediate precision casts are preserved, and unavailable compilers fall
back to the original operations. This is independent of full-transformer/VAE compilation. Set
`KUKKIRI_FUSED_INT8=0` to compare against the original int8 operations. Blending reuses one identical-mask
entry per active track, invalidating it when mask pixels, exclusions, crop, padding or device change.
Measured results and validation details are in `docs/performance-2026-12-03.md`.

## Add mosaics

```
kukkiri add-mosaic input.mp4
```

Adds a block mosaic (blocks of about a 36th of the frame height, on a grid fixed to the frame) over the areas
that are normally censored, written next to the input as `<name>.kukkiri-mosaic.mp4` (or to `-o`). `--block` sets the
block size in pixels; `--sensitivity high` misses fewer. It needs only the kiyo-v4 weights. It is best effort: a frame
the detector misses for longer than a few frames stays uncensored, so check the result before relying on it.

## Limitations

- Pixelated faces are recognised and left as they are; kukkiri never restores them.
- Content another tool has already "decensored" into smooth shapes cannot be recovered; the input check declines it.
- The restored detail is generated, not recovered.
- `--full-frame` is slow and needs a high-VRAM GPU, so leave it off for ordinary censored video. It also redraws faces
  and areas without a mosaic: do not use it to try to identify real people. A 5-second clip takes about 40 seconds on
  a high-end GPU.

How kukkiri works: [docs/how-it-works.md](docs/how-it-works.md).

## Help

Questions and results: [Discussions](https://github.com/treehog2/kukkiri/discussions). Bugs:
[Issues](https://github.com/treehog2/kukkiri/issues); please include the log (the app's **Save log**, or the run's log
file). Every run keeps one in `%LOCALAPPDATA%\kukkiri\logs` (Windows) or `~/.cache/kukkiri/logs` (the last 30). It lists
your GPU, RAM and versions. kukkiri replaces your user folder, video names and their folders in it, but please read
the log before posting it and remove anything you would rather keep private.

## License

Copyright (c) 2026 kukkiri authors. The code is licensed under the GNU General Public License v3.0 only
(`LICENSE`); the vendored BasicVSR++ code keeps its Apache-2.0 license (`licenses/APACHE-2.0.txt`). Third-party
components and their licenses are listed in `NOTICE.md`. The model weights are released under the same license.
`LICENSE-EXCEPTION.md` grants an additional permission to combine kukkiri with NVIDIA's CUDA, TensorRT and Video
Codec SDK libraries. The kiyo-ltx weights are not GPL: they are a derivative of Lightricks' LTX-2.x, under the LTX-2.x
Community License ([details](docs/kiyo-ltx.md#licence)). The kukkiri name and logo are not covered by the license;
see `CONTRIBUTING.md`.

## Acknowledgements

- [Lada](https://github.com/ladaapp/lada), for showing what open mosaic restoration can do
- [BasicVSR++](https://arxiv.org/abs/2104.13371) (Chan et al., CVPR 2022), via OpenMMLab's
  [MMagic](https://github.com/open-mmlab/mmagic): the restoration network
- Roboflow's [RF-DETR](https://github.com/roboflow/rf-detr): the detector
- Lightricks' [LTX-2](https://github.com/Lightricks/LTX-2): the video diffusion model behind kiyo-ltx
- Special thanks to testers: secretsecret
