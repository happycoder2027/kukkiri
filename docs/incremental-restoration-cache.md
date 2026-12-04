# Incremental restoration cache

The first implementation is available for normal flat-video restoration. It caches lossless AI clip
outputs before refinement, overlap merging, smoothing and compositing. It is enabled by default with
a 10 GiB budget. VR and whole-picture restoration currently bypass it.

Reviewed renders also retain a separate, bounded final-frame preview cache for the mask editor.
See [rendered review and appearance anchors](rendered-review-and-anchors.md) for comparing final
results, approving an object's texture and stopping review renders. It is separate from the AI
clip-reuse percentage; old AI cache entries alone are not final composited frames.

## Using the cache

In Advanced settings, leave **Reuse restored AI clips** enabled. Process once, edit and save masks,
then process the video again. Finished rows can use **Queue again** to retain their cut ranges and
masks. Unchanged model jobs reuse cached output. The normal final video is regenerated.

**Render cache budget** applies separately to each source video's cache. For example, the source
`D:\Videos\clip.mp4` uses `D:\Videos\clip.mp4.kukkiri-cache\`. Different cut ranges of the same
source share that folder. Cache planning, normal/staged rendering and split workers use the original
source's location, including when processing uses a temporary trimmed or repaired video.
The small shared model-weight fingerprint index stays in the per-user cache (or environment override)
to avoid hashing multi-gigabyte weights again for every new video. AI clip payloads and layout manifests
are stored in the sibling folder.
**Clear render and detection caches** removes managed AI clips, plan metadata and detection progress
for the selected queue videos. Saved masks, source files and exported videos are kept. The button is
disabled during restoration, and detection journals in use are skipped. An explicit shared render cache
is cleared once. Detection progress is always cleared per selected source.

`KUKKIRI_RENDER_CACHE_DIR` or the CLI `--render-cache-dir` option can override the location; the CLI
option takes precedence. Previously cached files in `%LOCALAPPDATA%\kukkiri\render-cache` remain there;
they are not automatically copied to the new folders. Point `--render-cache-dir` there to reuse them,
or keep them until no longer needed. CLI equivalents:

```powershell
kukkiri restore input.mp4 --mask-project masks.json --render-cache-gb 10
kukkiri restore input.mp4 --mask-project masks.json --render-cache-dir E:\kukkiri-cache
kukkiri restore input.mp4 --mask-project masks.json --no-render-cache
```

The first cache-enabled run fingerprints the restoration weights, including LTX weights when used.
Their SHA-256 identities are remembered per filesystem revision, so subsequent runs do not rehash
multi-gigabyte models. A changed source, model, renderer code, inference policy or actual crop input
invalidates the corresponding identity. Storage preferences do not invalidate completed split-job resumes.

Logs include **Restored-clip cache** hit/miss/write/error statistics, also included in performance data.
After successful output verification, the log also shows **AI result reuse: N%**, split into ordinary
cache and checkpoint percentages. This is weighted by each requested AI clip's frame count, including
overlapping windows and separate objects; it measures retained AI results, not elapsed-time savings or
the fraction of the final MP4 copied. Partial primary batches may still execute neighboring cached slots.
Staged LTX retains its real cache provenance; split jobs aggregate recorded frame totals. Older split
parts without reuse measurements are reported as unavailable. A terminal checkpoint retry also logs
**Recovered output reused: 100%**. Raw counts remain available for diagnosis.
Unavailable storage or a corrupt entry falls back to normal inference. Storage uses validated, bounded,
lossless raw or zlib payloads, atomic writes and cross-process locking. Least-recently-used entries are
evicted to stay within the selected budget. Publication is asynchronous with at most two owned clips
queued; accepted writes drain on success and failure. The format never unpickles Python objects.

Decoding, model loading/warmup, refinement, blending, audio handling and video encoding still run.
This is AI clip reuse, not MP4 patching or a persisted per-frame blending-state cache.

## Check reuse before Start

Save the mask editor, select one reviewed video in the idle queue, then click **Check cache reuse**
(**检查缓存复用**). The report uses that row's cut range and the current restoration settings. It
plans crops from saved masks on a CPU worker without decoding the source, loading models or using CUDA.
It reports estimated reusable/new/unknown AI clips, unique processing frames, and frames with partial
reuse across objects or overlapping clips. A frame with any new work is counted as new; otherwise
unknown takes precedence over reusable. Passthrough frames have no AI clip work. Counts are after output
frame sampling and are not estimates of elapsed seconds.

Cache-enabled renders now save a small layout manifest beside cached clips. A matching layout with an
available cache header is an estimated hit; changed layouts and missing entries can require new work.
Batch changes, unrecorded/partial histories and changed LTX predecessors can leave reuse unknown.
Old cache entries still work, but the report cannot classify them until a render records their layouts.
Manifests are bounded in memory and on disk; omitted layouts remain unknown rather than false misses.
**Clear render and detection caches** also removes these managed manifests.

An empty folder is reported as new AI work rather than unknown reuse, and the report shows the cache
folder path. Rendering also logs **Restored-clip cache folder** before its final hit/miss counters.
Blending/output frame counts describe replay of cached AI results, not mandatory neural regeneration.

This is an estimate: final crop bytes, decoded source pixels, runtime backend/precision and batching,
LTX reference content and payload integrity are validated during the actual run. Split-job layouts may
also differ from the preflight plan. Refinement, ordered overlap merging, temporal blending and encoding
still run even if every AI clip is reusable. A partially cached primary batch may execute its neighboring
cached slots too, preserving its original numerical behavior. The report describes result reuse rather
than exact GPU operations avoided.

## Start fresh for one object

In **Review masks**, select the named object under **Selected object**, seek to the first source frame
that should use fresh restoration, and click **Start fresh restoration here** (**从此处重新开始修复**).
This divides its restoration history at the current frame while preserving its name, identity, masks,
animation and hidden intervals. It does not create a second object or remove earlier masks. Ordinary
regions must first be linked into a named object to use this control.

Only that object's model windows stop at the boundary. Its first clip afterward starts without an old
LTX reference, and temporal blending cannot carry its pre-reset appearance across the boundary, including
after a hidden interval. Other objects keep their histories. The continuity strip marks resets in purple
and the object controls list their source-frame numbers. On subsampled exports the reset applies at the
first output frame on or after the marker.

Seek back to a marker and click **Remove reset here** to reconnect the history; Undo/Redo also works.
Save to use it in rendering. A reset can change AI clip windows on both sides, so some earlier frames
in a crossing clip may require recomputation; use the cache report to inspect the estimated effect.
This feature introduces no per-frame state checkpoint cache.

## Actual dependencies

The pipeline has several distinct forms of temporal dependence:

1. BasicVSR++/kiyo processes a clip in both directions. The configured clip is 96 processing frames,
   with 12-frame overlap. A change to a later input/crop can affect earlier outputs in that clip.
2. LTX uses a fixed crop covering the clip and a reference from the previous overlapping clip. A changed
   crop or reference may invalidate the next clip, then its successor, until the dependency resets.
3. Overlapping model clips contribute weighted results before final compositing. Their contributions
   must agree with the current plan.
4. Temporal smoothing is forward dependent: it uses the previous restored region, alpha, coordinates
   and source-frame motion guide. Named objects also retain references across hidden intervals.
5. Different objects have separate histories, but shared pixels, ownership, layer order and local color
   matching can couple objects that overlap.

```mermaid
flowchart LR
  A[Source frames + crop layout] --> B[AI clip restoration]
  P[Previous LTX reference] --> B
  B --> C[Overlap merge]
  C --> D[Temporal smoothing + compositing]
  S[Previous region/object state] --> D
  D --> N[Next region/object state]
  D --> V[Video frames]
```

The assumption that later frames never affect earlier frames is valid for the final smoothing step,
but is not valid for the AI clip stage. An exact cache must follow both dependencies.

## Implemented reuse boundaries

The lossless cache stores AI clip outputs **before** refinement, overlap merge, smoothing and compositing.
Cache keys cover the actual input crop pixels and geometry, frame sampling, model weights and
code/schema version, model route, inference/precision/batch policy, and LTX's actual reference pixels.
Existing detection masks and final encoded videos are not substitutes for these raw model outputs.

The renderer rebuilds the current plan and looks up each model job independently. Unchanged inputs reuse
their outputs. It runs overlap merge and blending in order so the previous state is reconstructed. This
avoids persisting a second state machine initially and never resumes from an incompatible old history.
The newly accelerated mask dilation reduces the cost of that replay. LTX successor keys include the
actual reference pixels, even when the predecessor is a cache hit. Both streaming and staged LTX paths
participate; staged temporary replay files remain separate from the persistent cache.

On a partial primary-cache miss, the original batch and slot layout is executed, then cached hits are
retained and misses are published. This conservatively preserves FP16/TensorRT numerical behavior;
it can recompute neighboring slots in that batch. Completely cached batches skip primary inference.

Examples:

- Paint inside an existing crop without changing crop geometry: AI outputs can be reused. Recompute
  the affected alpha and forward-dependent smoothing; independent unchanged objects can reuse AI work.
- Move/resize a mask: invalidate every affected AI clip, including earlier frames in the same clip and
  overlapping windows. LTX successor jobs are misses while their reference inputs differ.
- Change only object A: preserve object B's AI outputs when its actual inputs remain identical. Rebuild
  compositing/ownership for shared pixels; do not assume overlapping objects are independent.
- Ordinary track ends or a scene/object epoch resets: the old history dependency ends. Unrelated later
  clips can remain cache hits. A short hidden interval may not reset a named object's memory.

Thus the invalidation unit is initially a model job and its dependencies, not an arbitrary single frame
and not necessarily the entire remaining video. Warm/cold render equivalence is tested under fixed
execution policies; cache hits retain the exact saved output bytes.

## Validation

The brush-shortcut/reuse-percentage update passed **774 tests, 15 skipped**, followed by **20 passed,
3 skipped** for the final split/recovery reporting check. Tests verify cold/warm percentages,
length-weighted mixed reuse, staged LTX provenance and recovered-output logging. GUI tests cover
Tab object cycling, hidden-owner filtering, ordinary text-field Tab behavior, Ctrl-wheel sizing,
fine wheel increments, clamping and preserving plain-wheel zoom. Generated CPU-only content was used.

The checkpoint/zoom/object-brush/keyframe release passed the complete CPU-only regression suite:
**768 passed, 15 skipped**. New recovery tests compare pre-encode frames and temporal state after
mid-seam interruption for primary/LTX routes, clearing ordinary AI cache, bounded prefix decoding,
generation corruption/fallback and failed manifest publication. Generated CLI video/audio tests cover
mid-render failure, final-mux failure and output-verification failure; completed-output retry forbids
model and decoder construction. Semantic state/manifest corruption and optional completion-marker
failure are also checked. No personal media or GPU inference was used for this release.

The preview/cut-cache fixes passed the full CPU-only suite: **701 passed, 14 skipped**. The mask
editor was also rendered offscreen in English and Simplified Chinese with generated geometric video;
at a 1150×730 window its visible image increased from 480×270 to 811×456. Interaction tests cover
resizing the divider and displaying contextual hover help while existing brush/keyframe tests pass.

The CLI cut-cache regression processes the same generated short clip twice through the normal cut,
restore, encode and temporary-directory cleanup path. The sibling cache and layout manifest survive;
preflight recognizes the first result, and the second render records a hit with zero model calls.
This fixes a missing original-source argument that previously put cut caches in disposable folders
and changed their source identity every run. Existing results already removed with temporary cuts
cannot be reused; the first corrected render repopulates the persistent cache.

The source-local cache change passed **74 targeted CPU-only checks** and **15 follow-up checks**
for rendering/model identities. Generated examples verify default sibling storage, preflight reuse
from that folder, explicit overrides, selected-video clearing, and shared weight fingerprints.

The preflight/history-reset update was validated with GPU access disabled and one CPU thread:
the full suite passed **694 tests** with **14 skipped**; **58 focused tests** passed after the final
header-validation and LTX/reset replay checks. These use generated pixels, mask projects and fake
models. Preflight tests forbid video decoding, CUDA discovery and model loading. They cover a real
generated render's layout manifest, LTX parent keys, mixed-object reuse, incomplete histories,
header corruption, metadata clearing, Undo/Redo, saved reset markers and hidden-gap resets.
No personal media or real GPU inference was used for this update.

Generated integration tests cover cold/warm equivalence, interior edits, actual crop movement,
independent object reuse, overlaps, named-object hidden returns and scene epochs, model identity changes,
staged/streaming LTX reference dependencies, and fast cache hits with concurrent mask scheduling.
Storage tests cover integrity, truncation, quota eviction, failed writes, bounded asynchronous copies and
simultaneous subprocess access. A generated encoder/mux test verifies draining writes on both success
and output failure.

On the RTX 5090, real kiyo inference over 96 generated frames produced identical all-frame hashes for
uncached, cold and warm runs. An interior erase with cached AI outputs also matched a complete fresh
edited render; warm runs executed zero AI clips. The uncontended edited comparison was about 0.426 s
cached versus 0.595 s uncached for that small generated workload. A second run after explicit pipeline
warmup also passed all output checks; its timings may overlap the separate LTX smoke and are not an
isolated performance comparison.

Real uncompiled LTX was also tested on generated 9-frame 512×512 crops, including an actual predecessor
reference: cache-hit outputs matched byte-for-byte, warm reads executed no model calls, and changing a
reference pixel caused a miss. Model loading/first inference are startup-heavy, so its smoke timings
are not whole-video speedup claims. Scripts: `benchmark_render_cache.py` and
`validate_ltx_render_cache.py` under `scripts/`. Neither accepts a personal-media input path or writes
restored media; reports contain hashes and timing only.

## Recovery checkpoints

**Save recovery checkpoints / 保存恢复检查点** is enabled by default for reviewed-mask, single-pass flat
restoration with AI clip caching enabled. **Recovery interval** defaults to 120 seconds of processing
time (10–3600 seconds), not 120 seconds of video. A safe completed-frame boundary is saved near that
interval; model startup and an in-progress AI clip can delay the first save. Short tests may only save
the terminal checkpoint. CLI controls are `--checkpoint-seconds 30` and `--no-checkpoints`.

An interrupted run resumes automatically when Start is pressed with the same source, cut, saved masks,
render settings, model and compatible renderer version. Readding the source after closing the app works
too; keep the same remembered cut and mask variant. Object names/colors, detection-only settings and
storage preferences do not invalidate restoration progress. Changed render content creates a separate
run; old unfinished recovery files are retained. These checkpoints recover a fixed run; edits to masks
or smoothing still use the ordinary AI cache and replay output rather than patching a completed prefix.

Files are stored beside the source in `<filename>.kukkiri-checkpoints/<run-id>/`, separately from
`<filename>.kukkiri-cache/`. Clearing caches keeps restoration recovery jobs. A job contains:

- Independently encoded H.264/HEVC segments for the completed prefix.
- Two generations of lossless current smoothing state: region RGB/alpha tensors, guides, hidden-object
  anchors, identity/epoch/expiry metadata and history order. The stabilizer normally caps history at
  128 MiB per generation; full-video float snapshots are not stored.
- Protected AI clips needed at the boundary or already computed ahead. Hard links are used when
  supported, with copies as fallback. Their survival does not depend on normal cache LRU eviction.
- Atomic, flushed, checksummed manifests and bounded numeric array files; no pickle or CUDA-context dumps.

Resume rebuilds the original mask plan, skips completed AI jobs, restores smoothing state, and
reconstructs crossing overlap contributions and LTX references from pinned clips. It does not reset
object continuity. This initial partial-resume path still decodes/scans the source prefix to rebuild
the plan; it skips prefix AI, blending and encoding. Terminal output that only needs remuxing has a
model/decoder-free retry path when source frame metadata matches. Encoding/audio assembly and output
verification must succeed before large recovery data is removed. Periodic encoder restarts can change
compressed bytes/rate control; exact comparisons are made before encoding, with frame counts and audio
checked independently.

New generations are published only after state and encoded segments are durable. A damaged newest
generation falls back to the previous valid one. If none remain valid, the run fails explicitly and keeps
the files. A failed checkpoint save also preserves the last durable generation. Optional final cleanup
failures retain data and log a warning rather than failing a verified output. Abandoned jobs can be
removed manually from their source-sibling folder when recovery is no longer needed.

The AI-cache budget excludes encoded recovery segments and state. Disk use is approximately the completed
compressed video prefix, plus two state generations and their pinned boundary clips, plus ordinary cache
usage. Completed jobs retain only a small marker when cleanup succeeds. Do not assume a fixed two-minute
source-video loss bound: the interval measures processing time and only committed boundaries survive.

Automatic detection, VR, whole-picture restoration, explicit split jobs, staged LTX, non-unit frame-repeat
timing and temporary repaired/transcoded decoder inputs are excluded initially; the log states when
checkpointing is unavailable. Existing split-job recovery remains available. Default reviewed single-pass
runs use continuous checkpointing instead of automatically splitting long videos at scene cuts.

**Check cache reuse** estimates ordinary AI clip reuse; it does not include recovery-output reuse. Start
logs `Recovery checkpoint resumed` and the durable frame boundary. Performance data includes
`checkpoint_frames_reused` and `checkpoint_clips_reused`; ordinary cache hits can be zero after clearing
that cache while protected recovery clips are still reused.
