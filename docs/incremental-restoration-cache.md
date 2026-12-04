# Incremental restoration cache

The first implementation is available for normal flat-video restoration. It caches lossless AI clip
outputs before refinement, overlap merging, smoothing and compositing. It is enabled by default with
a 10 GiB budget. VR and whole-picture restoration currently bypass it.

## Using the cache

In Advanced settings, leave **Reuse restored AI clips** enabled. Process once, edit and save masks,
then process the video again. Finished rows can use **Queue again** to retain their cut ranges and
masks. Unchanged model jobs reuse cached output. The normal final video is regenerated.

**Render cache budget** controls shared disk usage; **Clear render cache** removes managed AI clips
without removing masks, source files or exported videos. On Windows the default folder is
`%LOCALAPPDATA%\kukkiri\render-cache`. `KUKKIRI_RENDER_CACHE_DIR` can override it. CLI equivalents:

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
Unavailable storage or a corrupt entry falls back to normal inference. Storage uses validated, bounded,
lossless raw or zlib payloads, atomic writes and cross-process locking. Least-recently-used entries are
evicted to stay within the selected budget. Publication is asynchronous with at most two owned clips
queued; accepted writes drain on success and failure. The format never unpickles Python objects.

Decoding, model loading/warmup, refinement, blending, audio handling and video encoding still run.
This is AI clip reuse, not MP4 patching or a persisted per-frame blending-state cache.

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

## When state checkpoints are justified

Sparse persisted blending-state checkpoints are not implemented in this first version. If blending replay
remains a material cost in warm-cache measurements, checkpoints can be added to the
compositing stage, preferably at clip/scene boundaries. Resume from the newest valid checkpoint before
the first changed contribution, not simply before the frame where the user brushed.

Each checkpoint must losslessly retain previous restored region tensors and alpha, coordinate/frame
metadata, source guide history, named-object/reference histories and expiration/layer/epoch metadata.
Reconstruct overlap accumulators from cached AI clips intersecting the resume boundary; saving only the
previous displayed RGB frame loses information. LTX model references remain separate dependencies.

Bind checkpoints to the exact unchanged render prefix and compatible settings/schema. Per-object
checkpoints can avoid advancing an unrelated object, but shared-pixel dependencies must still be
resolved. Stop invalidation at a real dependency reset or a validated identical state, not at an arbitrary
number of frames or an assumed small residual smoothing weight.

Acceptance tests should cover no-change rerenders, interior paint/erase, motion keys, crop changes,
overlap, hidden-object return, scene cuts, changed settings/models/source, corrupt cache entries and
memory/disk limits. Compare incremental output and restored starting states against a complete render.
Per-frame float-state snapshots and a dependency database are unnecessary for the first implementation.
