# Incremental restoration cache: proposed design

Status: design only. This revision adds export-coverage preview and performance improvements; it does
not yet add a persistent rerender cache or claim that only edited frames are recomputed.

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

## Smallest useful implementation

Start with a lossless cache of AI clip outputs **before** overlap merge, smoothing and compositing.
Cache keys must cover the actual input crop pixels and geometry, frame sampling, model weights and
code/schema version, model route, inference/precision/batch policy, and LTX's actual reference pixels.
Use a bounded cache folder, atomic entries, validation and one clear-cache action. A bad/missing entry
is a cache miss. Existing detection masks and final encoded videos are not substitutes for this cache.

Rebuild the current render plan and look up each model job independently. Unchanged inputs reuse their
outputs. Run overlap merge and blending in order so the previous state is reconstructed exactly. This
avoids persisting a second state machine initially and never resumes from an incompatible old history.
The newly accelerated mask dilation reduces the cost of that replay.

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
and not necessarily the entire remaining video. Warm/cold render equivalence must be tested under a
fixed deterministic execution policy; cache hits retain the exact saved output bytes.

## When state checkpoints are justified

If blending replay is still a material cost in a warm-cache benchmark, add sparse checkpoints to the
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
