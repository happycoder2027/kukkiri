# Separate objects, fixed slots and layers

The reviewed-detection path can preserve instances whose boxes or masks overlap. It bypasses the
tracker's mask union, absorption and dip-filling steps. This changes grouping, not the detector model
or its upstream non-maximum suppression. If a model itself returns one connected blob, preserving
instances alone cannot reveal the true object boundary.

## Keep the number of identities small

In **Redetect a frame range / 重新检测指定帧区间**, choose the inclusive source-frame endpoints and
set **Persistent object slots in this range / 此区间的固定对象数量** before redetecting. `2` produces
only Object 1 and Object 2 for that scan range. Rename them Cup/Bill or other meaningful names.
Unused slots are present in the object dropdown and list, ready for painting. They have no mask and
do not restore pixels. A missed/hidden interval does not allocate another R region or interpolate
unseen masks. Existing slots are reacquired when detections return, including after long gaps.

This is a finite identity pool across the range, not merely a per-frame top-N display filter. Extra
proposals are omitted; the completion message reports their count and estimated-split frames. No
restoration/AI cache entry is generated solely because an empty slot exists. The cap is 1–32; `0`
means unlimited tracks. Fixed-slot mode automatically enables separate-instance grouping.

Partial redetection within a compatible existing slot group reuses its identities, names and layers,
while replacing mask edits in the selected interval. The editor combines internal time fragments of
one slot into one list row. Outside masks and saved originals remain available. Redetection still
replaces per-frame customization/anchors inside that interval; fixed identity alone does not preserve
an edited segmentation. Undo restores the prior state.

The association uses mask overlap, predicted motion and position. It is not semantic recognition or
a guarantee against identity swaps. Wrong counts, prolonged occlusion, identical objects and ambiguous
crossings can assign a proposal to the wrong slot. Inspect and correct the named masks; use existing
carry, motion keys and manual correction propagation to reduce repeated work.

## Separate a joined detection

- Disconnected islands can be assigned to separate slots during fixed-slot scanning. This is a
  geometric estimate; an object can itself have disconnected visible pieces.
- If two recently visible slots become one joined detector mask, recent masks seed a nearest-mask
  partition. This estimated boundary preserves the finite identities and is marked **Estimated split /
  估计拆分**, rather than being presented as a learned boundary.
- A single connected blob at the beginning supplies no independent seeds. The second slot remains
  empty. Select that slot, paint its silhouette and place its layer in front. The first object's
  overlapping pixels are then excluded by ownership; brush/erase on one named object stays locked
  to that object.
- **Split mask islands into object slots: this frame** splits a selected disconnected mask into
  currently empty slots, preferring existing identities. It never adds objects in fixed-slot mode.
  Touching silhouettes require manual painting. On animated masks this creates a motion key, so the
  neighboring key spans interpolate. Carry/animate the new object as needed; Undo is available.

## Layer order and annotation

Every named-object box has its name and **L#** annotation, including unselected boxes. Nearby labels
are stacked to reduce text overlap. The list and object picker show the same layer; named objects
do not use changing R numbers as their primary annotation. The brush badge includes its target layer.

**Object layer / 对象图层** uses 1 for the back and the largest number for the front. Set a number,
**Bring this object to front**, or **Send this object to back**. Moving one object shifts intervening
layers, preserving a distinct order across every fragment of each identity. Equal priorities in old
projects retain their former rendering order until an explicit layer edit normalizes the stack.

Boxes can overlap freely. Only actual overlapping mask pixels go to the front object; masks, IDs,
appearance anchors and restoration histories remain separate. The model crop can still include
surrounding context. Draw a moving object's full estimated silhouette underneath its occluder if
you need stable extent for appearance anchors. Layers describe compositing priority, not estimated
physical depth. Review that order when objects pass in front of one another.

The separate-instance and slot controls also work with the retained detector worker. Changing them,
the confidence threshold or the selected interval does not reload unchanged detector weights.
The one-shot CLI supports the same options:

```powershell
.\run-local.ps1 -Cli detect "input.mp4" -o "review.json" --start 10 --duration 5 --separate-instances --object-slots 2
```

Tests use generated masks/videos and CPU models only. They cover overlapping boxes/masks, long missing
intervals, seeded joined-mask partitioning, finite counts, partial rescan identity reuse, layer
ownership and portable save/reopen behavior.
