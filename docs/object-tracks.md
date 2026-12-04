# Named objects through overlap and hidden intervals

The detector still predicts mosaic regions. A merged detector blob does not reliably identify the two
moving objects inside it. A named object adds an explicit identity that the user can keep while painting
new masks, linking later detections, and marking occlusion intervals. No new model or weights are needed.

## Editing

Select ordinary masks, give the object a name and choose **New object / copy selected masks**. Creating
an object copies selected masks and leaves detector baselines available. With no ordinary masks selected,
it creates an empty object on the current frame. Uncheck ordinary regions for an object-only restoration;
otherwise unassigned detector pixels are still restored. Object IDs, colors, masks, priority and hidden
intervals persist in the existing mask sidecar. Saving does not rerun the detector.

Keep **Paint/draw into this object** enabled. Use **Redraw object mask: this frame** to discard the inherited
blob on one frame, then paint or draw the object's estimated extent. Continue with the same object selected
on later frames; rectangle/polygon drawing now updates this object instead of creating an unrelated region.
Painting/erasing targets the object even when another detector region covers the same pixels.

To reposition the active object's mask on this frame, press **M / Move mask** and drag inside its bounds.
**S** also moves the whole mask when dragged away from the yellow vertex handles. Irregular coverage,
holes and object identity are retained. Movement affects this frame only, clamps to the image bounds,
and supports live preview, Esc cancellation, Undo/Redo and Save. Carry or track the adjusted mask when
you want the correction applied to other frames.

For a second object, create a separate name/identity. Object extents can overlap. Last-created objects start
in front; **Bring this object to front** changes that object's priority throughout the project. The front
object owns shared pixels. Background detector masks have named-object coverage removed before scheduling,
and foreground ownership also clips blend edges to avoid duplicate restoration of overlap pixels.
The bounding box of the object's full defined extent controls the model crop; its currently visible mask
controls compositing. Define estimated whole extents during partial occlusion to avoid shrinking crops.
Per-frame foreground-order changes and automatic semantic segmentation are not implemented.

**F** carries the selected object mask forward without motion estimation. It now works on an untouched
automatic detection too: select it on a previous frame, press D, then F to apply it to the displayed frame.
Without navigation, F advances one frame. It retains the selected identity and preserves other regions;
an older edit on another region is not used. Ordinary brush corrections still carry only their additions
and erasures, preserving the destination detector mask. Whole-mask copies and named objects continue to
copy their full masks on repeated carries.

**Shift+F / Carry mask backward**
copies the selected object's mask to the preceding frame and moves there, retaining its identity. It also
works on an unedited ordinary detection, so you can fill a missed first frame from the next good frame.
If you select a mask and then navigate to an earlier frame, Shift+F applies its last visible mask to that
displayed frame instead. This works at the first review frame too; it does not skip the displayed target.
Repeat to continue backward within the review period; Undo reverses each copy. **Track corrections forward / backward**
propagates the whole named-object mask with existing CPU optical flow, replacing inherited detector blobs.
Explicit manual anchors are protected; unreliable motion, known cuts and hidden intervals stop propagation.
Add closer anchors when objects overlap or motion becomes ambiguous.

At a fully hidden interval, seek the first hidden frame and set the inclusive hidden end frame. Choose
**Hidden from current frame through end**. No object restoration jobs are scheduled for those frames.
To undo a visibility marking, use **Visible again: clear hidden interval** for the desired interval.
At reappearance, choose the same object and draw its new mask, or select ordinary detector fragments and
choose **Link selected masks to this object**. In the UI, first choose the existing named identity under
**Selected object**, then Ctrl-click the detector track(s) in the list and click **Link**. Linking absorbs
the selected tracks into one editable named-object region in the review period. Their separate ordinary
rows are removed in that period; outside-period masks are retained. It preserves explicit object edits,
missing/hidden frames and the target object ID. It does not interpolate across missing masks.
Undo restores the separate tracks, and the stored original-detection baseline is retained for Reset.
The status names the target and how many tracks were absorbed. The result is selected for object editing.

`R1/R2/...` are region labels, not persistent object names. Named-object labels put the object name first;
the tooltip explains their identity. Multiple period fragments can still have different R labels while
sharing a named identity. In projects saved with the older copy-based Link behavior, select the remaining
ordinary source rows and Link again to absorb them. Select both early and late source rows if both should
be represented only by the named object. **New object / copy selected masks** remains a copy operation;
Link is the operation that absorbs its selected source rows.
Different named objects cannot be merged or linked together. Ordinary **Merge** unions mask geometry;
object **Link** explicitly assigns later fragments to an existing identity.

An existing ordinary merged region can be the source for **New object / copy selected masks**, so prior
mask work can be reused. Merge is appropriate for fragments of the same physical object. Overlap alone
does not establish shared identity: keep separate moving objects in separate named tracks. Ordinary
merged regions have adjacent-frame continuity but do not have the named-object hidden-gap memory.

## Appearance reuse

Enable **Temporal smoothing** in export settings. An object's restored appearance uses its persistent ID,
including when separate visible episodes have different runtime tracks. Current and prior object bounding
boxes align translation and scale. A more complete recent reference is retained when a small visible
fragment precedes occlusion, so the fragment does not erase all useful appearance history.

Adjacent reuse is capped by the configured smoothing weight. A reference older than one processing frame
uses at most `min(weight, 0.65) * exp(-(age - 1) / max_gap)`, reduced further by scale change, prior visibility
and current visibility. The default age limit is 5 seconds; the editor accepts 0–120 seconds. Zero retains
ordinary adjacent-frame reuse but disables reconnection over missing processing frames. The history has an
aggregate 128 MiB bound shared with ordinary smoothing, so old references can be evicted earlier.

Known detector scene cuts partition object identities at runtime and block reconnection. Ordinary regions
also reset on the source-image cut heuristic; named objects trust the user's identity across appearance
changes until a known cut or memory expiry. Gaps are measured at the export processing frame rate.
No hidden pixels are generated or composited. LTX continues to process separate visible episodes normally;
only the postprocessing appearance reference crosses the gap. This is not model-state conditioning or a
learned object-tracking model. Rotation, deformation, illumination changes, inaccurate extents and changing
foreground order may need new masks or lower smoothing to avoid stale or misaligned texture.

The continuity strip aggregates all fragments with the same object ID. Green runs have visible masks,
amber marks a visible-run start, gray means no visible mask, red marks a known cut, and cyan dashes connect
eligible hidden gaps. The text names the object and the last/next visible frame. This is eligibility;
actual runtime weights depend on sampling, visibility, reference age and memory availability. Temporal log
statistics include `object_blended_frames`, `object_gap_reuses` and `object_mean_weight`.

## Redetection and reset

**Redetect review period — replace edits** reruns detection across the complete current review/cut period.
Fresh results replace all edits, exclusions, object assignments and hidden intervals inside that period.
The original-detection baseline is updated too. Outside masks stay intact. One Undo restores the previous
project; Save makes the replacement persistent. **Rerun detection: this frame** does the same for one frame.
**Reset interval to original masks** restores the saved original detections without inference. Its own
start/end times are independent of the review period. These operations do not modify source media.

## Generated validation

Run `scripts/generate_object_tracking_sample.py` with the checkout's Python. It creates a 72-frame, 24 fps,
320×192 geometric clip with two crossing objects, simulated detector merge/split masks and a fully hidden
Object A at frames 32–35. The adjacent mask project is ready to open in **Review masks**. All generated
media stay under ignored `test-videos/generated-objects/`.

The script injects alternating ±20-level noise into known clean textures and exercises the real crop blend
and appearance-memory code. At 90% smoothing, mean absolute visible-pixel error after the initial eight
frames decreased from 20.0000 to 2.8872 (85.56%). Ownership conflicts and hidden-object jobs were both zero;
ten nonadjacent reference reuses were recorded. This is a controlled simulated-restoration test, not a
benchmark of real AI restoration quality. Results are stored in
[`benchmarks/2026-12-03-objects.json`](benchmarks/2026-12-03-objects.json).

Regression tests cover destructive period replacement and Undo, save/load, locked object editing,
propagation and F carry without detector-blob reappearance, ownership clipping, split/reappearance links,
complete-reference retention, known scene boundaries, and the normal restoration stream with hidden gaps.
A CUDA parity test uses only small generated tensors and checks CPU/GPU agreement and history release.
No personal media is used for these checks.

Windows validation on 2026-12-03: the full regression run passed 509 tests with 9 skips. After the final
object-linking and selection refinements, the affected mask/editor/propagation/temporal suites passed
184 tests with 6 skips. Both explicit CUDA parity checks passed separately. The Chinese editor layout
and hidden-gap hint were also inspected using only the generated clip.
