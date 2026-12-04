# Position and size keys

Mask animation is separate from copying a mask with F. Position and bounding-box size interpolate
linearly between explicit motion keys; the mask's irregular shape and holes are resized with it. The
same region/object identity is retained. No optical-flow estimate or model download is needed.

1. Select a visible mask and press **K / 添加 / 更新运动关键帧** to set its first key.
2. Jump several frames ahead or backward, then press **K** again. It copies the nearest existing
   animation pose to this new endpoint, including when there was no detector mask on that frame.
   If you selected a mask and navigated before creating the first key, K seeds both the departure
   frame and the displayed frame.
3. Use **M** to drag the endpoint to the right position. Use **T / 移动 / 缩放蒙版**, then drag a yellow
   corner to resize the actual mask. Inside the box, T also moves it. Width and height can change
   independently. Changes at an animated frame update a key rather than filling a rectangle.
4. Scrub between the keys. Those frames use interpolated position and size. Moving, resizing or painting
   an intermediate frame adds an explicit key there, so it refines the two neighbouring intervals.
   K can also insert a key without changing its current pose.
5. Motion keys appear in **Mask keyframes** as **运动关键帧** entries. Double-click an entry to seek.
   Select it and use **Delete keyframe** or focus that list and press Delete to remove the key.
   Undo/Redo and Save/reopen retain the complete animation.

The editor says whether the displayed frame is an endpoint or an interpolated frame, and names the
two neighbouring keys. Intermediate frames are evaluated when needed rather than storing hundreds of
generated masks. Outside the first/last motion keys, pre-existing masks keep their original behaviour.
Adding another key extends the animation; there is no automatic extrapolation outside its endpoints.

**Remove animation; restore original masks** removes motion keys and restores the region's pre-animation
range and underlying masks. Edits made while animation is enabled belong to its keys. Other regions
are not changed. Fresh period redetection or reset replaces animation inside that interval, while
outside pieces keep their rendered motion. Explicit known scene cuts cannot be bridged by new keys.

The interpolation models translation and scale. It does not infer rotation, deformation, occlusion or
semantic identity. A changed brush silhouette becomes the template at that key and is used until the
next key; this is not a smooth contour-morphing algorithm. Add closer keys for complex motion. Named
objects still use their hidden intervals and foreground priority. Optical-flow propagation is disabled
for an animated region to avoid two conflicting motion sources; remove its animation first to use it.
F/Shift+F follow the **Carry mode** dropdown. Exact-mask copies record another motion key using the
copied pose; Correction only applies the drawing/erasing patch to the destination and records that key.
Motion keys need a nonempty silhouette; use named-object hidden intervals for full occlusion.
The whole-silhouette redraw button is disabled during animation; T and brush edits still update keys.
Remove animation first when you want to clear and restart the silhouette. Underlying pre-animation
brush/shape entries are hidden in the key list while motion keys override their interval.

## Object controls

Delete on the canvas or region list removes the active ordinary region, or all pieces of the active
named object. Undo restores it. Delete inside a text input edits text; Delete in the keyframe list
removes that keyframe. Right-click either the canvas or region list for Delete and, on a named object,
Rename. The **Object name / 对象名称** field and **Rename object / 重命名对象** button rename every piece
of that identity while keeping masks, IDs and colour. Blank names are ignored.

Right-click now opens the object menu in brush mode too. **Alt+right-click** temporarily erases; right-click
still finishes an in-progress polygon. Unfocused spin boxes and dropdowns forward the wheel to their
scrolling panel. Click/focus an input before deliberately changing it with the wheel.

## Generated test clip

Run `scripts/generate_motion_key_sample.py` with the local runtime. It creates
`test-videos/generated-motion/generated-motion-source.mp4`, its editable mask sidecar, and an overlay
video. The 72-frame geometric object moves and grows between two keys; 70 intermediate frames are
evaluated with zero bounding-box error against the independently calculated path. No personal media
or restoration model is used. Unit/editor tests also cover holes, reverse key placement, intermediate
edits, known cuts, reset, all-frame scheduling, save/reload, menus, renaming, deletion and wheel focus.

Windows validation on 2026-12-03: the full regression run passed 552 tests with 9 skips. The final
editor/motion checks passed 109 tests after the last UI refinements. Both explicit CUDA parity tests
passed separately. The Chinese layout was inspected using only the generated geometric clip.

Brush sessions now seed from effective visible coverage, including forwarded full-mask records outside
an animation's key range. Previously, such a record could have no detector-only base; clearing its brush
layers lost the loaded coverage at commit. Save/reopen tests verify preview/commit equality, additions,
navigation, Undo/Redo and another save for ordinary, animated and out-of-span forwarded masks.
