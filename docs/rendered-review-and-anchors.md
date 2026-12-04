# Rendered review and appearance anchors

The mask editor can inspect a retained final composited render, overlay/edit its masks, and use an
approved object's visible texture as a persistent appearance reference. Tests use generated shapes
and deterministic CPU models. Neural/GPU visual quality still needs user evaluation.

## Cup partly covered by a bill

1. Give Cup and Bill separate named identities. Bring Bill to front. Keep Cup's full estimated
   silhouette under Bill, correcting its position/size with motion keys. Foreground ownership,
   not a shrinking visible-pixel bounding box, determines where Cup can actually be restored.
2. Render a short review through a good pre-coverage frame. Switch **Source / 原视频** to
   **Last rendered result / 已渲染结果**, choose the snapshot, turn off mask overlays if helpful,
   and inspect Cup. Select it, then **Keep this rendered appearance / 保留此帧的渲染外观**.
3. The anchor freezes final BGR pixels plus visible ownership from that render, even if current
   masks have since changed. Covered pixels are not approved as cup texture. The reference is
   embedded in the mask project; Save/reopen, linking fragments and Undo/Redo retain it.
4. Keep Cup active while partially covered; use hidden intervals only when the whole cup is hidden.
   Bill's foreground mask protects its pixels. The approved anchor is never automatically replaced
   by subsequent frames, partial visibility, reduced area or elapsed gap time.
5. When Cup reappears smaller, keep its identity and correct its full pose with motion keys.
   **Show anchor alignment / 预览锚点对齐** previews the same mapping on the current frame.
   Position/scale follow the full object extent. Downsampling is area-filtered and premultiplies
   alpha so colors from covered reference areas cannot bleed into visible cup texture.
6. Rerender. Strength defaults to 90%, can be 0–100%, and works independently of temporal smoothing.
   Approved appearance is applied after smoothing and saved into its history, so smoothing cannot
   override the anchor on first activation. Only current visible ownership and approved pixels
   receive it. There is no penalty just for the cup becoming smaller.

One anchor is stored per named object. Replacing it replaces the old reference; its source frame is
the new activation frame. It does not affect earlier frames. Scene cuts and **Start fresh restoration
here** stop an older anchor; choose a new reference in the new episode if wanted. Disable/remove does
not change masks. A reference chosen during partial coverage contains only its visible portion;
unseen parts still require generation when revealed.

This implementation aligns translation and bounding-box scale. It does not estimate rotation, surface
geometry, internal correspondence or new viewpoints. Shape animation changes the mask but does not
supply surface motion. Check alignment, lower strength or choose a new reference when pose changes
substantially. It preserves approved generated appearance, not known original detail. It blends after
model inference rather than conditioning LTX, so changing strength/reference does not invalidate
otherwise identical cached AI jobs. Blending/encoding still replays in order.

## Inspect, adjust, render and stop

**Rendered review / 渲染结果检查** is in the side panel. Select a snapshot; the selector under the
preview switches source/final result. Editing uses original source coordinates even with smaller
previews. Missing/evicted frames explicitly fall back to Source. At reduced export frame rates, a
result may represent an earlier sampled source frame; the actual frame number is shown. Set anchors
only on the actual sampled frame, in rendered view with alignment off, to avoid approving another
frame or a hypothetical alignment preview.
Use **Keep source FPS** for exports that must retain every source-frame correction.

Snapshots are historical results. The panel labels matching saved masks or an earlier snapshot;
export settings may differ. Comparing does not apply mask edits to cached pixels. Rerender after
editing. AI-cache reuse percentage remains the existing model-clip metric, not preview reuse.

Choose an inclusive **Render through source frame** and click **Render review through this frame**.
It saves the project without closing the editor, uses current export settings, starts at the review
period's beginning, and follows completed frames at source playback speed while waiting for new ones.
Uncheck **Follow rendered frames** to inspect elsewhere. Model preparation/the first AI batch can delay
the first available frame. Editing is locked while this subprocess runs.

**Stop review render** requests a stop after the current AI batch at a finalized frame. Published
previews and AI-cache results remain; the temporary review MP4 is discarded. Editing unlocks when the
render request finishes. A persistent log records errors. Review uses one GPU and disables automatic splitting
and encoded checkpoint resume to rebuild/display from the review start. Ordinary queue exports retain
configured checkpoint behavior. Stop does not interrupt an active model kernel or discard already
computed lookahead. Saving a review render does not mark the final queue export as finished.

**Model memory / 模型内存** retains one active phase's models in the open editor. With **Keep restoration
weights in GPU memory** enabled, compatible preview renders reuse the loaded model and its GPU engines;
already-warm LTX shapes skip warmup. **Keep detector loaded between scans** similarly retains a detector
and, with CUDA, its GPU resources. Confidence or frame-range changes do not rebuild the detector.
Switching detection/restoration phases releases the other worker, and closing the editor releases both.
Final queue exports remain separate processes.

**Eject GPU weights to system RAM** moves model tensors to RAM while preserving their original device
placement for the next request. CUDA graphs and TensorRT engine contexts are dropped and rebuilt when
needed. LTX's streamed CPU blocks stay on CPU when other tensors return to GPU; staged LTX parks its
weights in RAM during the primary pass. A CUDA runtime/context can remain after RAM ejection, so VRAM
need not reach zero. **Release all model memory (GPU + RAM)** terminates both workers and releases that
context too. These operations keep saved masks, anchors, AI cache and final preview frames.

The footer reports system-wide GPU load, VRAM used/total, CPU load and RAM used/total every two seconds;
it includes games and other applications. The same monitor is used on the home window. Displayed GB
values use binary GiB units. Per-panel CPU baselines prevent one panel's timer from skewing the other's.

## Storage and limits

Reviewed flat-video renders and editor review renders write final previews to:

`<source filename>.kukkiri-cache/rendered-preview-v1/<render-id>/`

This remains source-adjacent even when the AI cache is overridden. Frames are lossless PNGs of the
pre-encode final composite, with at most 1280×720 pixels by area (same aspect ratio; no upscaling).
They do not show codec artifacts or carry audio. Async writes retain at most two CPU frame buffers;
GPU frames are reduced before downloading when needed. Metadata records source identity, sampling,
mask digest and visible ownership for anchor capture. Atomic publication allows live reading. Corrupt
or absent data falls back to Source; optional cache errors do not fail restoration.

The per-source preview budget is 20% of the AI-cache budget, minimum 32 MiB and maximum 2 GiB,
in addition to AI-cache/checkpoint space. Oldest preview frames are evicted across snapshots; at most
16 empty historical records remain. A 20-second noisy 720p/30fps preview can approach 1.6 GiB;
compressible scenes use less. Hours of preview pixels are not retained at this budget. Approve early
anchors during a short review rather than assuming first frames survive long renders. AI-cache Clear
does not delete these previews, embedded anchors, source files or final outputs.

An anchor is a lossless RGBA crop, capped at 1024 pixels on its longest side, with dimensions validated
before codec allocation. It is embedded in portable mask JSON rather than an evictable preview file.
The renderer retains at most 32 MiB of reference tensors, separately from smoothing history. Static
references are included in checkpoint identity through mask data; stabilized final pixels remain in
the existing temporal checkpoint state.

Older AI caches and exports do not contain final previews. Render a review once to populate them;
eligible AI clips can still be reused. Automatic detection, VR, whole-picture mode and explicit
split-part exports do not populate this initial editor preview cache.
