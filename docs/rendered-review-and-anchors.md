# Rendered review and appearance anchors

The mask editor can inspect a retained final composited render, overlay/edit its masks, and use an
approved object's visible texture as a persistent appearance reference. Tests use generated shapes
and deterministic CPU models. Neural/GPU visual quality still needs user evaluation.

## 遮挡恢复后渐退（搅动的咖啡等动态纹理）

在遮挡前选一帧满意的**已渲染结果**，选中咖啡对象，打开 **渲染 → 外观锚点**，
点击 **保留此帧的渲染外观**，将 **锚点模式** 设为 **遮挡恢复后渐退**。
先试外观锚点强度 50–60%、**重新露出后的渐退时间** 1.0 秒；主窗口的时序平滑可继续使用。
新建锚点默认使用渐退模式；已有未指定模式的旧锚点保持原来的固定模式。

保持咖啡对象的完整轮廓，将纸币设为另一个靠前的对象。系统从已保存的蒙版和图层判断
哪些像素被遮挡，再在哪些帧重新露出。一直可见的部分不会被锚点覆盖；刚露出的部分
接回所选参考，然后以平滑曲线将锚点权重降到零。每一部分分别计时，完全遮挡后重现及
再次遮挡后重现也能重新触发。移动和缩小使用对象完整范围对齐。重新渲染才会更新缓存结果。

短期历史保存未叠加锚点的平滑结果，避免参考纹理反复反馈，渐退后仍停留在液面上。
它与当前结果和上一帧形成归一化混合；没有相邻有效历史的像素使用当前结果及锚点。
模式不依赖时序平滑开启，关闭平滑时只有当前结果与渐退参考两路。

这根据蒙版可见性判断遮挡，并非从原视频自动识别真实遮挡关系。丢失的蒙版同样按不可见
处理；画错的前景蒙版或变化的对象轮廓可能造成误触发。保留完整对象轮廓，按需补关键帧。
目前只对齐位置、大小，不能精确追踪液面内部变形、旋转或新视角；过强的参考仍可能产生
短暂贴图感。没有在锚点里出现过的部分继续正常生成。

渐退计时按原视频帧号和 FPS 计算，使用有界的低分辨率对象坐标网格，跳转预览、改变
采样步长、裁剪及检查点继续时保持一致。重建计时无需读取媒体或运行模型，不增加检查点
状态；修改渐退时间或强度可以复用输入未变的 AI 片段，但需重新合成/编码。
原有 **持续保留固定外观** 模式仍适用于杯身图案、标签等需要长期保持的外观。

锚点权重使用与原生蒙版相同思路的距离羽化：参考图自身的有效边缘、重新露出区域的
边缘会向内逐步过渡，相邻区域的渐退权重也会平滑。处理的是混合权重，不会模糊参考
纹理或把参考扩散到一直可见的区域、纸币前景或未获批准的参考像素。宽度随处理尺寸
自动调整，小对象会限制羽化宽度以保留内部纹理。预览对齐与实际渲染使用同一实现。
已有最终预览是旧快照，需要重新检查渲染；只改锚点融合不要求重新运行 AI。

## Cup partly covered by a bill

1. Give Cup and Bill separate named identities. Bring Bill to front. Keep Cup's full estimated
   silhouette under Bill, correcting its position/size with motion keys. Foreground ownership,
   not a shrinking visible-pixel bounding box, determines where Cup can actually be restored.
2. Render a short review through a good pre-coverage frame. Switch **Source / 原视频** to
   **Last rendered result / 已渲染结果**, choose the snapshot, turn off mask overlays if helpful,
   and inspect Cup. Select it, then **Keep this rendered appearance / 保留此帧的渲染外观**.
   For a continuously fixed printed texture, choose **Keep fixed appearance / 持续保留固定外观**.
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

The sidebar has five task pages, with the object/region list always visible above them. **Objects /
对象** contains names, layers, assignments and region duration. **Keyframes / 关键帧** contains
motion/shape keys, occlusion intervals and correction propagation. **Detect / 检测** contains model,
confidence, rescan and reset controls. **Render / 渲染** contains cached review, export coverage,
appearance anchors and history resets. **Project / 项目** contains mask variants and model-memory
controls. Each page retains its own scroll position. K opens the Keyframes page; rendering/detection
opens the corresponding task page. Groups do not require expanding or collapsing.

**Rendered review / 渲染结果检查** is on the Render page. Select a snapshot; the selector under the
preview switches source/final result. Editing uses original source coordinates even with smaller
previews. Missing/evicted frames explicitly fall back to Source. At reduced export frame rates, a
result may represent an earlier sampled source frame; the actual frame number is shown. Set anchors
only on the actual sampled frame, in rendered view with alignment off, to avoid approving another
frame or a hypothetical alignment preview.
Use **Keep source FPS** for exports that must retain every source-frame correction.

Snapshots are historical results. The panel labels matching saved masks or an earlier snapshot;
export settings may differ. Comparing does not apply mask edits to cached pixels. Rerender after
editing. AI-cache reuse percentage remains the existing model-clip metric, not preview reuse.

Seek the main playback slider to the desired inclusive end frame and click **Render review through
current cursor / 渲染检查片段至当前帧**. The endpoint is captured at click time, including on repeated
renders; there is no separate endpoint field that can disagree with the playback cursor.
It saves the project without closing the editor, uses current export settings, starts at the review
period's beginning, and follows completed frames at source playback speed while waiting for new ones.
**Follow rendered frames / 跟随已渲染帧播放** only moves the view and never changes the captured endpoint.
Uncheck it to inspect elsewhere. A successful followed render seeks to its requested endpoint when
finished, including when cached inference completes faster than playback. Warnings and missing-preview
endpoints remain in the final status and log instead of being overwritten by generic completion.
Model preparation/the first AI batch can delay
the first available frame. Editing is locked while this subprocess runs.

The **actual playback slider**, separate from the continuity/keyframe strip, colors a metadata-only
AI-cache estimate through the current cursor: **green** = estimated model-cache reuse, **red** = new
inference, **yellow** = uncertain, **gray** = no AI mask or outside the requested interval. The compact
caption counts processing frames; reduced-rate output can represent multiple source frames. Moving
the cursor or editing invalidates old colors immediately and recomputes after a short idle delay in
a background CPU thread. No source video is decoded and no models/GPU are loaded for this estimate.
Runtime input validation can change actual hits. Altering the endpoint can change the final AI window
and its cache eligibility even if its masks did not change.

Green describes **AI inference**, not reuse of an encoded/final blended prefix. Review still replays
source decoding, compositing, temporal history and encoding from the review start. Changing masks,
layers, anchors or smoothing can affect later blending even while model clips remain reusable; the
color bar must not be interpreted as a guarantee that every green frame is copied unchanged.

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
Live index readers and writers use a short interprocess lock around index reading/replacement, plus
bounded writer retries for transient Windows sharing violations. GUI polls skip a busy index rather
than waiting for the entire write retry budget. AI-plan metadata/header probes likewise share the
AI-cache writer lock so estimates cannot prevent plan publication on Windows.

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
