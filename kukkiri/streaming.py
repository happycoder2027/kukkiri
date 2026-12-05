from __future__ import annotations

import os
import queue
import time

import numpy as np

from kukkiri import limits
from kukkiri.constants import RESTORE_CROP_SIZE
from kukkiri.device import cuda_record, cuda_stream, gpu_lock, on_stream
from kukkiri.geometry import (
    CLIP,
    SEAM,
    ClipCanvas,
    blend_mask,
    build_clip_canvas,
    build_clip_canvas_gpu,
    build_fixed_canvas_gpu,
    fixed_canvas_layout,
    keep_lead,
    lead_canvas,
    mosaic_block,
    seam_weights,
    uncanvas_frame,
    _region_under,
)
from kukkiri.tracker import Track

CANVAS_SIZE = RESTORE_CROP_SIZE

__all__ = ["CANVAS_SIZE", "ClipCanvas", "JobSource", "SpanEmitter", "restore_stream", "uncanvas_frame"]


class SpanEmitter:

    def __init__(self, clip: int = CLIP, seam: int = SEAM, min_length: int = 1):
        self.clip, self.seam, self.min_length = clip, seam, min_length
        self._next: dict[int, int] = {}

    def next_start(self, tr: Track) -> int:
        return self._next.get(tr.track_id, tr.start)

    def end(self, tr: Track, s: int) -> int:
        """The last frame of the clip starting at ``s``.

        After a track's first clip, clips sit on one grid for every track
        (starting every clip-seam frames from frame 0). A track that starts
        elsewhere, such as after an edit splits it, then has the same later
        clips as before and reuses their cached AI results. The first clip
        reaches a seam into the grid: 13 to 96 frames.
        """
        stride = self.clip - self.seam
        if tr.track_id in self._next or s % stride == 0:
            return s + self.clip - 1
        return (s // stride + 1) * stride + self.seam - 1

    def poll(self, tr: Track, confirmed: int) -> list[tuple]:
        jobs = []
        if confirmed - tr.start + 1 < self.min_length:
            return jobs
        while True:
            s = self.next_start(tr)
            e = self.end(tr, s)
            if confirmed <= e:
                return jobs
            sp = list(range(s, e + 1))
            jobs.append((e, tr, sp, seam_weights(sp, tr.track_id in self._next, True, self.seam)))
            self._next[tr.track_id] = e + 1 - self.seam

    def close(self, tr: Track) -> list[tuple]:
        s = self.next_start(tr)
        has_parent = tr.track_id in self._next
        self._next.pop(tr.track_id, None)
        e = min(self.end(tr, s), tr.end)
        sp = list(range(s, e + 1))
        return [(e, tr, sp, seam_weights(sp, has_parent, False, self.seam))]


def _accumulate_job_gpu(track: Track, sp, wts, cc, restored, scale, acc: dict, start_frame=0) -> None:
    import torch.nn.functional as F

    for k, fi in enumerate(sp):
        if fi<start_frame: continue
        w = wts.get(fi, 0.0)
        if w <= 0:
            continue
        top, left = cc.pads[k]
        th, tw = cc.sizes[k]
        x0, y0, x1, y1 = cc.rects[k]
        if cc.fish:
            from kukkiri.vr import from_canvas

            crop = from_canvas(restored[k], cc.rects[k], cc.fish[k], cc.eye)
        else:
            crop = restored[k, top * scale : (top + th) * scale, left * scale : (left + tw) * scale]
            crop = crop.permute(2, 0, 1)[None].float()
            if x1 - x0 > crop.shape[-1]:
                crop = F.interpolate(crop, size=(y1 - y0, x1 - x0), mode="bicubic", align_corners=False)[0]
            else:
                crop = F.interpolate(crop, size=(y1 - y0, x1 - x0), mode="area")[0]
        key = (track.track_id, fi)
        rect = cc.rects[k]
        if key not in acc:
            acc[key] = (w * crop, w, rect)
            continue
        s, tot, old = acc[key]
        if old == rect:
            acc[key] = (s + w * crop, tot + w, old)
            continue
        u = (min(old[0], rect[0]), min(old[1], rect[1]), max(old[2], rect[2]), max(old[3], rect[3]))
        s2 = crop.new_zeros((3, u[3] - u[1], u[2] - u[0]))
        t2 = crop.new_zeros((1, u[3] - u[1], u[2] - u[0]))
        for r, add, wt in ((old, s, tot), (rect, w * crop, w)):
            ys, xs = slice(r[1] - u[1], r[3] - u[1]), slice(r[0] - u[0], r[2] - u[0])
            s2[:, ys, xs] += add
            t2[:, ys, xs] += wt
        acc[key] = (s2, t2, u)


MATCH_MEAN_CAP = 5.0
MATCH_MEAN_BLOCKS = 5.0


def _gauss(x, sigma: float):
    import torch
    import torch.nn.functional as F

    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _match_local_mean(crop, region, valid, sigma: float):
    import torch
    import torch.nn.functional as F

    h, w = crop.shape[-2:]
    step = max(1, int(round(sigma / 4)))
    small = (max(1, -(-h // step)), max(1, -(-w // step)))
    wgt = torch.ones_like(crop[:1]) if valid is None else valid.to(crop.dtype)
    diff = F.interpolate(((crop - region) * wgt)[None], size=small, mode="area")
    den = F.interpolate(wgt[None], size=small, mode="area")
    field = _gauss(diff, sigma / step) / _gauss(den, sigma / step).clamp_min(1e-3)
    field = field.clamp(-MATCH_MEAN_CAP, MATCH_MEAN_CAP)
    return crop - F.interpolate(field, size=(h, w), mode="bilinear", align_corners=False)[0]


def _match_mean_blocks() -> float:
    try:
        return max(0.0, float(os.environ.get("KUKKIRI_MATCH_MEAN", MATCH_MEAN_BLOCKS)))
    except ValueError:
        return MATCH_MEAN_BLOCKS


def _blend_frame_gpu(fi: int, tracks: "list[Track]", acc: dict, frame: np.ndarray, frame_hw, temporal=None, anchors=None) -> bool:
    import torch

    touched = False
    if temporal is not None and temporal.fi!=fi:
        temporal.begin_frame(fi, frame)  # Snapshot source guidance before any mask is composited.
    block = mosaic_block(frame_hw[0])
    sigma = _match_mean_blocks() * block
    cover = None
    def stabilize(tr,crop,alpha,rect):
        anchor=tr.appearance_anchors.get(fi) if tr.object_id else None
        finalize=(lambda value:anchors.apply(anchor,value,alpha,rect,tr.object_boxes.get(fi,tr.boxes[fi]),frame_hw=frame_hw)) if anchors is not None and anchor else None
        if temporal is not None:
            if tr.object_id:
                return temporal.apply_object((tr.object_id,tr.object_epoch),crop,alpha,rect,
                    tr.object_boxes.get(fi,tr.boxes[fi]),tr.object_max_gap,finalize=finalize,
                    short_history=bool(anchor and anchor.get('mode')=='recovery'))
            result=temporal.apply(tr.track_id,crop,alpha,rect)
            if tr.boxes and fi>=tr.end: temporal.forget(tr.track_id)
            return result
        return finalize(crop) if finalize is not None else crop
    for tr in tracks:
        key = (tr.track_id, fi)
        if key not in acc:
            continue
        s, tot, rect = acc.pop(key)
        x0, y0, x1, y1 = rect
        fix = fi in tr.ltx_frames
        m = _blend_alpha(tr, fi, rect, frame_hw, s.device)
        if tr.boxes and fi >= tr.end:
            tr._blend_cache = None  # Staged plans may retain completed tracks.
        valid = None
        if isinstance(tot, torch.Tensor):
            crop = s / tot.clamp_min(1e-6)
            valid = tot > 0
            m = m * valid
        else:
            crop = s / max(tot, 1e-6)
        w = tr.fade.get(fi)
        if w is not None:
            c = cover[:, y0:y1, x0:x1] if cover is not None else torch.zeros_like(m[:1])
            m = m * (w + (1.0 - w) * (1.0 - c))
        elif any(fi in t.fade for t in tracks):
            if cover is None:
                cover = torch.zeros((1, *frame_hw), device=s.device)
            cover[:, y0:y1, x0:x1] = torch.maximum(cover[:, y0:y1, x0:x1], m[:1])
        if isinstance(frame, torch.Tensor):
            region = frame[y0:y1, x0:x1].permute(2, 0, 1).float()
            if fix and sigma > 0:
                crop = _match_local_mean(crop, region, valid, sigma)
            crop=stabilize(tr,crop,m,rect)
            frame[y0:y1, x0:x1] = (region * (1.0 - m) + crop * m).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)
            touched = True
            continue
        region = torch.from_numpy(np.ascontiguousarray(frame[y0:y1, x0:x1])).to(crop.device).permute(2, 0, 1).float()
        if fix and sigma > 0:
            crop = _match_local_mean(crop, region, valid, sigma)
        crop=stabilize(tr,crop,m,rect)
        out = (region * (1.0 - m) + crop * m).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()
        frame[y0:y1, x0:x1] = out.cpu().numpy()
        touched = True
    return touched


def _blend_alpha(track, frame, rect, frame_hw, device):
    """Reuse an identical blend mask, retaining only one entry per track.

    Snapshots detect in-place edits as well as replacement masks. The returned
    tensor is read-only; per-frame fade/overlap weights are applied separately.
    """
    import torch

    mask = track.masks.get(frame)
    erased = getattr(track, "erase_masks", {}).get(frame)
    key = (tuple(rect), tuple(frame_hw), track.mask_padding, str(device),track.object_id)
    cache = getattr(track, "_blend_cache", None)
    def same(a, b):
        return a is b or (a is not None and b is not None and np.array_equal(a, b))
    if cache is not None and cache[0] == key and same(cache[1], mask) and same(cache[2], erased):
        cuda_record(cache[3])
        return cache[3]
    alpha = blend_mask(mask, rect, frame_hw, track.mask_padding,device=device)
    if track.object_id and mask is not None:
        alpha*=(_region_under(mask,rect,frame_hw)>.5)[...,None]
    if erased is not None:
        alpha[_region_under(erased, rect, frame_hw) > .5] = 0
    result = torch.from_numpy(alpha).to(device).permute(2, 0, 1)
    track._blend_cache = (key, None if mask is None else mask.copy(),
                         None if erased is None else erased.copy(), result)
    return result


class JobSource:

    def __init__(self, n_frames: int, maxsize: int = 0, *,resume_frame=0):
        import queue
        import threading

        self.q: queue.Queue = queue.Queue(maxsize)
        self.lock = threading.Lock()
        self.pending = np.zeros(n_frames, np.int32)
        self.by_frame: dict[int, list[Track]] = {}
        self.frontier = 0
        self.n_jobs = 0
        self.aborted = False
        self.resume_frame=resume_frame
        self.geometry_low=max(0,resume_frame-2*CLIP)

    def put(self, job: tuple) -> None:
        _, tr, sp, _ = job
        if self.resume_frame and sp[-1]<self.resume_frame:
            import copy
            tr=copy.copy(tr); tr.boxes=dict(tr.boxes)
            tr.masks={}; tr.erase_masks={}; tr.object_boxes={}; tr.appearance_anchors={}
            job=(job[0],tr,sp,job[3])
        with self.lock:
            for fi in sp:
                if fi<self.resume_frame: continue
                self.pending[fi] += 1
                lst = self.by_frame.setdefault(fi, [])
                if tr not in lst:
                    lst.append(tr)
        self.n_jobs += 1
        if not self._put(job):
            raise RuntimeError("the restore stopped")

    def advance(self, frontier: int) -> None:
        self.frontier = max(self.frontier, frontier)

    def close(self, n_frames: int) -> None:
        self.frontier = n_frames
        self._put(None)

    def abort(self) -> None:
        self.aborted = True

    def _put(self, item) -> bool:
        while not self.aborted:
            try:
                self.q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False


def routes_to_ltx(tr, sp, min_size: float, frame_h: int) -> bool:
    sides = [max(b[2] - b[0], b[3] - b[1]) for b in (tr.boxes.get(i) for i in sp) if b is not None]
    return bool(sides) and max(sides) >= min_size * frame_h


class StreamStalled(RuntimeError):
    pass


IDLE_GB = 3
IDLE_TIGHT = 0.8
IDLE_EVERY_S = 30.0
IDLE_CHECK_S = 5.0
_idle_last = [0.0, 0.0]


def _hand_back_idle() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.memory_reserved() - torch.cuda.memory_allocated() <= IDLE_GB * 2**30:
        return
    now = time.monotonic()
    if now - _idle_last[0] < IDLE_EVERY_S or now - _idle_last[1] < IDLE_CHECK_S:
        return
    _idle_last[1] = now
    share = limits.torch_share(limits.gpu_memory_cap()) * 2**30
    if 0 < share < torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory:
        used, budget = torch.cuda.memory_reserved(), share
    else:
        free, total = torch.cuda.mem_get_info()
        used, budget = total - free, total
    if used < IDLE_TIGHT * budget:
        return
    _idle_last[0] = now
    torch.cuda.empty_cache()

def restore_stream(source: JobSource, frames, restorer, sink, min_ahead: int = 2 * CLIP, temporal_smoothing: float = 0.,
                   *,clip_cache=None,cache_namespace=None,cache_history=None,checkpoint=None,stop_requested=None,
                   small_object_boost=False) -> set[int]:
    pending, by_frame = source.pending, source.by_frame
    frame_hw = getattr(frames, "hw", None) or frames[0].shape[:2]
    acc: dict = {}
    resume_frame=checkpoint.resume_frame if checkpoint is not None else 0
    touched: set[int] = checkpoint.touched if checkpoint is not None else set()
    nxt = resume_frame
    temporal = None
    from kukkiri.appearance_anchor import AnchorRenderer
    anchors=AnchorRenderer()
    if temporal_smoothing:
        from kukkiri.temporal import TemporalStabilizer
        temporal = TemporalStabilizer(temporal_smoothing)
        if checkpoint is not None and checkpoint.state.get('temporal') is not None:
            temporal.load_state(checkpoint.state['temporal'],device=getattr(frames,'device',None) or getattr(restorer,'device','cpu'))

    import time as _time

    tstats: dict = {
        "primary_s": 0.0,
        "ltx_s": 0.0,
        "primary_clips": 0,
        "ltx_clips": 0,
        "q2_wait": 0.0,
        "accumulate": 0.0,
        "flush": 0.0,
        "blend": 0.0,
        "sink": 0.0,
        "frames": 0,
        "groups": {},
    }
    from kukkiri import reuse
    tstats['reuse']=reuse.empty()
    release = getattr(frames, "release", None)

    import torch

    def flush() -> None:
        nonlocal nxt
        while not err and nxt < source.frontier and pending[nxt] == 0:
            f = frames[nxt]
            if isinstance(f, torch.Tensor):
                cuda_record(f)
            t0 = _time.time()
            with source.lock:
                trs = by_frame.pop(nxt, ())
            if temporal is not None and (trs or temporal.object_limits):
                temporal.begin_frame(nxt,f)
            elif temporal is not None:
                temporal.clear()
            if trs and _blend_frame_gpu(nxt, sorted(trs, key=lambda t: (t.object_layer,nxt in t.fade, getattr(t,'render_start',t.start), t.track_id)), acc, f, frame_hw, temporal, anchors):
                touched.add(nxt)
            t1 = _time.time()
            sink(nxt, f)
            tstats["blend"] += t1 - t0
            tstats["sink"] += _time.time() - t1
            tstats["frames"] += 1
            if release is not None:
                release(nxt)
            nxt += 1
            if resume_frame: source.geometry_low=nxt
            if checkpoint is not None: checkpoint.after_frame(nxt,temporal,touched)
            if stop_requested is not None and stop_requested():
                if checkpoint is not None: checkpoint.after_frame(nxt,temporal,touched,force=True)
                from kukkiri.render_preview import PreviewStopped
                raise PreviewStopped('Review render stopped; completed preview frames and AI cache were kept')

    import queue
    import threading

    refiner = getattr(restorer, "refiner", None)
    device = getattr(frames, "device", None) or getattr(restorer, "device", "cuda")
    q1: queue.Queue = queue.Queue(maxsize=2)
    q2: queue.Queue = queue.Queue(maxsize=2)
    err: list[BaseException] = []

    def refine_stage() -> None:
        try:
            stream = torch.cuda.Stream() if torch.cuda.is_available() else None
            while not err:
                try:
                    item = q1.get(timeout=1)
                except queue.Empty:
                    continue
                if item is None:
                    while not err:
                        try:
                            q2.put(None, timeout=5)
                            return
                        except queue.Full:
                            continue
                    return
                tr, sp, wts, cc, restored = item
                scale = 1
                if refiner is not None:
                    with torch.cuda.stream(stream):
                        restored = refiner.refine_clip(restored, to_numpy=False)
                        stream.synchronize()
                    scale = refiner.scale
                else:
                    with on_stream(stream):
                        restored = torch.from_numpy(restored).to(device)
                        if stream is not None:
                            stream.synchronize()
                while not err:
                    try:
                        q2.put((tr, sp, wts, cc, restored, scale), timeout=5)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            err.append(e)
            try:
                q2.put(None, timeout=1)
            except queue.Full:
                pass

    def tail_stage() -> None:
        try:
            with cuda_stream(priority=-1):
                while True:
                    t0 = _time.time()
                    try:
                        item = q2.get(timeout=0.2)
                    except queue.Empty:
                        tstats["q2_wait"] += _time.time() - t0
                        if err:
                            return
                        flush()
                        continue
                    tstats["q2_wait"] += _time.time() - t0
                    if item is None or err:
                        if torch.cuda.is_available():
                            torch.cuda.current_stream().synchronize()
                        return
                    tr, sp, wts, cc, restored, scale = item
                    cuda_record(restored)
                    t0 = _time.time()
                    _accumulate_job_gpu(tr, sp, wts, cc, restored, scale, acc,start_frame=resume_frame)
                    tstats["accumulate"] += _time.time() - t0
                    with source.lock:
                        for fi in sp:
                            if fi>=resume_frame: pending[fi] -= 1
                    t0 = _time.time()
                    flush()
                    tstats["flush"] += _time.time() - t0
        except BaseException as e:
            err.append(e)

    stall_s = float(os.environ.get("KUKKIRI_STALL_S", "900")) / limits.gpu_time()
    stop_watch = threading.Event()

    def watchdog() -> None:
        from kukkiri import health

        last, since = -1, _time.time()
        tick = since
        health.start_heartbeat()
        while not stop_watch.wait(5):
            if err:
                return
            now = _time.time()
            if now - tick > 60:
                since += now - tick
            tick = now
            health.set_progress("restoring frame", nxt, len(frames))
            if nxt != last:
                last, since = nxt, _time.time()
            elif _time.time() - since > stall_s:
                import faulthandler
                import sys

                msg = (
                    f"restore stalled: no frame finished for {stall_s:.0f} s at frame {nxt} (frontier "
                    f"{source.frontier}, decoded {getattr(frames, 'decoded', '?')}, frames {len(frames)})"
                )
                if sys.stderr is not None:
                    print(msg + "; memory: " + health.sample() + "; thread stacks follow", file=sys.stderr, flush=True)
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                err.append(StreamStalled(msg))
                return

    threads = [threading.Thread(target=refine_stage, daemon=True), threading.Thread(target=tail_stage, daemon=True)]
    for th in threads:
        th.start()
    threading.Thread(target=watchdog, daemon=True).start()
    B = max(1, int(os.environ.get("KUKKIRI_PRIMARY_BATCH", "8")))
    if hasattr(restorer, "graph_batch"):
        restorer.graph_batch = B

    max_ahead = max(
        min_ahead, int(float(os.environ.get("KUKKIRI_FRAME_BUDGET_GB", "6")) * 2**30 // (frame_hw[0] * frame_hw[1] * 3))
    )

    ltx = getattr(restorer, "ltx", None)

    leads: dict[tuple, dict] = {}
    lead_keys={}

    def large(tr, sp) -> bool:
        return routes_to_ltx(tr, sp, restorer.ltx_min_size, frame_hw[0])

    def run_group(group) -> None:
        from kukkiri.render_identity import lookup
        from kukkiri.geometry import clip_canvas_layout
        skipped={k for k,job in enumerate(group) if job[2][-1]<resume_frame}
        for k in skipped: reuse.record(tstats['reuse'],group[k][2],'checkpoint')
        if len(skipped)==len(group): return
        first_active=next(k for k in range(len(group)) if k not in skipped)
        _bcc = (
            build_clip_canvas_gpu
            if getattr(frames, "device", None) is not None or isinstance(frames[group[first_active][2][0]], torch.Tensor)
            else build_clip_canvas
        )
        if small_object_boost:
            from kukkiri.small_objects import build as _bcc,layout as clip_canvas_layout
        to_ltx = [ltx is not None and large(tr, sp) for _, tr, sp, _ in group]
        ccs, outs = [None] * len(group), [None] * len(group)
        small = [k for k, t in enumerate(to_ltx) if not t]
        active_small=[k for k in small if k not in skipped]
        if active_small:
            keys={}
            for slot,k in enumerate(small):
                if k in skipped: continue
                _,tr,sp,wts=group[k]
                builder,primary_layout=_bcc,clip_canvas_layout
                if getattr(tr,'force_zoom',1.)>1:
                    from kukkiri.small_objects import build as builder,layout as primary_layout
                length=len(group[k][2])
                peers=[i for i in small if len(group[i][2])==length]
                policy={'group_size':len(small),'slot':slot,'length_group_size':len(peers),
                        'length_slot':peers.index(k),'primary_batch':B}
                saved=None
                if checkpoint is not None and resume_frame:
                    ccs[k]=primary_layout(tr,sp,frame_hw,CANVAS_SIZE)
                    saved=checkpoint.lookup(tr.track_id,ccs[k],'primary',CANVAS_SIZE)
                if saved is not None:
                    record,outs[k]=saved; keys[k]=record['key']; policy=record['spec'].get('group_policy')
                    tstats['checkpoint_clips_reused']=tstats.get('checkpoint_clips_reused',0)+1
                    reuse.record(tstats['reuse'],sp,'checkpoint')
                else:
                    ccs[k]=builder(tr,sp,frames,CANVAS_SIZE)
                    keys[k],outs[k]=lookup(clip_cache,cache_namespace,ccs[k],'primary',restorer,group_policy=policy)
                    reuse.record(tstats['reuse'],sp,'cache' if outs[k] is not None else 'generated')
                if cache_history is not None: cache_history.record(ccs[k],'primary',keys[k],group_policy=policy,job_id=tr.track_id)
            misses=[k for k in active_small if outs[k] is None]
            token = limits.begin()
            started = _time.perf_counter()
            try:
                if misses:
                    # Keep the original execution batch/slot layout on partial
                    # misses. Rebatching just misses may change FP16/TRT results.
                    with gpu_lock():
                        template=ccs[misses[0]].crops
                        inputs=[]
                        for k in small:
                            if k not in skipped and ccs[k].crops is not None: inputs.append(ccs[k].crops)
                            else:
                                shape=(len(group[k][2]),CANVAS_SIZE,CANVAS_SIZE,3)
                                inputs.append(torch.zeros(shape,dtype=template.dtype,device=template.device)
                                              if isinstance(template,torch.Tensor) else np.zeros(shape,np.uint8))
                        if hasattr(restorer, "restore_canvases"):
                            res = restorer.restore_canvases(inputs)
                        else:
                            res = [restorer.restore_canvas(value) for value in inputs]
                    for k,r in zip(small,res):
                        if k in misses:
                            outs[k]=r
                            if keys[k] is not None: clip_cache.put(keys[k],r)
            finally:
                limits.end(token)
            tstats["primary_s"] += _time.perf_counter() - started
            tstats["primary_clips"] += len(small) if misses else 0
            tstats['primary_clips_reused']=tstats.get('primary_clips_reused',0)+len(active_small)-len(misses)
        for k in (k for k, t in enumerate(to_ltx) if t and k not in skipped):
            started = _time.perf_counter()
            _, tr, sp, wts = group[k]
            ltx_layout,ltx_build=fixed_canvas_layout,build_fixed_canvas_gpu
            if getattr(tr,'force_zoom',1.)>1:
                from kukkiri.small_objects import fixed_layout as ltx_layout,fixed_build as ltx_build
            tr.ltx_frames.update(sp)
            prev = leads.pop((tr.track_id, sp[0]), None)
            parent_key=lead_keys.pop((tr.track_id,sp[0]),None)
            saved=None
            if checkpoint is not None and resume_frame:
                ccs[k]=ltx_layout(tr,sp,frame_hw,ltx.canvas)
                saved=checkpoint.lookup(tr.track_id,ccs[k],'ltx',ltx.canvas)
            if saved is not None:
                record,outs[k]=saved; key=record['key']
                tstats['checkpoint_clips_reused']=tstats.get('checkpoint_clips_reused',0)+1
                reuse.record(tstats['reuse'],sp,'checkpoint')
                if cache_history is not None: cache_history.record(ccs[k],'ltx',key,parent_key=record.get('parent_key'),job_id=tr.track_id)
                if wts.get(sp[-1],1.)<1.:
                    leads[(tr.track_id,sp[-1]-SEAM+1)]=keep_lead(ccs[k],outs[k])
                    lead_keys[(tr.track_id,sp[-1]-SEAM+1)]=key
                continue
            if getattr(ltx, "needs_pixels", True) or getattr(tr, "fisheye", None):
                ccs[k] = ltx_build(tr, sp, frames, ltx.canvas)
            else:
                ccs[k] = ltx_layout(tr, sp, frame_hw, ltx.canvas)
            if getattr(ltx, "needs_pixels", True) and not getattr(tr, "fisheye", None):
                lead = lead_canvas(prev, ccs[k], frames, ltx.canvas) if prev else None
                key,outs[k]=lookup(clip_cache,cache_namespace,ccs[k],'ltx',ltx,lead=lead)
                reuse.record(tstats['reuse'],sp,'cache' if outs[k] is not None else 'generated')
                if cache_history is not None: cache_history.record(ccs[k],'ltx',key,parent_key=parent_key if lead is not None else None,job_id=tr.track_id)
                if outs[k] is None:
                    outs[k] = ltx.restore_clip(tr, sp, ccs[k], lead)
                    tstats["ltx_clips"] += 1
                    if key is not None: clip_cache.put(key,outs[k])
                else:
                    tstats['ltx_clips_reused']=tstats.get('ltx_clips_reused',0)+1
                if wts.get(sp[-1], 1.0) < 1.0:
                    leads[(tr.track_id, sp[-1] - SEAM + 1)] = keep_lead(ccs[k], outs[k])
                    lead_keys[(tr.track_id,sp[-1]-SEAM+1)]=key
            else:
                outs[k] = ltx.restore_clip(tr, sp, ccs[k])
                cached=getattr(ltx,'reused',{}).get((tr.track_id,sp[0]),False)
                reuse.record(tstats['reuse'],sp,'cache' if cached else 'generated')
                tstats["ltx_clips"] += 1
            tstats["ltx_s"] += _time.perf_counter() - started
        for k in small:
            leads.pop((group[k][1].track_id, group[k][2][0]), None)
            lead_keys.pop((group[k][1].track_id,group[k][2][0]),None)
        tstats["groups"][len(group)] = tstats["groups"].get(len(group), 0) + 1
        _hand_back_idle()
        for (_, tr, sp, wts), cc, restored in zip(group, ccs, outs):
            if sp[-1]<resume_frame: continue
            while not err:
                try:
                    q1.put((tr, sp, wts, cc, restored), timeout=5)
                    break
                except queue.Full:
                    continue

    full: list = []

    def run_full() -> None:
        nonlocal full
        grp, full = full, []
        while grp[0][0] - nxt > max_ahead and not err:
            _time.sleep(0.02)
        run_group(grp)

    def make_room(end: int) -> None:
        while end - nxt > max_ahead and not err:
            if full:
                run_full()
            else:
                _time.sleep(0.02)

    try:
        while not err:
            try:
                job = source.q.get(timeout=0.5)
            except queue.Empty:
                if full:
                    run_full()
                continue
            if job is None:
                break
            if len(job[2]) == CLIP:
                full.append(job)
                if len(full) == B:
                    run_full()
            else:
                if ltx is not None and any(j[1] is job[1] for j in full):
                    run_full()
                make_room(job[0])
                run_group([job])
        if full and not err:
            run_full()
    except BaseException as e:
        err.append(e)
    while True:
        try:
            q1.put(None, timeout=5)
            break
        except queue.Full:
            if err:
                break
    for th in threads:
        while th.is_alive() and not err:
            th.join(timeout=1)
        th.join(timeout=30 if err else None)
    stop_watch.set()
    if err:
        raise err[0]
    flush()
    if checkpoint is not None:
        checkpoint.after_frame(nxt,temporal,touched,force=True)
        tstats['checkpoint_frames_reused']=resume_frame
    if temporal is not None:
        tstats["temporal"] = dict(temporal.stats)
        temporal.clear()
    tstats['appearance_anchors']=anchors.stats
    if clip_cache is not None: tstats['render_cache']=clip_cache.stats
    source.timing = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in tstats.items()}
    if os.environ.get("KUKKIRI_TIMING"):
        print("tail timing", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tstats.items()}, flush=True)
    return touched
