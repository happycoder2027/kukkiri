
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Callable

from kukkiri import device, limits
from kukkiri.device import Device
from kukkiri.errors import FFmpegError, SourceTruncated

logger = logging.getLogger(__name__)

MOSAIC_LABEL = 0


@dataclass(frozen=True)
class RemasterConfig:
    detector_size: str = "seg_medium"
    batch: int = 8
    max_pixels: int | None = None
    threshold_scale: float = 1.0
    gap: int = 6
    min_length: int = 2
    qp: int = 14
    bitrate_factor: float = 1.0
    min_bitrate: int = 2_000_000
    max_bitrate: int = 50_000_000
    preset: str = "P7"
    cut_tv: float = 0.3
    ltx: bool = False
    ltx_min_size: float = 0.09
    max_fps: float | None = None
    vr: str | None = None
    vr_lens: str = "equirect"
    full_frame: bool = False
    codec: str = "h264"
    mask_padding: int = 0
    small_object_boost: bool = False
    temporal_smoothing: float = 0.
    ltx_compile: bool = True
    mask_review: dict | None = None
    review_offset_s: float = 0.
    detector_backend: str = "rfdetr"
    detector_weights: str | None = None
    render_cache: bool = True
    render_cache_dir: str | None = None
    render_cache_gb: float = 10.
    checkpoint: bool = True
    checkpoint_interval_s: float = 120.

    def __post_init__(self):
        if not isinstance(self.small_object_boost,bool): raise ValueError('small_object_boost must be boolean')
        if (not isinstance(self.checkpoint,bool) or isinstance(self.checkpoint_interval_s,bool)
                or not isinstance(self.checkpoint_interval_s,(float,int)) or not math.isfinite(self.checkpoint_interval_s)
                or not 10<=self.checkpoint_interval_s<=3600):
            raise ValueError('Checkpoint interval must be between 10 and 3600 seconds')
        from kukkiri.detector_backends import CHOICES
        if (not isinstance(self.render_cache,bool) or isinstance(self.render_cache_gb,bool)
                or not isinstance(self.render_cache_gb,(float,int)) or not math.isfinite(self.render_cache_gb)
                or not .1<=self.render_cache_gb<=10000):
            raise ValueError('Render cache budget must be between 0.1 and 10000 GB')
        if self.detector_backend not in CHOICES: raise ValueError("Unknown mosaic detector backend")
        if self.vr and self.detector_backend!="rfdetr": raise ValueError("Alternative mosaic detectors currently support flat video only")
        if (not isinstance(self.temporal_smoothing, (int, float)) or isinstance(self.temporal_smoothing, bool)
                or not math.isfinite(self.temporal_smoothing) or not 0 <= self.temporal_smoothing <= .9):
            raise ValueError("temporal_smoothing must be between 0 and 0.9")
        if self.mask_review is not None and (self.full_frame or self.vr):
            raise ValueError("Reviewed masks cannot be combined with whole-picture mode or VR")
        for name, low, high in (("gap", 0, 120), ("min_length", 1, 30), ("mask_padding", 0, 256)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}")


VR_MAX_BITRATE = 80_000_000
HEVC_BITRATE_SHARE = 0.65


@dataclass
class ProgressEvent:

    pct: float
    stage: str
    frames_done: int = 0
    frames_total: int = 0
    eta_s: float | None = None
    detail: str | None = None


ProgressCallback = Callable[[ProgressEvent], None]
LiveCallback = Callable[[Path], None]


@dataclass
class RemasterResult:
    output: str
    duration_s: float
    frames: int
    frames_touched: int
    n_tracks: int
    n_clips: int
    detect_s: float
    remaster_s: float
    total_s: float
    width: int = 0
    height: int = 0
    fps: float = 0.0
    source_bitrate: int = 0
    output_bitrate: int = 0
    output_bytes: int = 0
    tracks: list[tuple[int, int, float]] = field(default_factory=list)
    n_face_tracks: int = 0
    reuse: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


LTX_LOW_VRAM_GB = 32
LTX_MIN_VRAM_GB = 16


def _small_card() -> bool:
    if device.pick() is not Device.CUDA:
        return False
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 7.5 * 2**30


def _frame_budget() -> int:
    return int(float(os.environ.get("KUKKIRI_FRAME_BUDGET_GB", "6")) * 2**30)


STAGED_SPANS = {"detect": (0.0, 15.0), "ltx": (15.0, 85.0), "remaster": (85.0, 100.0)}
LTX_STAGED_GB = 15
LTX_STAGED_BIG_GB = 20
LTX_STAGED_RAM_GB = 24


def _windows_ram_gb() -> float | None:
    if os.name != "nt":
        return None
    import ctypes

    kb = ctypes.c_ulonglong()
    ok = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
    return kb.value / 2**20 if ok else None


def _ltx_staged(big: bool = False) -> bool:
    import torch

    env = os.environ.get("KUKKIRI_LTX_STAGED")
    if env:
        staged = env == "1"
    else:
        from kukkiri import limits

        gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
        ram = limits.ram_gb(_windows_ram_gb())
        short = ram is not None and ram < LTX_STAGED_RAM_GB and gb < LTX_LOW_VRAM_GB
        staged = gb < LTX_STAGED_GB or short or (big and gb < LTX_STAGED_BIG_GB)
        if staged:
            why = f"{gb:.0f} GB GPU" + (f", {ram:.0f} GB RAM" if short else "") + (", above 1080p" if big else "")
            logger.info(f"kiyo-ltx staged mode ({why}): detection, LTX and kiyo run as separate passes (slower)")
    if staged:
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1.5")
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    return staged


def _ltx_resident_blocks() -> int | None:
    import torch

    env = os.environ.get("KUKKIRI_LTX_RESIDENT_BLOCKS")
    if env:
        return int(env)
    from kukkiri import limits

    gb = limits.gpu_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    if gb >= LTX_LOW_VRAM_GB:
        return None
    keep = max(0, min(48, int(3 * (gb - LTX_MIN_VRAM_GB))))
    os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "2")
    os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    logger.info(f"kiyo-ltx low-VRAM mode ({gb:.0f} GB GPU): {keep} of 48 transformer blocks stay on the GPU, the rest "
                "are streamed from system memory (slower)")
    return keep


def _load_full_frame(weights_dir: Path):
    from kukkiri.ltx import LtxRestorer

    restorer = LtxRestorer(weights_dir, compile=False, resident_blocks=_ltx_resident_blocks())
    restorer.tiled_vae = True
    return restorer


_MODEL_CACHE: dict = {}


def _above_1080p(info: dict, cfg: RemasterConfig) -> bool:
    if cfg.vr:
        return False
    h, w = int(info.get("height") or 0), int(info.get("width") or 0)
    size = _output_size(h, w, cfg.max_pixels)
    h, w = size if size else (h, w)
    return h * w > 1920 * 1088


def _load_models(weights_dir: Path, cfg: RemasterConfig, threshold: float, batch: int, big: bool = False):
    if os.environ.get("KUKKIRI_KEEP_MODELS") != "1":
        return _build_models(weights_dir, cfg, threshold, batch, big)
    from kukkiri import model_lifecycle
    from kukkiri.weights import restorer_weights,ltx_paths
    revisions=[]
    try:
        paths=[restorer_weights(Path(weights_dir))]
        if cfg.ltx: paths.extend(ltx_paths(Path(weights_dir)))
        for path in paths:
            stat=path.stat(); revisions.append((str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
    except (OSError,ValueError): revisions.append(('missing',))
    stamp=None
    if cfg.detector_weights and Path(cfg.detector_weights).is_file():
        stat=Path(cfg.detector_weights).stat(); stamp=(stat.st_size,stat.st_mtime_ns)
    key = (str(weights_dir), cfg.detector_size, cfg.detector_backend,cfg.detector_weights,stamp,cfg.vr, cfg.ltx, cfg.ltx_min_size, cfg.ltx_compile,
           cfg.mask_review is not None, 0 if cfg.mask_review is not None else threshold, batch,
           big,cfg.ltx and _ltx_staged(big),device.pick().value,tuple(revisions))
    if key not in _MODEL_CACHE:
        model_lifecycle.clear(_MODEL_CACHE)
        _MODEL_CACHE[key] = _build_models(weights_dir, cfg, threshold, batch,big)
    entry=_MODEL_CACHE[key]
    if isinstance(entry,tuple) and len(entry)==2:
        model_lifecycle.resume(entry[1])
        if hasattr(entry[1],'make_ltx'): entry[1].ltx=None
    return _MODEL_CACHE[key]


def _build_models(weights_dir: Path, cfg: RemasterConfig, threshold: float, batch: int, big: bool = False):
    from kukkiri.detector import CensorDetector, RFDETRSize
    from kukkiri.restorer import VideoRestorer
    from kukkiri.weights import detector_checkpoint, restore_detector_dir, restorer_weights

    compile_ok = (cfg.ltx and cfg.ltx_compile and importlib.util.find_spec("triton") is not None
                  and os.environ.get("KUKKIRI_LTX_COMPILE", "1") != "0")
    if compile_ok:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir

        cur = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if cur is None or os.path.abspath(cur) == os.path.abspath(default_cache_dir()):
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(weights_dir) / "inductor")
    det_dir = Path(weights_dir) / "vr" if cfg.vr else restore_detector_dir(weights_dir)
    detector = None
    if cfg.mask_review is None:
        if cfg.detector_backend=="rfdetr":
            detector = CensorDetector(detector_checkpoint(det_dir), size=RFDETRSize(cfg.detector_size), threshold=threshold,
                                      device=device.pick().value)
            detector.fast = True
            detector.trt = device.pick() is Device.CUDA
        else:
            from kukkiri.detector_backends import create
            detector=create(cfg.detector_backend,weights=cfg.detector_weights,threshold=threshold,device=device.pick().value)
    small = _small_card()
    if small:
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1")
    full = device.half_broken()
    if full or small:
        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
        batch = min(batch, max(1, int(os.environ["KUKKIRI_PRIMARY_BATCH"])))
    if full:
        logger.info("kiyo in full precision on this GPU (half precision gives black areas on it; slower)")
    restorer = VideoRestorer(restorer_weights(weights_dir), device=device.pick().value, fp16=not full, trt_steps=not full,
                             cuda_graph=not full, engine_dir=weights_dir)
    restorer.graph_batch = batch
    if cfg.ltx:
        from kukkiri.ltx import LtxRestorer

        if _ltx_staged(big):
            restorer.ltx = None
            def make_ltx():
                if os.environ.get('KUKKIRI_KEEP_MODELS')!='1':
                    return LtxRestorer(weights_dir,compile=compile_ok,resident_blocks=0)
                if getattr(restorer,'_resident_ltx',None) is None:
                    restorer._resident_ltx=LtxRestorer(weights_dir,compile=compile_ok,resident_blocks=0)
                placement=getattr(restorer,'_phase_placement',None)
                if placement is not None: placement.resume()
                return restorer._resident_ltx
            restorer.make_ltx=make_ltx
        else:
            restorer.ltx = LtxRestorer(weights_dir, compile=compile_ok, resident_blocks=_ltx_resident_blocks())
        restorer.ltx_min_size = cfg.ltx_min_size
    os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", str(batch))
    return detector, restorer


ENCODE_MAX_SIDE = 4096


def _output_size(height: int, width: int, max_pixels: int | None) -> tuple[int, int] | None:
    f = (1920 * 1080 / (height * width)) ** 0.5 if max_pixels and height * width > max_pixels else 1.0
    f = min(f, ENCODE_MAX_SIDE / max(height, width, 1))
    if f >= 1.0:
        return None
    return int(height * f / 2) * 2, int(width * f / 2) * 2


def _cut_flags(batch, prev, cut_tv: float):
    import torch
    import torch.nn.functional as F

    x = torch.cat([F.interpolate(f.permute(2, 0, 1)[None].float(), size=(36, 64), mode="area") for f in batch])
    return _cut_flags_from_areas(x, prev, cut_tv)


def _cut_flags_from_areas(x, prev, cut_tv: float):
    """``x``: (N, 3, 36, 64) area-resized BGR frames as float, as in ``_cut_flags``."""
    import torch

    q = (x / 32).long().clamp(0, 7)
    idx = (q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]).view(len(x), -1)
    h = torch.zeros(len(x), 512, device=x.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
    h = h / idx.shape[1]
    prevs = torch.cat([h[:1] if prev is None else prev[None], h[:-1]])
    tv = 0.5 * (h - prevs).abs().sum(1)
    return (tv > cut_tv).tolist(), h[-1]


def _produce_jobs(detector, frames, source, gap: int, min_length: int, stats: dict, cut_tv: float, vr=None,
                  fisheye: bool = False, mask_padding: int = 0) -> None:
    from kukkiri.tracker import GappedTracker
    from kukkiri.streaming import SpanEmitter

    bq: queue.Queue = queue.Queue(maxsize=6)

    def feed():
        try:
            for batch in frames.iter_batches():
                bq.put(batch)
        except BaseException as e:
            stats.setdefault("error", e)
        finally:
            bq.put(None)

    th = threading.Thread(target=feed, daemon=True)
    th.start()
    try:
        with device.cuda_stream():
            tk = GappedTracker(max_gap=gap, min_length=min_length)
            _detect_loop(detector, bq, tk, SpanEmitter(min_length=min_length), source, stats, cut_tv, vr, fisheye,
                         mask_padding)
    except BaseException as e:
        stats.setdefault("error", e)
        frames.stop()
    finally:
        while th.is_alive():
            try:
                bq.get(timeout=0.5)
            except queue.Empty:
                pass
        th.join()
        source.close(stats["n_frames"])


def _track_span(tr) -> tuple[int, int, float]:
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in tr.boxes.values()) / max(len(tr.boxes), 1)
    return tr.start, tr.end, float(area)


def _detect_loop(detector, bq, tk, em, source, stats, cut_tv: float, vr=None, fisheye: bool = False,
                 mask_padding: int = 0) -> None:
    from kukkiri.geometry import SEAM, looks_mosaic
    from kukkiri.tracker import FACE_LABEL, is_face_track

    fi, prev_hist = 0, None
    stats.setdefault("n_cuts", 0)

    def place(tr):
        tr.mask_padding = mask_padding
        if not vr:
            return
        from kukkiri.vr import eye_bounds, eye_size, fisheye_share

        w = source_w[0]
        if not hasattr(tr, "bounds"):
            tr.bounds = eye_bounds(tr.boxes[min(tr.boxes)], w)
        tr.fisheye = eye_size(w) if fisheye and fisheye_share(tr) > 0.5 else None

    source_w = [0]
    is_face: dict[int, bool] = {}

    def face(tr) -> bool:
        if tr.track_id not in is_face:
            is_face[tr.track_id] = is_face_track(tr)
        return is_face[tr.track_id]

    begun: set[int] = set()
    recent: dict = {}
    tk.mosaic_at = (lambda f, cells: False) if vr else (lambda f, cells: looks_mosaic(recent.get(f), cells))

    def begin(tr) -> None:
        if tr.track_id in begun:
            return
        begun.add(tr.track_id)
        p = tr.split_from
        if p is not None and not face(tr) and not is_face.get(p.track_id, is_face_track(p)):
            tk.hand_in(tr, SEAM)
        tr.split_from = None

    def close(tracks):
        for tr in tracks:
            place(tr)
            begin(tr)
            begun.discard(tr.track_id)
            verdict = face(tr)
            ab = tr.absorbed_by
            if ab is not None and not verdict and not is_face.get(ab.track_id, is_face_track(ab)):
                tk.hand_over(tr, SEAM)
            tr.absorbed_by = None
            is_face.pop(tr.track_id, None)
            if verdict:
                stats["n_face_tracks"] = stats.get("n_face_tracks", 0) + 1
                continue
            stats["n_tracks"] += 1
            stats["tracks"].append(_track_span(tr))
            for job in em.close(tr):
                source.put(job)

    try:
        while True:
            batch = bq.get()
            if batch is None or fi >= len(source.pending):
                break
            cuts, prev_hist = _cut_flags(batch, prev_hist, cut_tv)
            if vr:
                from kukkiri.vr import detect_eyes

                source_w[0] = batch[0].shape[1]
                token = limits.begin()
                try:
                    per_frame = detect_eyes(detector, batch, batch_size=32, fisheye=fisheye)
                finally:
                    limits.end(token)
            else:
                token = limits.begin()
                try:
                    with device.gpu_lock():
                        per_frame = detector.detect_frames(batch, batch_size=32)
                finally:
                    limits.end(token)
            for frame, cut, dets in zip(batch, cuts, per_frame):
                dets = [d for d in dets if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                if fi >= len(source.pending):
                    break
                if cut and fi > 0:
                    stats["n_cuts"] += 1
                    close(tk.finish())
                stats["n_detections"] += len(dets)
                if not vr:
                    recent[fi] = frame
                    recent.pop(fi - 2, None)
                close(tk.push(fi, dets))
                for tr in tk.active:
                    place(tr)
                    for job in em.poll(tr, tk.confirmed[tr.track_id]):
                        begin(tr)
                        if not face(tr):
                            source.put(job)
                source.advance(min([em.next_start(tr) for tr in tk.active] + [fi + 1]))
                fi += 1
        close(tk.finish())
    finally:
        stats["n_frames"] = fi


class _RawPart:

    def __init__(self, dst: Path):
        self.dst = Path(dst)
        self.stdin = open(self.dst, "wb")

    def new_files(self) -> list[Path]:
        return []

    def failure(self) -> str | None:
        return None

    def kill(self) -> None:
        self.stdin.close()
        try:
            self.dst.unlink(missing_ok=True)
        except OSError:
            pass

    def close(self) -> None:
        self.stdin.close()


def stream_rate(info: dict, cfg: RemasterConfig, name: str = "") -> tuple[float, int]:
    from kukkiri.video_io import plausible_fps

    fps = float(info.get("fps") or 30.0)
    n_frames = int(info.get("nb_frames") or 0)
    duration = float(info.get("video_duration") or 0)
    real = plausible_fps(fps, n_frames, duration)
    if real != fps:
        logger.warning(f"{name}: declares {fps:.3f} fps but holds {n_frames} frames over {duration:.0f} s: "
                       f"stamping at {real:.3f}")
        fps = real
    max_fps = cfg.max_fps if cfg.max_fps is not None else (30.0 if cfg.ltx else 0.0)
    stride = 1
    while max_fps and fps / stride > max_fps * 1.05:
        stride += 1
    return fps, stride


def _eta_s(done: int, n_frames: int, since_first_s: float) -> float | None:
    if done <= 32:
        return None
    return (n_frames - done) / ((done - 1) / max(since_first_s, 1e-3)) * 1.05


def remaster(src: str | Path, dst: str | Path, weights_dir: str | Path, **kwargs) -> RemasterResult:
    try:
        return _remaster_once(src, dst, weights_dir, **kwargs)
    except SourceTruncated as e:
        logger.warning(f"{e}: retrying from a repaired copy")
        from kukkiri.video_io import probe
        from kukkiri.video_io_gpu import repair_source

        work = Path(tempfile.mkdtemp(prefix="repair_", dir=str(kwargs["scratch"]) if kwargs.get("scratch") else None))
        try:
            repaired = repair_source(Path(src), work, ffmpeg=kwargs.get("ffmpeg", "ffmpeg"))
            got = int(probe(repaired).get("nb_frames") or 0)
            if got < e.expected - max(2, round(e.fps)):
                raise SourceTruncated(got, e.expected, e.fps) from e
            if kwargs.get("live_dir"):
                shutil.rmtree(kwargs["live_dir"], ignore_errors=True)
            return _remaster_once(repaired, dst, weights_dir, **{**kwargs, "original": kwargs.get("original") or src})
        finally:
            shutil.rmtree(work, ignore_errors=True)


STALE_WORK_H = 48


def sweep_stale_work(root: Path | None = None) -> None:
    now = time.time()
    for d in Path(root or tempfile.gettempdir()).glob("kukkiri_*"):
        try:
            if d.is_dir() and now - d.stat().st_mtime > STALE_WORK_H * 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _remaster_once(
    src: str | Path,
    dst: str | Path,
    weights_dir: str | Path,
    *,
    config: RemasterConfig = RemasterConfig(),
    threshold: float | None = None,
    ffmpeg: str = "ffmpeg",
    progress: ProgressCallback | None = None,
    scratch: str | Path | None = None,
    live_dir: str | Path | None = None,
    on_live_file: LiveCallback | None = None,
    original: str | Path | None = None,
    frame_range: tuple[int, int] | None = None,
    part: bool = False,
    cache_source: str | Path | None = None,
) -> RemasterResult:
    from kukkiri.mux import LiveMuxer
    from kukkiri.geometry import CLIP
    from kukkiri.streaming import (
        CANVAS_SIZE,
        JobSource,
        restore_stream,
    )
    from kukkiri.video_io import frame_repeats, plausible_fps, probe
    from kukkiri.video_io_gpu import (
        GpuVideoWriter,
        SharedFrameStore,
        gpu_readable_source,
    )
    from kukkiri.video_io_sw import FfmpegFrameStore, FfmpegVideoWriter

    t0 = time.time()
    cfg = config
    batch, gap, min_length, qp = cfg.batch, cfg.gap, cfg.min_length, cfg.qp
    bitrate_factor, min_bitrate, max_bitrate = cfg.bitrate_factor, cfg.min_bitrate, cfg.max_bitrate
    src, dst, weights_dir = Path(src), Path(dst), Path(weights_dir)
    cache_source=Path(cache_source or original or src)
    work = Path(tempfile.mkdtemp(prefix="kukkiri_", dir=str(scratch) if scratch else None))
    readable = gpu_readable_source(src, work, ffmpeg=ffmpeg)
    checkpoint_readable=readable==src
    info = probe(readable)
    input_bitrate = info.get("bit_rate") if readable == src and not original else probe(original or src).get("bit_rate")
    src = readable
    fps, stride = stream_rate(info, cfg, src.name)
    n_frames = int(info.get("nb_frames") or 0)
    height = int(info.get("height") or 0)
    if threshold is None and cfg.vr:
        from kukkiri.vr import THRESHOLD

        threshold = round(THRESHOLD * cfg.threshold_scale, 3)
    if threshold is None:
        base=(0.2 if 0 < height < 720 else 0.35) if cfg.detector_backend=="rfdetr" else .15
        threshold = round(base * cfg.threshold_scale, 3)
    if cfg.vr:
        max_bitrate = max(max_bitrate, VR_MAX_BITRATE)

    def preparing(detail):
        from kukkiri import health

        health.set_progress(detail)
        if progress:
            progress(ProgressEvent(0.0, "preparing", 0, n_frames, detail=detail))

    # A fully restored run that only failed final muxing needs no model load,
    # video decode, inference or video encoding on retry.
    if (cfg.checkpoint and cfg.render_cache and cfg.mask_review is not None and not part and not cfg.vr
            and not cfg.full_frame and checkpoint_readable and frame_range is None and n_frames):
        from kukkiri.cache_preflight import profile_for
        from kukkiri.checkpoints import completed_candidate,RecoveryJob,feed_segment
        from kukkiri.render_cache import ClipCache,default_dir
        output_fps=fps/stride
        expected=-(-n_frames//stride)
        scaled=_output_size(height,int(info.get('width') or 0),cfg.max_pixels)
        profile=profile_for(cache_source,weights_dir,cfg,
            {'fps':output_fps,'stride':stride,'scale_to':scaled,'offset_s':cfg.review_offset_s,'start_frame':0})
        candidate=completed_candidate(cache_source,cfg,profile,expected)
        if candidate is not None:
            preparing('Recovering completed video segments; no AI or encoding required')
            cache=ClipCache(Path(cfg.render_cache_dir) if cfg.render_cache_dir else default_dir(cache_source),
                            max_bytes=int(cfg.render_cache_gb*2**30))
            recovered=RecoveryJob(cache_source,candidate,cache,interval_s=cfg.checkpoint_interval_s)
            saved_mux=None
            try:
                if recovered.resume_frame==expected and isinstance(recovered.current.get('result'),dict):
                    fields=dict(recovered.current['result'])
                    saved_mux=LiveMuxer(src,dst,output_fps,expected/output_fps,
                        live_dir=Path(live_dir) if live_dir else None,ffmpeg=ffmpeg,sar=info.get('sar'),
                        size=(fields['width'],fields['height']),rotation=info.get('rotation',0),codec=cfg.codec)
                    for segment in recovered.parts: feed_segment(recovered,saved_mux,segment)
                    saved_mux.close()
                    checked=probe(dst)
                    if checked.get('nb_frames') and int(checked['nb_frames'])!=expected:
                        raise RuntimeError('Recovered output frame count does not match its checkpoint')
                    if checked.get('width') and (int(checked['width']),int(checked['height']))!=(fields['width'],fields['height']):
                        raise RuntimeError('Recovered output dimensions do not match its checkpoint')
                    fields.update(output=str(dst),total_s=round(time.time()-t0,1),remaster_s=0.,
                                  output_bytes=dst.stat().st_size,output_bitrate=int(checked.get('bit_rate') or 0))
                    result=RemasterResult(**fields)
                    from kukkiri import reuse
                    result.reuse=reuse.from_checkpoint(result.reuse)
                    reuse.log_summary(logger,result.reuse)
                    logger.warning('Recovered output reused: 100.0%; no AI or encoding required')
                    recovered.complete()
                    shutil.rmtree(work,ignore_errors=True)
                    if progress: progress(ProgressEvent(100.,'remux',expected,expected,0.))
                    return result
            except BaseException:
                if saved_mux is not None: saved_mux.kill()
                raise
            finally: recovered.release()

    if cfg.full_frame:
        from kukkiri import health

        health.start_heartbeat(every_s=30)
        preparing("Loading LTX weights for whole-picture restoration")
        detector, restorer, ltx = None, None, _load_full_frame(weights_dir)
    else:
        from kukkiri import health

        health.start_heartbeat()
        preparing("Loading restoration models for saved masks" if cfg.mask_review is not None else "Loading detector and restoration models")
        detector, restorer = _load_models(weights_dir, cfg, threshold, batch, _above_1080p(info, cfg))
    logger.info(
        f"remaster {src.name}: {n_frames} frames @ {fps:.3f} fps, {height}p, thr {threshold}, batch {batch}"
    )
    width = int(info.get("width") or 0)
    if not cfg.vr and not cfg.full_frame and height >= 960 and width == 2 * height:
        logger.warning(f"{src.name} looks like a side-by-side VR video: restore it with --vr sbs for VR's small "
                       "mosaics, adding --vr-lens fisheye for studios that pixelate the fisheye image (in the app: "
                       "Advanced, VR video)")

    t2 = time.time()
    scale_to = None if cfg.vr else _output_size(height, int(info.get("width") or 0), cfg.max_pixels)
    if stride > 1:
        logger.info(f"{fps:.3f} fps source: restoring 1 frame in {stride} ({fps / stride:.3f} fps out)")
        fps, n_frames = fps / stride, -(-n_frames // stride)
    rng = {"start": frame_range[0], "end": frame_range[1]} if frame_range else {}
    window = max(CLIP, min_length - 1) + gap + 32
    frame_budget = _frame_budget()
    if cfg.full_frame:
        from kukkiri import full_frame

        window = full_frame.clip_length(scale_to or (height, width)) + 32
        frame_budget = min(frame_budget, 512 << 20)
        preparing("Opening video decoder and output encoder")
    try:
        if device.pick() is Device.CUDA:
            frames = SharedFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=frame_budget,
                                      min_window=window, **rng)
        else:
            os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "2")
            frames = FfmpegFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=_frame_budget(), ffmpeg=ffmpeg)
    except Exception as e:
        if device.pick() is not Device.CUDA:
            raise
        import PyNvVideoCodec as nvc

        shutil.rmtree(work, ignore_errors=True)
        if not isinstance(e, nvc.PyNvVCException):
            raise
        logger.warning(f"{src.name}: GPU decoder cannot open the source: {' | '.join(str(e).strip().splitlines()[:3])}")
        raise SourceTruncated(0, n_frames, fps) from e
    n_all = n_frames
    n_frames = len(frames) if frame_range else n_frames or len(frames)
    repeats = frame_repeats(src, fps, n_all, float(info.get("duration") or 0)) if stride == 1 else None
    if repeats and frame_range:
        repeats = repeats[frame_range[0] : frame_range[1]]
    n_out = sum(repeats) if repeats else n_frames
    if repeats:
        logger.info(f"variable frame rate: {n_frames} frames over {info.get('duration')} s -> {n_out} at {fps:.3f} fps")
    if scale_to:
        logger.info(f"source {height}p served at {scale_to[0]}p ({scale_to[1]}x{scale_to[0]})")
    src_bitrate = input_bitrate
    if src_bitrate and scale_to:
        src_bitrate = src_bitrate * (scale_to[0] * scale_to[1]) / (height * int(info.get("width") or 1))
    floor = min_bitrate * frames.hw[0] * frames.hw[1] / (1920 * 1080)
    cap = int(min(max(bitrate_factor * src_bitrate, floor), max_bitrate)) if src_bitrate else None
    if cap and cfg.codec == "hevc":
        cap = int(cap * HEVC_BITRATE_SHARE)
    logger.info(f"encode: source {(input_bitrate or 0) / 1e6:.2f} Mbps -> cap {cap / 1e6 if cap else None} Mbps")
    dst.parent.mkdir(parents=True, exist_ok=True)
    mux=writer=checkpoint=None
    def make_writer(stream):
        idr_period=LiveMuxer.idr_period(fps) if live_dir else None
        if device.pick() is Device.CUDA:
            return GpuVideoWriter(work/'video.mp4',frames.hw[1],frames.hw[0],fps,qp=qp,ffmpeg=ffmpeg,
                                  max_bitrate=cap,preset=cfg.preset,stream=stream,idr_period=idr_period,codec=cfg.codec)
        return FfmpegVideoWriter(frames.hw[1],frames.hw[0],fps,qp,stream,max_bitrate=cap,
                                 idr_period=idr_period,ffmpeg=ffmpeg,codec=cfg.codec)
    done = 0
    resume_done=0
    span = [0.0, 100.0]
    last = [0.0]
    first = [0.0]

    def publish_live():
        if on_live_file:
            for path in mux.new_files():
                on_live_file(path)

    def sink(fi, f):
        nonlocal done
        for _ in range(repeats[fi] if repeats and fi < len(repeats) else 1):
            writer.write(f)
        if preview is not None: preview.put(fi,f)
        done += 1
        now = time.time()
        if not first[0]:
            first[0] = now
        if now - last[0] > 2:
            last[0] = now
            publish_live()
            if progress and n_frames:
                eta = _eta_s(done-resume_done, n_frames-resume_done, now - first[0])
                pct = span[0] + (span[1] - span[0]) * done / n_frames
                progress(ProgressEvent(pct, "remaster", done, n_frames, eta))

    source = producer = None
    preview=None
    def review_stop_requested():
        path=os.environ.get('KUKKIRI_REVIEW_STOP_FILE')
        return bool(path and Path(path).is_file())
    clip_cache=cache_namespace=cache_history=None
    cache_plan_complete=False
    try:
        if review_stop_requested():
            from kukkiri.render_preview import PreviewStopped
            raise PreviewStopped('Review render stopped before inference')
        if cfg.mask_review is not None and not cfg.full_frame and not cfg.vr and not part:
            try:
                from kukkiri.render_preview import PreviewWriter
                offset=(cfg.review_offset_s+(frame_range[0]/float(info['fps']) if frame_range else 0.))*cfg.mask_review['fps']
                preview=PreviewWriter(cache_source,cfg.mask_review,fps=fps,step=getattr(frames,'stride',cfg.mask_review['fps']/fps),offset=offset,
                    max_bytes=min(2*2**30,max(32*2**20,int(cfg.render_cache_gb*2**30*.2))),
                    options={'temporal_smoothing':cfg.temporal_smoothing,'mask_padding':cfg.mask_padding,'ltx':cfg.ltx},
                    run_id=os.environ.get('KUKKIRI_REVIEW_PREVIEW_RUN') or None)
                logger.warning('Rendered preview folder: %s',preview.root)
            except Exception as error:
                logger.warning('Rendered preview unavailable; restoration continues: %s',error)
        if cfg.render_cache and not cfg.full_frame and not cfg.vr:
            try:
                from kukkiri.render_cache import ClipCache,AsyncClipCache,default_dir
                from kukkiri.render_identity import model_namespace
                preparing('Preparing restored-clip cache; first use fingerprints model weights')
                storage=ClipCache(Path(cfg.render_cache_dir) if cfg.render_cache_dir else default_dir(cache_source),
                                   max_bytes=int(cfg.render_cache_gb*2**30))
                logger.warning('Restored-clip cache folder: %s',storage.root)
                # Share tiny weight fingerprints across videos so a new sibling
                # cache does not rehash multi-gigabyte models on first use.
                cache_namespace=model_namespace(weights_dir,cfg,default_dir(),cache_source,
                    {'fps':fps,'stride':stride,'scale_to':scale_to,'offset_s':cfg.review_offset_s,
                     'start_frame':frame_range[0] if frame_range else 0})
                clip_cache=AsyncClipCache(storage,max_pending=2)
                from kukkiri.cache_preflight import PlanHistory,profile_for
                cache_history=PlanHistory(storage.root,profile_for(cache_source,weights_dir,cfg,
                    {'fps':fps,'stride':stride,'scale_to':scale_to,'offset_s':cfg.review_offset_s,
                     'start_frame':frame_range[0] if frame_range else 0}))
            except Exception as error:
                logger.warning('Restored-clip cache unavailable; continuing without reuse: %s',error)
                if clip_cache is not None: clip_cache.finish()
                clip_cache=cache_namespace=cache_history=None
        eligible=(cfg.checkpoint and cfg.mask_review is not None and clip_cache is not None and not part
                  and not cfg.vr and not cfg.full_frame and not hasattr(restorer,'make_ltx')
                  and checkpoint_readable and (not repeats or all(value==1 for value in repeats)))
        if eligible:
            from kukkiri.checkpoints import RecoveryJob,SegmentWriter,HistoryRecorder,identity as recovery_identity,feed_segment
            preparing('Checking saved recovery progress')
            checkpoint=RecoveryJob(cache_source,recovery_identity(cache_namespace,cfg,n_frames,n_out,cache_history.profile,frames.hw),clip_cache,
                                   interval_s=cfg.checkpoint_interval_s)
            done=resume_done=checkpoint.resume_frame
        elif cfg.checkpoint and cfg.mask_review is not None:
            logger.warning('Recovery checkpoints unavailable for this run: requires AI cache, single-pass reviewed flat video, constant frame timing and unchanged readable source')
        mux = _RawPart(dst) if part else LiveMuxer(
            src,dst,fps,n_out/fps,live_dir=Path(live_dir) if live_dir else None,ffmpeg=ffmpeg,
            sar=info.get('sar'),size=(frames.hw[1],frames.hw[0]),rotation=info.get('rotation',0),codec=cfg.codec)
        if checkpoint is not None:
            writer=SegmentWriter(checkpoint,make_writer,cfg.codec)
            checkpoint.feed=lambda segment:feed_segment(checkpoint,mux,segment)
            for segment in checkpoint.parts: checkpoint.feed(segment)
            render_history=HistoryRecorder(cache_history,checkpoint)
        else:
            writer=make_writer(mux.stdin)
            render_history=cache_history
        if detector and detector.trt and not hasattr(detector, "_trt_ctx"):
            detector._trt_init()
        pstats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
        fisheye = cfg.vr == "sbs" and cfg.vr_lens == "fisheye"

        def produce(store, rec):
            if cfg.mask_review is not None:
                from kukkiri.mask_review import produce_jobs

                offset = cfg.review_offset_s + (frame_range[0] / float(info["fps"]) if frame_range else 0.)
                produce_jobs(cfg.mask_review, store, rec, pstats, offset_s=offset, padding=cfg.mask_padding)
            else:
                _produce_jobs(detector, store, rec, gap, min_length, pstats, cfg.cut_tv, cfg.vr, fisheye, cfg.mask_padding)
        if cfg.full_frame:
            from kukkiri import full_frame

            active_clip = [0, 0]

            def full_stage(phase):
                a, count = active_clip
                detail = f"{phase}: frames {a + 1}-{a + count} of {n_frames}"
                health.set_progress(detail)
                if progress:
                    progress(ProgressEvent(100 * done / max(n_frames, 1), "ltx", done, n_frames, detail=detail))

            def full_clip(start, count):
                active_clip[:] = [start, count]
                full_stage("Restoring whole picture")

            ltx.on_stage = full_stage
            preparing("Reading frames for whole-picture restoration")
            pstats["n_frames"] = full_frame.restore(frames, ltx, sink, on_clip=full_clip, temporal_smoothing=cfg.temporal_smoothing)
            touched, source, producer = range(pstats["n_frames"]), None, None
        elif getattr(restorer, "make_ltx", None) is not None:
            from kukkiri import staged

            span[:] = STAGED_SPANS["remaster"]
            t_pass, last_event, first_done, clip_frames = [time.time()], [0.0], [None], [0, 0]

            from kukkiri import health

            def pass_progress(stage, k, n):
                if review_stop_requested():
                    from kukkiri.render_preview import PreviewStopped
                    raise PreviewStopped('Review render stopped after the current AI batch')
                health.set_progress(f"{stage} pass", k, n)
                now = time.time()
                if stage == "ltx" and k == 1:
                    first_done[0] = (now, clip_frames[0])
                if not progress or not n or (k < n and now - last_event[0] < 2):
                    return
                last_event[0] = now
                lo, hi = STAGED_SPANS[stage]
                eta = None
                if stage == "ltx" and k >= 2 and first_done[0] and clip_frames[0] > first_done[0][1]:
                    t1, f1 = first_done[0]
                    eta = (clip_frames[1] - clip_frames[0]) * (now - t1) / (clip_frames[0] - f1)
                elif stage == "detect" and k > 32:
                    eta = (n - k) * (now - t_pass[0]) / k
                progress(ProgressEvent(lo + (hi - lo) * k / n, stage, k, n, eta))

            pass_progress("detect", 0, n_frames)
            plan_frames = SharedFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=0, min_window=64, **rng)
            events = staged.plan(lambda rec: produce(plan_frames, rec), plan_frames, len(frames),
                                lambda k, n: pass_progress("detect", k, n))
            if "error" in pstats:
                raise pstats["error"]
            detector = plan_frames = None
            staged.release_gpu()
            if progress:
                progress(ProgressEvent(STAGED_SPANS["ltx"][0], "preparing", 0, n_frames))
            health.set_progress("loading LTX and warming it up (the first run compiles)")
            ltx = restorer.make_ltx()
            if ltx.compiled:
                preparing("Compiling and warming LTX (the first run can take several minutes)")
                from kukkiri.model_lifecycle import warm_ltx
                warm_ltx(ltx,CLIP)
            t_pass[0] = time.time()

            def ltx_progress(k, n, fk=0, fn=0):
                clip_frames[:] = [fk, fn]
                pass_progress("ltx", k, n)

            results = staged.ltx_pass(events, SharedFrameStore(src, scale_to=scale_to, stride=stride, budget_bytes=0,
                                                               min_window=CLIP + 64, **rng), ltx,
                                      restorer.ltx_min_size, work / "ltx", ltx_progress,
                                      clip_cache=clip_cache,cache_namespace=cache_namespace,cache_history=cache_history)
            if os.environ.get('KUKKIRI_KEEP_MODELS')=='1':
                from kukkiri.model_lifecycle import ModelPlacement
                # Staged mode must free LTX GPU weights before primary engines
                # run, but can keep its CPU weights for the next preview.
                restorer._phase_placement=ModelPlacement(type('LtxWeights',(),{'ltx':ltx})())
                restorer._phase_placement.park()
            ltx = None
            if os.environ.get('KUKKIRI_KEEP_MODELS')!='1': health.pinned["bytes"] = 0
            staged.release_gpu()
            restorer.ltx = staged.ReplayLtx(results)
            if progress:
                progress(ProgressEvent(STAGED_SPANS["remaster"][0], "preparing", 0, n_frames))
            preparing("Preparing kiyo GPU engines (the first run builds them)")
            restorer.warm(CANVAS_SIZE)
            source = JobSource(len(frames), maxsize=256)

            def replay():
                try:
                    staged.replay(events, frames, source)
                except BaseException as e:
                    pstats["error"] = e
                    source.close(len(frames))

            producer = threading.Thread(target=replay, daemon=True)
        else:
            preparing("Preparing kiyo GPU engines (the first run builds them)")
            if checkpoint is None or checkpoint.resume_frame<n_frames: restorer.warm(CANVAS_SIZE)
            if (checkpoint is None or checkpoint.resume_frame<n_frames) and getattr(restorer, "ltx", None) is not None and restorer.ltx.compiled:
                preparing("Compiling and warming LTX (the first run can take several minutes)")
                from kukkiri.model_lifecycle import warm_ltx
                warm_ltx(restorer.ltx,CLIP)
            source = JobSource(len(frames), maxsize=256,resume_frame=checkpoint.resume_frame if checkpoint is not None else 0)
            producer = threading.Thread(target=produce, args=(frames, source), daemon=True)
        if producer:
            producer.start()
            touched = restore_stream(source, frames, restorer, sink, min_ahead=window, temporal_smoothing=cfg.temporal_smoothing,
                                     clip_cache=clip_cache,cache_namespace=cache_namespace,cache_history=render_history,checkpoint=checkpoint,
                                     stop_requested=review_stop_requested if os.environ.get('KUKKIRI_REVIEW_STOP_FILE') else None,
                                     small_object_boost=cfg.small_object_boost)
            producer.join()
        if "error" in pstats:
            raise pstats["error"]
        if cfg.mask_review is not None:
            # Per-frame membership is internal validation state. The report
            # below is JSON, so retain only its count after checking coverage.
            reviewed_frames = pstats.pop("reviewed_frames", set())
            pstats["n_reviewed_frames"] = len(reviewed_frames)
            missing = sorted(reviewed_frames - set(touched))
            if missing:
                raise RuntimeError(f"Saved masks were scheduled but not restored on {len(missing)} frames; "
                                   f"first section frame indices: {missing[:12]}. Output was not accepted.")
        if n_frames and pstats["n_frames"] < n_frames - max(2, round(fps)):
            raise SourceTruncated(pstats["n_frames"], n_frames, fps)
        writer.close()
        cache_plan_complete=True
    except BaseException as e:
        logger.error(
            f"remaster failed after {done} frames written ({getattr(frames, 'decoded', '?')} decoded, "
            f"{n_frames} expected)"
        )
        frames.stop()
        if source is not None:
            source.abort()
        if producer is not None:
            producer.join(timeout=30)
        if writer is not None: writer.abort()
        why = mux.failure() if mux is not None else None
        if mux is not None: mux.kill()
        if checkpoint is not None: checkpoint.release()
        shutil.rmtree(work, ignore_errors=True)
        if why and isinstance(e, (RuntimeError, OSError, FFmpegError)) and not isinstance(e, SourceTruncated):
            raise RuntimeError(why) from e
        raise
    finally:
        if preview is not None: preview.finish(complete=cache_plan_complete)
        if clip_cache is not None: clip_cache.finish()
        if cache_history is not None: cache_history.save(complete=cache_plan_complete)
    if clip_cache is not None and source is not None and hasattr(source,'timing'):
        source.timing['render_cache']=clip_cache.stats
    remaster_s = time.time() - t2
    n_frames = pstats["n_frames"]
    tracks = pstats["tracks"]
    if repeats:
        off = list(accumulate(repeats, initial=0))
        tracks = [(off[min(s, len(repeats))], off[min(e, len(repeats))], a) for s, e, a in tracks]
    d = {
        **{k: v for k, v in pstats.items() if k != "tracks"},
        "n_windows": source.n_jobs if source else 0,
        "n_frames_touched": len(touched),
    }
    logger.info(f"remaster (detect + restore + encode): {remaster_s:.1f} s, {json.dumps(d)}")
    if source is not None and hasattr(source, "timing"):
        import sys

        print("performance: " + json.dumps(source.timing), file=sys.stderr, flush=True)
    if clip_cache is not None:
        logger.warning('Restored-clip cache: %s',json.dumps(clip_cache.stats))
    reuse_stats=source.timing.get('reuse') if source is not None and hasattr(source,'timing') else None

    if progress:
        progress(ProgressEvent(99.0, "remux", n_frames, n_frames, 5.0))
    try:
        if checkpoint is not None:
            checkpoint.set_result(asdict(RemasterResult(output=str(dst),
                duration_s=float(info.get('duration') or n_frames/fps),frames=n_frames,
                frames_touched=len(touched),n_tracks=int(d.get('n_tracks',0)),n_clips=int(d.get('n_windows',0)),
                detect_s=0.,remaster_s=round(remaster_s,1),total_s=round(time.time()-t0,1),
                width=frames.hw[1],height=frames.hw[0],fps=round(fps,3),source_bitrate=int(input_bitrate or 0),tracks=tracks,
                n_face_tracks=pstats.get('n_face_tracks',0),reuse=reuse_stats)))
        mux.close()
        publish_live()
        output_info={} if part else probe(dst)
        if not part and output_info.get('nb_frames') and int(output_info['nb_frames'])!=n_out:
            raise RuntimeError('Encoded output frame count does not match the completed restoration')
        if not part and output_info.get('width') and (int(output_info['width']),int(output_info['height']))!=(frames.hw[1],frames.hw[0]):
            raise RuntimeError('Encoded output dimensions do not match the completed restoration')
        result=RemasterResult(
            output=str(dst),duration_s=float(info.get('duration') or n_frames/fps),frames=n_frames,
            frames_touched=int(d.get('n_frames_touched',0)),n_tracks=int(d.get('n_tracks',0)),
            n_clips=int(d.get('n_windows',0)),detect_s=0.,remaster_s=round(remaster_s,1),
            total_s=round(time.time()-t0,1),width=frames.hw[1],height=frames.hw[0],fps=round(fps,3),
            source_bitrate=int(input_bitrate or 0),output_bitrate=int(output_info.get('bit_rate') or 0),
            output_bytes=dst.stat().st_size,tracks=tracks,n_face_tracks=pstats.get('n_face_tracks',0),reuse=reuse_stats)
        from kukkiri.reuse import log_summary
        log_summary(logger,reuse_stats,whole_picture=cfg.full_frame)
        if progress: progress(ProgressEvent(100.0,'remux',n_frames,n_frames,0.0))
        if checkpoint is not None: checkpoint.complete()
    except BaseException:
        mux.kill()
        raise
    finally:
        if checkpoint is not None: checkpoint.release()
    shutil.rmtree(work, ignore_errors=True)
    return result
