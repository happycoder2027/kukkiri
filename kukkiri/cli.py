from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import traceback
from pathlib import Path

from kukkiri.device import Device, env_problem, half_broken, pick
from kukkiri.errors import Explained, FFmpegError, NotEnoughDisk
from kukkiri.tools import tool
from kukkiri.weights import MODELS


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".ts", ".m2ts", ".mpg", ".mpeg", ".m4v", ".webm", ".flv"}
SENSITIVITY = {"normal": 1.0, "high": 0.6, "low": 1.4}
RESTORE_SENSITIVITY = {**SENSITIVITY, "high": 0.8}
QUALITY = {"same": 1.0, "smaller": 0.7, "higher": 1.5}
ADD_MOSAIC_THRESHOLD = 0.25
LTX_MIN_VRAM_GB = 7.5
LTX_VR_MIN_VRAM_GB = 30
OUTPUT_TAG = ".kukkiri"


def _bounded_int(text: str, low: int, high: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer from {low} to {high}") from None
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"must be an integer from {low} to {high}")
    return value


def _default_outdir(src: Path) -> Path:
    """The active project's output folder, else next to the source."""
    from kukkiri import project
    active = project.active()
    if active is None:
        return src.parent
    active.output_dir.mkdir(parents=True, exist_ok=True)
    return active.output_dir


def collect_videos(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            found = (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
            out += sorted(f for f in found if OUTPUT_TAG not in f.stem and not any(
                q.name.endswith(".kukkiri-job") for q in f.parents))
        else:
            out.append(p)
    return out


def _confidence(text: str) -> float:
    import argparse
    import math

    try:
        value = float(text)
        if math.isfinite(value) and 0 < value <= 1:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("confidence must be greater than 0 and at most 1")


def _temporal_strength(text: str) -> float:
    import math
    try:
        value = float(text)
        if math.isfinite(value) and 0 <= value <= .9:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("temporal smoothing must be between 0 and 0.9")


def _render_cache_budget(text: str) -> float:
    import math
    try:
        value=float(text)
        if math.isfinite(value) and .1<=value<=10000:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("render cache budget must be between 0.1 and 10000 GB")


def _checkpoint_interval(text):
    import math
    try:
        value=float(text)
        if math.isfinite(value) and 10<=value<=3600: return value
    except ValueError: pass
    raise argparse.ArgumentTypeError('checkpoint interval must be between 10 and 3600 seconds')


def _seconds(text: str) -> float:
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def _windows_nvidia_adapters() -> list[tuple[str, float]] | None:
    import json
    import subprocess

    cmd = "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion | ConvertTo-Json"
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20)
        rows = json.loads(out.stdout)
    except Exception:
        return None
    found = []
    for r in [rows] if isinstance(rows, dict) else rows:
        if "nvidia" in (r.get("Name") or "").lower():
            digits = (r.get("DriverVersion") or "").replace(".", "")[-5:]
            found.append((r["Name"], int(digits) / 100 if digits.isdigit() else 0.0))
    return found


def _setup_line(model: str) -> str:
    import platform

    import torch

    from kukkiri import __version__

    parts = [f"kukkiri {__version__}", model, platform.platform(), f"Python {platform.python_version()}",
             "app install" if (Path(sys.prefix) / "kukkiri.cmd").exists() else
             "Docker" if Path("/.dockerenv").exists() else "own Python install",
             f"torch {torch.__version__}"]
    parts.append(_package_versions())
    if pick() is Device.CUDA:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            parts.append(f"GPU {i} {p.name} {p.total_memory / 2**30:.1f} GB (sm{p.major}{p.minor})")
        driver = _nvidia_driver()
        if driver:
            parts.append(f"driver {driver}")
    ram = _ram_gb()
    if ram:
        parts.append(f"{ram:.0f} GB RAM")
    if pick() is Device.CUDA and half_broken():
        parts.append("kiyo in full precision (half precision gives black areas on this GPU)")
    knobs = [f"{k}=" + ("<path>" if "/" in v or "\\" in v else v)
             for k, v in sorted(os.environ.items()) if k.startswith("KUKKIRI_") and k != "KUKKIRI_COORDINATOR_PID"]
    alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")
    if alloc:
        knobs.append(f"PYTORCH_CUDA_ALLOC_CONF={alloc}")
    if knobs:
        parts.append("settings " + " ".join(knobs))
    return "setup: " + ", ".join(parts)


def _package_versions() -> str:
    import json
    from importlib import metadata

    out = []
    for name in ("tensorrt", "tensorrt-cu13", "tensorrt-cu12", "torch-tensorrt", "torchvision", "triton", "triton-windows",
                 "ltx-core", "ltx-pipelines", "transformers", "PyNvVideoCodec", "av", "numpy", "rfdetr"):
        try:
            v = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        try:
            url = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}").get("url", "")
            commit = next((p for p in url.replace(".zip", "/").replace("#", "/").split("/") if len(p) == 40), "")
            v += f"@{commit[:8]}" if commit else ""
        except (OSError, ValueError):
            pass
        out.append(f"{name} {v}")
    return "packages " + " ".join(out)


def _ltx_mode_line(src: Path, cfg) -> str:
    from kukkiri.remaster import _above_1080p, _ltx_resident_blocks, _ltx_staged
    from kukkiri.video_io import probe

    try:
        big = _above_1080p(probe(src), cfg)
    except Exception:
        big = False
    if _ltx_staged(big):
        return "kiyo-ltx in passes (detect, LTX, then kiyo)"
    keep = _ltx_resident_blocks()
    return "kiyo-ltx in one pass, " + ("the whole model on the GPU" if keep is None else
                                       f"{keep} of 48 model blocks on the GPU, the rest streamed from RAM")


def _input_line(src: Path, dst: Path) -> str:
    import shutil

    from kukkiri.video_io import probe

    try:
        i = probe(src)
        parts = [f"{i['width']}x{i['height']}", f"{i['fps']:.3f} fps", f"{i['video_duration']:.0f} s",
                 f"{i['nb_frames']} frames", f"{i['bit_rate'] / 1e6:.1f} Mbps", f"{src.stat().st_size / 2**30:.2f} GB"]
        parts += [f"pixel shape {i['sar'][0]}:{i['sar'][1]}"] if i["sar"] else []
        parts += [f"rotated {i['rotation']:g}"] if i["rotation"] else []
    except Exception as e:
        parts = [f"not readable here: {str(e)[:150]}"]
    for name, where in (("temp", Path(tempfile.gettempdir())), ("output", dst.parent)):
        try:
            parts.append(f"{shutil.disk_usage(where).free / 2**30:.0f} GB free on the {name} drive")
        except OSError:
            pass
    return f"input: {src.suffix.lower() or 'no extension'} file, " + ", ".join(parts)


def _nvidia_driver() -> str | None:
    import ctypes

    try:
        nvml = ctypes.WinDLL("nvml.dll") if sys.platform == "win32" else ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            return None
        buf = ctypes.create_string_buffer(96)
        ok = nvml.nvmlSystemGetDriverVersion(buf, 96) == 0
        nvml.nvmlShutdown()
        return buf.value.decode() if ok else None
    except (OSError, AttributeError):
        return None


def _ram_gb() -> float | None:
    if sys.platform == "win32":
        from kukkiri.remaster import _windows_ram_gb

        return _windows_ram_gb()
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def _gpu_problem() -> str | None:
    import torch

    if pick() is not Device.CUDA:
        return None
    if not torch.cuda.is_available():
        need = "kukkiri needs an NVIDIA GTX 16-series / RTX 20-series or newer GPU and driver 580 or newer."
        found = _windows_nvidia_adapters() if sys.platform == "win32" else None
        if found == []:
            return f"no NVIDIA GPU found. {need}"
        if found:
            name, version = found[0]
            update = " Newer drivers: nvidia.com/drivers" if version < 580 else ""
            return f"found {name} with driver {version:.2f}, which kukkiri cannot use. {need}{update}"
        return "no usable NVIDIA GPU found. kukkiri needs an NVIDIA GPU and driver 580 or newer."
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (7, 5):
        return (f"{torch.cuda.get_device_name()} (compute capability {major}.{minor}) is not supported. "
                "kukkiri needs an NVIDIA GTX 16-series / RTX 20-series or newer GPU.")
    return None


def _restore(args) -> int:
    problem = _gpu_problem()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    from kukkiri.weights import default_dir, download, missing, version_of

    try:
        version = version_of(args.model)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.model = f"kiyo-{version}"
    if getattr(args, "mask_project", None) and (args.full_frame or getattr(args, "vr", None)):
        print("error: --mask-project uses region restoration and cannot be combined with --full-frame or --vr", file=sys.stderr)
        return 1
    from kukkiri.weights import is_ltx

    if pick() is not Device.CUDA and (is_ltx(version) or getattr(args, "vr", None)):
        print(f"error: {'VR' if getattr(args, 'vr', None) else args.model} needs an NVIDIA GPU for now; use {MODELS[0]} "
              "without --vr on this machine", file=sys.stderr)
        return 1
    if is_ltx(version):
        import torch

        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gb < LTX_MIN_VRAM_GB:
            print(f"error: {args.model} needs a GPU with at least {LTX_MIN_VRAM_GB} GB of memory ({torch.cuda.get_device_name()}"
                  f" has {gb:.0f} GB); use {MODELS[0]} instead", file=sys.stderr)
            return 1
        if getattr(args, "vr", None) and gb < LTX_VR_MIN_VRAM_GB:
            print(f"error: VR with {args.model} needs a GPU with at least {LTX_VR_MIN_VRAM_GB} GB of memory "
                  f"({torch.cuda.get_device_name()} has {gb:.0f} GB: two 4K eyes do not fit next to the model yet); "
                  f"restore VR with {MODELS[0]} instead", file=sys.stderr)
            return 1
    if args.full_frame and (not is_ltx(version) or getattr(args, "vr", None)):
        print("error: --full-frame needs --model kiyo-ltx-v1, and does not work with --vr", file=sys.stderr)
        return 1
    if getattr(args, "low_ram", False):
        os.environ["KUKKIRI_LOW_RAM"] = "1"
    from kukkiri import limits

    for flag, env, low in (("gpu_memory", limits.GPU_MEMORY_ENV, limits.MIN_GPU_MEMORY_GB),
                           ("ram", limits.RAM_ENV, limits.MIN_RAM_GB), ("gpu_time", limits.GPU_TIME_ENV, limits.MIN_GPU_TIME)):
        value = getattr(args, flag, None)
        if value is not None:
            if value < low or (flag == "gpu_time" and value > 100):
                print(f"error: --{flag.replace('_', '-')} must be {low:g} or more" + (" and at most 100" if flag == "gpu_time" else ""),
                      file=sys.stderr)
                return 1
            os.environ[env] = f"{value:g}"
    limits.apply()
    print(_setup_line(args.model), file=sys.stderr)
    from kukkiri.remaster import sweep_stale_work

    sweep_stale_work()
    weights = Path(args.weights) if args.weights else default_dir(version)
    if missing(weights, version):
        print(f"downloading the {args.model} model weights into {weights}", file=sys.stderr)
        try:
            download(weights, log=lambda m: print(m, file=sys.stderr), version=version)
        except Exception as e:
            print(f"error: could not download the weights: {e}", file=sys.stderr)
            return 1
    args.weights = str(weights)
    if getattr(args, "vr", None):
        from kukkiri.weights import VR_VERSION, vr_dir, vr_missing

        if vr_missing(weights):
            print(f"downloading the VR detector into {vr_dir(weights)}", file=sys.stderr)
            try:
                download(vr_dir(weights), log=lambda m: print(m, file=sys.stderr), version=VR_VERSION)
            except Exception as e:
                print(f"error: could not download the VR detector: {e}", file=sys.stderr)
                return 1
    videos = collect_videos(args.input)
    if getattr(args, "mask_project", None) and (len(videos) != 1 or len(args.input) != 1 or Path(args.input[0]).is_dir()):
        print("error: --mask-project requires one video file", file=sys.stderr)
        return 1
    if not videos:
        print("error: no videos found", file=sys.stderr)
        return 1
    from kukkiri import health

    health.hide_names(v.stem for v in videos)
    health.hide_names({str(v.parent.resolve()) for v in videos} | ({str(Path(args.output).resolve())} if args.output else set()),
                      "folder")
    if len(args.input) == 1 and len(videos) == 1 and not Path(args.input[0]).is_dir():
        src = videos[0]
        dst = Path(args.output) if args.output else _default_outdir(src) / f"{src.stem}{_tag(args)}.mp4"
        try:
            return (_add_mosaic_one if args.cmd == "add-mosaic" else _restore_one)(src, dst, args)
        except (FFmpegError, MemoryError, NotEnoughDisk, Explained) as e:
            from kukkiri.health import log_hint

            print(f"failed: {src}: {e or 'out of memory'}{log_hint()}", file=sys.stderr)
            return 1
    outdir = Path(args.output) if args.output else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    results, used = {}, set()
    for i, src in enumerate(videos, 1):
        dst = (outdir or _default_outdir(src)) / f"{src.stem}{_tag(args)}.mp4"
        n = 2
        while dst in used:
            dst = dst.with_name(f"{src.stem}{_tag(args)} ({n}).mp4")
            n += 1
        used.add(dst)
        print(f"[{i}/{len(videos)}] {src}", file=sys.stderr)
        try:
            one = _add_mosaic_one if args.cmd == "add-mosaic" else _restore_one
            results[src] = "restored" if one(src, dst, args) == 0 else "declined"
        except Exception as e:
            print(f"\nfailed: {src}: {e if isinstance(e, (MemoryError, NotEnoughDisk, Explained)) else repr(e)}", file=sys.stderr)
            results[src] = "failed"
    counts = {k: sum(v == k for v in results.values()) for k in ("restored", "declined", "failed")}
    if args.cmd == "add-mosaic":
        print(f"batch done: {counts['restored']} mosaicked, {counts['failed']} failed", file=sys.stderr)
    else:
        print(f"batch done: {counts['restored']} restored, {counts['declined']} declined, {counts['failed']} failed",
              file=sys.stderr)
    for src, r in results.items():
        if r != "restored":
            print(f"  {r}: {src}", file=sys.stderr)
    return 1 if counts["failed"] else 0


def _tag(args) -> str:
    if args.cmd == "add-mosaic":
        return f"{OUTPUT_TAG}-mosaic"
    tag = f"{OUTPUT_TAG}-{args.model}"
    if args.start or args.duration:
        tag += "." + "_".join(t.replace(":", "-") for t in (args.start or "0", args.duration) if t)
    return tag


def _add_mosaic_one(src: Path, dst: Path, args) -> int:
    import time

    from kukkiri.add_mosaic import add_mosaic

    if getattr(args, "_detector", None) is None:
        from kukkiri.detector import CensorDetector, RFDETRSize
        from kukkiri.weights import detector_checkpoint, detector_size, version_of

        threshold = args.threshold if args.threshold is not None else ADD_MOSAIC_THRESHOLD * SENSITIVITY[args.sensitivity]
        args._detector = CensorDetector(detector_checkpoint(Path(args.weights)), threshold=threshold, device=pick().value,
                                        size=RFDETRSize(detector_size(version_of(args.model))))
    t0 = time.time()
    done, n = add_mosaic(src, dst, args._detector, block=args.block, ffmpeg=args.ffmpeg,
                     progress=lambda pct: print(f"\rmosaic: {pct:5.1f}%   ", end="", file=sys.stderr, flush=True))
    print(f"\ndone: {dst} ({done} of {n} frames mosaicked, {time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


def _restore_one(src: Path, dst: Path, args) -> int:
    from kukkiri.errors import AlreadyRemasteredError, NotRemasterableError
    from kukkiri.gate import scan_keyframes
    from kukkiri.remaster import remaster
    from kukkiri.video_io import cut_section
    from kukkiri.weights import detector_checkpoint

    weights = Path(args.weights)
    if getattr(args, "mask_project", None):
        from kukkiri.mask_review import load

        from kukkiri.mask_review import project_without_original, fingerprint

        args._mask_review = project_without_original(load(Path(args.mask_project), src))
        project = args._mask_review
        print(f"reviewed masks loaded: {fingerprint(project)}; "
              f"{sum(r['enabled'] for r in project['regions'])} enabled regions, "
              f"{sum(len(r.get('brushes', {})) for r in project['regions'])} painted frames; automatic detection disabled",
              file=sys.stderr)
        first = _seconds(args.start or "0") * project["fps"]
        last = (first + _seconds(args.duration) * project["fps"]) if args.duration else project["frames"]
        if not any(r["enabled"] and r["end"] >= first and r["start"] < last for r in project["regions"]):
            print("skipped: no enabled reviewed regions overlap this section", file=sys.stderr)
            return 2
    if args.start or args.duration:
        with tempfile.TemporaryDirectory(prefix="kukkiri_cut_", ignore_cleanup_errors=True) as tmp:
            start, duration = _seconds(args.start or "0"), _seconds(args.duration) if args.duration else None
            until = f"+ {args.duration}" if args.duration else "to the end"
            print(f"cutting {args.start or '0'} {until}", file=sys.stderr)
            section = cut_section(src, Path(tmp) / "section.mp4", start, duration, ffmpeg=args.ffmpeg)
            return _run_remaster(remaster, section, dst, weights, args, original=src, section=(start, duration))
    if not args.skip_check and not args.full_frame and not getattr(args, "mask_project", None) and getattr(args,"detector","rfdetr")=="rfdetr":
        from kukkiri.weights import detector_size, version_of

        scan = scan_keyframes(src, detector_checkpoint(weights), ffmpeg=args.ffmpeg, size=detector_size(version_of(args.model)))
        print(f"check: mosaic on {scan.mosaic_frac:.1%} of keyframes, uncensored on {scan.genital_frac:.1%}"
              f" ({scan.keyframes} keyframes, {scan.seconds:.0f} s)", file=sys.stderr)
        if not scan.restorable:
            err = scan.error(scan.reason)
            kind = "already uncensored or restored" if isinstance(err, AlreadyRemasteredError) else "nothing to restore"
            assert isinstance(err, (AlreadyRemasteredError, NotRemasterableError))
            print(f"skipped: {kind} ({scan.reason}). Use --skip-check to restore anyway.", file=sys.stderr)
            return 2
    return _run_remaster(remaster, src, dst, weights, args)


def _run_remaster(remaster, src: Path, dst: Path, weights: Path, args, original: Path | None = None,
                  section: tuple | None = None) -> int:
    import time

    print(_input_line(Path(original or src), Path(dst)) + (f", section {section[0]:g} s + {section[1] or 'to the end'}"
                                                          if section else ""), file=sys.stderr)

    recent = {}

    def progress(ev):
        from kukkiri.split import ETA_WINDOW_S

        if ev.detail:
            print(f"\n{ev.stage}: {ev.detail}", file=sys.stderr, flush=True)
            return
        this_pass = " in this pass" if ev.stage in ("detect", "ltx") else ""
        eta = f", {ev.eta_s / 60:.1f} min left{this_pass}" if ev.eta_s else ""
        now, seen = time.monotonic(), recent.setdefault(ev.stage, [])
        if seen and ev.frames_done < seen[-1][1]:
            seen.clear()
        seen.append((now, ev.frames_done))
        while now - seen[0][0] > ETA_WINDOW_S:
            seen.pop(0)
        dt = now - seen[0][0]
        fps = f", {(ev.frames_done - seen[0][1]) / dt:.0f} fps" if ev.stage == "remaster" and dt > 2 else ""
        print(f"\r{ev.stage}: {ev.pct:5.1f}%{eta}{fps}   ", end="", file=sys.stderr, flush=True)

    from kukkiri.remaster import RemasterConfig

    from kukkiri.weights import detector_size, is_ltx, version_of

    version = version_of(args.model)
    small = not args.max_1080p and _small_gpus(args)
    if small:
        print("videos above 1080p are restored at 1080p on GPUs under 8 GB", file=sys.stderr)
    cfg = RemasterConfig(detector_size=detector_size(version),
                         detector_backend=getattr(args,"detector","rfdetr"),detector_weights=getattr(args,"detector_weights",None),
                         max_pixels=1920 * 1088 if args.max_1080p or small else None,
                         threshold_scale=(SENSITIVITY if getattr(args, "vr", None) else RESTORE_SENSITIVITY)[args.sensitivity],
                         ltx=is_ltx(version), max_fps=0.0 if args.keep_fps else None, vr=getattr(args, "vr", None),
                         vr_lens=getattr(args, "vr_lens", "equirect"), full_frame=args.full_frame, codec=args.codec,
                         gap=getattr(args, "gap", 6), min_length=getattr(args, "min_track_length", 2),
                         mask_padding=getattr(args, "mask_padding", 0),
                         small_object_boost=getattr(args,'small_object_boost',False),
                         temporal_smoothing=getattr(args, "temporal_smoothing", 0.),
                         render_cache=not getattr(args,"no_render_cache",False),
                         render_cache_dir=getattr(args,"render_cache_dir",None),
                         render_cache_gb=getattr(args,"render_cache_gb",10.),
                         checkpoint=not getattr(args,'no_checkpoints',False),
                         checkpoint_interval_s=getattr(args,'checkpoint_seconds',120.),
                         ltx_compile=not getattr(args, "no_ltx_compile", False),
                         mask_review=getattr(args, "_mask_review", None),
                         review_offset_s=section[0] if section else 0.,
                         bitrate_factor=QUALITY[getattr(args, "quality", "same")])
    if cfg.ltx and not cfg.full_frame and pick() is Device.CUDA:
        print(_ltx_mode_line(Path(src), cfg), file=sys.stderr)
    existed = Path(dst).exists()
    gpus = _split_gpus(args, src, dst, cfg)
    if gpus:
        from functools import partial

        from kukkiri.split import remaster_split

        minutes = float(os.environ.get("KUKKIRI_SPLIT_MINUTES", SPLIT_PART_MIN))
        remaster = partial(remaster_split, gpus=gpus, part_minutes=minutes, original=original, section=section,
                           restart=getattr(args, "restart", False))
    from kukkiri.mux import partial_path

    print(f"watch it while it restores: open {partial_path(dst)} in VLC once it appears", file=sys.stderr)
    _RAN[0] = True
    try:
        # A temporary cut is only the decoder input. Preserve the real source
        # for persistent cache identity/location and source bitrate metadata.
        source_options={'original':original} if original is not None and not gpus else {}
        r = remaster(src, dst, weights, config=cfg, threshold=args.threshold, ffmpeg=args.ffmpeg, progress=progress,
                     **source_options)
    except BaseException as e:
        from kukkiri.split import JobBusy

        if isinstance(e, JobBusy):
            raise
        if not existed and not gpus:
            Path(dst).unlink(missing_ok=True)
        if _out_of_ram(e):
            raise MemoryError("kukkiri ran out of system memory (RAM and page file). Close other programs, enlarge the "
                              "page file, or use kiyo-v4") from e
        why = _explain(e)
        if why:
            print("\n" + "".join(traceback.format_exception(e))[-4000:], file=sys.stderr)
            raise Explained(why) from e
        raise
    print(f"\ndone: {r.output} ({r.frames_touched} of {r.frames} frames restored, {r.total_s:.0f} s)", file=sys.stderr)
    if not r.frames_touched:
        if cfg.mask_review is not None:
            print("no frames restored: no enabled reviewed masks overlap this section. "
                  "Check the region checkboxes and start/end frame ranges in Review masks.", file=sys.stderr)
        elif getattr(r, "n_face_tracks", 0) and not r.n_tracks:
            print(f"no frames restored: the detector classified the detected regions as faces "
                  f"({r.n_face_tracks} tracks), which are left unchanged. A synthetic mosaic on another object "
                  "can also be misclassified this way; gap filling and mask expansion cannot correct its class.",
                  file=sys.stderr)
        else:
            print("no mosaics found, so the video is unchanged. If it has one, try --sensitivity high, or --full-frame "
                  "(kiyo-ltx only; redraws the whole picture, needs a high-VRAM GPU)", file=sys.stderr)
    if args.previews:
        from kukkiri.preview import make_previews

        make_previews(src, Path(r.output), r, ffmpeg=args.ffmpeg, log=lambda m: print(m, file=sys.stderr))
    return 0


SPLIT_PART_MIN = 10
SPLIT_FROM_MIN = 15


def _split_gpus(args, src: Path, dst: Path, cfg) -> list[int | None] | None:
    from kukkiri.device import Device, pick
    from kukkiri.split import job_dir

    spec = getattr(args, "gpus", None)
    if spec:
        return _parse_gpus(spec)
    if os.environ.get("KUKKIRI_SPLIT") == "0" or pick() is not Device.CUDA:
        return None
    from kukkiri.video_io import probe

    info = probe(src)
    if cfg.ltx:
        from kukkiri.remaster import _above_1080p, _ltx_staged

        if _ltx_staged(_above_1080p(info, cfg)):
            return None
    if job_dir(dst).exists() and not getattr(args, "restart", False):
        return [args.gpu]
    if cfg.mask_review is not None and cfg.checkpoint and cfg.render_cache:
        return None  # Preserve continuous object history in the recovery pipeline.
    return [args.gpu] if float(info.get("duration") or 0) >= SPLIT_FROM_MIN * 60 else None


def _parse_gpus(spec: str) -> list[int]:
    n = _nvidia_gpu_count() or 1
    try:
        gpus = list(range(n)) if spec == "all" else [int(g) for g in spec.split(",")]
    except ValueError:
        raise SystemExit(f"error: --gpus {spec}: give GPU numbers like 0,1, or all") from None
    if not gpus or any(not 0 <= g < n for g in gpus):
        raise SystemExit(f"error: --gpus {spec}: this machine has " + ("GPU 0" if n == 1 else f"GPUs 0 to {n - 1}"))
    return gpus


WINDOWS_CRASH = 3221225477
_SEND_LOG = "If it keeps happening, please send the log (Save log in the app)."


def _explain(e: BaseException) -> str | None:
    import torch

    text = f"{type(e).__name__}: {e}"
    if isinstance(e, torch.OutOfMemoryError) or "OutOfMemoryError" in text or "CUDA out of memory" in text:
        from kukkiri import limits

        if limits.gpu_gb(1e9) < 1e9:
            return (f"the GPU ran out of memory within the {limits.gpu_gb(1e9):g} GB limit (Resource use: GPU memory). "
                    "Raise the limit, turn on 'Limit to 1080p' for 4K videos, or restore a shorter section. " + _SEND_LOG)
        return ("the GPU ran out of memory. Close other programs that use the GPU (games, video players, browsers "
                "playing video), turn on 'Limit to 1080p' for 4K videos, or restore a shorter section. " + _SEND_LOG)
    low_ram = ""
    if "StreamStalled" in text or "restore stalled" in text:
        stall = float(os.environ.get("KUKKIRI_STALL_S", "900"))
        when = f"{stall / 60:g} minutes" if stall >= 60 else f"{stall:g} seconds"
        return (f"the restore stopped making progress for {when}. This usually means the GPU or system memory is "
                "full and the computer is swapping. Close other programs and start it again." + low_ram + " " + _SEND_LOG)
    if f"exit {WINDOWS_CRASH}" in text:
        return ("the restore crashed (Windows error 0xC0000005), usually because system memory ran out. Close other "
                "programs and start it again." + low_ram + " " + _SEND_LOG)
    return None


def _out_of_ram(e: BaseException) -> bool:
    import torch

    if sys.platform != "win32":
        return False
    if "cuMemHostAlloc" in str(e):
        return True
    return isinstance(e, torch.OutOfMemoryError) and torch.cuda.mem_get_info()[0] > 2 * 2**30


def _check(args) -> int:
    import json
    import shutil
    import subprocess

    from kukkiri.weights import RELEASES, default_dir, download_size, is_ltx, missing, pending_bytes, verify, version_of

    def emit(item, status, detail, item_args=None, **kw):
        print(json.dumps({"item": item, "item_args": item_args or {}, "status": status, "detail": detail, "args": kw},
                         ensure_ascii=False), flush=True)

    version = version_of(args.model)
    model = f"kiyo-{version}"
    weights = Path(args.weights) if args.weights else default_dir(version)
    problem = _gpu_problem()
    import torch

    nvidia = pick() is Device.CUDA
    if not nvidia:
        emit("Graphics card", "ok", "{name}", name={Device.MPS: "Apple GPU", Device.CPU: "CPU"}[pick()])
    elif problem:
        if not torch.cuda.is_available():
            emit("Graphics card", "fail", "no NVIDIA GPU found")
        else:
            emit("Graphics card", "fail", "{name}: needs a GTX 16-series / RTX 20-series or newer",
                 name=torch.cuda.get_device_name())
    else:
        emit("Graphics card", "ok", "{name}", name=torch.cuda.get_device_name())
    driver = None
    try:
        import pynvml

        pynvml.nvmlInit()
        driver = pynvml.nvmlSystemGetDriverVersion()
    except Exception:
        found = _windows_nvidia_adapters() if sys.platform == "win32" else None
        driver = f"{found[0][1]:.2f}" if found else None
    if driver:
        old = float(".".join(str(driver).split(".")[:2])) < 580
        emit("NVIDIA driver", "fail" if old else "ok",
             "{version}: update to 580 or newer (nvidia.com/drivers)" if old else "{version}", version=driver)
    if nvidia and not problem:
        free, total = (b / 1e9 for b in torch.cuda.mem_get_info())
        busy = free < 2.0
        emit("GPU memory", "warn" if busy else "ok",
             "{free} of {total} GB free: close other programs using the GPU" if busy else "{free} of {total} GB free",
             free=f"{free:.1f}", total=f"{total:.1f}")
    if is_ltx(version):
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if nvidia and not problem else 0.0
        if not nvidia:
            emit("{model} on this machine", "fail", "needs an NVIDIA GPU: pick {other}", {"model": "kiyo-ltx"}, other=MODELS[0])
        elif problem:
            pass
        elif gb < LTX_MIN_VRAM_GB:
            emit("{model} on this machine", "fail", "needs a GPU with 8 GB or more ({gb} GB here): pick {other}",
                 {"model": "kiyo-ltx"}, gb=f"{gb:.0f}", other=MODELS[0])
        elif gb < LTX_VR_MIN_VRAM_GB:
            emit("{model} on this machine", "info", "runs ({gb} GB GPU), slower than on 32 GB; for VR video pick {other}",
                 {"model": "kiyo-ltx"}, gb=f"{gb:.0f}", other=MODELS[0])
        else:
            emit("{model} on this machine", "ok", "runs at full speed, VR included", {"model": "kiyo-ltx"})
    where = weights
    while not where.exists() and where != where.parent:
        where = where.parent
    free = shutil.disk_usage(where).free / 1e9
    need = pending_bytes(version, weights) / 1e9 if missing(weights, version) else 0.0
    if need and free < need + 5:
        emit("Free disk space", "warn", "{free} GB free on {path}: the {model} download needs about {size}",
             free=f"{free:.0f}", path=str(where), model="kiyo-ltx" if is_ltx(version) else model, size=download_size(version, weights))
    else:
        emit("Free disk space", "warn" if free < 5 else "ok",
             "{free} GB free on {path}: free some space before restoring" if free < 5 else "{free} GB free on {path}",
             free=f"{free:.0f}", path=str(where))
    shown = "kiyo-ltx" if is_ltx(version) else model
    if missing(weights, version):
        emit("Model files ({model})", "info", "not downloaded yet: the first restore downloads them (about {size})",
             {"model": shown}, size=download_size(version, weights))
    elif verify(weights, version):
        emit("Model files ({model})", "fail", "damaged: delete {path} and restore again to download them anew",
             {"model": shown}, path=str(weights))
    else:
        emit("Model files ({model})", "ok", "downloaded and verified", {"model": shown})
    ff = shutil.which(args.ffmpeg)
    if ff:
        out = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split()
        emit("ffmpeg", "ok", "{version}", version=out[2] if len(out) > 2 else ff)
    else:
        emit("ffmpeg", "fail", "not found")
    if nvidia:
        prepared = any(weights.glob("export_*/*.engine")) and (half_broken() or any(weights.glob("primary_steps/*.ep")))
        emit("GPU preparation", "ok" if prepared else "info",
             "done" if prepared else "not yet: the first restore takes 10 to 20 minutes longer")
    return 0


def _nvidia_gpu_count() -> int | None:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return sum(line.startswith("GPU ") for line in out.stdout.splitlines()) if out.returncode == 0 else None


def _small_gpus(args) -> bool:
    from kukkiri.remaster import _small_card

    if not getattr(args, "gpus", None):
        return _small_card()
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        mib = [float(x) for x in out.stdout.split()] if out.returncode == 0 else []
    except (OSError, ValueError, subprocess.TimeoutExpired):
        mib = []
    gpus = _parse_gpus(args.gpus)
    if not mib or any(g >= len(mib) for g in gpus):
        return _small_card()
    return any(mib[g] < 7.5 * 1024 for g in gpus)


_RAN = [False]


def parser():
    from functools import partial
    p = argparse.ArgumentParser(prog="kukkiri", description="Restore mosaic-censored video, or add mosaics.")
    p.add_argument("--project", metavar="FOLDER",
                   help="keep masks, caches, checkpoints and default outputs in this kukkiri project folder "
                        "instead of next to each video (created if missing)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore", help="restore videos")
    r.add_argument("input", nargs="+", help="video files and/or folders (searched recursively)")
    r.add_argument("-o", "--output", help="output mp4 for one input file, else an output folder "
                   "(default: <name>.kukkiri-<model>.mp4 next to each input)")
    r.add_argument("--model", help=f"model to restore with: {', '.join(MODELS)} (default: the latest, {MODELS[0]}); "
                   "restored files are named after it")
    r.add_argument("--previews", action="store_true",
                   help="also write up to 3 watermarked before/after clips of the most restored moments")
    r.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder); "
                   "missing weights are downloaded on first use")
    r.add_argument("--threshold", type=_confidence, default=None, help="detector score threshold (0–1; default: by resolution)")
    r.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                   help="how readily mosaics are detected: high also finds faint or small ones, low makes fewer "
                   "false detections (ignored with --threshold)")
    r.add_argument("--start", help="restore only from this time (seconds, mm:ss or hh:mm:ss)")
    r.add_argument("--mask-project", help="restore only enabled regions from a reviewed mask project; "
                   "skips detection and input screening, supports --start/--duration, not --full-frame or --vr")
    r.add_argument("--gap", type=partial(_bounded_int, low=0, high=120), default=6, metavar="FRAMES",
                   help="bridge up to this many missed frames between detections (0-120, default: 6); "
                   "larger values can connect unrelated areas; never bridges scene cuts")
    r.add_argument("--min-track-length", type=partial(_bounded_int, low=1, high=30), default=2, metavar="FRAMES",
                   help="minimum track span, including filled gaps (1-30, default: 2); use 1 to keep single-frame finds")
    r.add_argument('--small-object-boost',action='store_true',help='magnify small primary-model targets up to 4x within the existing model input; may help remaining mosaic blocks')
    r.add_argument("--mask-padding", type=partial(_bounded_int, low=0, high=256), default=0, metavar="PIXELS",
                   help="extra mask expansion at processing resolution (0-256, default: 0); "
                   "covers mosaic edges but may redraw surrounding detail")
    r.add_argument("--duration", help="restore only this long (seconds, mm:ss or hh:mm:ss)")
    r.add_argument("--temporal-smoothing", type=_temporal_strength, default=0., metavar="WEIGHT",
                   help="motion-aligned influence of the previous restoration (0-0.9, default: off); "
                   "try 0.4 to reduce texture flicker; higher values may soften detail and add processing time")
    r.add_argument("--no-render-cache",action="store_true",
                   help="disable reuse of unchanged restored AI clips; blending is always replayed")
    r.add_argument("--render-cache-dir",help="persistent AI clip cache folder (default: <source filename>.kukkiri-cache beside the source)")
    r.add_argument("--render-cache-gb",type=_render_cache_budget,default=10.,metavar="GB",
                   help="maximum disk space per cache folder for AI clips (0.1-10000 GB, default: 10)")
    r.add_argument('--no-checkpoints',action='store_true',help='disable durable reviewed-mask recovery checkpoints')
    r.add_argument('--checkpoint-seconds',type=_checkpoint_interval,default=120.,metavar='SECONDS',
                   help='reviewed-mask checkpoint interval in processing time (10-3600 seconds, default: 120)')
    r.add_argument("--skip-check", action="store_true", help="restore even if the input looks uncensored")
    r.add_argument("--max-1080p", action="store_true", help="serve sources above 1080p at 1080p (faster, smaller)")
    r.add_argument("--low-ram", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--gpu-memory", type=float, metavar="GB", help="the most GPU memory kukkiri aims to use (8 or more), to "
                   "leave room for other programs; less is slower")
    r.add_argument("--ram", type=float, metavar="GB", help="the most system memory kukkiri aims to use (16 or more); "
                   "less is slower")
    r.add_argument("--gpu-time", type=float, metavar="PERCENT", help="the share of the GPU's time kukkiri takes (10 "
                   "to 100, default 100): it rests in between so other programs stay smooth; slower")
    r.add_argument("--keep-fps", action="store_true", help="kiyo-ltx: keep sources above 30 fps at their full frame "
                   "rate (about twice as slow; by default they are restored at 30 fps)")
    r.add_argument("--full-frame", action="store_true", help="kiyo-ltx: redraw the whole picture instead of finding the "
                   "mosaics, for mosaics that are not found otherwise. Slow, needs a high-VRAM GPU, and "
                   "also redraws faces and areas without a mosaic; leave it off for ordinary censored video")
    r.add_argument("--no-ltx-compile", action="store_true", help="kiyo-ltx: skip compilation and its warmup for faster "
                   "preparation; processing can be slower. Whole-picture mode already skips compilation")
    r.add_argument("--vr", choices=["sbs"], help="VR180 video layout: sbs = side-by-side eyes; the VR detector is "
                   "downloaded on first use")
    r.add_argument("--vr-lens", choices=["equirect", "fisheye"], default="equirect",
                   help="with --vr, the image the studio pixelated: equirect (default), or fisheye for studios whose "
                   "mosaic was pixelated in the camera's fisheye image (its blocks bend into fans near the bottom of "
                   "each eye)")
    r.add_argument("--codec", choices=["h264", "hevc"], default="h264", help="output video: h264 (plays everywhere, "
                   "default) or hevc (about a third smaller at the same quality; needs a newer player)")
    r.add_argument("--quality", choices=list(QUALITY), default="same", help="output size and quality: same (about the "
                   "source's bitrate, default), smaller (about 0.7x, a little softer) or higher (about 1.5x)")
    r.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    r.add_argument("--gpu", type=int, help="which NVIDIA GPU to use, numbered as in nvidia-smi (default: the first)")
    r.add_argument("--gpus", help="restore each video split across these NVIDIA GPUs at once, e.g. 0,1 or all; an "
                   "interrupted run resumes when run again")
    r.add_argument("--restart", action="store_true", help="with --gpus: start over instead of resuming an "
                   "unfinished split restore")
    r.add_argument("-v", "--verbose", action="store_true")
    m = sub.add_parser("add-mosaic", help="add mosaics: a block mosaic over the areas that are normally censored")
    m.add_argument("input", nargs="+", help="video files and/or folders (searched recursively)")
    m.add_argument("-o", "--output", help="output mp4 for one input file, else an output folder "
                   "(default: <name>.kukkiri-mosaic.mp4 next to each input)")
    m.add_argument("--block", type=int, default=None, help="mosaic block size in pixels (default: frame height / 36)")
    m.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                   help="how readily the areas to mosaic are found: high misses fewer (and may mosaic a few things that are "
                   "not), low mosaics fewer false finds (ignored with --threshold)")
    m.add_argument("--threshold", type=float, default=None, help=f"detector score threshold (default: "
                   f"{ADD_MOSAIC_THRESHOLD}, scaled by --sensitivity)")
    m.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder); "
                   "missing weights are downloaded on first use")
    m.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    m.add_argument("--gpu", type=int, help="which NVIDIA GPU to use, numbered as in nvidia-smi (default: the first)")
    m.add_argument("-v", "--verbose", action="store_true")
    m.set_defaults(model=None, start=None, duration=None, vr=None)
    review = sub.add_parser("detect", help="detect regions and save an editable mask project; no restoration")
    review.add_argument("input")
    review.add_argument("-o", "--output", required=True, help="mask project JSON")
    review.add_argument("--weights", help="installed model weights folder (only the detector is loaded)")
    review.add_argument("--model", default="kiyo-v4")
    review.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    review.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal")
    review.add_argument("--threshold", type=_confidence, default=None,
                        help="custom confidence cutoff, 0 < value <= 1; overrides --sensitivity")
    review.add_argument("--gap", type=partial(_bounded_int, low=0, high=120), default=6)
    review.add_argument("--start", type=_seconds, default=0., help="detect only from this source time")
    review.add_argument("--duration", type=_seconds, help="detect only this long; masks keep original frame numbers")
    review.add_argument("--gpu", type=int)
    review.add_argument('--separate-instances',action='store_true',help='keep detector instances separate even when their boxes/masks overlap')
    review.add_argument('--object-slots',type=partial(_bounded_int,low=0,high=32),default=0,
                        help='fixed named object slots for this detection interval (0=unlimited, 1-32=finite identities)')
    review.add_argument('--ranges-file',help='JSON list of half-open source-frame detection intervals')
    review.add_argument('--batch-size',type=partial(_bounded_int,low=0,high=64),default=0,
                        help='detection batch limit (0=automatic; TensorRT uses its fixed engine size)')
    review.add_argument('--progress-dir',help='detection checkpoint directory (default: next to source)')
    review.add_argument('--no-resume',action='store_true',help='discard saved detection progress for this run')
    review.add_argument('--decoder',choices=('ffmpeg','opencv'),default='ffmpeg',help='detection decoder (FFmpeg stops on corrupt frames)')
    from kukkiri.detector_backends import CHOICES
    for detector_parser in (r,review):
        detector_parser.add_argument("--detector",choices=list(CHOICES),default="rfdetr",help="mosaic detector, independent of restoration model")
        detector_parser.add_argument("--detector-weights",help="custom mosaic-trained YOLO segmentation .pt checkpoint")
    w = sub.add_parser("_parts")
    w.add_argument("job")
    w.add_argument("parts")
    w.add_argument("--weights", required=True)
    w.add_argument("--ffmpeg", default=tool("ffmpeg"))
    d = sub.add_parser("download-weights", help="download and verify the model weights")
    d.add_argument("dest", nargs="?", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder)")
    d.add_argument("--model", help=f"which model: {', '.join(MODELS)} (default: the latest)")
    d.add_argument("--base-url", help="download location, if not the default")
    c = sub.add_parser("check", help="check this machine: GPU, driver, memory, disk, model files, ffmpeg")
    c.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder)")
    c.add_argument("--model", help=f"which model: {', '.join(MODELS)} (default: the latest)")
    c.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    c.add_argument("--gpu", type=int, help="which NVIDIA GPU to use, numbered as in nvidia-smi (default: the first)")
    return p


def main(argv: list[str] | None = None) -> None:
    p=parser()
    args = p.parse_args(argv)
    if args.project:
        from kukkiri import project
        try:
            folder = Path(args.project)
            project.activate(project.Project.open(folder) if (folder / project.FILE).exists()
                             else project.Project.create(folder))
        except (project.ProjectError, OSError) as error:
            p.error(f"--project: {error}")
    if getattr(args,"detector_weights",None) and getattr(args,"detector","rfdetr")!="yolo-custom":
        p.error("--detector-weights requires --detector yolo-custom")
    if getattr(args,"detector",None)=="yolo-custom":
        checkpoint=Path(args.detector_weights) if args.detector_weights else None
        if checkpoint is None or not checkpoint.is_file() or checkpoint.suffix.lower()!=".pt":
            p.error("choose an existing YOLO segmentation .pt file with --detector-weights")
    if getattr(args, "gpus", None):
        args.gpu = _parse_gpus(args.gpus)[0]
    if getattr(args, "gpu", None) is not None:
        n = _nvidia_gpu_count()
        if n is not None and not 0 <= args.gpu < n:
            print(f"error: --gpu {args.gpu}: this machine has " + ("GPU 0" if n == 1 else f"GPUs 0 to {n - 1}"),
                  file=sys.stderr)
            sys.exit(1)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    problem = env_problem()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        sys.exit(1)
    if args.cmd == "detect":
        from kukkiri import health
        from kukkiri.detector import CensorDetector
        from kukkiri.mask_review import inspect_source, scan, save
        from kukkiri.weights import default_dir, detector_checkpoint, detector_size, restore_detector_dir, version_of

        health.start_log_file("detect")
        logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
        logging.getLogger("kukkiri.mask_review").setLevel(logging.INFO)
        try:
            version = version_of(args.model)
            weights = Path(args.weights) if args.weights else default_dir(version)
            info = inspect_source(Path(args.input))
            from kukkiri.mask_review import frame_range

            frame_range(info, args.start, args.duration)
            base=(.2 if info["height"] < 720 else .35) if args.detector=="rfdetr" else .15
            threshold = args.threshold if args.threshold is not None else base * RESTORE_SENSITIVITY[args.sensitivity]
            if args.detector=="rfdetr":
                detector = CensorDetector(detector_checkpoint(restore_detector_dir(weights)), size=detector_size(version),
                                          threshold=threshold, device=args.device or pick().value)
                detector.trt = (args.device or pick().value) == "cuda"
            else:
                from kukkiri.detector_backends import create
                detector=create(args.detector,weights=args.detector_weights,threshold=threshold,device=args.device or pick().value)
            from kukkiri.detector_backends import configure_review_batch
            from kukkiri.detection_checkpoint import Progress,default_dir
            configure_review_batch(detector,args.batch_size)
            reporter=Progress(event=lambda data:print('detect-progress: '+json.dumps(data),flush=True))
            options=dict(gap=args.gap,threshold=threshold,separate_instances=args.separate_instances,object_slots=args.object_slots,
                progress=reporter,checkpoint_dir=args.progress_dir or default_dir(args.input),resume=not args.no_resume,on_resume=reporter.restored,decoder=args.decoder)
            if args.ranges_file:
                from kukkiri.detection_scan import read_ranges,scan_periods
                project=scan_periods(Path(args.input),detector,read_ranges(args.ranges_file,info),**options)
            else:
                project=scan(Path(args.input),detector,start_s=args.start,duration_s=args.duration,**options)
            save(project, Path(args.output))
            print(f"saved mask project: {args.output} ({len(project['regions'])} regions)", flush=True)
        except Exception as e:
            traceback.print_exc()
            print(f"detection failed: {e}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)
    if args.cmd == "check":
        sys.exit(_check(args))
    import faulthandler

    if args.cmd in ("restore", "add-mosaic"):
        from kukkiri import health

        health.start_log_file(" ".join(sys.argv[1:])[:300])
    try:
        faulthandler.enable()
    except (AttributeError, ValueError, OSError):
        pass
    if args.cmd == "_parts":
        from kukkiri import limits
        from kukkiri.split import run_parts

        limits.apply()

        logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
        try:
            run_parts(Path(args.job), [int(i) for i in args.parts.split(",")], Path(args.weights), ffmpeg=args.ffmpeg)
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
        except BaseException:
            traceback.print_exc()
            rc = 1
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(rc)
    if args.cmd == "download-weights":
        from kukkiri.weights import default_dir, download, version_of

        try:
            version = version_of(args.model)
            dest = Path(args.dest) if args.dest else default_dir(version)
            download(dest, args.base_url, log=lambda m: print(m, file=sys.stderr), version=version)
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(name)s: %(message)s")
    try:
        rc = _restore(args)
    except (SystemExit, Exception, KeyboardInterrupt) as e:
        if isinstance(e, SystemExit):
            raise
        if isinstance(e, PermissionError) and any(f.name == "_execute_child" for f in traceback.extract_tb(e.__traceback__)):
            print(f"error: Windows refused to start a program kukkiri needs ({e}). Your antivirus may be blocking ffmpeg "
                  "or ffprobe: check its quarantine, or add the kukkiri folder as an exception", file=sys.stderr)
            sys.exit(1)
        if isinstance(e, FileNotFoundError) and Path(str(e.filename)).name in ("ffmpeg", "ffprobe"):
            hint = " (brew install ffmpeg)" if sys.platform == "darwin" else ""
            print(f"error: {Path(e.filename).name} was not found: install ffmpeg{hint}", file=sys.stderr)
            sys.exit(1)
        from kukkiri.split import BUSY_EXIT, JobBusy

        if isinstance(e, JobBusy):
            print(f"error: {e}", file=sys.stderr, flush=True)
            from kukkiri.health import end_log

            end_log()
            os._exit(BUSY_EXIT)
        traceback.print_exc()
        from kukkiri.health import log_hint

        if log_hint():
            print(log_hint().strip(), file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(130 if isinstance(e, KeyboardInterrupt) else 1)
    if rc and _RAN[0]:
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(rc)
    sys.exit(rc)
