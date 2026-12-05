"""Portable detection projects and deterministic, reviewed region restoration."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import pickle
import logging
import math
import os
import shutil
import time
from pathlib import Path
from kukkiri.i18n import tr
import uuid
import threading
import zlib
from contextlib import contextmanager

import cv2
import numpy as np

VERSION = 1  # The project layout in memory.
FILE_VERSION = 2  # On disk: each distinct mask payload stored once (see ``_pack_payloads``).
GRID = 256


def frame_range(project, start_s=0., duration_s=None):
    """Source-frame bounds for [start, start+duration); never rebase masks."""
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("Section start must be zero or greater")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("Section duration must be greater than zero")
    first = int(math.ceil(start_s * project["fps"] - 1e-6))
    stop = project["frames"] if duration_s is None else min(project["frames"], int(math.ceil((start_s + duration_s) * project["fps"] - 1e-6)))
    if first >= stop:
        raise ValueError("Selected time period is outside the video")
    return first, stop


def identity(src: Path) -> dict:
    src = Path(src).resolve()
    stat = src.stat()
    return {"path": str(src), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def new_project(src: Path, width: int, height: int, fps: float, frames: int) -> dict:
    return {"version": VERSION, "source": identity(src), "width": width, "height": height,
            "fps": fps, "frames": frames, "regions": [], "cuts": []}


def variant_path(src,detector="copy"):
    import re
    src=Path(src)
    name=re.sub(r"[^a-zA-Z0-9._-]","-",detector).strip(".-") or "copy"
    from kukkiri import project
    base=project.mask_dir(src)/f"{src.stem}.{name}"
    candidate=base.with_name(base.name+".kukkiri-masks.json")
    number=2
    while candidate.exists():
        candidate=base.with_name(base.name+f"-{number}.kukkiri-masks.json")
        number+=1
    return candidate


def inspect_source(src: Path) -> dict:
    cap = cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the video for mask review")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not w or not h or not math.isfinite(fps) or fps <= 0 or n <= 0:
            raise ValueError("Video dimensions, frame rate or frame count could not be read")
        return new_project(src, w, h, fps, n)
    finally:
        cap.release()


def _deflate_bits(raw):
    # Run-length deflate: an ordinary zlib stream (every reader is unchanged),
    # about 3x faster than level 6 on mostly-empty bit planes, at equal size.
    encoder = zlib.compressobj(6, zlib.DEFLATED, 15, 8, zlib.Z_RLE)
    return encoder.compress(raw) + encoder.flush()


def pack_mask(mask) -> dict | None:
    if mask is None:
        return None
    from kukkiri.box_mask import BoxMask
    if isinstance(mask, BoxMask):  # Same bytes, built from the crop's rows only.
        return {"shape": list(mask.shape), "data": base64.b64encode(_deflate_bits(mask.packbits().tobytes())).decode("ascii")}
    m = np.asarray(mask, bool)
    return {"shape": list(m.shape), "data": base64.b64encode(_deflate_bits(np.packbits(m).tobytes())).decode("ascii")}


def mask_bounds(mask):
    """Bounds without allocating coordinate arrays for every painted pixel."""
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(mask, dtype=bool).view(np.uint8))
    return (x, y, x + w, y + h) if w and h else None


def _mask_dimensions(value):
    h, w = value["shape"]
    if any(not isinstance(v,int) or isinstance(v,bool) or not 0<v<=4096 for v in (h,w)):
        raise ValueError("Invalid mask grid size")
    return h,w


def _mask_payload(value):
    h,w=_mask_dimensions(value)
    expected = (h * w + 7) // 8
    dec = zlib.decompressobj()
    raw = dec.decompress(base64.b64decode(value["data"], validate=True), expected + 1)
    if len(raw) != expected or not dec.eof or dec.unconsumed_tail or dec.unused_data:
        raise ValueError("Invalid compressed mask")
    return h,w,raw


_unpacked = threading.local()


@contextmanager
def reuse_unpacked():
    """Within this block (on this thread), unpacking the same stored mask again
    returns the first, read-only result instead of decompressing it twice."""
    previous = getattr(_unpacked, "memo", None)
    _unpacked.memo = {} if previous is None else previous
    try:
        yield
    finally:
        _unpacked.memo = previous


def unpack_mask(value: dict | None):
    if value is None:
        return None
    memo = getattr(_unpacked, "memo", None)
    if memo is not None and id(value) in memo and memo[id(value)][0] is value:
        return memo[id(value)][1]
    h,w,raw=_mask_payload(value)
    # unpackbits yields 0/1 bytes: view them as bool instead of copying.
    mask = np.unpackbits(np.frombuffer(raw, np.uint8), count=h * w).reshape(h, w).view(bool)
    if memo is not None:
        mask.setflags(write=False)
        memo[id(value)] = (value, mask)
    return mask


def _mask_shape(value,checked=None):
    """Validate compressed bytes without expanding every pixel into bool arrays.

    Cache only within one validation call, sharing checks with its original-mask
    baseline. Edited/corrupt payloads are checked afresh on the next call.
    """
    if value is None: return None
    if checked:
        # Only checked payloads are stored, so a hit needs no further checks
        # (bool dimensions would hash like ints, so they take the full path).
        dims=value.get("shape") if isinstance(value,dict) else None
        if isinstance(dims,list) and len(dims)==2 and type(dims[0]) is int and type(dims[1]) is int:
            shape=checked.get((dims[0],dims[1],value.get("data")))
            if shape is not None: return shape
    h,w=_mask_dimensions(value)
    key=(h,w,value["data"])
    if checked is not None and key in checked: return checked[key]
    h,w,_=_mask_payload(value)
    shape=(h,w)
    if checked is not None: checked[key]=shape
    return shape


def validate(project: dict, src: Path | None = None, *, _checked_masks=None) -> None:
    checked={} if _checked_masks is None else _checked_masks
    if project.get("version") != VERSION:
        raise ValueError("Unsupported mask project version")
    if src is not None and project.get("source") != identity(src):
        raise ValueError("Mask project belongs to a different or changed video; detect/review this source again")
    for name in ("width", "height", "frames"):
        if not isinstance(project.get(name), int) or project[name] <= 0:
            raise ValueError(f"Invalid project {name}")
    if not isinstance(project.get("fps"), (int, float)) or not math.isfinite(project["fps"]) or project["fps"] <= 0:
        raise ValueError("Invalid project frame rate")
    if 'scan_status' in project:
        status=project['scan_status']
        if (not isinstance(status,dict) or type(status.get('complete')) is not bool
                or any(type(status.get(k)) is not int for k in ('first','completed_stop','requested_stop'))
                or not 0<=status['first']<status['completed_stop']<=status['requested_stop']<=project['frames']
                or status['complete']!=(status['completed_stop']==status['requested_stop'])):
            raise ValueError('Invalid detection coverage status')
    ids = set()
    cuts = project.get("cuts", [])
    if any(not isinstance(c, int) or not 0 < c < project["frames"] for c in cuts) or cuts != sorted(set(cuts)):
        raise ValueError("Invalid scene cut list")
    for r in project["regions"]:
        if (not isinstance(r.get("id"), str) or not r["id"] or r["id"] in ids
                or not isinstance(r.get("enabled"), bool)
                or not isinstance(r.get("start"), int) or not isinstance(r.get("end"), int)
                or not 0 <= r["start"] <= r["end"] < project["frames"]):
            raise ValueError("Invalid region ID or frame range")
        ids.add(r["id"])
        if "motion_keys" in r:
            from kukkiri.mask_motion import validate as validate_motion
            validate_motion(r,project["frames"])
        if r.get("object_track"):
            if (not isinstance(r.get("object_id"),str) or not r["object_id"]
                    or not isinstance(r.get("object_name"),str) or not r["object_name"].strip()
                    or not isinstance(r.get("object_layer"),int)
                    or not isinstance(r.get("object_gap_s"),(int,float))
                    or not math.isfinite(r["object_gap_s"]) or not 0<=r["object_gap_s"]<=120):
                raise ValueError("Invalid object identity or memory settings")
            color=r.get("object_color",[80,170,255])
            if len(color)!=3 or any(not isinstance(v,int) or not 0<=v<=255 for v in color):
                raise ValueError("Invalid object color")
            if any(not isinstance(a,int) or not isinstance(b,int) or not 0<=a<=b<project["frames"]
                   for a,b in r.get("hidden_ranges",[])):
                raise ValueError("Invalid hidden-object interval")
            breaks=r.get("history_breaks",[])
            if (not isinstance(breaks,list) or any(not isinstance(b,int) or isinstance(b,bool)
                                                  or not 0<=b<project["frames"] for b in breaks)
                    or breaks!=sorted(set(breaks))):
                raise ValueError("Invalid object history reset list")
            if 'appearance_anchor' in r:
                from kukkiri.appearance_anchor import validate as validate_anchor
                validate_anchor(r['appearance_anchor'],project['frames'])
            previous=-1
            if not isinstance(r.get('object_zoom_ranges',[]),list):
                raise ValueError('Invalid forced object zoom interval list')
            for interval in r.get('object_zoom_ranges',[]):
                if (not isinstance(interval,list) or len(interval)!=3 or any(type(v) is not int for v in interval[:2])
                        or not 0<=interval[0]<=interval[1]<project['frames'] or interval[0]<=previous
                        or isinstance(interval[2],bool) or not isinstance(interval[2],(int,float))
                        or not math.isfinite(interval[2]) or not 2<=interval[2]<=4):
                    raise ValueError('Invalid forced object zoom interval')
                previous=interval[1]
            slot=r.get('object_slot')
            if slot is not None and (type(slot) is not int or not 1<=slot<=32):
                raise ValueError('Invalid persistent object slot')
            if 'slot_group' in r and (not isinstance(r['slot_group'],str) or not 0<len(r['slot_group'])<=128):
                raise ValueError('Invalid object slot group')
            if 'slot_range' in r:
                bounds=r['slot_range']
                if (not isinstance(bounds,list) or len(bounds)!=2 or any(type(v) is not int for v in bounds)
                        or not 0<=bounds[0]<bounds[1]<=project['frames']):
                    raise ValueError('Invalid object slot range')
        shapes = [{"frame": int(f), "points": points} for f, points in r.get("frame_shapes", {}).items()]
        for k in r.get("keyframes", []) + shapes:
            points = np.asarray(k["points"], float)
            if not 0 <= k["frame"] < project["frames"] or points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError("Invalid mask keyframe")
            if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
                raise ValueError("Mask coordinates must be between 0 and 1")
        for f, sample in r.get("samples", {}).items():
            box = sample["box"]
            if not 0 <= int(f) < project["frames"] or len(box) != 4 or not all(math.isfinite(v) for v in box):
                raise ValueError("Invalid detection sample")
            if not 0 <= box[0] < box[2] <= 1 or not 0 <= box[1] < box[3] <= 1:
                raise ValueError("Invalid detection box")
            # Check compressed-mask structure without keeping decoded grids.
            _mask_shape(sample.get("mask"),checked)
            _mask_shape(sample.get("erase_mask"),checked)
        for f, edit in r.get("brushes", {}).items():
            if not 0 <= int(f) < project["frames"]:
                raise ValueError("Invalid painted frame")
            add, erase = _mask_shape(edit["add"],checked), _mask_shape(edit["erase"],checked)
            if add is None or erase is None or add != erase:
                raise ValueError("Invalid brush mask layers")
            validate_correction(edit,_checked_masks=checked)
            for flag in ("propagated", "replace_shape", "replace_base"):
                if flag in edit and not isinstance(edit[flag], bool):
                    raise ValueError("Invalid propagation flag")
            if edit.get("propagated") and (not isinstance(edit.get("anchor"), int)
                                           or not 0 <= edit["anchor"] < project["frames"]):
                raise ValueError("Invalid propagation anchor")
    if "original_masks" in project:
        original = project["original_masks"]
        validate(dict(project_without_original(project), regions=original["regions"], cuts=original.get("cuts", [])),_checked_masks=checked)


def _precheck_masks(project, checked, report=None):
    """Decompress every distinct stored mask once, on several threads (zlib
    releases the GIL), and record the good ones in ``checked``.

    ``validate`` then finds them already checked. Anything malformed is left
    out, so ``validate`` reports it exactly as before.
    """
    values = {}
    try:
        for regions in (project["regions"], project.get("original_masks", {}).get("regions", [])):
            for r in regions:
                for sample in r.get("samples", {}).values():
                    for value in (sample.get("mask"), sample.get("erase_mask")):
                        if value is not None:
                            values[(*value["shape"], value["data"])] = value
                for edit in r.get("brushes", {}).values():
                    for value in (edit.get("add"), edit.get("erase")):
                        if value is not None:
                            values[(*value["shape"], value["data"])] = value
    except Exception:
        return  # Structural problems: validate explains them.
    todo = [(key, value) for key, value in values.items() if key not in checked]
    workers = min(8, os.cpu_count() or 1)
    if len(todo) < 256 or workers < 2:
        return
    text = tr("Checking {count} distinct masks…", count=f"{len(todo):,}")
    if report: report(text, 0, len(todo))

    def check(part):
        good = {}
        for key, value in part:
            try:
                h, w, _ = _mask_payload(value)
            except Exception:
                continue
            if key == (h, w, value["data"]):  # Same key validate builds.
                good[key] = (h, w)
        return good

    from concurrent.futures import ThreadPoolExecutor
    parts = [todo[i::workers * 4] for i in range(workers * 4)]
    done = 0
    with ThreadPoolExecutor(workers, thread_name_prefix="mask-check") as pool:
        for part, good in zip(parts, pool.map(check, parts)):
            checked.update(good)
            done += len(part)
            if report: report(text, done, len(todo))


def _pack_payloads(project):
    """The file form of ``project``: every mask payload ({"shape", "data"})
    becomes {"shape", "payload": index} into one table of distinct payloads.

    The detector baseline kept for Reset mostly repeats the current masks, and
    repeated masks are common, so each is written (and read) once.
    """
    table, payloads = {}, []
    def walk(value):
        if isinstance(value, dict):
            data = value.get("data")
            if len(value) == 2 and "shape" in value and isinstance(data, str):
                index = table.get(data)
                if index is None:
                    index = table[data] = len(payloads)
                    payloads.append(data)
                return {"shape": value["shape"], "payload": index}
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value
    packed = {key: walk(value) for key, value in project.items() if key != "version"}
    return {"version": FILE_VERSION, "mask_payloads": payloads, **packed}


def _unpack_payloads(data, refs):
    """The in-memory project from its file form; ``refs`` are the mask entries
    the parser saw. Identical masks share one string."""
    payloads = data.pop("mask_payloads", None)
    if not isinstance(payloads, list) or not all(isinstance(v, str) for v in payloads):
        raise ValueError("Invalid mask payload table")
    count = len(payloads)
    for entry in refs:
        index = entry.pop("payload")
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("Invalid mask payload reference")
        entry["data"] = payloads[index]
    data["version"] = VERSION
    return data


def read_project_file(path: Path) -> dict:
    """The in-memory project stored at ``path``, not yet validated."""
    refs = []
    def collect(entry):  # Collected while parsing: a second walk costs more.
        if len(entry) == 2 and "payload" in entry and "shape" in entry:
            refs.append(entry)
        return entry
    with open(path, encoding="utf-8") as f:
        data = json.load(f, object_hook=collect)
    version = data.get("version") if isinstance(data, dict) else None
    if version != FILE_VERSION:
        raise ValueError(f"Unsupported mask file version: {version}")
    return _unpack_payloads(data, refs)


def load(path: Path, src: Path | None = None, *, _checked_masks=None, progress=None) -> dict:
    """``_checked_masks`` lets a following merge skip re-checking these payloads.
    ``progress(text, done, total)`` hears each stage (``done``/``total`` -1 when uncounted)."""
    checked = {} if _checked_masks is None else _checked_masks
    report = progress or (lambda text, done=-1, total=-1: None)
    size = Path(path).stat().st_size
    report(tr("Reading the mask file ({size:.1f} MB)…", size=size / 1e6))
    project = read_project_file(path)
    if isinstance(project, dict) and isinstance(project.get("regions"), list):
        frames = sum(len(r.get("samples", {})) for r in project["regions"] if isinstance(r, dict))
        report(tr("Read {objects} mask regions with {frames} masked frames", objects=f"{len(project['regions']):,}", frames=f"{frames:,}"))
        _precheck_masks(project, checked, report)
    report(tr("Checking regions, keys and frame ranges…"))
    validate(project, src, _checked_masks=checked)
    return project


def project_without_original(project):
    return {key: value for key, value in project.items() if key != "original_masks"}


def fingerprint(project):
    data = json.dumps(project_without_original(project), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def _deflated_payload_shapes(regions):
    """Validation cache entries for masks this scan itself compressed."""
    shapes = {}
    for region in regions:
        for sample in region.get("samples", {}).values():
            mask = sample.get("mask")
            if mask is not None:
                h, w = mask["shape"]
                shapes[(h, w, mask["data"])] = (h, w)
    return shapes


def copy_tree(value):
    """Deep copy of JSON-like project data, ~3x faster than copy.deepcopy."""
    return pickle.loads(pickle.dumps(value, pickle.HIGHEST_PROTOCOL))


def original_snapshot(project):
    return {"regions": copy_tree(project["regions"]), "cuts": list(project.get("cuts", [])),
            "scanned_ranges": copy_tree(project.get("scanned_ranges", []))}


def original_project(project):
    original = project.get("original_masks", project)
    return dict(project_without_original(project), regions=original["regions"], cuts=original.get("cuts", []),
                scanned_ranges=original.get("scanned_ranges", []))


def save(project: dict, path: Path, *, validated=False, _checked_masks=None) -> None:
    """``validated``: the caller just validated this exact, unchanged object.
    ``_checked_masks``: payloads already checked (by content, e.g. on load), so
    only new or edited masks are decompressed again."""
    if not validated: validate(project, _checked_masks=_checked_masks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(_pack_payloads(project), separators=(",", ":")), encoding="utf-8")
    # Keep the last saved state recoverable, including its original detections.
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        backup_temp = backup.with_name(backup.name + ".tmp")
        backup_temp.unlink(missing_ok=True)
        try:
            os.link(path, backup_temp)  # The old file's bytes, without copying them.
        except OSError:
            shutil.copyfile(path, backup_temp)  # File systems without hard links.
        os.replace(backup_temp, backup)
    os.replace(temp, path)


def validate_correction(record,*,_checked_masks=None):
    if "carry_add" not in record and "carry_erase" not in record: return
    add,erase=_mask_shape(record.get("carry_add"),_checked_masks),_mask_shape(record.get("carry_erase"),_checked_masks)
    if add is None or erase is None or add!=erase:
        raise ValueError("Invalid carry correction layers")


def carry_correction(region,frame,hw):
    """Drawing/erasing provenance, distinct from a copied complete mask."""
    shape=brush_shape(hw)
    def resize(mask):
        return cv2.resize(mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
    from kukkiri.mask_motion import active
    animated=active(region,frame)
    if animated:
        from kukkiri.mask_motion import correction
        return correction(region,frame,hw)
    record=region.get("brushes",{}).get(str(frame),{})
    if "carry_add" in record:
        return tuple(resize(unpack_mask(record[key])) for key in ("carry_add","carry_erase"))
    empty=lambda:(np.zeros(shape,bool),np.zeros(shape,bool))
    if record.get("replace_base"):
        if region.get("samples"): return empty()  # Old flattened copies have no recoverable stroke history.
        d=region_at(region,frame,hw)
        return (np.zeros(shape,bool) if d is None else resize(d.mask)),np.zeros(shape,bool)
    if polygon_at(region,frame) is not None:
        d=region_at(region,frame,hw)
        _,erase=brush_layers(region,frame,hw)
        return (np.zeros(shape,bool) if d is None else resize(d.mask)),erase.astype(bool)
    return tuple(layer.astype(bool) for layer in brush_layers(region,frame,hw))


def set_carry_correction(region,frame,add,erase):
    field="motion_keys" if region.get("motion_keys") else "brushes"
    record=region.get(field,{}).get(str(frame))
    if record is None: return
    region[field]=dict(region[field],**{str(frame):dict(record,carry_add=pack_mask(add),carry_erase=pack_mask(erase))})


def apply_correction(region,frame,add,erase,hw,*,cuts=()):
    old_add,old_erase=carry_correction(region,frame,hw)
    patch_add=(old_add&~erase)|add
    patch_erase=(old_erase&~add)|erase
    full=region.get("motion_keys") or region.get("brushes",{}).get(str(frame),{}).get("replace_base")
    if full:
        det=region_at(region,frame,hw)
        base=np.zeros_like(add) if det is None else cv2.resize(det.mask.astype(np.uint8),add.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        desired=(base|add)&~erase
        if region.get("motion_keys"):
            from kukkiri.mask_motion import set_mask
            set_mask(region,frame,desired,hw,cuts=cuts)
        else:
            inherited=(np.zeros_like(add) if det is None or det.erase_mask is None else
                       cv2.resize(det.erase_mask.astype(np.uint8),add.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool))
            set_brush(region,frame,desired,(inherited|erase)&~add)
    else:
        a,e=brush_layers(region,frame,hw)
        set_brush(region,frame,(a.astype(bool)&~erase)|add,(e.astype(bool)&~add)|erase)
    set_carry_correction(region,frame,patch_add,patch_erase)


def carry_edit(region, source_frame, target_frame, hw):
    """Carry manual corrections, never a frame's automatic detections.

    Brush deltas are composited onto the destination segmentation. For a drawn
    polygon, carry its shape as paint so existing destination masks survive.
    """
    if source_frame == target_frame:
        raise ValueError("Choose a later frame to carry an edit")
    if region.get("object_track"):
        det=region_at(region,source_frame,hw)
        shape=brush_shape(hw)
        add=(np.zeros(shape,np.uint8) if det is None else
             cv2.resize(det.mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST))
        set_brush(region,target_frame,add,np.zeros_like(add))
        region["brushes"][str(target_frame)]["replace_base"]=True
        return
    if polygon_at(region, source_frame) is not None:
        det = region_at(region, source_frame, hw)
        shape = brush_shape(hw)
        add = np.zeros(shape, np.uint8) if det is None else cv2.resize(det.mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        _, erase = brush_layers(region, source_frame, hw)
    elif str(source_frame) in region.get("brushes", {}):
        add, erase = brush_layers(region, source_frame, hw)
    else:
        raise ValueError("Paint, erase or draw a component before carrying it forward")
    old_add, old_erase = brush_layers(region, target_frame, hw)
    add, erase = add.astype(bool), erase.astype(bool)
    set_brush(region, target_frame, (old_add.astype(bool) & ~erase) | add,
              (old_erase.astype(bool) & ~add) | erase)


def add_region(project, frame: int, points, start=None, end=None) -> dict:
    region = {"id": "manual-" + uuid.uuid4().hex[:12], "label": "manual", "enabled": True,
              "start": frame if start is None else start, "end": frame if end is None else end,
              "samples": {}, "keyframes": [{"frame": frame, "points": points}]}
    project["regions"].append(region)
    return region


def set_keyframe(region, frame: int, points) -> None:
    if region.get("brushes", {}).get(str(frame), {}).get("propagated"):
        region["brushes"].pop(str(frame))
    keys = [k for k in region.get("keyframes", []) if k["frame"] != frame]
    keys.append({"frame": frame, "points": points})
    region["keyframes"] = sorted(keys, key=lambda k: k["frame"])
    region["enabled"] = True
    region["label"] = "manual"
    region["start"], region["end"] = min(region["start"], frame), max(region["end"], frame)


def set_frame_shape(region, frame, points):
    """Replace a detected outline on one frame, preserving all other samples."""
    region.setdefault("frame_shapes", {})[str(frame)] = copy.deepcopy(points)
    if region.get("brushes", {}).get(str(frame), {}).get("propagated"):
        region["brushes"].pop(str(frame))
    elif str(frame) in region.get("brushes", {}):
        # A new explicit outline takes precedence over a propagated polygon.
        edit = region["brushes"][str(frame)]
        region["brushes"][str(frame)] = {k: v for k, v in edit.items() if k not in ("propagated", "replace_shape", "replace_base")}
    region["enabled"], region["label"] = True, "manual"
    region["start"], region["end"] = min(region["start"], frame), max(region["end"], frame)


def polygon_at(region, frame):
    if str(frame) in region.get("frame_shapes", {}):
        return np.asarray(region["frame_shapes"][str(frame)], float)
    keys = sorted(region.get("keyframes", []), key=lambda k: k["frame"])
    if not keys:
        return None
    before = max((k for k in keys if k["frame"] <= frame), key=lambda k: k["frame"], default=keys[0])
    after = min((k for k in keys if k["frame"] >= frame), key=lambda k: k["frame"], default=keys[-1])
    a, b = np.asarray(before["points"], float), np.asarray(after["points"], float)
    if before["frame"] == after["frame"] or a.shape != b.shape:
        return a
    t = (frame - before["frame"]) / (after["frame"] - before["frame"])
    return a * (1 - t) + b * t


def brush_shape(hw):
    h, w = hw
    scale = min(1., 4096 / max(h, w))
    return max(1, round(h * scale)), max(1, round(w * scale))


def brush_layers(region, frame, hw):
    shape = brush_shape(hw)
    edit = region.get("brushes", {}).get(str(frame)) if region else None
    if edit is None:
        return np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    return tuple(cv2.resize(unpack_mask(edit[key]).astype(np.uint8), (shape[1], shape[0]),
                            interpolation=cv2.INTER_NEAREST) for key in ("add", "erase"))


def brush_line(add, erase, start, end, diameter, source_hw, erasing=False):
    """Paint a continuous round stroke. Last paint/erase operation wins."""
    h, w = add.shape
    a = tuple(np.rint(np.asarray(start) * (w - 1, h - 1)).astype(int).tolist())
    b = tuple(np.rint(np.asarray(end) * (w - 1, h - 1)).astype(int).tolist())
    thickness = max(1, int(round(diameter * w / source_hw[1])))
    cv2.line(add, a, b, 0 if erasing else 1, thickness, cv2.LINE_8)
    cv2.line(erase, a, b, 1 if erasing else 0, thickness, cv2.LINE_8)


def set_brush(region, frame, add, erase):
    # Replace records rather than mutating packed masks, so undo snapshots can
    # share compressed bytes safely.
    previous = region.get("brushes", {}).get(str(frame), {})
    edit = {"add": pack_mask(add), "erase": pack_mask(erase)}
    for flag in ("replace_shape","replace_base"):
        if previous.get(flag): edit[flag]=True
    region.setdefault("brushes", {})[str(frame)] = edit
    region["label"] = "manual"
    region["start"], region["end"] = min(region["start"], frame), max(region["end"], frame)


def region_at(region, frame: int, hw: tuple[int, int], *, apply_brush=True):
    """Return a Detection at processing resolution; all coordinates are normalized."""
    from kukkiri.detector import Detection

    if not region["start"] <= frame <= region["end"]:
        return None
    if region.get("motion_keys"):
        from kukkiri import mask_motion
        if mask_motion.active(region,frame):
            return mask_motion.detection(region,frame,hw)
    h, w = hw
    erase_mask = None
    edit = region.get("brushes", {}).get(str(frame), {})
    points = None if edit.get("replace_shape") or edit.get("replace_base") else polygon_at(region, frame)
    if points is not None:
        mask = np.zeros((GRID, GRID), np.uint8)
        p = np.clip(np.rint(points * (GRID - 1)), 0, GRID - 1).astype(np.int32)
        cv2.fillPoly(mask, [p], 1)
        box = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
        score = 1.0
    else:
        sample = None if edit.get("replace_base") else region.get("samples", {}).get(str(frame))
        if sample is None:
            if not apply_brush or str(frame) not in region.get("brushes", {}):
                return None
            box, score, mask = [0., 0., 1., 1.], 1., np.zeros((1, 1), bool)
        else:
            box, score, mask = sample["box"], sample.get("score", 1.0), unpack_mask(sample.get("mask"))
            erase_mask = unpack_mask(sample.get("erase_mask"))
    x0, y0 = max(0, min(w - 1, int(box[0] * w))), max(0, min(h - 1, int(box[1] * h)))
    x1, y1 = min(w, max(x0 + 1, int(math.ceil(box[2] * w)))), min(h, max(y0 + 1, int(math.ceil(box[3] * h))))
    if mask is None:
        # Box-only detector results still need a bounded blending mask;
        # None would restore the entire surrounding context crop.
        mask = np.zeros((GRID, GRID), bool)
        gx0, gy0 = int(box[0] * GRID), int(box[1] * GRID)
        gx1, gy1 = int(math.ceil(box[2] * GRID)), int(math.ceil(box[3] * GRID))
        mask[gy0:gy1, gx0:gx1] = True
    if apply_brush and str(frame) in region.get("brushes", {}):
        edit = region["brushes"][str(frame)]
        add, erase = unpack_mask(edit["add"]), unpack_mask(edit["erase"])
        if erase_mask is not None:
            inherited = cv2.resize(erase_mask.astype(np.uint8), (add.shape[1], add.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            erase_mask = (inherited & ~add) | erase
        else:
            erase_mask = erase
        base = cv2.resize(mask.astype(np.uint8), (add.shape[1], add.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        mask = (base | add) & ~erase_mask
        bounds = mask_bounds(mask)
        if bounds is None:
            return None
        # Brush additions may extend beyond the detector box. Grow the crop
        # to include them, and shrink it if the eraser removes an entire edge.
        bx0, by0, bx1, by1 = bounds
        x0, y0 = int(bx0 * w / mask.shape[1]), int(by0 * h / mask.shape[0])
        x1, y1 = min(w, math.ceil(bx1 * w / mask.shape[1])), min(h, math.ceil(by1 * h / mask.shape[0]))
    if erase_mask is not None and not erase_mask.any():
        erase_mask = None  # Paint-only frames need no exclusion projection/blend.
    return Detection((x0, y0, x1, y1), score, 0, None if mask is None else mask.astype(bool, copy=False), erase_mask)


def scan(src: Path, detector, *, gap=6, threshold=.2, progress=None, start_s=0., duration_s=None,
         separate_instances=False,object_slots=0,checkpoint_dir=None,resume=True,on_resume=None,decoder='opencv') -> dict:
    """Detect only: no restoration models. Keep masks compressed as we scan."""
    import torch
    from contextlib import nullcontext
    from kukkiri import device
    from kukkiri.remaster import _cut_flags

    project = inspect_source(src)
    if type(object_slots) is not int or not 0<=object_slots<=32: raise ValueError('Object slots must be between 0 and 32')
    first, stop = frame_range(project, start_s, duration_s)
    project["scanned_ranges"] = [[first, stop]]
    project["detector"] = {"threshold": threshold, "gap": gap, "weights": Path(detector.weights).name,
                           "backend":getattr(detector,"backend","rfdetr"),
                           'separate_instances':bool(separate_instances or object_slots),'object_slots':object_slots}
    if getattr(detector,"checkpoint_hash",None): project["detector"]["sha256"]=detector.checkpoint_hash
    if decoder not in ('opencv','ffmpeg'): raise ValueError('Unknown detection decoder')
    fast_input=False
    nvdec=None;nvdec_skipped=[]
    if decoder=='ffmpeg':
        from kukkiri.detection_pipeline import enabled
        from kukkiri.detection_scan import FFmpegCapture
        from kukkiri import detection_nvdec
        fast_input=(project['detector']['backend']=='lada-v4-fast' and enabled()
                    and os.environ.get('KUKKIRI_DETECT_FAST_INPUT','1')!='0'
                    and os.environ.get('KUKKIRI_DETECT_NATIVE_DECODE','1')!='0')
        # NVDEC frames stay on the GPU; unsupported sources keep libav.
        cap=nvdec=detection_nvdec.open_scan(src,project,first,stop,detector,nvdec_skipped)
        if cap is None: cap=FFmpegCapture(src,project,first,stop,fast_input=fast_input)
    else: cap = cv2.VideoCapture(str(src))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    parallel_split=(object_slots==2 and project['detector']['backend']=='lada-v4-fast'
                    and os.environ.get('KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT','1')!='0')
    regions={}
    prev, fi = None, first
    # A fixed TensorRT engine executes its full batch even for a short input.
    # Feed the engine's capacity; keep CPU/PyTorch review batches modest.
    batch_size = getattr(detector, "_trt_batch", 32) if getattr(detector, "trt", False) else getattr(detector,"review_batch_size",4)
    from kukkiri.detection_scan import DecodedBatches
    try:
        preparer=None
        if hasattr(detector,'scan_preparer'):
            preparer=detector.scan_preparer(fast_input=True) if fast_input else detector.scan_preparer()
    except BaseException:
        cap.release();raise
    if nvdec is not None and preparer is not None:
        from kukkiri.detection_nvdec import NvdecBatches
        reader=NvdecBatches(cap,first,stop,batch_size,letterbox_factory=getattr(preparer,'letterbox',lambda:None),
                            model_input=getattr(preparer,'model_input',None))
    else:
        if nvdec is not None:  # GPU frames need the CUDA scan pipeline.
            cap.release();cap=FFmpegCapture(src,project,first,stop,fast_input=fast_input)
            nvdec_skipped.append('no-gpu-preparer')
            if first: cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        reader=DecodedBatches(cap,first,stop,batch_size,prefetch=os.environ.get('KUKKIRI_DETECT_PREFETCH','1')!='0',
                              prepare=preparer.prepare if preparer is not None else None)
    timings = {"batch_size": batch_size, "batches": 0, "decode_s": 0., "cuts_s": 0.,
               "inference_s": 0., "first_batch_s": 0., "tracking_s": 0.,'prefetch':reader.prefetch}
    if nvdec_skipped: timings['nvdec_skip']=nvdec_skipped[0]
    journal=None
    if checkpoint_dir is not None:
        from kukkiri.detection_checkpoint import Journal
        try:
            journal=Journal(checkpoint_dir,project,detector,first,stop,gap=gap,threshold=threshold,
                            separate_instances=separate_instances,object_slots=object_slots,restart=not resume,decoder=decoder)
        except Exception:
            cap.release()
            if preparer is not None: preparer.close()
            raise
    timings.update(checkpoint_s=0.,checkpoint_frames=0,replay_s=0.,result_wait_s=0.,checkpoint_wait_s=0.)
    coordinator=None;pending=None
    # Payloads this scan encoded are valid by construction; final validation
    # still checks every structure but need not inflate them again.
    encoded_payloads={}
    checkpoint_writer=None;submitter=None
    if preparer is not None:
        from concurrent.futures import ThreadPoolExecutor
        coordinator=ThreadPoolExecutor(1,thread_name_prefix='detection-results')
        if journal is not None:
            checkpoint_writer=ThreadPoolExecutor(1,thread_name_prefix='detection-checkpoints')
    timings['mask_encode_s']=0.
    # Tracking and mask encoding: a child process for long pipelined scans
    # (it no longer competes with decoding and GPU submission for the
    # interpreter lock), otherwise the same code on the coordinator thread.
    from kukkiri.scan_results import ResultsProcess,ScanResults,use_process
    result_options=dict(width=project['width'],height=project['height'],first=first,object_slots=object_slots,gap=gap,
                        separate_instances=separate_instances,parallel_split=parallel_split)
    results=None
    if coordinator is not None and use_process(stop-first):
        try: results=ResultsProcess(**result_options)
        except Exception as error:
            logging.getLogger(__name__).warning('Tracking stays in this process: %s',type(error).__name__)
    if results is None: results=ScanResults(**result_options,background=coordinator is not None)
    timings['results_process']=isinstance(results,ResultsProcess)
    # TensorRT's default stream adds implicit synchronizations. Reuse one
    # non-default stream; detection returns CPU results before leaving it.
    inference_stream = device.cuda_stream() if getattr(detector, "trt", False) else nullcontext()
    gpu_preprocess = (getattr(detector, "trt", False) and device.pick() is device.Device.CUDA
                      and torch.cuda.is_available() and os.environ.get("KUKKIRI_DETECT_GPU_PREPROCESS", "1") != "0")

    def write_checkpoint(first,cuts,detections,histogram):
        saved=time.perf_counter()
        journal.append(first,cuts,detections,histogram)
        timings['checkpoint_s']+=time.perf_counter()-saved

    def consume(first,cuts,detections,histogram):
        nonlocal ready
        saved=None
        if checkpoint_writer is not None:
            # Both workers read the same raw detections. Tracking owns the
            # project and only the checkpoint worker owns the SQL connection.
            saved=checkpoint_writer.submit(write_checkpoint,first,cuts,detections,histogram)
        elif journal is not None:
            write_checkpoint(first,cuts,detections,histogram)
        tracked=results.consume(first,cuts,detections)
        if saved is not None:
            started=time.perf_counter()
            saved.result()
            timings['checkpoint_wait_s']+=time.perf_counter()-started
        ready=tracked
        # Report only durable, tracked batches. Worker errors are rethrown on
        # the main scan thread before successful completion can be emitted.
        if progress: progress(ready-first_frame,stop-first_frame)

    def consume_download(first,cuts,count,finish,histogram):
        started=time.perf_counter()
        detections=finish()
        timings['download_finish_s']+=time.perf_counter()-started
        if len(detections)!=count:
            raise ValueError('Detector output count does not match decoded frames; refusing misaligned masks')
        consume(first,cuts,detections,histogram)

    first_frame=ready=first
    scan_started=time.perf_counter()
    next_snapshot_s=10.
    logger=logging.getLogger(__name__)
    log_snapshots=logger.isEnabledFor(logging.INFO)

    def wait_for_results(future):
        started=time.perf_counter()
        future.result()
        timings['result_wait_s']+=time.perf_counter()-started

    try:
        if journal is not None:
            started=time.perf_counter()
            for a,b,cuts,detections,histogram in journal.replay():
                ready=results.consume(a,cuts,detections)
                prev=torch.tensor(histogram,dtype=torch.float32)
                timings['checkpoint_frames']+=b-a
                if on_resume: on_resume(b-a)
                if progress: progress(ready-first,stop-first)
            ready=fi=results.drain()
            timings['replay_s']=time.perf_counter()-started
        if fi<stop:
            if coordinator is not None and hasattr(detector,'scan_submitter'):
                submitter=detector.scan_submitter(remaining_frames=stop-fi)
                if submitter is not None:
                    timings['download_finish_s']=0.
                    if not (separate_instances or object_slots): submitter.box_local=False
                    timings['box_masks']=bool(getattr(submitter,'box_local',False))
            if fi!=first: cap.set(cv2.CAP_PROP_POS_FRAMES,fi)
            reader.frame=fi;reader.start()
        else: reader.frame=fi
        produced=fi
        for batch in reader:
            if pending is not None and pending.done(): pending.result();pending=None
            with inference_stream:
                started = time.perf_counter()
                # Reuse the exact uploaded source pixels for scene histograms
                # and detector preprocessing instead of averaging HD frames on
                # the CPU, then uploading the same frames separately.
                areas=getattr(batch,'cut_areas',None)
                if gpu_preprocess and areas is None and getattr(batch,'images',None) is None:
                    batch = [torch.from_numpy(f).to("cuda") for f in batch]
                counts=getattr(batch,'scene_counts',None)
                if areas is not None:
                    # Prepared on the decode thread's stream (RF-DETR TensorRT).
                    from kukkiri.detection_pipeline import device_images
                    from kukkiri.remaster import _cut_flags_from_areas
                    areas=device_images(areas,batch.ready,areas.device)
                    cuts,prev=_cut_flags_from_areas(areas,prev.to(areas.device) if prev is not None else None,.3)
                elif counts is not None:
                    from kukkiri.detection_pipeline import cut_flags,cut_flags_host
                    find_cuts=cut_flags_host if submitter is not None and os.environ.get('KUKKIRI_DETECT_HOST_CUTS','1')!='0' else cut_flags
                    cuts,prev=find_cuts(counts,prev,getattr(detector,'device','cuda'))
                else:
                    cut_batch=[f if isinstance(f,torch.Tensor) else torch.from_numpy(f) for f in batch]
                    if (not gpu_preprocess and getattr(detector,"cuda_scene_cuts",False)
                            and torch.cuda.is_available()):
                        try:
                            cuts,prev=_cut_flags([f.to(detector.device) for f in cut_batch],prev.to(detector.device) if prev is not None else None,.3)
                        except torch.OutOfMemoryError:
                            cuts,prev=_cut_flags(cut_batch,prev.cpu() if prev is not None else None,.3)
                    else:
                        cuts,prev=_cut_flags(cut_batch,prev.to(cut_batch[0].device) if prev is not None else None,.3)
                    del cut_batch
                timings["cuts_s"] += time.perf_counter() - started
                started = time.perf_counter()
                if submitter is None:
                    detections=detector.detect_frames(batch,batch_size=batch_size)
                    count_ok=len(detections)==len(batch)
                else:
                    finish=submitter.submit(batch,batch_size)
                    count_ok=True  # Validate the completed download before persistence.
                if not count_ok or len(cuts)!=len(batch):
                    raise ValueError('Detector output count does not match decoded frames; refusing misaligned masks')
            elapsed = time.perf_counter() - started
            timings["inference_s"] += elapsed
            if not timings["batches"]:
                timings["first_batch_s"] = elapsed
            timings["batches"] += 1
            if coordinator is not None:
                if pending is not None: wait_for_results(pending)
                # Keep the checkpoint histogram on the CPU. A staged result
                # waits for its own download event in the worker.
                histogram=prev.detach().cpu()
                if submitter is None:
                    pending=coordinator.submit(consume,produced,cuts,detections,histogram)
                else:
                    pending=coordinator.submit(consume_download,produced,cuts,len(batch),finish,histogram)
            else: consume(produced,cuts,detections,prev)
            produced+=len(batch)
            if log_snapshots:
                elapsed_scan=time.perf_counter()-scan_started
                if elapsed_scan>=next_snapshot_s:
                    logger.info('detection stage snapshot: %s',json.dumps(dict(
                        timings,elapsed_s=round(elapsed_scan,3),frames_submitted=produced-first,
                        frames_ready=ready-first,decode_s=reader.decode_s,prepare_s=reader.prepare_s,
                        decode_wait_s=reader.wait_s,backend=project['detector']['backend'],decoder=decoder,
                        object_slots=object_slots,threshold=threshold,
                        **(cap.timing() if decoder=='ffmpeg' else {}),
                        **results.stage_timing())))
                    next_snapshot_s=elapsed_scan+10.
        if pending is not None: wait_for_results(pending);pending=None
        tracked=results.drain()  # a child process may still be tracking the last batches
        if tracked!=ready:
            ready=tracked
            if progress: progress(ready-first_frame,stop-first_frame)
        summary=results.finish()
        fi=summary['fi'];regions=summary['regions']
        project['cuts'].extend(summary['cuts'])
        encoded_payloads.update(summary['encoded_payloads'])
        timings.update(results.stage_timing())
        if journal is not None and fi==stop: journal.finish()
    finally:
        try:
            if coordinator is not None: coordinator.shutdown(wait=True,cancel_futures=True)
            if submitter is not None: submitter.close()
        finally:
            try: reader.close()
            finally:
                try:
                    results.close()
                finally:
                    try:
                        if checkpoint_writer is not None: checkpoint_writer.shutdown(wait=True,cancel_futures=False)
                        if preparer is not None: preparer.close()
                    finally:
                        if journal is not None: journal.close()
    timings['decode_s']=reader.decode_s
    if decoder=='ffmpeg': timings.update(cap.timing())
    timings['decode_wait_s']=reader.wait_s
    timings['prepare_s']=reader.prepare_s
    timings['cpu_workers']=preparer.workers if preparer is not None else 0
    timings['background_results']=coordinator is not None
    if submitter is not None and getattr(submitter,'graph_capture_s',0.):
        timings.update(graph_capture_s=submitter.graph_capture_s,graph_replays=submitter.graph_replays)
    timings['frames']=fi-first
    finalize_started=time.perf_counter()
    if fi==first:
        from kukkiri.detection_scan import NoDetectionFrames
        raise NoDetectionFrames('No frames could be read in the selected detection period')
    project['scan_status']={'complete':fi==stop,'first':first,'completed_stop':fi,'requested_stop':stop}
    if fi != stop:
        logger.warning('Detection ended early: read %s of %s frames. Preserving masks through source frame %s; the remaining interval is unscanned.',fi-first,stop-first,fi-1)
        project['scanned_ranges']=[[first,fi]]
        stop=fi
    if object_slots:
        # Empty slots are intentional editable objects, not invented masks.
        for index in range(object_slots):
            regions.setdefault(index,{'id':f'auto-{index}','label':'mosaic','enabled':True,'samples':{},'keyframes':[]})
            regions[index]['start'],regions[index]['end']=first,stop-1
        project['detector']['dropped_proposals']=summary['dropped']
        project['detector']['estimated_split_frames']=summary['estimated_frames']
    project["regions"] = [regions[key] for key in sorted(regions)]
    if separate_instances or object_slots:
        from kukkiri.mask_objects import create
        slot_group=uuid.uuid4().hex
        for index,region in enumerate(list(project['regions'])):
            if region['label']=='face': continue
            if region.get('samples'):
                obj=create(project,f'Object {index+1}',first,stop,[region['id']])
            else:
                obj=create(project,f'Object {index+1}',first,stop)
                obj['start'],obj['end']=first,stop-1
            obj['object_slot']=index+1 if object_slots else None
            if object_slots:
                obj['slot_group']=slot_group; obj['slot_range']=[first,stop]
            project['regions'].remove(region)
    project["original_masks"] = original_snapshot(project)
    validate(project,_checked_masks=encoded_payloads)
    timings['finalize_s']=time.perf_counter()-finalize_started
    logger.info("mask detection timing: %s", json.dumps(timings))
    detector.last_scan_timing=timings
    return project


def merge_scan(previous, detected, first, stop):
    """Replace auto detection only within the scanned interval; keep edits."""
    if previous["source"] != detected["source"]:
        raise ValueError("Cannot merge masks for different source videos")
    result = dict(detected)
    retained, manual = [], []
    for r in previous["regions"]:
        if r.get("keyframes") or r.get("brushes") or r.get("frame_shapes") or r.get("manual_union"):
            retained.append(r)
            manual.append(r)
        elif r["end"] < first or r["start"] >= stop:
            retained.append(r)
        else:
            for a, b in ((r["start"], min(first - 1, r["end"])), (max(stop, r["start"]), r["end"])):
                samples = {f: sample for f, sample in r.get("samples", {}).items() if a <= int(f) <= b}
                if a <= b and samples:
                    retained.append(dict(r, id=r["id"] + f"-part-{a}", start=a, end=b, samples=samples))

    ids = {r["id"] for r in retained}
    for region in detected["regions"]:
        region = copy.deepcopy(region)
        # Suppress only the pixels/frames represented by a retained manual
        # mask. One overlapping edited frame must not delete an entire track.
        for f, sample in list(region.get("samples", {}).items()):
            relevant = [r for r in manual if r["start"] <= int(f) <= r["end"]]
            if not relevant:
                continue
            det = region_at(region, int(f), (GRID, GRID))
            shape = det.mask.shape
            covered = np.zeros(shape, bool)
            for edit in relevant:
                if f in edit.get("samples", {}):
                    # The edited automatic/merged region replaces its own
                    # original footprint too (including erased edges).
                    base = region_at(dict(edit, keyframes=[], brushes={}, frame_shapes={}), int(f), (GRID, GRID), apply_brush=False)
                    covered |= cv2.resize(base.mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
                edited = region_at(edit, int(f), (GRID, GRID))
                # Include erased pixels, including a fully erased frame, so a
                # rescan cannot silently undo deliberate exclusions.
                if edited is not None:
                    covered |= cv2.resize(edited.mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
                    if edited.erase_mask is not None:
                        covered |= cv2.resize(edited.erase_mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
                brush = edit.get("brushes", {}).get(f)
                if brush:
                    covered |= cv2.resize(unpack_mask(brush["erase"]).astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            remaining = det.mask & ~covered
            if not remaining.any():
                del region["samples"][f]
            elif covered.any():
                region["samples"][f] = dict(sample, mask=pack_mask(remaining))
        if not region.get("samples"):
            continue
        if region["id"] in ids:
            region["id"] += "-" + uuid.uuid4().hex[:8]
        ids.add(region["id"])
        retained.append(region)
    result["regions"] = retained
    result["cuts"] = sorted(set(c for c in previous.get("cuts", []) if c <= first or c >= stop)
                            | set(detected.get("cuts", [])))
    result["scanned_ranges"] = previous.get("scanned_ranges", []) + [[first, stop]]
    baseline = replace_period(original_project(previous), original_project(detected), first, stop)
    result["original_masks"] = original_snapshot(baseline)
    validate(result)
    return result


def replace_period(previous, replacement, first, stop, *, _checked_masks=None):
    """Discard edits only inside an interval; leave all other source frames intact."""
    if previous["source"] != replacement["source"]:
        raise ValueError("Cannot replace masks for different source videos")
    regions = []
    for r in previous["regions"]:
        if r["end"] < first or r["start"] >= stop:
            regions.append(r)
            continue
        for a, b in ((r["start"], min(r["end"], first - 1)), (max(stop, r["start"]), r["end"])):
            if a <= b:
                regions.append(dict(r, id=r["id"] + "-" + uuid.uuid4().hex[:8], start=a, end=b,
                                    samples={f: s for f, s in r.get("samples", {}).items() if a <= int(f) <= b},
                                    frame_shapes={f: p for f, p in r.get("frame_shapes", {}).items() if a <= int(f) <= b},
                                    brushes={f: e for f, e in r.get("brushes", {}).items() if a <= int(f) <= b}))
    ids = {r["id"] for r in regions}
    for r in replacement["regions"]:
        a, b = max(first, r["start"]), min(stop - 1, r["end"])
        if a > b:
            continue
        region_id = r["id"] if r["id"] not in ids else r["id"] + "-" + uuid.uuid4().hex[:8]
        ids.add(region_id)
        regions.append(dict(r, id=region_id, start=a, end=b,
                            samples={f: s for f, s in r.get("samples", {}).items() if a <= int(f) <= b},
                            frame_shapes={f: p for f, p in r.get("frame_shapes", {}).items() if a <= int(f) <= b},
                            brushes={f: e for f, e in r.get("brushes", {}).items() if a <= int(f) <= b}))
    result = dict(previous, regions=regions,
                  cuts=sorted(set(c for c in previous.get("cuts", []) if c <= first or c >= stop)
                              | set(c for c in replacement.get("cuts", []) if first <= c < stop)))
    validate(result, _checked_masks=_checked_masks)
    return result


def remove_frames(project, region_ids, ranges):
    """Delete the masks of ``region_ids`` on the inclusive frame ``ranges``.

    A region loses its records there and is split around them; pieces left
    without any mask are dropped. The first piece keeps the region's ID.
    Returns the number of regions changed. The detector baseline
    (``original_masks``) is untouched, so Reset still restores it.
    """
    from kukkiri.mask_tracks import presence_runs
    cuts = sorted([int(a), int(b)] for a, b in ranges)
    ids, regions, changed = set(region_ids), [], 0
    for r in project["regions"]:
        if r["id"] not in ids or not any(a <= r["end"] and b >= r["start"] for a, b in cuts):
            regions.append(r)
            continue
        changed += 1
        keep, start = [], r["start"]
        for a, b in cuts:
            if b < start:
                continue
            if a > start:
                keep.append((start, min(a - 1, r["end"])))
            start = max(start, b + 1)
            if start > r["end"]:
                break
        if start <= r["end"]:
            keep.append((start, r["end"]))
        first = True
        for a, b in keep:
            piece = dict(r, id=r["id"] if first else r["id"] + "-" + uuid.uuid4().hex[:8], start=a, end=b,
                         samples={f: v for f, v in r.get("samples", {}).items() if a <= int(f) <= b},
                         frame_shapes={f: v for f, v in r.get("frame_shapes", {}).items() if a <= int(f) <= b},
                         brushes={f: v for f, v in r.get("brushes", {}).items() if a <= int(f) <= b})
            for key in ("keyframes", "motion_keys", "hidden_ranges", "history_breaks", "object_zoom_ranges"):
                if key in r:
                    piece[key] = copy.deepcopy(r[key])  # Pieces never share mutable records.
            if presence_runs(piece, a, b + 1):
                regions.append(piece)
                first = False
    project["regions"] = regions
    return changed


def apply_frame_detection(project, detected, frame):
    return apply_period_detection(project,detected,frame,frame+1)


def apply_period_detection(project,detected,first,stop,*,_checked_masks=None):
    """``_checked_masks`` (e.g. from ``load``) is shared by every validation here."""
    checked={} if _checked_masks is None else _checked_masks
    coverage=detected.get('scan_status')
    if coverage is not None and not coverage['complete']:
        first=max(first,coverage['first']); stop=min(stop,coverage['completed_stop'])
        if first>=stop: raise ValueError('No completed detection frames overlap this period')
    count=detected.get('detector',{}).get('object_slots',0)
    if count:
        groups={}
        for region in project['regions']:
            bounds=region.get('slot_range',[])
            if region.get('slot_group') and len(bounds)==2 and bounds[0]<=first<stop<=bounds[1]:
                groups.setdefault(region['slot_group'],{})[region.get('object_slot')]=region
        existing=next((group for group in reversed(list(groups.values())) if set(group)==set(range(1,count+1))),None)
        if existing:
            from kukkiri.mask_instances import rescan_slot_mapping
            mapping=rescan_slot_mapping(project,detected,existing,first,stop)
            detected=copy.deepcopy(detected)
            keys=('object_id','object_name','object_layer','object_color','object_gap_s','object_zoom_ranges','object_slot','slot_group','slot_range')
            def remap(regions):
                for region in regions:
                    old=mapping.get(region.get('object_slot'))
                    if old is not None:
                        for key in keys:
                            if key in old: region[key]=copy.deepcopy(old[key])
            remap(detected['regions'])
            if 'original_masks' in detected: remap(detected['original_masks']['regions'])
    result = replace_period(project, detected, first, stop, _checked_masks=checked)
    baseline = replace_period(original_project(project), original_project(detected), first, stop, _checked_masks=checked)
    result["original_masks"] = original_snapshot(baseline)
    if "detector" in detected: result["detector"]=copy.deepcopy(detected["detector"])
    result["scanned_ranges"]=project.get("scanned_ranges",[])+[[first,stop]]
    if coverage is not None: result['scan_status']=copy.deepcopy(coverage)
    validate(result, _checked_masks=checked)
    return result


def reset_period(project, first, stop):
    return replace_period(project, original_project(project), first, stop)


def merge_selected(project, region_ids, first, stop, progress=None):
    """Union checked regions during this review period, preserving their outlines.

    This creates one logical region and one crop per frame, not a filled box.
    Source regions outside the selected period remain unchanged.
    """
    ids = set(region_ids)
    selected = [r for r in project["regions"] if r["id"] in ids]
    if len(selected) < 2:
        raise ValueError("Select at least two regions with Ctrl-click or Shift-click")
    if any(not r["enabled"] for r in selected):
        raise ValueError("Only enabled regions can be merged. Check the intended regions first.")
    object_ids={r["object_id"] for r in selected if r.get("object_track")}
    if len(object_ids)>1:
        raise ValueError("Different objects cannot be merged; keep their identities separate")
    first, stop = max(0, first), min(project["frames"], stop)
    hw = brush_shape((project["height"], project["width"]))
    mh, mw = hw
    samples = {}
    for frame in range(first, stop):
        if progress is not None and progress(frame - first, stop - first) is False:
            raise ValueError("Merge cancelled; no masks were changed")
        union, excluded = np.zeros(hw, bool), np.zeros(hw, bool)
        for r in selected:
            d = region_at(r, frame, hw)
            if d is None:
                continue
            union |= cv2.resize(d.mask.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST).astype(bool)
            if d.erase_mask is not None:
                excluded |= cv2.resize(d.erase_mask.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST).astype(bool)
        bounds = mask_bounds(union)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        excluded &= ~union  # Another selected mask can deliberately cover an erased pixel.
        samples[str(frame)] = {"box": [float(x0 / mw), float(y0 / mh), float(x1 / mw), float(y1 / mh)],
                                "mask": pack_mask(union), "score": 1.,
                                "erase_mask": pack_mask(excluded) if excluded.any() else None}
    if not samples:
        raise ValueError("Selected regions have no masks in this review period")
    merged = {"id": "merged-" + uuid.uuid4().hex[:12], "label": "manual", "enabled": True,
              "manual_union": True, "start": min(map(int, samples)), "end": max(map(int, samples)),
              "samples": samples, "keyframes": [], "merged_from": sorted(ids)}
    if object_ids:
        from kukkiri.mask_objects import _metadata
        merged.update(_metadata(next(r for r in selected if r.get("object_track"))))
    regions = [r for r in project["regions"] if r["id"] not in ids]
    for r in selected:
        for start, end in ((r["start"], min(r["end"], first - 1)), (max(r["start"], stop), r["end"])):
            if start > end:
                continue
            regions.append(dict(r, id=r["id"] + "-" + uuid.uuid4().hex[:8], start=start, end=end,
                                 samples={f: s for f, s in r.get("samples", {}).items() if start <= int(f) <= end},
                                 frame_shapes={f: p for f, p in r.get("frame_shapes", {}).items() if start <= int(f) <= end},
                                 brushes={f: b for f, b in r.get("brushes", {}).items() if start <= int(f) <= end}))
    result = dict(project, regions=regions + [merged])
    validate(result)
    return result, merged["id"]


def produce_jobs(project, frames, source, stats, *, offset_s=0., padding=0):
    """Schedule only saved, enabled regions. Never run or reclassify a detector."""
    from kukkiri.streaming import SpanEmitter
    from kukkiri.tracker import Track
    from kukkiri.remaster import _track_span
    from kukkiri.small_objects import forced_at

    enabled = [r for r in project["regions"] if r["enabled"]]
    object_mode=any(r.get("object_track") for r in enabled)
    recovery=None
    if object_mode and not getattr(source,'geometry_only',False):
        from kukkiri.anchor_recovery import RecoveryPlanner
        candidate=RecoveryPlanner(project)
        if candidate.parts: recovery=candidate
    object_breaks={}
    for region in project["regions"]:
        if region.get("object_track"):
            object_breaks.setdefault(region["object_id"],set()).update(region.get("history_breaks",[]))
    object_breaks={oid:sorted(breaks) for oid,breaks in object_breaks.items()}
    emitter, active, next_id, fi = SpanEmitter(min_length=1), {}, 0, 0
    starts = {}
    prev_src_frame = -1
    step = getattr(frames, "stride", project["fps"] / frames.fps)
    def close(key):
        track = active.pop(key)
        stats["n_tracks"] += 1
        _, end, area = _track_span(track)
        stats["tracks"].append((starts.pop(key), end, area))
        for job in emitter.close(track):
            source.put(job)
    try:
        for batch in frames.iter_batches():
            for frame in batch:
                if fi >= len(source.pending):
                    break
                src_frame = int(math.floor(offset_s * project["fps"] + fi * step + 1e-6))
                if any(prev_src_frame < c <= src_frame for c in project.get("cuts", [])):
                    for key in list(active):
                        close(key)
                for key,track in list(active.items()):
                    if track.object_id and any(prev_src_frame<b<=src_frame for b in object_breaks.get(track.object_id,[])):
                        close(key)
                present = set()
                if object_mode and getattr(source,"geometry_only",False):
                    # Planning needs boxes only; unchanged samples are remembered between estimates.
                    from kukkiri.mask_objects import frame_boxes
                    detections=frame_boxes(project,src_frame,tuple(frame.shape[:2]),enabled,memo=getattr(frames,"bounds_memo",None))
                elif object_mode:
                    from kukkiri.mask_objects import frame_detections
                    detections=frame_detections(project,src_frame,tuple(frame.shape[:2]),enabled)
                else:
                    detections=[(r["id"],det,None) for r in enabled
                                if (det:=region_at(r,src_frame,tuple(frame.shape[:2]))) is not None]
                recovery_weights=recovery.at(src_frame,detections,tuple(frame.shape[:2])) if recovery is not None else {}
                for key,det,object_region in detections:
                    present.add(key)
                    zoom=forced_at(object_region,src_frame) if object_region is not None else 1.
                    if key in active and active[key].force_zoom!=zoom: close(key)
                    if key not in active:
                        active[key] = Track(next_id, mask_padding=padding)
                        active[key].force_zoom=zoom
                        active[key].review_region_id=key
                        active[key].render_start=fi
                        if object_region is not None:
                            import bisect
                            active[key].object_id=object_region["object_id"]
                            active[key].object_layer=object_region["object_layer"]
                            active[key].object_max_gap=max(1,round(object_region["object_gap_s"]*frames.fps))
                            breaks=object_breaks.get(object_region["object_id"],[])
                            scene=bisect.bisect_right(project.get("cuts",[]),src_frame)
                            active[key].object_epoch=scene*(len(breaks)+1)+bisect.bisect_right(breaks,src_frame)
                        starts[key] = fi
                        next_id += 1
                    track = active[key]
                    if object_region is not None:
                        from kukkiri.detector import Detection
                        from kukkiri.appearance_anchor import active as active_anchor
                        anchor=active_anchor(project,object_region,src_frame)
                        if anchor is not None and anchor.get('mode')=='recovery':
                            anchor=dict(anchor,_recovery=recovery_weights.get(object_region['object_id']))
                        track.appearance_anchors[fi]=anchor
                        track.object_boxes[fi]=object_region["object_pose"]
                        # Keep the model crop/routing tied to object extent,
                        # while its mask contains only currently owned pixels.
                        det=Detection(object_region["object_pose"],det.score,det.label,det.mask,det.erase_mask)
                    if getattr(source,"geometry_only",False):
                        from kukkiri.detector import Detection
                        det=Detection(det.box,det.score,det.label,None)
                    track.add(fi, det)
                    if det.erase_mask is not None:
                        track.erase_masks[fi] = det.erase_mask
                    stats["n_detections"] += 1
                    stats.setdefault("reviewed_frames", set()).add(fi)
                    for job in emitter.poll(track, fi):
                        source.put(job)
                    # Staged planning retains jobs for later replay; their
                    # referenced tracks must retain masks until replay finishes.
                    low = 0 if hasattr(source, "events") else max(0, getattr(frames, "_low", 0) - 12)
                    if getattr(source,'resume_frame',0):
                        low=max(0,min(getattr(frames,'_low',0),source.geometry_low,emitter.next_start(track))-12)
                    for f in [f for f in track.boxes if f < low]:
                        track.boxes.pop(f, None)
                        track.masks.pop(f, None)
                        track.erase_masks.pop(f, None)
                        track.object_boxes.pop(f,None)
                        track.appearance_anchors.pop(f,None)
                    track.seen = track.seen[-3:]
                for key in list(active):
                    if key not in present:
                        close(key)
                source.advance(min([emitter.next_start(tr) for tr in active.values()] + [fi + 1]))
                if fi<getattr(source,'resume_frame',0):
                    release=getattr(frames,'release',None)
                    if release is not None: release(fi)
                prev_src_frame, fi = src_frame, fi + 1
        for key in list(active):
            close(key)
    except BaseException as e:
        stats.setdefault("error", e)
        frames.stop()
    finally:
        stats["n_frames"] = fi
        source.close(fi)
