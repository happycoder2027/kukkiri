"""Motion-aware propagation of manual mask corrections, without detector/model loads.

Results are built separately and committed by the editor only after completion.
Frames are decoded locally; no frames or thumbnails are written by this module.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from kukkiri import mask_review as masks


class PropagationCancelled(ValueError):
    pass


def manual_frames(region):
    """Generated results are never anchors unless the user edits them again."""
    return sorted({k["frame"] for k in region.get("keyframes", [])}
                  | set(map(int,region.get("motion_keys",{})))
                  | set(map(int, region.get("frame_shapes", {})))
                  | {int(f) for f, b in region.get("brushes", {}).items() if not b.get("propagated")})


def _resize(mask, hw):
    return cv2.resize(mask.astype(np.uint8), hw[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def correction_layers(region, frame, hw):
    """Copy only the edit, never the source frame's automatic segmentation."""
    brush = region.get("brushes", {}).get(str(frame), {})
    if region.get("object_track"):
        desired=masks.region_at(region,frame,hw)
        return (np.zeros(hw,bool) if desired is None else _resize(desired.mask,hw)),np.zeros(hw,bool)
    has_shape = (str(frame) in region.get("frame_shapes", {})
                 or any(k["frame"] == frame for k in region.get("keyframes", [])))
    if has_shape and not brush.get("replace_shape"):
        desired = masks.region_at(region, frame, hw)
        target = np.zeros(hw, bool) if desired is None else _resize(desired.mask, hw)
        base = masks.region_at(dict(region, keyframes=[], frame_shapes={}, brushes={}), frame, hw)
        original = np.zeros(hw, bool) if base is None else _resize(base.mask, hw)
        return target & ~original, original & ~target
    if brush:
        return tuple(_resize(masks.unpack_mask(brush[key]), hw) for key in ("add", "erase"))
    raise ValueError("Select a manually edited frame before propagating")


def _gray(frame, hw):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), hw[::-1], interpolation=cv2.INTER_AREA)


def _scene_cut(a, b):
    # Require both a large histogram change and a large pixel change. Known
    # detector cuts are checked separately, including similar-looking cuts.
    ha = cv2.calcHist([a], [0], None, [32], [0, 256]).ravel()
    hb = cv2.calcHist([b], [0], None, [32], [0, 256]).ravel()
    return (np.abs(ha - hb).sum() / (2 * a.size) > .45
            and np.abs(a.astype(np.float32) - b).mean() / 255 > .20)


class _Motion:
    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setUseSpatialPropagation(True)
        self.anchor_map = self.seed_add = self.seed_erase = None

    def warp(self, source, target, add, erase):
        forward = self.flow.calc(source, target, None)
        backward = self.flow.calc(target, source, None)
        y, x = np.mgrid[:target.shape[0], :target.shape[1]].astype(np.float32)
        mx, my = x + backward[..., 0], y + backward[..., 1]
        def remap(value, interpolation):
            return cv2.remap(value, mx, my, interpolation, borderMode=cv2.BORDER_CONSTANT)
        if self.anchor_map is None:
            self.anchor_map = (x, y)
            self.seed_add, self.seed_erase = add.astype(np.uint8), erase.astype(np.uint8)
        # Compose continuous coordinates back to the anchor, then sample the
        # original shape once. Repeated nearest-neighbor mask warps erase small
        # rotations/subpixel motion and accumulate severe shape drift.
        ax, ay = (cv2.remap(grid, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-10000)
                  for grid in self.anchor_map)
        wa = cv2.remap(self.seed_add, ax, ay, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(bool)
        we = cv2.remap(self.seed_erase, ax, ay, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(bool)
        self.anchor_map = (ax, ay)
        support = wa | we
        if not (add | erase).any():
            return wa, we, True  # An explicit empty correction is a valid anchor.
        consistent = np.linalg.norm(backward + remap(forward, cv2.INTER_LINEAR), axis=-1) < 2.5
        appearance_error = np.abs(remap(source, cv2.INTER_LINEAR).astype(np.float32) - target)
        reliable = (support.any() and consistent[support].mean() >= .70
                    and .40 <= support.sum() / max(1, (add | erase).sum()) <= 2.5
                    and appearance_error[support].mean() <= 45.)
        # Keep the complete shape on accepted steps. Clipping every uncertain
        # edge pixel on every step would progressively eat away the correction.
        return wa, we, bool(reliable)


def propagate(src, project, region_id, first, stop, *, anchor_frame=None, progress=None):
    """Propagate nearest manual anchors in [first, stop), in both directions.

    Explicit manual frames are always protected. Known and newly detected cuts
    and unreliable flow stop a direction; another anchor can restart tracking.
    The input project is never mutated, including on cancellation or failure.
    """
    if not 0 <= first < stop <= project["frames"]:
        raise ValueError("Propagation interval is outside the video")
    if masks.identity(Path(src)) != project["source"]:
        raise ValueError("Video changed since this mask project was opened")
    original = next((r for r in project["regions"] if r["id"] == region_id), None)
    if original is None:
        raise ValueError("Select a region to propagate")
    if original.get("motion_keys"):
        raise ValueError("Use motion keys for this animation; remove animation before optical-flow tracking.")
    protected = set(manual_frames(original))
    if original.get("object_track"):
        from kukkiri.mask_objects import hidden
        protected={f for f in protected if not hidden(original,f)}
    anchors = sorted(f for f in protected if first <= f < stop)
    if anchor_frame is not None:
        anchors = [anchor_frame] if anchor_frame in anchors else []
    if not anchors:
        raise ValueError("No manually edited frames in this interval; paint, erase or draw an anchor first")
    region = dict(original, brushes=dict(original.get("brushes", {})))
    hw = (project["height"], project["width"])
    scale = min(1., 960 / max(hw))
    flow_hw = tuple(max(12, round(v * scale)) for v in hw)
    cuts = set(project.get("cuts", []))
    report = {"frames": 0, "anchors": anchors, "stops": [], "first": first, "stop": stop}
    # Reverse decoding uses a bounded 24-frame gray cache instead of seeking
    # through a codec GOP separately for every frame. Packed output masks are
    # the only state that grows with interval duration.
    reverse_cache = {}
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Could not open video for mask propagation")
    total = stop - first - sum(first <= f < stop for f in protected)
    done = 0

    def notify():
        if progress is not None and progress(done, total) is False:
            raise PropagationCancelled("Propagation cancelled; no masks were changed")

    def read(frame, backward=False):
        notify()
        if backward:
            if frame not in reverse_cache:
                reverse_cache.clear()
                first_cached = max(first, frame - 23)
                cap.set(cv2.CAP_PROP_POS_FRAMES, first_cached)
                for fi in range(first_cached, frame + 1):
                    notify()
                    ok, value = cap.read()
                    if not ok:
                        raise ValueError(f"Could not decode frame {fi}; no masks were changed")
                    reverse_cache[fi] = _gray(value, flow_hw)
            return reverse_cache[frame]
        reverse_cache.clear()
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, value = cap.read()
        if not ok:
            raise ValueError(f"Could not decode frame {frame}; no masks were changed")
        return _gray(value, flow_hw)

    try:
        for index, anchor in enumerate(anchors):
            # Divide at anchor midpoints; each frame uses its closest anchor.
            lo = first if index == 0 else (anchors[index - 1] + anchor) // 2 + 1
            hi = stop if index + 1 == len(anchors) else (anchor + anchors[index + 1]) // 2 + 1
            # A cut takes precedence over midpoint ownership: the anchor on
            # each side must be able to reach right up to its shot boundary.
            shot_start = max((c for c in cuts if c <= anchor), default=0)
            shot_stop = min((c for c in cuts if c > anchor), default=project["frames"])
            if index == 0 or anchors[index - 1] < shot_start:
                lo = max(first, shot_start)
            if index + 1 == len(anchors) or anchors[index + 1] >= shot_stop:
                hi = min(stop, shot_stop)
            if hi == shot_stop and hi < stop:
                report["stops"].append({"frame": hi, "reason": "cut"})
            if lo == shot_start and lo > first:
                report["stops"].append({"frame": lo - 1, "reason": "cut"})
            seed = read(anchor)
            sa, se = correction_layers(original, anchor, flow_hw)
            replace_shape = bool(original.get("keyframes") and not original.get("samples"))
            for step, targets in ((1, range(anchor + 1, hi)), (-1, range(anchor - 1, lo - 1, -1))):
                previous, a, e, prev_frame = seed, sa, se, anchor
                motion = _Motion()
                for frame in targets:
                    notify()
                    if original.get("object_track") and hidden(original,frame):
                        report["stops"].append({"frame":frame,"reason":"hidden"})
                        break
                    # Never overwrite or track past another explicit edit,
                    # even in current-frame-only mode.
                    if frame in protected:
                        report["stops"].append({"frame": frame, "reason": "manual"})
                        break
                    if max(prev_frame, frame) in cuts:
                        report["stops"].append({"frame": frame, "reason": "cut"})
                        break
                    current = read(frame, backward=step < 0)
                    if _scene_cut(previous, current):
                        report["stops"].append({"frame": frame, "reason": "cut"})
                        break
                    a, e, reliable = motion.warp(previous, current, a, e)
                    if not reliable:
                        report["stops"].append({"frame": frame, "reason": "tracking"})
                        break
                    region["brushes"][str(frame)] = {
                        "add": masks.pack_mask(a), "erase": masks.pack_mask(e),
                        "propagated": True, "anchor": anchor, **({"replace_shape": True} if replace_shape else {}),
                        **({"replace_base":True} if original.get("object_track") else {})}
                    region["start"], region["end"] = min(region["start"], frame), max(region["end"], frame)
                    report["frames"] += 1
                    done += 1
                    previous, prev_frame = current, frame
        notify()
    finally:
        cap.release()
    if report["frames"]:
        region["label"] = "manual"
    return region, report
