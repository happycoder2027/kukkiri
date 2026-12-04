"""Mask-project continuity preview; never reads source media or estimates motion."""
from __future__ import annotations

import numpy as np

from kukkiri import mask_review as masks,mask_motion


def profile(project, region, first, stop, *, cache=None, cancelled=lambda: False):
    """Consecutive source frames with a schedulable mask, split at known cuts.

    This previews mask identity/coverage eligibility, not the effective temporal
    blending weight. Motion confidence can only be measured during restoration.
    Immutable sample/edit records let small edits reuse prior presence checks.
    """
    cache = {} if cache is None else dict(cache)
    present = np.zeros(stop - first, bool)
    hw = project["height"], project["width"]
    object_mode=region.get("object_track",False)
    object_parts=[r for r in project.get("regions",[region]) if r.get("object_track")]
    if object_mode:
        from kukkiri.mask_objects import frame_detections
        scale=min(1.,512/max(hw))
        preview_hw=tuple(max(1,round(v*scale)) for v in hw)
        for frame in range(first,stop):
            if cancelled(): return None,cache
            refs=tuple(value for r in object_parts for value in
                       (r["id"],r["start"],r["end"],r["enabled"],r.get("hidden_ranges"),r.get("object_layer"),
                        r.get("samples",{}).get(str(frame)),r.get("brushes",{}).get(str(frame)),
                        r.get("frame_shapes",{}).get(str(frame)),r.get("keyframes"),r.get("motion_keys")))
            old=cache.get(frame)
            if old is not None and all(a is b for a,b in zip(old[0],refs)) and len(old[0])==len(refs):
                exists=old[1]
            else:
                exists=any(obj and obj["object_id"]==region["object_id"] for _,_,obj in frame_detections(project,frame,preview_hw,object_parts))
                cache[frame]=refs,exists
            present[frame-first]=exists
    for frame in range(max(first, region["start"]), min(stop, region["end"] + 1)):
        if object_mode: break
        if cancelled():
            return None, cache
        key = str(frame)
        refs = (region.get("samples", {}).get(key), region.get("brushes", {}).get(key),
                region.get("frame_shapes", {}).get(key), region.get("keyframes"),region.get("motion_keys"))
        old = cache.get(frame)
        if old is not None and all(a is b for a, b in zip(old[0], refs)):
            exists = old[1]
        elif mask_motion.active(region,frame):
            exists=True
            cache[frame]=refs,exists
        elif refs[1] is None:
            # Unpainted samples/polygons are scheduled directly by region_at;
            # no need to decompress every automatic mask on a long timeline.
            exists = refs[0] is not None or masks.polygon_at(region, frame) is not None
            cache[frame] = refs, exists
        else:
            exists = masks.region_at(region, frame, hw) is not None
            cache[frame] = refs, exists
        present[frame - first] = exists
    cuts = set(project.get("cuts", []))
    history_breaks=({frame for part in object_parts if part.get("object_id")==region["object_id"]
                     for frame in part.get("history_breaks",[])} if object_mode else set())
    boundaries=cuts|history_breaks
    runs, start = [], None
    for index, exists in enumerate(present):
        frame = first + index
        if start is not None and (not exists or frame in boundaries):
            runs.append((start, frame - 1))
            start = None
        if exists and start is None:
            start = frame
    if start is not None:
        runs.append((start, stop - 1))
    data={"id": region["id"], "enabled": region["enabled"], "first": first, "stop": stop,
          "runs": runs, "cuts": sorted(c for c in cuts if first <= c < stop)}
    if object_mode:
        data["object_id"]=region["object_id"]
        data["history_breaks"]=sorted(c for c in history_breaks if first<=c<stop)
        data["memory_links"]=[(a[1],b[0]) for a,b in zip(runs,runs[1:])
                              if (b[0]-a[1])/project["fps"]<=region["object_gap_s"]
                              and not any(a[1]<c<=b[0] for c in boundaries)]
    return data,cache
