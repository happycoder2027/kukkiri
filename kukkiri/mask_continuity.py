"""Mask-project continuity preview; never reads source media or estimates motion."""
from __future__ import annotations

import numpy as np

from kukkiri import mask_review as masks


def profile(project, region, first, stop, *, cache=None, cancelled=lambda: False):
    """Consecutive source frames with a schedulable mask, split at known cuts.

    This previews mask identity/coverage eligibility, not the effective temporal
    blending weight. Motion confidence can only be measured during restoration.
    Immutable sample/edit records let small edits reuse prior presence checks.
    """
    cache = {} if cache is None else dict(cache)
    present = np.zeros(stop - first, bool)
    hw = project["height"], project["width"]
    for frame in range(max(first, region["start"]), min(stop, region["end"] + 1)):
        if cancelled():
            return None, cache
        key = str(frame)
        refs = (region.get("samples", {}).get(key), region.get("brushes", {}).get(key),
                region.get("frame_shapes", {}).get(key), region.get("keyframes"))
        old = cache.get(frame)
        if old is not None and all(a is b for a, b in zip(old[0], refs)):
            exists = old[1]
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
    runs, start = [], None
    for index, exists in enumerate(present):
        frame = first + index
        if start is not None and (not exists or frame in cuts):
            runs.append((start, frame - 1))
            start = None
        if exists and start is None:
            start = frame
    if start is not None:
        runs.append((start, stop - 1))
    return {"id": region["id"], "enabled": region["enabled"], "first": first, "stop": stop,
            "runs": runs, "cuts": sorted(c for c in cuts if first <= c < stop)}, cache
