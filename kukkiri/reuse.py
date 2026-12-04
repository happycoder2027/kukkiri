"""Frame-weighted AI-result reuse accounting, independent of encoding time."""
from __future__ import annotations


def empty():
    return {'clip_frames':0,'cache_clip_frames':0,'checkpoint_clip_frames':0,'generated_clip_frames':0}


def record(stats,span,origin):
    count=len(span)
    stats['clip_frames']+=count
    stats[origin+'_clip_frames']+=count


def combine(parts):
    result=empty()
    for part in parts:
        if part is None: return None
        for name in result: result[name]+=part[name]
    return result


def from_checkpoint(stats):
    if stats is None: return None
    return dict(empty(),clip_frames=stats['clip_frames'],checkpoint_clip_frames=stats['clip_frames'])


def percentages(stats):
    if stats is None or not stats.get('clip_frames'): return None
    total=stats['clip_frames']
    return {'reused':100*(stats['cache_clip_frames']+stats['checkpoint_clip_frames'])/total,
            'cache':100*stats['cache_clip_frames']/total,
            'checkpoint':100*stats['checkpoint_clip_frames']/total}


def log_summary(logger,stats,*,whole_picture=False):
    values=percentages(stats)
    if values is not None:
        logger.warning('AI result reuse: %.1f%% (cache %.1f%%; checkpoints %.1f%%; weighted by clip frames)',
                       values['reused'],values['cache'],values['checkpoint'])
    elif whole_picture:
        logger.warning('AI result reuse: 0.0% (whole-picture mode does not reuse AI clips)')
    elif stats is not None:
        logger.warning('AI result reuse: not applicable (no AI clips required)')
    else:
        logger.warning('AI result reuse: unavailable (reuse measurements were not recorded for every part)')
