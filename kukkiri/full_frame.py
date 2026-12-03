from __future__ import annotations

import logging

from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

SIDE = 32
PIXEL_BUDGET = 32 * 1024 * 1024
MIN_CLIP = 17  # More than SEAM, with enough overlap for LEAD.
logger = logging.getLogger(__name__)


def clip_length(frame_hw: tuple[int, int]) -> int:
    """Bound full-picture inference by pixel volume, preserving source resolution."""
    h, w = frame_hw
    padded_pixels = -(-h // SIDE) * SIDE * -(-w // SIDE) * SIDE
    limit = PIXEL_BUDGET // max(1, padded_pixels)
    return max([MIN_CLIP] + [n for n in (25, 33, 49, 65, 81, CLIP) if n <= limit])


def _restore_clip(ltx, clip, lead=None):
    import torch
    import torch.nn.functional as F

    h, w = clip.shape[1:3]
    try:
        x = F.pad(clip.permute(0, 3, 1, 2).float(), (0, -w % SIDE, 0, -h % SIDE), mode="replicate")
        if lead is not None:
            lead = F.pad(lead.permute(0, 3, 1, 2).float(), (0, -w % SIDE, 0, -h % SIDE), mode="replicate")
            lead = lead.permute(0, 2, 3, 1).to(torch.uint8)
        out = ltx.restore_canvas(x.permute(0, 2, 3, 1).to(torch.uint8), lead)
    except torch.OutOfMemoryError as e:
        raise MemoryError(f"not enough GPU memory to restore the full frame at {w}x{h}: use a smaller video (or "
                          "--max-1080p above 1080p), or restore without --full-frame") from e
    return torch.from_numpy(out[:, :h, :w]).to(clip.device).float()


def restore(frames, ltx, sink, on_clip=None, temporal_smoothing=0.) -> int:
    import torch

    held, tail, tail_weights, lead = [], None, None, None
    start, clip_size = 0, None
    temporal = None
    if temporal_smoothing:
        from kukkiri.temporal import TemporalStabilizer
        temporal = TemporalStabilizer(temporal_smoothing)

    def emit(clip, last: bool):
        nonlocal tail, tail_weights, lead, start
        if on_clip:
            on_clip(start, len(clip))
        sp = list(range(len(clip)))
        w = seam_weights(sp, tail is not None, not last)
        y = _restore_clip(ltx, torch.stack(clip), lead)
        n = len(clip) if last else len(clip) - SEAM
        lead = None if last else (y[n:n + LEAD] + 0.5).clamp(0, 255).to(torch.uint8)
        total = torch.tensor([w[i] for i in sp], device=y.device)
        y *= total.view(-1, 1, 1, 1)
        if tail is not None:
            y[:SEAM] += tail
            total[:SEAM] += tail_weights
        tail = None if last else y[n:].clone()
        tail_weights = None if last else total[n:].clone()
        # Short windows can overlap more than two neighbours. Normalize the
        # accumulated weights instead of assuming each seam sums to one.
        done = (y[:n] / total[:n].clamp_min(1e-6).view(-1, 1, 1, 1) + 0.5).clamp(0, 255).to(torch.uint8)
        for i in range(n):
            value = done[i]
            if temporal is not None:
                temporal.begin_frame(start + i, clip[i])
                crop = value.permute(2, 0, 1).float()
                h, w = value.shape[:2]
                value = temporal.apply(0, crop, crop.new_ones((1,h,w)), (0,0,w,h)).round().clamp(0,255).to(torch.uint8).permute(1,2,0).contiguous()
            sink(start + i, value)
            frames.release(start + i)
        start += n
        return clip[n:]

    for batch in frames.iter_batches():
        if not batch:
            continue
        if clip_size is None:
            clip_size = clip_length(tuple(batch[0].shape[:2]))
            logger.info("whole-picture restoration: %s-frame windows with %s-frame overlap", clip_size, SEAM)
        held += batch
        while len(held) > clip_size:
            rest = held[clip_size:]
            held = emit(held[:clip_size], False) + rest
    if held:
        emit(held, True)
    if temporal is not None:
        temporal.clear()
    return start
