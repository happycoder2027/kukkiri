"""One repaired, constant-frame-rate working copy for damaged or irregular videos.

The review editor, detection and restoration read video through different
decoders. On a clean file they agree frame for frame; on a damaged one they do
not (the strict detection decoder stops at the damage, NVDEC drops damaged
frames and shifts everything after them), so masks land on the wrong frames.
A constant-frame-rate re-encode keeps every frame on its timestamp slot, and
all three readers then number its frames identically.

``check`` is a quick packet scan (no decoding) run when a video is loaded.
``build`` writes the working copy. Neither logs or returns source paths.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger(__name__)

VERSION = 1
# Readers agree on these without a copy (restoration remuxes other containers).
_CODECS = {'h264', 'hevc'}
_PIX_FMTS = {'yuv420p', 'yuvj420p'}


@dataclass
class Health:
    """Packet-level findings; ``reasons`` is empty when no copy is needed."""
    frames: int = 0                   # video packets read
    declared_frames: int = 0          # container frame count (0: none)
    expected_frames: int = 0          # OpenCV's count, which projects and the editor use
    gpu_frames: int = 0               # NVDEC's count (detection and restoration readers)
    fps: float = 0.
    gaps: int = 0                     # timestamp jumps longer than 1.5 frames
    missing: int = 0                  # frame slots inside those jumps
    overlaps: int = 0                 # repeated / overlapping timestamps
    corrupt: int = 0                  # packets the demuxer flags as corrupt
    untimed: int = 0                  # packets without timestamps
    codec: str = ''
    pix_fmt: str = ''
    unreadable: str = ''              # why the container cannot be read at all
    reasons: list = field(default_factory=list)   # damage: a copy is needed
    notes: list = field(default_factory=list)     # informational only

    @property
    def needs_copy(self):
        return bool(self.reasons) and not self.unreadable

    def summary(self):
        if self.unreadable: return f'unreadable ({self.unreadable})'
        return ', '.join(self.reasons) or 'no damage found'


def check(source) -> Health:
    """Scan video packet timestamps without decoding (I/O bound, seconds)."""
    import av
    health = Health()
    try:
        container = av.open(str(source))
    except av.error.FFmpegError as error:
        # e.g. an MP4 whose index was never written: re-encoding cannot help.
        health.unreadable = type(error).__name__
        return health
    with container:
        stream = container.streams.video[0]
        context = stream.codec_context
        health.codec, health.pix_fmt = context.name or '', context.pix_fmt or ''
        health.declared_frames = int(stream.frames or 0)
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        health.fps = float(rate) if rate else 0.
        base = stream.time_base
        step = (1/(Fraction(rate)*base)) if rate and base else None
        stamps = []
        for packet in container.demux(stream):
            if packet.size == 0 and packet.pts is None:
                continue  # flush packet
            health.frames += 1
            if getattr(packet, 'is_corrupt', False):
                health.corrupt += 1
            if packet.pts is None:
                health.untimed += 1
            else:
                stamps.append(packet.pts)
    if step and stamps:
        stamps.sort()
        for previous, current in zip(stamps, stamps[1:]):
            delta = Fraction(current-previous)/step
            if delta > 1.5:
                health.gaps += 1
                health.missing += round(delta)-1
            elif delta < .5:
                health.overlaps += 1
    reasons = health.reasons
    if health.corrupt: reasons.append(f'{health.corrupt} damaged packets')
    if health.gaps: reasons.append(f'{health.missing} missing frames in {health.gaps} places')
    if health.overlaps: reasons.append(f'{health.overlaps} overlapping timestamps')
    if health.untimed: reasons.append(f'{health.untimed} frames without timestamps')
    if health.declared_frames and abs(health.declared_frames-health.frames) > max(2, health.fps):
        reasons.append(f'frame count {health.declared_frames} declared, {health.frames} present')
    # Projects are sized by OpenCV's count (often a duration estimate). When it
    # disagrees with the frames actually present, the readers number frames
    # differently and NVDEC refuses the source; a copy fixes both.
    health.expected_frames = _opencv_frames(source)
    if health.expected_frames and abs(health.expected_frames-health.frames) > 2 and not reasons:
        reasons.append(f'{health.expected_frames} frames expected, {health.frames} present')
    # Undecodable frames can still be packets; the GPU decoder's own count then
    # differs, and it numbers frames differently from the editor.
    health.gpu_frames = _nvdec_frames(source)
    if health.gpu_frames and health.expected_frames and health.gpu_frames != health.expected_frames and not reasons:
        reasons.append(f'{health.expected_frames} frames expected, GPU decoder reports {health.gpu_frames}')
    if health.codec not in _CODECS or health.pix_fmt not in _PIX_FMTS:
        # Not damage: restoration converts these itself, and a copy would
        # lose quality (e.g. 10-bit). Detection then keeps the CPU decoder.
        health.notes.append(f'{health.codec or "unknown"} {health.pix_fmt or "unknown"} video')
    return health


def _opencv_frames(source):
    import cv2
    capture = cv2.VideoCapture(str(source))
    try:
        return max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))) if capture.isOpened() else 0
    finally:
        capture.release()


def _nvdec_frames(source):
    """NVDEC's frame count (0 without CUDA or when it cannot open the file)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder
        from kukkiri.video_io_gpu import _NVC_LOCK
        with _NVC_LOCK:
            decoder = SimpleDecoder(str(source), 0, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.NATIVE)
            try: return max(0, int(decoder.get_stream_metadata().num_frames))
            finally: del decoder
    except Exception:
        return 0


def _encoders():
    from kukkiri.video_io_gpu import NVENC_H264, X264_H264
    import torch
    return ([NVENC_H264] if torch.cuda.is_available() else [])+[X264_H264]


def build(source, destination, *, fps=None, progress=None, cancel=None) -> Path:
    """Write the constant-frame-rate copy (video + audio) atomically.

    Damaged pictures are concealed by the decoder and kept; missing time is
    filled by repeating the previous frame, so later frames keep their slots.
    ``progress(fraction)`` is called while encoding; ``cancel()`` -> True stops.
    """
    from kukkiri.tools import tool
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem+'.partial'+destination.suffix)
    health = check(source) if fps is None else None
    fps = fps or health.fps or 30.
    duration = _duration(source)
    errors = []
    for encoder in _encoders():
        command = [tool('ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                   '-fflags', '+genpts', '-err_detect', 'ignore_err', '-i', str(source),
                   '-map', '0:v:0', '-map', '0:a:0?', '-fps_mode', 'cfr', '-r', _rate(fps),
                   '-pix_fmt', 'yuv420p', *encoder, '-c:a', 'aac', '-b:a', '192k',
                   '-movflags', '+faststart', '-progress', 'pipe:1', '-nostats', str(temp)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            for line in process.stdout:
                if cancel is not None and cancel():
                    process.kill(); process.wait()
                    temp.unlink(missing_ok=True)
                    raise InterruptedError('Working copy cancelled')
                if progress is not None and duration and line.startswith('out_time_us='):
                    try: progress(min(1., int(line.split('=', 1)[1])/1e6/duration))
                    except ValueError: pass
            detail = process.stderr.read()
            code = process.wait()
        finally:
            if process.poll() is None: process.kill()
        if code == 0 and temp.exists():
            os.replace(temp, destination)
            if progress is not None: progress(1.)
            return destination
        errors.append(detail.strip().splitlines()[-1:] if detail.strip() else [f'exit {code}'])
        temp.unlink(missing_ok=True)
    raise RuntimeError(f'Could not write the working copy: {errors[-1][0] if errors[-1] else "unknown error"}')


def _rate(fps):
    rate = Fraction(fps).limit_denominator(1001)
    return f'{rate.numerator}/{rate.denominator}'


def _duration(source):
    try:
        import av
        with av.open(str(source)) as container:
            if container.duration: return container.duration/1e6
            stream = container.streams.video[0]
            return float(stream.duration*stream.time_base) if stream.duration else 0.
    except Exception:
        return 0.


def record(source, copy, health: Health) -> dict:
    """Project metadata tying a working copy to its original (no paths beyond the copy's)."""
    from kukkiri.mask_review import identity
    return {'version': VERSION, 'copy': identity(copy), 'original': identity(source), 'health': asdict(health)}


def matches(entry, source) -> bool:
    """True while the recorded copy still belongs to this unchanged original and exists."""
    from kukkiri.mask_review import identity
    try:
        copy = Path(entry['copy']['path'])
        return (entry.get('version') == VERSION and entry['original'] == identity(source)
                and copy.is_file() and entry['copy'] == identity(copy))
    except (KeyError, TypeError, OSError):
        return False


def dumps(health: Health) -> str:
    return json.dumps(asdict(health))


def copy_path(source) -> Path:
    """Beside the video's other kukkiri data (or the configured cache folder)."""
    import hashlib
    from kukkiri.render_cache import default_dir
    source = Path(source).expanduser().absolute()
    key = hashlib.sha256(os.path.normcase(str(source)).encode()).hexdigest()[:12]
    return default_dir(source)/f'working-copy-v{VERSION}-{key}.mp4'


def _record_path(copy):
    return Path(copy).with_suffix('.json')


def existing(source) -> Path | None:
    """The recorded working copy when it still matches this unchanged original."""
    copy = copy_path(source)
    try:
        entry = json.loads(_record_path(copy).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return copy if matches(entry, source) else None


def ensure(source, *, progress=None, cancel=None):
    """(path to decode, Health or None): reuse, skip, or build the working copy."""
    source = Path(source)
    copy = existing(source)
    if copy is not None:
        return copy, None
    health = check(source)
    if not health.needs_copy:
        return source, health
    copy = copy_path(source)
    build(source, copy, fps=health.fps or None, progress=progress, cancel=cancel)
    temp = _record_path(copy).with_suffix('.json.tmp')
    temp.write_text(json.dumps(record(source, copy, health)), encoding='utf-8')
    os.replace(temp, _record_path(copy))
    logger.info('Working copy made: %s', health.summary())
    return copy, health


def decode_source(original, project_path=None) -> Path:
    """The file a job decodes: a mask project keeps the file it was made on.

    Projects made on a damaged original stay on it (their frame numbers belong
    to it); new projects and projects made on the copy use the copy.
    """
    original = Path(original)
    copy = existing(original)
    if copy is None:
        return original
    bound = _project_source(project_path) if project_path else None
    if bound is not None:
        from kukkiri.mask_review import identity
        try:
            if bound == identity(original):
                return original
        except OSError:
            pass
    return copy


def _project_source(project_path):
    """Read only the project's leading ``"source"`` object (projects can be large)."""
    import re
    try:
        with open(project_path, encoding='utf-8') as handle:
            head = handle.read(65536)
    except OSError:
        return None
    match = re.search(r'"source"\s*:\s*(\{[^{}]*\})', head)
    if match:
        try: return json.loads(match.group(1))
        except ValueError: pass
    try:
        with open(project_path, encoding='utf-8') as handle:
            return json.load(handle).get('source')
    except (OSError, ValueError, AttributeError):
        return None
