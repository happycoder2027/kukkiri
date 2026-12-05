"""NVDEC decoding and CUDA input preparation for detection scans (Lada v4, RF-DETR TensorRT).

The CPU path decodes with libav, converts every frame to BGR, letterboxes it
and computes scene-cut bins on 3-4 cores. Here NVDEC writes NV12 surfaces into
GPU memory; one CUDA stream converts them with the same BT.601/709 matrix that
libswscale selects, computes the exact integer scene bins, and letterboxes
into the model's input batch. Only the 512-bin histograms reach the CPU.

Pixels agree with libswscale within a few levels (fixed-point rounding and
chroma siting), so detections can differ slightly from the CPU decoder. NVDEC
conceals bitstream errors instead of reporting them, so set
``KUKKIRI_DETECT_NVDEC=0`` to keep strict libav decoding.
"""
from __future__ import annotations

import logging
import re
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from kukkiri.detection_pipeline import PreparedFrames
from kukkiri.detection_scan import DecodeFailure

logger = logging.getLogger(__name__)

# libswscale's coefficients chosen by PyAV's default (frame colorspace).
_MATRICES = {1: (0.2126, 0.0722), 2: (0.299, 0.114), 5: (0.299, 0.114), 6: (0.299, 0.114)}
_CODECS = ('h264', 'hevc', 'av1', 'vp9')


def enabled():
    from kukkiri.detection_pipeline import enabled as pipeline
    return pipeline() and os.environ.get('KUKKIRI_DETECT_NVDEC', '1') != '0'


class _CAI:
    def __init__(self, interface):
        self.__cuda_array_interface__ = interface


def _plane(plane, device):
    import torch
    return torch.as_tensor(_CAI(plane.__cuda_array_interface__), device=device)


def source_matrix(source, project):
    """Return (kr, kb) when NVDEC can stand in for the strict CPU decoder."""
    import av
    from kukkiri.video_io_gpu import _field_coded
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        context = stream.codec_context
        if context.name not in _CODECS:
            return None, f'codec-{context.name}'
        if context.pix_fmt != 'yuv420p':
            return None, f'pixfmt-{context.pix_fmt}'
        frame = next(container.decode(stream))
        colorspace = int(getattr(frame, 'colorspace', 2) or 2)
        if colorspace not in _MATRICES:
            return None, f'colorspace-{colorspace}'
        if (frame.height, frame.width) != (project['height'], project['width']):
            return None, 'frame-size'
    if _field_coded(source):
        return None, 'field-coded'
    return _MATRICES[colorspace], None


class NvdecCapture:
    """Ordered NVDEC frames for one scan interval; mirrors FFmpegCapture."""

    def __init__(self, source, project, first, stop, *, device='cuda', matrix=(0.299, 0.114)):
        import torch
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder
        self.project, self.first, self.stop, self.frame = project, first, stop, first
        self.device = torch.device(device)
        self.matrix = matrix
        self.stream = torch.cuda.Stream(device=self.device)
        self.decoder = SimpleDecoder(str(source), self.device.index or 0, 0, self.stream.cuda_stream, True,
                                     0, 0, 0, 4, nvc.OutputColorType.NATIVE)
        meta = self.decoder.get_stream_metadata()
        if (int(meta.num_frames), int(meta.height), int(meta.width)) != (project['frames'], project['height'], project['width']):
            raise ValueError('NVDEC stream metadata differs from the inspected source')
        self.started = False
        self.decode_s = self.convert_s = 0.

    def set(self, prop, value):
        if self.started: raise RuntimeError('Cannot seek an active detection decoder')
        self.first = self.frame = int(value)

    def read(self, count):
        """Decode up to ``count`` frames; returns NV12 plane tensors (views)."""
        count = min(count, self.stop-self.frame)
        if count <= 0:
            return []
        started = perf_counter()
        try:
            if not self.started:
                self.started = True
                if self.frame:
                    self.decoder.seek_to_index(self.frame)
            frames = self.decoder.get_batch_frames(count)
        except Exception as error:
            raise DecodeFailure(f'Video decoder failed at source frame {self.frame}; completed batches are retained.\n{error}') from error
        finally:
            self.decode_s += perf_counter()-started
        h, w = self.project['height'], self.project['width']
        planes = []
        for frame in frames:
            y, uv = (_plane(p, self.device) for p in frame.cuda())
            if y.shape[:2] != (h, w) or uv.shape[:2] != ((h+1)//2, (w+1)//2):
                raise DecodeFailure(f'Decoded frame dimensions changed at source frame {self.frame}')
            planes.append((y[..., 0], uv))
        self.frame += len(planes)
        return planes

    def timing(self):
        return dict(decoder_backend='nvdec', nvdec_decode_s=self.decode_s, nvdec_convert_s=self.convert_s)

    def release(self):
        decoder, self.decoder = getattr(self, 'decoder', None), None
        if decoder is not None:
            try: self.stream.synchronize()
            finally: del decoder


def _bins(size, parts, device):
    import torch
    index = torch.arange(parts, device=device)
    return index*size//parts, ((index+1)*size+parts-1)//parts


class GpuPreparer:
    """NV12 -> BGR (exact scene bins) and RGB letterboxed model input."""

    def __init__(self, capture, letterbox, model_input=None):
        import torch
        self.capture, self.device = capture, capture.device
        # model_input(bgr uint8 (k,3,H,W)) -> the detector's own input batch
        # (RF-DETR); otherwise Lada's letterbox geometry below.
        self.model_input = model_input
        h, w = capture.project['height'], capture.project['width']
        self.hw = (h, w)
        self.geometry = None
        if letterbox is not None:
            probe = letterbox(image=np.full((h, w, 3), 255, np.uint8))
            rows = np.flatnonzero((probe != 114).any((1, 2)))
            cols = np.flatnonzero((probe != 114).any((0, 2)))
            self.geometry = (probe.shape[0], probe.shape[1], int(rows[0]), int(cols[0]),
                             int(rows[-1]-rows[0]+1), int(cols[-1]-cols[0]+1))
        y0, y1 = _bins(h, 36, self.device)
        x0, x1 = _bins(w, 64, self.device)
        self.y0, self.y1, self.x0, self.x1 = y0, y1, x0, x1
        self.area32 = ((y1-y0)[:, None]*(x1-x0)[None, :]*32).to(torch.int64)[None]
        kr, kb = capture.matrix
        kg = 1-kr-kb
        self.coef = (2*(1-kr), 2*(1-kb), 2*kb*(1-kb)/kg, 2*kr*(1-kr)/kg)

    def _bgr(self, y, uv):
        """(k,H,W) luma + (k,H/2,W/2,2) chroma -> (k,3,H,W) uint8 BGR."""
        import torch
        h, w = self.hw
        luma = (y.float()-16)*(255/219)
        chroma = (uv.float()-128)*(255/224)
        u, v = chroma[..., 0], chroma[..., 1]
        rv, bu, gu, gv = self.coef
        # Chroma terms at chroma resolution, then nearest 2x2 replication:
        # the same values as upsampling u and v first.
        terms = torch.stack((bu*u, -gu*u-gv*v, rv*v), 1)
        terms = terms.repeat_interleave(2, 2).repeat_interleave(2, 3)[:, :, :h, :w]
        return terms.add_(luma[:, None]).round_().clamp_(0, 255).to(torch.uint8)

    def _histogram(self, bgr):
        """Exact integer 36x64 cell means -> 512 bins, as ``scene_counts``."""
        import torch
        k, _, h, w = bgr.shape
        if h % 36 == 0 and w % 64 == 0:
            cells = bgr.view(k, 3, 36, h//36, 64, w//64).sum((3, 5), dtype=torch.int64)
        else:
            rows = torch.nn.functional.pad(bgr.to(torch.int32).cumsum(2), (0, 0, 1, 0))
            band = (rows[:, :, self.y1, :]-rows[:, :, self.y0, :]).to(torch.int64)
            cols = torch.nn.functional.pad(band.cumsum(3), (1, 0))
            cells = cols[:, :, :, self.x1]-cols[:, :, :, self.x0]
        q = torch.div(cells, self.area32, rounding_mode='floor').clamp_(0, 7)
        index = q[:, 0]*64+q[:, 1]*8+q[:, 2]+torch.arange(k, device=bgr.device)[:, None, None]*512
        return torch.bincount(index.flatten(), minlength=k*512).view(k, 512)

    def prepare(self, planes):
        import torch
        started = perf_counter()
        count = len(planes)
        stream = self.capture.stream
        h, w = self.hw
        chunk = max(1, min(count, (384*2**20)//(h*w*3*4)))  # Bounded float scratch.
        with torch.cuda.stream(stream), torch.inference_mode():
            histograms = torch.empty((count, 512), dtype=torch.int64, device=self.device)
            images = None
            parts = []
            if self.model_input is not None:
                pass
            elif self.geometry is not None:
                ph, pw, top, left, nh, nw = self.geometry
                images = torch.full((count, 3, ph, pw), 114, dtype=torch.uint8, device=self.device)
            else:
                cpu_frames = torch.empty((count, h, w, 3), dtype=torch.uint8, device=self.device)
            for first in range(0, count, chunk):
                part = planes[first:first+chunk]
                bgr = self._bgr(torch.stack([y for y, _ in part]), torch.stack([uv for _, uv in part]))
                histograms[first:first+len(part)] = self._histogram(bgr)
                if self.model_input is not None:
                    parts.append(self.model_input(bgr))
                elif images is not None:
                    rgb = bgr.flip(1).float()
                    resized = rgb if (nh, nw) == self.hw else torch.nn.functional.interpolate(
                        rgb, size=(nh, nw), mode='bilinear', align_corners=False, antialias=False)
                    images[first:first+len(part), :, top:top+nh, left:left+nw] = resized.round_().clamp_(0, 255).to(torch.uint8)
                else:
                    cpu_frames[first:first+len(part)] = bgr.permute(0, 2, 3, 1)
            if parts:
                images = torch.cat(parts)
            counts = histograms.float().cpu().numpy()  # Synchronizes: surfaces are free.
            ready = torch.cuda.Event()
            ready.record(stream)
        if images is None:
            # The model is not configured yet: hand the first batch to the
            # ordinary CPU letterbox through real BGR frames.
            frames = list(cpu_frames.cpu().numpy())
        else:
            frames = [np.broadcast_to(np.zeros((1, 1, 1), np.uint8), (h, w, 3)) for _ in range(count)]
        prepared = PreparedFrames(frames, images, list(counts))
        prepared.ready = ready
        self.capture.convert_s += perf_counter()-started
        return prepared


class NvdecBatches:
    """Bounded ordered NVDEC batches; same interface as DecodedBatches."""

    def __init__(self, cap, first, stop, batch_size, *, letterbox_factory, model_input=None):
        self.cap = cap; self.frame = first; self.stop = stop; self.batch_size = batch_size
        self.letterbox_factory = letterbox_factory
        self.model_input = model_input
        self.prefetch = True
        self.decode_s = self.wait_s = self.prepare_s = 0.
        self.eof = False; self.pool = None; self.future = None; self.preparer = None

    def _next(self):
        started = perf_counter()
        if self.preparer is None or (self.preparer.geometry is None and self.model_input is None):
            self.preparer = GpuPreparer(self.cap, None if self.model_input is not None else self.letterbox_factory(),
                                        self.model_input)
        want = min(self.batch_size, self.stop-self.frame)
        planes = self.cap.read(want) if want > 0 and not self.eof else []
        if len(planes) < want:
            self.eof = True
        if not planes:
            return PreparedFrames([])
        self.frame += len(planes)
        prepared = self.preparer.prepare(planes)
        self.prepare_s += perf_counter()-started
        return prepared

    def start(self):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='detection-nvdec')
        self.future = self.pool.submit(self._next)
        return self

    __enter__ = start

    def __iter__(self): return self

    def __next__(self):
        started = perf_counter()
        if self.future is None:
            raise StopIteration
        batch, self.future = self.future.result(), None
        if batch:
            self.future = self.pool.submit(self._next)
        self.wait_s += perf_counter()-started
        if not batch:
            raise StopIteration
        return batch

    def close(self):
        try:
            if self.future is not None: self.future.cancel()
            if self.pool is not None: self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.decode_s = self.cap.decode_s
            self.cap.release()

    def __exit__(self, *args): self.close()


def _code(text):
    return re.sub(r'[^A-Za-z0-9_-]+', '-', str(text))[:40]


def open_scan(source, project, first, stop, detector, skipped=None):
    """Return an NvdecCapture, or None to use the CPU decoder.

    ``skipped`` (a list) receives a short reason code without paths, kept in
    the scan timings so fallbacks are visible in diagnostics.
    """
    skipped = [] if skipped is None else skipped
    if not enabled():
        skipped.append('disabled'); return None
    backend = getattr(detector, 'backend', 'rfdetr')
    if backend == 'rfdetr':
        # RF-DETR prepares GPU frames itself only with its TensorRT engine.
        if not getattr(detector, 'trt', False) or os.environ.get('KUKKIRI_DETECT_RFDETR_PREPARE', '1') == '0':
            skipped.append('backend'); return None
        device = 'cuda'
    elif backend in ('lada-v4-fast', 'lada-v4-accurate'):
        device = str(getattr(detector, 'device', ''))
    else:
        skipped.append('backend'); return None
    if not device.startswith('cuda'):
        skipped.append('device'); return None
    try:
        matrix, reason = source_matrix(source, project)
        if matrix is None:
            skipped.append(_code(reason))
            logger.info('Using CPU detection decoding: %s is not handled by NVDEC', reason)
            return None
        return NvdecCapture(source, project, first, stop, device=device, matrix=matrix)
    except Exception as error:  # Missing runtime, unsupported GPU/codec: keep the CPU path.
        skipped.append('setup-' + _code(type(error).__name__))
        logger.info('Using CPU detection decoding after NVDEC setup failed: %s', error)
        return None
