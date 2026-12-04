"""Bounded CPU preparation and native YOLO mask batching.

No source frames are retained beyond the scan's current/prefetched batches.
Imports of the optional YOLO runtime stay lazy.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np


def enabled():
    return os.environ.get('KUKKIRI_DETECT_PIPELINE', '1') != '0'


def cpu_workers():
    value = os.environ.get('KUKKIRI_DETECT_CPU_WORKERS')
    if value is not None:
        try:
            return max(0, min(8, int(value)))
        except ValueError:
            raise ValueError('KUKKIRI_DETECT_CPU_WORKERS must be an integer from 0 to 8') from None
    return min(2, max(1, (os.cpu_count() or 2)//4))


class PreparedFrames(list):
    def __init__(self, frames, images=None, scene_counts=None):
        super().__init__(frames)
        self.images = images
        self.scene_counts = scene_counts


def scene_counts(frame):
    """Exact adaptive-area integer sums, avoiding a full-resolution GPU upload.

    Pixel values and window sums are integral. Quantize the average directly,
    before conversion to float, so a rounded uint8 resize cannot shift bins.
    """
    h, w = frame.shape[:2]
    y0 = np.arange(36)*h//36
    y1 = ((np.arange(36)+1)*h+35)//36
    x0 = np.arange(64)*w//64
    x1 = ((np.arange(64)+1)*w+63)//64
    if h>=36 and w>=64:
        # Only 36 rows of vertical sums are needed. A full HD integral image
        # creates ~25 MB of intermediate data per frame and saturates memory
        # bandwidth with multiple workers. Separable sums retain exact bins.
        exact32=int((y1-y0).max())*int((x1-x0).max())*255<=2**24
        dtype,depth=(np.float32,cv2.CV_32F) if exact32 else (np.float64,cv2.CV_64F)
        vertical=np.empty((36,w,3),dtype)
        for row,(first,stop) in enumerate(zip(y0,y1)):
            cv2.reduce(frame[first:stop],0,cv2.REDUCE_SUM,dtype=depth,dst=vertical[row:row+1])
        if w%64==0:
            total=cv2.reduce(vertical.reshape(36*64,w//64,3),1,cv2.REDUCE_SUM,dtype=depth).reshape(36,64,3)
        else:
            total=np.add.reduceat(vertical,x0,axis=1,dtype=dtype)
            overlap=x1[:-1]>x0[1:]
            total[:,np.flatnonzero(overlap)]+=vertical[:,x0[1:][overlap]]
    else:
        integral=cv2.integral(frame,sdepth=cv2.CV_64F)
        total=(integral[y1[:,None],x1]-integral[y0[:,None],x1]
               -integral[y1[:,None],x0]+integral[y0[:,None],x0])
    area = (y1-y0)[:, None]*(x1-x0)
    q = (total//(area[..., None]*32)).astype(np.int64).clip(0, 7)
    indices = q[..., 0]*64+q[..., 1]*8+q[..., 2]
    return np.bincount(indices.ravel(), minlength=512).astype(np.float32)


def cut_flags(counts, previous, device, threshold=.3):
    import torch
    histogram = torch.from_numpy(np.stack(counts)).to(device)/2304
    prevs = torch.cat([histogram[:1] if previous is None else previous.to(device)[None], histogram[:-1]])
    distance = .5*(histogram-prevs).abs().sum(1)
    return (distance > threshold).tolist(), histogram[-1]


class ScanPreparer:
    """One finite scan owns its workers; only CPU work runs in these threads."""
    def __init__(self, detector):
        self.detector = detector
        self.workers = cpu_workers()
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix='detection-prepare') if self.workers else None

    def prepare(self, frames):
        if not frames:
            return PreparedFrames([])
        predictor = getattr(self.detector.model, 'predictor', None)
        letterbox = None
        if predictor is not None and len({frame.shape for frame in frames})==1:
            from ultralytics.data.augment import LetterBox
            same = len({frame.shape for frame in frames}) == 1
            letterbox = LetterBox(predictor.imgsz, auto=same and predictor.args.rect and (
                predictor.model.pt or (getattr(predictor.model, 'dynamic', False) and not predictor.model.imx)),
                stride=predictor.model.stride)

        def one(frame):
            image = np.ascontiguousarray(letterbox(image=frame)[..., ::-1].transpose(2, 0, 1)) if letterbox else None
            return image, scene_counts(frame)

        items = list(self.pool.map(one, frames)) if self.pool else [one(frame) for frame in frames]
        images = np.stack([item[0] for item in items]) if letterbox else None
        return PreparedFrames(frames, images, [item[1] for item in items])

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)


def native_results(predictor, predictions, image, originals, protos):
    """Group exact native interpolation/crop work, bounded to ~128 MB scratch.

    Mixed-size inputs use the framework path. Coefficients × prototypes retain
    their original per-image operation, avoiding a different batched GEMM kernel.
    """
    import torch
    from ultralytics.engine.results import Results
    from ultralytics.utils import ops
    shape = originals[0].shape[:2]
    if any(original.shape[:2] != shape for original in originals):
        return predictor.construct_results(predictions, image, originals, protos=protos)
    capacity = max(1, (128*2**20)//(shape[0]*shape[1]*16))
    counts, lows, boxes = [], [], []
    for pred, proto in zip(predictions, protos):
        counts.append(len(pred))
        if len(pred):
            pred[:, :4] = ops.scale_boxes(image.shape[2:], pred[:, :4], shape)
            c, mh, mw = proto.shape
            lows.append((pred[:, 6:] @ proto.float().view(c, -1)).view(-1, mh, mw))
            boxes.append(pred[:, :4])
    if not lows:
        return predictor.construct_results(predictions, image, originals, protos=protos)
    low = torch.cat(lows)
    bounds = torch.cat(boxes)
    parts, valid = [], []
    for first in range(0, len(low), capacity):
        masks = ops.scale_masks(low[first:first+capacity][None], shape)[0]
        masks = ops.crop_mask(masks, bounds[first:first+capacity]).gt_(0.).byte()
        valid.extend((masks.amax((-2, -1)) > 0).cpu().tolist())
        parts.append(masks)
    # Splits keep the large uint8 output in separate bounded allocations.
    masks = torch.cat(parts) if len(parts) > 1 else parts[0]
    offset, result = 0, []
    for pred, original, path, count in zip(predictions, originals, predictor.batch[0], counts):
        selected = masks[offset:offset+count] if count else None
        keep = valid[offset:offset+count]
        if count and not all(keep):
            keep_tensor = torch.tensor(keep, dtype=torch.bool, device=pred.device)
            pred, selected = pred[keep_tensor], selected[keep_tensor]
        result.append(Results(original, path=path, names=predictor.model.names, boxes=pred[:, :6], masks=selected))
        offset += count
    return result


def download(predictions):
    """Batch small box metadata; group same-size uint8 masks within 64 MiB."""
    import torch
    nonempty = [prediction for prediction in predictions if prediction.masks is not None]
    if not nonempty:
        return {}
    metadata = torch.cat([prediction.boxes.data[:, :6] for prediction in nonempty]).detach().cpu().numpy()
    result, offset, group, size = {}, 0, [], 0

    def flush():
        if not group:
            return
        masks = torch.cat([prediction.masks.data for prediction, _ in group]).detach().cpu().numpy()
        cursor = 0
        for prediction, rows in group:
            count = len(prediction.boxes)
            result[id(prediction)] = rows, masks[cursor:cursor+count]
            cursor += count

    for prediction in nonempty:
        count = len(prediction.boxes)
        masks = prediction.masks.data
        nbytes = masks.numel()*masks.element_size()
        if group and (size+nbytes > 64*2**20 or masks.shape[1:] != group[0][0].masks.data.shape[1:]):
            flush(); group, size = [], 0
        rows = metadata[offset:offset+count]
        offset += count
        if nbytes > 64*2**20:
            result[id(prediction)] = rows, masks.detach().cpu().numpy()
        else:
            group.append((prediction, rows)); size += nbytes
    flush()
    return result
