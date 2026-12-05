"""Bounded CPU preparation and native YOLO mask batching.

No source frames are retained beyond the scan's current/prefetched batches.
Imports of the optional YOLO runtime stay lazy.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import os
import sys
from time import perf_counter

import cv2
import numpy as np


def enabled():
    return os.environ.get('KUKKIRI_DETECT_PIPELINE', '1') != '0'


def batched_postprocess_enabled():
    return enabled() and os.environ.get('KUKKIRI_DETECT_BATCH_POSTPROCESS', '1') != '0'


def cpu_workers(*, fast_input=False):
    value = os.environ.get('KUKKIRI_DETECT_CPU_WORKERS')
    if value is not None:
        try:
            return max(0, min(8, int(value)))
        except ValueError:
            raise ValueError('KUKKIRI_DETECT_CPU_WORKERS must be an integer from 0 to 8') from None
    logical_cores=os.cpu_count() or 2
    return 3 if fast_input and logical_cores>=8 else min(2,max(1,logical_cores//4))


class PreparedFrames(list):
    def __init__(self, frames, images=None, scene_counts=None):
        super().__init__(frames)
        self.images = images
        self.scene_counts = scene_counts
        self.ready = None  # CUDA event for GPU-prepared images (NVDEC scans).


def device_images(images, ready, device):
    """Order GPU-prepared images after their producer stream; else upload."""
    import torch
    if isinstance(images, torch.Tensor):
        current = torch.cuda.current_stream(images.device)
        if ready is not None:
            current.wait_event(ready)
        images.record_stream(current)
        return images
    return torch.from_numpy(images).to(device)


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


def cut_flags_host(counts,previous,device,threshold=.3):
    """Decide scene cuts from exact bin counts before entering the CUDA queue."""
    import torch
    values=np.stack(counts)
    prior=values[0] if previous is None else np.rint(previous.detach().cpu().numpy()*2304)
    prior_rows=np.concatenate((prior[None],values[:-1]))
    distance=np.abs(values-prior_rows).sum(axis=1,dtype=np.float64)/4608
    if np.any(np.abs(distance-threshold)<=.0001):
        # Keep the established float reduction at decision boundaries.
        cuts,last=cut_flags(counts,previous,device,threshold)
        return cuts,last.cpu()
    return (distance>threshold).tolist(),torch.from_numpy(values[-1])/2304


class ScanPreparer:
    """One finite scan owns its workers; only CPU work runs in these threads."""
    def __init__(self, detector, *, fast_input=False):
        self.detector = detector
        self.workers = cpu_workers(fast_input=fast_input)
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix='detection-prepare') if self.workers else None

    def letterbox(self):
        """The configured predictor's letterbox, or None before its first batch."""
        predictor = getattr(self.detector.model, 'predictor', None)
        model = getattr(predictor, 'model', None)
        image_size = getattr(predictor, 'imgsz', None)
        if model is None or image_size is None:
            return None
        from ultralytics.data.augment import LetterBox
        return LetterBox(image_size, auto=predictor.args.rect and (
            model.pt or (getattr(model, 'dynamic', False) and not model.imx)),stride=model.stride)

    def prepare(self, frames):
        if not frames:
            return PreparedFrames([])
        letterbox = self.letterbox() if len({frame.shape for frame in frames})==1 else None

        def one(frame):
            image = np.ascontiguousarray(letterbox(image=frame)[..., ::-1].transpose(2, 0, 1)) if letterbox else None
            return image, scene_counts(frame)

        items = list(self.pool.map(one, frames)) if self.pool else [one(frame) for frame in frames]
        images = np.stack([item[0] for item in items]) if letterbox else None
        return PreparedFrames(frames, images, [item[1] for item in items])

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)


def batch_candidates(prediction, confidence, iou, classes, agnostic, *, max_det, nc, end2end):
    """Filter one CUDA batch, then use the framework's unchanged per-frame NMS."""
    import torch
    from ultralytics.utils.nms import TorchNMS
    from ultralytics.utils.ops import xywh2xyxy

    if isinstance(prediction,(tuple,list)):
        prediction=prediction[0]
    if (not isinstance(prediction,torch.Tensor) or prediction.ndim!=3 or not prediction.is_cuda
            or end2end or prediction.shape[-1]==6 or not 0<nc<prediction.shape[1]-4):
        return None  # Unusual layouts and end-to-end detectors use upstream.

    candidates=prediction.transpose(1,2)
    score,category=candidates[...,4:4+nc].max(-1)
    keep=score>confidence
    if classes is not None:
        allowed=torch.as_tensor(classes,device=category.device)
        keep &= (category[...,None]==allowed).any(-1)
    ids=keep.nonzero()
    frame_count=prediction.shape[0]
    if not len(ids):
        width=6+prediction.shape[1]-4-nc
        return [torch.zeros((0,width),device=prediction.device)]*frame_count
    frame,index=ids.unbind(1)
    boxes=xywh2xyxy(candidates[frame,index,:4])
    rows=torch.cat((boxes,score[frame,index,None],category[frame,index,None].float(),
                    candidates[frame,index,4+nc:]),dim=1)
    nms=sys.modules['torchvision'].ops.nms if 'torchvision' in sys.modules else TorchNMS.nms
    if os.environ.get('KUKKIRI_DETECT_HOST_NMS','1')!='0':
        return _host_nms(rows,frame,frame_count,nms,iou,agnostic,max_det)
    counts=np.bincount(frame.cpu().numpy(),minlength=frame_count).tolist()
    output=[]
    for candidates in rows.split(counts):
        if len(candidates)>30000:
            candidates=candidates[candidates[:,4].argsort(descending=True)[:30000]]
        if len(candidates):
            offsets=candidates[:,5:6]*(0 if agnostic else 7680)
            selected=nms(candidates[:,:4]+offsets,candidates[:,4],iou)[:max_det]
            candidates=candidates[selected]
        output.append(candidates)
    return output


def _host_nms(rows, frame, frame_count, nms, iou, agnostic, max_det):
    """One download of box/score/class rows, the same NMS on the host, one gather.

    CUDA NMS copies its suppression mask to the host for every frame; with the
    next batch's decode work on the GPU, those per-frame waits dominated the
    scan thread. Selection order matches the per-frame device path.
    """
    import torch
    head=torch.cat((rows[:,:6],frame[:,None].to(rows.dtype)),1).cpu()
    frames=head[:,6].numpy().astype(np.int64)
    counts=np.bincount(frames,minlength=frame_count).tolist()
    keep,kept_counts,start=[],[],0
    for count in counts:
        selected=torch.arange(start,start+count)
        if count:
            candidates=head[start:start+count]
            if count>30000:
                order=candidates[:,4].argsort(descending=True)[:30000]
                candidates,selected=candidates[order],selected[order]
            offsets=candidates[:,5:6]*(0 if agnostic else 7680)
            selected=selected[nms(candidates[:,:4]+offsets,candidates[:,4],iou)[:max_det]]
        keep.append(selected); kept_counts.append(len(selected)); start+=count
    index=torch.cat(keep).to(rows.device,non_blocking=True)
    return list(rows[index].split(kept_counts))


def native_results(predictor, predictions, image, originals, protos, *, defer_empty=False):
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
    present = [pred for pred in predictions if len(pred)]
    if len(present) > 1:
        # Elementwise in place: one launch sequence instead of one per frame.
        scaled = ops.scale_boxes(image.shape[2:], torch.cat([pred[:, :4] for pred in present]), shape)
        for pred, part in zip(present, scaled.split([len(pred) for pred in present])):
            pred[:, :4] = part
    elif present:
        present[0][:, :4] = ops.scale_boxes(image.shape[2:], present[0][:, :4], shape)
    for pred, proto in zip(predictions, protos):
        counts.append(len(pred))
        if len(pred):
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
        if not defer_empty:
            valid.extend((masks.amax((-2, -1)) > 0).cpu().tolist())
        parts.append(masks)
    # Splits keep the large uint8 output in separate bounded allocations.
    masks = torch.cat(parts) if len(parts) > 1 else parts[0]
    offset, result = 0, []
    for pred, original, path, count in zip(predictions, originals, predictor.batch[0], counts):
        selected = masks[offset:offset+count] if count else None
        keep = valid[offset:offset+count]
        if not defer_empty and count and not all(keep):
            keep_tensor = torch.tensor(keep, dtype=torch.bool, device=pred.device)
            pred, selected = pred[keep_tensor], selected[keep_tensor]
        result.append(Results(original, path=path, names=predictor.model.names, boxes=pred[:, :6], masks=selected))
        offset += count
    return result


def join_masks(tensors):
    """Read neighboring native mask slices without building a second GPU copy."""
    import torch
    first=tensors[0]
    if len(tensors)==1:
        return first
    if first.is_contiguous():
        storage=first.untyped_storage().data_ptr()
        offset=first.storage_offset()
        for tensor in tensors:
            if (not tensor.is_contiguous() or tensor.device!=first.device or tensor.dtype!=first.dtype
                    or tensor.shape[1:]!=first.shape[1:] or tensor.storage_offset()!=offset
                    or tensor.untyped_storage().data_ptr()!=storage):
                break
            offset+=tensor.numel()
        else:
            count=sum(len(tensor) for tensor in tensors)
            return first.as_strided((count,*first.shape[1:]),first.stride())
    return torch.cat(tensors)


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
        tensors=[prediction.masks.data for prediction,_ in group]
        combined=join_masks(tensors) if batched_postprocess_enabled() else torch.cat(tensors)
        masks=combined.detach().cpu().numpy()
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


class CudaGraphForward:
    """Replay one fixed input shape on the scan's submitting stream."""

    def __init__(self, forward, image):
        import torch
        self.stream = torch.cuda.current_stream(image.device)
        capture_stream = torch.cuda.Stream(device=image.device)
        self.input = image.clone()
        capture_stream.wait_stream(self.stream)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                forward(self.input)
        capture_stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        # NVDEC preparation keeps issuing CUDA work from its own thread;
        # global capture mode would invalidate the graph on those calls.
        with torch.cuda.graph(self.graph, stream=capture_stream, capture_error_mode='thread_local'):
            self.output = forward(self.input)

    def matches(self, image):
        return (image.shape == self.input.shape and image.dtype == self.input.dtype
                and image.device == self.input.device and image.stride() == self.input.stride())

    def replay(self, image):
        self.input.copy_(image)
        self.graph.replay()
        return self.output

    def close(self):
        self.stream.synchronize()


class AsyncYoloScan:
    """Keep one completed GPU batch available to the ordered CPU consumer."""

    def __init__(self, detector, *, graph_enabled=False):
        import torch
        from kukkiri import box_mask
        self.detector = detector
        # The scan clears this for the merging tracker, whose whole-mask
        # unions and overlaps would only densify box-local masks again.
        self.box_local = box_mask.enabled()
        self.stream = torch.cuda.Stream(device=detector.device)
        self.warmed = False
        self.fallback = False
        self.graph_enabled = graph_enabled
        self.graph = None
        self.graph_replays = 0
        self.graph_capture_s = 0.

    def close(self):
        self.stream.synchronize()
        self._close_graph()

    def _close_graph(self):
        if self.graph is not None:
            self.graph.close()
            self.graph = None

    def _forward(self, predictor, image, batch_size):
        if self.graph_enabled and len(image) == batch_size:
            self.graph_enabled = False  # Attempt capture once per scan.
            started = perf_counter()
            try:
                self.graph = CudaGraphForward(predictor.inference, image)
            except RuntimeError as error:
                logging.getLogger(__name__).info('Using eager detection after CUDA Graph capture failed: %s', error)
            finally:
                self.graph_capture_s = perf_counter()-started
        if self.graph is not None and self.graph.matches(image):
            output = self.graph.replay(image)
            self.graph_replays += 1
            return output
        return predictor.inference(image)

    def submit(self, frames, batch_size):
        import torch
        detector = self.detector
        images = getattr(frames, 'images', None)
        predictor = getattr(detector.model, 'predictor', None)
        if (not self.warmed or self.fallback or images is None or predictor is None
                or not getattr(predictor.model, 'pt', False) or len(frames)>min(batch_size,detector.batch_capacity)):
            output = detector.detect_frames(frames,batch_size=batch_size)
            self.warmed = True
            return lambda:output

        # The first ordinary prediction configures and warms the same backend.
        # Invoke its existing operations here without whole-device profiling
        # synchronization between those operations.
        originals = list(frames)
        previous_batch = predictor.batch
        predictor.batch = ([f'image{i}.jpg' for i in range(len(originals))],originals,None)
        try:
            with torch.inference_mode(), torch.cuda.device(detector.device):
                image = device_images(images, getattr(frames, 'ready', None), detector.device)
                image = (image.half() if predictor.model.fp16 else image.float())/255
                # The fixed graph is used only for the model forward. Masks
                # and boxes are built on this same stream before any replay.
                predictions = predictor.postprocess(self._forward(predictor,image,batch_size),image,originals)
                ticket = self._queue_download(predictions)
        except torch.OutOfMemoryError:
            # Finish earlier in-flight copies, then retry this same source
            # batch through the original size-reducing OOM path.
            self.fallback = True
            image=predictions=None
        finally:
            predictor.batch = previous_batch
        if self.fallback:
            self.stream.synchronize()
            self._close_graph()
            output = detector.detect_frames(frames,batch_size=batch_size)
            return lambda:output

        box_local = self.box_local

        def finish():
            downloaded = ticket() if ticket else {}
            return detector.adapt_predictions(originals,predictions,downloaded,box_local=box_local)

        return finish

    def _queue_download(self, predictions):
        import torch
        nonempty = [p for p in predictions if p.masks is not None]
        if not nonempty:
            return None

        metadata = torch.cat([p.boxes.data[:, :6] for p in nonempty])
        groups = []
        group = []
        size = 0
        for p in nonempty:
            mask = p.masks.data
            nbytes = mask.numel()*mask.element_size()
            if group and (size+nbytes>64*2**20 or mask.shape[1:]!=group[0].masks.data.shape[1:]):
                groups.append(group)
                group, size = [], 0
            group.append(p)
            size += nbytes
        if group:
            groups.append(group)
        tensors = [metadata]+[join_masks([p.masks.data for p in group]) for group in groups]

        self.stream.wait_stream(torch.cuda.current_stream(self.detector.device))
        with torch.cuda.stream(self.stream):
            buffers=[]
            for tensor in tensors:
                buffer=torch.empty_like(tensor,device='cpu',pin_memory=True)
                buffer.copy_(tensor,non_blocking=True)
                tensor.record_stream(self.stream)
                buffers.append(buffer)
            ready=self.stream.record_event()

        def receive():
            ready.synchronize()
            rows=buffers[0].numpy()
            downloaded={}
            row=0
            for group,buffer in zip(groups,buffers[1:],strict=True):
                masks=buffer.numpy()
                offset=0
                for p in group:
                    count=len(p.boxes)
                    downloaded[id(p)]=rows[row:row+count],masks[offset:offset+count]
                    row+=count
                    offset+=count
            return downloaded

        return receive
