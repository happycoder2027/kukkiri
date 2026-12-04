"""Magnify small primary-model targets inside the existing fixed input canvas."""
from __future__ import annotations

import cv2
import numpy as np

from kukkiri import geometry


def layout(track,span,hw,size):
    original=geometry.clip_canvas_layout(track,span,hw,size)
    if getattr(track,'fisheye',None) or getattr(track,'bounds',None): return original
    # Leave normal/large clips unchanged. The original temporal lookback still
    # sets crop extent/center, preventing a noisy tiny box from changing zoom.
    boxes=[track.boxes[fi] for fi in span]
    if max(max(b[2]-b[0],b[3]-b[1]) for b in boxes)>=size/2: return original
    h,w=hw; rects=[]
    for fi,old in zip(span,original.rects):
        history=[track.boxes[j] for j in range(max(track.start,fi-geometry.LOOKBACK),fi+1) if j in track.boxes]
        big=max(max(b[2]-b[0],b[3]-b[1]) for b in history)
        margin=geometry.MARGIN_BLOCKS*geometry.mosaic_block(h)
        # Unassigned detections expand/feather outside their raw mask. Keep
        # that complete rim inside the crop. Named objects have exact ownership
        # clipping, so they can safely use the tighter context.
        if track.object_id: margin=min(margin,max(8.,big*.75))
        margin+=track.mask_padding
        side=max(size/4,big+2*margin)  # At most 4x enlargement; retain context.
        side=min(round(side),max(old[2]-old[0],old[3]-old[1]))
        sx,sy=min(side,w),min(side,h)
        near=history[-geometry.SMOOTH:]
        cx=sum((b[0]+b[2])/2 for b in near)/len(near)
        cy=sum((b[1]+b[3])/2 for b in near)/len(near)
        x0=min(max(round(cx-sx/2),0),w-sx)
        y0=min(max(round(cy-sy/2),0),h-sy)
        current=track.boxes[fi]; padding=track.mask_padding
        x0=min(max(x0,max(0,current[2]+padding-sx)),min(w-sx,max(0,current[0]-padding)))
        y0=min(max(y0,max(0,current[3]+padding-sy)),min(h-sy,max(0,current[1]-padding)))
        rects.append((x0,y0,x0+sx,y0+sy))
    scale=size/max(max(r[2]-r[0],r[3]-r[1]) for r in rects)
    sizes,pads=zip(*(geometry._fit(rect,scale,size) for rect in rects))
    return geometry.ClipCanvas(list(span),rects,(scale,scale),list(sizes),list(pads),None)


def build(track,span,frames,size):
    import torch
    hw=getattr(frames,'hw',None) or frames[span[0]].shape[:2]
    cc=layout(track,span,hw,size)
    if getattr(frames,'device',None) is not None or isinstance(frames[span[0]],torch.Tensor):
        return geometry._canvas_gpu(span,frames,size,cc.rects,cc.scale_hw[0],getattr(track,'fisheye',None))
    crops=[]
    for fi,rect,(h,w),(top,left) in zip(span,cc.rects,cc.sizes,cc.pads):
        x0,y0,x1,y1=rect
        crop=cv2.resize(frames[fi][y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_CUBIC if cc.scale_hw[0]>=1 else cv2.INTER_AREA)
        crops.append(cv2.copyMakeBorder(crop,top,size-h-top,left,size-w-left,cv2.BORDER_REPLICATE))
    cc.crops=np.stack(crops)
    return cc
