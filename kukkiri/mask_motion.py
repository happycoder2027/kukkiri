"""Position/size animation for reviewed masks; no media or model access."""
from __future__ import annotations

import bisect
from collections import OrderedDict
import math
import threading

import cv2
import numpy as np


_FIELDS=OrderedDict()
_FIELD_BYTES=32*2**20
_FIELD_LOCK=threading.RLock()


def object_parts(parts,frame):
    """Animated masks replace older fragments of their own object in the keyed span.

    Keep hidden animated parts here: visibility is applied by the caller after
    ownership, so an occluded object cannot reveal an old unanimated fragment.
    """
    animated=[part for part in parts if active(part,frame)]
    return animated or parts


def _distance(packed,shape):
    """Bounded cache of normalized endpoint fields; no per-frame model work."""
    from kukkiri import mask_review as masks
    key=(*packed['shape'],packed['data'],*shape)
    with _FIELD_LOCK:
        cached=_FIELDS.pop(key,None)
        if cached is not None:
            _FIELDS[key]=cached
            return cached
    mask=cv2.resize(masks.unpack_mask(packed).astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST)
    padded=np.pad(mask,1)
    field=(cv2.distanceTransform(padded,cv2.DIST_L2,5)-cv2.distanceTransform(1-padded,cv2.DIST_L2,5))[1:-1,1:-1].copy()
    field.setflags(write=False)
    if field.nbytes<=_FIELD_BYTES:
        with _FIELD_LOCK:
            _FIELDS.pop(key,None)
            while _FIELDS and (len(_FIELDS)>=16 or sum(v.nbytes for v in _FIELDS.values())+field.nbytes>_FIELD_BYTES):
                _FIELDS.popitem(last=False)
            _FIELDS[key]=field
    return field


def _silhouette(region,frame,shape,a,b):
    """Interpolate silhouettes in object-local coordinates, not source position."""
    from kukkiri import mask_review as masks
    ka,kb=region['motion_keys'][str(a)],region['motion_keys'][str(b)]
    if a==b or frame<=a or ka['mask']==kb['mask']:
        return cv2.resize(masks.unpack_mask(ka['mask']).astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
    if frame>=b:
        return cv2.resize(masks.unpack_mask(kb['mask']).astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
    normalized=tuple(max(x,y) for x,y in zip(ka['mask']['shape'],kb['mask']['shape']))
    t=(frame-a)/(b-a)
    field=_distance(ka['mask'],normalized)*(1-t)+_distance(kb['mask'],normalized)*t
    blended=field>=0
    if not blended.any():
        # Thin/disjoint endpoint shapes can have no zero-level crossing. Keep
        # the closest endpoint rather than making a visible object disappear.
        packed=ka['mask'] if t<.5 else kb['mask']
        blended=masks.unpack_mask(packed)
    return cv2.resize(blended.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)


def active(region, frame):
    keys=region.get("motion_keys",{})
    return bool(keys) and region["start"]<=frame<=region["end"] and min(map(int,keys))<=frame<=max(map(int,keys))


def validate(region, frames):
    from kukkiri import mask_review as masks
    keys=region.get("motion_keys",{})
    if not isinstance(keys,dict): raise ValueError("Invalid motion keys")
    original=region.get("motion_original_range")
    if original is not None and (not isinstance(original,list) or len(original)!=2 or
                                not all(isinstance(v,int) for v in original) or not 0<=original[0]<=original[1]<frames):
        raise ValueError("Invalid original animation range")
    for frame,key in keys.items():
        if (not isinstance(frame,str) or not frame.isdigit() or str(int(frame))!=frame
                or not 0<=int(frame)<frames or not isinstance(key,dict)):
            raise ValueError("Invalid motion key frame")
        box=key.get("box",[])
        if (len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box)
                or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1):
            raise ValueError("Invalid motion key bounds")
        mask=masks.unpack_mask(key.get("mask"))
        if mask is None or not mask.any(): raise ValueError("Invalid motion key mask")
        masks.validate_correction(key)


def pose(region, frame, *, hold=False):
    """Linear interpolation of mask bounds; endpoint IDs locate shape morphing."""
    keys=region.get("motion_keys",{})
    if not keys: return None
    frames=sorted(map(int,keys))
    if not hold and not frames[0]<=frame<=frames[-1]: return None
    i=bisect.bisect_right(frames,frame)
    a=frames[max(0,i-1)]; b=frames[min(i,len(frames)-1)]
    ka,kb=keys[str(a)],keys[str(b)]
    t=0. if a==b else (frame-a)/(b-a)
    box=(np.asarray(ka["box"])*(1-t)+np.asarray(kb["box"])*t).tolist()
    return box,ka["mask"],a,b


def detection(region, frame, hw, *, hold=False):
    from kukkiri import mask_review as masks
    from kukkiri.detector import Detection
    value=pose(region,frame,hold=hold)
    if value is None: return None
    box,packed,a,b=value
    shape=masks.brush_shape(hw)
    h,w=shape
    x0,y0=max(0,min(w-1,round(box[0]*w))),max(0,min(h-1,round(box[1]*h)))
    x1,y1=min(w,max(x0+1,round(box[2]*w))),min(h,max(y0+1,round(box[3]*h)))
    mask=np.zeros(shape,bool)
    mask[y0:y1,x0:x1]=_silhouette(region,frame,(y1-y0,x1-x0),a,b)
    # Exact coverage protects holes and the vacated path from blend dilation.
    bounds=(int(x0*hw[1]/w),int(y0*hw[0]/h),min(hw[1],math.ceil(x1*hw[1]/w)),min(hw[0],math.ceil(y1*hw[0]/h)))
    return Detection(bounds,1.,0,mask,~mask)


def set_mask(region,frame,mask,hw,*,cuts=()):
    from kukkiri import mask_review as masks
    h,w=mask.shape
    bounds=masks.mask_bounds(mask)
    if bounds is None: raise ValueError("A motion key needs a nonempty mask")
    x0,y0,x1,y1=bounds
    key={"box":[x0/w,y0/h,x1/w,y1/h],"mask":masks.pack_mask(mask[y0:y1,x0:x1])}
    set_key(region,frame,key,cuts=cuts)


def set_key(region,frame,key,*,cuts=()):
    keys=region.get("motion_keys",{})
    first=min([frame]+list(map(int,keys)))
    last=max([frame]+list(map(int,keys)))
    lo,hi=max(first,min(frame,region["start"])),min(last,max(frame,region["end"]))
    if any(lo<c<=hi for c in cuts):
        raise ValueError("Motion keys cannot cross a scene cut; use separate regions")
    if not keys: region["motion_original_range"]=[region["start"],region["end"]]
    # Keys and packed templates are immutable between snapshots.
    region["motion_keys"]=dict(keys,**{str(frame):key})
    region["start"],region["end"]=min(region["start"],frame),max(region["end"],frame)


def correction(region,frame,hw,*,hold=False):
    from kukkiri import mask_review as masks
    shape=masks.brush_shape(hw)
    value=pose(region,frame,hold=hold)
    if value is None: return np.zeros(shape,bool),np.zeros(shape,bool)
    box,_,a,_=value
    record=region["motion_keys"][str(a)]
    if "carry_add" not in record: return np.zeros(shape,bool),np.zeros(shape,bool)
    old=record["box"]
    sx,sy=(box[2]-box[0])/(old[2]-old[0]),(box[3]-box[1])/(old[3]-old[1])
    h,w=shape
    matrix=np.float32([[sx,0,(box[0]-sx*old[0])*w+(sx-1)/2],
                       [0,sy,(box[1]-sy*old[1])*h+(sy-1)/2]])
    result=[]
    for name in ("carry_add","carry_erase"):
        layer=cv2.resize(masks.unpack_mask(record[name]).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
        result.append(cv2.warpAffine(layer,matrix,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool))
    return tuple(result)


def add(region,frame,hw,*,cuts=()):
    from kukkiri import mask_review as masks
    existing=pose(region,frame,hold=True)
    if existing is not None:
        patch=correction(region,frame,hw,hold=True)
        # Capture what is actually visible, including shape interpolation.
        # Reusing only the left key's template would jump when K is inserted.
        current=detection(region,frame,hw,hold=True)
        set_mask(region,frame,current.mask,hw,cuts=cuts)
    else:
        patch=masks.carry_correction(region,frame,hw)
        det=masks.region_at(region,frame,hw)
        if det is None: raise ValueError("Select a region with a visible mask to start animation")
        set_mask(region,frame,det.mask,hw,cuts=cuts)
    masks.set_carry_correction(region,frame,*patch)


def remove(region,frame):
    keys=dict(region.get("motion_keys",{}))
    keys.pop(str(frame),None)
    if keys: region["motion_keys"]=keys
    else: clear(region)


def clear(region):
    region.pop("motion_keys",None)
    old=region.pop("motion_original_range",None)
    if old is not None: region["start"],region["end"]=old
