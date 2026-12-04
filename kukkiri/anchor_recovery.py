"""Bounded, source-mask-driven reveal ages; no decoded video or GPU state."""
from __future__ import annotations

import math
import zlib

import cv2
import numpy as np

SIDE=128


def unpack(payload):
    decoder=zlib.decompressobj()
    raw=decoder.decompress(payload,SIDE*SIDE+1)
    if len(raw)!=SIDE*SIDE or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid recovery weights')
    return np.frombuffer(raw,np.uint8).reshape(SIDE,SIDE).copy()


def visibility(det,region,hw):
    """Visible ownership in normalized full-object coordinates, including scale."""
    h,w=det.mask.shape
    x0,y0,x1,y1=region['object_pose']
    x0=max(0,min(w-1,math.floor(x0*w/hw[1])))
    y0=max(0,min(h-1,math.floor(y0*h/hw[0])))
    x1=max(x0+1,min(w,math.ceil(x1*w/hw[1])))
    y1=max(y0+1,min(h,math.ceil(y1*h/hw[0])))
    return cv2.resize(det.mask[y0:y1,x0:x1].astype(np.uint8),(SIDE,SIDE),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


class RecoveryPlanner:
    """Only a finite lookback is needed, so seeking/cuts/checkpoints agree.

    The age of each newly visible object-local pixel starts at its latest
    hidden→visible transition, not at anchor capture or object reappearance.
    """
    def __init__(self,project):
        self.project=project
        self.parts={}
        self.max_fade=0.
        for region in project['regions']:
            anchor=region.get('appearance_anchor',{})
            if (region.get('enabled') and region.get('object_track') and anchor.get('mode')=='recovery'
                    and anchor.get('enabled') and anchor.get('strength',0)>0):
                self.parts.setdefault(region['object_id'],[]).append(region)
                self.max_fade=max(self.max_fade,anchor['fade_s'])
        self.window=math.ceil(self.max_fade*project['fps'])+2
        ph,pw=project['height'],project['width']
        scale=min(1.,256/max(ph,pw))
        self.hw=max(1,round(ph*scale)),max(1,round(pw*scale))
        self.states={}; self.last=None; self.result={}

    def at(self,frame,detections=None,hw=None):
        if not self.parts: return {}
        if frame==self.last: return self.result
        if self.last is None or frame<self.last or frame-self.last>self.window:
            self.states={}; self.last=max(-1,frame-self.window-1)
        from kukkiri.mask_objects import frame_detections
        for fi in range(self.last+1,frame+1):
            if fi==frame and detections is not None and tuple(hw)==self.hw:
                found,size=detections,hw
            else:
                # Geometry-only mask evaluation, bounded in source-image size.
                size=self.hw
                found=frame_detections(self.project,fi,size)
            self.result=self._observe(fi,found,size)
        self.last=frame
        return self.result

    def _observe(self,frame,detections,hw):
        from kukkiri.appearance_anchor import active
        from kukkiri.mask_motion import object_parts
        visible={r['object_id']:(det,r) for _,det,r in detections if r is not None}
        result={}
        for oid,parts in self.parts.items():
            item=visible.get(oid)
            candidates=object_parts(parts,frame)
            region=item[1] if item is not None else next((r for r in candidates if r['start']<=frame<=r['end']),None)
            # A missing detector fragment still counts as hidden for an
            # established identity. Scene/history boundaries are checked below.
            if region is None: region=parts[0]
            anchor=active(self.project,region,frame)
            if anchor is None or anchor.get('mode')!='recovery':
                self.states.pop(oid,None)
                continue
            token=(anchor['frame'],anchor['png'],anchor['fade_s'])
            state=self.states.get(oid)
            if state is None or state[0]!=token:
                state=token,np.full((SIDE,SIDE),-np.inf,np.float64)
                self.states[oid]=state
            hidden=state[1]
            mask=visibility(*item,hw) if item is not None else np.zeros((SIDE,SIDE),bool)
            hidden[~mask]=frame
            age=np.maximum(0.,(frame-hidden-1)/self.project['fps'])
            t=np.clip(age/anchor['fade_s'],0.,1.)
            weight=np.rint((1-t*t*(3-2*t))*mask*255).astype(np.uint8)
            result[oid]=zlib.compress(weight.tobytes(),1) if weight.any() else None
        return result
