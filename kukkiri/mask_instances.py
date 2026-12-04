"""Review-only instance separation and a fixed set of user-requested slots.

Slot identity is an association aid, not semantic recognition. Missing masks
stay empty. Seeded partitions of a joined blob are marked for human review.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from kukkiri.detector import Detection
from kukkiri.tracker import Track,iou


def from_mask(mask,hw,score=1.,*,estimated=False):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h: return None
    mh,mw=mask.shape
    box=(int(x*hw[1]/mw),int(y*hw[0]/mh),min(hw[1],math.ceil((x+w)*hw[1]/mw)),min(hw[0],math.ceil((y+h)*hw[0]/mh)))
    result=Detection(box,float(score),0,mask)
    result.estimated_split=estimated
    return result


def components(mask):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    indices=sorted(range(1,count),key=lambda n:int(stats[n,cv2.CC_STAT_AREA]),reverse=True)[:64]
    return [labels==n for n in indices]


def prepare(detections,hw,*,split_components=False):
    out=[]
    for detection in detections:
        if detection.label!=0: continue
        if detection.mask is None or not detection.mask.any():
            if detection.mask is None: out.append(detection)
            continue
        parts=components(detection.mask) if split_components else [detection.mask]
        for mask in parts:
            det=from_mask(mask,hw,detection.score,estimated=len(parts)>1)
            if det is not None: out.append(det)
    return out


def mask_iou(a,b):
    if a is None or b is None: return 0.
    if a.shape!=b.shape: a=cv2.resize(a.astype(np.uint8),b.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
    return float(np.logical_and(a,b).sum()/max(1,np.logical_or(a,b).sum()))


class MaskIoUCache:
    """A single assignment step owns these immutable masks and cached areas."""
    def __init__(self): self.items={}

    def geometry(self,mask):
        key=id(mask)
        if key not in self.items:
            binary=np.ascontiguousarray(mask,dtype=bool)
            x,y,w,h=cv2.boundingRect(binary.view(np.uint8))
            self.items[key]=(mask,binary,(x,y,x+w,y+h),int(np.count_nonzero(binary)))
        return self.items[key][1:]

    def __call__(self,a,b):
        if a is None or b is None: return 0.
        if a.shape!=b.shape: return mask_iou(a,b)
        a,ba,aa=self.geometry(a);b,bb,ab=self.geometry(b)
        x0,y0=max(ba[0],bb[0]),max(ba[1],bb[1])
        x1,y1=min(ba[2],bb[2]),min(ba[3],bb[3])
        if x0>=x1 or y0>=y1: return 0.
        intersection=int(np.count_nonzero(np.logical_and(a[y0:y1,x0:x1],b[y0:y1,x0:x1])))
        return float(intersection/max(1,aa+ab-intersection))


def rescan_slot_mapping(previous,detected,existing,first,stop):
    """Align a local rescan's initial left/right order to saved slot identities.

    Uses compressed saved masks only, with small comparison grids. There is no
    media decoding or inference. Empty/ambiguous slots fall back to their number.
    """
    from kukkiri import mask_review as masks
    from kukkiri.mask_motion import object_parts
    hw=(80,128); pairs=[]; prepared={}
    new={r['object_slot']:r for r in detected['regions'] if r.get('object_slot')}
    for number,region in new.items():
        frames=sorted(int(f) for f in region.get('samples',{}) if first<=int(f)<stop)
        frames=sorted({frames[i] for i in (0,len(frames)//2,len(frames)-1)}) if frames else []
        prepared[number]=[(fi,masks.region_at(region,fi,hw)) for fi in frames]
    old_masks={}
    for old_slot,old in existing.items():
        parts=[r for r in previous['regions'] if r.get('object_id')==old['object_id']]
        for _,samples in prepared.items():
            for fi,_ in samples:
                if (old_slot,fi) in old_masks: continue
                union=np.zeros(hw,bool)
                for part in object_parts(parts,fi):
                    det=masks.region_at(part,fi,hw)
                    if det is not None and det.mask is not None:
                        union|=cv2.resize(det.mask.astype(np.uint8),hw[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
                old_masks[old_slot,fi]=union
    for number,samples in prepared.items():
        for old_slot in existing:
            values=[mask_iou(old_masks[old_slot,fi],det.mask) for fi,det in samples if det is not None]
            score=sum(values)/len(values) if values else 0.
            pairs.append((score,number==old_slot,number,old_slot))
    mapping={}; used=set()
    for _,_,number,old_slot in sorted(pairs,reverse=True):
        if number in mapping or old_slot in used: continue
        mapping[number]=existing[old_slot]; used.add(old_slot)
    return mapping


class SlotTracker:
    def __init__(self,count,hw,max_gap=6):
        if type(count) is not int or not 1<=count<=32: raise ValueError('Object slots must be between 1 and 32')
        self.slots=[Track(n) for n in range(count)]; self.hw=hw; self.max_gap=max_gap
        self.dropped=0; self.estimates=set()
        self._predictions=None;self._mask_iou=mask_iou

    @property
    def active(self): return [track for track in self.slots if track.seen]

    def predicted(self,track,frame,shape):
        cache=getattr(self,'_predictions',None)
        key=(track.track_id,frame,shape)
        if cache is not None and key in cache: return cache[key]
        last=track.seen[-1]; box=track.boxes[last]
        predicted=track.predict(min(frame,last+max(1,self.max_gap)))
        mask=track.masks.get(last)
        if mask is None: return predicted,None
        if mask.shape!=shape: mask=cv2.resize(mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        dx=(predicted[0]-box[0])*shape[1]/self.hw[1]
        dy=(predicted[1]-box[1])*shape[0]/self.hw[0]
        warped=cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),shape[::-1],flags=cv2.INTER_NEAREST).astype(bool)
        result=predicted,warped
        if cache is not None: cache[key]=result
        return result

    def _partition_joined(self,frame,proposals):
        result=[]
        for det in proposals:
            if det.mask is None: result.append(det); continue
            seeds=[]
            for track in self.active:
                if frame-track.seen[-1]>max(1,self.max_gap): continue
                _,mask=self.predicted(track,frame,det.mask.shape)
                if mask is None: continue
                inside=mask&det.mask
                if inside.sum()>=max(1,.3*mask.sum()): seeds.append((track.track_id,inside))
            # Do not split one proposal when a second proposal already follows
            # one of its seeds; these can be legitimate overlapping instances.
            if len(seeds)<2 or any(other is not det and any(mask_iou(seed,other.mask)>.2 for _,seed in seeds) for other in proposals):
                result.append(det); continue
            distances=[]
            for _,seed in seeds:
                distances.append(cv2.distanceTransform((~seed).astype(np.uint8),cv2.DIST_L2,3))
            ownership=np.argmin(np.stack(distances),axis=0)
            for index,(slot,_) in enumerate(seeds):
                part=from_mask(det.mask&(ownership==index),self.hw,det.score,estimated=True)
                if part is not None:
                    part.slot_hint=slot; result.append(part)
        return result

    def push(self,frame,detections):
        from kukkiri.detection_pipeline import enabled
        self._predictions={} if enabled() else None
        self._mask_iou=MaskIoUCache() if enabled() else mask_iou
        try: return self._push(frame,detections)
        finally: self._predictions=None;self._mask_iou=mask_iou

    def _push(self,frame,detections):
        proposals=self._partition_joined(frame,prepare(detections,self.hw,split_components=True))
        # Bound the assignment work before considering history. Continuations
        # are preferred over extra detections; no new slot is ever allocated.
        proposals=sorted(proposals,key=lambda d:(d.score,(d.box[2]-d.box[0])*(d.box[3]-d.box[1])),reverse=True)[:96]
        used_slots=set(); used_proposals=set(); pairs=[]
        for track in self.active:
            for index,det in enumerate(proposals):
                predicted,mask=self.predicted(track,frame,det.mask.shape if det.mask is not None else (64,64))
                dx=((predicted[0]+predicted[2])-(det.box[0]+det.box[2]))/(2*self.hw[1])
                dy=((predicted[1]+predicted[3])-(det.box[1]+det.box[3]))/(2*self.hw[0])
                score=.65*self._mask_iou(mask,det.mask)+.3*iou(predicted,det.box)+.05*math.exp(-8*(dx*dx+dy*dy))
                if getattr(det,'slot_hint',None)==track.track_id: score+=2
                pairs.append((score,track.track_id,index))
        assignments=[]
        for score,slot,index in sorted(pairs,reverse=True):
            if slot in used_slots or index in used_proposals: continue
            # During initial discovery reserve empty slots for an unmatched
            # object rather than assigning a distant new detection to an old one.
            if score<.1 and any(not t.seen for t in self.slots): continue
            assignments.append((slot,index)); used_slots.add(slot); used_proposals.add(index)
        remaining=[i for i in range(len(proposals)) if i not in used_proposals]
        free=[t.track_id for t in self.slots if not t.seen and t.track_id not in used_slots]
        selected=remaining[:len(free)]
        selected.sort(key=lambda i:(proposals[i].box[0],proposals[i].box[1]))
        assignments += list(zip(free,selected)); used_proposals.update(selected)
        self.dropped+=len(proposals)-len(used_proposals)
        for slot,index in assignments:
            track=self.slots[slot]; det=proposals[index]
            # Deliberately do not call Track.add: it interpolates every missing
            # frame. Occluded/missing slot frames must remain empty.
            track.boxes[frame]=det.box
            if det.mask is not None: track.masks[frame]=det.mask
            track.score+=det.score; track.seen.append(frame)
            if getattr(det,'estimated_split',False): self.estimates.add((slot,frame))
        return []

    def finish(self):
        tracks=self.active
        # Scene cuts reset association but keep the same finite slot IDs.
        self.slots=[Track(t.track_id,score=t.score) for t in self.slots]
        return tracks
