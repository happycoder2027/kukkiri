"""Review-only instance separation and a fixed set of user-requested slots.

Slot identity is an association aid, not semantic recognition. Missing masks
stay empty. Seeded partitions of a joined blob are marked for human review.
"""
from __future__ import annotations

import math
import os
from collections import deque
from time import perf_counter

import cv2
import numpy as np

from kukkiri.box_mask import BoxMask
from kukkiri.detector import Detection
from kukkiri.tracker import Track,iou


def from_mask(mask,hw,score=1.,*,estimated=False):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h: return None
    return _from_bounds(mask,hw,score,(x,y,w,h),estimated)


def _from_bounds(mask,hw,score,rect,estimated):
    x,y,w,h=rect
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

    def remember(self,mask,rect,area):
        x,y,w,h=rect
        self.items[id(mask)]=(mask,mask,(x,y,x+w,y+h),area)

    def geometry(self,mask):
        key=id(mask)
        if key not in self.items and isinstance(mask,BoxMask):
            # Window reads of a tight crop never touch the rest of the frame.
            self.items[key]=(mask,mask,mask.bounds,mask.area)
        elif key not in self.items:
            binary=np.ascontiguousarray(mask,dtype=bool)
            x,y,w,h=cv2.boundingRect(binary.view(np.uint8))
            self.items[key]=(mask,binary,(x,y,x+w,y+h),int(np.count_nonzero(binary)))
        return self.items[key][1:]

    def intersection(self,a,b):
        """Return the tight common window and its intersection pixels."""
        a,ba,_=self.geometry(a);b,bb,_=self.geometry(b)
        return self._intersection(a,ba,b,bb)

    @staticmethod
    def _intersection(a,ba,b,bb):
        x0,y0=max(ba[0],bb[0]),max(ba[1],bb[1])
        x1,y1=min(ba[2],bb[2]),min(ba[3],bb[3])
        if x0>=x1 or y0>=y1: return None,None
        window=np.s_[y0:y1,x0:x1]
        return window,np.logical_and(a[window],b[window])

    def __call__(self,a,b):
        if a is None or b is None: return 0.
        if a.shape!=b.shape: return mask_iou(a,b)
        a,ba,aa=self.geometry(a);b,bb,ab=self.geometry(b)
        _,common=self._intersection(a,ba,b,bb)
        if common is None: return 0.
        intersection=int(np.count_nonzero(common))
        return float(intersection/max(1,aa+ab-intersection))


def _window_pixels(mask,y0,y1,x0,x1):
    """The frame window [y0:y1, x0:x1] of a dense or box-local mask, as bool."""
    if isinstance(mask,BoxMask):
        out=np.zeros((y1-y0,x1-x0),bool)
        h,w=mask.crop.shape
        a,b=max(y0,mask.y),min(y1,mask.y+h); c,d=max(x0,mask.x),min(x1,mask.x+w)
        if mask.area and a<b and c<d:
            out[a-y0:b-y0,c-x0:d-x0]=mask.crop[a-mask.y:b-mask.y,c-mask.x:d-mask.x]
        return out
    return np.asarray(mask,bool)[y0:y1,x0:x1]


def _mask_bytes(mask):
    if mask.dtype==np.bool_:
        return np.ascontiguousarray(mask).view(np.uint8)
    return mask.astype(np.uint8)


def _translate_mask(mask,dx,dy):
    """Use exact integer indexing when OpenCV's fixed-point warp is an integer shift."""
    if isinstance(mask,BoxMask):
        if float(dx).is_integer() and float(dy).is_integer():
            return mask.shifted(int(dx),int(dy))
        return mask.warped(np.float32([[1,0,dx],[0,1,dy]]))
    if mask.dtype==np.bool_ and float(dx).is_integer() and float(dy).is_integer():
        h,w=mask.shape
        ox,oy=int(dx),int(dy)
        if ox==0 and oy==0:
            return mask
        if max(h+abs(oy),w+abs(ox))<32767:
            translated=np.zeros_like(mask)
            x0,x1=max(0,ox),min(w,w+ox)
            y0,y1=max(0,oy),min(h,h+oy)
            if x0<x1 and y0<y1:
                translated[y0:y1,x0:x1]=mask[y0-oy:y1-oy,x0-ox:x1-ox]
            return translated
    h,w=mask.shape
    result=cv2.warpAffine(_mask_bytes(mask),np.float32([[1,0,dx],[0,1,dy]]),(w,h),flags=cv2.INTER_NEAREST)
    return result.view(bool) if mask.dtype==np.bool_ else result.astype(bool)


def _slot_components(detections):
    started=perf_counter()
    prepared=[]
    for det in detections:
        if det.label!=0: continue
        if det.mask is None:
            prepared.append((det,None,()))
            continue
        # Label only the foreground's bounding window; full-frame labelling
        # wrote an int32 map of every pixel for masks that usually cover a
        # few percent. OpenCV scans 2x2 blocks, so an even origin keeps the
        # block grid and therefore label numbering and tie order identical.
        if isinstance(det.mask,BoxMask):
            if not det.mask.area: continue
            x,y,w,h=det.mask.rect
            ax,ay=x&~1,y&~1
            window=np.zeros((h+y-ay,w+x-ax),np.uint8)
            window[y-ay:,x-ax:]=det.mask.crop
            x,y=ax,ay
        else:
            source=_mask_bytes(det.mask)
            x,y,w,h=cv2.boundingRect(source)
            if not w or not h: continue
            x,y,w,h=x&~1,y&~1,w+(x&1),h+(y&1)
            window=source[y:y+h,x:x+w]
        count,labels,stats,_=cv2.connectedComponentsWithStats(window,connectivity=8)
        indices=sorted(range(1,count),key=lambda n:int(stats[n,cv2.CC_STAT_AREA]),reverse=True)[:64]
        if not indices: continue
        stats[:,0]+=x;stats[:,1]+=y
        # A single boolean component contains exactly the source foreground.
        window=None if count==2 and det.mask.dtype==np.bool_ else (labels,x,y)
        prepared.append((det,window,tuple((index,tuple(map(int,stats[index,:4])),int(stats[index,4])) for index in indices)))
    return prepared,perf_counter()-started


def _materialize_components(prepared,hw,cache):
    result=[]
    for det,labels,parts in prepared:
        if det.mask is None:
            result.append(det)
            continue
        for index,rect,area in parts:
            if labels is None:
                mask=det.mask
            else:
                local,ox,oy=labels
                x,y,w,h=rect
                if isinstance(det.mask,BoxMask):
                    # A component's stats rectangle is its tight bounding box.
                    mask=BoxMask(det.mask.shape,x,y,np.equal(local[y-oy:y-oy+h,x-ox:x-ox+w],index),area)
                else:
                    mask=np.zeros(det.mask.shape,bool)
                    np.equal(local[y-oy:y-oy+h,x-ox:x-ox+w],index,out=mask[y:y+h,x:x+w])
            cache.remember(mask,rect,area)
            result.append(_from_bounds(mask,hw,det.score,rect,len(parts)>1))
    return result


def prepare_slot_batch(detections,pool):
    """Prepare independent frames in order with a bounded label-map queue."""
    pending=deque()
    retained=0
    limit=192*2**20
    for dets in detections:
        nbytes=sum((det.mask.crop.size if isinstance(det.mask,BoxMask) else det.mask.size)*4
                   for det in dets if det.label==0 and det.mask is not None)
        while pending and (len(pending)>=4 or retained+nbytes>limit):
            task,size=pending.popleft()
            retained-=size
            yield task.result() if task is not None else ([],0.)
        if nbytes>limit:
            # An unusually large frame uses the same ordered algorithm without
            # being queued alongside other label maps.
            yield _slot_components(dets)
            continue
        task=pool.submit(_slot_components,dets) if any(det.label==0 for det in dets) else None
        pending.append((task,nbytes))
        retained+=nbytes
    for task,_ in pending:
        yield task.result() if task is not None else ([],0.)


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
    def __init__(self,count,hw,max_gap=6,*,optimized=None,prepare_workers=2,parallel_split=False):
        from kukkiri.detection_pipeline import enabled
        if type(count) is not int or not 1<=count<=32: raise ValueError('Object slots must be between 1 and 32')
        self.slots=[Track(n) for n in range(count)]; self.hw=hw; self.max_gap=max_gap
        self.dropped=0; self.estimates=set()
        self._predictions=None;self._mask_iou=mask_iou
        self.optimized=enabled() if optimized is None else optimized
        self.prepare_workers=prepare_workers if self.optimized else 0
        self.parallel_split=parallel_split and self.optimized
        self._distance_pool=None
        self.timing=dict(slot_components_s=0.,slot_materialize_s=0.,slot_partition_s=0.,slot_assign_s=0.,slot_prediction_s=0.)
        if self.optimized:
            self.timing.update(slot_native_splits=0,slot_native_pairs=0,slot_parallel_pairs=0,
                               slot_native_split_s=0.,slot_parallel_enabled=self.parallel_split)

    def close(self):
        if self._distance_pool is not None:
            self._distance_pool.shutdown(wait=True,cancel_futures=True)
            self._distance_pool=None

    @property
    def active(self): return [track for track in self.slots if track.seen]

    def predicted(self,track,frame,shape):
        cache=getattr(self,'_predictions',None)
        key=(track.track_id,frame,shape)
        if cache is not None and key in cache: return cache[key]
        last=track.seen[-1]; box=track.boxes[last]
        started=perf_counter()
        predicted=track.predict(min(frame,last+max(1,self.max_gap)))
        mask=track.masks.get(last)
        if mask is None: return predicted,None
        if mask.shape!=shape:
            source=_mask_bytes(mask) if self.optimized else mask.astype(np.uint8)
            mask=cv2.resize(source,shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        dx=(predicted[0]-box[0])*shape[1]/self.hw[1]
        dy=(predicted[1]-box[1])*shape[0]/self.hw[0]
        if self.optimized:
            warped=_translate_mask(mask,dx,dy)
        else:
            warped=cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),shape[::-1],
                                  flags=cv2.INTER_NEAREST).astype(bool)
        result=predicted,warped
        self.timing['slot_prediction_s']+=perf_counter()-started
        if cache is not None: cache[key]=result
        return result

    def _partition_joined(self,frame,proposals):
        tracks=[track for track in self.active if frame-track.seen[-1]<=max(1,self.max_gap)]
        if self.optimized and len(tracks)<2:
            return proposals
        result=[]
        for det in proposals:
            if det.mask is None: result.append(det); continue
            seeds=[]
            for track in tracks:
                _,mask=self.predicted(track,frame,det.mask.shape)
                if mask is None: continue
                if self.optimized:
                    window,pixels=self._mask_iou.intersection(mask,det.mask)
                    if pixels is None: continue
                    area=self._mask_iou.geometry(mask)[2]
                    if np.count_nonzero(pixels)>=max(1,.3*area):
                        if isinstance(det.mask,BoxMask):
                            inside=BoxMask.tight(det.mask.shape,window[1].start,window[0].start,pixels)
                        else:
                            inside=np.zeros_like(det.mask,dtype=bool)
                            inside[window]=pixels
                        seeds.append((track.track_id,inside))
                else:
                    inside=mask&det.mask
                    if inside.sum()>=max(1,.3*mask.sum()): seeds.append((track.track_id,inside))
            # Do not split one proposal when a second proposal already follows
            # one of its seeds; these can be legitimate overlapping instances.
            compare=self._mask_iou if self.optimized else mask_iou
            if len(seeds)<2 or any(other is not det and any(compare(seed,other.mask)>.2 for _,seed in seeds) for other in proposals):
                result.append(det); continue
            if self.optimized:
                result.extend(self._split_within_mask(det,seeds))
                continue
            distances=[]
            for _,seed in seeds:
                distances.append(cv2.distanceTransform((~seed).astype(np.uint8),cv2.DIST_L2,3))
            ownership=np.argmin(np.stack(distances),axis=0)
            for index,(slot,_) in enumerate(seeds):
                part=from_mask(det.mask&(ownership==index),self.hw,det.score,estimated=True)
                if part is not None:
                    part.slot_hint=slot; result.append(part)
        return result

    def _split_within_mask(self,det,seeds):
        started=perf_counter()
        self.timing['slot_native_splits']+=1
        self.timing['slot_native_pairs']+=len(seeds)==2
        mask,(x0,y0,x1,y1),_=self._mask_iou.geometry(det.mask)
        window=np.s_[y0:y1,x0:x1]
        chosen=np.zeros((y1-y0,x1-x0),np.uint8)
        best=None
        for index,distance in enumerate(self._seed_distances(seeds,window)):
            if best is None:
                best=distance.copy()
            else:
                closer=distance<best  # np.argmin keeps the first seed on ties.
                np.copyto(best,distance,where=closer)
                chosen[closer]=index
        parts=[]
        for index,(slot,_) in enumerate(seeds):
            pixels=mask[window] & (chosen==index)
            x,y,w,h=cv2.boundingRect(_mask_bytes(pixels))
            if not w or not h: continue
            rect=(x0+x,y0+y,w,h)
            if isinstance(mask,BoxMask):
                part_mask=BoxMask(mask.shape,x0+x,y0+y,pixels[y:y+h,x:x+w].copy())
            else:
                part_mask=np.zeros_like(mask)
                part_mask[window]=pixels
            self._mask_iou.remember(part_mask,rect,int(np.count_nonzero(pixels)))
            part=_from_bounds(part_mask,self.hw,det.score,rect,True)
            part.slot_hint=slot
            parts.append(part)
        self.timing['slot_native_split_s']+=perf_counter()-started
        return parts

    @staticmethod
    def _seed_distance(seed,window):
        """Distance to the seed for the pixels of ``window`` (the proposal's box).

        Seeds lie inside the proposal, so the nearest seed pixel of any window
        pixel is in the window and the transform needs only the box: about 11x
        cheaper than the full frame at 1080p. OpenCV's float rounding differs
        from a full-frame transform by ~1e-5, which can only move pixels that
        are exactly equidistant from two seeds (~4e-7 of split pixels).
        ``KUKKIRI_DETECT_FRAME_SEED_DISTANCE=1`` restores the full-frame transform.
        """
        if os.environ.get('KUKKIRI_DETECT_FRAME_SEED_DISTANCE')=='1':
            return cv2.distanceTransform(_mask_bytes(~seed),cv2.DIST_L2,3)[window]
        rows,cols=window
        local=_window_pixels(seed,rows.start,rows.stop,cols.start,cols.stop)
        return cv2.distanceTransform(_mask_bytes(~local),cv2.DIST_L2,3)

    def _seed_distances(self,seeds,window):
        if self.parallel_split and len(seeds)==2:
            if self._distance_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._distance_pool=ThreadPoolExecutor(1,thread_name_prefix='slot-distance')
            try:
                second=self._distance_pool.submit(self._seed_distance,seeds[1][1],window)
            except RuntimeError:
                self.parallel_split=False
                self.timing['slot_parallel_enabled']=False
            else:
                yield self._seed_distance(seeds[0][1],window)
                distance=second.result()
                self.timing['slot_parallel_pairs']+=1
                yield distance
                return
        for _,seed in seeds:
            yield self._seed_distance(seed,window)

    def push(self,frame,detections,*,prepared=None):
        from kukkiri.detection_pipeline import enabled
        self._predictions={} if enabled() else None
        self._mask_iou=MaskIoUCache() if self.optimized or enabled() else mask_iou
        try:
            if self.optimized:
                components,elapsed=prepared if prepared is not None else _slot_components(detections)
                self.timing['slot_components_s']+=elapsed
                started=perf_counter()
                proposals=_materialize_components(components,self.hw,self._mask_iou)
                self.timing['slot_materialize_s']+=perf_counter()-started
            else:
                started=perf_counter()
                proposals=prepare(detections,self.hw,split_components=True)
                self.timing['slot_components_s']+=perf_counter()-started
            return self._push(frame,proposals)
        finally: self._predictions=None;self._mask_iou=mask_iou

    def _push(self,frame,proposals):
        started=perf_counter()
        proposals=self._partition_joined(frame,proposals)
        self.timing['slot_partition_s']+=perf_counter()-started
        started=perf_counter()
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
        self.timing['slot_assign_s']+=perf_counter()-started
        return []

    def finish(self):
        tracks=self.active
        # Scene cuts reset association but keep the same finite slot IDs.
        self.slots=[Track(t.track_id,score=t.score) for t in self.slots]
        return tracks
