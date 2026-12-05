"""User-defined object identities and visible-pixel ownership for reviewed masks."""
from __future__ import annotations

import copy
import math
import uuid

import cv2
import numpy as np

from kukkiri import mask_review as masks


def objects(project):
    result={}
    for r in project["regions"]:
        if r.get("object_track"):
            result.setdefault(r["object_id"],r)
    return result


def hidden(region, frame):
    return any(a<=frame<=b for a,b in region.get("hidden_ranges",[]))


def _metadata(region):
    return {key:copy.deepcopy(region[key]) for key in
            ("object_track","object_id","object_name","object_gap_s","object_layer","hidden_ranges","object_color","history_breaks","appearance_anchor","object_zoom_ranges","object_slot","slot_group","slot_range") if key in region}


def set_zoom_range(project,object_id,first,last,factor):
    if (type(first) is not int or type(last) is not int or not 0<=first<=last<project['frames']
            or isinstance(factor,bool) or not isinstance(factor,(int,float)) or not math.isfinite(factor) or not 2<=factor<=4):
        raise ValueError('Invalid forced object zoom interval')
    parts=[r for r in project['regions'] if r.get('object_track') and r.get('object_id')==object_id]
    if not parts: raise ValueError('Select an object first')
    intervals={tuple(v) for r in parts for v in r.get('object_zoom_ranges',[])}
    result=[]
    for a,b,value in intervals:
        if b<first or a>last: result.append([a,b,value])
        else:
            if a<first: result.append([a,first-1,value])
            if b>last: result.append([last+1,b,value])
    result.append([first,last,float(factor)])
    combined=[]
    for entry in sorted(result):
        if combined and entry[0]==combined[-1][1]+1 and entry[2]==combined[-1][2]: combined[-1][1]=entry[1]
        else: combined.append(entry)
    for region in parts: region['object_zoom_ranges']=copy.deepcopy(combined)


def remove_zoom_range(project,object_id,interval):
    for region in project['regions']:
        if region.get('object_track') and region.get('object_id')==object_id:
            remaining=[list(v) for v in region.get('object_zoom_ranges',[]) if list(v)!=list(interval)]
            if remaining: region['object_zoom_ranges']=remaining
            else: region.pop('object_zoom_ranges',None)


def layer_order(project):
    """Back-to-front IDs, preserving the renderer's stable tie ordering."""
    named=objects(project)
    layers={oid:r['object_layer'] for oid,r in named.items()}
    for region in project['regions']:
        if region.get('object_id') in layers: layers[region['object_id']]=max(layers[region['object_id']],region['object_layer'])
    return list(reversed(sorted(named,key=layers.get,reverse=True)))


def layer_ranks(project): return {oid:index+1 for index,oid in enumerate(layer_order(project))}


def set_layer(project,object_id,position):
    order=layer_order(project)
    if object_id not in order: raise ValueError('Select an object first')
    if type(position) is not int or not 1<=position<=len(order): raise ValueError('Layer is outside the object stack')
    order.remove(object_id); order.insert(position-1,object_id)
    ranks={oid:index for index,oid in enumerate(order)}
    for region in project['regions']:
        if region.get('object_id') in ranks: region['object_layer']=ranks[region['object_id']]
    return ranks


def split_islands(project,region_id,frame):
    """Split disconnected pixels into existing empty slots first, on one frame.

    Touching silhouettes have no reliable automatic boundary. Named-object
    painting and layer ownership provide the manual partition in that case.
    """
    from kukkiri.mask_instances import components
    from kukkiri.mask_motion import set_mask
    region=next(r for r in project['regions'] if r['id']==region_id)
    hw=(project['height'],project['width'])
    det=masks.region_at(region,frame,hw)
    if det is None or det.mask is None: raise ValueError('Select a visible mask first')
    pieces=components(det.mask)
    if len(pieces)<2: raise ValueError('This mask is connected. Select another object slot, brush its silhouette, and move that layer in front to separate ownership.')
    empty=[]
    for oid,representative in objects(project).items():
        if oid==region.get('object_id'): continue
        parts=[r for r in project['regions'] if r.get('object_id')==oid]
        if any(masks.region_at(r,frame,hw) is not None for r in parts): continue
        empty.append(next((r for r in parts if r['start']<=frame<=r['end']),representative))
    fixed=bool(project.get('detector',{}).get('object_slots'))
    if fixed and len(empty)<len(pieces)-1: raise ValueError('There are not enough empty object slots here. Increase the slot count or paint the intended partition manually.')
    targets=[]
    for piece in pieces[1:]:
        target=empty.pop(0) if empty else create(project,f'Object {len(objects(project))+1}',frame,frame+1)
        if target.get('motion_keys'): set_mask(target,frame,piece,hw,cuts=project.get('cuts',()))
        else:
            masks.set_brush(target,frame,piece,np.zeros_like(piece)); target['brushes'][str(frame)]['replace_base']=True
        set_hidden(project,target['object_id'],frame,frame+1,False)
        targets.append(target['id'])
    if region.get('motion_keys'): set_mask(region,frame,pieces[0],hw,cuts=project.get('cuts',()))
    else:
        masks.set_brush(region,frame,pieces[0],np.zeros_like(pieces[0])); region['brushes'][str(frame)]['replace_base']=True
    return targets


def set_history_break(project,object_id,frame,enabled=True):
    """Start a fresh restoration episode here without changing object masks/ID.

    A source-frame reset belongs to the whole identity, including fragments and
    hidden intervals. Removing the final reset restores the optional-field-free
    representation used by older projects.
    """
    if not isinstance(frame,int) or isinstance(frame,bool) or not 0<=frame<project["frames"]:
        raise ValueError("Object history reset is outside the video")
    if not isinstance(enabled,bool): raise ValueError("Object history reset state must be boolean")
    parts=[r for r in project["regions"] if r.get("object_track") and r.get("object_id")==object_id]
    if not parts: raise ValueError("Select an object first")
    breaks=set()
    for region in parts:
        values=region.get("history_breaks",[])
        if (not isinstance(values,list) or any(not isinstance(v,int) or isinstance(v,bool)
                                               or not 0<=v<project["frames"] for v in values)):
            raise ValueError("Invalid object history reset list")
        breaks.update(values)
    if enabled: breaks.add(frame)
    else: breaks.discard(frame)
    result=sorted(breaks)
    for region in parts:
        if result: region["history_breaks"]=list(result)
        else: region.pop("history_breaks",None)
    return result


def create(project, name, first, stop, source_ids=()):
    name=name.strip()
    if not name:
        raise ValueError("Enter an object name")
    selected=[r for r in project["regions"] if r["id"] in set(source_ids)]
    if any(r.get("object_track") for r in selected):
        raise ValueError("Choose ordinary regions or create an empty object")
    if len(selected)>1:
        temporary,rid=masks.merge_selected(project,[r["id"] for r in selected],first,stop)
        region=masks.copy_tree(next(r for r in temporary["regions"] if r["id"]==rid))
    elif selected:
        region=masks.copy_tree(selected[0])
        region["start"],region["end"]=max(first,region["start"]),min(stop-1,region["end"])
        if region["start"]>region["end"]:
            raise ValueError("Selected region has no masks in this period")
    else:
        region={"start":first,"end":first,"samples":{},"keyframes":[]}
    region.update(id="object-region-"+uuid.uuid4().hex[:12],label="manual",enabled=True,
                  object_track=True,object_id=uuid.uuid4().hex,object_name=name,object_gap_s=5.,
                  object_layer=max([r.get("object_layer",-1) for r in project["regions"]]+[-1])+1,
                  hidden_ranges=[])
    palette=((80,170,255),(255,165,65),(190,120,245),(70,210,180),(245,110,160))
    region["object_color"]=list(palette[len(objects(project))%len(palette)])
    project["regions"].append(region)
    return region


def set_hidden(project, object_id, first, stop, value):
    if not 0<=first<stop<=project["frames"]:
        raise ValueError("Hidden interval is outside the video")
    for r in project["regions"]:
        if r.get("object_id")!=object_id:
            continue
        ranges=[]
        if value:
            for a,b in sorted(r.get("hidden_ranges",[])+[[first,stop-1]]):
                if ranges and a<=ranges[-1][1]+1: ranges[-1][1]=max(b,ranges[-1][1])
                else: ranges.append([a,b])
        else:
            for a,b in r.get("hidden_ranges",[]):
                if a<first: ranges.append([a,min(b,first-1)])
                if b>=stop: ranges.append([max(a,stop),b])
        r["hidden_ranges"]=ranges


def _mask(det, hw):
    # bool and uint8 share a layout; nearest-neighbour keeps values 0/1.
    mask=np.ascontiguousarray(det.mask,dtype=bool)
    return cv2.resize(mask.view(np.uint8),hw[::-1],interpolation=cv2.INTER_NEAREST).view(bool)


def frame_detections(project, frame, hw, regions=None):
    """Named objects own visible pixels; unassigned detections restore the rest.

    Object layers are resolved front-to-back. Hidden intervals never synthesize
    a mask. The original project/detector samples are never modified.
    """
    from kukkiri.detector import Detection
    regions=project["regions"] if regions is None else regions
    enabled=[r for r in regions if r["enabled"]]
    named={}
    for r in enabled:
        if r.get("object_track"):
            named.setdefault(r["object_id"],[]).append(r)
    if not named:
        return [(r["id"],d,None) for r in enabled if (d:=masks.region_at(r,frame,hw)) is not None]
    grid=masks.brush_shape(hw)
    owned=np.zeros(grid,bool)
    result=[]
    def detection(mask, excluded=None):
        bounds=masks.mask_bounds(mask)
        if bounds is None: return None
        x0,y0,x1,y1=bounds
        box=(int(x0*hw[1]/grid[1]),int(y0*hw[0]/grid[0]),
             min(hw[1],math.ceil(x1*hw[1]/grid[1])),min(hw[0],math.ceil(y1*hw[0]/grid[0])))
        return Detection(box,1.,0,mask,excluded if excluded is not None and excluded.any() else None)
    from kukkiri.mask_motion import object_parts
    for oid,parts in sorted(named.items(),key=lambda item:max(r["object_layer"] for r in item[1]),reverse=True):
        parts=object_parts(parts,frame)
        # Most identities in a long project are absent from any one frame.
        # Resolve animation overrides first (including hidden keyed parts), but
        # allocate pixel buffers only once a part actually contributes pixels.
        union=None
        representative=None
        for r in parts:
            if not hidden(r,frame) and (d:=masks.region_at(r,frame,hw)) is not None:
                mask=_mask(d,grid)
                if union is None: union=mask
                else: union|=mask
                if representative is None: representative=r
        if union is None: continue
        visible=union & ~owned
        det=detection(visible,owned.copy())
        if det is not None:
            result.append(("object:"+oid,det,dict(representative,object_pose=detection(union).box)))
        owned|=union
    for r in enabled:
        if r.get("object_track"):
            continue
        d=masks.region_at(r,frame,hw)
        if d is None: continue
        visible=_mask(d,grid)&~owned
        exclusions=owned.copy()
        if d.erase_mask is not None:
            exclusions|=cv2.resize(d.erase_mask.astype(np.uint8),grid[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        det=detection(visible,exclusions)
        if det is not None: result.append((r["id"],det,None))
    return result


def _part(region, frame, hw, grid, memo):
    """(present, grid bounds or None, grid mask or None, plain sample or None) of one region at ``frame``.

    Plain detector samples (no animation, shape keys or brush at this frame)
    are immutable, so their bounds are remembered in ``memo`` by identity and
    later estimates skip unpacking them.
    """
    sample=None
    if (memo is not None and region["start"]<=frame<=region["end"] and not region.get("motion_keys")
            and not region.get("keyframes") and str(frame) not in region.get("brushes",{})):
        sample=region.get("samples",{}).get(str(frame))
        if sample is not None and sample.get("mask") is None: sample=None
        hit=memo.get(id(sample)) if sample is not None else None
        if hit is not None and hit[0] is sample and hit[1]==grid:
            return True,hit[2],None,sample
    d=masks.region_at(region,frame,hw)
    if d is None: return False,None,None,None
    mask=_mask(d,grid)
    bounds=masks.mask_bounds(mask)
    if sample is not None: memo[id(sample)]=(sample,grid,bounds)
    return True,bounds,mask,sample


def frame_boxes(project, frame, hw, regions=None, memo=None):
    """``frame_detections`` boxes and owners without masks, for planning.

    Pixels are compared only where an object's box meets pixels owned by an
    object in front of it; elsewhere boxes alone decide. Owners, object poses
    and unassigned boxes match ``frame_detections``; an object's detection
    carries its pose (what planning uses) and no detection carries a mask.
    """
    from kukkiri.detector import Detection
    from kukkiri.mask_motion import object_parts
    regions=project["regions"] if regions is None else regions
    enabled=[r for r in regions if r["enabled"]]
    named={}
    for r in enabled:
        if r.get("object_track"):
            named.setdefault(r["object_id"],[]).append(r)
    if not named:
        return [(r["id"],Detection(d.box,d.score,d.label,None),None) for r in enabled if (d:=masks.region_at(r,frame,hw)) is not None]
    grid=masks.brush_shape(hw)
    def box(bounds):
        x0,y0,x1,y1=bounds
        return (int(x0*hw[1]/grid[1]),int(y0*hw[0]/grid[0]),
                min(hw[1],math.ceil(x1*hw[1]/grid[1])),min(hw[0],math.ceil(y1*hw[0]/grid[0])))
    def merge(a,b):
        return b if a is None else a if b is None else (min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3]))
    def meets(a,b):
        return b is not None and a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]
    # Parts in front own pixels; they are rasterized only once a later box meets them.
    pending=[]; owned_box=None; owned=None; front=[]
    def mask_of(region,mask):
        return mask if mask is not None else _mask(masks.region_at(region,frame,hw),grid)
    def owned_pixels():
        nonlocal owned
        if owned is None: owned=np.zeros(grid,bool)
        for r,mask,_ in pending: owned|=mask_of(r,mask)
        pending.clear()
        return owned
    result=[]
    for oid,parts in sorted(named.items(),key=lambda item:max(r["object_layer"] for r in item[1]),reverse=True):
        parts=object_parts(parts,frame)
        union_box=None; representative=None; contributing=[]
        for r in parts:
            if hidden(r,frame): continue
            present,bounds,mask,sample=_part(r,frame,hw,grid,memo)
            if not present: continue
            if representative is None: representative=r
            if bounds is not None:
                union_box=merge(union_box,bounds); contributing.append((r,mask,sample))
        if union_box is None: continue
        samples=[sample for *_,sample in contributing]
        if meets(union_box,owned_box):
            # Overlap of the same stored samples gives the same answer: remember it.
            key=hit=None
            if memo is not None and None not in samples and None not in front:
                key=("visible",grid,tuple(map(id,samples)),tuple(map(id,front)))
                hit=memo.get(key)
                if hit is not None and not all(a is b for a,b in zip(hit[0],samples+front)): hit=None
            if hit is not None:
                visible=hit[1]; pending.extend(contributing)
            else:
                union=np.zeros(grid,bool)
                for r,mask,_ in contributing: union|=mask_of(r,mask)
                visible=bool((union&~owned_pixels()).any())
                owned|=union
                if key is not None: memo[key]=(samples+front,visible)
        else:
            visible=True
            pending.extend(contributing)
        front.extend(samples)
        if visible:
            result.append(("object:"+oid,Detection(box(union_box),1.,0,None),dict(representative,object_pose=box(union_box))))
        owned_box=merge(owned_box,union_box)
    for r in enabled:
        if r.get("object_track"):
            continue
        present,bounds,mask,_=_part(r,frame,hw,grid,memo)
        if not present or bounds is None: continue
        if meets(bounds,owned_box):
            visible=mask_of(r,mask)&~owned_pixels()
            bounds=masks.mask_bounds(visible)
            if bounds is None: continue
        result.append((r["id"],Detection(box(bounds),1.,0,None),None))
    return result


def link(project, object_id, source_ids, first, stop):
    """Absorb selected fragments into one editable identity in this interval."""
    targets=[r for r in project["regions"] if r.get("object_id")==object_id]
    if not targets: raise ValueError("Select an object first")
    incoming=[r for r in project["regions"] if r["id"] in set(source_ids) and r not in targets]
    if any(r.get("object_track") for r in incoming):
        raise ValueError("Different objects cannot be linked together")
    if not incoming: raise ValueError("Select mask regions to link to this object")
    from kukkiri.mask_propagation import manual_frames
    anchors={r["id"]:set(manual_frames(r)) for r in targets}
    hw=masks.brush_shape((project["height"],project["width"]))
    samples={}
    for fi in range(first,stop):
        if any(hidden(r,fi) for r in targets): continue
        manual=[r for r in targets if fi in anchors[r["id"]]]
        parts=manual if manual else targets+incoming
        union=np.zeros(hw,bool)
        for r in parts:
            d=masks.region_at(r,fi,hw)
            if d is not None: union|=_mask(d,hw)
        bounds=masks.mask_bounds(union)
        if bounds is not None:
            x0,y0,x1,y1=bounds
            samples[str(fi)]={"box":[x0/hw[1],y0/hw[0],x1/hw[1],y1/hw[0]],"mask":masks.pack_mask(union)}
    if not samples: raise ValueError("Selected regions have no masks in this review period")
    new=dict(id="object-region-"+uuid.uuid4().hex[:12],start=min(map(int,samples)),end=max(map(int,samples)),
             samples=samples,keyframes=[],enabled=True,label="manual",**_metadata(targets[0]))
    breaks=sorted({frame for part in targets for frame in part.get("history_breaks",[])})
    if breaks: new["history_breaks"]=breaks
    motion_keys={}
    for part in targets:
        for frame,key in part.get("motion_keys",{}).items():
            if part["start"]<=int(frame)<=part["end"]: motion_keys[frame]=key
            else: motion_keys.setdefault(frame,key)
    if motion_keys:
        new["motion_keys"]=motion_keys
        new["motion_original_range"]=[new["start"],new["end"]]
    # Materialization must not turn painted anchors into uneditable detector
    # samples. Keep their anchor status for another propagation after linking.
    for fi in sorted(set().union(*anchors.values())):
        if not first<=fi<stop or hidden(new,fi): continue
        sample=samples.get(str(fi))
        add=masks.unpack_mask(sample["mask"]) if sample else np.zeros(hw,bool)
        masks.set_brush(new,fi,add,np.zeros_like(add))
        new["brushes"][str(fi)]["replace_base"]=True
        patch_add,patch_erase=np.zeros(hw,bool),np.zeros(hw,bool)
        for part in targets:
            if not part["start"]<=fi<=part["end"]: continue
            a,e=masks.carry_correction(part,fi,hw)
            patch_add|=a; patch_erase|=e
        masks.set_carry_correction(new,fi,patch_add,patch_erase&~patch_add)
    absorbed=targets+incoming
    old=dict(project,regions=absorbed)
    replacement=dict(project,regions=[new])
    parts=masks.replace_period(old,replacement,first,stop)["regions"]
    if 'original_masks' not in project: project['original_masks']=masks.original_snapshot(project)
    absorbed_ids={r['id'] for r in absorbed}
    project["regions"]=[r for r in project["regions"] if r['id'] not in absorbed_ids]+parts
    return next(r for r in parts if r["id"]==new["id"])
