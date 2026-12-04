"""Portable, explicitly approved object appearance. No automatic replacement.

References are final BGR pixels and their visible ownership mask. They are a
post-model appearance prior, not neural conditioning or recovered ground truth.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import math
import struct

import cv2
import numpy as np

MAX_SIDE = 1024
MAX_BYTES = 6 * 2**20


def validate(anchor, frames):
    required={"version","frame","pose","png","strength","enabled"}
    if not isinstance(anchor,dict) or not required<=set(anchor) or set(anchor)-required-{'mode','fade_s'}:
        raise ValueError("Invalid appearance anchor")
    if (type(anchor['version']) is not int or anchor['version']!=1 or type(anchor['frame']) is not int
            or not 0<=anchor['frame']<frames or type(anchor['enabled']) is not bool
            or isinstance(anchor['strength'],bool) or not isinstance(anchor['strength'],(int,float))
            or not math.isfinite(anchor['strength']) or not 0<=anchor['strength']<=1):
        raise ValueError("Invalid appearance anchor settings")
    fade=anchor.get('fade_s',1.)
    if (anchor.get('mode','fixed') not in ('fixed','recovery') or isinstance(fade,bool)
            or not isinstance(fade,(int,float)) or not math.isfinite(fade) or not .1<=fade<=10.):
        raise ValueError('Invalid recovery anchor settings')
    pose=anchor['pose']
    if (not isinstance(pose,list) or len(pose)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float))
            or not math.isfinite(v) for v in pose) or not 0<=pose[0]<pose[2]<=1 or not 0<=pose[1]<pose[3]<=1):
        raise ValueError("Invalid appearance anchor extent")
    _pixels(anchor)


def _pixels(anchor):
    encoded=anchor.get('png')
    if not isinstance(encoded,str) or len(encoded)>MAX_BYTES*4//3+4:
        raise ValueError("Appearance anchor is too large")
    try: raw=base64.b64decode(encoded,validate=True)
    except (ValueError,TypeError) as error: raise ValueError("Invalid appearance anchor pixels") from error
    # Bound dimensions BEFORE asking an image codec to allocate memory.
    if len(raw)<33 or len(raw)>MAX_BYTES or raw[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
        raise ValueError("Invalid appearance anchor PNG")
    w,h=struct.unpack('>II',raw[16:24])
    if not 1<=w<=MAX_SIDE or not 1<=h<=MAX_SIDE or raw[24:26]!=b'\x08\x06':
        raise ValueError("Invalid appearance anchor dimensions")
    data=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
    if data is None or data.shape!=(h,w,4) or data.dtype!=np.uint8:
        raise ValueError("Invalid appearance anchor image")
    return data


def capture(project, object_id, frame, rendered, *, strength=.9, ownership=None,mode='fixed',fade_s=1.):
    from kukkiri import mask_review as masks
    from kukkiri.mask_objects import frame_detections
    h,w=rendered.shape[:2]
    if ownership is None:
        found=next(((d,r) for _,d,r in frame_detections(project,frame,(h,w))
                    if r is not None and r['object_id']==object_id),None)
        if found is None: raise ValueError("The selected object has no visible pixels in this frame")
        det,region=found; box=tuple(region['object_pose']); visible=det.mask
    else:
        pose=ownership['pose']
        if (len(pose)!=4 or not 0<=pose[0]<pose[2]<=1 or not 0<=pose[1]<pose[3]<=1):
            raise ValueError('Invalid rendered object extent')
        box=(int(pose[0]*w),int(pose[1]*h),min(w,math.ceil(pose[2]*w)),min(h,math.ceil(pose[3]*h)))
        visible=masks.unpack_mask(ownership['mask'])
    x0,y0,x1,y1=box
    visible=cv2.resize(visible.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)[y0:y1,x0:x1]
    if not visible.any(): raise ValueError('The rendered object has no visible pixels')
    data=np.dstack((rendered[y0:y1,x0:x1],visible*255))
    scale=min(1.,MAX_SIDE/max(data.shape[:2]))
    if scale<1:
        size=(max(1,round(data.shape[1]*scale)),max(1,round(data.shape[0]*scale)))
        # Avoid colors from the occluder bleeding into valid reference pixels.
        alpha=cv2.resize(data[...,3].astype(np.float32)/255,size,interpolation=cv2.INTER_AREA)
        rgb=cv2.resize(data[...,:3].astype(np.float32)*(data[...,3:4]/255),size,interpolation=cv2.INTER_AREA)
        data=np.dstack((np.rint(rgb/np.maximum(alpha[...,None],1e-6)).clip(0,255).astype(np.uint8),
                        np.where(alpha>.999,255,0).astype(np.uint8)))
    data[data[...,3]==0,:3]=0
    ok,png=cv2.imencode('.png',data,[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok: raise ValueError("Could not encode appearance anchor")
    anchor={'version':1,'frame':frame,'pose':[x0/w,y0/h,x1/w,y1/h],
            'png':base64.b64encode(png).decode('ascii'),'strength':strength,'enabled':True}
    if mode!='fixed': anchor.update(mode=mode,fade_s=fade_s)
    validate(anchor,project['frames'])
    return anchor


def assign(project, object_id, anchor):
    if anchor is not None: validate(anchor,project['frames'])
    for region in project['regions']:
        if region.get('object_id')==object_id:
            if anchor is None: region.pop('appearance_anchor',None)
            else: region['appearance_anchor']=dict(anchor)


def active(project, region, frame):
    anchor=region.get('appearance_anchor')
    if not anchor or not anchor['enabled'] or not anchor['strength'] or frame<anchor['frame']: return None
    boundaries=project.get('cuts',[])+region.get('history_breaks',[])
    if any(anchor['frame']<b<=frame for b in boundaries): return None
    return anchor


def _edge_distance(mask):
    padded=np.pad(mask.astype(np.uint8),1)
    return np.maximum(0.,cv2.distanceTransform(padded,cv2.DIST_L2,5)[1:-1,1:-1]-1).astype(np.float32)


def _soft_recovery(raw,box,radius):
    """Feather inward and smooth neighboring reveal ages without RGB blur."""
    width,height=box[2]-box[0],box[3]-box[1]
    scale=min(1.,128/max(1,width,height))
    size=max(1,round(width*scale)),max(1,round(height*scale))
    valid=cv2.resize((raw>0).astype(np.float32),size,interpolation=cv2.INTER_NEAREST)
    values=cv2.resize(raw.astype(np.float32)/255,size,interpolation=cv2.INTER_LINEAR)*valid
    r=max(.5,radius*scale); sigma=max(.5,r/3)
    blurred=cv2.GaussianBlur(values,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)
    support=cv2.GaussianBlur(valid,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)
    feather=np.clip(_edge_distance(valid>0)/r,0.,1.)
    result=blurred/np.maximum(support,1e-6)*feather*valid
    return cv2.resize(result,(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_LINEAR)*(raw>0)


class AnchorRenderer:
    def __init__(self, max_bytes=32*2**20):
        self.cache=OrderedDict(); self.max_bytes=max_bytes; self.bytes=0
        self.stats={'anchor_blended_frames':0}

    def _data(self, anchor, device):
        import torch
        key=(hashlib.sha256(anchor['png'].encode('ascii')).hexdigest(),str(device))
        if key in self.cache:
            data,event=self.cache.pop(key); self.cache[key]=(data,event)
            if data.is_cuda:
                torch.cuda.current_stream(device).wait_event(event)
                data.record_stream(torch.cuda.current_stream(device))
            return data
        pixels=_pixels(anchor)
        # Premultiply before resampling so occluded pixels cannot leak color.
        data=torch.from_numpy(pixels.copy()).to(device=device,dtype=torch.float32).permute(2,0,1)
        data[3:4]/=255; data[:3]*=data[3:4]
        # Cache distances as another channel; never blur or enlarge reference RGB.
        edge=torch.from_numpy(_edge_distance(pixels[...,3]>0)).to(device=device,dtype=torch.float32)[None]
        data=torch.cat((data,edge),0)
        needed=data.numel()*data.element_size()
        while self.cache and self.bytes+needed>self.max_bytes:
            _,(old,_)=self.cache.popitem(last=False); self.bytes-=old.numel()*old.element_size()
        event=None
        if data.is_cuda:
            event=torch.cuda.Event(); event.record(torch.cuda.current_stream(device))
            data.record_stream(torch.cuda.current_stream(device))
        if needed<=self.max_bytes: self.cache[key]=(data,event); self.bytes+=needed
        return data

    def apply(self, anchor, crop, alpha, rect, box,*,frame_hw=None):
        import torch
        import torch.nn.functional as F
        if anchor is None or not anchor['enabled'] or not anchor['strength']: return crop
        recovering=anchor.get('mode')=='recovery'
        if recovering and anchor.get('_recovery') is None: return crop
        data=self._data(anchor,crop.device)
        x0,y0,x1,y1=rect; bx0,by0,bx1,by1=box
        ah,aw=data.shape[-2:]
        # Area filtering preserves high-resolution texture when zooming out.
        target=(max(1,min(ah,by1-by0)),max(1,min(aw,bx1-bx0)))
        if target!=(ah,aw): data=F.interpolate(data[None],size=target,mode='area')[0]
        ys,xs=torch.meshgrid(torch.arange(y0,y1,device=crop.device,dtype=torch.float32),
                             torch.arange(x0,x1,device=crop.device,dtype=torch.float32),indexing='ij')
        grid=torch.stack(((xs-bx0+.5)*2/max(1,bx1-bx0)-1,(ys-by0+.5)*2/max(1,by1-by0)-1),-1)[None]
        warped=F.grid_sample(data[None],grid,align_corners=False,padding_mode='border')[0]
        inside=(xs>=bx0)&(xs<bx1)&(ys>=by0)&(ys<by1)
        from kukkiri.geometry import mosaic_block
        height=frame_hw[0] if frame_hw is not None else (by1-by0)/max(1e-6,anchor['pose'][3]-anchor['pose'][1])
        radius=min(mosaic_block(height),max(1.,min(bx1-bx0,by1-by0)/8))
        scale=min((bx1-bx0)/aw,(by1-by0)/ah)
        feather=(warped[4:5]*scale/max(1.,radius)).clamp(0,1)
        # Shape/pose changes can be inspected by the user; shrinking alone does
        # not weaken a frozen reference. Unknown anchor pixels stay generated.
        weight=anchor['strength']*warped[3:4]*alpha[:1]*inside*feather
        if recovering:
            from kukkiri.anchor_recovery import unpack
            raw=unpack(anchor['_recovery'])
            smooth=_soft_recovery(raw,box,radius)
            envelope=torch.from_numpy(np.stack((smooth,(raw>0).astype(np.float32)))).to(device=crop.device)[None]
            envelope_grid=torch.stack(((xs-bx0+.5)*2/max(1,bx1-bx0)-1,
                                       (ys-by0+.5)*2/max(1,by1-by0)-1),-1)[None]
            recovered=F.grid_sample(envelope[:,:1],envelope_grid,mode='bilinear',align_corners=False,padding_mode='zeros')[0]
            gate=F.grid_sample(envelope[:,1:],envelope_grid,mode='nearest',align_corners=False,padding_mode='zeros')[0]
            weight=weight*recovered*gate
            self.stats['recovery_blended_frames']=self.stats.get('recovery_blended_frames',0)+1
        colors=warped[:3]/warped[3:4].clamp_min(1e-6)
        self.stats['anchor_blended_frames']+=1
        return crop*(1-weight)+colors*weight


def alignment(project, object_id, frame, background,*,recovery=None):
    """CPU editor preview uses the same warp and visible ownership as export."""
    import torch
    from kukkiri.mask_objects import frame_detections
    output=background.copy(); h,w=output.shape[:2]
    for _,det,region in frame_detections(project,frame,(h,w)):
        if region is None or region['object_id']!=object_id: continue
        anchor=active(project,region,frame)
        if anchor is None: return output
        if anchor.get('mode')=='recovery':
            from kukkiri.anchor_recovery import RecoveryPlanner
            recovery=recovery or RecoveryPlanner(project)
            anchor=dict(anchor,_recovery=recovery.at(frame).get(object_id))
        alpha=torch.from_numpy(cv2.resize(det.mask.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST))[None]
        crop=torch.from_numpy(output.copy()).permute(2,0,1).float()
        result=AnchorRenderer().apply(anchor,crop,alpha,(0,0,w,h),region['object_pose'],frame_hw=(h,w))
        output=result.round().clamp(0,255).byte().permute(1,2,0).numpy()
    return output
