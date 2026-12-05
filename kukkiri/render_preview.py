"""Bounded final-frame inspection cache, separate from unblended AI clips.

Files are published atomically and can be read while a render is in progress.
An approved anchor embeds its own pixels and survives preview eviction.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import contextmanager,nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
import uuid

import cv2
import numpy as np
from filelock import FileLock

_RUN=re.compile(r'[0-9a-f]{32}\Z')
_FRAME=re.compile(r'frame-[0-9]{10}\.(?:jpg|png)\Z')
_MAX_PIXELS=4096*2160
_PREVIEW_PIXELS=1280*720
_MAX_FILE=40*2**20
_JPEG_QUALITY=95
_SOF={*range(0xC0,0xC4),*range(0xC5,0xC8),*range(0xC9,0xCC),*range(0xCD,0xD0)}


class PreviewStopped(RuntimeError): pass


def folder(source):
    # Always the video's own cache folder, even when the AI cache is elsewhere.
    from kukkiri import project
    return project.cache_dir(source)/'rendered-preview-v1'


def mask_digest(project):
    def render(value):
        if isinstance(value,dict):
            return {k:render(v) for k,v in value.items() if k not in ('original_masks','object_name','object_color')}
        if isinstance(value,list): return [render(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(render(project),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _safe(path,depth=None):
    # The writer checks the whole chain once, then only its own run directory
    # and file: walking every parent for each frame cost more than encoding.
    for part in (path,*path.parents)[:depth]:
        if part.is_symlink() or getattr(part,'is_junction',lambda:False)():
            raise OSError('Preview cache cannot use symlink or junction directories')


def _atomic(path, payload, depth=None):
    _safe(path,depth)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.preview-',suffix='.tmp',delete=False) as out:
            temporary=Path(out.name); out.write(payload); out.flush()
        # Antivirus/indexers can briefly deny replacement on Windows. Retry on
        # this background writer instead of disabling the whole preview run.
        with _index_lock(path,depth=depth):
            for attempt in range(8):
                try:
                    os.replace(temporary,path)
                    break
                except PermissionError:
                    if attempt==7: raise
                    time.sleep(min(.05,.005*2**attempt))
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def _index_lock(path,timeout=2,depth=None):
    if path.name!='run.json': return nullcontext()
    lock=path.parent/'.preview-index.lock'; _safe(lock,depth)
    return FileLock(str(lock),timeout=timeout).acquire(poll_interval=.005)


@contextmanager
def _open_read(path):
    # Serialize the tiny index read with replacement across GUI/worker
    # processes. Windows can deny replacement while its destination is open.
    # Never leave the GUI waiting for the background writer's retry budget.
    with _index_lock(path,timeout=.025),path.open('rb') as stream:
        yield stream


def _bytes(path,limit):
    _safe(path)
    if path.stat().st_size>limit: raise ValueError('Preview metadata is too large')
    with _open_read(path) as stream: data=stream.read(limit+1)
    if len(data)>limit: raise ValueError('Preview file is too large')
    return data


def _json(path,limit=64*1024):
    data=json.loads(_bytes(path,limit))
    if not isinstance(data,dict): raise ValueError('Invalid preview metadata')
    return data


def runs(source):
    from kukkiri.mask_review import identity
    root=folder(source); result=[]
    if not root.exists(): return result
    try:
        _safe(root); stamp=identity(Path(source))
        for directory in root.iterdir():
            if not _RUN.fullmatch(directory.name) or not directory.is_dir(): continue
            try:
                data=_json(directory/'run.json')
                if (data.get('version')!=1 or data.get('source')!=stamp or data.get('run')!=directory.name
                        or not isinstance(data.get('fps'),(int,float)) or not math.isfinite(data['fps']) or data['fps']<=0
                        or not isinstance(data.get('step'),(int,float)) or not math.isfinite(data['step']) or data['step']<=0
                        or not isinstance(data.get('offset'),(int,float)) or not math.isfinite(data['offset']) or data['offset']<0
                        or type(data.get('latest')) is not int or data['latest']<0
                        or not isinstance(data.get('updated'),(int,float)) or not math.isfinite(data['updated'])
                        or not isinstance(data.get('mask_digest'),str) or not re.fullmatch(r'[0-9a-f]{64}',data['mask_digest'])
                        or type(data.get('first',0)) is not int or not 0<=data.get('first',0)<=data['latest']): continue
                result.append(data)
            except (OSError,ValueError,TypeError): continue
    except OSError: return []
    return sorted(result,key=lambda r:r.get('updated',0),reverse=True)


def _png_size(raw):
    if len(raw)<33 or raw[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' or raw[24:26]!=b'\x08\x02': return None
    return struct.unpack('>II',raw[16:24])


def _jpeg_size(raw):
    # Read the frame header before decoding so a bad file cannot ask for a
    # huge allocation. Only 3-component 8-bit frames come from the writer.
    if raw[:2]!=b'\xff\xd8': return None
    i=2
    while i+4<=len(raw):
        if raw[i]!=0xFF: return None
        marker=raw[i+1]
        if marker==0xFF: i+=1; continue
        if marker in (0xD8,0x01) or 0xD0<=marker<=0xD7: i+=2; continue
        if marker in (0xD9,0xDA): return None
        length=int.from_bytes(raw[i+2:i+4],'big')
        if length<2: return None
        if marker in _SOF:
            if length<8 or i+10>len(raw) or raw[i+4]!=8 or raw[i+9]!=3: return None
            h,w=struct.unpack('>HH',raw[i+5:i+9])
            return w,h
        i+=2+length
    return None


def read_frame(source, run, source_frame):
    if not _RUN.fullmatch(str(run.get('run',''))): return None
    relative=(source_frame-run['offset'])/run['step']
    fi=int(math.floor(relative+1e-6))
    if fi<0 or fi>run['latest']: return None
    represented=int(math.floor(run['offset']+fi*run['step']+1e-6))
    if not 0<=source_frame-represented<math.ceil(run['step'])+1: return None
    base=folder(source)/run['run']/f'frame-{fi:010d}'
    try:
        try: raw=_bytes(base.with_suffix('.jpg'),_MAX_FILE); size=_jpeg_size(raw)
        except FileNotFoundError:
            raw=_bytes(base.with_suffix('.png'),_MAX_FILE); size=_png_size(raw)
        if size is None: return None
        w,h=size
        if not 0<w*h<=_MAX_PIXELS or max(w,h)>8192: return None
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape!=(h,w,3): return None
        return image,represented
    except (OSError,ValueError,cv2.error): return None


def read_ownership(source,run,source_frame,object_id):
    from kukkiri import mask_review as masks
    if not _RUN.fullmatch(str(run.get('run',''))): return None
    fi=int(round((source_frame-run['offset'])/run['step']))
    if int(math.floor(run['offset']+fi*run['step']+1e-6))!=source_frame: return None
    try:
        data=_json(folder(source)/run['run']/f'frame-{fi:010d}.json',2*2**20)
        if data.get('frame')!=source_frame: return None
        owners=data.get('objects',{})
        if not isinstance(owners,dict): return None
        result=owners.get(object_id)
        if result is None: return None
        pose=result['pose']
        if (not isinstance(pose,list) or len(pose)!=4 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in pose)
                or not 0<=pose[0]<pose[2]<=1 or not 0<=pose[1]<pose[3]<=1): return None
        shape=result['mask']['shape']
        if len(shape)!=2 or any(type(v) is not int or not 1<=v<=4096 for v in shape): return None
        if masks.unpack_mask(result['mask']) is None: return None
        return result
    except (OSError,ValueError,TypeError,KeyError): return None


class PreviewWriter:
    def __init__(self,source,project,*,fps,step,offset=0.,options=None,max_bytes=2*2**30,run_id=None):
        from kukkiri.mask_review import identity
        self.root=folder(source); _safe(self.root); self.root.mkdir(parents=True,exist_ok=True)
        run_id=run_id or uuid.uuid4().hex
        if not _RUN.fullmatch(run_id): raise ValueError('Invalid preview run ID')
        self.directory=self.root/run_id; self.directory.mkdir(exist_ok=False); _safe(self.directory)
        self.data={'version':1,'run':run_id,'source':identity(Path(source)),'mask_digest':mask_digest(project),
                   'fps':fps,'step':step,'offset':offset,'first':None,'latest':-1,'complete':False,'updated':time.time(),
                   'options':options or {},'evicted':False}
        self.max_bytes=max_bytes; self.pool=ThreadPoolExecutor(1,thread_name_prefix='render-preview')
        self.project=project
        self.pending=deque(); self.disabled=False; self.closed=False; self.since_prune=0

    def put(self,fi,frame):
        if self.disabled or self.closed: return
        try:
            # Two CPU buffers bound GPU downloads and asynchronous JPEG writes.
            while len(self.pending)>=2: self.pending.popleft().result()
            if hasattr(frame,'detach'):
                h,w=frame.shape[:2]
                if frame.is_cuda and h*w>_PREVIEW_PIXELS:
                    import torch.nn.functional as F
                    scale=math.sqrt(_PREVIEW_PIXELS/(h*w))
                    size=(max(1,int(h*scale)),max(1,int(w*scale)))
                    frame=F.interpolate(frame.permute(2,0,1)[None].float(),size=size,mode='area')[0].round().clamp(0,255).byte().permute(1,2,0)
                frame=frame.detach().to('cpu').numpy()
            array=np.asarray(frame,np.uint8)
            h,w=array.shape[:2]
            if h*w>_PREVIEW_PIXELS:
                scale=math.sqrt(_PREVIEW_PIXELS/(h*w))
                array=cv2.resize(array,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA)
            self.pending.append(self.pool.submit(self._write,fi,array.copy()))
        except Exception as error: self._disable(error)

    def _disable(self,error):
        if not self.disabled: logging.getLogger(__name__).warning('Rendered preview cache unavailable: %s',error)
        self.disabled=True

    def _publish(self):
        _atomic(self.directory/'run.json',json.dumps(self.data,separators=(',',':'),allow_nan=False).encode(),2)

    def _write(self,fi,array):
        if self.disabled: return
        # JPEG encodes a 720p frame ~30x faster than even the fastest PNG; a
        # slow preview write used to hold back the whole restore.
        ok,jpeg=cv2.imencode('.jpg',array,[cv2.IMWRITE_JPEG_QUALITY,_JPEG_QUALITY])
        if not ok: raise OSError('Could not encode rendered preview')
        from kukkiri.mask_objects import frame_detections
        from kukkiri.mask_review import pack_mask
        h,w=array.shape[:2]; source_frame=int(math.floor(self.data['offset']+fi*self.data['step']+1e-6))
        owners={}
        for _,det,region in frame_detections(self.project,source_frame,(h,w)):
            if region is None: continue
            x0,y0,x1,y1=region['object_pose']
            owners[region['object_id']]={'pose':[x0/w,y0/h,x1/w,y1/h],'mask':pack_mask(det.mask)}
        _atomic(self.directory/f'frame-{fi:010d}.json',json.dumps({'frame':source_frame,'objects':owners},separators=(',',':')).encode(),2)
        _atomic(self.directory/f'frame-{fi:010d}.jpg',jpeg.tobytes(),2)
        if self.data['first'] is None: self.data['first']=fi
        self.data['latest']=fi; self.data['updated']=time.time(); self._publish()
        self.since_prune+=len(jpeg)
        if self.since_prune>=min(64*2**20,max(1,self.max_bytes//4)):
            self._prune(); self.since_prune=0

    def _prune(self):
        # Never touch AI clips, checkpoints, anchors, source media or outputs.
        with FileLock(str(self.root/'.preview.lock'),timeout=2):
            entries=[]; total=0; directories=[]
            for directory in self.root.iterdir():
                if not _RUN.fullmatch(directory.name) or not directory.is_dir(): continue
                _safe(directory,1); directories.append(directory)
                # One listing gives every size; Windows fills these stats from
                # the directory scan, so no per-file system calls are needed.
                frames=[]; sizes={}
                with os.scandir(directory) as listing:
                    for entry in listing:
                        if entry.is_symlink(): raise OSError('Preview cache cannot use symlinks')
                        if not entry.is_file(follow_symlinks=False): continue
                        stat=entry.stat(follow_symlinks=False); sizes[entry.name]=stat.st_size
                        if _FRAME.fullmatch(entry.name): frames.append((stat.st_mtime_ns,entry.name,stat.st_size))
                for mtime,name,size in frames:
                    size+=sizes.get(name[:-4]+'.json',0); total+=size
                    entries.append((mtime,directory/name,size))
            for _,path,size in sorted(entries):
                if total<=self.max_bytes: break
                path.unlink(missing_ok=True); total-=size
                path.with_suffix('.json').unlink(missing_ok=True)
                self.data['evicted']=True
            # Bound metadata too, keeping recent runs even when their frames
            # were evicted. Only our fixed run.json and empty dirs are removed.
            for directory in sorted(directories,key=lambda p:p.stat().st_mtime_ns)[:-16]:
                if directory==self.directory: continue
                if any(_FRAME.fullmatch(p.name) for p in directory.iterdir()): continue
                try:
                    with _index_lock(directory/'run.json'):
                        (directory/'run.json').unlink(missing_ok=True)
                    (directory/'.preview-index.lock').unlink(missing_ok=True)
                    directory.rmdir()
                except OSError: pass

    def finish(self,complete=False):
        if self.closed: return
        self.closed=True
        try:
            while self.pending: self.pending.popleft().result()
            self.data['complete']=bool(complete and not self.disabled)
            self.data['updated']=time.time(); self._prune(); self._publish()
        except Exception as error: self._disable(error)
        finally: self.pool.shutdown(wait=True)
