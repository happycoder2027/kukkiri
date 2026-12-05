"""Durable, ordered detection batches. No media pixels or pickle are stored."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import struct
import time
import zlib

from filelock import FileLock, Timeout

# Raw detections/cuts retain the semantics of the last source-hash namespace.
# Performance-only edits must not discard an interrupted scan. Bump this value
# for changes to raw mask/box/cut semantics, not tracking or storage codecs.
RAW_REVISION='a033e88bcafc280cd018f93c1469921b30767f408e7f2f7ffc833bac8d0d1e94'
MAGIC=b'KDC2'      # full-frame packed masks (read only)
BOX_MAGIC=b'KDC3'  # box-local packed masks: same pixels, ~1/50 of the bytes to compress


def encode_batch(cuts,detections,histogram,*,binary=True):
    import numpy as np
    from kukkiri.box_mask import BoxMask
    from kukkiri.mask_review import pack_mask
    boxes={}
    if binary:
        # Only the tight foreground crop is stored; the rest of the frame is
        # known to be empty. Box-local masks are already in this form.
        for frame in detections:
            for d in frame:
                if d.label in (0,2) and d.mask is not None: boxes[id(d)]=BoxMask.coerce(d.mask)
    # Avoid exceeding the replay expansion bound for unusually dense batches.
    size=sum((box.crop.size+7)//8 for box in boxes.values())
    binary=binary and size<=64*2**20
    parts=[];frames=[]
    for frame in detections:
        items=[]
        for d in frame:
            if d.label not in (0,2): continue
            mask=None
            if d.mask is not None:
                if binary:
                    box=boxes[id(d)]
                    packed=np.packbits(box.crop).tobytes() if box.area else b'';parts.append(packed)
                    ch,cw=box.crop.shape if box.area else (0,0)
                    mask={'shape':list(box.shape),'rect':[box.x,box.y,cw,ch] if box.area else [0,0,0,0],'bytes':len(packed)}
                else: mask=pack_mask(d.mask)
            items.append(dict(box=list(map(int,d.box)),score=float(d.score),label=int(d.label),mask=mask))
        frames.append(items)
    data=dict(cuts=cuts,histogram=histogram.detach().cpu().tolist(),detections=frames)
    header=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    raw=BOX_MAGIC+struct.pack('<I',len(header))+header+b''.join(parts) if binary else header
    return zlib.compress(raw,1)


def decode_batch(raw):
    import numpy as np
    from kukkiri.mask_review import unpack_mask,_mask_dimensions
    from kukkiri.detector import Detection
    box_local=raw.startswith(BOX_MAGIC)
    binary=box_local or raw.startswith(MAGIC)
    if box_local:
        from kukkiri.box_mask import BoxMask,enabled
        keep_boxes=enabled()
    if binary:
        if len(raw)<8: raise ValueError('Invalid detection header')
        length=struct.unpack('<I',raw[4:8])[0]
        if length>len(raw)-8: raise ValueError('Invalid detection header length')
        data=json.loads(raw[8:8+length]);cursor=8+length
    else: data=json.loads(raw)
    frames=[]
    for frame in data['detections']:
        items=[]
        for item in frame:
            value=item['mask'];mask=None
            if value is not None:
                if box_local:
                    h,w=_mask_dimensions(value);x,y,cw,ch=value['rect']
                    if (any(type(v) is not int or v<0 for v in (x,y,cw,ch)) or x+cw>w or y+ch>h
                            or (cw==0)!=(ch==0)):
                        raise ValueError('Invalid mask rectangle')
                    size=(cw*ch+7)//8
                    if value['bytes']!=size or cursor+size>len(raw): raise ValueError('Invalid mask block')
                    crop=np.unpackbits(np.frombuffer(raw,np.uint8,count=size,offset=cursor),count=cw*ch).reshape(ch,cw).astype(bool)
                    cursor+=size
                    mask=BoxMask.tight((h,w),x,y,crop)
                    if not keep_boxes: mask=mask.dense()
                elif binary:
                    h,w=_mask_dimensions(value);size=(h*w+7)//8
                    if value['bytes']!=size or cursor+size>len(raw): raise ValueError('Invalid mask block')
                    mask=np.unpackbits(np.frombuffer(raw,np.uint8,count=size,offset=cursor),count=h*w).reshape(h,w).astype(bool)
                    cursor+=size
                else: mask=unpack_mask(value)
            items.append(Detection(tuple(item['box']),float(item['score']),int(item['label']),mask))
        frames.append(items)
    if binary and cursor!=len(raw): raise ValueError('Trailing detection mask data')
    return data,frames


def default_dir(source):
    source=Path(source)
    return source.with_name(source.name+'.kukkiri-cache')/'detection-progress-v1'


def _journal_root(root):
    root = Path(root).absolute()
    if os.name == 'nt' and not str(root).startswith('\\\\?\\'):
        value = str(root)
        root = Path('\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value)
    return root


_JOURNAL_FILE = re.compile(r'(detection-[0-9a-f]{64}\.sqlite3)(?:-wal|-shm|-journal)?')


def journal_name(name):
    match = _JOURNAL_FILE.fullmatch(name)
    return match[1] if match else None


def clear_source_cache(source):
    """Clear managed, idle journals for one source. Return False if incomplete."""
    root = _journal_root(default_dir(source))
    for folder in (root, root.parent):
        if folder.is_symlink() or getattr(folder, 'is_junction', lambda: False)():
            return False
    try:
        names = sorted({name for path in root.iterdir() if (name := journal_name(path.name))})
    except FileNotFoundError:
        return True
    except OSError:
        return False

    complete = True
    for name in names:
        lock_path = root / (name + '.lock')
        files = [root / (name + suffix) for suffix in ('', '-wal', '-shm', '-journal')]
        if lock_path.is_symlink() or any(path.is_symlink() for path in files):
            complete = False
            continue
        try:
            # Match the worker's lock, including its long-path prefix on Windows.
            with FileLock(str(lock_path), timeout=0):
                for path in files:
                    path.unlink(missing_ok=True)
        except (OSError, Timeout):
            complete = False
    return complete


class Journal:
    def __init__(self,root,project,detector,first,stop,*,gap,threshold,separate_instances,object_slots,restart=False,decoder='opencv'):
        weights=Path(detector.weights)
        stamp=weights.stat() if weights.is_file() else None
        namespace=dict(schema=1,source=project['source'],width=project['width'],height=project['height'],fps=project['fps'],
            first=first,stop=stop,backend=getattr(detector,'backend','rfdetr'),weights=str(weights.resolve()),
            stamp=[stamp.st_size,stamp.st_mtime_ns] if stamp else None,sha256=getattr(detector,'checkpoint_hash',None),
            gap=gap,threshold=threshold,separate_instances=separate_instances,object_slots=object_slots,decoder=decoder,code=RAW_REVISION)
        namespace.update(device=str(getattr(detector,'device','cpu')),batch=getattr(detector,'review_batch_size',4),trt=getattr(detector,'trt',False))
        key=hashlib.sha256(json.dumps(namespace,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        root=_journal_root(root)
        root.mkdir(parents=True,exist_ok=True)
        self.path=root/f'detection-{key}.sqlite3';self.first=first;self.stop=stop
        self.lock=FileLock(str(self.path)+'.lock',timeout=2);self.lock.acquire()
        self.connection=None
        try:
            # The scan coordinator transfers sole ownership to one ordered CPU
            # worker after replay, joins it, then closes here. No parallel SQL.
            self.connection=sqlite3.connect(str(self.path),check_same_thread=False)
            from kukkiri.detection_pipeline import enabled
            self.binary=enabled()
            self.connection.execute('PRAGMA journal_mode='+('WAL' if self.binary else 'DELETE'))
            # WAL + NORMAL survives an application crash intact; a power loss can
            # drop only the newest batches, which are detected again on resume.
            # It avoids one disk flush per 16-frame batch (~1.4 ms each).
            self.connection.execute('PRAGMA synchronous='+('NORMAL' if self.binary else 'FULL'))
            self.connection.execute('CREATE TABLE IF NOT EXISTS chunks (first INTEGER PRIMARY KEY, stop INTEGER NOT NULL, payload BLOB NOT NULL)')
            self.connection.execute('CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
            if restart:
                self.connection.execute('DELETE FROM chunks');self.connection.execute('DELETE FROM metadata')
            self.connection.commit()
        except BaseException:
            self.close();raise

    def replay(self):
        cursor=self.first
        for first,stop,payload in self.connection.execute('SELECT first,stop,payload FROM chunks ORDER BY first'):
            try:
                if first!=cursor or not first<stop<=self.stop: raise ValueError('Noncontiguous detection checkpoint')
                dec=zlib.decompressobj();raw=dec.decompress(payload,128*2**20+1)
                if len(raw)>128*2**20 or not dec.eof or dec.unused_data: raise ValueError('Invalid detection checkpoint size')
                data,detections=decode_batch(raw)
                if len(data['cuts'])!=stop-first or len(data['detections'])!=stop-first or len(data['histogram'])!=512:
                    raise ValueError('Invalid detection checkpoint batch')
            except (ValueError,KeyError,TypeError,struct.error,zlib.error):
                logging.getLogger(__name__).warning('Ignoring incomplete detection checkpoint tail at source frame %s',cursor)
                self.connection.execute('DELETE FROM chunks WHERE first>=?',(cursor,));self.connection.commit();break
            yield first,stop,data['cuts'],detections,data['histogram']
            cursor=stop

    def append(self,first,cuts,detections,histogram):
        payload=encode_batch(cuts,detections,histogram,binary=self.binary)
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO chunks VALUES (?,?,?)',(first,first+len(detections),payload))
            self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('complete','0')")

    def finish(self):
        with self.connection: self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('complete','1')")

    def close(self):
        if self.connection is not None: self.connection.close();self.connection=None
        self.lock.release()


class Progress:
    RECENT_SECONDS = 1.0
    EVENT_SECONDS = .2

    def __init__(self,callback=None,event=None):
        self.callback=callback;self.event=event;self.started=time.perf_counter();self.updated=self.started
        self.cached=0;self.generated=0;self.active_s=0.;self.last=-float('inf')
        self.recent=deque()

    def restored(self,count):
        self.cached+=count
        if count:
            self.recent.clear()

    def __call__(self,done,total):
        now=time.perf_counter();generated=max(0,done-self.cached)
        if generated>self.generated:
            self.active_s+=now-self.updated
            if not self.recent:
                self.recent.append((self.updated,self.generated))
            self.recent.append((now,generated))
            cutoff=now-self.RECENT_SECONDS
            while len(self.recent)>2 and self.recent[1][0]<=cutoff:
                self.recent.popleft()
        self.generated=generated;self.updated=now
        if self.callback: self.callback(done,total)
        if self.event and (now-self.last>=self.EVENT_SECONDS or done==total):
            average_fps=generated/max(.001,self.active_s) if generated else None
            fps=None
            if self.recent:
                start,first=self.recent[0]
                fps=(generated-first)/max(.001,now-start)
            self.event(dict(done=done,total=total,elapsed_s=now-self.started,fps=fps,average_fps=average_fps,
                            eta_s=(total-done)/average_fps if average_fps else None,cached=self.cached))
            self.last=now
