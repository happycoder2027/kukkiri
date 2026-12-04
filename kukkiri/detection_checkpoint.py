"""Durable, ordered detection batches. No media pixels or pickle are stored."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
import zlib

from filelock import FileLock


def default_dir(source):
    source=Path(source)
    return source.with_name(source.name+'.kukkiri-cache')/'detection-progress-v1'


class Journal:
    def __init__(self,root,project,detector,first,stop,*,gap,threshold,separate_instances,object_slots,restart=False,decoder='opencv'):
        weights=Path(detector.weights)
        stamp=weights.stat() if weights.is_file() else None
        code=hashlib.sha256()
        for name in ('mask_review.py','tracker.py','mask_instances.py','detector_backends.py','detection_checkpoint.py','detection_scan.py','remaster.py'):
            code.update(Path(__file__).with_name(name).read_bytes())
        namespace=dict(schema=1,source=project['source'],width=project['width'],height=project['height'],fps=project['fps'],
            first=first,stop=stop,backend=getattr(detector,'backend','rfdetr'),weights=str(weights.resolve()),
            stamp=[stamp.st_size,stamp.st_mtime_ns] if stamp else None,sha256=getattr(detector,'checkpoint_hash',None),
            gap=gap,threshold=threshold,separate_instances=separate_instances,object_slots=object_slots,decoder=decoder,code=code.hexdigest())
        namespace.update(device=str(getattr(detector,'device','cpu')),batch=getattr(detector,'review_batch_size',4),trt=getattr(detector,'trt',False))
        key=hashlib.sha256(json.dumps(namespace,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        root=Path(root).absolute()
        if os.name=='nt' and not str(root).startswith('\\\\?\\'):
            value=str(root);root=Path('\\\\?\\UNC\\'+value[2:] if value.startswith('\\\\') else '\\\\?\\'+value)
        root.mkdir(parents=True,exist_ok=True)
        self.path=root/f'detection-{key}.sqlite3';self.first=first;self.stop=stop
        self.lock=FileLock(str(self.path)+'.lock',timeout=2);self.lock.acquire()
        self.connection=None
        try:
            self.connection=sqlite3.connect(str(self.path))
            self.connection.execute('PRAGMA synchronous=FULL')
            self.connection.execute('CREATE TABLE IF NOT EXISTS chunks (first INTEGER PRIMARY KEY, stop INTEGER NOT NULL, payload BLOB NOT NULL)')
            self.connection.execute('CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
            if restart:
                self.connection.execute('DELETE FROM chunks');self.connection.execute('DELETE FROM metadata')
            self.connection.commit()
        except BaseException:
            self.close();raise

    def replay(self):
        from kukkiri.mask_review import unpack_mask
        from kukkiri.detector import Detection
        cursor=self.first
        for first,stop,payload in self.connection.execute('SELECT first,stop,payload FROM chunks ORDER BY first'):
            try:
                if first!=cursor or not first<stop<=self.stop: raise ValueError('Noncontiguous detection checkpoint')
                dec=zlib.decompressobj();raw=dec.decompress(payload,128*2**20+1)
                if len(raw)>128*2**20 or not dec.eof or dec.unused_data: raise ValueError('Invalid detection checkpoint size')
                data=json.loads(raw)
                if len(data['cuts'])!=stop-first or len(data['detections'])!=stop-first or len(data['histogram'])!=512:
                    raise ValueError('Invalid detection checkpoint batch')
                detections=[[Detection(tuple(d['box']),float(d['score']),int(d['label']),unpack_mask(d['mask']))
                             for d in frame] for frame in data['detections']]
            except (ValueError,KeyError,TypeError,zlib.error):
                logging.getLogger(__name__).warning('Ignoring incomplete detection checkpoint tail at source frame %s',cursor)
                self.connection.execute('DELETE FROM chunks WHERE first>=?',(cursor,));self.connection.commit();break
            yield first,stop,data['cuts'],detections,data['histogram']
            cursor=stop

    def append(self,first,cuts,detections,histogram):
        from kukkiri.mask_review import pack_mask
        data={'cuts':cuts,'histogram':histogram.detach().cpu().tolist(),
              'detections':[[{'box':list(map(int,d.box)),'score':float(d.score),'label':int(d.label),'mask':pack_mask(d.mask)}
                             for d in frame if d.label in (0,2)] for frame in detections]}
        payload=zlib.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),1)
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO chunks VALUES (?,?,?)',(first,first+len(detections),payload))
            self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('complete','0')")

    def finish(self):
        with self.connection: self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('complete','1')")

    def close(self):
        if self.connection is not None: self.connection.close();self.connection=None
        self.lock.release()


class Progress:
    def __init__(self,callback=None,event=None):
        self.callback=callback;self.event=event;self.started=time.perf_counter();self.updated=self.started
        self.cached=0;self.generated=0;self.active_s=0.;self.last=-float('inf')

    def restored(self,count):
        self.cached+=count

    def __call__(self,done,total):
        now=time.perf_counter();generated=max(0,done-self.cached)
        if generated>self.generated: self.active_s+=now-self.updated
        self.generated=generated;self.updated=now
        fps=generated/max(.001,self.active_s) if generated else None
        data=dict(done=done,total=total,elapsed_s=now-self.started,fps=fps,
                  eta_s=(total-done)/fps if fps else None,cached=self.cached)
        if self.callback: self.callback(done,total)
        if self.event and (now-self.last>=.2 or done==total): self.event(data);self.last=now
