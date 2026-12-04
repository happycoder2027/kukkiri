"""Detection intervals and bounded decode prefetch; no restoration or UI work."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
import uuid


class NoDetectionFrames(ValueError): pass


class DecodeFailure(RuntimeError): pass


class FFmpegCapture:
    """Strict software decoding with accurate seeking and captured diagnostics."""
    def __init__(self,source,project,first,stop):
        self.source=source;self.project=project;self.first=first;self.stop=stop;self.frame=first
        self.process=None;self.errors=None

    def set(self,prop,value):
        if self.process is not None: raise RuntimeError('Cannot seek an active detection decoder')
        self.first=self.frame=int(value)

    def _start(self):
        import subprocess,tempfile
        from kukkiri.tools import tool
        self.errors=tempfile.TemporaryFile()
        command=[tool('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error','-xerror','-err_detect','explode','-threads','2']
        if self.first: command+=['-ss',f"{self.first/self.project['fps']:.12f}"]
        command+=['-i',str(self.source),'-map','0:v:0','-an','-sn','-dn','-frames:v',str(self.stop-self.first),
                  '-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        self.process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=self.errors,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

    def read(self):
        if self.process is None: self._start()
        import numpy as np
        size=self.project['height']*self.project['width']*3
        raw=self.process.stdout.read(size)
        if len(raw)!=size:
            code=self.process.wait(timeout=15)
            if code or raw:
                self.errors.seek(0,2);self.errors.seek(max(0,self.errors.tell()-4000))
                detail=self.errors.read().decode('utf-8',errors='replace').strip()
                raise DecodeFailure(f'Video decoder failed at source frame {self.frame}; completed batches are retained.\n{detail}')
            return False,None
        self.frame+=1
        return True,np.frombuffer(raw,np.uint8).reshape(self.project['height'],self.project['width'],3).copy()

    def release(self):
        if self.process is not None:
            if self.process.poll() is None: self.process.terminate()
            self.process.wait(timeout=15);self.process.stdout.close();self.process=None
        if self.errors is not None: self.errors.close();self.errors=None


def ranges(values,frames):
    """Canonical half-open source-frame intervals, including known empty frames."""
    if not isinstance(values,list): raise ValueError('Invalid detection frame ranges')
    result=[]
    for value in values:
        if (not isinstance(value,(list,tuple)) or len(value)!=2 or any(type(v) is not int for v in value)
                or not 0<=value[0]<value[1]<=frames):
            raise ValueError('Invalid detection frame range')
    for first,stop in sorted(values):
        if result and first<=result[-1][1]: result[-1][1]=max(stop,result[-1][1])
        else: result.append([first,stop])
    return result


def uncovered(project,first,stop):
    if not 0<=first<stop<=project['frames']: raise ValueError('Invalid detection period')
    protected=ranges(project.get('scanned_ranges',[])+project.get('original_masks',{}).get('scanned_ranges',[]),project['frames'])
    remaining=_subtract(protected,first,stop)
    if not remaining: return []  # Do not enumerate hundreds of thousands of saved samples.
    # Older projects may lack scan coverage. Protect their explicit detections
    # and manual masks too; empty slot bounds alone are not evidence of a scan.
    for region in project['regions']:
        a,b=region['start'],region['end']
        protected.extend([a,b+1] for a,b in region.get('hidden_ranges',[]))
        if not any(a<y and b>=x for x,y in remaining): continue
        if region.get('keyframes'): protected.append([a,b+1])
        for key in ('samples','brushes','frame_shapes'):
            protected.extend([int(f),int(f)+1] for f in region.get(key,{}) if a<=int(f)<=b)
        keys=list(map(int,region.get('motion_keys',{})))
        if keys and max(a,min(keys))<=min(b,max(keys)):
            protected.append([max(a,min(keys)),min(b,max(keys))+1])
    return _subtract(ranges(protected,project['frames']),first,stop)


def _subtract(protected,first,stop):
    result=[]; cursor=first
    for a,b in protected:
        if a>cursor: result.append([cursor,min(a,stop)])
        cursor=max(cursor,b)
        if cursor>=stop: break
    if cursor<stop: result.append([cursor,stop])
    return result


def read_ranges(path,project):
    path=Path(path)
    if path.stat().st_size>4*2**20: raise ValueError('Detection range file is too large')
    values=ranges(json.loads(path.read_text(encoding='utf-8')),project['frames'])
    if not values: raise ValueError('No detection frame ranges requested')
    return values


def scan_periods(src,detector,periods,*,progress=None,**options):
    """Use one loaded model; never decode protected intervals between gaps."""
    from kukkiri import mask_review as masks
    result=masks.inspect_source(src)
    periods=ranges(periods,result['frames'])
    if not periods: raise ValueError('No detection frame ranges requested')
    total=sum(b-a for a,b in periods); completed=0
    result['scanned_ranges']=[]; result['scan_segments']=[]; result['scan_requested_ranges']=periods
    timings={}
    for first,stop in periods:
        try:
            part=masks.scan(src,detector,start_s=first/result['fps'],duration_s=(stop-first)/result['fps'],
                progress=(lambda done,count:progress(completed+done,total)) if progress else None,**options)
        except NoDetectionFrames:
            if not completed: raise
            result['scan_segments'].append(dict(first=first,completed_stop=first,requested_stop=stop,complete=False))
            break
        token=uuid.uuid4().hex[:12]
        for region in part['regions']: region['id']=f"gap-{token}-{region['id']}"
        result['regions'].extend(part['regions'])
        result['cuts'].extend(part['cuts'])
        result['scanned_ranges'].extend(part['scanned_ranges'])
        result['scan_segments'].append(part['scan_status'])
        if 'detector' not in result: result['detector']=dict(part['detector'])
        else:
            for key in ('dropped_proposals','estimated_split_frames'):
                if key in part['detector']: result['detector'][key]=result['detector'].get(key,0)+part['detector'][key]
        for key,value in getattr(detector,'last_scan_timing',{}).items():
            if key in ('batch_size','prefetch'): timings[key]=value
            else: timings[key]=timings.get(key,0)+value
        completed+=sum(b-a for a,b in part['scanned_ranges'])
        if not part['scan_status']['complete']: break  # Preserve the readable prefix on EOF.
    result['cuts']=sorted(set(result['cuts']))
    result['original_masks']=masks.original_snapshot(result)
    detector.last_scan_timing=dict(timings,segments=len(result['scan_segments']))
    masks.validate(result)
    return result


def merge_missing(previous,detected,first,stop):
    """Append only unprotected coverage, retaining all old edits and identities."""
    from kukkiri import mask_review as masks
    for key in ('source','frames','width','height','fps'):
        if previous[key]!=detected[key]: raise ValueError('Detection belongs to a different source')
    allowed=uncovered(previous,first,stop)
    added=ranges(detected.get('scanned_ranges',[]),previous['frames'])
    if any(not any(a<=x<y<=b for a,b in allowed) for x,y in added):
        raise ValueError('Supplemental detection overlaps protected frames; existing edits were kept')
    if any(not any(a<=r['start']<=r['end']<b for a,b in added) for r in detected['regions']):
        raise ValueError('Supplemental masks extend outside completed detection coverage')
    incoming=copy.deepcopy(detected)
    baseline=masks.original_snapshot(masks.original_project(previous))
    used={r['id'] for r in previous['regions']+baseline['regions']}
    id_map={r['id']:r['id']+'-'+uuid.uuid4().hex[:12] for r in incoming['regions'] if r['id'] in used}
    for region in incoming['regions']: region['id']=id_map.get(region['id'],region['id'])
    for region in incoming.get('original_masks',{}).get('regions',[]): region['id']=id_map.get(region['id'],region['id'])
    result=dict(previous,regions=previous['regions']+incoming['regions'],
        cuts=sorted(set(previous.get('cuts',[])+incoming.get('cuts',[]))),
        scanned_ranges=ranges(previous.get('scanned_ranges',[])+added,previous['frames']))
    original=masks.original_snapshot(masks.original_project(incoming))
    baseline['regions'].extend(original['regions'])
    baseline['cuts']=sorted(set(baseline['cuts']+original['cuts']))
    baseline['scanned_ranges']=ranges(baseline['scanned_ranges']+added,previous['frames'])
    result['original_masks']=baseline
    if 'detector' in incoming: result['detector']=incoming['detector']
    result.pop('scan_status',None)
    result['scan_segments']=incoming.get('scan_segments',[incoming['scan_status']] if 'scan_status' in incoming else [])
    result['scan_requested_ranges']=incoming.get('scan_requested_ranges',added)
    masks.validate(result)
    return result


class DecodedBatches:
    """One CPU decoder overlaps the next bounded batch with inference/tracking."""
    def __init__(self,cap,first,stop,batch_size,*,prefetch=True):
        self.cap=cap; self.frame=first; self.stop=stop; self.batch_size=batch_size
        self.prefetch=prefetch; self.decode_s=0.; self.wait_s=0.; self.eof=False; self.pool=None; self.future=None

    def _read(self):
        started=time.perf_counter(); batch=[]
        try:
            for _ in range(min(self.batch_size,self.stop-self.frame)):
                ok,frame=self.cap.read()
                if not ok: self.eof=True; break
                batch.append(frame); self.frame+=1
            return batch
        finally: self.decode_s+=time.perf_counter()-started

    def start(self):
        if self.prefetch:
            from concurrent.futures import ThreadPoolExecutor
            self.pool=ThreadPoolExecutor(1,thread_name_prefix='detection-decode')
            self.future=self.pool.submit(self._read)
        return self

    __enter__=start

    def __iter__(self): return self

    def __next__(self):
        started=time.perf_counter()
        if self.prefetch:
            if self.future is None: raise StopIteration
            future,self.future=self.future,None
            batch=future.result()
            if self.frame<self.stop and not self.eof: self.future=self.pool.submit(self._read)
        else: batch=self._read() if self.frame<self.stop and not self.eof else []
        self.wait_s+=time.perf_counter()-started
        if not batch: raise StopIteration
        return batch

    def close(self):
        try:
            if self.future is not None: self.future.cancel()
            if self.pool is not None: self.pool.shutdown(wait=True,cancel_futures=True)
        finally: self.cap.release()

    def __exit__(self,*args): self.close()
