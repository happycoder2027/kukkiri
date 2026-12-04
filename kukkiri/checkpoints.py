"""Durable reviewed-mask recovery; ordinary AI-cache eviction never owns these files."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid

from filelock import FileLock

from kukkiri.cache_preflight import describe
from kukkiri.render_cache import ClipCache

log=logging.getLogger(__name__)
_GEN=re.compile(r'g-[0-9a-f]{32}\Z')
_SEG=re.compile(r's-[0-9a-f]{32}\.(h264|hevc)\Z')
_PIN=re.compile(r'kukkiri-v1-[0-9a-f]{64}\.kclip\Z')
_MANIFEST=re.compile(r'checkpoint-[0-9]{20}\.json\Z')


def _long_path(path):
    path=Path(path).absolute()
    value=str(path)
    if os.name=='nt' and not value.startswith('\\\\?\\'):
        return Path('\\\\?\\UNC\\'+value[2:] if value.startswith('\\\\') else '\\\\?\\'+value)
    return path


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _hash(value): return hashlib.sha256(_json(value).encode()).hexdigest()


def _sealed(data):
    data={k:v for k,v in data.items() if k!='manifest_sha256'}
    return dict(data,manifest_sha256=_hash(data))


def _verify_manifest(data):
    if not isinstance(data,dict) or data.get('manifest_sha256')!=_sealed(data)['manifest_sha256']:
        raise ValueError('Damaged recovery manifest checksum')
    return data


def _sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''): digest.update(block)
    return digest.hexdigest()


def _sync(path):
    with path.open('rb+') as stream: os.fsync(stream.fileno())


def _atomic(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        stream.write(_json(data)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,path)
    _sync(path)
    if os.name!='nt':
        fd=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try: os.fsync(fd)
        finally: os.close(fd)


def _render_masks(value):
    if isinstance(value,dict):
        return {k:_render_masks(v) for k,v in value.items() if k not in ('original_masks','object_name','object_color')}
    if isinstance(value,list): return [_render_masks(v) for v in value]
    return value


def _configuration(cfg):
    options=asdict(cfg)
    project=options.pop('mask_review')
    for key in ('render_cache','render_cache_dir','render_cache_gb','checkpoint','checkpoint_interval_s'):
        options.pop(key,None)
    # Reviewed masks have already frozen detection/tracking. These knobs and
    # display names cannot change an encoded restoration prefix.
    for key in ('detector_size','detector_backend','detector_weights','threshold_scale','gap','min_length','cut_tv'):
        options.pop(key,None)
    return options,_hash(_render_masks(project))


def _code():
    folder=Path(__file__).parent
    return {name:_sha(folder/name) for name in ('checkpoints.py','checkpoint_state.py','streaming.py','temporal.py',
                                               'mask_review.py','mask_objects.py','mask_motion.py','appearance_anchor.py','anchor_recovery.py','small_objects.py')}


def identity(namespace,cfg,n_frames,n_out,profile=None,hw=None):
    options,masks=_configuration(cfg)
    return {'schema':1,'namespace':namespace,'options':options,'masks':masks,
            'frames':n_frames,'output_frames':n_out,'code':_code(),'profile':profile,'hw':list(hw) if hw else None}


def completed_candidate(source,cfg,profile,n_frames):
    """Find terminal output without importing/loading any neural models."""
    source=Path(source).absolute()
    base=_long_path(source.with_name(source.name+'.kukkiri-checkpoints'))
    if not base.is_dir(): return None
    options,masks=_configuration(cfg); code=_code()
    for folder in base.iterdir():
        if not re.fullmatch('[0-9a-f]{64}',folder.name) or folder.is_symlink() or not folder.is_dir(): continue
        for path in sorted(folder.glob('checkpoint-*.json'),reverse=True):
            try:
                if not _MANIFEST.fullmatch(path.name) or path.is_symlink() or path.stat().st_size>8*2**20: continue
                data=_verify_manifest(json.loads(path.read_text(encoding='utf-8'))); ident=data['identity']
                if (ident.get('profile')==profile and ident.get('options')==options and ident.get('masks')==masks
                        and ident.get('code')==code and ident.get('frames')==n_frames
                        and data.get('next_frame')==n_frames and isinstance(data.get('result'),dict)):
                    return ident
            except (OSError,ValueError,TypeError,KeyError,AttributeError): continue
    return None


def _record_id(job_id,spec): return _hash([job_id,{k:v for k,v in spec.items() if k!='group_policy'}])


def _ranges(values):
    result=[]
    for value in sorted(values):
        if result and value==result[-1][1]: result[-1][1]+=1
        else: result.append([value,value+1])
    return result


class RecoveryJob:
    def __init__(self,source,ident,cache,*,interval_s=120.,notify=None):
        self.identity=ident; self.cache=cache; self.interval_s=interval_s; self.notify=notify
        source=Path(source).absolute()
        self.root=_long_path(source.with_name(source.name+'.kukkiri-checkpoints')/_hash(ident))
        for parent in (self.root,*self.root.parents):
            if parent.is_symlink() or getattr(parent,'is_junction',lambda:False)():
                raise ValueError('Recovery directory must not traverse symbolic links or junctions')
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=FileLock(str(self.root/'recovery.lock'),timeout=0)
        self.lock.acquire()
        self._released=False
        self._mutex=threading.Lock(); self.records={}
        self.resume_frame=0; self.state={}; self.parts=[]; self.current=None
        self._resume_records={}; self._pin_cache=None
        self.writer=None; self.feed=None; self.last=time.monotonic()
        try:
            self._load()
            self._collect()
        except BaseException: self.release(); raise

    def _file(self,parent,name,pattern):
        if not isinstance(name,str) or not pattern.fullmatch(name): raise ValueError('Invalid recovery filename')
        path=parent/name
        if path.is_symlink() or path.resolve().parent!=parent.resolve(): raise ValueError('Unsafe recovery file')
        return path

    def _valid_file(self,parent,item,pattern):
        path=self._file(parent,item['name'],pattern)
        if path.stat().st_size!=item['size'] or _sha(path)!=item['sha256']: raise ValueError('Damaged recovery file')
        return path

    def _load(self):
        from kukkiri.checkpoint_state import read_state
        candidates=sorted((p for p in self.root.glob('checkpoint-*.json') if _MANIFEST.fullmatch(p.name)),reverse=True)
        failures=[]; broken=[]
        for path in candidates:
            try:
                if path.is_symlink() or path.stat().st_size>8*2**20: raise ValueError('Invalid recovery manifest')
                data=_verify_manifest(json.loads(path.read_text(encoding='utf-8')))
                if data['identity']!=self.identity: raise ValueError('Recovery configuration mismatch')
                generation=self._file(self.root,data['generation'],_GEN)
                if not generation.is_dir(): raise ValueError('Missing recovery generation')
                n=data['next_frame']
                if not isinstance(n,int) or isinstance(n,bool) or not 0<n<=self.identity['frames']:
                    raise ValueError('Invalid recovery frame')
                parts=data['parts']
                if not parts or len(parts)>100000: raise ValueError('Invalid recovery segments')
                for part in parts: self._valid_file(self.root,part,_SEG)
                if (any(not isinstance(p.get('frames'),int) or isinstance(p['frames'],bool) or p['frames']<=0 for p in parts)
                        or sum(p['frames'] for p in parts)!=data['output_frames'] or data['output_frames']!=n):
                    raise ValueError('Invalid recovery output count')
                state=read_state(generation,data['state'])
                if not isinstance(state,dict) or set(state)!={'temporal','touched'}: raise ValueError('Invalid recovery state')
                if 'options' in self.identity:
                    strength=self.identity['options'].get('temporal_smoothing',0.)
                    snapshot=state['temporal']
                    if bool(strength)!=(snapshot is not None): raise ValueError('Missing or unexpected temporal recovery state')
                    if snapshot is not None:
                        if snapshot.get('fi') not in (None,n-1): raise ValueError('Temporal recovery cursor does not match output')
                        if snapshot.get('hw') is not None and self.identity.get('hw') is not None and list(snapshot['hw'])!=self.identity['hw']:
                            raise ValueError('Temporal recovery dimensions changed')
                        if snapshot.get('strength')!=strength and not (snapshot.get('strength')==0 and snapshot.get('stats',{}).get('disabled_after_error') is True):
                            raise ValueError('Temporal recovery smoothing policy changed')
                        from kukkiri.temporal import TemporalStabilizer
                        TemporalStabilizer(strength).load_state(snapshot,device='cpu')
                for a,b in state['touched']:
                    if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=n: raise ValueError('Invalid recovery coverage')
                pins=generation/'pins'
                if pins.is_symlink(): raise ValueError('Unsafe recovery pins')
                for item in data['pins']: self._valid_file(pins,item,_PIN)
                records={_record_id(r['job_id'],r['spec']):r for r in data['records']}
                if {r['key'] for r in records.values()}!={p['key'] for p in data['pins']}:
                    raise ValueError('Invalid recovery AI dependencies')
                self.resume_frame=n; self.parts=parts; self.current=data; self.state=state
                self.current_manifest=path
                self._resume_records=records; self.records=dict(records)
                self._pin_cache=ClipCache(pins,max_bytes=2**50)
                log.warning('Recovery checkpoint resumed: %s of %s processing frames; folder: %s',n,self.identity['frames'],self.root)
                if failures:
                    log.warning('Newest recovery checkpoint damaged; used previous valid generation')
                    for bad in broken:
                        if not bad.is_symlink(): os.replace(bad,bad.with_suffix('.broken'))
                return
            except (OSError,ValueError,TypeError,KeyError,AttributeError) as error:
                failures.append(str(error))
                broken.append(path)
        if failures:
            raise RuntimeError('No valid recovery checkpoint remains. Recovery files were kept; disable checkpoints to start a separate uncached-output run. '+failures[-1])

    def record(self,cc,route,key,group_policy=None,parent_key=None,job_id=None):
        if key is None: return
        spec=describe(cc,route,group_policy)
        record={'spec':spec,'key':key,'parent_key':parent_key,'job_id':job_id}
        with self._mutex: self.records[_record_id(job_id,spec)]=record

    def lookup(self,job_id,cc,route,canvas):
        spec=describe(cc,route)
        record=self._resume_records.get(_record_id(job_id,spec))
        if record is None:
            if cc.frames[0]<self.resume_frame<=cc.frames[-1]:
                raise RuntimeError('Recovery boundary AI clip is missing or its layout changed; recovery was not discarded')
            return None
        restored=self._pin_cache.get(record['key'],expected_shape=(len(cc.frames),canvas,canvas,3))
        if restored is None: raise RuntimeError('A pinned recovery clip is damaged; recovery was not discarded')
        return record,restored

    @property
    def touched(self):
        return {frame for a,b in self.state.get('touched',[]) for frame in range(a,b)}

    def after_frame(self,next_frame,temporal,touched,*,force=False):
        if next_frame<=self.resume_frame or (not force and time.monotonic()-self.last<self.interval_s): return
        if self.current is not None and next_frame<=self.current['next_frame']: return
        if self.writer is None: raise RuntimeError('Recovery encoder was not initialized')
        from kukkiri.checkpoint_state import write_state
        self.cache.flush() if hasattr(self.cache,'flush') else None
        with self._mutex: candidates=[dict(r) for r in self.records.values() if r['spec']['frames'][-1]>=next_frame]
        generation=self.root/('g-'+uuid.uuid4().hex)
        generation.mkdir(); pins=generation/'pins'; pins.mkdir()
        selected=[]; entries={}
        for record in candidates:
            key=record['key']; name='kukkiri-v1-'+key+'.kclip'
            normal=self.cache.root/name
            prior=(self._pin_cache.root/name) if self._pin_cache is not None else normal
            original=normal if normal.is_file() else prior
            if not original.is_file():
                if record['spec']['frames'][0]<next_frame:
                    raise RuntimeError('Recovery boundary AI clip was evicted before it could be pinned; increase the AI cache budget')
                continue
            if key not in entries:
                destination=pins/name
                try: os.link(original,destination)
                except OSError:
                    import shutil
                    shutil.copyfile(original,destination)
                _sync(destination)
                entries[key]={'key':key,'name':name,'size':destination.stat().st_size,'sha256':_sha(destination)}
            selected.append(record)
        state={'temporal':temporal.export_state() if temporal is not None else None,'touched':_ranges(touched)}
        descriptor=write_state(generation,state)
        part=self.writer.commit_segment()
        parts=self.parts+([part] if part else [])
        data=_sealed({'schema':1,'identity':self.identity,'generation':generation.name,'next_frame':next_frame,
              'output_frames':sum(p['frames'] for p in parts),'parts':parts,'state':descriptor,
              'pins':list(entries.values()),'records':selected})
        manifest=self.root/f'checkpoint-{time.time_ns():020d}.json'
        _atomic(manifest,data)
        self.parts=parts; self.current=data; self.last=time.monotonic()
        self.current_manifest=manifest
        with self._mutex: self.records={k:r for k,r in self.records.items() if r['spec']['frames'][-1]>=next_frame}
        log.warning('Recovery checkpoint saved: frame %s of %s; source-sibling folder: %s',next_frame,self.identity['frames'],self.root)
        if self.notify: self.notify(next_frame)
        self._collect()
        if part and self.feed: self.feed(part)

    def _remove_generation(self,path):
        if path.is_symlink() or getattr(path,'is_junction',lambda:False)() or not _GEN.fullmatch(path.name) or path.parent!=self.root: return
        pins=path/'pins'
        if pins.is_dir() and not pins.is_symlink() and not getattr(pins,'is_junction',lambda:False)():
            for file in pins.iterdir():
                if _PIN.fullmatch(file.name) and not file.is_symlink(): file.unlink(missing_ok=True)
            try: pins.rmdir()
            except OSError: pass
        for file in path.iterdir():
            if file.is_file() and not file.is_symlink() and re.fullmatch(r'(array|state)-[0-9a-f_-]+\.(npy|json)(\.tmp)?',file.name):
                file.unlink(missing_ok=True)
        try: path.rmdir()
        except OSError: pass

    def _prune(self,complete=False):
        manifests=sorted((p for p in self.root.glob('checkpoint-*.json') if _MANIFEST.fullmatch(p.name)),reverse=True)
        kept=manifests[:0 if complete else 2]
        generations=set(); parts=set()
        for path in kept:
            data=_verify_manifest(json.loads(path.read_text(encoding='utf-8'))); generations.add(data['generation'])
            parts.update(p['name'] for p in data['parts'])
        for path in manifests[len(kept):]: path.unlink(missing_ok=True)
        for path in self.root.iterdir():
            if _GEN.fullmatch(path.name) and path.name not in generations: self._remove_generation(path)
            elif _SEG.fullmatch(path.name) and path.name not in parts and not path.is_symlink(): path.unlink(missing_ok=True)

    def complete(self):
        try:
            _atomic(self.root/'completed.json',{'schema':1,'frames':self.current['next_frame'] if self.current else 0})
            self._collect(complete=True)
        except OSError as error: log.warning('Output completed; recovery bookkeeping retained for cleanup: %s',error)

    def _collect(self,complete=False):
        try: self._prune(complete=complete)
        except (OSError,ValueError,KeyError,TypeError) as error:
            log.warning('Recovery data is retained because cleanup could not finish: %s',error)

    def set_result(self,result):
        if self.current is None or self.current['next_frame']!=self.identity['frames']:
            raise RuntimeError('Terminal recovery boundary is incomplete')
        self.current=_sealed(dict(self.current,result=result))
        _atomic(self.current_manifest,self.current)

    def release(self):
        if not self._released:
            try:
                if self.writer is not None: self.writer.abort()
            finally:
                self.lock.release(); self._released=True


class HistoryRecorder:
    def __init__(self,*targets): self.targets=[t for t in targets if t is not None]
    def record(self,*args,**kwargs):
        for target in self.targets: target.record(*args,**kwargs)


class SegmentWriter:
    """Rotate encoders without resetting any restoration state."""
    def __init__(self,job,factory,codec):
        self.job=job; self.factory=factory; self.codec=codec
        self.writer=self.stream=self.path=None; self.n=0
        self.aborted=False
        job.writer=self
    def write(self,frame):
        if self.aborted: raise RuntimeError('Recovery encoder was aborted')
        if self.writer is None:
            self.path=self.job.root/('s-'+uuid.uuid4().hex+'.'+self.codec)
            self.stream=self.path.open('wb')
            try: self.writer=self.factory(self.stream)
            except BaseException: self.stream.close(); raise
        self.writer.write(frame); self.n+=1
    def commit_segment(self):
        if self.writer is None: return None
        self.writer.close(); self.writer=None
        self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close(); self.stream=None
        part={'name':self.path.name,'size':self.path.stat().st_size,'sha256':_sha(self.path),'frames':self.n}
        self.n=0; self.path=None
        return part
    def close(self):
        if self.writer is not None: raise RuntimeError('Final recovery state was not committed before closing output')
    def abort(self):
        self.aborted=True
        if self.writer is not None: self.writer.abort(); self.writer=None
        if self.stream is not None: self.stream.close(); self.stream=None


def feed_segment(job,mux,part):
    path=job._file(job.root,part['name'],_SEG)
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''): mux.stdin.write(block)
    mux.stdin.flush()
