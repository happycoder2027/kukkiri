"""CPU-only cache reuse estimates from mask geometry and recorded render plans.

No video decoding, neural inference, or CUDA queries occur here. Candidate hits
remain estimates: rendering validates their actual input bytes and references.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import importlib.metadata
from pathlib import Path
import re
import tempfile
import time
from contextlib import nullcontext

from filelock import FileLock

_PLAN=re.compile(r'plan-v1-[0-9a-f]{64}\.kplan\Z')
_KEY=re.compile(r'[0-9a-f]{64}\Z')
_MAX_PLAN=2*2**20


def _plain(value):
    return json.loads(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False))


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def describe(cc,route,group_policy=None):
    from kukkiri.render_identity import cache_group
    return _plain({'route':route,'frames':cc.frames,'rects':cc.rects,'sizes':cc.sizes,
                   'pads':cc.pads,'scale_hw':cc.scale_hw,'group_policy':cache_group(group_policy)})


def profile_for(source,weights_dir,cfg,sampling):
    from kukkiri.mask_review import identity
    from kukkiri.weights import restorer_weights,ltx_paths
    from kukkiri.render_identity import _sha
    paths=[restorer_weights(Path(weights_dir))]
    if cfg.ltx: paths.extend(ltx_paths(Path(weights_dir)))
    revisions=[]
    for path in paths:
        try:
            stat=path.stat()
            revisions.append([str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns])
        except OSError: revisions.append([str(path.resolve()),None])
    code={name:_sha(Path(__file__).with_name(name)) for name in
          ('restorer.py','basicvsrpp_net.py','trt_primary.py','geometry.py','ltx.py','render_identity.py')}
    libraries={}
    for name in ('torch','torchvision','tensorrt','ltx-core','ltx-pipelines'):
        try: libraries[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return _plain({'format':1,'source':identity(Path(source)),'weights':revisions,'code':code,
                   'libraries':libraries,
                   'sampling':sampling,'ltx':cfg.ltx,'ltx_compile':cfg.ltx_compile,'batch':cfg.batch,
                   'environment':{'fp32':os.environ.get('KUKKIRI_FP32','0'),
                                  'fused_int8':os.environ.get('KUKKIRI_FUSED_INT8','1')}})


def _read(root,profile,*,locked=False):
    path=Path(root)/('plan-v1-'+_digest(profile)+'.kplan')
    try:
        if path.is_symlink() or path.stat().st_size>_MAX_PLAN: return {}
        # Readers share the writer's lock: an open destination can prevent
        # atomic plan publication on Windows and leave subsequent estimates
        # without the history of an otherwise successful render.
        lock=nullcontext() if locked else FileLock(str(Path(root)/'.kukkiri-render-cache.lock'),timeout=2)
        with lock: data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('format')!=1 or data.get('profile')!=profile: return {}
        data['records']=[r for r in data.get('records',[]) if isinstance(r,dict) and isinstance(r.get('spec'),dict)
                         and isinstance(r.get('key'),str) and _KEY.fullmatch(r['key'])
                         and (r.get('parent_key') is None or isinstance(r['parent_key'],str) and _KEY.fullmatch(r['parent_key']))]
        from kukkiri.render_identity import cache_group
        for record in data['records']:  # Plans recorded when batch slots named clips.
            if isinstance(record['spec'].get('group_policy'),dict):
                record['spec']['group_policy']=cache_group(record['spec']['group_policy'])
        return data
    except (OSError,ValueError,TypeError,AttributeError): return {}


class PlanHistory:
    def __init__(self,root,profile):
        self.root=Path(root); self.profile=_plain(profile); self.records=[]; self.limited=False

    def record(self,cc,route,key,group_policy=None,parent_key=None,job_id=None):
        if key is not None:
            self.records.append({'spec':describe(cc,route,group_policy),'key':key,'parent_key':parent_key})
            if len(self.records)>2000:
                del self.records[:-2000]
                self.limited=True

    def save(self,complete=True):
        """Keep bounded, atomic metadata; a reporting failure never fails render."""
        temporary=None
        try:
            self.root.mkdir(parents=True,exist_ok=True)
            with FileLock(str(self.root/'.kukkiri-render-cache.lock'),timeout=2):
                old=_read(self.root,self.profile,locked=True)
                records={_digest([r['spec'],r['key'],r.get('parent_key')]):r for r in old.get('records',[])+self.records}
                values=[r for r in records.values() if (self.root/f"kukkiri-v1-{r['key']}.kclip").is_file()]
                limited=self.limited or bool(old.get('limited')) or len(values)>2000
                data={'format':1,'profile':self.profile,'records':values[-2000:],'updated':time.time(),
                      'complete':bool(complete or old.get('complete')),'limited':limited}
                encoded=json.dumps(data,separators=(',',':'))
                while len(encoded.encode())>_MAX_PLAN and data['records']:
                    data['limited']=True
                    data['records']=data['records'][max(1,len(data['records'])//4):]
                    encoded=json.dumps(data,separators=(',',':'))
                with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='.plan-',suffix='.tmp',dir=self.root,delete=False) as out:
                    temporary=Path(out.name); out.write(encoded)
                os.replace(temporary,self.root/('plan-v1-'+_digest(self.profile)+'.kplan')); temporary=None
                plans=sorted((p for p in self.root.iterdir() if _PLAN.fullmatch(p.name) and not p.is_symlink()),key=lambda p:p.stat().st_mtime_ns)
                total=sum(p.stat().st_size for p in plans)
                while total>8*2**20 and plans:
                    path=plans.pop(0); total-=path.stat().st_size; path.unlink()
        except (OSError,ValueError,TypeError): pass
        finally:
            if temporary is not None: temporary.unlink(missing_ok=True)


def available_keys(root,max_bytes):
    root=Path(root)
    if not root.is_dir(): return set()
    try:
        with FileLock(str(root/'.kukkiri-render-cache.lock'),timeout=2):
            return _available_keys(root,max_bytes)
    except OSError: return set()


def _available_keys(root,max_bytes):
    """Read small headers only, without touching LRU order or decompressing data."""
    from kukkiri.render_cache import _ENTRY,_MAGIC,SCHEMA,_MAX_RAW
    import struct
    root=Path(root); result=set()
    try:
        entries=sorted(((p,p.stat()) for p in root.iterdir() if _ENTRY.fullmatch(p.name) and not p.is_symlink()),key=lambda pair:pair[1].st_mtime_ns)
        total=sum(st.st_size for _,st in entries)
        while entries and total>max_bytes: total-=entries.pop(0)[1].st_size
        for path,stat in entries:
            try:
                with path.open('rb') as stream:
                    if stream.read(8)!=_MAGIC: continue
                    raw=stream.read(4)
                    if len(raw)!=4: continue
                    count=struct.unpack('<I',raw)[0]
                    if not 0<count<=16384: continue
                    header=json.loads(stream.read(count))
                    key=header.get('key')
                    shape=header.get('shape')
                    if (header.get('dtype')!='uint8' or not isinstance(shape,list) or len(shape)!=4 or shape[-1]!=3
                            or any(not isinstance(v,int) or isinstance(v,bool) or v<=0 for v in shape)): continue
                    raw_size=math.prod(shape); body=stat.st_size-12-count; codec=header.get('codec','zlib')
                    if (raw_size>_MAX_RAW or header.get('raw_bytes')!=raw_size or codec not in ('raw','zlib')
                            or body<=0 or body>raw_size+raw_size//1000+1024 or codec=='raw' and body!=raw_size): continue
                    if (header.get('schema')==SCHEMA and isinstance(key,str) and _KEY.fullmatch(key)
                            and path.name==f'kukkiri-v1-{key}.kclip' and stat.st_size>12+count): result.add(key)
            except (OSError,ValueError,TypeError,AttributeError): continue
    except OSError: pass
    return result


def estimate_plan(jobs,records,keys,processing_frames_total,*,history_complete=True):
    by_spec={}; by_geometry={}
    def geometry(spec): return {k:v for k,v in spec.items() if k!='group_policy'}
    for record in records:
        by_spec.setdefault(_digest(record['spec']),[]).append(record)
        by_geometry.setdefault(_digest(geometry(record['spec'])),[]).append(record)
    statuses=[]; selected=[]; frame_sets={'reusable':set(),'new':set(),'unknown':set()}
    for job in jobs:
        spec=job['spec']; matches=by_spec.get(_digest(spec),[]); parent=job.get('parent')
        parent_key=selected[parent] if parent is not None and 0<=parent<len(selected) else None
        status='unknown'; key=None
        if records and history_complete and not by_geometry.get(_digest(geometry(spec))): status='new'
        elif spec['route']=='ltx' and parent is not None and parent_key is None: status='unknown'
        elif matches:
            candidates=[r for r in matches if r.get('parent_key')==parent_key]
            hit=next((r for r in reversed(candidates) if r['key'] in keys),None)
            if hit: status,key='reusable',hit['key']
            elif candidates: status='new'
        statuses.append(status); selected.append(key)
        frame_sets[status].update(f for f in spec['frames'] if 0<=f<processing_frames_total)
    new=frame_sets['new']; unknown=frame_sets['unknown']-new
    reused=frame_sets['reusable']-new-unknown
    return {'estimated':True,'estimated_reusable_jobs':statuses.count('reusable'),'estimated_new_jobs':statuses.count('new'),
            'unknown_jobs':statuses.count('unknown'),'estimated_reusable_frames':len(reused),
            'estimated_new_frames':len(new),'unknown_frames':len(unknown),
            'partial_reuse_frames':len(frame_sets['reusable']&(new|unknown)),
            'passthrough_frames':processing_frames_total-len(new|unknown|reused),
            'processing_frames_total':processing_frames_total,'blend_frames_total':processing_frames_total,
            'jobs':[dict(job,status=status,candidate_key=key) for job,status,key in zip(jobs,statuses,selected)]}


class _ShapeFrames:
    def __init__(self,n,hw,fps,stride,cancelled,progress,bounds_memo=None):
        self.n=n; self.hw=hw; self.fps=fps; self.stride=stride; self._low=0
        self.bounds_memo=bounds_memo
        self.cancelled=cancelled; self.progress=progress; self.stopped=False
    def iter_batches(self):
        from types import SimpleNamespace
        value=SimpleNamespace(shape=(*self.hw,3))
        for start in range(0,self.n,16):
            if self.cancelled(): raise InterruptedError('Cache report cancelled')
            if self.progress: self.progress(start,self.n)
            yield [value]*min(16,self.n-start)
    def stop(self): self.stopped=True


def _plan(project,frames,cfg,batch):
    from kukkiri import geometry
    from kukkiri.tracker import Track
    from kukkiri.streaming import routes_to_ltx,CANVAS_SIZE
    from kukkiri.mask_review import produce_jobs
    captured=[]
    class Recorder:
        geometry_only=True
        pending=[0]*frames.n
        def put(self,job):
            end,tr,span,wts=job
            lean=Track(tr.track_id,boxes=dict(tr.boxes),mask_padding=tr.mask_padding,object_id=tr.object_id,force_zoom=tr.force_zoom)
            lean.review_region_id=getattr(tr,'review_region_id',None)
            captured.append((end,lean,list(span),wts))
        def advance(self,frontier): frames._low=max(frames._low,frontier)
        def close(self,n): pass
    stats={'n_tracks':0,'n_detections':0,'tracks':[]}
    produce_jobs(project,frames,Recorder(),stats,offset_s=cfg.review_offset_s,padding=cfg.mask_padding)
    if 'error' in stats: raise stats['error']
    jobs=[]; previous={}; full=[]
    def group(items):
        small=[i for i,j in enumerate(items) if not (cfg.ltx and routes_to_ltx(j[1],j[2],cfg.ltx_min_size,frames.hw[0]))]
        for index,(_,tr,span,wts) in enumerate(items):
            route='primary' if index in small else 'ltx'
            force=getattr(tr,'force_zoom',1.)
            if route=='ltx':
                cc=geometry.fixed_canvas_layout(tr,span,frames.hw,512); policy=None
                if force>1:
                    from kukkiri.small_objects import fixed_layout
                    cc=fixed_layout(tr,span,frames.hw,512)
            else:
                if cfg.small_object_boost or force>1:
                    from kukkiri.small_objects import layout
                    cc=layout(tr,span,frames.hw,CANVAS_SIZE)
                else: cc=geometry.clip_canvas_layout(tr,span,frames.hw,CANVAS_SIZE)
                peers=[i for i in small if len(items[i][2])==len(span)]
                policy={'group_size':len(small),'slot':small.index(index),'length_group_size':len(peers),
                        'length_slot':peers.index(index),'primary_batch':batch}
            parent=previous.pop((tr.track_id,span[0]),None) if route=='ltx' else None
            if len(span)<geometry.LEAD: parent=None
            current=len(jobs)
            normal=geometry.clip_canvas_layout(tr,span,frames.hw,CANVAS_SIZE) if route=='primary' else geometry.fixed_canvas_layout(tr,span,frames.hw,512)
            gain=cc.scale_hw[0]/normal.scale_hw[0]
            largest=max(max(tr.boxes[f][2]-tr.boxes[f][0],tr.boxes[f][3]-tr.boxes[f][1]) for f in span)
            reason=(('forced' if gain>1.00001 else 'force_limited') if force>1 else 'disabled' if not cfg.small_object_boost else 'ltx' if route=='ltx' else
                    'enhanced' if gain>1.00001 else 'large' if largest>=CANVAS_SIZE/2 else 'context')
            info={'applied':reason in ('enhanced','forced'),'reason':reason,'gain':gain,'scale':cc.scale_hw[0],'requested':force,
                  'normal_scale':normal.scale_hw[0],'largest_side':largest,'threshold':CANVAS_SIZE/2,
                  'target_sizes':[[tr.boxes[f][2]-tr.boxes[f][0],tr.boxes[f][3]-tr.boxes[f][1]] for f in span]}
            jobs.append({'spec':describe(cc,route,policy),'parent':parent,'object_id':tr.object_id,
                         'region_id':getattr(tr,'review_region_id',None),'small_object':info})
            if route=='ltx' and wts.get(span[-1],1.)<1.:
                previous[(tr.track_id,span[-1]-geometry.SEAM+1)]=current
    for job in captured:
        if len(job[2])==geometry.CLIP:
            full.append(job)
            if len(full)==batch: group(full); full=[]
        else:
            if cfg.ltx and any(j[1].track_id==job[1].track_id for j in full): group(full); full=[]
            group([job])
    if full: group(full)
    return jobs


def analyze(project,source,weights_dir,cfg,cache_root=None,start_s=0.,duration_s=None,*,cancelled=lambda:False,progress=None,bounds_memo=None):
    """``bounds_memo``: a dict kept between estimates of one project; it remembers
    the boxes of unchanged detector samples so re-estimating after an edit is fast."""
    from dataclasses import replace
    from kukkiri.mask_review import frame_range,validate
    from kukkiri.remaster import _output_size
    from kukkiri.render_cache import default_dir
    validate(project,Path(source))
    first,stop=frame_range(project,start_s,duration_s)
    stride=1; cap=cfg.max_fps if cfg.max_fps is not None else 30. if cfg.ltx else 0.
    while cap and project['fps']/stride>cap*1.05: stride+=1
    fps=project['fps']/stride; n=math.ceil((stop-first)/stride)
    scaled=_output_size(project['height'],project['width'],cfg.max_pixels)
    hw=scaled or (project['height'],project['width'])
    sampling={'fps':fps,'stride':stride,'scale_to':scaled,'offset_s':start_s,'start_frame':0}
    profile=profile_for(source,weights_dir,cfg,sampling); root=Path(cache_root or cfg.render_cache_dir or default_dir(source))
    history=_read(root,profile); records=history.get('records',[])
    batches=[r['spec'].get('group_policy',{}).get('primary_batch') for r in records if r['spec'].get('group_policy')]
    batch=batches[-1] if batches else cfg.batch
    frames=_ShapeFrames(n,hw,fps,stride,cancelled,progress,bounds_memo)
    jobs=_plan(project,frames,replace(cfg,review_offset_s=start_s),batch)
    keys=available_keys(root,int(cfg.render_cache_gb*2**30)) if cfg.render_cache else set()
    report=estimate_plan(jobs,records,keys,n,history_complete=bool(history.get('complete')) and not history.get('limited'))
    if not cfg.render_cache or not keys:
        detached=[dict(j,parent=None) for j in jobs]
        report=estimate_plan(detached,[{'spec':j['spec'],'key':'0'*64,'parent_key':None} for j in jobs],set(),n)
    report.update(has_history=bool(records),cache_enabled=cfg.render_cache,processing_fps=fps,
                  cache_folder=str(root.expanduser().absolute()),available_cache_entries=len(keys),
                  note='Estimate from saved masks and recorded layouts; runtime policy, source decoding, batching and final payload checks may change actual reuse.')
    return report
