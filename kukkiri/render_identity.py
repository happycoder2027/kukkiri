"""Renderer identities and actual input dependencies for the clip cache."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import tempfile

from filelock import FileLock

log=logging.getLogger(__name__)


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''): digest.update(block)
    return digest.hexdigest()


def weight_identities(paths,root):
    """Hash weights once per filesystem revision, retaining a small stamp file."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'.weights-v1.lock'),timeout=2):
        stamp=root/'.weights-v1.json'
        try: saved=json.loads(stamp.read_text(encoding='utf-8'))
        except (OSError,ValueError): saved={}
        if not isinstance(saved,dict): saved={}
        result=[]
        for path in map(Path,paths):
            resolved=str(path.resolve()); stat=path.stat()
            revision=[stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]
            old=saved.get(resolved,{})
            digest=old.get('sha256') if isinstance(old,dict) and old.get('revision')==revision else None
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                digest=_sha(path)
                after=path.stat()
                if revision!=[after.st_size,after.st_mtime_ns,after.st_ctime_ns]:
                    raise OSError('Model weights changed while fingerprinting')
            saved[resolved]={'revision':revision,'sha256':digest}
            result.append({'name':path.name,'sha256':digest})
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='.weights-',suffix='.tmp',dir=root,delete=False) as out:
                temporary=Path(out.name); json.dump(saved,out,sort_keys=True)
            os.replace(temporary,stamp)
        finally:
            if temporary is not None: temporary.unlink(missing_ok=True)
        return result


def model_namespace(weights_dir,cfg,cache_root,source,sampling):
    import torch
    from kukkiri.weights import restorer_weights,ltx_paths
    paths=[restorer_weights(Path(weights_dir))]
    if cfg.ltx: paths.extend(ltx_paths(Path(weights_dir)))
    libraries={}
    for name in ('torch','torchvision','tensorrt','ltx-core','ltx-pipelines'):
        try: libraries[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    files=('restorer.py','basicvsrpp_net.py','trt_primary.py','geometry.py','ltx.py','render_identity.py')
    code={name:_sha(Path(__file__).with_name(name)) for name in files}
    stamp=Path(source).stat()
    gpu={}
    if torch.cuda.is_available():
        gpu={'name':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),
             'cudnn':torch.backends.cudnn.version()}
    return {'renderer':1,'weights':weight_identities(paths,cache_root),'code':code,'libraries':libraries,'gpu':gpu,
            'source':{'path':str(Path(source).resolve()),'size':stamp.st_size,'mtime_ns':stamp.st_mtime_ns},
            'sampling':sampling,'ltx_compile':cfg.ltx_compile,
            'environment':{name:os.environ.get(name) for name in ('KUKKIRI_FP32','KUKKIRI_FUSED_INT8','KUKKIRI_PRIMARY_BATCH')},
            'float32_matmul':torch.get_float32_matmul_precision(),
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'allow_tf32':torch.backends.cuda.matmul.allow_tf32}


def _policy(model):
    values={'class':type(model).__module__+'.'+type(model).__qualname__}
    for name in ('device','fp16','compile_clip','cuda_graph','trt_steps','graph_clip','graph_batch',
                 'canvas','compiled','resident_blocks','dtype','vae_dtype','tiled_vae'):
        value=getattr(model,name,None)
        values[name]=value if value is None or isinstance(value,(str,bool,int,float)) else str(value)
    return values


def cache_group(policy):
    """The part of a primary batch layout that names a cached clip: the engine batch only.

    The slot and the neighbours in a batch are left out. Batches are filled
    in job order, so an edit that adds or removes one clip moves every later
    clip to another slot; naming clips by slot made every clip after an edit
    a cache miss, to the end of the video. A clip restored in another slot
    differs at most by rounding, which reuse accepts.
    """
    if not isinstance(policy,dict): return policy
    return {'primary_batch':policy.get('primary_batch')}


def clip_key(namespace,cc,route,model,*,lead=None,group_policy=None,exact_slot=False):
    from kukkiri.render_cache import make_key
    metadata={'route':route,'model':_policy(model),'frames':cc.frames,'rects':cc.rects,
              'sizes':cc.sizes,'pads':cc.pads,'scale_hw':cc.scale_hw,
              'group':group_policy if exact_slot else cache_group(group_policy)}
    return make_key(namespace or {},[cc.crops,lead],metadata)


def lookup(cache,namespace,cc,route,model,*,lead=None,group_policy=None):
    if cache is None: return None,None
    try:
        key=clip_key(namespace,cc,route,model,lead=lead,group_policy=group_policy)
        shape=tuple(cc.crops.shape)
        clip=cache.get(key,expected_shape=shape)
        if clip is None and cache_group(group_policy)!=group_policy:
            # Clips cached before slots left the key: reuse them and file
            # them under the new key, so later renders and estimates find them.
            clip=cache.get(clip_key(namespace,cc,route,model,lead=lead,group_policy=group_policy,exact_slot=True),
                           expected_shape=shape)
            if clip is not None: cache.put(key,clip)
        return key,clip
    except Exception as error:
        log.warning('Clip cache lookup unavailable; recomputing AI clip: %s',error)
        return None,None
