"""Bounded lossless storage for unblended restoration clips.

Only explicitly named cache entries are managed here. No source media is opened,
no Python objects are unpickled, and every read validates a bounded pixel payload.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
import zlib

import numpy as np
from filelock import FileLock


SCHEMA=1
_MAGIC=b"KUKCLIP1"
_MAX_HEADER=16*1024
_MAX_RAW=512<<20
_KEY=re.compile(r"[0-9a-f]{64}\Z")
_ENTRY=re.compile(r"kukkiri-v1-[0-9a-f]{64}\.kclip\Z")
_TEMP=re.compile(r"\.kukkiri-v1-[0-9a-f]{64}-[a-z0-9_]+\.tmp\Z")
_PLAN=re.compile(r"plan-v1-[0-9a-f]{64}\.kplan\Z")
_PLAN_TEMP=re.compile(r"\.plan-[a-z0-9_]+\.tmp\Z")
_SAMPLE_BYTES=64*1024


def default_dir(source: str | Path | None = None) -> Path:
    """Use a per-video sibling folder; no-source callers retain the legacy root."""
    override=os.environ.get("KUKKIRI_RENDER_CACHE_DIR")
    if override: return Path(override).expanduser()
    if source is not None:
        source=Path(source).expanduser().absolute()
        return source.with_name(source.name+".kukkiri-cache")
    if os.name=="nt":
        base=Path(os.environ.get("LOCALAPPDATA") or Path.home()/"AppData"/"Local")
    else:
        base=Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")
    return base/"kukkiri"/"render-cache"


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")


def _feed(digest,payload):
    digest.update(struct.pack("<Q",len(payload)))
    digest.update(payload)


def _payload(raw):
    """Avoid compressing high-entropy clips based on a bounded uniform sample."""
    if len(raw)<=_SAMPLE_BYTES:
        sample=raw
    else:
        block=_SAMPLE_BYTES//32
        starts=np.linspace(0,len(raw)-block,32,dtype=np.int64)
        sample=b"".join(raw[int(start):int(start)+block] for start in starts)
    if len(zlib.compress(sample,level=1))>=len(sample)*.95:
        return "raw",raw
    compressed=zlib.compress(raw,level=1)
    # Sampling can underestimate entropy in the rest of the clip.
    return ("zlib",compressed) if len(compressed)<len(raw)*.95 else ("raw",raw)


def make_key(namespace:dict,inputs:list,metadata:dict) -> str:
    """Hash actual inputs without modifying them, including CUDA tensor bytes.

    Namespace/metadata must be JSON-compatible; callers include their renderer,
    weights, precision policy, geometry and reference dependencies there.
    """
    digest=hashlib.sha256()
    _feed(digest,_json({"schema":SCHEMA,"namespace":namespace,"metadata":metadata,"inputs":len(inputs)}))
    for value in inputs:
        if value is None:
            _feed(digest,b"null")
            continue
        # Avoid importing torch for the cache UI or NumPy-only callers.
        if type(value).__module__.startswith("torch"):
            import torch
            if not isinstance(value,torch.Tensor): raise TypeError("Cache inputs must be arrays or tensors")
            tensor=value.detach().contiguous().cpu()
            try: dtype=np.dtype(str(tensor.dtype).split(".")[-1]).str
            except TypeError: dtype=str(tensor.dtype)  # NumPy has no native bfloat16/float8 dtype.
            _feed(digest,_json({"shape":list(tensor.shape),"dtype":dtype}))
            raw=tensor.reshape(-1).view(torch.uint8).numpy()
        else:
            array=np.asarray(value)
            if array.dtype.hasobject: raise ValueError("Object arrays cannot be cache inputs")
            raw=np.ascontiguousarray(array).reshape(-1).view(np.uint8)
            _feed(digest,_json({"shape":list(array.shape),"dtype":array.dtype.str}))
        _feed(digest,memoryview(raw))
    return digest.hexdigest()


class ClipCache:
    def __init__(self,root:Path,max_bytes:int=10*2**30):
        if not isinstance(max_bytes,int) or isinstance(max_bytes,bool) or max_bytes<0:
            raise ValueError("Cache size must be a nonnegative integer")
        self.root=Path(root).expanduser().absolute()
        self.max_bytes=max_bytes
        self._stats={"hits":0,"misses":0,"writes":0,"bytes":0,"errors":0,"evictions":0}
        self._stats_lock=threading.Lock()

    @property
    def stats(self):
        with self._stats_lock: return dict(self._stats)

    def _record(self,**counts):
        with self._stats_lock:
            for name,value in counts.items(): self._stats[name]+=value

    def _lock(self):
        self.root.mkdir(parents=True,exist_ok=True)
        return FileLock(str(self.root/".kukkiri-render-cache.lock"),timeout=2)

    def _path(self,key):
        if not isinstance(key,str) or not _KEY.fullmatch(key): raise ValueError("Invalid clip cache key")
        return self.root/f"kukkiri-v1-{key}.kclip"

    def _entries(self):
        return [(p,p.stat()) for p in self.root.iterdir()
                if _ENTRY.fullmatch(p.name) and not p.is_symlink() and p.is_file()]

    def _usage(self):
        size=sum(stat.st_size for _,stat in self._entries())
        with self._stats_lock: self._stats["bytes"]=size
        return size

    def _clean_temporary(self):
        # Writers create their temporary file only while holding this same lock.
        # A matching file left here is therefore an interrupted old write.
        for path in self.root.iterdir():
            if _TEMP.fullmatch(path.name) and not path.is_symlink() and path.is_file():
                path.unlink()

    def _evict(self):
        entries=sorted(self._entries(),key=lambda item:item[1].st_mtime_ns)
        total=sum(stat.st_size for _,stat in entries)
        for path,stat in entries:
            if total<=self.max_bytes: break
            path.unlink()
            total-=stat.st_size
            self._record(evictions=1)
        with self._stats_lock: self._stats["bytes"]=total

    def get(self,key,expected_shape=None):
        """A corrupt, incompatible, missing or unavailable entry is a miss."""
        try:
            path=self._path(key)
            if not self.max_bytes or not self.root.is_dir():
                self._record(misses=1)
                return None
            with self._lock():
                self._clean_temporary()
                self._evict()
                if not path.is_file() or path.is_symlink():
                    self._record(misses=1)
                    return None
                try:
                    size=path.stat().st_size
                    if size>min(self.max_bytes,_MAX_RAW+_MAX_HEADER+4096):
                        raise ValueError("Oversized cache entry")
                    with path.open("rb") as stream:
                        if stream.read(8)!=_MAGIC: raise ValueError("Invalid clip cache header")
                        length=stream.read(4)
                        if len(length)!=4: raise ValueError("Truncated clip cache header")
                        length=struct.unpack("<I",length)[0]
                        if not 0<length<=_MAX_HEADER: raise ValueError("Invalid clip cache header size")
                        header=json.loads(stream.read(length))
                        shape=header.get("shape")
                        if (header.get("schema")!=SCHEMA or header.get("key")!=key or header.get("dtype")!="uint8"
                                or not isinstance(shape,list) or len(shape)!=4 or shape[-1]!=3
                                or any(not isinstance(v,int) or isinstance(v,bool) or v<=0 for v in shape)):
                            raise ValueError("Invalid cached clip metadata")
                        count=math.prod(shape)
                        if count>_MAX_RAW or header.get("raw_bytes")!=count:
                            raise ValueError("Invalid cached clip size")
                        if expected_shape is not None and tuple(shape)!=tuple(expected_shape):
                            self._record(misses=1)
                            return None
                        codec=header.get("codec","zlib")  # Existing schema-1 entries used zlib implicitly.
                        body_size=size-12-length
                        if codec not in ("raw","zlib") or body_size>count+count//1000+1024:
                            raise ValueError("Invalid cached clip codec or payload size")
                        if codec=="raw" and body_size!=count:
                            raise ValueError("Invalid raw cached clip size")
                        payload=stream.read(body_size)
                    if codec=="raw":
                        raw=payload
                    else:
                        decoder=zlib.decompressobj()
                        raw=decoder.decompress(payload,count+1)
                        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
                            raise ValueError("Invalid compressed cached clip payload")
                    if len(raw)!=count or hashlib.sha256(raw).hexdigest()!=header.get("sha256"):
                        raise ValueError("Invalid cached clip payload")
                    # Own the returned writable array; it cannot mutate cache bytes.
                    clip=np.frombuffer(raw,np.uint8).reshape(shape).copy()
                    os.utime(path,None)
                    self._record(hits=1)
                    self._usage()
                    return clip
                except Exception:
                    path.unlink(missing_ok=True)
                    self._record(errors=1,misses=1)
                    self._usage()
                    return None
        except Exception:
            self._record(errors=1,misses=1)
            return None

    def put(self,key,frames):
        """Cache failure never changes the rendered result or raises to the caller."""
        temporary=None
        try:
            path=self._path(key)
            if not self.max_bytes: return False
            array=np.asarray(frames)
            if array.dtype!=np.uint8 or array.ndim!=4 or array.shape[-1]!=3 or any(v<=0 for v in array.shape):
                raise ValueError("Cache clips must be nonempty uint8 THWC arrays")
            if array.nbytes>_MAX_RAW: return False
            array=np.ascontiguousarray(array)
            raw=memoryview(array).cast("B")
            codec,payload=_payload(raw)
            header=_json({"schema":SCHEMA,"key":key,"shape":list(array.shape),"dtype":"uint8",
                          "raw_bytes":array.nbytes,"sha256":hashlib.sha256(raw).hexdigest(),"codec":codec})
            if 12+len(header)+len(payload)>self.max_bytes: return False
            with self._lock():
                self._clean_temporary()
                if path.is_symlink(): raise ValueError("Cache entry is a symbolic link")
                with tempfile.NamedTemporaryFile(prefix=f".kukkiri-v1-{key}-",suffix=".tmp",dir=self.root,delete=False) as stream:
                    temporary=Path(stream.name)
                    stream.write(_MAGIC)
                    stream.write(struct.pack("<I",len(header)))
                    stream.write(header)
                    stream.write(payload)
                os.replace(temporary,path)
                temporary=None
                self._record(writes=1)
                self._evict()
            return True
        except Exception:
            self._record(errors=1)
            return False
        finally:
            if temporary is not None:
                try: temporary.unlink(missing_ok=True)
                except OSError: pass

    def clear(self):
        """Remove only this format's managed sibling files; never recurse."""
        removed=0
        try:
            if not self.root.exists(): return 0
            with self._lock():
                for path in self.root.iterdir():
                    if (_ENTRY.fullmatch(path.name) or _TEMP.fullmatch(path.name) or _PLAN.fullmatch(path.name)
                            or _PLAN_TEMP.fullmatch(path.name)) and not path.is_symlink() and path.is_file():
                        path.unlink()
                        removed+=1
                self._usage()
        except Exception:
            self._record(errors=1)
        return removed


class AsyncClipCache:
    """Publish at most two owned clips asynchronously while inference continues.

    A lookup for a pending key waits for its publication. finish() is idempotent
    and drains all accepted writes, including when rendering raises an error.
    """
    def __init__(self,base:ClipCache,max_pending:int=2):
        if not isinstance(max_pending,int) or isinstance(max_pending,bool) or max_pending<1:
            raise ValueError("Pending cache writes must be a positive integer")
        self.base=base
        self._slots=threading.BoundedSemaphore(max_pending)
        self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="kukkiri-cache")
        self._lock=threading.Lock()
        self._pending={}
        self._closed=False
        self._finished=threading.Event()

    @property
    def root(self): return self.base.root

    @property
    def max_bytes(self): return self.base.max_bytes

    @property
    def stats(self): return self.base.stats

    def _write(self,key,frames):
        try: return self.base.put(key,frames)
        except Exception:
            self.base._record(errors=1)
            return False

    def _wait(self,future):
        try: future.result()
        except Exception: self.base._record(errors=1)

    def get(self,key,expected_shape=None):
        with self._lock: future=self._pending.get(key)
        if future is not None: self._wait(future)
        try: return self.base.get(key,expected_shape)
        except Exception:
            self.base._record(errors=1,misses=1)
            return None

    def put(self,key,frames):
        try:
            with self._lock:
                if self._closed: return False
            self.base._path(key)
            self._slots.acquire()
            submitted=False
            try:
                array=np.asarray(frames)
                if array.dtype!=np.uint8 or array.ndim!=4 or array.shape[-1]!=3 or any(v<=0 for v in array.shape):
                    raise ValueError("Cache clips must be nonempty uint8 THWC arrays")
                if not self.max_bytes or array.nbytes>_MAX_RAW: return False
                # Protect queued bytes from model-output buffer reuse or edits.
                owned=np.array(array,copy=True,order="C")
                with self._lock:
                    if self._closed: return False
                    self._pending={k:f for k,f in self._pending.items() if not f.done()}
                    future=self._executor.submit(self._write,key,owned)
                    self._pending[key]=future
                    future.add_done_callback(lambda unused:self._slots.release())
                    submitted=True
                return True
            finally:
                # A submitted write releases its own slot on completion.
                if not submitted: self._slots.release()
        except Exception:
            self.base._record(errors=1)
            return False

    def finish(self):
        with self._lock:
            owner=not self._closed
            self._closed=True
        if owner:
            try: self._executor.shutdown(wait=True)
            except Exception: self.base._record(errors=1)
            finally: self._finished.set()
        else:
            self._finished.wait()

    def flush(self):
        """Wait for accepted publications without closing the writer."""
        with self._lock: pending=list(self._pending.values())
        for future in pending: self._wait(future)
