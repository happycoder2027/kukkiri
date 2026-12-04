"""Lossless, bounded checkpoint trees backed by checksummed numeric .npy files.

Descriptors are JSON-safe; no pickle, executable Python objects or paths supplied
by the descriptor are deserialized. Tuple dictionary keys retain their types.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import uuid

import numpy as np


SCHEMA=1
_MAX_METADATA=2<<20
_MAX_HEADER=16<<10
_MAX_ARRAYS=1024
_MAX_NODES=100000
_MAX_DEPTH=64
_DEFAULT_BYTES=256<<20
_FILE=re.compile(r"state-[0-9a-f]{32}-[0-9]{6}\.npy\Z")
_SHA=re.compile(r"[0-9a-f]{64}\Z")


def _safe_directory(directory,*,create=False):
    path=Path(directory).expanduser().absolute()
    for part in (path,*path.parents):
        if part.is_symlink() or (getattr(part,"is_junction",lambda:False)()):
            raise ValueError("Checkpoint paths must not traverse symbolic links")
    if create: path.mkdir(parents=True,exist_ok=True)
    if not path.is_dir(): raise ValueError("Checkpoint directory does not exist")
    return path


def _budget(value):
    if not isinstance(value,int) or isinstance(value,bool) or value<0:
        raise ValueError("Invalid checkpoint byte budget")
    return value


@contextmanager
def _open_array(path):
    """Refuse reparse points; use no-follow or file-identity checks on Windows."""
    _safe_directory(path.parent)
    before=path.lstat()
    if (not stat.S_ISREG(before.st_mode) or getattr(before,"st_file_attributes",0)&getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0)):
        raise ValueError("Checkpoint array must not be a symbolic link")
    handle=os.open(path,os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0))
    with os.fdopen(handle,"rb") as stream:
        after=os.fstat(stream.fileno())
        if (before.st_dev,before.st_ino)!=(after.st_dev,after.st_ino):
            raise ValueError("Checkpoint array changed while opening")
        yield stream


def _json_size(value):
    try: return len(json.dumps(value,separators=(",",":"),allow_nan=False).encode("utf-8"))
    except (TypeError,ValueError,RecursionError,OverflowError) as error:
        raise ValueError("Invalid checkpoint metadata") from error


def _dtype(value):
    if not isinstance(value,str) or len(value)>32: raise ValueError("Invalid checkpoint array dtype")
    try: dtype=np.dtype(value)
    except TypeError as error: raise ValueError("Invalid checkpoint array dtype") from error
    if dtype.hasobject or dtype.fields or dtype.subdtype or dtype.kind not in "buif":
        raise ValueError("Checkpoint arrays must contain numeric scalars")
    return dtype


def _shape(value):
    if not isinstance(value,(tuple,list)) or len(value)>16 or any(not isinstance(v,int) or isinstance(v,bool) or v<0 for v in value):
        raise ValueError("Invalid checkpoint array shape")
    return tuple(value)


def write_state(directory,state,*,max_bytes=_DEFAULT_BYTES):
    """Atomically publish array files and return a JSON-safe state descriptor."""
    max_bytes=_budget(max_bytes)
    arrays=[]; total=0; nodes=0
    token=uuid.uuid4().hex
    def encode(value,depth=0,*,key=False):
        nonlocal total,nodes
        nodes+=1
        if depth>_MAX_DEPTH or nodes>_MAX_NODES: raise ValueError("Checkpoint tree is too complex")
        if isinstance(value,np.generic): value=value.item()
        if isinstance(value,str) and len(value)>_MAX_METADATA: raise ValueError("Checkpoint metadata is too large")
        if value is None or isinstance(value,(bool,str,int)): return value
        if isinstance(value,float):
            if not math.isfinite(value): raise ValueError("Checkpoint scalars must be finite")
            return value
        if isinstance(value,tuple): return {"t":"tuple","v":[encode(v,depth+1,key=key) for v in value]}
        if key: raise ValueError("Checkpoint dictionary keys must be scalars or tuples")
        if isinstance(value,list): return {"t":"list","v":[encode(v,depth+1) for v in value]}
        if isinstance(value,dict):
            return {"t":"dict","v":[[encode(k,depth+1,key=True),encode(v,depth+1)] for k,v in value.items()]}
        if isinstance(value,np.ndarray):
            _dtype(value.dtype.str); _shape(value.shape)
            if len(arrays)>=_MAX_ARRAYS or total+value.nbytes>max_bytes:
                raise ValueError("Checkpoint arrays exceed byte budget")
            index=len(arrays); total+=value.nbytes
            arrays.append(np.array(value,copy=True,order="C"))
            return {"t":"array","i":index}
        raise ValueError("Unsupported checkpoint value")
    tree=encode(state)
    provisional={"schema":SCHEMA,"tree":tree,"arrays":[{"file":f"state-{token}-{i:06}.npy","shape":list(a.shape),"dtype":a.dtype.str,"nbytes":a.nbytes}
                                                       for i,a in enumerate(arrays)]}
    if _json_size(provisional)+128*len(arrays)>_MAX_METADATA: raise ValueError("Checkpoint metadata is too large")
    root=_safe_directory(directory,create=True)
    written=[]; temporary=None
    try:
        for array,record in zip(arrays,provisional["arrays"]):
            destination=root/record["file"]
            with tempfile.NamedTemporaryFile(mode="w+b",prefix=".state-",suffix=".tmp",dir=root,delete=False) as stream:
                temporary=Path(stream.name)
                np.lib.format.write_array(stream,array,version=(1,0),allow_pickle=False)
                stream.flush(); os.fsync(stream.fileno())
                size=stream.tell(); stream.seek(0); checksum=hashlib.sha256()
                for chunk in iter(lambda:stream.read(1<<20),b""): checksum.update(chunk)
            os.replace(temporary,destination); temporary=None; written.append(destination)
            record.update(size=size,sha256=checksum.hexdigest())
        if hasattr(os,"O_DIRECTORY"):
            handle=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
            try: os.fsync(handle)
            finally: os.close(handle)
        return provisional
    except Exception:
        for path in written:
            try: path.unlink(missing_ok=True)
            except OSError: pass
        raise
    finally:
        if temporary is not None:
            try: temporary.unlink(missing_ok=True)
            except OSError: pass


class _ArrayRef:
    def __init__(self,index): self.index=index


def read_state(directory,descriptor,max_bytes=_DEFAULT_BYTES):
    """Validate all bounds/headers before loading any array; reject corruption."""
    max_bytes=_budget(max_bytes)
    if (not isinstance(descriptor,dict) or set(descriptor)!={"schema","tree","arrays"}
            or type(descriptor["schema"]) is not int or descriptor["schema"]!=SCHEMA):
        raise ValueError("Invalid checkpoint descriptor")
    records=descriptor["arrays"]
    if not isinstance(records,list) or len(records)>_MAX_ARRAYS: raise ValueError("Invalid checkpoint array table")
    nodes=0; used=set()
    def decode(value,depth=0,*,key=False):
        nonlocal nodes
        nodes+=1
        if depth>_MAX_DEPTH or nodes>_MAX_NODES: raise ValueError("Checkpoint tree is too complex")
        if isinstance(value,str) and len(value)>_MAX_METADATA: raise ValueError("Checkpoint metadata is too large")
        if value is None or isinstance(value,(bool,str,int)): return value
        if isinstance(value,float):
            if not math.isfinite(value): raise ValueError("Checkpoint scalars must be finite")
            return value
        if not isinstance(value,dict): raise ValueError("Invalid checkpoint node")
        kind=value.get("t")
        if kind=="array":
            index=value.get("i")
            if key or set(value)!={"t","i"} or not isinstance(index,int) or isinstance(index,bool) or not 0<=index<len(records) or index in used:
                raise ValueError("Invalid checkpoint array reference")
            used.add(index)
            return _ArrayRef(index)
        if kind not in ("tuple","list","dict") or set(value)!={"t","v"} or not isinstance(value["v"],list):
            raise ValueError("Invalid checkpoint container")
        if kind=="tuple": return tuple(decode(v,depth+1,key=key) for v in value["v"])
        if key: raise ValueError("Invalid checkpoint dictionary key")
        if kind=="list": return [decode(v,depth+1) for v in value["v"]]
        result={}
        for pair in value["v"]:
            if not isinstance(pair,list) or len(pair)!=2: raise ValueError("Invalid checkpoint dictionary")
            k=decode(pair[0],depth+1,key=True)
            if k in result: raise ValueError("Duplicate checkpoint dictionary key")
            result[k]=decode(pair[1],depth+1)
        return result
    tree=decode(descriptor["tree"])
    if _json_size(descriptor)>_MAX_METADATA: raise ValueError("Checkpoint metadata is too large")
    if used!=set(range(len(records))): raise ValueError("Unused checkpoint array entry")
    total=0; names=set(); checked=[]
    root=_safe_directory(directory)
    for record in records:
        if not isinstance(record,dict) or set(record)!={"file","shape","dtype","nbytes","size","sha256"}:
            raise ValueError("Invalid checkpoint array record")
        name=record["file"]
        if not isinstance(name,str) or not _FILE.fullmatch(name) or name in names:
            raise ValueError("Unsafe checkpoint array filename")
        names.add(name); dtype=_dtype(record["dtype"]); shape=_shape(record["shape"])
        size=record["size"]; count=math.prod(shape)*dtype.itemsize
        if (not isinstance(record["nbytes"],int) or isinstance(record["nbytes"],bool) or record["nbytes"]!=count
                or not isinstance(size,int) or isinstance(size,bool) or not count+10<=size<=count+10+_MAX_HEADER
                or not isinstance(record["sha256"],str) or not _SHA.fullmatch(record["sha256"])):
            raise ValueError("Invalid checkpoint array size/checksum")
        total+=count
        if total>max_bytes: raise ValueError("Checkpoint arrays exceed byte budget")
        path=root/name
        if path.is_symlink(): raise ValueError("Checkpoint array must not be a symbolic link")
        try:
            with _open_array(path) as stream:
                info=os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size!=size: raise ValueError("Invalid checkpoint array file size")
                prefix=stream.read(10)
                if len(prefix)!=10 or prefix[:8]!=b"\x93NUMPY\x01\x00": raise ValueError("Invalid checkpoint npy version")
                length=struct.unpack("<H",prefix[8:])[0]
                if not 0<length<=_MAX_HEADER or 10+length+count!=size: raise ValueError("Invalid checkpoint npy size")
                raw_header=stream.read(length)
                header=ast.literal_eval(raw_header.decode("latin1").strip())
                if (not isinstance(header,dict) or set(header)!={"descr","fortran_order","shape"}
                        or header["fortran_order"] is not False or _dtype(header["descr"])!=dtype
                        or _shape(header["shape"])!=shape):
                    raise ValueError("Checkpoint npy metadata mismatch")
                checked.append((path,record,shape,dtype,prefix+raw_header))
        except (OSError,SyntaxError,TypeError,OverflowError) as error:
            raise ValueError("Invalid checkpoint array file") from error
    arrays=[]
    for path,record,shape,dtype,header in checked:
        if path.is_symlink(): raise ValueError("Checkpoint array must not be a symbolic link")
        try:
            with _open_array(path) as stream:
                if stream.read(len(header))!=header or os.fstat(stream.fileno()).st_size!=record["size"]:
                    raise ValueError("Checkpoint changed while loading")
                array=np.empty(shape,dtype=dtype,order="C")
                target=memoryview(array).cast("B") if array.nbytes else memoryview(b"")
                offset=0
                while offset<len(target):
                    read=stream.readinto(target[offset:])
                    if not read: raise ValueError("Truncated checkpoint array")
                    offset+=read
                checksum=hashlib.sha256(header); checksum.update(target)
                if stream.read(1) or checksum.hexdigest()!=record["sha256"]:
                    raise ValueError("Checkpoint array checksum mismatch")
                arrays.append(array)
        except OSError as error:
            raise ValueError("Invalid checkpoint array file") from error
    def materialize(value):
        if isinstance(value,_ArrayRef): return arrays[value.index]
        if isinstance(value,tuple): return tuple(materialize(v) for v in value)
        if isinstance(value,list): return [materialize(v) for v in value]
        if isinstance(value,dict): return {k:materialize(v) for k,v in value.items()}
        return value
    return materialize(tree)
