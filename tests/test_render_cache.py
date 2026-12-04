"""Cache storage tests use only generated arrays and temporary files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,struct,zlib

import numpy as np
import pytest
import torch

from kukkiri import render_cache as cache


def pixels(seed=1):
    return np.random.default_rng(seed).integers(0,256,(3,24,32,3),dtype=np.uint8)


def key(value=1): return hashlib.sha256(str(value).encode()).hexdigest()


def test_lossless_roundtrip_is_writable_and_does_not_modify_cached_data(tmp_path):
    store=cache.ClipCache(tmp_path)
    data=pixels()
    assert store.put(key(),data)
    result=store.get(key(),data.shape)
    np.testing.assert_array_equal(result,data)
    result[:]=0
    np.testing.assert_array_equal(store.get(key()),data)
    assert store.stats["hits"]==2 and store.stats["writes"]==1 and store.stats["bytes"]>0


def test_keys_cover_inputs_shape_dtype_references_and_settings():
    data=pixels()
    a=cache.make_key({"weights":"one"},[data,None],{"route":"kiyo","rect":[0,0,32,24]})
    assert a==cache.make_key({"weights":"one"},[data.copy(),None],{"rect":[0,0,32,24],"route":"kiyo"})
    variants=[cache.make_key({"weights":"two"},[data,None],{"route":"kiyo","rect":[0,0,32,24]}),
              cache.make_key({"weights":"one"},[data[::-1],None],{"route":"kiyo","rect":[0,0,32,24]}),
              cache.make_key({"weights":"one"},[data.astype(np.float32),None],{"route":"kiyo","rect":[0,0,32,24]}),
              cache.make_key({"weights":"one"},[data,data[:1]],{"route":"kiyo","rect":[0,0,32,24]}),
              cache.make_key({"weights":"one"},[data,None],{"route":"kiyo","rect":[1,0,33,24]})]
    assert len(set([a]+variants))==6
    tensor=torch.from_numpy(data.copy())
    t=cache.make_key({},[tensor],{})
    assert t==cache.make_key({},[data],{})
    assert t==cache.make_key({},[tensor.clone()],{})
    tensor[0,0,0,0]^=1
    assert t!=cache.make_key({},[tensor],{})
    assert cache.make_key({},[torch.tensor(3.)],{})==cache.make_key({},[torch.tensor(3.)],{})
    assert cache.make_key({},[torch.ones(3,dtype=torch.bfloat16)],{})
    with pytest.raises(ValueError): cache.make_key({},[np.array([object()],object)],{})


@pytest.mark.parametrize("damage",["header","truncated","payload","sha256","bomb"])
def test_corruption_and_unbounded_payloads_are_misses(tmp_path,damage):
    store=cache.ClipCache(tmp_path)
    assert store.put(key(),pixels())
    path=next(tmp_path.glob("*.kclip")); original=path.read_bytes()
    n=struct.unpack("<I",original[8:12])[0]
    header=json.loads(original[12:12+n]); compressed=original[12+n:]
    if damage=="header": broken=b"bad"+original[3:]
    elif damage=="truncated": broken=original[:-3]
    elif damage=="payload": broken=original+b"trailing bytes"
    else:
        if damage=="sha256": header["sha256"]="0"*64
        else: header["shape"]=[3,4096,4096,3]; header["raw_bytes"]=10**12
        encoded=json.dumps(header).encode()
        broken=original[:8]+struct.pack("<I",len(encoded))+encoded+compressed
    path.write_bytes(broken)
    assert store.get(key()) is None
    assert store.stats["errors"]==1 and store.stats["misses"]==1
    assert not path.exists()


def test_expected_shape_mismatch_is_a_miss_without_deleting_valid_entry(tmp_path):
    store=cache.ClipCache(tmp_path)
    data=pixels(); store.put(key(),data)
    assert store.get(key(),(2,24,32,3)) is None
    np.testing.assert_array_equal(store.get(key(),data.shape),data)


def test_quota_evicts_least_recently_used_and_rejects_oversized_entries(tmp_path):
    seed=cache.ClipCache(tmp_path)
    assert seed.put(key(1),pixels(1))
    entry_size=next(tmp_path.glob("*.kclip")).stat().st_size
    store=cache.ClipCache(tmp_path,max_bytes=entry_size*2+50)
    assert store.put(key(2),pixels(2))
    os.utime(store._path(key(1)),ns=(1,1))
    assert store.get(key(1)) is not None
    os.utime(store._path(key(2)),ns=(2,2))
    assert store.put(key(3),pixels(3))
    assert store.get(key(2)) is None
    assert store.get(key(1)) is not None and store.get(key(3)) is not None
    assert store.stats["evictions"]==1 and store.stats["bytes"]<=store.max_bytes
    tiny=cache.ClipCache(tmp_path/"tiny",max_bytes=10)
    assert not tiny.put(key(),pixels()) and not tiny.root.exists()


def test_threads_and_independent_instances_share_atomic_storage(tmp_path):
    def task(index):
        store=cache.ClipCache(tmp_path)
        assert store.put(key(index%3),pixels(index%3))
        result=store.get(key(index%3))
        np.testing.assert_array_equal(result,pixels(index%3))
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(task,range(16)))
    assert len(list(tmp_path.glob("*.kclip")))==3
    assert not list(tmp_path.glob("*.tmp"))


def test_processes_can_publish_and_read_the_same_entry(tmp_path):
    import subprocess,sys
    script="""
from pathlib import Path
import hashlib,sys,numpy as np
from kukkiri.render_cache import ClipCache
store=ClipCache(Path(sys.argv[1]))
key=hashlib.sha256(b'process collision').hexdigest()
array=np.random.default_rng(7).integers(0,256,(3,24,32,3),dtype=np.uint8)
for _ in range(4):
    assert store.put(key,array)
    np.testing.assert_array_equal(store.get(key,array.shape),array)
"""
    processes=[subprocess.Popen([sys.executable,"-c",script,str(tmp_path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
               for _ in range(3)]
    for process in processes:
        out,err=process.communicate(timeout=30)
        assert process.returncode==0,(out,err)
    assert len(list(tmp_path.glob("*.kclip")))==1 and not list(tmp_path.glob("*.tmp"))


def test_clear_preserves_unrelated_files_and_directories(tmp_path):
    store=cache.ClipCache(tmp_path)
    store.put(key(),pixels())
    keep=tmp_path/"personal.txt"; keep.write_text("unrelated")
    nested=tmp_path/"nested"; nested.mkdir(); (nested/"data.kclip").write_bytes(b"unrelated")
    (tmp_path/"not-a-cache.kclip").write_bytes(b"unrelated")
    assert store.clear()==1 and store.stats["bytes"]==0
    assert keep.read_text()=="unrelated" and (nested/"data.kclip").exists()
    assert (tmp_path/"not-a-cache.kclip").read_bytes()==b"unrelated"


def test_unavailable_root_and_invalid_entries_do_not_break_rendering(tmp_path):
    root=tmp_path/"file"; root.write_text("not a directory")
    store=cache.ClipCache(root)
    assert not store.put(key(),pixels())
    assert store.get(key()) is None
    assert store.clear()==0 and root.read_text()=="not a directory"
    valid=cache.ClipCache(tmp_path/"valid")
    assert not valid.put("../escape",pixels())
    assert valid.get("../escape") is None
    assert not valid.put(key(),pixels().astype(np.float32))
    assert not (tmp_path/"escape").exists()


def test_failed_atomic_write_preserves_existing_entry_and_cleans_temporary(tmp_path,monkeypatch):
    store=cache.ClipCache(tmp_path)
    original=pixels(1)
    assert store.put(key(),original)
    def fail(*args): raise OSError("generated disk failure")
    monkeypatch.setattr(os,"replace",fail)
    assert not store.put(key(),pixels(2))
    np.testing.assert_array_equal(store.get(key()),original)
    assert not list(tmp_path.glob("*.tmp"))


def test_default_cache_root_honors_explicit_override(tmp_path,monkeypatch):
    monkeypatch.setenv("KUKKIRI_RENDER_CACHE_DIR",str(tmp_path/"selected"))
    assert cache.default_dir()==tmp_path/"selected"
    assert cache.default_dir(tmp_path/'generated.mp4')==tmp_path/'selected'


def test_source_cache_is_beside_source_and_separates_extensions_without_opening_files(tmp_path,monkeypatch):
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    source=tmp_path/'generated.mp4'
    assert cache.default_dir(source)==tmp_path/'generated.mp4.kukkiri-cache'
    assert cache.default_dir(source)!=cache.default_dir(tmp_path/'generated.mkv')
    assert not source.exists() and not cache.default_dir(source).exists()


def test_lowered_quota_and_abandoned_writes_are_cleaned_on_next_access(tmp_path):
    store=cache.ClipCache(tmp_path)
    store.put(key(1),pixels(1)); store.put(key(2),pixels(2))
    first=store._path(key(1)); os.utime(first,ns=(1,1))
    size=store._path(key(2)).stat().st_size
    abandoned=tmp_path/f".kukkiri-v1-{key(3)}-oldwrite.tmp"
    abandoned.write_bytes(b"interrupted write")
    small=cache.ClipCache(tmp_path,max_bytes=size+5)
    assert small.get(key(2)) is not None
    assert small.stats["bytes"]<=small.max_bytes and not first.exists() and not abandoned.exists()


def test_entropy_gate_uses_raw_for_noise_and_zlib_for_compressible_pixels(tmp_path,monkeypatch):
    store=cache.ClipCache(tmp_path)
    compressed_sizes=[]; compress=zlib.compress
    def measured(value,**kwargs): compressed_sizes.append(len(value)); return compress(value,**kwargs)
    monkeypatch.setattr(zlib,"compress",measured)
    random=np.random.default_rng(29).integers(0,256,(4,512,512,3),dtype=np.uint8)
    assert store.put(key(1),random)
    assert compressed_sizes==[64*1024]  # No full noisy clip compression.
    path=store._path(key(1)); data=path.read_bytes(); length=struct.unpack("<I",data[8:12])[0]
    assert json.loads(data[12:12+length])["codec"]=="raw"
    assert len(data)==12+length+random.nbytes
    np.testing.assert_array_equal(store.get(key(1),random.shape),random)
    zeros=np.zeros_like(random)
    assert store.put(key(2),zeros)
    data=store._path(key(2)).read_bytes(); length=struct.unpack("<I",data[8:12])[0]
    assert json.loads(data[12:12+length])["codec"]=="zlib"
    assert len(data)<random.nbytes//10
    np.testing.assert_array_equal(store.get(key(2)),zeros)


def test_older_implicit_zlib_entries_remain_readable(tmp_path):
    store=cache.ClipCache(tmp_path)
    array=np.zeros((3,24,32,3),np.uint8)
    store.put(key(),array)
    path=store._path(key()); data=path.read_bytes(); length=struct.unpack("<I",data[8:12])[0]
    header=json.loads(data[12:12+length]); assert header.pop("codec")=="zlib"
    encoded=json.dumps(header).encode()
    path.write_bytes(data[:8]+struct.pack("<I",len(encoded))+encoded+data[12+length:])
    np.testing.assert_array_equal(store.get(key(),array.shape),array)


def test_unknown_codecs_are_rejected_without_pixel_allocation(tmp_path,monkeypatch):
    store=cache.ClipCache(tmp_path); store.put(key(),pixels())
    path=store._path(key()); data=path.read_bytes(); length=struct.unpack("<I",data[8:12])[0]
    header=json.loads(data[12:12+length]); header["codec"]="pickle"
    encoded=json.dumps(header).encode()
    path.write_bytes(data[:8]+struct.pack("<I",len(encoded))+encoded+data[12+length:])
    def forbidden(*a,**kw): pytest.fail("Invalid codec must not allocate a pixel array")
    monkeypatch.setattr(np,"frombuffer",forbidden)
    assert store.get(key()) is None and not path.exists()


def test_async_publication_owns_pixels_and_get_waits_for_pending_key(tmp_path,monkeypatch):
    import threading
    base=cache.ClipCache(tmp_path); async_store=cache.AsyncClipCache(base)
    entered=threading.Event(); release=threading.Event(); put=base.put
    def held(*args): entered.set(); assert release.wait(3); return put(*args)
    monkeypatch.setattr(base,"put",held)
    array=pixels(); expected=array.copy()
    assert async_store.put(key(),array) and entered.wait(3)
    array[:]=0
    with ThreadPoolExecutor(max_workers=1) as pool:
        result=pool.submit(async_store.get,key(),expected.shape)
        assert not result.done()
        release.set()
        np.testing.assert_array_equal(result.result(timeout=3),expected)
    async_store.finish(); async_store.finish()
    assert async_store.root==base.root and async_store.stats["writes"]==1
    assert not async_store.put(key(2),pixels(2))


def test_async_queue_is_bounded_and_finish_drains_all_accepted_writes(tmp_path,monkeypatch):
    import threading
    base=cache.ClipCache(tmp_path); async_store=cache.AsyncClipCache(base,max_pending=2)
    entered=threading.Event(); release=threading.Event(); put=base.put
    def held(*args): entered.set(); assert release.wait(3); return put(*args)
    monkeypatch.setattr(base,"put",held)
    assert async_store.put(key(1),pixels(1)) and entered.wait(3)
    assert async_store.put(key(2),pixels(2))
    third_entered=threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def third(): third_entered.set(); return async_store.put(key(3),pixels(3))
        result=pool.submit(third)
        assert third_entered.wait(3) and not result.done()
        release.set()
        assert result.result(timeout=3)
    async_store.finish()
    assert base.stats["writes"]==3
    for i in (1,2,3): np.testing.assert_array_equal(base.get(key(i)),pixels(i))


def test_async_worker_exceptions_are_fail_soft_and_finish_is_concurrent_safe(tmp_path,monkeypatch):
    base=cache.ClipCache(tmp_path); async_store=cache.AsyncClipCache(base)
    def fail(*a,**kw): raise OSError("generated cache disk failure")
    monkeypatch.setattr(base,"put",fail)
    assert async_store.put(key(),pixels())
    with ThreadPoolExecutor(max_workers=3) as pool: list(pool.map(lambda unused:async_store.finish(),range(3)))
    assert async_store.get(key()) is None and base.stats["errors"]==1
    assert not async_store.put(key(),pixels())
