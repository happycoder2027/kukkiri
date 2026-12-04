"""Checkpoint continuation and corruption tests use generated CPU arrays only."""
import copy,json,os
from pathlib import Path

import numpy as np
import pytest
import torch

from kukkiri.checkpoint_state import read_state,write_state
from kukkiri.temporal import TemporalStabilizer


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","-1")
    monkeypatch.setenv("KUKKIRI_DEVICE","cpu")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)


BASE=np.random.default_rng(77).integers(10,230,(64,96,3),dtype=np.uint8)


def guide(fi): return np.roll(BASE,fi,axis=1).copy()


def normal_frame(stabilizer,fi):
    stabilizer.begin_frame(fi,guide(fi))
    rect=(10+fi,15,34+fi,35)
    pixels=torch.full((3,20,24),80.+fi*7)
    alpha=torch.ones((1,20,24)); alpha[:,:,:2]=.5
    return stabilizer.apply(11,pixels,alpha,rect).clone()


def object_frame(stabilizer,fi):
    stabilizer.begin_frame(fi,guide(fi))
    if 4<=fi<=6: return None
    rect=(20+fi,20,40+fi,40)
    pixels=torch.full((3,20,20),90.+fi*7)
    alpha=torch.ones((1,20,20))
    if fi==3: alpha[:,:,:13]=0
    return stabilizer.apply_object(("A",(0,1)),pixels,alpha,rect,rect,30).clone()


def assert_tree_equal(a,b):
    if isinstance(a,np.ndarray): np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert list(a)==list(b)
        for key in a: assert_tree_equal(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b): assert_tree_equal(x,y)
    else: assert a==b


def populated():
    stabilizer=TemporalStabilizer(.8,max_history_bytes=1<<20)
    for fi in range(4): normal_frame(stabilizer,fi)
    return stabilizer


def test_nested_tuple_keys_numeric_arrays_and_json_descriptor_round_trip(tmp_path,monkeypatch):
    state={("object",("A",2)):[np.arange(24,dtype=np.float32).reshape(4,2,3),None,True],
           8:{None:(np.zeros((0,3),np.uint8),np.array(3,dtype=np.int64),"name")}}
    descriptor=write_state(tmp_path,state)
    assert json.loads(json.dumps(descriptor))==descriptor
    monkeypatch.setattr(np,"load",lambda *args,**kwargs:pytest.fail("No pickle-capable numpy load is needed"))
    assert_tree_equal(state,read_state(tmp_path,descriptor))


def test_motion_history_continues_exactly_after_disk_checkpoint(tmp_path):
    original=populated()
    state=original.export_state()
    assert state["history"][0][3].dtype==np.float32
    descriptor=write_state(tmp_path,state)
    restored=TemporalStabilizer(.2).load_state(read_state(tmp_path,descriptor),device="cpu")
    assert restored.indices is None and restored.flow is None and not restored.fields
    assert_tree_equal(state,restored.export_state())
    for fi in range(4,10): torch.testing.assert_close(normal_frame(restored,fi),normal_frame(original,fi),rtol=0,atol=0)
    for key in ("blended_region_frames","history_drops","scene_resets"):
        assert restored.stats[key]==original.stats[key]


def test_hidden_object_reference_and_metadata_continue_exactly(tmp_path):
    original=TemporalStabilizer(.9,max_history_bytes=1<<20)
    for fi in range(7): object_frame(original,fi)
    state=original.export_state()
    assert any(key[0]=="object-reference" for key in state["object_limits"])
    restored=TemporalStabilizer(.9).load_state(read_state(tmp_path,write_state(tmp_path,state)))
    for fi in range(7,12): torch.testing.assert_close(object_frame(restored,fi),object_frame(original,fi),rtol=0,atol=0)
    assert restored.stats["object_gap_reuses"]==original.stats["object_gap_reuses"]>=1
    assert restored.object_limits==original.object_limits
    assert restored.object_boxes==original.object_boxes and restored.object_areas==original.object_areas


def test_snapshot_copies_pixels_and_waits_for_history_events():
    stabilizer=populated(); calls=[]
    key,next_value=next(iter(stabilizer.history.items()))
    class Event:
        def synchronize(self): calls.append(True)
    frame,rect,data,_=next_value
    stabilizer.history[key]=(frame,rect,data,Event())
    state=stabilizer.export_state()
    assert calls==[True]
    state["history"][0][3][:]=0; state["gray"][:]=0
    assert data.any() and stabilizer.gray.any()
    second=stabilizer.export_state(); restored=TemporalStabilizer(.8).load_state(second)
    second["history"][0][3][:]=0
    assert restored.history[key][2].any() and restored.history[key][3] is None


def test_history_lru_order_and_future_eviction_are_preserved():
    original=TemporalStabilizer(.8,max_history_bytes=2048)
    original.begin_frame(0,guide(0)); rect=(10,10,18,18)
    for key in (1,2,1): original.apply(key,torch.full((3,8,8),100.),torch.ones((1,8,8)),rect)
    assert list(original.history)==[2,1]
    restored=TemporalStabilizer(.8,max_history_bytes=2048).load_state(original.export_state())
    for stabilizer in (original,restored): stabilizer.apply(3,torch.full((3,8,8),110.),torch.ones((1,8,8)),rect)
    assert list(original.history)==list(restored.history)==[1,3]
    assert original.history_bytes==restored.history_bytes==2048


@pytest.mark.parametrize("damage",["truncated","payload","header"])
def test_array_corruption_is_rejected(tmp_path,damage):
    descriptor=write_state(tmp_path,{"pixels":np.ones((4,20,20),np.float32)})
    record=descriptor["arrays"][0]; path=tmp_path/record["file"]; data=bytearray(path.read_bytes())
    if damage=="truncated": data=data[:-1]
    elif damage=="payload": data[-1]^=1
    else: data[0]=0
    path.write_bytes(data)
    with pytest.raises(ValueError): read_state(tmp_path,descriptor)


def test_all_bounds_and_headers_are_checked_before_allocating_any_arrays(tmp_path,monkeypatch):
    descriptor=write_state(tmp_path,[np.ones((4,2,3),np.float32),np.ones((4,2,3),np.float32)])
    descriptor["arrays"][1]["shape"]=[4,1,6]
    monkeypatch.setattr(np,"empty",lambda *args,**kwargs:pytest.fail("Header validation must precede allocation"))
    with pytest.raises(ValueError,match="metadata mismatch"): read_state(tmp_path,descriptor)


def test_budget_unsafe_paths_duplicate_refs_and_object_arrays_are_rejected(tmp_path):
    descriptor=write_state(tmp_path,[np.ones((4,2,3),np.float32)])
    with pytest.raises(ValueError,match="byte budget"): read_state(tmp_path,descriptor,max_bytes=3)
    unsafe=copy.deepcopy(descriptor); unsafe["arrays"][0]["file"]="../outside.npy"
    with pytest.raises(ValueError,match="Unsafe"): read_state(tmp_path,unsafe)
    duplicates=copy.deepcopy(descriptor); duplicates["tree"]["v"].append({"t":"array","i":0})
    with pytest.raises(ValueError,match="reference"): read_state(tmp_path,duplicates)
    with pytest.raises(ValueError): write_state(tmp_path,{"bad":np.array([object()],object)})
    with pytest.raises(ValueError,match="byte budget"): write_state(tmp_path,np.ones(100,np.uint8),max_bytes=3)
    bad_schema=copy.deepcopy(descriptor); bad_schema["schema"]=True
    with pytest.raises(ValueError,match="descriptor"): read_state(tmp_path,bad_schema)
    with pytest.raises(ValueError,match="metadata"): write_state(tmp_path,{"large":"x"*(2<<20)})


def test_symlinked_array_and_directory_are_rejected(tmp_path):
    directory=tmp_path/"real"; descriptor=write_state(directory,np.ones(3,np.uint8))
    path=directory/descriptor["arrays"][0]["file"]; outside=tmp_path/"outside.npy"
    outside.write_bytes(path.read_bytes()); path.unlink()
    try: path.symlink_to(outside)
    except OSError: pytest.skip("Symbolic link permission unavailable")
    with pytest.raises(ValueError,match="symbolic links?"): read_state(directory,descriptor)
    link=tmp_path/"directory-link"; link.symlink_to(directory,target_is_directory=True)
    with pytest.raises(ValueError,match="symbolic links?"): write_state(link,np.ones(3,np.uint8))


def test_write_fsyncs_and_failed_publication_preserves_existing_states(tmp_path,monkeypatch):
    descriptor=write_state(tmp_path,np.ones(3,np.uint8))
    original={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    calls=[]; fsync=os.fsync
    def synchronized(handle): calls.append(handle); return fsync(handle)
    monkeypatch.setattr(os,"fsync",synchronized)
    replace=os.replace
    def fail(*args): raise OSError("generated publication failure")
    monkeypatch.setattr(os,"replace",fail)
    with pytest.raises(OSError): write_state(tmp_path,np.ones(4,np.uint8))
    assert calls and {p.name:p.read_bytes() for p in tmp_path.iterdir()}==original
    monkeypatch.setattr(os,"replace",replace)
    np.testing.assert_array_equal(read_state(tmp_path,descriptor),np.ones(3,np.uint8))


@pytest.mark.parametrize("damage",["budget","history-bytes","future","dtype","alpha","rect","guide","object-map","statistics"])
def test_invalid_temporal_state_is_rejected_transactionally(damage):
    original=populated(); before=original.export_state(); state=copy.deepcopy(before)
    if damage=="budget": state["max_history_bytes"]=2**40
    elif damage=="history-bytes": state["history_bytes"]+=1
    elif damage=="future":
        key,frame,rect,data=state["history"][0]; state["history"][0]=(key,state["fi"]+1,rect,data)
    elif damage=="dtype":
        key,frame,rect,data=state["history"][0]; state["history"][0]=(key,frame,rect,data.astype(np.float64))
    elif damage=="alpha": state["history"][0][3][3,0,0]=2
    elif damage=="rect":
        key,frame,rect,data=state["history"][0]; state["history"][0]=(key,frame,(-1,0,10,10),data)
    elif damage=="guide": state["gray"]=state["gray"].astype(np.float32)
    elif damage=="object-map": state["object_limits"]["missing"]=3
    else: state["stats"]["guide_s"]=float("nan")
    with pytest.raises(ValueError): original.load_state(state)
    assert_tree_equal(original.export_state(),before)


def test_empty_cleared_state_and_custom_guide_budget_round_trip(tmp_path):
    stabilizer=TemporalStabilizer(.8,max_history_bytes=2048,max_guide_pixels=512)
    stabilizer.begin_frame(0,guide(0)); stabilizer.clear()
    restored=TemporalStabilizer(.1).load_state(read_state(tmp_path,write_state(tmp_path,stabilizer.export_state())))
    assert restored.fi is None and restored.hw==(64,96) and not restored.history
    assert restored.max_guide_pixels==512 and restored.max_history_bytes==2048
    normal_frame(restored,1)
    assert restored.gray.shape==(18,28)
