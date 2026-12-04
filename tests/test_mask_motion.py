import copy
import numpy as np
import pytest

from kukkiri import mask_review as masks,mask_motion as motion


@pytest.fixture
def project(tmp_path):
    src=tmp_path/"generated-motion-metadata.mp4"
    src.write_bytes(b"generated metadata only")
    p=masks.new_project(src,96,64,6.,16)
    ring=np.zeros((64,96),bool); ring[10:30,10:30]=True; ring[15:25,15:25]=False
    p["regions"]=[{"id":"auto-ring","label":"mosaic","enabled":True,"start":0,"end":0,
                   "samples":{"0":{"box":[10/96,10/64,30/96,30/64],"mask":masks.pack_mask(ring)}},"keyframes":[]}]
    p["original_masks"]=masks.original_snapshot(p)
    return p


def animated(p):
    r=p["regions"][0]
    motion.add(r,0,(64,96))
    key=dict(r["motion_keys"]["0"],box=[40/96,20/64,80/96,60/64])
    motion.set_key(r,10,key)
    return r


def test_position_and_size_interpolate_without_filling_mask_holes(project):
    r=animated(project)
    assert len(r["motion_keys"])==2
    d=masks.region_at(r,5,(64,96))
    assert d.box==(25,15,55,45)
    assert d.mask[16,26] and not d.mask[30,40]
    assert d.erase_mask[30,40]
    assert masks.region_at(r,11,(64,96)) is None
    masks.validate(project)


def test_intermediate_key_edits_change_neighbouring_tweens_and_can_be_removed(project):
    r=animated(project)
    before=masks.region_at(r,2,(64,96)).box
    motion.add(r,5,(64,96))
    motion.set_key(r,5,dict(r["motion_keys"]["5"],box=[50/96,5/64,70/96,25/64]))
    assert masks.region_at(r,2,(64,96)).box!=before
    motion.remove(r,5)
    assert masks.region_at(r,2,(64,96)).box==before


def test_motion_keys_keep_drawing_history_when_added_or_interpolated(project):
    r=project["regions"][0]
    patch=np.zeros((64,96),bool); patch[20:24,32:36]=True
    masks.apply_correction(r,0,patch,np.zeros_like(patch),(64,96))
    motion.add(r,0,(64,96))
    a,_=masks.carry_correction(r,0,(64,96))
    np.testing.assert_array_equal(a,patch)
    old=r["motion_keys"]["0"]
    box=list(old["box"]); box[0]+=20/96; box[2]+=20/96
    motion.set_key(r,10,{"box":box,"mask":old["mask"]})
    motion.add(r,5,(64,96))
    a,_=masks.carry_correction(r,5,(64,96))
    assert a[21,43] and not a[21,33]
    motion.add(r,5,(64,96))
    b,_=masks.carry_correction(r,5,(64,96))
    np.testing.assert_array_equal(a,b)


def test_clearing_animation_restores_original_ranges_and_masks(project):
    before=copy.deepcopy(project)
    r=animated(project)
    motion.clear(r)
    assert project==before


def test_animation_can_start_from_later_frame_and_known_cuts_are_atomic(project):
    r=animated(project)
    before=copy.deepcopy(r)
    with pytest.raises(ValueError,match="scene cut"):
        motion.set_key(r,15,r["motion_keys"]["10"],cuts=[12])
    assert r==before
    motion.clear(r)
    r["samples"]["10"]=r["samples"].pop("0"); r["start"]=r["end"]=10
    motion.add(r,10,(64,96)); motion.add(r,0,(64,96))
    assert masks.region_at(r,5,(64,96)).mask.any()


def test_animation_schedules_every_interpolated_frame_and_reset_keeps_outside(project):
    from kukkiri.mask_continuity import profile
    from kukkiri.streaming import JobSource
    import torch
    r=animated(project)
    p,_=profile(project,r,0,16)
    assert p["runs"]==[(0,10)]
    class Frames:
        fps=6.
        def iter_batches(self): yield [torch.zeros((64,96,3),dtype=torch.uint8) for _ in range(16)]
        def stop(self): pass
    source=JobSource(16); stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
    masks.produce_jobs(project,Frames(),source,stats)
    assert "error" not in stats and stats["reviewed_frames"]==set(range(11))
    result=masks.reset_period(project,3,7)
    assert not any(masks.region_at(part,5,(64,96)) is not None for part in result["regions"])
    for fi in (1,8):
        actual=next(masks.region_at(part,fi,(64,96)) for part in result["regions"] if masks.region_at(part,fi,(64,96)) is not None)
        np.testing.assert_array_equal(actual.mask,masks.region_at(r,fi,(64,96)).mask)


@pytest.mark.parametrize("bad",[{"box":[0,0,0,1]}, {"box":[0,0,1,float('nan')]}, {"box":[0,0,1,1],"mask":None}])
def test_invalid_motion_keys_rejected(project,bad):
    project["regions"][0]["motion_keys"]={"0":bad}
    with pytest.raises(ValueError): masks.validate(project)
