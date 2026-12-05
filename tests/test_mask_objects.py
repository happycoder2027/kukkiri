import copy
import os
import cv2
import numpy as np
import pytest
import torch

from kukkiri import mask_review as masks, mask_objects as objects
from kukkiri.temporal import TemporalStabilizer
from kukkiri.streaming import JobSource,_blend_frame_gpu


@pytest.fixture
def project(tmp_path):
    source=tmp_path/"generated-object-identity.mp4"
    source.write_bytes(b"generated metadata only")
    return masks.new_project(source,96,64,6.,16)


def paint_object(region,frame,x,y=20,w=20,h=20):
    add=np.zeros((64,96),bool)
    add[y:y+h,x:x+w]=True
    masks.set_brush(region,frame,add,np.zeros_like(add))


def test_absent_objects_do_not_allocate_pixel_buffers(project,monkeypatch):
    active=objects.create(project,'visible',0,4)
    paint_object(active,0,10)
    for i in range(216): objects.create(project,f'absent-{i}',8,16)
    calls=[]
    zeros=objects.np.zeros
    def counted(shape,*args,**kwargs):
        calls.append(shape)
        return zeros(shape,*args,**kwargs)
    monkeypatch.setattr(objects.np,'zeros',counted)
    result=objects.frame_detections(project,0,(64,96))
    assert len(result)==1 and result[0][2]['object_id']==active['object_id']
    assert len(calls)<10


def test_hidden_animated_fragment_still_overrides_older_visible_object_part(project):
    from kukkiri import mask_motion as motion
    base=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],0,15)
    obj=objects.create(project,'Generated cup',0,16,[base['id']]); base['enabled']=False
    animated=copy.deepcopy(obj);animated['id']='generated-animation';project['regions'].append(animated)
    motion.add(animated,2,(64,96));motion.add(animated,8,(64,96))
    animated['hidden_ranges']=[[4,6]]
    assert objects.frame_detections(project,5,(64,96))==[]
    assert len(objects.frame_detections(project,3,(64,96)))==1
    assert len(objects.frame_detections(project,10,(64,96)))==1


def test_zoom_periods_replace_overlap_share_identity_and_survive_save(project,tmp_path):
    region=objects.create(project,'Generated cup',0,16)
    fragment=copy.deepcopy(region);fragment['id']='generated-fragment';project['regions'].append(fragment)
    oid=region['object_id']
    objects.set_zoom_range(project,oid,2,12,2.)
    objects.set_zoom_range(project,oid,5,8,4.)
    expected=[[2,4,2.],[5,8,4.],[9,12,2.]]
    assert region['object_zoom_ranges']==fragment['object_zoom_ranges']==expected
    path=tmp_path/'generated-zoom.json';masks.save(project,path)
    reopened=masks.load(path)
    assert reopened['regions'][0]['object_zoom_ranges']==expected
    objects.remove_zoom_range(reopened,oid,[5,8,4.])
    assert all(r['object_zoom_ranges']==[[2,4,2.],[9,12,2.]] for r in reopened['regions'])
    objects.set_zoom_range(project,oid,5,8,2.)
    assert region['object_zoom_ranges']==[[2,12,2.]]


@pytest.mark.parametrize('value',[None,{},[[0,1,True]],[[3,1,2]],[[0,2,2],[2,3,4]],[[0,16,2]],[[0,1,float('nan')]]])
def test_invalid_object_zoom_intervals_are_rejected(project,value):
    region=objects.create(project,'Generated cup',0,16);region['object_zoom_ranges']=value
    with pytest.raises(ValueError,match='forced object zoom'): masks.validate(project)


def test_objects_keep_identity_during_overlap_split_and_hidden_frames(project):
    auto=masks.add_region(project,0,[[.05,.2],[.95,.2],[.95,.8],[.05,.8]],0,15)
    a=objects.create(project,"A",0,16)
    b=objects.create(project,"B",0,16)
    for fi in range(16):
        paint_object(a,fi,10+3*fi)
        paint_object(b,fi,50-2*fi)
    objects.set_hidden(project,a["object_id"],7,9,True)
    original=copy.deepcopy(project)
    for fi in range(16):
        resolved=objects.frame_detections(project,fi,(64,96))
        occupied=np.zeros((64,96),bool)
        for _,d,meta in resolved:
            assert not (occupied&d.mask).any()
            occupied|=d.mask
            if meta and meta["object_id"]==a["object_id"]:
                assert fi not in (7,8)
        assert any(meta and meta["object_id"]==b["object_id"] for _,_,meta in resolved)
    assert project==original and auto["enabled"]
    masks.validate(project)


def test_object_paint_can_override_a_merged_detector_shape_without_changing_baseline(project):
    auto=masks.add_region(project,0,[[.1,.2],[.8,.2],[.8,.7],[.1,.7]],0,15)
    obj=objects.create(project,"A",0,16,[auto["id"]])
    paint_object(obj,4,20)
    obj["brushes"]["4"]["replace_base"]=True
    resolved=objects.frame_detections(project,4,(64,96))
    own=next(d for _,d,r in resolved if r)
    assert own.box==(20,20,40,40)
    assert masks.region_at(auto,4,(64,96)).box[2]>70


def test_linking_separate_regions_preserves_object_identity_and_explicit_edits(project):
    a=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],0,3)
    b=masks.add_region(project,10,[[.6,.2],[.8,.2],[.8,.5],[.6,.5]],10,15)
    obj=objects.create(project,"A",0,16,[a["id"]])
    oid=obj["object_id"]
    paint_object(obj,2,35)
    obj["brushes"]["2"]["replace_base"]=True
    linked=objects.link(project,oid,[b["id"]],0,16)
    assert linked["object_id"]==oid
    assert masks.region_at(linked,2,(64,96)).box==(35,20,55,40)
    from kukkiri.mask_propagation import manual_frames
    assert 2 in manual_frames(linked)
    assert masks.region_at(linked,6,(64,96)) is None
    assert masks.region_at(linked,12,(64,96)) is not None
    assert a in project["regions"] and b not in project["regions"]
    assert b in project['original_masks']['regions']


def test_link_absorbs_both_tracks_into_one_editable_identity_and_keeps_originals(project,tmp_path):
    a=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],0,3)
    b=masks.add_region(project,10,[[.6,.2],[.8,.2],[.8,.5],[.6,.5]],10,15)
    baseline=masks.original_snapshot(project)
    project['original_masks']=copy.deepcopy(baseline)
    obj=objects.create(project,'A',0,16,[a['id']]); oid=obj['object_id']
    linked=objects.link(project,oid,[a['id'],b['id']],0,16)
    assert project['regions']==[linked] and linked['object_id']==oid
    assert masks.region_at(linked,2,(64,96)) is not None
    assert masks.region_at(linked,6,(64,96)) is None
    assert masks.region_at(linked,12,(64,96)) is not None
    path=tmp_path/'generated-linked.json'; masks.save(project,path)
    reopened=masks.load(path)
    assert len(reopened['regions'])==1 and reopened['regions'][0]['object_id']==oid
    assert reopened['original_masks']==baseline
    restored=masks.reset_period(reopened,0,16)
    assert {r['id'] for r in restored['regions']}=={a['id'],b['id']}
    # Erasing the named object cannot reveal a separate, still-enabled source.
    add,erase=masks.brush_layers(linked,12,(64,96)); erase[:]=1
    masks.set_brush(linked,12,add,erase)
    assert objects.frame_detections(project,12,(64,96))==[]


def test_link_preserves_selected_source_masks_outside_review_period(project):
    a=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],0,15)
    obj=objects.create(project,'A',0,16,[a['id']]); oid=obj['object_id']
    objects.link(project,oid,[a['id']],4,8)
    for fi in (0,3,8,15):
        ordinary=[r for r in project['regions'] if not r.get('object_track') and masks.region_at(r,fi,(64,96)) is not None]
        assert len(ordinary)==1
        np.testing.assert_array_equal(masks.region_at(ordinary[0],fi,(64,96)).mask,masks.region_at(a,fi,(64,96)).mask)
    for fi in range(4,8):
        assert not any(not r.get('object_track') and masks.region_at(r,fi,(64,96)) is not None for r in project['regions'])
        assert objects.frame_detections(project,fi,(64,96))[0][2]['object_id']==oid


def test_linked_source_cannot_restore_frames_where_its_object_is_hidden(project):
    a=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],0,3)
    b=masks.add_region(project,8,[[.6,.2],[.8,.2],[.8,.5],[.6,.5]],8,15)
    obj=objects.create(project,'A',0,16,[a['id']]); oid=obj['object_id']
    objects.set_hidden(project,oid,11,14,True)
    objects.link(project,oid,[b['id']],0,16)
    assert objects.frame_detections(project,12,(64,96))==[]
    assert objects.frame_detections(project,10,(64,96))[0][2]['object_id']==oid


def test_hidden_ranges_merge_and_can_be_cleared_in_the_middle(project):
    r=objects.create(project,"A",0,16)
    oid=r["object_id"]
    objects.set_hidden(project,oid,2,8,True)
    objects.set_hidden(project,oid,6,12,True)
    assert r["hidden_ranges"]==[[2,11]]
    objects.set_hidden(project,oid,4,7,False)
    assert r["hidden_ranges"]==[[2,3],[7,11]]


def test_different_named_object_ids_cannot_be_merged(project):
    a=objects.create(project,"A",0,16)
    b=objects.create(project,"B",0,16)
    paint_object(a,0,10); paint_object(b,0,20)
    with pytest.raises(ValueError,match="Different objects"):
        masks.merge_selected(project,[a["id"],b["id"]],0,16)


def test_object_history_follows_box_motion_and_reuses_nonadjacent_visible_frames():
    t=TemporalStabilizer(.9)
    guide=np.full((80,100,3),30,np.uint8)
    alpha=torch.ones((1,20,20))
    t.begin_frame(0,guide)
    t.apply_object(("A",0),torch.full((3,20,20),100.),alpha,(10,20,30,40),(10,20,30,40),30)
    t.begin_frame(1,guide)
    out=t.apply_object(("A",0),torch.full((3,20,20),200.),alpha,(30,20,50,40),(30,20,50,40),30)
    torch.testing.assert_close(out,torch.full_like(out,110.))
    for fi in range(2,7): t.begin_frame(fi,guide)
    out=t.apply_object(("A",0),torch.full((3,20,20),200.),alpha,(60,20,80,40),(60,20,80,40),30)
    assert 110<float(out.mean())<170
    assert t.stats["object_gap_reuses"]==1 and t.stats["object_mean_weight"]>0
    t.begin_frame(40,guide)
    out=t.apply_object(("A",0),torch.full((3,20,20),200.),alpha,(60,20,80,40),(60,20,80,40),30)
    assert (out==200).all()


def test_fresh_period_detection_discards_custom_objects_only_in_requested_interval(project):
    obj=objects.create(project,"A",0,16)
    for fi in range(16): paint_object(obj,fi,20)
    project["original_masks"]=masks.original_snapshot(dict(project,regions=[]))
    fresh=dict(project,regions=[])
    detected=masks.add_region(fresh,4,[[.6,.2],[.8,.2],[.8,.5],[.6,.5]],4,7)
    result=masks.apply_period_detection(project,fresh,4,8)
    assert all(not r.get("object_track") for r in result["regions"] if r["start"]<=4<=r["end"])
    assert any(r.get("object_id")==obj["object_id"] for r in result["regions"] if r["start"]<=0<=r["end"])
    assert any(r.get("object_id")==obj["object_id"] for r in result["regions"] if r["start"]<=12<=r["end"])


def test_partial_occlusion_keeps_a_more_complete_reference_for_reappearance():
    t=TemporalStabilizer(.9)
    guide=np.full((80,100,3),30,np.uint8)
    full=torch.ones((1,20,20))
    left=torch.zeros_like(full); left[:,:,:2]=1
    right=torch.zeros_like(full); right[:,:,-2:]=1
    rect=(20,20,40,40)
    t.begin_frame(0,guide)
    t.apply_object(("A",0),torch.full((3,20,20),100.),full,rect,rect,30)
    t.begin_frame(1,guide)
    t.apply_object(("A",0),torch.full((3,20,20),200.),left,rect,rect,30)
    for fi in (2,3,4): t.begin_frame(fi,guide)
    out=t.apply_object(("A",0),torch.full((3,20,20),200.),right,rect,rect,30)
    assert float(out[:,:,-2:].mean())<170
    assert (out[:,:,:-2]==200).all()
    assert t.stats["object_gap_reuses"]>=1


def test_object_memory_never_crosses_a_known_scene_epoch():
    t=TemporalStabilizer(.9)
    g=np.full((80,100,3),30,np.uint8)
    alpha=torch.ones((1,20,20)); rect=(20,20,40,40)
    t.begin_frame(0,g)
    t.apply_object(("A",0),torch.full((3,20,20),100.),alpha,rect,rect,30)
    t.begin_frame(1,g)
    out=t.apply_object(("A",1),torch.full((3,20,20),200.),alpha,rect,rect,30)
    assert (out==200).all()


def test_object_continuity_preview_connects_hidden_gaps_but_not_cuts(project):
    from kukkiri.mask_continuity import profile
    r=objects.create(project,"A",0,16)
    for fi in (*range(3),*range(6,12)): paint_object(r,fi,20)
    p,_=profile(project,r,0,16)
    assert p["runs"]==[(0,2),(6,11)] and p["memory_links"]==[(2,6)]
    project["cuts"]=[5]
    p,_=profile(project,r,0,16)
    assert not p["memory_links"]


def test_crop_pipeline_reuses_same_object_after_occlusion_without_restoring_hidden_masks(project):
    from kukkiri.streaming import restore_stream
    r=objects.create(project,"A",0,16)
    for fi in (*range(5),*range(9,16)): paint_object(r,fi,10+fi*2)
    objects.set_hidden(project,r["object_id"],5,9,True)
    class Frames:
        fps=6.
        def __init__(self): self.frames=[torch.full((64,96,3),30,dtype=torch.uint8) for _ in range(16)]
        def __getitem__(self,fi): return self.frames[fi]
        def iter_batches(self):
            for start in range(0,16,4): yield self.frames[start:start+4]
        def release(self,fi): pass
        def stop(self): pass
    class Restorer:
        device="cpu"
        def restore_canvas(self,frames): return np.full(frames.shape,180,np.uint8)
    frames=Frames(); source=JobSource(16)
    stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
    masks.produce_jobs(project,frames,source,stats)
    assert "error" not in stats
    output=[]
    touched=restore_stream(source,frames,Restorer(),lambda fi,f:output.append((fi,f.clone())),min_ahead=1,temporal_smoothing=.9)
    assert touched==set(range(5))|set(range(9,16))
    assert source.timing["temporal"]["object_gap_reuses"]>=1
    assert all((frame==30).all() for fi,frame in output if 5<=fi<=8)


@pytest.mark.skipif(os.environ.get("KUKKIRI_TEST_CUDA")!="1",reason="explicit CUDA test")
def test_object_memory_cuda_matches_cpu_through_motion_and_hidden_gap():
    if not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    cpu,gpu=TemporalStabilizer(.9),TemporalStabilizer(.9)
    guide=np.full((64,96,3),30,np.uint8)
    alpha=torch.ones((1,20,20)); alpha[:,:,:3]=0
    for fi in range(12):
        cpu.begin_frame(fi,guide)
        gpu.begin_frame(fi,torch.from_numpy(guide).cuda())
        if 3<=fi<=6: continue
        rect=(10+fi*2,20,30+fi*2,40)
        crop=torch.full((3,20,20),100.+fi*5)
        a=cpu.apply_object(("A",0),crop,alpha,rect,rect,30)
        b=gpu.apply_object(("A",0),crop.cuda(),alpha.cuda(),rect,rect,30)
        torch.testing.assert_close(a,b.cpu(),rtol=0,atol=1e-3)
    assert gpu.stats["object_gap_reuses"]>0
    gpu.clear()
    assert not gpu.history and gpu.history_bytes==0 and not gpu.object_boxes


def sampled_object(project,name,first,stop,x_of,layer):
    region=objects.create(project,name,first,stop)
    region['object_layer']=layer
    for f in range(first,stop):
        m=np.zeros((64,96),bool); x=x_of(f); m[20:40,x:x+20]=True
        region.setdefault('samples',{})[str(f)]={'box':[x/96,20/64,(x+20)/96,40/64],'mask':masks.pack_mask(m)}
    return region


def planning_view(result):
    # What planning reads: owners and object poses, or the box of an unassigned region.
    return [(key,owner['object_pose'],owner['id']) if owner else (key,det.box) for key,det,owner in result]


def test_frame_boxes_match_frame_detections_and_remember_sample_boxes(project,monkeypatch):
    front=sampled_object(project,'front',0,16,lambda f:4*f,2)  # Sweeps across the others.
    sampled_object(project,'middle',0,16,lambda f:40,1)
    sampled_object(project,'covered',0,16,lambda f:40,0)  # Fully behind "middle".
    loose=masks.add_region(project,0,[[.3,.2],[.6,.2],[.6,.7],[.3,.7]],0,15)  # Unassigned.
    paint_object(front,3,70)
    front['hidden_ranges']=[[6,7]]
    memo={}
    for f in range(16):
        expected=planning_view(objects.frame_detections(project,f,(64,96)))
        assert planning_view(objects.frame_boxes(project,f,(64,96),memo=memo))==expected
    unpacked=[]
    original=masks.unpack_mask
    monkeypatch.setattr(masks,'unpack_mask',lambda value:unpacked.append(1) or original(value))
    for f in range(16):
        assert planning_view(objects.frame_boxes(project,f,(64,96),memo=memo))==planning_view(objects.frame_detections(project,f,(64,96)))
    loose['enabled']=False  # Unassigned regions meeting objects always compare pixels.
    for f in range(16): objects.frame_boxes(project,f,(64,96),memo=memo)
    unpacked.clear()
    for f in (0,8,12): objects.frame_boxes(project,f,(64,96),memo=memo)
    assert not unpacked  # Unchanged samples and overlaps come from the memo.
