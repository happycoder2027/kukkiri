"""Generated tiny targets: geometry, actual model inputs and cache-plan parity."""
import numpy as np
import pytest
import torch

from kukkiri import geometry,small_objects
from kukkiri.tracker import Track


def target(box=(500,300,512,312),n=4):
    track=Track(0,object_id='generated-cup')
    for fi in range(n): track.boxes[fi]=box
    return track


def test_tiny_target_occupies_four_times_more_input_pixels_with_context():
    track=target();span=list(range(4));hw=(1080,1920)
    old=geometry.clip_canvas_layout(track,span,hw,256)
    new=small_objects.layout(track,span,hw,256)
    assert old.scale_hw==(1.,1.) and new.scale_hw==(4.,4.)
    assert new.sizes==[(256,256)]*4
    assert all(r[0]<500 and r[1]<300 and r[2]>512 and r[3]>312 for r in new.rects)
    assert new.rects[0][2]-new.rects[0][0]==64


@pytest.mark.parametrize('box',[(0,0,12,12),(1908,1068,1920,1080)])
def test_edge_targets_and_user_padding_stay_inside_crops(box):
    track=target(box);track.mask_padding=24
    cc=small_objects.layout(track,list(range(4)),(1080,1920),256)
    for x0,y0,x1,y1 in cc.rects:
        assert 0<=x0<=box[0]<box[2]<=x1<=1920
        assert 0<=y0<=box[1]<box[3]<=y1<=1080


def test_fast_motion_smoothing_never_crops_out_current_tiny_target():
    track=target(n=12)
    for fi in range(12): track.boxes[fi]=(100+fi*100,300,112+fi*100,312)
    cc=small_objects.layout(track,list(range(12)),(1080,1920),256)
    for fi,r in enumerate(cc.rects):
        b=track.boxes[fi]
        assert r[0]<=b[0] and r[2]>=b[2] and r[1]<=b[1] and r[3]>=b[3]


def test_normal_targets_and_vr_keep_identical_layouts():
    for track in (target((300,200,500,400)),target()):
        if track.boxes[0][2]-track.boxes[0][0]<128: track.bounds=(0,960)
        old=geometry.clip_canvas_layout(track,list(range(4)),(1080,1920),256)
        new=small_objects.layout(track,list(range(4)),(1080,1920),256)
        assert (old.rects,old.scale_hw,old.sizes,old.pads)==(new.rects,new.scale_hw,new.sizes,new.pads)


def test_unassigned_target_keeps_complete_native_dilation_and_feather_context():
    track=target();track.object_id=None
    cc=small_objects.layout(track,list(range(4)),(1080,1920),256)
    b=geometry.mosaic_block(1080)
    assert cc.scale_hw[0]>1
    for fi,r in enumerate(cc.rects):
        box=track.boxes[fi]
        assert box[0]-r[0]>=2*b and r[2]-box[2]>=2*b
        assert box[1]-r[1]>=2*b and r[3]-box[3]>=2*b


def test_generated_checkerboard_has_larger_support_in_real_cpu_and_tensor_inputs():
    class Frames(list): hw=(384,640)
    image=np.full((384,640,3),20,np.uint8)
    yy,xx=np.indices((12,12));image[100:112,200:212]=(70+((yy//2+xx//2)%2)*170)[...,None]
    frames=Frames([image.copy() for _ in range(4)])
    track=target((200,100,212,112))
    old=geometry.build_clip_canvas(track,list(range(4)),frames,256)
    new=small_objects.build(track,list(range(4)),frames,256)
    assert (new.crops[0,:,:,0]>60).sum()>(old.crops[0,:,:,0]>60).sum()*10
    tensors=Frames([torch.from_numpy(image.copy()) for _ in range(4)])
    actual=small_objects.build(track,list(range(4)),tensors,256)
    assert actual.rects==new.rects and actual.scale_hw==new.scale_hw
    np.testing.assert_allclose(actual.crops.numpy(),new.crops,atol=2)


@pytest.mark.parametrize('named',[False,True])
def test_metadata_preflight_and_actual_pipeline_use_same_boosted_windows(tmp_path,monkeypatch,named):
    monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','8')
    from kukkiri import mask_review as masks,cache_preflight,streaming
    from kukkiri.remaster import RemasterConfig
    source_path=tmp_path/'generated-meta.mp4';source_path.write_bytes(b'generated metadata')
    project=masks.new_project(source_path,640,384,30.,4)
    region=masks.add_region(project,0,[[.3125,.26],[.33125,.26],[.33125,.292],[.3125,.292]],0,3)
    if named:
        from kukkiri import mask_objects
        mask_objects.create(project,'Generated cup',0,4,[region['id']]);region['enabled']=False
    cfg=RemasterConfig(small_object_boost=True)
    plan=cache_preflight._plan(project,cache_preflight._ShapeFrames(4,(384,640),30.,1,lambda:False,None),cfg,8)
    class Frames(list):
        hw=(384,640);fps=30.;device='cpu'
        def iter_batches(self): yield self
        def release(self,frame): pass
        def stop(self): pass
    frames=Frames([torch.full((384,640,3),80,dtype=torch.uint8) for _ in range(4)])
    source=streaming.JobSource(4)
    stats={'n_tracks':0,'n_detections':0,'tracks':[]}
    masks.produce_jobs(project,frames,source,stats)
    assert 'error' not in stats
    records=[]
    class History:
        def record(self,cc,route,key,**kwargs): records.append(cache_preflight.describe(cc,route,kwargs.get('group_policy')))
    class Model:
        device='cpu'
        def restore_canvases(self,values): return [value.numpy() if isinstance(value,torch.Tensor) else value for value in values]
    output=[]
    streaming.restore_stream(source,frames,Model(),lambda fi,value:output.append(value),min_ahead=1,
                             small_object_boost=True,cache_history=History())
    assert len(output)==4 and records==[p['spec'] for p in plan]
    assert plan[0]['small_object']['applied'] and plan[0]['small_object']['gain']>1
    assert plan[0]['region_id']==('object:'+project['regions'][-1]['object_id'] if named else region['id'])


def test_plan_explains_why_a_small_current_mask_can_be_ineligible(tmp_path):
    from kukkiri import mask_review as masks,cache_preflight
    from kukkiri.remaster import RemasterConfig
    source=tmp_path/'generated-meta.mp4';source.write_bytes(b'generated metadata')
    project=masks.new_project(source,640,384,30.,4)
    region=masks.add_region(project,0,[[.3,.3],[.32,.3],[.32,.33],[.3,.33]],0,3)
    # A wider first frame shares one AI clip with the tiny current frame.
    region['keyframes']=[{'frame':0,'points':[[.2,.2],[.6,.2],[.6,.6],[.2,.6]]},
                         {'frame':1,'points':[[.3,.3],[.32,.3],[.32,.33],[.3,.33]]}]
    frames=cache_preflight._ShapeFrames(4,(384,640),30.,1,lambda:False,None)
    plan=cache_preflight._plan(project,frames,RemasterConfig(small_object_boost=True),8)
    info=plan[0]['small_object']
    assert info['reason']=='large' and not info['applied']
    assert info['largest_side']>=128 and max(info['target_sizes'][-1])<128


@pytest.mark.parametrize('route',['primary','ltx'])
def test_forced_period_bypasses_automatic_gate_and_matches_live_model_inputs(tmp_path,monkeypatch,route):
    from kukkiri import mask_review as masks,mask_objects as objects,cache_preflight,streaming
    from kukkiri.remaster import RemasterConfig
    monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','8')
    source_path=tmp_path/'generated-meta.mp4'; source_path.write_bytes(b'generated metadata')
    project=masks.new_project(source_path,640,384,30.,6)
    auto=masks.add_region(project,0,[[.3,.25],[.52,.25],[.52,.62],[.3,.62]],0,5)
    obj=objects.create(project,'Generated cup',0,6,[auto['id']]); auto['enabled']=False
    objects.set_zoom_range(project,obj['object_id'],2,3,3.)
    cfg=RemasterConfig(small_object_boost=False,ltx=route=='ltx',ltx_min_size=0.)
    plan=cache_preflight._plan(project,cache_preflight._ShapeFrames(6,(384,640),30.,1,lambda:False,None),cfg,8)
    assert [j['spec']['frames'] for j in plan]==[[0,1],[2,3],[4,5]]
    assert all(j['spec']['route']==route for j in plan)
    assert [j['small_object']['applied'] for j in plan]==[False,True,False]
    assert plan[1]['small_object']['reason']=='forced' and plan[1]['small_object']['largest_side']>=128
    class Frames(list):
        hw=(384,640); fps=30.; device='cpu'
        def iter_batches(self): yield self
        def release(self,frame): pass
        def stop(self): pass
    frames=Frames([torch.full((384,640,3),80,dtype=torch.uint8) for _ in range(6)])
    class Source(streaming.JobSource):
        def __init__(self): super().__init__(6); self.captured=[]
        def put(self,job): self.captured.append(job); super().put(job)
    source=Source(); stats={'n_tracks':0,'n_detections':0,'tracks':[]}
    masks.produce_jobs(project,frames,source,stats)
    assert 'error' not in stats
    tracks=[j[1] for j in source.captured]
    assert [t.force_zoom for t in tracks]==[1.,3.,1.]
    assert len({(t.object_id,t.object_epoch) for t in tracks})==1  # No temporal reset at zoom boundaries.
    records=[]
    class History:
        def record(self,cc,route,key,**kwargs): records.append(cache_preflight.describe(cc,route,kwargs.get('group_policy')))
    class Primary:
        device='cpu'
        def restore_canvases(self,values): return [v.numpy() if isinstance(v,torch.Tensor) else v for v in values]
    class LTX:
        canvas=512
        def restore_clip(self,tr,sp,cc,lead=None): return cc.crops.numpy()
    output=[]
    model=Primary()
    if route=='ltx': model.ltx=LTX(); model.ltx_min_size=0.
    streaming.restore_stream(source,frames,model,lambda fi,value:output.append(value),min_ahead=1,
        small_object_boost=False,cache_history=History())
    assert len(output)==6 and records==[p['spec'] for p in plan]


def test_forced_ltx_crop_preserves_moving_object_padding_and_staged_inputs(tmp_path):
    from kukkiri import staged
    class Frames(list):
        hw=(384,640); device='cpu'
        def iter_batches(self): yield self
        def release(self,frame): pass
    frames=Frames([torch.zeros((384,640,3),dtype=torch.uint8) for _ in range(4)])
    track=target((200,100,340,240)); track.force_zoom=4.; track.mask_padding=12
    track.boxes[3]=(260,110,400,250)
    span=list(range(4)); cc=small_objects.fixed_layout(track,span,frames.hw,512)
    assert cc.scale_hw[0]>geometry.fixed_canvas_layout(track,span,frames.hw,512).scale_hw[0]
    for fi,r in enumerate(cc.rects):
        b=track.boxes[fi]
        assert r[0]<=b[0]-12 and r[1]<=b[1]-12 and r[2]>=b[2]+12 and r[3]>=b[3]+12
    expected=small_objects.fixed_build(track,span,frames,512)
    seen=[]
    class Model:
        canvas=512
        def restore_canvas(self,crops,lead): seen.append(crops); return crops.numpy()
    result=staged.ltx_pass([('job',(3,track,span,{}))],frames,Model(),0.,tmp_path/'generated-stage')
    np.testing.assert_array_equal(seen[0].numpy(),expected.crops.numpy())
    assert (track.track_id,0) in result


def test_forced_full_frame_object_reports_the_physical_crop_limit(tmp_path):
    from kukkiri import mask_review as masks,mask_objects as objects,cache_preflight
    from kukkiri.remaster import RemasterConfig
    path=tmp_path/'generated-meta.mp4';path.write_bytes(b'generated metadata')
    project=masks.new_project(path,640,384,30.,4)
    auto=masks.add_region(project,0,[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],0,3)
    obj=objects.create(project,'Generated full frame',0,4,[auto['id']]);auto['enabled']=False
    objects.set_zoom_range(project,obj['object_id'],0,3,4.)
    plan=cache_preflight._plan(project,cache_preflight._ShapeFrames(4,(384,640),30.,1,lambda:False,None),RemasterConfig(),8)
    info=plan[0]['small_object']
    assert info['requested']==4. and info['gain']==1. and info['reason']=='force_limited' and not info['applied']
