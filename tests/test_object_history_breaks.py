"""Object history resets: generated masks/CPU models only, no media decoding."""
import copy
import numpy as np
import pytest
import torch

from kukkiri import mask_objects as objects,mask_review as masks
from kukkiri.streaming import JobSource,restore_stream


class Frames:
    fps=30.
    stride=1
    hw=(64,96)
    def __init__(self,n): self.frames=[np.full((*self.hw,3),30,np.uint8) for _ in range(n)]
    def __len__(self): return len(self.frames)
    def __getitem__(self,fi): return self.frames[fi]
    def iter_batches(self):
        for start in range(0,len(self.frames),8): yield self.frames[start:start+8]
    def release(self,fi): pass
    def stop(self): pass


class Recorder:
    def __init__(self,n): self.pending=[0]*n; self.events=[]; self.jobs=[]
    def put(self,job): self.jobs.append(job); self.events.append(("job",job))
    def advance(self,frontier): self.events.append(("advance",frontier))
    def close(self,n): self.events.append(("close",n))


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("KUKKIRI_DEVICE","cpu")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)


def make_project(tmp_path,n=240):
    source=tmp_path/"generated-identity-only.mp4"
    source.write_bytes(b"Generated identity placeholder; never decoded as media")
    project=masks.new_project(source,96,64,30.,n)
    a=objects.create(project,"A",0,n)
    b=objects.create(project,"B",0,n)
    for obj,x in ((a,10),(b,60)):
        for frame in range(n):
            grid=np.zeros((64,96),bool); grid[15:35,x:x+20]=True
            obj.setdefault("samples",{})[str(frame)]={"box":[x/96,15/64,(x+20)/96,35/64],"mask":masks.pack_mask(grid)}
        obj["end"]=n-1
    return project,a,b


def plan(project,frames=None,**kwargs):
    frames=frames or Frames(project["frames"])
    recorder=Recorder(len(frames))
    stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
    masks.produce_jobs(project,frames,recorder,stats,**kwargs)
    assert "error" not in stats,stats
    return recorder,stats


def test_reset_splits_only_its_objects_model_windows_and_episode_identity(tmp_path):
    project,a,b=make_project(tmp_path)
    before=copy.deepcopy(project)
    assert objects.set_history_break(project,a["object_id"],110)==[110]
    recorder,stats=plan(project)
    own=[job for job in recorder.jobs if job[1].object_id==a["object_id"]]
    other=[job for job in recorder.jobs if job[1].object_id==b["object_id"]]
    assert own and all(not sp[0]<110<=sp[-1] for _,_,sp,_ in own)
    assert any(sp[0]<110<=sp[-1] for _,_,sp,_ in other)
    assert {tr.object_epoch for _,tr,sp,_ in own if sp[-1]<110}=={0}
    assert {tr.object_epoch for _,tr,sp,_ in own if sp[0]>=110}=={1}
    assert len({tr.track_id for _,tr,_,_ in own})==2
    assert len({tr.track_id for _,tr,_,_ in other})==1
    for original,current in zip(before["regions"],project["regions"]):
        stripped=dict(current); stripped.pop("history_breaks",None)
        assert original==stripped
    assert a["object_id"]==before["regions"][0]["object_id"] and a["object_name"]=="A"
    masks.validate(project)


def test_reset_during_hidden_interval_prevents_old_object_memory_from_returning(tmp_path):
    project,a,b=make_project(tmp_path,16)
    project["regions"].remove(b)
    objects.set_hidden(project,a["object_id"],4,10,True)
    baseline,_=plan(project)
    assert {tr.object_epoch for _,tr,_,_ in baseline.jobs}=={0}
    objects.set_history_break(project,a["object_id"],7)
    recorder,_=plan(project)
    assert [(sp[0],sp[-1],tr.object_epoch) for _,tr,sp,_ in recorder.jobs]==[(0,3,0),(10,15,1)]
    class Restorer:
        device="cpu"
        def __init__(self): self.calls=0
        def restore_canvas(self,frames):
            self.calls+=1
            return np.full(frames.shape,self.calls*100,np.uint8)
    frames=Frames(16); source=JobSource(16)
    stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
    masks.produce_jobs(project,frames,source,stats)
    rendered=[]
    restore_stream(source,frames,Restorer(),lambda fi,frame:rendered.append(frame.copy()),min_ahead=1,temporal_smoothing=.9)
    assert rendered[3][25,20,0]==100 and rendered[10][25,20,0]==200
    assert source.timing["temporal"].get("object_gap_reuses",0)==0
    assert all((rendered[fi]==30).all() for fi in range(4,10))


def test_resets_crossed_by_frame_subsampling_split_at_first_output_after_boundary(tmp_path):
    project,a,b=make_project(tmp_path,30)
    objects.set_history_break(project,a["object_id"],11)
    frames=Frames(10); frames.stride=3; frames.fps=10.
    recorder,_=plan(project,frames)
    own=[(sp[0],sp[-1],tr.object_epoch) for _,tr,sp,_ in recorder.jobs if tr.object_id==a["object_id"]]
    assert own==[(0,3,0),(4,9,1)]


def test_history_resets_use_original_source_frame_numbers_when_rendering_a_cut(tmp_path):
    project,a,_=make_project(tmp_path,40)
    objects.set_history_break(project,a["object_id"],23)
    recorder,_=plan(project,Frames(10),offset_s=20/30)
    own=[(sp[0],sp[-1],tr.object_epoch) for _,tr,sp,_ in recorder.jobs if tr.object_id==a["object_id"]]
    assert own==[(0,2,0),(3,9,1)]


def test_scene_and_object_epochs_are_unique_and_legacy_projects_keep_old_epochs(tmp_path):
    project,a,b=make_project(tmp_path,32)
    project["cuts"]=[12,24]
    legacy,_=plan(project)
    assert {tr.object_epoch for _,tr,_,_ in legacy.jobs}=={0,1,2}
    before=copy.deepcopy(project)
    objects.set_history_break(project,a["object_id"],8)
    objects.set_history_break(project,a["object_id"],20)
    recorder,_=plan(project)
    epochs=[tr.object_epoch for _,tr,_,_ in recorder.jobs if tr.object_id==a["object_id"]]
    assert epochs==[0,1,4,5,8] and len(set(epochs))==len(epochs)
    assert {tr.object_epoch for _,tr,_,_ in recorder.jobs if tr.object_id==b["object_id"]}=={0,1,2}
    objects.set_history_break(project,a["object_id"],8,False)
    objects.set_history_break(project,a["object_id"],20,False)
    assert project==before


def test_helper_updates_every_fragment_and_link_preserves_resets(tmp_path):
    project,a,b=make_project(tmp_path,24)
    fragment=copy.deepcopy(a); fragment["id"]="generated-fragment"; fragment["history_breaks"]=[5]
    project["regions"].append(fragment)
    assert objects.set_history_break(project,a["object_id"],12)==[5,12]
    assert a["history_breaks"]==fragment["history_breaks"]==[5,12]
    assert "history_breaks" not in b
    incoming=masks.add_region(project,0,[[.05,.7],[.2,.7],[.2,.9],[.05,.9]],0,23)
    linked=objects.link(project,a["object_id"],[incoming["id"]],0,24)
    assert linked["history_breaks"]==[5,12] and linked["object_id"]==a["object_id"]
    assert linked["object_name"]=="A"
    assert objects._metadata(linked)["history_breaks"]==[5,12]
    assert objects.set_history_break(project,a["object_id"],5,False)==[12]
    masks.validate(project)


def test_reset_metadata_on_a_disabled_fragment_still_belongs_to_the_identity(tmp_path):
    project,a,_=make_project(tmp_path,24)
    fragment=copy.deepcopy(a); fragment["id"]="disabled-fragment"; fragment["enabled"]=False
    fragment["history_breaks"]=[12]
    project["regions"].append(fragment)
    recorder,_=plan(project)
    own=[(sp[0],sp[-1],tr.object_epoch) for _,tr,sp,_ in recorder.jobs if tr.object_id==a["object_id"]]
    assert own==[(0,11,0),(12,23,1)]


@pytest.mark.parametrize("value",[None,[2,1],[1,1],[-1],[24],[True],[1.5],"3"])
def test_invalid_history_reset_metadata_rejected(tmp_path,value):
    project,a,_=make_project(tmp_path,24); a["history_breaks"]=value
    with pytest.raises(ValueError,match="history reset"): masks.validate(project)


def test_invalid_helper_calls_are_transactional_and_frame_zero_is_supported(tmp_path):
    project,a,_=make_project(tmp_path,16); original=copy.deepcopy(project)
    for frame in (-1,16,True,3.5):
        with pytest.raises(ValueError): objects.set_history_break(project,a["object_id"],frame)
    with pytest.raises(ValueError): objects.set_history_break(project,"not-an-object",3)
    assert project==original
    assert objects.set_history_break(project,a["object_id"],0)==[0]
    recorder,_=plan(project)
    assert {tr.object_epoch for _,tr,_,_ in recorder.jobs if tr.object_id==a["object_id"]}=={1}


def test_ltx_reference_lead_stops_at_reset_but_continues_within_each_episode(tmp_path,monkeypatch):
    from kukkiri import geometry,staged
    project,a,b=make_project(tmp_path)
    objects.set_history_break(project,a["object_id"],110)
    frames=Frames(project["frames"]); recorder,_=plan(project,frames)
    building=[]; calls=[]
    def canvas(track,sp,frames,size):
        cc=geometry.build_clip_canvas(track,sp,frames,size)
        cc.crops.fill(track.track_id+10)
        building[:]=[(track.object_id,sp[0],track.object_epoch)]
        return cc
    class Ltx:
        canvas=16
        def restore_canvas(self,crops,lead):
            calls.append((*building[0],lead is not None))
            return crops.copy()
    monkeypatch.setattr(geometry,"build_fixed_canvas_gpu",canvas)
    monkeypatch.setattr(staged,"check_disk",lambda *args:None)
    staged.ltx_pass(recorder.events,frames,Ltx(),0.,tmp_path/"generated-staged")
    own=[(start,epoch,lead) for oid,start,epoch,lead in calls if oid==a["object_id"]]
    other=[(start,epoch,lead) for oid,start,epoch,lead in calls if oid==b["object_id"]]
    # After the reset the episode's first clip runs to the shared clip grid (168).
    assert own==[(0,0,False),(84,0,True),(110,1,False),(168,1,True)]
    assert other==[(0,0,False),(84,0,True),(168,0,True)]


def test_geometry_only_planning_preserves_crop_windows_without_retaining_masks(tmp_path):
    from kukkiri.geometry import frame_window,clip_window
    project,a,_=make_project(tmp_path)
    objects.set_history_break(project,a["object_id"],110)
    class SnapshotRecorder:
        def __init__(self,frames,geometry_only):
            self.pending=[0]*len(frames); self.frames=frames; self.geometry_only=geometry_only
            self.snapshots=[]; self.masks=[]
        def put(self,job):
            end,track,span,weights=job
            self.snapshots.append((end,track.object_id,track.object_epoch,list(span),weights,
                                   [frame_window(track,fi,self.frames.hw,256) for fi in span],
                                   clip_window(track,span,self.frames.hw),
                                   dict(track.object_boxes)))
            self.masks.append((len(track.masks),len(track.erase_masks)))
        def advance(self,frontier): self.frames._low=frontier
        def close(self,n): pass
    snapshots=[]; results=[]
    for geometry_only in (False,True):
        frames=Frames(project["frames"]); source=SnapshotRecorder(frames,geometry_only)
        stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
        masks.produce_jobs(project,frames,source,stats)
        assert "error" not in stats
        if geometry_only: assert source.masks and all(pair==(0,0) for pair in source.masks)
        else: assert any(count>0 for count,_ in source.masks)
        snapshots.append(source.snapshots); results.append(stats)
    assert snapshots[0]==snapshots[1] and results[0]==results[1]
