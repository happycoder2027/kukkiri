import numpy as np
import pytest
import torch

from kukkiri import mask_review as masks
from kukkiri.mask_continuity import profile
from kukkiri.streaming import JobSource


@pytest.fixture
def project(tmp_path):
    source=tmp_path/"generated-identity.mp4"
    source.write_bytes(b"generated metadata only; no source decoder is used")
    return masks.new_project(source,96,64,6.,12)


def automatic(project):
    original=np.zeros((64,96),bool)
    original[20:40,20:40]=True
    r={"id":"auto","start":0,"end":11,"enabled":True,"label":"mosaic","keyframes":[],
       "samples":{str(f):{"box":[20/96,20/64,40/96,40/64],"mask":masks.pack_mask(original)} for f in range(12)}}
    project["regions"]=[r]
    return r


def test_preview_runs_match_actual_restoration_tracks_for_gaps_cuts_and_erasures(project):
    r=automatic(project)
    del r["samples"]["3"]
    masks.set_brush(r,6,np.zeros((64,96),bool),np.ones((64,96),bool))
    project["cuts"]=[5,9]
    preview,_=profile(project,r,0,12)
    assert preview["runs"]==[(0,2),(4,4),(5,5),(7,8),(9,11)]
    class Frames:
        fps=6.
        def iter_batches(self): yield [torch.zeros((64,96,3),dtype=torch.uint8) for _ in range(12)]
        def stop(self): pass
    jobs=JobSource(12)
    stats={"n_frames":0,"n_detections":0,"n_tracks":0,"tracks":[]}
    masks.produce_jobs(project,Frames(),jobs,stats)
    assert "error" not in stats
    tracks={}
    while True:
        job=jobs.q.get_nowait()
        if job is None: break
        tr=job[1]
        tracks[tr.track_id]=(tr.start,tr.end)
    assert sorted(tracks.values())==preview["runs"]


def test_brushing_same_region_does_not_require_forwarding_for_continuity(project):
    r={"id":"manual","start":0,"end":0,"enabled":True,"label":"manual","samples":{},"keyframes":[]}
    add=np.zeros((64,96),bool)
    add[20:30,20:30]=True
    for frame in range(5): masks.set_brush(r,frame,add,np.zeros_like(add))
    p,_=profile(project,r,0,12)
    assert p["runs"]==[(0,4)]
    # A range spanning an unpainted frame does not create its missing mask.
    masks.set_brush(r,7,add,np.zeros_like(add))
    p,_=profile(project,r,0,12)
    assert p["runs"]==[(0,4),(7,7)]


def test_merging_distinct_single_frame_regions_joins_identity_but_not_gaps(project):
    for frame in (0,1,2,4):
        masks.add_region(project,frame,[[.2,.2],[.4,.2],[.4,.4],[.2,.4]])
    result,rid=masks.merge_selected(project,[r["id"] for r in project["regions"]],0,12)
    p,_=profile(result,result["regions"][0],0,12)
    assert p["id"]==rid and p["runs"]==[(0,2),(4,4)]


def test_presence_cache_reuses_immutable_edits_and_invalidates_after_repaint(project,monkeypatch):
    r=automatic(project)
    empty,full=np.zeros((64,96),bool),np.ones((64,96),bool)
    masks.set_brush(r,3,empty,full)
    original=masks.region_at
    calls=[]
    def count(*args,**kw):
        calls.append(args[1])
        return original(*args,**kw)
    monkeypatch.setattr(masks,"region_at",count)
    p,cache=profile(project,r,0,12)
    assert calls==[3] and p["runs"]==[(0,2),(4,11)]
    p,cache=profile(project,r,0,12,cache=cache)
    assert calls==[3]
    masks.set_brush(r,3,full,empty)
    p,_=profile(project,r,0,12,cache=cache)
    assert calls==[3,3] and p["runs"]==[(0,11)]


def test_review_period_limits_and_cancellation(project):
    r=automatic(project)
    project["cuts"]=[4]
    p,_=profile(project,r,2,7)
    assert p["runs"]==[(2,3),(4,6)] and p["cuts"]==[4]
    p,_=profile(project,r,0,12,cancelled=lambda:True)
    assert p is None
