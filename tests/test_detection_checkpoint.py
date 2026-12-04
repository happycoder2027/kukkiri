"""Crash/restart detection uses generated pixels and deterministic CPU models."""
import copy

import cv2
import numpy as np
import pytest

from kukkiri import mask_review as masks,detection_checkpoint as checkpoint
from kukkiri.detector import Detection


@pytest.fixture
def video(tmp_path):
    path=tmp_path/'generated-checkpoint.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),6,(96,64))
    assert writer.isOpened()
    for fi in range(12): writer.write(np.full((64,96,3),40 if fi<6 else 220,np.uint8))
    writer.release();return path


class Detector:
    weights='generated-detector';review_batch_size=2
    def __init__(self,fail=None): self.fail=fail;self.calls=0;self.frames=0
    def detect_frames(self,batch,**kwargs):
        self.calls+=1
        if self.calls==self.fail: raise RuntimeError('generated interrupted inference')
        self.frames+=len(batch)
        mask=np.zeros((64,96),bool);mask[10:30,20:40]=True
        return [[Detection((20,10,40,30),.9,0,mask)] for _ in batch]


def test_interrupted_detection_replays_saved_batches_without_redetecting_and_preserves_scene_cuts(video,tmp_path):
    root=tmp_path/'progress';detector=Detector(fail=4)
    with pytest.raises(RuntimeError,match='interrupted'):
        masks.scan(video,detector,checkpoint_dir=root)
    assert len(list(root.glob('*.sqlite3')))==1
    resumed=Detector();reused=[]
    actual=masks.scan(video,resumed,checkpoint_dir=root,on_resume=reused.append)
    reference=masks.scan(video,Detector())
    assert actual==reference and actual['cuts']==[6]
    assert resumed.frames==6 and sum(reused)==6
    assert resumed.last_scan_timing['checkpoint_frames']==6
    cached=Detector();assert masks.scan(video,cached,checkpoint_dir=root)==reference
    assert cached.frames==0
    fresh=Detector();assert masks.scan(video,fresh,checkpoint_dir=root,resume=False)==reference
    assert fresh.frames==12


def test_changed_confidence_invalidates_checkpoint(video,tmp_path):
    root=tmp_path/'progress';masks.scan(video,Detector(),checkpoint_dir=root,threshold=.2)
    changed=Detector();masks.scan(video,changed,checkpoint_dir=root,threshold=.1)
    assert changed.frames==12 and len(list(root.glob('*.sqlite3')))==2


def test_clear_source_cache_skips_active_journal_and_removes_idle_database_and_sidecars(tmp_path):
    source=tmp_path/'generated-identity.mp4'
    source.write_bytes(b'Generated identity only')
    root=checkpoint.default_dir(source)
    project=masks.new_project(source,96,64,6.,12)
    journal=checkpoint.Journal(root,project,Detector(),0,12,gap=6,threshold=.2,
                               separate_instances=False,object_slots=0)
    idle=root/('detection-'+'f'*64+'.sqlite3')
    managed=[idle]+[idle.with_name(idle.name+suffix) for suffix in ('-wal','-shm','-journal')]
    unrelated=root/'keep.txt'
    try:
        for path in [*managed,unrelated]: path.write_bytes(b'Generated checkpoint fixture')
        assert not checkpoint.clear_source_cache(source)
        assert journal.path.is_file() and all(not path.exists() for path in managed)
        assert unrelated.is_file() and source.is_file()
    finally:
        journal.close()
    assert checkpoint.clear_source_cache(source)
    assert not journal.path.exists() and unrelated.is_file()


def test_fixed_slots_keep_identity_across_resume_boundary(video,tmp_path,monkeypatch):
    from functools import partial
    from kukkiri import mask_instances
    root=tmp_path/'progress'
    with monkeypatch.context() as legacy:
        legacy.setattr(mask_instances,'SlotTracker',partial(mask_instances.SlotTracker,optimized=False))
        with pytest.raises(RuntimeError): masks.scan(video,Detector(fail=3),checkpoint_dir=root,object_slots=2)
    actual=masks.scan(video,Detector(),checkpoint_dir=root,object_slots=2)
    expected=masks.scan(video,Detector(),object_slots=2)
    def shapes(project):
        return [(r['object_slot'],r['start'],r['end'],r['samples']) for r in project['regions']]
    assert shapes(actual)==shapes(expected)


def test_corrupt_tail_retries_only_from_last_valid_transaction(video,tmp_path):
    import sqlite3
    root=tmp_path/'progress';expected=masks.scan(video,Detector(),checkpoint_dir=root)
    with sqlite3.connect(str(next(root.glob('*.sqlite3')))) as db:
        db.execute('UPDATE chunks SET payload=? WHERE first=4',(b'generated corrupt data',))
    resumed=Detector();actual=masks.scan(video,resumed,checkpoint_dir=root)
    assert actual==expected and resumed.frames==8


def test_strict_ffmpeg_decoder_preserves_generated_cut_and_exact_requested_period(video,tmp_path):
    reference=masks.scan(video,Detector(),start_s=2/6,duration_s=8/6)
    actual=masks.scan(video,Detector(),start_s=2/6,duration_s=8/6,decoder='ffmpeg',checkpoint_dir=tmp_path/'progress')
    assert actual==reference and actual['scanned_ranges']==[[2,10]]


def test_strict_decoder_reports_invalid_stream_instead_of_empty_detection(tmp_path,monkeypatch):
    from kukkiri.detection_scan import DecodeFailure
    source=tmp_path/'generated-invalid.h264';source.write_bytes(b'\x00\x00\x01\x67broken generated bitstream')
    declared=masks.new_project(source,96,64,6.,12)
    monkeypatch.setattr(masks,'inspect_source',lambda *args:dict(declared))
    with pytest.raises(DecodeFailure,match='source frame 0'):
        masks.scan(source,Detector(),decoder='ffmpeg',checkpoint_dir=tmp_path/'progress')


def test_killed_worker_retains_last_committed_batch(video,tmp_path):
    import subprocess,sys,time
    ready=tmp_path/'ready';root=tmp_path/'progress'
    code='''
import sys,time
from pathlib import Path
from kukkiri import mask_review as masks
class Detector:
    weights='generated-detector';review_batch_size=2
    def detect_frames(self,batch,**kwargs): return [[] for _ in batch]
def progress(done,total):
    Path(sys.argv[3]).write_text(str(done))
    time.sleep(30)
masks.scan(Path(sys.argv[1]),Detector(),checkpoint_dir=Path(sys.argv[2]),progress=progress)
'''
    process=subprocess.Popen([sys.executable,'-c',code,str(video),str(root),str(ready)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    try:
        deadline=time.monotonic()+15
        while not ready.exists() and process.poll() is None and time.monotonic()<deadline: time.sleep(.02)
        assert ready.exists(),process.poll()
        assert ready.read_text()=='2'
    finally:
        if process.poll() is None: process.kill()
        process.wait(timeout=10);process.stderr.close()
    class Empty(Detector):
        def detect_frames(self,batch,**kwargs): self.frames+=len(batch);return [[] for _ in batch]
    resumed=Empty();actual=masks.scan(video,resumed,checkpoint_dir=root)
    assert actual['regions']==[] and resumed.frames==10 and actual['scanned_ranges']==[[0,12]]


def test_progress_excludes_replayed_frames_from_inference_fps(monkeypatch):
    clock=[10.];monkeypatch.setattr(checkpoint.time,'perf_counter',lambda:clock[0])
    events=[];progress=checkpoint.Progress(event=events.append)
    progress.restored(80);progress(80,100)
    assert events[-1]['cached']==80 and events[-1]['fps'] is None
    clock[0]=12.;progress(90,100)
    assert events[-1]['fps']==5. and events[-1]['eta_s']==2.


def test_recent_fps_reacts_to_speed_changes_without_moving_cumulative_eta(monkeypatch):
    clock=[0.]
    monkeypatch.setattr(checkpoint.time,'perf_counter',lambda:clock[0])
    events=[]
    progress=checkpoint.Progress(event=events.append)
    for second in range(1,11):
        clock[0]=float(second)
        progress(400*second,10000)
    assert events[-1]['fps']==400 and events[-1]['average_fps']==400
    clock[0]=11.
    progress(4200,10000)
    assert events[-1]['fps']==200 and events[-1]['average_fps']==4200/11
    assert events[-1]['eta_s']==5800/(4200/11)
    progress.restored(4000)
    clock[0]=20.
    progress(8200,10000)
    assert events[-1]['fps'] is None and events[-1]['average_fps']==4200/11
    clock[0]=21.
    progress(8650,10000)
    assert events[-1]['fps']==450 and events[-1]['average_fps']==4650/12
