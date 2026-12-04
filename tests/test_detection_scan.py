"""Supplemental detection and CPU decode overlap use generated inputs only."""
import copy
import threading

import cv2
import numpy as np
import pytest

from kukkiri import detection_scan as scan,mask_review as masks,mask_objects as objects


@pytest.fixture
def project(tmp_path):
    path=tmp_path/'generated-source.mp4';path.write_bytes(b'generated metadata')
    return masks.new_project(path,96,64,6.,12)


def rect(project,first,last):
    return masks.add_region(project,first,[[.1,.2],[.3,.2],[.3,.5],[.1,.5]],first,last)


def test_uncovered_preserves_empty_scans_legacy_samples_manual_keys_and_hidden_frames(project):
    project['scanned_ranges']=[[3,5],[1,3]]  # Includes known empty results.
    obj=objects.create(project,'Generated empty slot',0,12)
    obj['end']=11
    assert scan.uncovered(project,0,12)==[[0,1],[5,12]]  # Empty slot extent is not a scan.
    obj['samples']['7']={'box':[.1,.1,.2,.2]}
    obj['hidden_ranges']=[[9,10]]
    assert scan.uncovered(project,0,12)==[[0,1],[5,7],[8,9],[11,12]]
    rect(project,5,6)
    assert scan.uncovered(project,2,12)==[[8,9],[11,12]]
    project['original_masks']={'scanned_ranges':[[11,12]]}
    assert scan.uncovered(project,2,12)==[[8,9]]


def test_append_preserves_edits_ids_layers_zoom_and_original_baseline_exactly(project,tmp_path):
    project['scanned_ranges']=[[4,8]]
    auto=rect(project,4,7)
    project['original_masks']=masks.original_snapshot(project)
    obj=objects.create(project,'Edited coffee',4,8,[auto['id']]);auto['enabled']=False
    obj['object_layer']=3;obj['history_breaks']=[6]
    objects.set_zoom_range(project,obj['object_id'],5,6,3.)
    before=copy.deepcopy(project)
    detected=masks.new_project(tmp_path/'generated-source.mp4',96,64,6.,12)
    detected['scanned_ranges']=[[0,4],[8,12]]
    rect(detected,0,3);rect(detected,8,11)
    detected['original_masks']=masks.original_snapshot(detected)
    result=scan.merge_missing(project,detected,0,12)
    assert result['regions'][:len(before['regions'])]==before['regions']
    assert result['original_masks']['regions'][:len(before['original_masks']['regions'])]==before['original_masks']['regions']
    assert result['scanned_ranges']==[[0,12]] and project==before
    assert scan.uncovered(result,0,12)==[]
    path=tmp_path/'generated-supplement.json';masks.save(result,path)
    reopened=masks.load(path)
    assert reopened==result
    original=masks.original_project(reopened)
    assert next(r for r in original['regions'] if r['id']==auto['id'])==before['original_masks']['regions'][0]


def test_supplement_rejects_overlapping_output_without_touching_prior_edits(project):
    project['scanned_ranges']=[[4,8]];rect(project,4,7)
    before=copy.deepcopy(project)
    detected=dict(project,regions=[],scanned_ranges=[[0,12]])
    with pytest.raises(ValueError,match='protected frames'): scan.merge_missing(project,detected,0,12)
    assert project==before


def generated_video(tmp_path):
    path=tmp_path/'generated-geometric.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),6,(96,64))
    assert writer.isOpened()
    for fi in range(12): writer.write(np.full((64,96,3),30+fi*4,np.uint8))
    writer.release()
    return path


class Detector:
    weights='generated-detector';review_batch_size=2
    def __init__(self): self.frames=[]
    def detect_frames(self,batch,**kwargs):
        self.frames.extend(int(frame[0,0,0]) for frame in batch)
        return [[] for _ in batch]


def test_multiple_gaps_decode_only_requested_frames_and_keep_empty_coverage(tmp_path,monkeypatch):
    path=generated_video(tmp_path);detector=Detector();progress=[]
    actual=scan.scan_periods(path,detector,[[0,3],[9,12]],progress=lambda a,b:progress.append((a,b)))
    assert len(detector.frames)==6 and len(set(detector.frames))==6
    assert actual['regions']==[] and actual['scanned_ranges']==[[0,3],[9,12]]
    assert progress[-1]==(6,6) and detector.last_scan_timing['frames']==6
    previous=masks.inspect_source(path);previous['scanned_ranges']=[[3,9]]
    merged=scan.merge_missing(previous,actual,0,12)
    assert scan.uncovered(merged,0,12)==[]


def test_new_gap_objects_keep_unique_ids_without_automatic_cross_gap_mapping(tmp_path):
    path=generated_video(tmp_path)
    from kukkiri.detector import Detection
    class Shapes(Detector):
        def detect_frames(self,batch,**kwargs):
            mask=np.zeros((64,96),bool);mask[10:30,20:40]=True
            return [[Detection((20,10,40,30),.9,0,mask)] for _ in batch]
    result=scan.scan_periods(path,Shapes(),[[0,3],[9,12]],object_slots=2,separate_instances=True)
    assert len(result['regions'])==4
    assert len({r['id'] for r in result['regions']})==4
    assert len({r['object_id'] for r in result['regions']})==4
    assert len({r['slot_group'] for r in result['regions']})==2
    assert all(r['start'] in (0,9) and r['end'] in (2,11) for r in result['regions'])


def test_prefetch_scan_has_identical_masks_scene_cuts_and_frame_numbers(tmp_path,monkeypatch):
    path=generated_video(tmp_path)
    from kukkiri.detector import Detection
    class Shapes(Detector):
        def detect_frames(self,batch,**kwargs):
            mask=np.zeros((64,96),bool);mask[10:30,20:40]=True
            return [[Detection((20,10,40,30),.9,0,mask)] for _ in batch]
    monkeypatch.setenv('KUKKIRI_DETECT_PREFETCH','0');reference=masks.scan(path,Shapes())
    monkeypatch.setenv('KUKKIRI_DETECT_PREFETCH','1');detector=Shapes();actual=masks.scan(path,detector)
    assert actual==reference and detector.last_scan_timing['prefetch']
    assert detector.last_scan_timing['decode_wait_s']>=0


def test_prefetch_reads_next_batch_while_consumer_is_busy_and_closes_after_error():
    ahead=threading.Event()
    class Capture:
        frame=0;released=False
        def read(self):
            self.frame+=1
            if self.frame==3: ahead.set()
            if self.frame==5: raise RuntimeError('generated decode failure')
            return True,np.zeros((8,8,3),np.uint8)
        def release(self): self.released=True
    cap=Capture()
    with pytest.raises(RuntimeError,match='generated decode failure'):
        with scan.DecodedBatches(cap,0,8,2) as reader:
            assert len(next(reader))==2
            assert ahead.wait(2)  # The consumer has not asked for batch two yet.
            assert len(next(reader))==2
            next(reader)
    assert cap.released and reader.pool._shutdown


def test_later_gap_past_eof_keeps_earlier_detection_results(tmp_path,monkeypatch):
    path=generated_video(tmp_path);actual=masks.inspect_source(path)
    monkeypatch.setattr(masks,'inspect_source',lambda *a:dict(actual,frames=30))
    project=scan.scan_periods(path,Detector(),[[0,3],[20,30]])
    assert project['scanned_ranges']==[[0,3]]
    assert not project['scan_segments'][-1]['complete']
    assert project['scan_segments'][-1]['completed_stop']==20


@pytest.mark.parametrize('values',[None,{},[[1,1]],[[0,13]],[[True,2]],[[0.,2]]])
def test_invalid_ranges_are_rejected(project,values):
    with pytest.raises(ValueError): scan.ranges(values,project['frames'])
