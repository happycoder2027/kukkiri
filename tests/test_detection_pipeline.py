"""Generated arrays and tiny geometric clips; no CUDA or personal media."""
from types import SimpleNamespace
import threading
import zlib
import struct
import json

import cv2
import numpy as np
import pytest
import torch

from kukkiri import detection_pipeline as pipeline, detection_checkpoint as checkpoint, mask_review as masks
from kukkiri.detector import Detection
from kukkiri.mask_instances import MaskIoUCache, mask_iou
from kukkiri.remaster import _cut_flags


@pytest.mark.parametrize('shape',[(24,30),(37,65),(64,96),(109,191),(1080,1920),(1080,1080)])
def test_integral_scene_bins_match_adaptive_area_including_nondivisible_sizes(shape):
    rng=np.random.default_rng(27)
    frames=[rng.integers(0,256,(*shape,3),np.uint8)]
    frames.extend(np.full((*shape,3),value,np.uint8) for value in (0,31,32,63,64,127,128,255))
    old_cuts,old_hist=_cut_flags([torch.from_numpy(frame) for frame in frames],None,.3)
    cuts,hist=pipeline.cut_flags([pipeline.scene_counts(frame) for frame in frames],None,'cpu')
    assert cuts==old_cuts
    assert torch.equal(hist,old_hist)
    for frame in frames:
        expected=_cut_flags([torch.from_numpy(frame)],None,.3)[1]
        actual=pipeline.cut_flags([pipeline.scene_counts(frame)],None,'cpu')[1]
        assert torch.equal(actual,expected)


def test_roi_iou_is_exact_for_holes_empty_masks_noncontiguous_arrays_and_resize():
    rng=np.random.default_rng(31)
    values=[rng.random((48,64))>.8,np.zeros((48,64),bool),np.ones((48,64),bool)]
    sparse=np.zeros((48,64),bool);sparse[10:17,9:13]=True
    values.extend([sparse,sparse[::-1],np.ones((23,19),bool),None])
    compare=MaskIoUCache()
    for a in values:
        for b in values:
            assert compare(a,b)==mask_iou(a,b)


def test_fast_input_uses_an_extra_prepare_worker_on_larger_cpus(monkeypatch):
    monkeypatch.delenv('KUKKIRI_DETECT_CPU_WORKERS',raising=False)
    monkeypatch.setattr('os.cpu_count',lambda:8)
    assert pipeline.cpu_workers()==2
    assert pipeline.cpu_workers(fast_input=True)==3
    monkeypatch.setattr('os.cpu_count',lambda:4)
    assert pipeline.cpu_workers(fast_input=True)==1
    monkeypatch.setenv('KUKKIRI_DETECT_CPU_WORKERS','4')
    assert pipeline.cpu_workers(fast_input=True)==4


def test_binary_and_legacy_journal_roundtrip_identical_pixels_and_optional_masks():
    mask=np.zeros((37,65),bool);mask[3:19,7:33]=True;mask[6:11,9:13]=False
    detections=[[Detection((7,3,33,19),.8125,0,mask),Detection((1,2,3,4),.9,2,None)],[]]
    histogram=torch.arange(512,dtype=torch.float32)/512
    for binary in (True,False):
        payload=checkpoint.encode_batch([False,True],detections,histogram,binary=binary)
        raw=zlib.decompress(payload)
        data,actual=checkpoint.decode_batch(raw)
        assert data['cuts']==[False,True] and data['histogram']==histogram.tolist()
        assert actual[1]==[] and actual[0][1].mask is None
        assert actual[0][0].box==(7,3,33,19) and actual[0][0].score==.8125
        assert np.array_equal(actual[0][0].mask,mask)
        if binary:
            with pytest.raises(ValueError): checkpoint.decode_batch(raw[:-1])
            with pytest.raises(ValueError): checkpoint.decode_batch(raw+b'extra')


def test_box_local_journal_stores_only_crops_and_reads_older_full_frame_batches(monkeypatch):
    from kukkiri.box_mask import BoxMask
    mask=np.zeros((720,1280),bool);mask[300:340,500:560]=True;mask[310:320,510:520]=False
    empty=np.zeros((720,1280),bool)
    detections=[[Detection((500,300,560,340),.75,0,BoxMask.from_dense(mask)),Detection((0,0,1,1),.5,0,empty)]]
    histogram=torch.zeros(512)
    raw=zlib.decompress(checkpoint.encode_batch([False],detections,histogram))
    assert raw.startswith(checkpoint.BOX_MAGIC) and len(raw)<4096  # a full frame alone is 115,200 bytes
    _,actual=checkpoint.decode_batch(raw)
    assert isinstance(actual[0][0].mask,BoxMask) and np.array_equal(actual[0][0].mask.dense(),mask)
    assert not actual[0][1].mask.any() and actual[0][1].mask.shape==(720,1280)
    monkeypatch.setenv('KUKKIRI_DETECT_BOX_MASKS','0')
    _,dense=checkpoint.decode_batch(raw)
    assert type(dense[0][0].mask) is np.ndarray and np.array_equal(dense[0][0].mask,mask)
    # Journals written before box-local storage still replay.
    header=json.dumps(dict(cuts=[False],histogram=[0.]*512,detections=[[dict(box=[500,300,560,340],score=.75,label=0,
                      mask={'shape':[720,1280],'bytes':115200})]]),separators=(',',':')).encode()
    old=checkpoint.MAGIC+struct.pack('<I',len(header))+header+np.packbits(mask).tobytes()
    _,legacy=checkpoint.decode_batch(old)
    assert np.array_equal(np.asarray(legacy[0][0].mask),mask)
    for broken in (raw[:-1],raw+b'x'):
        with pytest.raises(ValueError): checkpoint.decode_batch(broken)


def generated_video(tmp_path):
    path=tmp_path/'generated-pipeline.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),6,(96,64))
    assert writer.isOpened()
    for frame in range(12): writer.write(np.full((64,96,3),32 if frame<6 else 224,np.uint8))
    writer.release()
    return path


class Detector:
    weights='generated-detector';review_batch_size=2;device='cpu'
    def __init__(self,*,background=False,fail=None):
        self.background=background;self.fail=fail;self.calls=0;self.frames=0;self.closed=False
    def scan_preparer(self):
        if not self.background: return None
        return SimpleNamespace(workers=2,prepare=lambda frames:pipeline.PreparedFrames(
            frames,scene_counts=[pipeline.scene_counts(frame) for frame in frames]),
            close=lambda:setattr(self,'closed',True))
    def detect_frames(self,frames,**kwargs):
        self.calls+=1
        if self.calls==self.fail: raise RuntimeError('generated inference failure')
        self.frames+=len(frames)
        mask=np.zeros((64,96),bool);mask[10:30,20:40]=True
        return [[Detection((20,10,40,30),.9,0,mask)] for _ in frames]


def test_background_scan_replays_legacy_progress_and_keeps_same_scene_cuts(tmp_path,monkeypatch):
    video=generated_video(tmp_path);root=tmp_path/'progress'
    monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','0')
    with pytest.raises(RuntimeError,match='inference'):
        masks.scan(video,Detector(fail=4),checkpoint_dir=root)
    monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','1')
    detector=Detector(background=True);reused=[]
    actual=masks.scan(video,detector,checkpoint_dir=root,on_resume=reused.append)
    reference=masks.scan(video,Detector())
    assert actual==reference and actual['cuts']==[6]
    assert reused==[2,2,2] and detector.frames==6 and detector.closed
    assert len(list(root.glob('*.sqlite3')))==1
    assert detector.last_scan_timing['background_results']


def test_background_consumer_overlaps_next_detection_but_progress_is_committed(tmp_path):
    video=generated_video(tmp_path);root=tmp_path/'progress'
    detected_next=threading.Event();observed=[]
    class Concurrent(Detector):
        def detect_frames(self,*a,**kw):
            result=super().detect_frames(*a,**kw)
            if self.calls==2: detected_next.set()
            return result
    detector=Concurrent(background=True)
    def progress(done,total):
        if done==2:
            assert detected_next.wait(2),'Next inference did not overlap the CPU consumer'
            import sqlite3
            with sqlite3.connect(str(next(root.glob('*.sqlite3')))) as db:
                assert db.execute('SELECT max(stop) FROM chunks').fetchone()[0]>=done
        observed.append(done)
    actual=masks.scan(video,detector,checkpoint_dir=root,progress=progress)
    assert observed==[2,4,6,8,10,12] and actual['scan_status']['complete'] and detector.closed


def test_deferred_detector_can_submit_next_batch_before_cpu_materializes_current_result(tmp_path):
    video=generated_video(tmp_path)
    second_submitted=threading.Event()

    class Deferred(Detector):
        def scan_submitter(self, *, remaining_frames):
            self.remaining_frames=remaining_frames
            return SimpleNamespace(submit=self.submit,close=lambda:setattr(self,'closed_submission',True))

        def submit(self,batch,batch_size):
            result=self.detect_frames(batch,batch_size=batch_size)
            call=self.calls
            if call==2:
                second_submitted.set()

            def finish():
                if call==1:
                    assert second_submitted.wait(2), 'The CPU consumer blocked the next submission'
                return result

            return finish

    detector=Deferred(background=True)
    actual=masks.scan(video,detector,checkpoint_dir=tmp_path/'progress')
    assert actual==masks.scan(video,Detector())
    assert detector.closed and detector.closed_submission and detector.remaining_frames==12


def test_lada_graph_is_scoped_to_long_standard_cuda_scans(monkeypatch):
    from kukkiri.detector_backends import YoloMosaicDetector

    monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','1')
    monkeypatch.setenv('KUKKIRI_DETECT_BATCH_POSTPROCESS','1')
    monkeypatch.setenv('KUKKIRI_DETECT_ASYNC_DOWNLOAD','1')
    monkeypatch.setenv('KUKKIRI_DETECT_CUDA_GRAPH','1')
    monkeypatch.setattr(pipeline,'AsyncYoloScan',lambda detector,graph_enabled: graph_enabled)
    detector=YoloMosaicDetector.__new__(YoloMosaicDetector)
    detector.device='cuda'
    detector.backend='lada-v4-fast'
    detector.review_batch_size=16
    assert detector.scan_submitter(remaining_frames=1023) is False
    assert detector.scan_submitter(remaining_frames=1024) is True
    detector.review_batch_size=8
    assert detector.scan_submitter(remaining_frames=2000) is False
    detector.review_batch_size=16
    monkeypatch.setenv('KUKKIRI_DETECT_CUDA_GRAPH','0')
    assert detector.scan_submitter(remaining_frames=2000) is False


def test_checkpoint_write_and_tracking_overlap_before_progress(tmp_path,monkeypatch):
    from kukkiri.tracker import GappedTracker
    video=generated_video(tmp_path)
    root=tmp_path/'progress'
    write_started,track_started=threading.Event(),threading.Event()
    append=checkpoint.Journal.append
    push=GappedTracker.push

    def concurrent_append(journal,first,*args):
        if first==0:
            write_started.set()
            assert track_started.wait(2), 'Tracking waited for the checkpoint write'
        append(journal,first,*args)

    def concurrent_push(tracker,frame,detections):
        if frame==0:
            track_started.set()
            assert write_started.wait(2), 'Writing waited for tracking'
        return push(tracker,frame,detections)

    monkeypatch.setattr(checkpoint.Journal,'append',concurrent_append)
    monkeypatch.setattr(GappedTracker,'push',concurrent_push)
    detector=Detector(background=True)
    result=masks.scan(video,detector,checkpoint_dir=root)
    assert result==masks.scan(video,Detector())
    assert detector.last_scan_timing['checkpoint_wait_s']>=0


def test_background_checkpoint_failure_preserves_last_durable_progress(tmp_path,monkeypatch):
    video=generated_video(tmp_path)
    root=tmp_path/'progress'
    append=checkpoint.Journal.append

    def fail_second(journal,first,*args):
        if first==2:
            raise OSError('generated checkpoint write failure')
        append(journal,first,*args)

    monkeypatch.setattr(checkpoint.Journal,'append',fail_second)
    done=[]
    with pytest.raises(OSError,match='checkpoint write failure'):
        masks.scan(video,Detector(background=True),checkpoint_dir=root,progress=lambda frame,total:done.append(frame))
    assert done==[2]
    monkeypatch.setattr(checkpoint.Journal,'append',append)
    resumed=Detector(background=True)
    assert masks.scan(video,resumed,checkpoint_dir=root)==masks.scan(video,Detector())
    assert resumed.frames==10


def test_background_callback_failure_propagates_and_retains_resumable_prefix(tmp_path):
    video=generated_video(tmp_path);root=tmp_path/'progress';detector=Detector(background=True)
    def fail(done,total): raise RuntimeError('generated callback failure')
    with pytest.raises(RuntimeError,match='callback'):
        masks.scan(video,detector,checkpoint_dir=root,progress=fail)
    assert detector.closed
    resumed=Detector(background=True)
    actual=masks.scan(video,resumed,checkpoint_dir=root)
    assert actual==masks.scan(video,Detector()) and resumed.frames==10


def test_parallel_mask_encoder_failure_cannot_report_success(tmp_path,monkeypatch):
    video=generated_video(tmp_path);detector=Detector(background=True)
    def fail(mask): raise RuntimeError('generated mask encoder failure')
    monkeypatch.setattr(masks,'pack_mask',fail)
    with pytest.raises(RuntimeError,match='mask encoder'):
        masks.scan(video,detector,checkpoint_dir=tmp_path/'progress')
    assert detector.closed


def test_interpolation_keeps_exact_pixels_for_moving_holes_and_empty_endpoints(monkeypatch):
    from kukkiri.tracker import _interpolate_mask
    a=np.zeros((83,127),bool);a[3:46,4:39]=True;a[7:16,9:22]=False
    b=np.zeros_like(a);b[18:69,41:113]=True;b[27:40,57:71]=False
    for left,right in ((a,b),(a[::-1],b),(np.zeros_like(a),b)):
        for time in (.1,.25,.5,.9):
            monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','0');expected=_interpolate_mask(left,right,time)
            monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','1');actual=_interpolate_mask(left,right,time)
            assert np.array_equal(actual,expected)


def test_cpu_worker_setting_is_bounded_and_validated(monkeypatch):
    for value,expected in [('0',0),('2',2),('8',8),('99',8)]:
        monkeypatch.setenv('KUKKIRI_DETECT_CPU_WORKERS',value)
        assert pipeline.cpu_workers()==expected
    monkeypatch.setenv('KUKKIRI_DETECT_CPU_WORKERS','bad')
    with pytest.raises(ValueError,match='integer'): pipeline.cpu_workers()


def test_preparation_keeps_scene_counts_while_model_initializes(monkeypatch):
    monkeypatch.setenv('KUKKIRI_DETECT_CPU_WORKERS','0')
    predictor=SimpleNamespace(model=None,imgsz=None)
    preparer=pipeline.ScanPreparer(SimpleNamespace(model=SimpleNamespace(predictor=predictor)))
    frame=np.zeros((96,64,3),np.uint8)
    try:
        batch=preparer.prepare([frame])
    finally:
        preparer.close()
    assert batch[0] is frame and batch.images is None
    assert batch.scene_counts[0][0]==2304


def test_decoder_continues_during_preparation_and_all_three_stages_close():
    from kukkiri.detection_scan import DecodedBatches
    ahead=threading.Event()
    class Capture:
        count=0;closed=False
        def read(self):
            self.count+=1
            if self.count==3: ahead.set()
            return True,np.full((4,4,3),self.count,np.uint8)
        def release(self): self.closed=True
    cap=Capture()
    def prepare(frames):
        if int(frames[0][0,0,0])==1: assert ahead.wait(2)
        return pipeline.PreparedFrames(frames)
    with DecodedBatches(cap,0,8,2,prepare=prepare) as reader:
        result=[int(frame[0,0,0]) for batch in reader for frame in batch]
    assert result==list(range(1,9)) and cap.closed
    assert reader.pool._shutdown and reader.prepare_pool._shutdown


@pytest.mark.parametrize('first,stop',[(0,18),(1,5),(7,13),(17,18)])
def test_native_decoder_matches_external_strict_decoder_for_generated_h264_bframes(tmp_path,monkeypatch,first,stop):
    import subprocess
    from kukkiri.tools import tool
    from kukkiri.detection_scan import FFmpegCapture
    source=tmp_path/'generated-color-h264.mp4'
    subprocess.run([tool('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error',
        '-f','lavfi','-i','testsrc2=size=98x66:rate=6','-frames:v','18',
        '-c:v','libx264','-g','6','-bf','3','-pix_fmt','yuv420p',str(source)],check=True)
    project=masks.inspect_source(source)
    monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','1')
    monkeypatch.setattr('os.cpu_count',lambda:8)
    outputs=[]
    for native,fast in (('0',False),('1',False),('1',True)):
        monkeypatch.setenv('KUKKIRI_DETECT_NATIVE_DECODE',native)
        cap=FFmpegCapture(source,project,first,stop,fast_input=fast)
        frames=[]
        try:
            for _ in range(stop-first):
                ok,frame=cap.read();assert ok;frames.append(frame)
        finally: cap.release()
        if fast: assert cap.timing()['decode_threads']==4
        outputs.append(frames)
    assert all(np.array_equal(a,b) and np.array_equal(a,c) for a,b,c in zip(*outputs))
