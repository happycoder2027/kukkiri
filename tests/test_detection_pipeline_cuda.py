"""Opt-in CUDA parity on generated arrays; no source media or model download."""
import os
from types import MethodType,SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark=pytest.mark.skipif(os.environ.get('KUKKIRI_TEST_CUDA')!='1',reason='explicit CUDA test')


@pytest.mark.parametrize('mixed_shapes',[False,True])
def test_bounded_native_masks_and_download_match_framework_with_empty_and_multiple_objects(mixed_shapes):
    from kukkiri.detector_backends import _yolo_class
    _yolo_class()  # Register the installed optional dependency path only.
    from ultralytics.models.yolo.segment import SegmentationPredictor
    from kukkiri.detection_pipeline import native_results,download
    device='cuda'
    counts=[0,1,2,7]
    originals=[np.zeros((1080,1920,3),np.uint8) for _ in counts]
    if mixed_shapes: originals[-1]=np.zeros((720,1280,3),np.uint8)
    predictor=SimpleNamespace(model=SimpleNamespace(names={0:'mosaic'}),args=SimpleNamespace(retina_masks=True),
                              batch=([f'generated-{i}' for i in range(len(counts))],None,None))
    predictor.construct_result=MethodType(SegmentationPredictor.construct_result,predictor)
    predictor.construct_results=MethodType(SegmentationPredictor.construct_results,predictor)
    torch.manual_seed(31)
    image=torch.zeros((len(counts),3,384,640),device=device)
    protos=torch.randn((len(counts),32,96,160),device=device)
    predictions=[]
    for count in counts:
        pred=torch.randn((count,38),device=device)
        if count:
            pred[:,:6]=torch.tensor([90,80,280,250,.9,0],device=device)
            pred[0,6:]=0  # One zero-area mask, correctly filtered by both paths.
        predictions.append(pred)
    expected=predictor.construct_results([p.clone() for p in predictions],image,originals,protos=protos)
    actual=native_results(predictor,[p.clone() for p in predictions],image,originals,protos)
    deferred=native_results(predictor,[p.clone() for p in predictions],image,originals,protos,defer_empty=True)
    downloaded=download(actual)
    for left,right in zip(expected,actual):
        assert torch.equal(left.boxes.data,right.boxes.data)
        if left.masks is None: assert right.masks is None
        else:
            assert torch.equal(left.masks.data,right.masks.data)
            rows,masks=downloaded[id(right)]
            assert np.array_equal(rows,right.boxes.data.cpu().numpy())
            assert np.array_equal(masks,right.masks.data.cpu().numpy())
    downloaded=download(deferred)
    for expected_frame,candidate in zip(expected,deferred):
        if candidate.masks is None:
            assert expected_frame.masks is None
            continue
        rows,masks=downloaded[id(candidate)]
        keep=np.any(masks,axis=(1,2))
        assert np.array_equal(rows[keep],expected_frame.boxes.data.cpu().numpy())
        assert np.array_equal(masks[keep],expected_frame.masks.data.cpu().numpy())


@pytest.mark.parametrize('dtype',[torch.float16,torch.float32])
@pytest.mark.parametrize('agnostic',[False,True])
def test_batch_candidate_filter_keeps_nms_order_ties_and_class_selection(dtype,agnostic):
    from kukkiri.detector_backends import _yolo_class
    _yolo_class()
    from ultralytics.utils.nms import non_max_suppression
    from kukkiri.detection_pipeline import batch_candidates
    torch.manual_seed(61)
    prediction=torch.rand((4,12,200),device='cuda',dtype=dtype)  # xywh, 3 scores, 5 mask coefficients
    prediction[:,:4]*=120
    prediction[0,4:7]=.1
    prediction[1,:4,:4]=torch.tensor([[25],[28],[12],[14]],device='cuda',dtype=dtype)
    prediction[1,4:7,:4]=torch.tensor([[.875,.875,.125,.5],[.875,.125,.875,.375],[.125,.125,.125,.125]],
                                      device='cuda',dtype=dtype)
    prediction[2,4:7,:3]=.5  # exact confidence boundary is rejected
    kwargs=dict(max_det=20,nc=3,end2end=False)
    expected=non_max_suppression(prediction.clone(),.5,.7,[0,2],agnostic,max_time_img=float('inf'),**kwargs)
    actual=batch_candidates((prediction.clone(),None),.5,.7,[0,2],agnostic,**kwargs)
    assert len(actual)==len(expected)
    for before,after in zip(expected,actual):
        assert torch.equal(before,after)


def test_mask_join_uses_contiguous_view_and_copies_gapped_or_separate_views():
    from kukkiri.detection_pipeline import join_masks
    parent=torch.arange(5*36,device='cuda',dtype=torch.uint8).reshape(5,6,6)
    combined=join_masks([parent[1:2],parent[2:4]])
    assert combined.data_ptr()==parent[1:].data_ptr()
    assert torch.equal(combined,parent[1:4])
    for pieces in ([parent[:1],parent[2:]], [parent[:1],parent[1:].clone()]):
        assert torch.equal(join_masks(pieces),torch.cat(pieces))


def test_compact_scene_counts_match_original_gpu_histograms_at_bin_boundaries():
    from kukkiri.detection_pipeline import scene_counts,cut_flags
    from kukkiri.remaster import _cut_flags
    rng=np.random.default_rng(53)
    for shape in ((1080,1920),(1080,1080),(109,191),(24,30)):
        for pattern in ('random','boundary'):
            frame=rng.integers(0,256,(*shape,3),np.uint8)
            if pattern=='boundary': frame=(frame%2*2+31).astype(np.uint8)
            original=_cut_flags([torch.from_numpy(frame).cuda()],None,.3)[1]
            current=cut_flags([scene_counts(frame)],None,'cuda')[1]
            assert torch.equal(current,original)


def test_host_cut_flags_match_cuda_with_checkpoints_and_threshold_boundaries():
    from kukkiri.detection_pipeline import cut_flags,cut_flags_host
    zero=np.zeros(512,np.float32)
    full=zero.copy();full[0]=2304
    rows=[]
    for shifted in (690,691,692,0,2304):
        row=zero.copy();row[:2]=[2304-shifted,shifted]
        rows.extend((full,row))
    host=previous=None
    for first in range(0,len(rows),3):
        batch=rows[first:first+3]
        expected,previous=cut_flags(batch,previous,'cuda')
        actual,host=cut_flags_host(batch,host,'cuda')
        assert actual==expected and torch.equal(host,previous.cpu())


def test_staged_cuda_oom_falls_back_on_the_same_prepared_frames():
    from kukkiri.detection_pipeline import AsyncYoloScan,PreparedFrames
    sent=[]

    def out_of_memory(image):
        raise torch.OutOfMemoryError('generated pressure')

    def postprocess(*args):
        pytest.fail('postprocessing should not be reached after inference runs out of memory')

    original_batch=object()
    predictor=SimpleNamespace(
        model=SimpleNamespace(pt=True,fp16=True),
        batch=original_batch,
        inference=out_of_memory,
        postprocess=postprocess,
    )

    def detect(frames,batch_size):
        sent.append(frames)
        return [[] for _ in frames]

    detector=SimpleNamespace(device='cuda',batch_capacity=16,model=SimpleNamespace(predictor=predictor),detect_frames=detect)
    buffered=AsyncYoloScan(detector)
    buffered.warmed=True
    frame=np.zeros((64,64,3),np.uint8)
    frames=PreparedFrames([frame]*2,np.zeros((2,3,64,64),np.uint8))
    try:
        assert buffered.submit(frames,16)()==[[],[]]
        assert buffered.fallback and len(sent)==1 and sent[0] is frames
        assert predictor.batch is original_batch
    finally:
        buffered.close()


def test_scan_graph_replays_new_pixels_and_uses_eager_for_partial_batch():
    from kukkiri.detection_pipeline import AsyncYoloScan

    inputs = [torch.arange(16,device='cuda').reshape(16,1),torch.full((16,1),4,device='cuda'),
              torch.full((9,1),8,device='cuda')]
    predictor = SimpleNamespace(inference=lambda image: image*3+1)
    scan = AsyncYoloScan(SimpleNamespace(device='cuda'),graph_enabled=True)
    try:
        with torch.inference_mode():
            for image in inputs:
                assert torch.equal(scan._forward(predictor,image,16),predictor.inference(image))
        assert scan.graph_replays==2 and scan.graph_capture_s>0
    finally:
        scan.close()
    assert scan.graph is None


def test_scan_graph_capture_failure_retries_same_image_eagerly_and_only_once(monkeypatch):
    from kukkiri import detection_pipeline

    attempts=[]

    def cannot_capture(forward,image):
        attempts.append(image)
        raise torch.OutOfMemoryError('generated graph memory pressure')

    monkeypatch.setattr(detection_pipeline,'CudaGraphForward',cannot_capture)
    scan = detection_pipeline.AsyncYoloScan(SimpleNamespace(device='cuda'),graph_enabled=True)
    predictor = SimpleNamespace(inference=lambda image: image+1)
    image = torch.ones((16,1),device='cuda')
    try:
        for _ in range(2):
            assert torch.equal(scan._forward(predictor,image,16),image+1)
        assert len(attempts)==1 and attempts[0] is image
        assert scan.graph is None and scan.graph_replays==0
    finally:
        scan.close()


@pytest.mark.parametrize('shape',[(720,1280,32,432),(301,533,5,432),(1080,1920,32,560)])
def test_rfdetr_scan_preparer_matches_per_frame_input_and_scene_cuts(shape):
    from kukkiri import detector,remaster
    h,w,n,res=shape
    rng=np.random.default_rng(h)
    torch.manual_seed(w)
    owner=SimpleNamespace(_trt_batch=32,_trt_res=res,_trt_mean=torch.rand(1,3,1,1,device='cuda'),
                          _trt_std=torch.rand(1,3,1,1,device='cuda')+.5)
    frames=[rng.integers(0,256,(h,w,3),dtype=np.uint8) for _ in range(n)]
    preparer=detector.RfdetrScanPreparer(owner)
    try:
        for _ in range(4): batch=preparer.prepare(frames)  # Reuse every pinned ring slot.
        torch.cuda.synchronize()
        expected=(detector._model_input(frames,'cuda',res)-owner._trt_mean)/owner._trt_std
        cuts,hist=remaster._cut_flags([torch.from_numpy(f).cuda() for f in frames],None,.3)
        new_cuts,new_hist=remaster._cut_flags_from_areas(batch.cut_areas,None,.3)
        assert torch.equal(expected,batch.images)
        assert cuts==new_cuts and torch.equal(hist,new_hist)
    finally:
        preparer.close()
