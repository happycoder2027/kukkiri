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
    downloaded=download(actual)
    for left,right in zip(expected,actual):
        assert torch.equal(left.boxes.data,right.boxes.data)
        if left.masks is None: assert right.masks is None
        else:
            assert torch.equal(left.masks.data,right.masks.data)
            rows,masks=downloaded[id(right)]
            assert np.array_equal(rows,right.boxes.data.cpu().numpy())
            assert np.array_equal(masks,right.masks.data.cpu().numpy())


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
