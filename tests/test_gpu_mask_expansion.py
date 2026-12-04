"""Parity for large-kernel expansion; generated arrays only."""
import os
import cv2,numpy as np,pytest,torch
from kukkiri.geometry import _dilate,blend_mask

pytestmark=pytest.mark.skipif(os.environ.get("KUKKIRI_TEST_CUDA")!="1",reason="explicit CUDA test")


@pytest.mark.parametrize("radius",[12,30,64])
def test_cuda_dilation_matches_opencv_at_edges_holes_and_sparse_pixels(radius):
    rng=np.random.default_rng(57)
    for kind in ("empty","full","holes","sparse"):
        m=np.zeros((384,512),np.uint8)
        if kind=="full": m[:]=1
        elif kind=="holes": m[0:330,90:]=1; m[180:240,210:265]=0
        elif kind=="sparse": m[rng.integers(0,384,30),rng.integers(0,512,30)]=1
        expected=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
        np.testing.assert_array_equal(_dilate(m,radius,"cuda"),expected)


def test_cuda_expansion_matches_full_cpu_feather_and_falls_back_on_memory_pressure(monkeypatch):
    m=np.zeros((1080,1080),bool); m[50:850,80:840]=True; m[300:350,400:450]=False
    rect=(0,0,900,900)
    expected=blend_mask(m,rect,m.shape,8)
    np.testing.assert_array_equal(blend_mask(m,rect,m.shape,8,device="cuda"),expected)
    import torch.nn.functional as F
    def fail(*a,**kw): raise torch.OutOfMemoryError("generated pressure")
    monkeypatch.setattr(F,"conv2d",fail)
    np.testing.assert_array_equal(blend_mask(m,rect,m.shape,8,device="cuda"),expected)


def test_cpu_and_cuda_scene_cut_flags_match_generated_scene_boundaries():
    from kukkiri.remaster import _cut_flags
    rng=np.random.default_rng(337)
    frames=[torch.from_numpy(rng.integers(low,high,(1080,1920,3),dtype=np.uint8))
            for low,high in ((0,20),(0,20),(220,255),(220,255),(0,20))]
    cpu,_=_cut_flags(frames,None,.3)
    cuda,_=_cut_flags([f.cuda() for f in frames],None,.3)
    assert cpu==cuda==[False,False,True,False,True]
