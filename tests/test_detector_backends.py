from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
import torch

from kukkiri import detector_backends as backends


def model(monkeypatch,tmp_path,*,wrong_shape=False,task="segment",names=None):
    path=tmp_path/"generated-checkpoint.pt"; path.write_bytes(b"generated model placeholder")
    class Fake:
        def __init__(self,path):
            self.task=task; self.names=names or {0:"mosaic_nsfw",1:"mosaic_sfw_head",2:"watermark",3:"uncensored"}
        def predict(self,frames,**kwargs):
            assert kwargs["retina_masks"] and not kwargs["save"] and not kwargs["show"]
            out=[]
            for frame in frames:
                h,w=frame.shape[:2]
                mask=torch.zeros((4,h+int(wrong_shape),w))
                mask[:,10:30,20:40]=1; mask[:,15:20,25:30]=0
                out.append(SimpleNamespace(masks=SimpleNamespace(data=mask),boxes=SimpleNamespace(
                    xyxy=torch.tensor([[20,10,40,30]]*4),conf=torch.tensor([.9,.8,.9,.9]),cls=torch.arange(4))))
            return out
    monkeypatch.setattr(backends,"_yolo_class",lambda:Fake)
    return path


def test_adapter_maps_mosaics_faces_and_holes_without_watermarks_or_uncensored_classes(monkeypatch,tmp_path):
    d=backends.YoloMosaicDetector(model(monkeypatch,tmp_path),device="cpu")
    frames=[np.zeros((64,96,3),np.uint8),torch.zeros((64,96,3),dtype=torch.uint8)]
    out=d.detect_frames(frames)
    assert len(out)==2
    for detections in out:
        assert [x.label for x in detections]==[0,2]
        assert detections[0].box==(20,10,40,30)
        assert detections[0].mask.shape==(64,96)
        assert detections[0].mask[11,21] and not detections[0].mask[16,26]


def test_letterbox_coordinate_mismatch_is_reported_instead_of_saving_misaligned_masks(monkeypatch,tmp_path):
    d=backends.YoloMosaicDetector(model(monkeypatch,tmp_path,wrong_shape=True),device="cpu")
    with pytest.raises(RuntimeError,match="aligned"):
        d.detect_frame(np.zeros((64,96,3),np.uint8))


def test_gpu_memory_retry_reduces_batch_without_losing_frames(monkeypatch,tmp_path):
    d=backends.YoloMosaicDetector(model(monkeypatch,tmp_path),device="cpu")
    d.batch_capacity=16
    predict=d.model.predict; calls=[]
    def pressure(frames,**kwargs):
        calls.append(len(frames))
        if len(frames)>2: raise torch.OutOfMemoryError("generated pressure")
        return predict(frames,**kwargs)
    monkeypatch.setattr(d.model,"predict",pressure)
    frames=[np.zeros((64,96,3),np.uint8)]*9
    result=d.detect_frames(frames,batch_size=16)
    assert len(result)==9 and all(len(r)==2 for r in result)
    assert d.batch_capacity==2 and calls[:3]==[9,4,2]


def test_review_batch_limit_can_exceed_old_capacity_and_retry_without_frame_loss(monkeypatch,tmp_path):
    d=backends.YoloMosaicDetector(model(monkeypatch,tmp_path),device='cpu')
    backends.configure_review_batch(d,32)
    calls=[];predict=d.model.predict
    def limited(frames,**kwargs):
        calls.append(len(frames))
        if len(frames)>8: raise torch.OutOfMemoryError('generated capacity limit')
        return predict(frames,**kwargs)
    monkeypatch.setattr(d.model,'predict',limited)
    result=d.detect_frames([np.zeros((48,64,3),np.uint8) for _ in range(35)],batch_size=32)
    assert len(result)==35 and calls[:3]==[32,16,8]
    assert d.review_batch_size==d.batch_capacity==8


def test_trt_batch_limit_keeps_fixed_engine_capacity():
    detector=SimpleNamespace(trt=True,_trt_batch=32)
    backends.configure_review_batch(detector,64)
    assert detector._trt_batch==32 and not hasattr(detector,'review_batch_size')


@pytest.mark.parametrize("task,names",[("detect",{0:"mosaic"}),("segment",{0:"person",1:"car"})])
def test_incompatible_checkpoints_rejected(monkeypatch,tmp_path,task,names):
    with pytest.raises(ValueError): backends.YoloMosaicDetector(model(monkeypatch,tmp_path,task=task,names=names),device="cpu")


def test_preset_download_verifies_hash_and_reuses_cache(monkeypatch,tmp_path):
    from kukkiri import weights
    content=b"generated checkpoint content"
    digest=hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(backends.PRESETS,"generated",("generated.pt",len(content),digest))
    monkeypatch.setitem(backends.CHOICES,"generated","Generated test")
    calls=[]
    def fetch(url,part,size,log,**kwargs):
        calls.append(url); part.write_bytes(content)
        return hashlib.sha256(content),len(content)
    monkeypatch.setattr(weights,"_fetch",fetch)
    a=backends.preset_weights("generated",tmp_path)
    assert a.read_bytes()==content
    assert backends.preset_weights("generated",tmp_path)==a and len(calls)==1
    assert backends.REVISION in calls[0]


def test_bad_preset_download_never_becomes_a_model_file(monkeypatch,tmp_path):
    from kukkiri import weights
    monkeypatch.setitem(backends.PRESETS,"generated",("bad.pt",3,"0"*64))
    monkeypatch.setitem(backends.CHOICES,"generated","Generated test")
    def fetch(url,part,size,log,**kwargs):
        part.write_bytes(b"bad"); return hashlib.sha256(b"bad"),3
    monkeypatch.setattr(weights,"_fetch",fetch)
    with pytest.raises(RuntimeError,match="checksum"): backends.preset_weights("generated",tmp_path)
    assert not (tmp_path/"bad.pt").exists()


def test_offline_nms_finishes_batch_without_the_live_prediction_time_limit():
    raw,protos=object(),object()
    frames=[np.zeros((16,16,3),np.uint8)]*4
    def nms(predictions,*args,**kwargs):
        assert predictions is raw and kwargs["max_time_img"]==float("inf")
        assert kwargs["nc"]==2 and kwargs["max_det"]==100
        return [f"frame-{i}" for i in range(4)]
    def construct(detections,img,orig,**kwargs):
        assert orig is frames and kwargs["protos"] is protos
        return detections
    predictor=SimpleNamespace(args=SimpleNamespace(conf=.15,iou=.7,classes=[0,1],agnostic_nms=False,max_det=100),
                              model=SimpleNamespace(names={0:"mosaic",1:"head"}),construct_results=construct)
    assert backends._complete_postprocess(predictor,(raw,protos),None,frames,nms)==[f"frame-{i}" for i in range(4)]


def test_restoration_uses_chosen_detector_and_does_not_load_it_for_reviewed_masks(monkeypatch,tmp_path):
    from kukkiri import detector,device,remaster,restorer
    monkeypatch.setattr(detector,"CensorDetector",lambda *a,**kw:pytest.fail("RF-DETR must not load"))
    monkeypatch.setattr(restorer,"VideoRestorer",lambda *a,**kw:SimpleNamespace())
    monkeypatch.setattr(device,"pick",lambda:device.Device.CPU)
    monkeypatch.setattr(device,"half_broken",lambda:False)
    monkeypatch.setattr(remaster,"_small_card",lambda:False)
    calls=[]; chosen=object()
    monkeypatch.setattr(backends,"create",lambda backend,**kw:calls.append((backend,kw)) or chosen)
    cfg=remaster.RemasterConfig(detector_backend="lada-v4-fast")
    actual,_=remaster._build_models(tmp_path,cfg,.07,1)
    assert actual is chosen and calls==[("lada-v4-fast",{"weights":None,"threshold":.07,"device":"cpu"})]
    from dataclasses import replace
    cfg=replace(cfg,mask_review={"regions":[]})
    actual,_=remaster._build_models(tmp_path,cfg,.07,1)
    assert actual is None and len(calls)==1


def test_rfdetr_scan_preparer_needs_tensorrt_and_can_be_disabled(monkeypatch):
    from kukkiri.detector import CensorDetector
    owner=SimpleNamespace(trt=False)
    assert CensorDetector.scan_preparer(owner) is None
    owner.trt=True
    monkeypatch.setenv("KUKKIRI_DETECT_RFDETR_PREPARE","0")
    assert CensorDetector.scan_preparer(owner) is None
