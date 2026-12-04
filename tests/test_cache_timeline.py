"""Planning uses generated metadata only, with no decoder or GPU."""
from types import SimpleNamespace

import numpy as np

from kukkiri.cache_timeline import frame_spans,settings


def test_slider_combines_jobs_and_maps_cut_stride_to_source_frames():
    report={'processing_frames_total':7,'processing_fps':15.,'jobs':[
        {'spec':{'frames':[0,1,2,3,4]},'status':'reusable'},
        {'spec':{'frames':[2,3]},'status':'unknown'},
        {'spec':{'frames':[3,4,5]},'status':'new'}]}
    assert frame_spans(report,30,30.)==[(30,33,'reusable'),(34,35,'unknown'),
                                       (36,41,'new'),(42,43,'passthrough')]
    assert frame_spans(dict(report,processing_frames_total=0),0,30.)==[]


def test_preview_planning_uses_actual_cli_model_and_cache_options():
    cfg,weights=settings(['--model','kiyo-ltx-v1','--weights','generated-weights',
                          '--keep-fps','--no-ltx-compile','--max-1080p',
                          '--render-cache-gb','2','--render-cache-dir','generated-cache',
                          '--small-object-boost',
                          '--temporal-smoothing','0.8'], 'generated-source.mp4',None,'kiyo-v4',12)
    assert cfg.ltx and not cfg.ltx_compile and cfg.max_fps==0.
    assert cfg.max_pixels==1920*1088 and cfg.mask_padding==12
    assert cfg.render_cache_gb==2 and cfg.render_cache_dir=='generated-cache'
    assert cfg.temporal_smoothing==.8 and weights.name=='generated-weights'
    assert cfg.small_object_boost


def test_native_decoder_never_requests_eof_index_or_beyond_cut(monkeypatch):
    import sys
    import torch
    from kukkiri import video_io_gpu as gpu
    from pathlib import Path
    class Decoder:
        def __init__(self,*args): self.index=0; self.calls=[]
        def get_stream_metadata(self):
            return SimpleNamespace(num_frames=420,height=2,width=2,average_fps=30.)
        def seek_to_index(self,index): self.index=index
        def get_batch_frames(self,n):
            assert self.index<420, 'INVALID INDEX 420'
            self.calls.append(self.index); self.index+=1
            return [np.zeros((2,2,3),np.uint8)]
    monkeypatch.setitem(sys.modules,'PyNvVideoCodec',SimpleNamespace(OutputColorType=SimpleNamespace(RGB=0)))
    monkeypatch.setitem(sys.modules,'PyNvVideoCodec.decoders.SimpleDecoder',SimpleNamespace(SimpleDecoder=Decoder))
    monkeypatch.setattr(gpu,'_decoded_hw',lambda *a:(2,2))
    monkeypatch.setattr(gpu.GpuFrameStore,'_convert',lambda self,frames:frames)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:SimpleNamespace(synchronize=lambda:None))
    for end,expected in ((None,420),(1000,420),(97,97)):
        store=gpu.SharedFrameStore(Path('generated-not-opened.mp4'),end=end,batch=32)
        assert sum(map(len,store.iter_batches()))==expected
        assert store.dec.calls==list(range(expected))
        assert len(store)==expected
    store=gpu.GpuFrameStore(Path('generated-not-opened.mp4'),batch=32)
    assert sum(map(len,store.iter_batches()))==420
    assert store.dec.calls==list(range(420))


def test_decoder_preserves_streaming_when_metadata_has_no_frame_count(monkeypatch):
    import threading
    import pytest
    import torch
    from kukkiri import video_io_gpu as gpu
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:SimpleNamespace(synchronize=lambda:None))
    def store():
        value=gpu.GpuFrameStore.__new__(gpu.GpuFrameStore)
        value.n=0; value.batch=32; value._next=0; value._buf={}
        value._lock=threading.Lock(); value.decoded=0
        return value
    def generated_decoder():
        chunks=iter([([np.zeros((2,2,3),np.uint8) for _ in range(5)],5),([],0)])
        return lambda *args:next(chunks)
    monkeypatch.setattr(gpu,'_decode',generated_decoder())
    assert sum(map(len,store().iter_batches()))==5
    monkeypatch.setattr(gpu,'_decode',generated_decoder())
    value=store()
    assert value[4].shape==(2,2,3)
    with pytest.raises(IndexError): value[5]
