"""Persistent-worker cache/protocol use fake CPU models and generated metadata."""
import io
import json
from types import SimpleNamespace

import pytest
import torch

from kukkiri import detection_worker as worker,detector_backends,mask_review as masks


class FakeYOLO:
    loads=0
    def __init__(self,path,**kw):
        type(self).loads+=1
        self.weights=str(path); self.threshold=kw['threshold']; self.backend=kw['backend']
        self.model=SimpleNamespace(model=torch.nn.Linear(2,2),predictor=object())
        def move(device): self.model.model.to(device); self.model.predictor=None
        self.model.to=move


@pytest.fixture
def cache(tmp_path,monkeypatch):
    FakeYOLO.loads=0
    monkeypatch.setattr(detector_backends,'YoloMosaicDetector',FakeYOLO)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    path=tmp_path/'generated-weights.pt'; path.write_bytes(b'generated fake weights')
    return worker.CPUDetectorCache(),path


def test_warm_cache_retains_one_cpu_model_updates_confidence_and_invalidates_revision(cache):
    store,path=cache
    first,reused=store.acquire('yolo-custom',path,device='cpu',threshold=.15)
    assert not reused and FakeYOLO.loads==1
    store.park()
    assert first.model.predictor is None
    assert next(first.model.model.parameters()).device.type=='cpu'
    second,reused=store.acquire('yolo-custom',path,device='cpu',threshold=.08)
    assert reused and first is second and second.threshold==.08 and FakeYOLO.loads==1
    path.write_bytes(b'updated generated weights revision')
    third,reused=store.acquire('yolo-custom',path,device='cpu')
    assert not reused and third is not first and FakeYOLO.loads==2
    store.clear(); assert store.detector is None and store.key is None


def test_rf_park_discards_engine_and_buffers_but_retains_cpu_network(cache,monkeypatch):
    from kukkiri import detector
    store,path=cache
    fake=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(model=torch.nn.Linear(2,2),device='cpu')))
    monkeypatch.setattr(detector,'CensorDetector',lambda *a,**kw:fake)
    model,reused=store.acquire('rfdetr',path,size='seg_medium',device='cuda')
    assert model.trt and not reused
    for field in ('_trt_ctx','_trt_engine','_trt_bufs','_trt_mean','_trt_std'): setattr(model,field,object())
    store.park()
    assert all(not hasattr(model,f) for f in ('_trt_ctx','_trt_engine','_trt_bufs','_trt_mean','_trt_std'))
    again,reused=store.acquire('rfdetr',path,size='seg_medium',device='cuda')
    assert reused and again is fake


def test_worker_serves_multiple_ranges_without_reloading_and_recovers_from_bad_request(cache,monkeypatch,tmp_path):
    _,path=cache
    source=tmp_path/'generated-metadata.mp4'; source.write_bytes(b'generated metadata only')
    project=masks.new_project(source,96,64,10.,20)
    monkeypatch.setattr(masks,'inspect_source',lambda *a:project)
    spans=[]
    def scan(source,detector,**kw):
        spans.append((kw['start_s'],kw['duration_s'],detector.threshold))
        kw['progress'](1,1)
        return project
    monkeypatch.setattr(masks,'scan',scan)
    requests=[]
    for i in range(2):
        requests.append(json.dumps({'id':str(i),'args':[str(source),'-o',str(tmp_path/f'out-{i}.json'),
            '--detector','yolo-custom','--detector-weights',str(path),'--device','cpu',
            '--start',str(i*.5),'--duration','.5','--threshold',str(.1+i*.05)]}))
    events=[]
    worker.serve(io.StringIO('not-json\n'+'\n'.join(requests)+'\n'),events.append)
    done=[e for e in events if e['event']=='done']
    assert [e['code'] for e in done]==[1,0,0]
    assert [e['report']['reused'] for e in done[1:]]==[False,True]
    assert FakeYOLO.loads==1 and len(spans)==2
    assert spans[1][:2]==(.5,.5) and spans[1][2]==pytest.approx(.15)


@pytest.mark.parametrize('args',[['--gap','121'],['--threshold','nan'],['--threshold','0']])
def test_invalid_warm_worker_settings_rejected(args):
    with pytest.raises(ValueError): worker.arguments(['generated.mp4','-o','generated.json',*args])


def test_worker_reuses_one_model_for_disjoint_ranges_and_reports_pipeline_timings(cache,monkeypatch,tmp_path):
    store,path=cache
    source=tmp_path/'generated-metadata.mp4';source.write_bytes(b'generated source metadata')
    project=masks.new_project(source,96,64,10.,20)
    monkeypatch.setattr(masks,'inspect_source',lambda *a:copy_project())
    def copy_project(): return dict(project,regions=[],cuts=[])
    calls=[]
    def scan(source,detector,**kw):
        first=round(kw['start_s']*10);stop=first+round(kw['duration_s']*10)
        calls.append((first,stop,detector.review_batch_size))
        detector.last_scan_timing={'frames':stop-first,'inference_s':.01,'decode_s':.02,'decode_wait_s':.005,'batch_size':32,'prefetch':True}
        return dict(copy_project(),scanned_ranges=[[first,stop]],detector={'backend':'yolo-custom'},
            scan_status=dict(first=first,completed_stop=stop,requested_stop=stop,complete=True))
    monkeypatch.setattr(masks,'scan',scan)
    ranges=tmp_path/'generated-ranges.json';ranges.write_text('[[0,5],[15,20]]')
    args=worker.arguments([str(source),'-o',str(tmp_path/'masks.json'),'--detector','yolo-custom',
        '--detector-weights',str(path),'--device','cpu','--batch-size','32','--ranges-file',str(ranges)])
    report=worker.detect(args,store)
    assert calls==[(0,5,32),(15,20,32)] and FakeYOLO.loads==1
    assert report['timing']['frames']==10 and report['timing']['inference_s']==.02
    assert report['timing']['decode_wait_s']==.01


def test_detector_can_retain_gpu_policy_then_eject_to_ram_without_gpu_work(cache,monkeypatch,tmp_path):
    store,path=cache
    source=tmp_path/'generated-metadata.mp4'; source.write_bytes(b'generated source metadata')
    project=masks.new_project(source,96,64,10.,20)
    monkeypatch.setattr(masks,'inspect_source',lambda *a:project)
    monkeypatch.setattr(masks,'scan',lambda *a,**kw:project)
    args=worker.arguments([str(source),'-o',str(tmp_path/'mask.json'),'--detector','yolo-custom',
                           '--detector-weights',str(path),'--device','cuda'])
    report=worker.detect(args,store,keep_gpu=True)
    assert report['state']=='gpu' and store.detector.model.predictor is not None
    store.park()
    assert store.state=='cpu' and store.detector.model.predictor is None
