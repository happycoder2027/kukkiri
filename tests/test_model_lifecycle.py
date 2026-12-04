from types import SimpleNamespace

import torch

from kukkiri import model_lifecycle,remaster,ltx


def test_cpu_eject_clears_gpu_resources_preserves_weights_and_original_placement(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    network=torch.nn.Linear(3,3)
    streamed=torch.nn.Linear(3,3)
    model=SimpleNamespace(net=network,_graphs={'gpu-graph':object()},_primaries={'engine':object()},
        ltx=SimpleNamespace(model=streamed,encoder=torch.nn.Linear(3,3),decoder=torch.nn.Linear(3,3),
                            context=torch.ones(2,3),_warmed_lengths={96}))
    original=[p.detach().clone() for p in network.parameters()]
    placement=model_lifecycle.ModelPlacement(model)
    moves=[]
    monkeypatch.setattr(model_lifecycle,'_move',lambda tensor,device:moves.append(str(device)) or tensor.cpu().clone())
    placement.park()
    assert placement.parked and not model._graphs and not model._primaries
    assert not model.ltx._warmed_lengths and all(device.type=='cpu' for _,device in placement.locations)
    # Simulate original GPU placement without executing any CUDA operation.
    first,device=placement.locations[0]
    placement.locations[0]=(first,torch.device('cuda:0'))
    placement.resume()
    assert 'cuda:0' in moves and not placement.parked and not placement.locations
    for before,after in zip(original,network.parameters()): torch.testing.assert_close(before,after)


def test_cache_park_resume_and_full_release(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    restorer=SimpleNamespace(net=torch.nn.Linear(2,2),_graphs={},_primaries={})
    cache={'one':(None,restorer)}
    assert model_lifecycle.state(cache)=='gpu'
    model_lifecycle.park_cache(cache); assert model_lifecycle.state(cache)=='cpu'
    model_lifecycle.resume(restorer); assert model_lifecycle.state(cache)=='gpu'
    model_lifecycle.clear(cache); assert model_lifecycle.state(cache)=='released'


def test_ltx_warmup_runs_once_per_shape_until_ejected(monkeypatch):
    model=ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    calls=[]; model.compiled=False
    model._warm_clips=lambda n:calls.append(n)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    model_lifecycle.warm_ltx(model,96); model_lifecycle.warm_ltx(model,96); model_lifecycle.warm_ltx(model,33)
    assert calls==[96,33]
    model._warmed_lengths.clear(); model_lifecycle.warm_ltx(model,96)
    assert calls==[96,33,96]


def test_retained_model_invalidates_when_weights_file_changes(tmp_path,monkeypatch):
    from kukkiri import weights
    path=tmp_path/'primary.pth'; path.write_bytes(b'generated weight revision one')
    monkeypatch.setenv('KUKKIRI_KEEP_MODELS','1')
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    monkeypatch.setattr(remaster,'_MODEL_CACHE',{})
    monkeypatch.setattr(weights,'restorer_weights',lambda folder:path)
    made=[]
    monkeypatch.setattr(remaster,'_build_models',lambda *a:made.append(object()) or (None,SimpleNamespace()))
    cfg=remaster.RemasterConfig(mask_review={'regions':[]})
    first=remaster._load_models(tmp_path,cfg,.2,1)
    assert remaster._load_models(tmp_path,cfg,.35,1) is first  # Detector threshold irrelevant for reviewed masks.
    path.write_bytes(b'generated changed weight revision two')
    assert remaster._load_models(tmp_path,cfg,.2,1) is not first and len(made)==2
