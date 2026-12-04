import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from kukkiri import render_identity,remaster


def test_weight_identity_hashes_once_and_rechecks_changed_model(tmp_path,monkeypatch):
    checkpoint=tmp_path/'generated-weights.pth'; checkpoint.write_bytes(b'generated A')
    root=tmp_path/'cache'
    calls=[]; sha=render_identity._sha
    def count(path): calls.append(path); return sha(path)
    monkeypatch.setattr(render_identity,'_sha',count)
    first=render_identity.weight_identities([checkpoint],root)
    assert render_identity.weight_identities([checkpoint],root)==first and len(calls)==1
    checkpoint.write_bytes(b'generated B, changed model')
    second=render_identity.weight_identities([checkpoint],root)
    assert first!=second and len(calls)==2
    (root/'.weights-v1.json').write_text('corrupt metadata',encoding='utf-8')
    assert render_identity.weight_identities([checkpoint],root)==second and len(calls)==3


def test_model_changed_during_digest_does_not_publish_identity(tmp_path,monkeypatch):
    checkpoint=tmp_path/'generated-weights.pth'; checkpoint.write_bytes(b'generated')
    root=tmp_path/'cache'
    def changing(path):
        Path(path).write_bytes(b'new model content')
        return '0'*64
    monkeypatch.setattr(render_identity,'_sha',changing)
    with pytest.raises(OSError,match='changed'):
        render_identity.weight_identities([checkpoint],root)
    assert not (root/'.weights-v1.json').exists()


def test_storage_preferences_do_not_invalidate_existing_split_resume(tmp_path):
    from kukkiri.split import _identity
    source=tmp_path/'generated-source.mp4'; source.write_bytes(b'generated identity only')
    old=_identity(source,remaster.RemasterConfig(),None,tmp_path)
    changed=remaster.RemasterConfig(render_cache=False,render_cache_dir=str(tmp_path/'alternate'),render_cache_gb=3.)
    assert _identity(source,changed,None,tmp_path)==old
    assert not any(k.startswith('render_cache') for k in old['config'])


def test_split_workers_receive_current_cache_preferences_without_changing_identity(tmp_path):
    from kukkiri.split import _identity,_worker_config
    source=tmp_path/'generated-source.mp4'; source.write_bytes(b'generated identity only')
    identity=_identity(source,remaster.RemasterConfig(),None,tmp_path)
    meta={'identity':identity,'cache_options':{'render_cache':False,'render_cache_dir':str(tmp_path/'alternate'),'render_cache_gb':2.}}
    cfg=_worker_config(meta)
    assert not cfg.render_cache and cfg.render_cache_dir==str(tmp_path/'alternate') and cfg.render_cache_gb==2.
    assert identity==_identity(source,cfg,None,tmp_path)


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True,'10'])
def test_invalid_cache_budget_is_rejected(value):
    with pytest.raises(ValueError,match='cache budget'):
        remaster.RemasterConfig(render_cache_gb=value)


def test_namespace_is_bound_to_source_weights_code_and_sampling(tmp_path,monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    source=tmp_path/'generated-source.mp4'; source.write_bytes(b'generated identity only')
    weights=tmp_path/'weights'; weights.mkdir(); checkpoint=weights/'primary.pth'; checkpoint.write_bytes(b'model A')
    cfg=remaster.RemasterConfig()
    first=render_identity.model_namespace(weights,cfg,tmp_path/'cache',source,{'fps':30.})
    assert first==render_identity.model_namespace(weights,cfg,tmp_path/'cache',source,{'fps':30.})
    checkpoint.write_bytes(b'model B changed')
    assert first!=render_identity.model_namespace(weights,cfg,tmp_path/'cache',source,{'fps':30.})
    assert first['sampling']!={'fps':24.} and first['weights'] and first['code']
