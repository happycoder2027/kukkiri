import copy
from dataclasses import replace

from kukkiri import checkpoints,mask_objects,mask_review
from kukkiri.remaster import RemasterConfig


def test_recovery_identity_ignores_display_and_storage_but_tracks_render_changes(tmp_path,monkeypatch):
    source=tmp_path/'generated-identity.mp4'; source.write_bytes(b'Generated identity only')
    project=mask_review.new_project(source,96,64,10.,10)
    mask_objects.create(project,'Object A',0,10)
    cfg=RemasterConfig(mask_review=project)
    monkeypatch.setattr(checkpoints,'_code',lambda:{'generated_renderer':'v1'})
    def ident(config): return checkpoints.identity({'generated':'model/source'},config,10,10)
    original=ident(cfg)
    renamed=copy.deepcopy(project); renamed['regions'][0]['object_name']='New display name'
    assert ident(replace(cfg,mask_review=renamed))==original
    assert ident(replace(cfg,checkpoint_interval_s=30,render_cache_gb=20,threshold_scale=.4,gap=12))==original
    assert ident(replace(cfg,temporal_smoothing=.8))!=original
    assert ident(replace(cfg,mask_padding=5))!=original
    assert ident(replace(cfg,qp=20))!=original
