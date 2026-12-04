"""Repeat generated CLI cuts without GPU inference or personal media."""
import json
import logging
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from kukkiri import cli,health,mask_review as masks,remaster,video_io
from kukkiri.cache_preflight import analyze
from kukkiri.render_cache import default_dir


def test_repeated_cli_cut_keeps_source_cache_after_temp_cleanup_and_preflight_finds_it(tmp_path,monkeypatch,caplog):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): pytest.skip('needs ffmpeg and ffprobe')
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'metadata'))
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'metadata'))
    monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','1')
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(health,'start_heartbeat',lambda **kw:None)
    monkeypatch.setattr(cli,'_small_gpus',lambda args:False)
    monkeypatch.setattr(cli,'_split_gpus',lambda *a:None)
    monkeypatch.setattr(cli,'_RAN',[False])
    source=tmp_path/'generated-moving-blocks.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(96,64))
    assert writer.isOpened()
    for frame in range(10):
        pixels=np.full((64,96,3),40,np.uint8)
        pixels[20:40,20+frame:40+frame]=(80,160,200)
        writer.write(pixels)
    writer.release()
    project=masks.new_project(source,96,64,10.,10)
    masks.add_region(project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,9)
    mask_path=tmp_path/'generated-masks.json'; masks.save(project,mask_path)
    weights=tmp_path/'weights'; weights.mkdir(); (weights/'primary.pth').write_bytes(b'Generated fake weights')
    calls=[]
    class Model:
        device='cpu'
        def warm(self,*a): pass
        def restore_canvas(self,crops):
            calls.append(len(crops))
            return np.full(crops.shape,180,np.uint8)
    monkeypatch.setattr(remaster,'_load_models',lambda *a:(None,Model()))
    cuts=[]; cut=video_io.cut_section
    def tracked_cut(*a,**kw):
        path=cut(*a,**kw); cuts.append(path); return path
    monkeypatch.setattr(video_io,'cut_section',tracked_cut)
    args=SimpleNamespace(weights=str(weights),mask_project=str(mask_path),start='.2',duration='.6',
                         skip_check=True,full_frame=False,model='kiyo-v4',max_1080p=False,sensitivity='normal',
                         keep_fps=True,codec='h264',threshold=None,ffmpeg='ffmpeg',previews=False)
    caplog.set_level(logging.WARNING,logger='kukkiri.remaster')
    assert cli._restore_one(source,tmp_path/'generated-output-1.mp4',args)==0
    cold_calls=len(calls)
    assert cold_calls>0 and not cuts[0].exists()
    root=default_dir(source)
    assert root.parent==source.parent and list(root.glob('*.kclip')) and list(root.glob('*.kplan'))
    assert not default_dir(cuts[0]).exists()
    report=analyze(project,source,weights,remaster.RemasterConfig(max_fps=0.),start_s=.2,duration_s=.6)
    assert report['estimated_reusable_jobs']==1 and report['unknown_jobs']==report['estimated_new_jobs']==0
    assert cli._restore_one(source,tmp_path/'generated-output-2.mp4',args)==0
    assert len(calls)==cold_calls and cuts[0]!=cuts[1] and not cuts[1].exists()
    stats=[json.loads(record.message.split('Restored-clip cache: ',1)[1]) for record in caplog.records
           if record.message.startswith('Restored-clip cache: ')]
    assert stats[-1]['hits']==1 and stats[-1]['misses']==stats[-1]['writes']==0
