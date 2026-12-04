"""Generated audio/video fault injection for the normal CLI recovery workflow."""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import checkpoints,cli,health,mask_review as masks,remaster,video_io,video_io_sw
from kukkiri.mux import LiveMuxer
from kukkiri.render_cache import ClipCache,default_dir
from kukkiri.video_io import probe


@pytest.mark.parametrize('failure',['mid_render','final_mux','output_verify'])
def test_generated_cut_recovers_encoding_and_audio_without_repeating_ai(tmp_path,monkeypatch,failure,caplog):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): pytest.skip('needs ffmpeg and ffprobe')
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','1')
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'metadata'))
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'metadata'))
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(health,'start_heartbeat',lambda **kw:None)
    monkeypatch.setattr(cli,'_small_gpus',lambda args:False)
    monkeypatch.setattr(cli,'_split_gpus',lambda *a:None)
    monkeypatch.setattr(cli,'_RAN',[False])
    source=tmp_path/'generated-audio-shapes.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','lavfi','-i','testsrc2=size=96x64:rate=10:duration=1',
                    '-f','lavfi','-i','sine=duration=1','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(source)],check=True)
    project=masks.new_project(source,96,64,10.,10)
    masks.add_region(project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,9)
    mask_path=tmp_path/'generated-mask.json'; masks.save(project,mask_path)
    weights=tmp_path/'weights'; weights.mkdir(); (weights/'primary.pth').write_bytes(b'Generated fake weights')
    calls=[]
    class Model:
        device='cpu'
        def warm(self,*args): pass
        def restore_canvas(self,crops):
            calls.append(len(crops))
            array=crops.numpy() if isinstance(crops,torch.Tensor) else crops
            return np.clip(array.astype(np.uint16)+60,0,255).astype(np.uint8)
    monkeypatch.setattr(remaster,'_load_models',lambda *a:(None,Model()))
    args=SimpleNamespace(weights=str(weights),mask_project=str(mask_path),start='.2',duration='.6',
                         skip_check=True,full_frame=False,model='kiyo-v4',max_1080p=False,sensitivity='normal',
                         keep_fps=True,codec='h264',threshold=None,ffmpeg='ffmpeg',previews=False,
                         temporal_smoothing=.6)
    output=tmp_path/'generated-result.mp4'
    after=checkpoints.RecoveryJob.after_frame
    def fail_after(job,n,temporal,touched,*,force=False):
        if n==2: after(job,n,temporal,touched,force=True)
        elif n==3: raise RuntimeError('generated mid-render interruption')
        elif force: after(job,n,temporal,touched,force=True)
    close=LiveMuxer.close
    if failure=='mid_render': monkeypatch.setattr(checkpoints.RecoveryJob,'after_frame',fail_after)
    elif failure=='final_mux': monkeypatch.setattr(LiveMuxer,'close',lambda self:(_ for _ in ()).throw(RuntimeError('generated final-mux interruption')))
    else:
        def fail_probe(path,*a,**kw):
            if path==output: raise OSError('generated output-verify interruption')
            return probe(path,*a,**kw)
        monkeypatch.setattr(video_io,'probe',fail_probe)
    with pytest.raises((RuntimeError,OSError),match='generated .* interruption'):
        cli._restore_one(source,output,args)
    cold_calls=len(calls)
    assert cold_calls>0 and not output.exists()
    root=checkpoints._long_path(source.with_name(source.name+'.kukkiri-checkpoints'))
    assert list(root.glob('*/checkpoint-*.json'))
    ClipCache(default_dir(source)).clear()
    monkeypatch.setattr(checkpoints.RecoveryJob,'after_frame',after)
    monkeypatch.setattr(LiveMuxer,'close',close)
    monkeypatch.setattr(video_io,'probe',probe)
    if failure!='mid_render':
        def forbidden(*a,**kw): pytest.fail('Completed-segment retry loaded models or decoded video')
        monkeypatch.setattr(remaster,'_load_models',forbidden)
        monkeypatch.setattr(video_io_sw,'FfmpegFrameStore',forbidden)
    assert cli._restore_one(source,output,args)==0
    assert len(calls)==cold_calls
    assert 'AI result reuse: 100.0%' in caplog.text
    info=probe(output)
    assert info['nb_frames']==6 and abs(info['duration']-.6)<.15
    audio=subprocess.run(['ffprobe','-v','error','-select_streams','a','-show_entries','stream=index',
                          '-of','csv=p=0',str(output)],capture_output=True,text=True,check=True)
    assert audio.stdout.strip()
    assert not list(root.glob('*/checkpoint-*.json'))
    assert not list(root.glob('*/s-*.h264'))


@pytest.mark.parametrize('value',['nan','inf','9','3601','bad'])
def test_invalid_checkpoint_interval_is_rejected_before_opening_media(value):
    with pytest.raises(SystemExit) as error: cli.main(['restore','not-opened.mp4','--checkpoint-seconds',value])
    assert error.value.code==2


def test_generated_cut_review_stop_publishes_correct_source_frames_and_rerun_reuses_ai(tmp_path,monkeypatch):
    from kukkiri import render_preview,mask_objects
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): pytest.skip('needs ffmpeg and ffprobe')
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu'); monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','1')
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'metadata'))
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'metadata'))
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(health,'start_heartbeat',lambda **kw:None)
    monkeypatch.setattr(cli,'_small_gpus',lambda args:False)
    monkeypatch.setattr(cli,'_split_gpus',lambda *a:None)
    monkeypatch.setattr(cli,'_RAN',[False])
    source=tmp_path/'generated-review-shapes.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','lavfi','-i','testsrc2=size=96x64:rate=10:duration=1',
                    '-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
    project=masks.new_project(source,96,64,10.,10)
    region=masks.add_region(project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,9)
    obj=mask_objects.create(project,'Cup',0,10,[region['id']]); region['enabled']=False
    path=tmp_path/'generated-masks.json'; masks.save(project,path)
    weights=tmp_path/'weights'; weights.mkdir(); (weights/'primary.pth').write_bytes(b'generated fake weights')
    calls=[]
    class Model:
        device='cpu'
        def warm(self,*args): pass
        def restore_canvas(self,crops):
            calls.append(len(crops))
            array=crops.numpy() if isinstance(crops,torch.Tensor) else crops
            return np.clip(array.astype(np.uint16)+40,0,255).astype(np.uint8)
    monkeypatch.setattr(remaster,'_load_models',lambda *a:(None,Model()))
    args=SimpleNamespace(weights=str(weights),mask_project=str(path),start='.2',duration='.6',
                         skip_check=True,full_frame=False,model='kiyo-v4',max_1080p=False,sensitivity='normal',
                         keep_fps=True,codec='h264',threshold=None,ffmpeg='ffmpeg',previews=False,
                         no_checkpoints=True,temporal_smoothing=.6)
    stop=tmp_path/'generated-stop'; monkeypatch.setenv('KUKKIRI_REVIEW_STOP_FILE',str(stop))
    put=render_preview.PreviewWriter.put
    def request_stop(writer,fi,frame):
        put(writer,fi,frame)
        if fi==2: stop.touch()
    monkeypatch.setattr(render_preview.PreviewWriter,'put',request_stop)
    output=tmp_path/'generated-review.mp4'
    with pytest.raises(render_preview.PreviewStopped): cli._restore_one(source,output,args)
    cold_calls=len(calls); assert cold_calls>0
    run=render_preview.runs(source)[0]
    assert run['offset']==2 and run['latest']==2 and not run['complete']
    image,frame=render_preview.read_frame(source,run,4)
    assert frame==4 and image.shape==(64,96,3)
    assert render_preview.read_ownership(source,run,4,obj['object_id']) is not None
    monkeypatch.setattr(render_preview.PreviewWriter,'put',put)
    monkeypatch.delenv('KUKKIRI_REVIEW_STOP_FILE')
    assert cli._restore_one(source,output,args)==0
    assert len(calls)==cold_calls
    run=render_preview.runs(source)[0]
    assert run['complete'] and run['latest']==5 and render_preview.read_frame(source,run,7) is not None
