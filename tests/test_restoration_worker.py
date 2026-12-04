import io
import json
import shutil
import subprocess
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import restoration_worker as worker,remaster,cli,health,weights,limits,mask_review as masks


def test_protocol_handles_multiple_model_actions_without_process_exit(monkeypatch):
    calls=[]
    monkeypatch.setattr(worker,'execute',lambda request:calls.append(request['action']) or (0,'cpu' if request['action']=='cpu' else 'gpu'))
    events=[]
    requests=[json.dumps({'id':str(i),'action':action}) for i,action in enumerate(('render','cpu','render'))]
    worker.serve(io.StringIO('\n'.join(requests)+'\n'),events.append)
    assert calls==['render','cpu','render']
    assert [e['state'] for e in events if e['event']=='done']==['gpu','cpu','gpu']


@pytest.mark.parametrize('recovery',[False,True])
def test_generated_preview_reuses_model_after_gpu_retention_and_cpu_eject(tmp_path,monkeypatch,recovery):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): pytest.skip('needs ffmpeg')
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu'); monkeypatch.setenv('KUKKIRI_PRIMARY_BATCH','1')
    monkeypatch.setenv('KUKKIRI_KEEP_MODELS','1'); monkeypatch.setenv('KUKKIRI_SPLIT','0')
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'metadata'))
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'metadata'))
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    monkeypatch.setattr(health,'start_heartbeat',lambda **kw:None)
    monkeypatch.setattr(limits,'apply',lambda:None)
    monkeypatch.setattr(cli,'_small_gpus',lambda args:False)
    monkeypatch.setattr(cli,'_split_gpus',lambda *a:None)
    monkeypatch.setattr(cli,'_RAN',[False])
    monkeypatch.setattr(remaster,'_MODEL_CACHE',{})
    monkeypatch.setattr(weights,'missing',lambda *a:False)
    source=tmp_path/'generated-resident-shapes.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','lavfi','-i','testsrc2=size=96x64:rate=10:duration=0.6',
                    '-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
    project=masks.new_project(source,96,64,10.,6)
    ordinary=masks.add_region(project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,5)
    if recovery:
        from kukkiri import mask_objects as objects,appearance_anchor as anchors
        cup=objects.create(project,'Generated cup',0,6,[ordinary['id']]); ordinary['enabled']=False
        front=objects.create(project,'Generated cover',0,6)
        for fi in range(6):
            cover=np.zeros((64,96),bool)
            if fi in (1,2): cover[12:52,38:58]=True
            masks.set_brush(front,fi,cover,np.zeros_like(cover))
        approved=np.full((64,96,3),180,np.uint8)
        anchors.assign(project,cup['object_id'],anchors.capture(project,cup['object_id'],0,approved,
                                                             mode='recovery',fade_s=.1,strength=.6))
    path=tmp_path/'generated-masks.json'; masks.save(project,path)
    folder=tmp_path/'weights'; folder.mkdir(); (folder/'primary.pth').write_bytes(b'generated fake weights')
    built=[]; calls=[]
    class Model:
        device='cpu'
        def __init__(self): self.net=torch.nn.Linear(2,2); self._graphs={}; self._primaries={}
        def warm(self,*a): pass
        def restore_canvas(self,crops):
            calls.append(len(crops)); array=crops.numpy() if isinstance(crops,torch.Tensor) else crops
            return np.clip(array.astype(np.uint16)+45,0,255).astype(np.uint8)
    def build(*a): built.append(True); return None,Model()
    monkeypatch.setattr(remaster,'_build_models',build)
    def render(index):
        return worker.execute({'id':uuid.uuid4().hex,'action':'render','stop_file':str(tmp_path/'not-stopped'),
            'args':['restore',str(source),'-o',str(tmp_path/f'preview-{index}.mp4'),'--weights',str(folder),
                    '--model','kiyo-v4','--mask-project',str(path),'--no-checkpoints','--keep-fps',
                    *(['--small-object-boost'] if recovery else [])]})
    assert render(0)==(0,'gpu')
    first_calls=len(calls)
    assert render(1)==(0,'gpu') and len(built)==1 and len(calls)==first_calls
    assert worker.execute({'action':'cpu'})==(0,'cpu')
    assert render(2)==(0,'gpu') and len(built)==1 and len(calls)==first_calls
    assert worker.execute({'action':'release'})==(0,'released')
