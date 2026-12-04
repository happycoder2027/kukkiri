"""Real uncompiled LTX cache smoke on generated geometry; no media input/output."""
from pathlib import Path
import argparse,hashlib,json,sys,tempfile,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from kukkiri.geometry import ClipCanvas
from kukkiri.ltx import LtxRestorer
from kukkiri.render_cache import ClipCache
from kukkiri.render_identity import lookup,weight_identities
from kukkiri.weights import default_dir,ltx_paths


def generated_crops(offset=0):
    frames=np.full((9,512,512,3),(35,50,65),np.uint8)
    yy,xx=np.mgrid[:160,:160]
    checker=((xx//16+yy//16)%2).astype(np.uint8)
    patch=np.stack((80+checker*70,100+checker*45,150-checker*35),axis=-1)
    for frame in range(9):
        x,y=120+offset+frame*3,140+frame
        frames[frame,y:y+160,x:x+160]=patch
        frames[frame,60:80,50:450]=(180,125,70)
    return frames


def canvas(crops,start):
    return ClipCanvas(list(range(start,start+len(crops))),[(0,0,512,512)]*len(crops),
                      (1.,1.),[(512,512)]*len(crops),[(0,0)]*len(crops),crops)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('test-videos/generated-ltx-cache/validation.json'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('This smoke requires CUDA')
    free,total=torch.cuda.mem_get_info()
    if free<22*2**30: raise RuntimeError('Defer this resident LTX test until at least 22 GB of GPU memory is free')
    weights=default_dir('ltx-v1')
    report={'generated_only':True,'media_opened':False,'media_exported':False,'frames_per_clip':9,
            'crop_hw':[512,512],'gpu':torch.cuda.get_device_name(),'compiled':False,'resident_blocks':None}
    started=time.perf_counter()
    model=LtxRestorer(weights,compile=False,resident_blocks=None)
    torch.cuda.synchronize()
    report['model_load_s']=time.perf_counter()-started
    print(json.dumps({'stage':'model loaded','seconds':report['model_load_s']}),flush=True)
    calls=[]
    restore=model.restore_canvas
    def counted(crops,lead=None):
        calls.append({'frames':len(crops),'has_lead':lead is not None})
        return restore(crops,lead)
    model.restore_canvas=counted
    model.on_stage=lambda stage:print('LTX smoke: '+stage,flush=True)
    with tempfile.TemporaryDirectory(prefix='kukkiri_generated_ltx_cache_') as temporary:
        cache=ClipCache(Path(temporary),max_bytes=512*2**20)
        namespace={'smoke':'generated-ltx-9-frame','weights':weight_identities(ltx_paths(weights),Path(temporary))}
        def render(cc,lead=None):
            started=time.perf_counter()
            key,result=lookup(cache,namespace,cc,'ltx',model,lead=lead)
            hit=result is not None
            if result is None:
                result=model.restore_canvas(cc.crops,lead)
                assert cache.put(key,result)
            torch.cuda.synchronize()
            assert result.shape==cc.crops.shape and result.dtype==np.uint8
            return result,{'hit':hit,'seconds':time.perf_counter()-started,
                           'sha256':hashlib.sha256(result.tobytes()).hexdigest(),'model_calls':len(calls)}
        first=canvas(generated_crops(),0)
        restored_first,cold=render(first)
        warm_first,warm=render(first)
        np.testing.assert_array_equal(restored_first,warm_first)
        assert cold['hit'] is False and warm['hit'] is True and len(calls)==1
        second=canvas(generated_crops(18),9)
        lead=restored_first[:9].copy()
        restored_second,lead_cold=render(second,lead)
        warm_second,lead_warm=render(second,lead)
        np.testing.assert_array_equal(restored_second,warm_second)
        assert lead_cold['hit'] is False and lead_warm['hit'] is True and len(calls)==2
        changed=lead.copy(); changed[0,10,10,0]^=1
        original_key,_=lookup(cache,namespace,second,'ltx',model,lead=lead)
        changed_key,miss=lookup(cache,namespace,second,'ltx',model,lead=changed)
        assert original_key!=changed_key and miss is None
        report.update(first_cold=cold,first_warm=warm,lead_cold=lead_cold,lead_warm=lead_warm,
                      changed_lead_is_miss=True,model_calls=calls,cache_stats=dict(cache.stats),
                      cached_outputs_equal=True,temporary_cache_removed_after_test=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
