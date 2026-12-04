"""Detection scans and changing-mask blending, generated inputs only."""
from pathlib import Path
import argparse,gc,hashlib,json,logging,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from kukkiri import detector_backends,mask_review,streaming
from kukkiri.temporal import TemporalStabilizer
from kukkiri.tracker import Track


def blend_measure(cuda_expansion,n=32):
    hw=(1080,1080); rect=(0,0,900,900)
    original=torch.from_numpy(np.random.default_rng(37).integers(0,255,(*hw,3),dtype=np.uint8)).cuda()
    crop=torch.full((3,900,900),120.,device='cuda')
    tr=Track(0); tr.ltx_frames=set(range(n+6))
    for fi in range(n+7):
        mask=np.zeros(hw,bool); mask[70:800,85+fi%8:790+fi%8]=True; mask[300:350,400:450]=False
        tr.masks[fi]=mask; tr.boxes[fi]=(85+fi%8,70,790+fi%8,800)
    temporal=TemporalStabilizer(.6)
    implementation=streaming.blend_mask
    if not cuda_expansion:
        def cpu_mask(*args,**kwargs):
            kwargs['device']=None
            return implementation(*args,**kwargs)
        streaming.blend_mask=cpu_mask
    try:
        def run(fi):
            frame=original.clone()
            streaming._blend_frame_gpu(fi,[tr],{(0,fi):(crop,1.,rect)},frame,hw,temporal)
            return frame
        for fi in range(6): run(fi)
        torch.cuda.synchronize(); started=time.perf_counter()
        for fi in range(6,n+6): last=run(fi)
        torch.cuda.synchronize(); elapsed=time.perf_counter()-started
        return {'seconds':elapsed,'fps':n/elapsed,'last_frame_sha256':hashlib.sha256(last.cpu().numpy().tobytes()).hexdigest()}
    finally: streaming.blend_mask=implementation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('test-videos/lada-pipeline-benchmark.json'))
    args=p.parse_args()
    cv2.setNumThreads(1); torch.set_num_threads(4)
    source=Path(__file__).resolve().parents[1]/'test-videos/generated-detection-stress-1080p60.mp4'
    detector=detector_backends.create('lada-v4-fast',threshold=.05,device='cuda')
    records=[]
    class Timing(logging.Handler):
        def emit(self,record):
            if record.msg=='mask detection timing: %s': records.append(json.loads(record.args[0]))
    logger=logging.getLogger('kukkiri.mask_review'); logger.setLevel(logging.INFO); logger.addHandler(Timing())
    scans=[]
    for batch in (4,16):
        detector.batch_capacity=detector.review_batch_size=batch
        detector.cuda_scene_cuts=batch==16
        mask_review.scan(source,detector,threshold=.05,duration_s=.5)
        started=time.perf_counter()
        project=mask_review.scan(source,detector,threshold=.05,duration_s=2.)
        elapsed=time.perf_counter()-started
        scans.append(dict(records[-1],seconds=elapsed,frames=120,fps=120/elapsed,
                          regions=len(project['regions']),enabled_regions=sum(r['enabled'] for r in project['regions'])))
    del detector; gc.collect(); torch.cuda.empty_cache()
    blends=[dict(mode=label,**blend_measure(enabled)) for label,enabled in [('CPU expansion',False),('CUDA expansion',True)]]
    assert blends[0]['last_frame_sha256']==blends[1]['last_frame_sha256']
    report={'generated_only':True,'gpu':torch.cuda.get_device_name(),'detection':scans,
            'blend':blends,'blend_simulated_restoration':True,'identical_final_blended_frame':True}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8'); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
