"""Warm-model A/B restoration benchmark using generated SFW video only."""
import argparse
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path

import cv2
import torch

from kukkiri import mask_review,remaster,streaming


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    os.environ['KUKKIRI_KEEP_MODELS']='1'
    os.environ['KUKKIRI_FUSED_INT8']='1'
    root=Path(__file__).resolve().parents[1]/'test-videos'
    src=root/'generated-restoration-benchmark-1080p60.mp4'
    project=mask_review.project_without_original(mask_review.load(src.with_suffix('.kukkiri-masks.json'),src))
    cfg=remaster.RemasterConfig(mask_review=project,ltx=True,ltx_compile=False,max_fps=0.)
    cached=streaming._blend_alpha
    def uncached(*a,**kw):
        a[0]._blend_cache=None
        result=cached(*a,**kw)
        a[0]._blend_cache=None
        return result
    def run(label,frame_range=None):
        print('starting',label,flush=True)
        stderr=io.StringIO()
        with redirect_stderr(stderr):
            result=remaster._remaster_once(src,root/f'generated-warm-{label}.mp4',args.weights,config=cfg,frame_range=frame_range)
        (root/f'generated-warm-{label}.log').write_text(stderr.getvalue(),encoding='utf-8')
        timing=json.loads(next(line.removeprefix('performance: ') for line in stderr.getvalue().splitlines() if line.startswith('performance: ')))
        report={'total_s':result.total_s,'restore_encode_s':result.remaster_s,'frames':result.frames,
                'frames_touched':result.frames_touched,'timing':timing}
        print(label,json.dumps(report),flush=True)
        return report
    run('warmup',(0,96))
    results={}
    try:
        streaming._blend_alpha=uncached
        os.environ['KUKKIRI_FUSED_INT8']='0'
        results['baseline']=run('baseline')
        streaming._blend_alpha=cached
        os.environ['KUKKIRI_FUSED_INT8']='1'
        results['optimized']=run('optimized')
    finally:
        streaming._blend_alpha=cached
    results['speedup']=results['baseline']['total_s']/results['optimized']['total_s']
    results['gpu']=torch.cuda.get_device_name()
    (root/'gpu-restoration-benchmark.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('warm-model end-to-end speedup',results['speedup'],flush=True)


if __name__=='__main__':main()
