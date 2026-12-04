"""Real Lada/CUDA scan benchmark. Input is fixed to repository-generated footage."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import torch

from kukkiri import detector_backends,mask_review


class Telemetry:
    def __enter__(self):
        import pynvml
        self.nvml=pynvml; pynvml.nvmlInit()
        self.handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples=[]; self.stopped=threading.Event()
        def poll():
            while not self.stopped.is_set():
                self.samples.append((pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                                     pynvml.nvmlDeviceGetMemoryInfo(self.handle).used))
                self.stopped.wait(.1)
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start()
        return self

    def __exit__(self,*args):
        self.stopped.set();self.thread.join();self.nvml.nvmlShutdown()

    def report(self):
        return {'samples':len(self.samples),'gpu_util_mean_percent':statistics.mean(v[0] for v in self.samples),
                'gpu_util_max_percent':max(v[0] for v in self.samples),
                'card_peak_gib':max(v[1] for v in self.samples)/2**30}


class Capture:
    def __init__(self,detector): self.detector=detector;self.records=None
    def __getattr__(self,name): return getattr(self.detector,name)
    def detect_frames(self,batch,**kwargs):
        detections=self.detector.detect_frames(batch,**kwargs)
        if self.records is not None:
            self.records.extend([[{'label':d.label,'box':d.box,'mask':np.packbits(d.mask),'shape':d.mask.shape}
                                  for d in frame] for frame in detections])
        return detections


def compare(reference,actual):
    lut=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    count_match=True;box_delta=0;minimum_iou=1.;exact=True
    assert len(reference)==len(actual)
    for left,right in zip(reference,actual):
        count_match &= len(left)==len(right)
        left=sorted(left,key=lambda d:(d['label'],d['box']))
        right=sorted(right,key=lambda d:(d['label'],d['box']))
        for a,b in zip(left,right):
            count_match &= a['label']==b['label']
            box_delta=max(box_delta,max(abs(x-y) for x,y in zip(a['box'],b['box'])))
            if a['shape']!=b['shape']: minimum_iou=0.;exact=False;continue
            union=int(lut[np.bitwise_or(a['mask'],b['mask'])].sum())
            intersection=int(lut[np.bitwise_and(a['mask'],b['mask'])].sum())
            minimum_iou=min(minimum_iou,intersection/max(1,union))
            exact &= np.array_equal(a['mask'],b['mask']) and a['box']==b['box']
    return {'same_detection_counts_and_classes':bool(count_match),'max_box_difference_px':int(box_delta),
            'minimum_mask_iou':minimum_iou,'exact_boxes_and_masks':bool(exact and count_match)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=240)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output',type=Path,default=ROOT/'test-videos/detection-prefetch-gpu.json')
    args=parser.parse_args()
    if args.frames<64 or args.repeats<1: parser.error('Use at least 64 frames and one repeat')
    if not torch.cuda.is_available(): raise RuntimeError('This benchmark requires an actual CUDA GPU')
    cv2.setNumThreads(1);torch.set_num_threads(1)
    source=ROOT/'test-videos/generated-detection-stress-1080p60.mp4'
    info=mask_review.inspect_source(source)
    count=min(args.frames,info['frames'])
    detector=detector_backends.create('lada-v4-fast',threshold=.05,device='cuda')
    capture=Capture(detector);rows=[];reference=None
    report={'generated_only':True,'gpu':torch.cuda.get_device_name(),'source':source.name,
            'width':info['width'],'height':info['height'],'frames':count,'threshold':.05,
            'repeats':args.repeats,'backend':'lada-v4-fast','results':rows,
            'note':'Warmed complete detection scans, including decoding, scene cuts, tracking, compression and finalization. NVML utilization is sampled and time-windowed; stage times overlap.'}
    for prefetch,batch in ((False,16),(True,16),(True,32),(True,64)):
        os.environ['KUKKIRI_DETECT_PREFETCH']='1' if prefetch else '0'
        detector_backends.configure_review_batch(detector,batch)
        capture.records=None
        mask_review.scan(source,capture,threshold=.05,duration_s=min(count,64)/info['fps'],separate_instances=True)
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        measurements=[];checks=None
        with Telemetry() as telemetry:
            for repeat in range(args.repeats):
                capture.records=[] if repeat==0 else None
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
                project=mask_review.scan(source,capture,threshold=.05,duration_s=count/info['fps'],separate_instances=True)
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                assert project['scan_status']['complete'] and project['scan_status']['completed_stop']==count
                measurements.append({'seconds':elapsed,'fps':count/elapsed,'timing':dict(capture.last_scan_timing),
                    'torch_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                    'torch_peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
                    'regions':len(project['regions']),'mask_samples':sum(len(r.get('samples',{})) for r in project['regions'])})
                if repeat==0:
                    if reference is None: reference=capture.records
                    checks=compare(reference,capture.records)
                    checks['detections']=sum(map(len,capture.records))
                    if batch==16: assert checks['exact_boxes_and_masks'],'Prefetch changed detection results'
        median=sorted(measurements,key=lambda row:row['seconds'])[len(measurements)//2]
        row=dict(prefetch=prefetch,requested_batch=batch,effective_batch=detector.batch_capacity,
                 **median,telemetry=telemetry.report(),validation=checks,runs=measurements)
        rows.append(row)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:row[k] for k in ('prefetch','requested_batch','effective_batch','fps','seconds','torch_peak_allocated_gib','telemetry','validation')}),flush=True)
    print(f'Saved real CUDA benchmark: {args.output}',flush=True)


if __name__=='__main__': main()
