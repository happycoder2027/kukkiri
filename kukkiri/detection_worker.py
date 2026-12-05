"""Reusable detection subprocess with explicit GPU/RAM model placement.

Line-delimited JSON requests arrive on stdin. Only this private worker protocol
is persistent; the public detect CLI remains a one-shot, isolated process.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

PREFIX='kukkiri-warm: '


def arguments(argv):
    parser=argparse.ArgumentParser(exit_on_error=False)
    parser.add_argument('input'); parser.add_argument('-o','--output',required=True)
    parser.add_argument('--weights'); parser.add_argument('--model',default='kiyo-v4')
    parser.add_argument('--sensitivity',choices=('low','normal','high'),default='normal')
    parser.add_argument('--gap',type=int,default=6); parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--threshold',type=float); parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--duration',type=float); parser.add_argument('--detector',default='rfdetr')
    parser.add_argument('--detector-weights'); parser.add_argument('--device',choices=('cpu','cuda','mps'))
    parser.add_argument('--separate-instances',action='store_true')
    parser.add_argument('--object-slots',type=int,default=0)
    parser.add_argument('--ranges-file')
    parser.add_argument('--batch-size',type=int,default=0)
    parser.add_argument('--progress-dir')
    parser.add_argument('--no-resume',action='store_true')
    parser.add_argument('--decoder',choices=('ffmpeg','opencv'),default='ffmpeg')
    args=parser.parse_args(argv)
    if not 0<=args.gap<=120: raise ValueError('Invalid detection gap')
    if args.threshold is not None and not 0<args.threshold<=1: raise ValueError('Invalid detection confidence')
    if not 0<=args.object_slots<=32: raise ValueError('Object slots must be between 0 and 32')
    if not 0<=args.batch_size<=64: raise ValueError('Detection batch size must be 0–64')
    return args


class CPUDetectorCache:
    def __init__(self): self.key=self.detector=None; self.state='released'

    def acquire(self,backend,path,*,size=None,threshold=.15,device='cuda'):
        path=Path(path).resolve(); stamp=path.stat()
        key=(backend,str(path),stamp.st_size,stamp.st_mtime_ns,stamp.st_ctime_ns,str(size),device)
        reused=self.key==key and self.detector is not None
        if not reused:
            self.clear()
            if backend=='rfdetr':
                from kukkiri.detector import CensorDetector
                detector=CensorDetector(path,size=size,threshold=threshold,device='cpu')
            else:
                from kukkiri.detector_backends import YoloMosaicDetector
                detector=YoloMosaicDetector(path,threshold=threshold,device=device,backend=backend)
            self.detector,self.key=detector,key
        detector=self.detector; detector.threshold=threshold
        if backend=='rfdetr':
            # TensorRT executes an engine, not the CPU PyTorch network. Reuse
            # CPU construction but recreate the GPU engine/context each scan.
            detector.trt=device=='cuda'
            if device!='cuda':
                import torch
                detector.model.model.model.to(device)
                detector.model.model.device=torch.device(device)
        else:
            detector.device=device
            detector.cuda_scene_cuts=device.startswith('cuda')
            detector.batch_capacity=16 if device.startswith('cuda') else 4
            detector.review_batch_size=detector.batch_capacity
        return detector,reused

    def park(self):
        if self.detector is None: return
        import torch
        if torch.cuda.is_initialized(): torch.cuda.synchronize()
        detector=self.detector
        if self.key[0]=='rfdetr':
            import torch
            for name in ('_trt_ctx','_trt_bufs','_trt_engine','_trt_mean','_trt_std','_trt_batch','_trt_res'):
                if hasattr(detector,name): delattr(detector,name)
            detector.model.model.model.to('cpu')
            detector.model.model.device=torch.device('cpu')
        else:
            detector.model.to('cpu')  # Ultralytics also drops the GPU predictor.
            detector.model.model.float()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        self.state='cpu'

    def clear(self):
        self.detector=self.key=None
        self.state='released'
        gc.collect()
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            try: torch.cuda.synchronize(); torch.cuda.empty_cache()
            except Exception: pass


def detect(args,cache,progress=None,*,keep_gpu=False,progress_event=None):
    from kukkiri import mask_review as masks
    from kukkiri.cli import RESTORE_SENSITIVITY
    from kukkiri.device import pick
    from kukkiri.detector_backends import CHOICES,PRESETS,preset_weights
    from kukkiri.weights import default_dir,detector_checkpoint,detector_size,restore_detector_dir,version_of
    info=masks.inspect_source(Path(args.input)); masks.frame_range(info,args.start,args.duration)
    if args.detector not in CHOICES: raise ValueError('Unknown detector')
    version=version_of(args.model); size=None
    if args.detector=='rfdetr':
        weights=Path(args.weights) if args.weights else default_dir(version)
        path=detector_checkpoint(restore_detector_dir(weights)); size=detector_size(version)
        base=.2 if info['height']<720 else .35
    else:
        path=preset_weights(args.detector) if args.detector in PRESETS else Path(args.detector_weights or '')
        base=.15
    threshold=args.threshold if args.threshold is not None else base*RESTORE_SENSITIVITY[args.sensitivity]
    started=time.perf_counter()
    device=args.device or pick().value
    detector,reused=cache.acquire(args.detector,path,size=size,threshold=threshold,device=device)
    from kukkiri.detector_backends import configure_review_batch
    configure_review_batch(detector,args.batch_size)
    load_s=time.perf_counter()-started; started=time.perf_counter()
    complete=False
    from kukkiri.detection_checkpoint import Progress,default_dir
    reporter=Progress(progress,event=progress_event)
    try:
        options=dict(gap=args.gap,threshold=threshold,progress=reporter,
                     separate_instances=args.separate_instances,object_slots=args.object_slots,
                     checkpoint_dir=args.progress_dir or default_dir(args.input),resume=not args.no_resume,on_resume=reporter.restored,decoder=args.decoder)
        if args.ranges_file:
            from kukkiri.detection_scan import read_ranges,scan_periods
            project=scan_periods(Path(args.input),detector,read_ranges(args.ranges_file,info),**options)
        else:
            project=masks.scan(Path(args.input),detector,start_s=args.start,duration_s=args.duration,**options)
        save_started=time.perf_counter()
        masks.save(project,Path(args.output),validated=True)  # both scans validate their result
        save_s=time.perf_counter()-save_started
        scan_s=time.perf_counter()-started
        complete=True
    finally:
        try:
            if not (complete and keep_gpu and device=='cuda'): cache.park()
            else: cache.state='gpu'
        except Exception:
            cache.clear()
            raise
    return {'reused':reused,'load_s':round(load_s,4),'scan_s':round(scan_s,4),'state':cache.state,
            'scan_status':project.get('scan_status'),'timing':getattr(detector,'last_scan_timing',{}),'save_s':round(save_s,4)}


def serve(stream=sys.stdin,emit=None):
    emit=emit or (lambda data:print('\n'+PREFIX+json.dumps(data,separators=(',',':')),flush=True))
    cache=CPUDetectorCache()
    emit({'event':'ready'})
    try:
        for line in stream:
            request_id=None
            try:
                if len(line)>64*1024: raise ValueError('Detection request is too large')
                request=json.loads(line); request_id=request['id']
                if request.get('action')=='cpu':
                    cache.park(); report={'state':cache.state}
                else:
                    args=arguments(request['args'])
                    report=detect(args,cache,keep_gpu=request.get('keep_gpu',False),
                                  progress_event=lambda data:emit(dict(data,event='progress',id=request_id)))
                emit({'event':'done','id':request_id,'code':0,'report':report})
            except (Exception,SystemExit) as error:
                cuda_failure=cache.key is not None and cache.key[-1]=='cuda'
                traceback.print_exc(); cache.clear()
                emit({'event':'done','id':request_id,'code':1,'error':str(error)})
                if cuda_failure: break
    finally: cache.clear()


if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING,format='%(name)s: %(message)s')
    logging.getLogger('kukkiri.mask_review').setLevel(logging.INFO)
    logging.getLogger('kukkiri.detection_nvdec').setLevel(logging.INFO)
    serve()
