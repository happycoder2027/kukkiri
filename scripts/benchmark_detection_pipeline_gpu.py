"""Real complete detection scans; inputs are fixed repository-generated media.

Includes decoding, cuts, association, durable progress, finalization and JSON
save. No RAM-preloaded frames, cached detections, or omitted preparation costs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import torch

from kukkiri import detector_backends,mask_review
from scripts.benchmark_detection_prefetch_gpu import Capture,Telemetry


@contextmanager
def stable_ids():
    # Exact project comparisons include UUID metadata, not just mask similarity.
    rng=random.Random(27)
    with patch('uuid.uuid4',side_effect=lambda:uuid.UUID(int=rng.getrandbits(128))):
        yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--threads',default='0,1,2,3,4,6,8')
    parser.add_argument('--dense-frames',type=int,default=720)
    parser.add_argument('--decoder',choices=('ffmpeg','opencv'),default='ffmpeg')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/benchmarks/2026-12-04-detection-pipeline-gpu.json')
    args=parser.parse_args()
    threads=sorted(set(map(int,args.threads.split(','))))
    if not threads or not all(0<=n<=8 for n in threads) or not 1<=args.repeats<=5 or not 240<=args.dense_frames<=1800:
        parser.error('Threads 0–8, repeats 1–5 and dense frames 240–1800 only')
    cv2.setNumThreads(1);torch.set_num_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('An actual idle CUDA GPU is required')
    bundled=Path(os.environ.get('LOCALAPPDATA',''))/'Programs/kukkiri/ffmpeg'
    if bundled.is_dir(): os.environ['PATH']=str(bundled)+os.pathsep+os.environ.get('PATH','')
    seed=ROOT/'test-videos/generated-detection-stress-1080p60.mp4'
    source=ROOT/'test-videos/generated-pipeline-tune-1080p60.mp4'
    cap=cv2.VideoCapture(str(seed))
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),60,(1920,1080))
    if not writer.isOpened(): raise RuntimeError('Could not create generated tuning fixture')
    try:
        for _ in range(240):
            ok,frame=cap.read()
            if not ok: raise RuntimeError('Generated seed fixture ended early')
            writer.write(frame)
    finally: cap.release();writer.release()
    started=time.perf_counter()
    detector=detector_backends.create('lada-v4-fast',threshold=.05,device='cuda')
    load_s=time.perf_counter()-started
    rows=[]
    report=dict(generated_only=True,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                cpu_logical_processors=os.cpu_count(),decoder=args.decoder,batch=16,threshold=.05,repeats=args.repeats,
                load_s=load_s,results=rows,note='Full scan + durable checkpoint + JSON save. Same real model and batch. Frame preparation is timed. UUIDs are deterministic only inside this benchmark. Run phases share warm weights; no personal-media input option.')
    if args.decoder=='ffmpeg':
        import av
        report.update(legacy_decoder='external strict FFmpeg rawvideo pipe',
                      pipeline_decoder='in-process strict FFmpeg via PyAV',av_version=av.__version__)
    report.update(decoder_threads=2,color_threads=1,mask_encoder_threads=2,frame_pipeline_depth=3)

    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

    def scan(path,folder,**kwargs):
        with stable_ids():
            return mask_review.scan(path,detector,threshold=.05,separate_instances=True,
                decoder=args.decoder,checkpoint_dir=Path(folder),resume=False,**kwargs)

    def measure(path,mode,workers,reference=None,phase='tune'):
        os.environ['KUKKIRI_DETECT_PIPELINE']='0' if mode=='legacy' else '1'
        os.environ['KUKKIRI_DETECT_CPU_WORKERS']=str(workers)
        info=mask_review.inspect_source(path)
        # Warm each path's first-batch setup and kernels, outside the three runs.
        with tempfile.TemporaryDirectory(prefix='generated-pipeline-warm-',dir=ROOT/'.devdeps') as folder:
            warm_started=time.perf_counter()
            scan(path,folder,duration_s=64/info['fps'])
            warm_s=time.perf_counter()-warm_started
        runs=[];actual=None
        with Telemetry() as telemetry:
            for repeat in range(args.repeats):
                with tempfile.TemporaryDirectory(prefix='generated-pipeline-run-',dir=ROOT/'.devdeps') as folder:
                    torch.cuda.synchronize();begin=time.perf_counter()
                    actual=scan(path,Path(folder)/'progress')
                    mask_review.save(actual,Path(folder)/'generated-result.kukkiri-masks.json')
                    torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                    assert actual['scan_status']['complete'] and actual['scan_status']['completed_stop']==info['frames']
                    assert detector.last_scan_timing['checkpoint_frames']==0
                    assert mask_review.load(Path(folder)/'generated-result.kukkiri-masks.json')==actual
                    if reference is None: reference=actual
                    assert actual==reference,f'Project mismatch: {phase} {mode} workers={workers}'
                    runs.append(dict(seconds=elapsed,fps=info['frames']/elapsed,timing=dict(detector.last_scan_timing)))
                gc.collect()
        median=sorted(runs,key=lambda r:r['seconds'])[len(runs)//2]
        row=dict(phase=phase,fixture=path.name,frames=info['frames'],mode=mode,workers=workers,
                 exact_project=True,warm_scan_s=warm_s,regions=len(actual['regions']),
                 mask_samples=sum(len(region.get('samples',{})) for region in actual['regions']),
                 **median,telemetry=telemetry.report(),runs=runs)
        rows.append(row);save()
        print(json.dumps({k:row[k] for k in ('phase','mode','workers','frames','fps','seconds','exact_project','telemetry')}),flush=True)
        return row,reference

    baseline,reference=measure(source,'legacy',0)
    for workers in threads:
        measure(source,'pipeline',workers,reference)
    candidates=[r for r in rows if r['phase']=='tune' and r['mode']=='pipeline']
    fastest=min(r['seconds'] for r in candidates)
    selected=min((r for r in candidates if r['seconds']<=fastest*1.03),key=lambda r:r['workers'])
    best=selected['workers']
    report.update(selected_workers=best,selection_rule='Fewest workers within 3% of fastest median full scan',
                  sparse_full_scan_speedup=baseline['seconds']/selected['seconds'])
    print(f'Selected CPU workers: {best}',flush=True);save()

    # Derive a longer dense clip only from positive frames of our own fixture.
    os.environ['KUKKIRI_DETECT_PIPELINE']='1'
    positives=[];cap=cv2.VideoCapture(str(source));batch=[]
    try:
        while True:
            ok,frame=cap.read()
            if ok: batch.append(frame)
            if len(batch)==16 or (not ok and batch):
                detections=detector.detect_frames(batch)
                positives.extend(f for f,d in zip(batch,detections) if d)
                batch=[]
            if not ok: break
    finally: cap.release()
    if not positives: raise RuntimeError('Generated fixture has no positive detections')
    dense=ROOT/'test-videos/generated-pipeline-dense-1080p60.mp4'
    writer=cv2.VideoWriter(str(dense),cv2.VideoWriter_fourcc(*'mp4v'),60,(1920,1080))
    if not writer.isOpened(): raise RuntimeError('Could not create generated dense fixture')
    try:
        for index in range(args.dense_frames): writer.write(positives[index%len(positives)])
    finally: writer.release()
    report['dense_source_positive_frames']=len(positives)
    del positives;gc.collect()
    old,dense_reference=measure(dense,'legacy',0,phase='dense_full')
    new,_=measure(dense,'pipeline',best,dense_reference,phase='dense_full')
    report['dense_full_scan_speedup']=old['seconds']/new['seconds']

    # Check a real inter-frame codec as well as the generated MP4V fixtures.
    from kukkiri.tools import tool
    h264=ROOT/'test-videos/generated-pipeline-h264-1080p60.mp4'
    subprocess.run([tool('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error','-y',
        '-i',str(source),'-an','-c:v','libx264','-preset','ultrafast','-crf','18','-g','60','-bf','3',str(h264)],
        check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    h264_old,h264_reference=measure(h264,'legacy',0,phase='h264_full')
    h264_new,_=measure(h264,'pipeline',best,h264_reference,phase='h264_full')
    report['h264_full_scan_speedup']=h264_old['seconds']/h264_new['seconds']

    # An interrupted real-model scan must reuse its durable prefix, not restart.
    os.environ['KUKKIRI_DETECT_PIPELINE']='1';os.environ['KUKKIRI_DETECT_CPU_WORKERS']=str(best)
    with tempfile.TemporaryDirectory(prefix='generated-pipeline-resume-',dir=ROOT/'.devdeps') as folder:
        def interrupt(done,total):
            if done>=80: raise RuntimeError('generated interruption after committed batch')
        try:
            scan(dense,folder,progress=interrupt)
        except RuntimeError as error:
            if 'generated interruption' not in str(error): raise
        else: raise AssertionError('Generated interruption was not exercised')
        reused=[]
        with stable_ids():
            recovered=mask_review.scan(dense,detector,threshold=.05,separate_instances=True,
                decoder=args.decoder,checkpoint_dir=Path(folder),on_resume=reused.append)
        assert recovered==dense_reference
        assert sum(reused)==80 and detector.last_scan_timing['checkpoint_frames']==80
        report['resume_validation']=dict(exact_project=True,reused_frames=sum(reused),
            regenerated_frames=detector.last_scan_timing['frames']-sum(reused))
    save()
    print(json.dumps({k:report[k] for k in ('selected_workers','sparse_full_scan_speedup','dense_full_scan_speedup','h264_full_scan_speedup','resume_validation')}),flush=True)
    print(f'Saved full detection-pipeline benchmark: {args.output}',flush=True)


if __name__=='__main__': main()
