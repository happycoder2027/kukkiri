"""A/B native Lada scheduling and postprocess strategies on generated clips."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter,process_time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import torch

from kukkiri import detector_backends, mask_review
from kukkiri.detection_pipeline import CudaGraphForward
from kukkiri.tools import tool
from scripts.benchmark_detection_pipeline_gpu import stable_ids
from scripts.benchmark_detection_prefetch_gpu import Telemetry
from scripts.benchmark_detection_transfers_gpu import DetectionScan


def capture_forward(detector, source):
    """Test graph replay around the unchanged, fixed-shape model forward."""
    capture=cv2.VideoCapture(str(source))
    try:
        ok,frame=capture.read()
        assert ok
    finally:
        capture.release()
    preparer=detector.scan_preparer()
    try:
        frames=preparer.prepare([frame]*16)
    finally:
        preparer.close()
    predictor=detector.model.predictor
    forward=predictor.inference
    with torch.inference_mode():
        image=torch.from_numpy(frames.images).to(detector.device)
        image=(image.half() if predictor.model.fp16 else image.float())/255
        graph=CudaGraphForward(forward,image)

    def replay(tensor,*args,**kwargs):
        if not graph.matches(tensor) or args or kwargs:
            return forward(tensor,*args,**kwargs)
        return graph.replay(tensor)

    return patch.object(predictor,'inference',replay)


def loop_generated_fixture(source, repeat):
    target=ROOT/'.devdeps'/f'{source.stem}-loop{repeat}.mp4'
    if not target.is_file():
        temporary=target.with_suffix('.partial.mp4')
        subprocess.run([tool('ffmpeg'),'-hide_banner','-loglevel','error','-y','-stream_loop',str(repeat-1),
                        '-i',str(source),'-map','0:v:0','-c:v','copy',str(temporary)],check=True)
        temporary.replace(target)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--include-async',action='store_true')
    parser.add_argument('--graph',action='store_true',help='Also try exact fixed-shape CUDA graph replay')
    parser.add_argument('--long-graph',action='store_true',help='Compare staged and cold graph runs on minute-long generated clips')
    parser.add_argument('--fast-input',action='store_true',help='Compare Fast v4 input paths with CUDA Graph enabled on both')
    parser.add_argument('--fast-workers',action='store_true',help='Compare 2, 3 and 4 prepare workers with the faster decoder')
    parser.add_argument('--compare-cuts',action='store_true',help='Include a staged run with GPU scene cuts')
    parser.add_argument('--trace',action='store_true',help='Capture short CPU/CUDA traces separately from timing')
    parser.add_argument('--confidence',type=float,default=.05)
    parser.add_argument('--model',choices=('lada-v4-fast','lada-v4-accurate'),default='lada-v4-fast')
    parser.add_argument('--fixture',choices=('dense','h264'),help='Measure only one generated fixture')
    parser.add_argument('--prepare-workers',type=int,choices=range(9))
    opts=parser.parse_args()
    if opts.fast_workers: opts.fast_input=True
    if opts.fast_input:
        if opts.model!='lada-v4-fast' or opts.graph or opts.trace:
            parser.error('--fast-input requires Fast v4 and complete untraced scans')
        opts.long_graph=True
    if opts.fast_workers and opts.prepare_workers is not None:
        parser.error('--fast-workers selects the worker counts to compare')
    if opts.long_graph and (opts.trace or opts.compare_cuts):
        parser.error('--long-graph compares the staged and graph modes only')
    bundled=Path(os.environ.get('LOCALAPPDATA',''))/'Programs/kukkiri/ffmpeg'
    if bundled.is_dir(): os.environ['PATH']=str(bundled)+os.pathsep+os.environ.get('PATH','')
    os.environ.update(KUKKIRI_DETECT_PIPELINE='1',KUKKIRI_DETECT_PREFETCH='1',
                      KUKKIRI_DETECT_NATIVE_DECODE='1')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    threshold=opts.confidence
    detector=detector_backends.create(opts.model,threshold=threshold,device='cuda')
    stages=defaultdict(float)

    def record_stages(predictor):
        for name,milliseconds in predictor.results[0].speed.items():
            stages[name]+=milliseconds*len(predictor.results)/1000

    detector.model.add_callback('on_predict_batch_end',record_stages)
    results={}
    suffix='graph' if opts.graph else 'cuts' if opts.compare_cuts else 'async' if opts.include_async else 'post'
    if opts.long_graph: suffix='long-graph-production'
    if opts.fast_input: suffix='fast-input-defaults' if opts.prepare_workers is None else 'fast-input'
    if opts.fast_workers: suffix='fast-input-workers'
    if opts.model=='lada-v4-accurate': suffix+='-accurate'
    if threshold!=.05: suffix+=f'-{threshold:g}'
    if opts.fixture: suffix+=f'-{opts.fixture}'
    if opts.prepare_workers is not None: suffix+=f'-workers{opts.prepare_workers}'
    output=ROOT/'.devdeps'/f'detection-scheduling-{suffix}.json'
    output.parent.mkdir(exist_ok=True)
    report=dict(generated_only=True,batch=16,prepare_workers=opts.prepare_workers,threshold=threshold,
                model=opts.model,gpu=torch.cuda.get_device_name(),results=results)
    configs=('legacy','postprocess','staged','graph') if opts.graph else (
             ('legacy','postprocess','staged') if opts.include_async or opts.compare_cuts else ('legacy','postprocess'))
    if opts.compare_cuts: configs+=('staged_gpu_cuts',)
    if opts.long_graph: configs=('staged','graph')
    if opts.fast_input: configs=('graph','graph_fast_input')
    if opts.fast_workers: configs=tuple(f'graph_fast_input_{workers}' for workers in (2,3,4))

    fixtures=(opts.fixture,) if opts.fixture else ('dense',) if opts.trace else ('dense','h264')
    for fixture in fixtures:
        source=ROOT/f'test-videos/generated-pipeline-{fixture}-1080p60.mp4'
        if opts.long_graph:
            source=loop_generated_fixture(source,5 if fixture=='dense' else 15)
        info=mask_review.inspect_source(source)
        frames=min(120,info['frames']) if opts.trace else info['frames']
        if opts.long_graph:
            frames-=7  # Exercise the ordinary forward for the last partial batch.
            report.setdefault('frames',{})[fixture]=frames
        mask_review.scan(source,detector,threshold=threshold,decoder='ffmpeg',duration_s=.55)
        graph_patch = None
        if opts.graph and not opts.long_graph:
            started=perf_counter()
            graph_patch=capture_forward(detector,source)
            report.setdefault('graph_capture_s',{})[fixture]=perf_counter()-started
        rows={mode:[] for mode in configs}
        results[fixture]=rows

        def run(mode, telemetry, validate=False):
            fast_input=mode.startswith('graph_fast_input')
            use_graph=mode=='graph' or fast_input
            workers=int(mode[-1]) if opts.fast_workers else opts.prepare_workers
            with patch.dict(os.environ,{'KUKKIRI_DETECT_BATCH_POSTPROCESS':str(int(mode!='legacy')),
                                        'KUKKIRI_DETECT_ASYNC_DOWNLOAD':str(int(use_graph or mode in ('staged','staged_gpu_cuts'))),
                                        'KUKKIRI_DETECT_HOST_CUTS':str(int(mode!='staged_gpu_cuts')),
                                        'KUKKIRI_DETECT_CUDA_GRAPH':str(int(opts.long_graph and use_graph)),
                                        'KUKKIRI_DETECT_FAST_INPUT':str(int(fast_input))}):
                if workers is None: os.environ.pop('KUKKIRI_DETECT_CPU_WORKERS',None)
                else: os.environ['KUKKIRI_DETECT_CPU_WORKERS']=str(workers)
                with tempfile.TemporaryDirectory(prefix='generated-detection-scheduling-',dir=output.parent) as folder:
                    folder=Path(folder)
                    adapter=DetectionScan(detector,16,'native',validate)
                    stages.clear()
                    torch.cuda.synchronize()
                    cpu_started=process_time()
                    started=perf_counter()
                    graph=graph_patch if mode=='graph' and not opts.long_graph else nullcontext()
                    with graph, stable_ids():
                        project=mask_review.scan(source,adapter,threshold=threshold,decoder='ffmpeg',object_slots=2,
                                                 separate_instances=True,checkpoint_dir=folder/'progress',resume=False,
                                                 duration_s=frames/info['fps'])
                    mask_review.save(project,folder/'generated.json')
                    torch.cuda.synchronize()
                    elapsed=perf_counter()-started
                    cpu_seconds=process_time()-cpu_started
                    assert project['scan_status']['complete'] and project['scan_status']['completed_stop']==frames
                    assert adapter.last_scan_timing['checkpoint_frames']==0
                    if opts.long_graph and use_graph:
                        assert adapter.last_scan_timing.get('graph_replays',0)>0
            measured=dict(seconds=elapsed,fps=frames/elapsed,cpu_cores=cpu_seconds/elapsed,
                          timing=adapter.last_scan_timing,model_stages=dict(stages),
                          telemetry=telemetry.report() if telemetry else None)
            return project,adapter.digest.hexdigest(),measured

        if opts.trace:
            from torch.profiler import ProfilerActivity,profile
            if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                raise RuntimeError('This PyTorch build does not expose CUDA profiling')
            for mode in ('legacy','staged'):
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as profiler:
                    run(mode,None)
                path=output.with_name(f'generated-detection-trace-{mode}.json')
                profiler.export_chrome_trace(str(path))
                print(path,flush=True)
            return

        reference,digest,_=run(configs[0],None,True)
        for mode in configs[1:]:
            result,raw,_=run(mode,None,True)
            assert result==reference and raw==digest,(fixture,mode,'Output differs')
        rng=random.Random(43)
        for _ in range(opts.repeats):
            for mode in rng.sample(configs,len(configs)):
                with Telemetry() as telemetry:
                    result,_,sample=run(mode,telemetry)
                assert result==reference,(fixture,mode,'Timed result differs')
                sample.update(raw_sha256=digest,exact_project=True)
                rows[mode].append(sample)
                print(fixture,mode,round(sample['fps'],1),flush=True)
                output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(fixture,{mode:round(statistics.median(r['fps'] for r in samples),1) for mode,samples in rows.items()},flush=True)


if __name__=='__main__':
    main()
