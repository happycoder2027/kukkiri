"""Compare fixed-slot optimizations using only the generated dense 1080p fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from kukkiri import detector_backends, mask_instances, mask_review
from scripts.benchmark_detection_pipeline_gpu import stable_ids


class GeneratedProposals:
    """Dense, repeatable raw masks for the same generated video frame clock."""
    weights='generated-slot-benchmark'
    device='cpu'
    review_batch_size=16

    def __init__(self):
        self.cursor=0
        self.proposals=[]
        for frame in range(24):
            shape=(1080,1920)
            a=np.zeros(shape,bool)
            b=np.zeros(shape,bool)
            x,y=240+frame*4,320-frame*2
            a[y:y+246,x:x+326]=True
            a[y+60:y+120,x+45:x+100]=False
            b[310:545,650-frame*3:950-frame*3]=True
            if 8<=frame<15:
                joined=a|b
                joined[420:435,x+300:651-frame*3]=True
                masks=[joined]
            elif frame==18:
                masks=[a]
            else:
                masks=[a,b]
            self.proposals.append([mask_instances.from_mask(mask,shape,.9) for mask in masks])

    def scan_preparer(self):
        from kukkiri.detection_pipeline import PreparedFrames,scene_counts

        def prepare(frames):
            return PreparedFrames(frames,scene_counts=[scene_counts(frame) for frame in frames])

        self.cursor=0
        return SimpleNamespace(prepare=prepare,close=lambda:None,workers=1)

    def detect_frames(self,batch,**_):
        found=[self.proposals[frame%len(self.proposals)] for frame in range(self.cursor,self.cursor+len(batch))]
        self.cursor+=len(batch)
        return found


def sync_gpu(enabled):
    if enabled:
        torch.cuda.synchronize()


def with_generated_overlaps(detector):
    from scripts.benchmark_detection_transfers_gpu import DetectionScan

    class OverlapScan(DetectionScan):
        def __init__(self):
            super().__init__(detector,chunk=16,mode='native',record=False)
            self.proposals=GeneratedProposals().proposals

        def scan_preparer(self,*,fast_input=False):
            self.cursor=0
            return super().scan_preparer(fast_input=fast_input)

        def record_frames(self,output):
            # The real detector still runs for every frame. Supply a 48-frame
            # generated overlap sequence at regular intervals to exercise tracking.
            for i in range(len(output)):
                offset=(self.cursor+i)%768
                if offset<48: output[i]=self.proposals[offset%len(self.proposals)]
            self.cursor+=len(output)

    return OverlapScan()


class NativeDistanceTracker(mask_instances.SlotTracker):
    """Keep original seeds and reduction order, scheduling only the native calls."""

    def __init__(self,*args,distance_pool=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.distance_pool=distance_pool
        self.timing.update(slot_native_splits=0,slot_native_pairs=0,slot_native_split_s=0.)

    def _split_within_mask(self,det,seeds):
        started=perf_counter()
        self.timing['slot_native_splits']+=1
        if len(seeds)==2: self.timing['slot_native_pairs']+=1
        result=super()._split_within_mask(det,seeds)
        self.timing['slot_native_split_s']+=perf_counter()-started
        return result

    def _seed_distances(self,seeds,window):
        compute=super()._seed_distances
        if self.distance_pool is None or len(seeds)!=2:
            yield from compute(seeds,window)
            return
        second=self.distance_pool.submit(next,compute(seeds[1:],window))
        yield next(compute(seeds[:1],window))
        yield second.result()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confidence',type=float,default=.05)
    parser.add_argument('--controlled',action='store_true',help='CPU-only scan with fixed generated masks')
    parser.add_argument('--parallel-native',action='store_true',help='Compare serial and parallel distance transforms, with generated input only')
    parser.add_argument('--generated-overlaps',action='store_true',help='Run Fast v4 and add fixed overlap sequences to exercise tracking')
    parser.add_argument('--repeats',type=int,choices=range(1,6),default=3)
    parser.add_argument('--opencv-threads',type=int,default=0,
                        help='Set OpenCV threads. Zero keeps the application default.')
    args=parser.parse_args()
    if args.generated_overlaps and (not args.parallel_native or args.controlled):
        parser.error('--generated-overlaps requires the full --parallel-native Fast v4 run')
    bundled=Path(os.environ.get('LOCALAPPDATA',''))/'Programs/kukkiri/ffmpeg'
    if bundled.is_dir(): os.environ['PATH']=str(bundled)+os.pathsep+os.environ.get('PATH','')
    source = ROOT / 'test-videos/generated-pipeline-dense-1080p60.mp4'
    if not source.is_file():
        raise SystemExit('Create the fixed fixture with benchmark_detection_pipeline_gpu.py first.')
    os.environ.update(KUKKIRI_DETECT_PIPELINE='1', KUKKIRI_DETECT_CPU_WORKERS='2',
                      KUKKIRI_DETECT_NATIVE_DECODE='1', KUKKIRI_DETECT_PREFETCH='1')
    if args.parallel_native:
        # Let the real Fast run use its production input defaults.
        os.environ.pop('KUKKIRI_DETECT_CPU_WORKERS',None)
        if not args.controlled:
            from scripts.benchmark_detection_scheduling_gpu import loop_generated_fixture
            source=loop_generated_fixture(source,5)
    if args.opencv_threads:
        cv2.setNumThreads(args.opencv_threads)
    torch.set_num_threads(1)
    info = mask_review.inspect_source(source)
    frames=min(144,info['frames']) if args.controlled else info['frames']
    suffix='controlled' if args.controlled else f'gpu-{args.confidence:g}'
    if args.parallel_native: suffix=f'parallel-native-{suffix}'
    if args.generated_overlaps: suffix+='-generated-overlaps'
    if args.repeats!=3: suffix+=f'-runs{args.repeats}'
    output = ROOT / f'.devdeps/slot-tracking-{suffix}.json'
    output.parent.mkdir(exist_ok=True)
    report = dict(generated_only=True, generated_overlaps=args.generated_overlaps,
                  frames=frames, batch=16, slots=2, confidence=args.confidence,
                  gpu=None if args.controlled else torch.cuda.get_device_name(),opencv_threads=cv2.getNumThreads(),results={})
    implementation = mask_instances.SlotTracker
    models=('generated-proposals',) if args.controlled else ('lada-v4-fast','lada-v4-accurate')
    if not args.controlled and args.parallel_native: models=('lada-v4-fast',)
    for model in models:
        detector=GeneratedProposals() if args.controlled else detector_backends.create(model,threshold=args.confidence,device='cuda')
        if args.generated_overlaps: detector=with_generated_overlaps(detector)
        mask_review.scan(source,detector,threshold=args.confidence,duration_s=.55,decoder='ffmpeg',object_slots=2)
        baseline = None
        all_runs = {}
        report['results'][model] = all_runs
        configs = [('legacy',False,0),('serial',True,0),('one',True,1),('two',True,2),('four',True,4)]
        if not args.controlled:
            configs = [configs[0],configs[3]]
        if args.parallel_native: configs=[('serial-native',True,2),('parallel-native',True,2)]
        rng = random.Random(87)
        for repeat in range(args.repeats):
            if args.parallel_native:
                order=configs[::-1] if repeat%2==0 else configs
            else:
                order=configs if repeat==0 else rng.sample(configs,len(configs))
            for label,optimized,workers in order:
                with tempfile.TemporaryDirectory(prefix='generated-slot-bench-',dir=output.parent) as folder:
                    folder = Path(folder)
                    sync_gpu(not args.controlled)
                    started = perf_counter()
                    distance_pool=(ThreadPoolExecutor(1,thread_name_prefix='slot-distance')
                                   if label=='parallel-native' else nullcontext())
                    with distance_pool as pool:
                        def construct(*tracker_args,**kwargs):
                            kwargs.update(optimized=optimized,prepare_workers=workers)
                            if args.parallel_native:
                                return NativeDistanceTracker(*tracker_args,**kwargs,distance_pool=pool)
                            return implementation(*tracker_args,**kwargs)

                        with patch.object(mask_instances,'SlotTracker',construct), stable_ids():
                            project=mask_review.scan(source,detector,threshold=args.confidence,decoder='ffmpeg',object_slots=2,
                                                     checkpoint_dir=folder/'progress',resume=False,duration_s=frames/info['fps'])
                    mask_review.save(project,folder/'generated.kukkiri-masks.json')
                    elapsed = perf_counter()-started
                assert project['scan_status']['complete'] and project['scan_status']['completed_stop']==frames
                assert not detector.last_scan_timing['checkpoint_frames']
                if args.parallel_native and (args.controlled or args.generated_overlaps):
                    assert detector.last_scan_timing['slot_native_pairs']>0
                if baseline is None: baseline = project
                assert project==baseline,(model,label,'Tracking output differs')
                samples=sum(len(region.get('samples',{})) for region in project['regions'])
                row=dict(seconds=elapsed,fps=frames/elapsed,timing=detector.last_scan_timing,
                         samples=samples,exact_project=True)
                all_runs.setdefault(label,[]).append(row)
                print(model,label,repeat+1,round(elapsed,3),samples,
                      detector.last_scan_timing.get('slot_native_pairs',''),flush=True)
                output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(model,'median FPS:',{label:round(statistics.median(r['fps'] for r in rows),1)
                                    for label,rows in all_runs.items()},flush=True)


if __name__=='__main__':
    main()
