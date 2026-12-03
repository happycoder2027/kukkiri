"""A/B detector batching on the generated SFW stress clip, using real weights."""
import argparse
import json
import logging
from pathlib import Path
import time

import cv2
import torch

from kukkiri.detector import CensorDetector
from kukkiri import mask_review as masks
from kukkiri.weights import detector_checkpoint, restore_detector_dir


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=12.)
    args=parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    root=Path(__file__).resolve().parents[1]/'test-videos'
    src=root/'generated-detection-stress-1080p60.mp4'
    detector=CensorDetector(detector_checkpoint(restore_detector_dir(args.weights)),size='seg_medium',threshold=.35)
    detector.trt=True
    detector._trt_init()
    cap=cv2.VideoCapture(str(src))
    frames=[]
    for _ in range(32):
        ok,frame=cap.read()
        if ok:frames.append(frame)
    cap.release()
    detector.detect_frames(frames)
    records=[]
    class Timing(logging.Handler):
        def emit(self,record):
            if record.msg=='mask detection timing: %s':records.append(json.loads(record.args[0]))
    logger=logging.getLogger('kukkiri.mask_review')
    logger.setLevel(logging.INFO)
    logger.addHandler(Timing())
    class Proxy:
        weights=detector.weights
        def __init__(self,optimized):self.trt=optimized
        def detect_frames(self,batch,batch_size):return detector.detect_frames(batch,batch_size)
    projects=[]
    results={}
    for label,optimized in [('four_frame_baseline',False),('full_batch_optimized',True)]:
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        project=masks.scan(src,Proxy(optimized),duration_s=args.seconds,threshold=.35)
        elapsed=time.perf_counter()-started
        projects.append(project)
        results[label]=dict(records[-1],wall_s=elapsed,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20)
        print(label,json.dumps(results[label]),flush=True)
    results['identical_projects']=projects[0]==projects[1]
    results['speedup']=results['four_frame_baseline']['wall_s']/results['full_batch_optimized']['wall_s']
    results['gpu']=torch.cuda.get_device_name()
    (root/'gpu-detection-benchmark.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    assert results['identical_projects'],'Detection outputs differed; inspect the benchmark before using the optimization'
    print('IDENTICAL MASK PROJECTS; end-to-end scan speedup',round(results['speedup'],3),flush=True)


if __name__=='__main__':main()
