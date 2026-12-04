"""Benchmark Lada batch sizes on the repository's generated geometric footage."""
from pathlib import Path
import argparse,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from kukkiri.detector_backends import create


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=int,default=96)
    p.add_argument('--output',type=Path,default=Path('test-videos/lada-batch-benchmark.json'))
    args=p.parse_args()
    cv2.setNumThreads(1); torch.set_num_threads(4)
    source=Path(__file__).resolve().parents[1]/'test-videos/generated-detection-stress-1080p60.mp4'
    cap=cv2.VideoCapture(str(source)); frames=[]
    for _ in range(args.frames):
        ok,frame=cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    assert len(frames)==args.frames
    detector=create('lada-v4-fast',device='cuda',threshold=.05)
    reference=None; rows=[]
    for batch in (4,8,16,32):
        detector.batch_capacity=batch
        detector.detect_frames(frames[:batch],batch_size=batch)
        samples=[]
        for _ in range(3):
            torch.cuda.synchronize(); started=time.perf_counter()
            detections=detector.detect_frames(frames,batch_size=batch)
            torch.cuda.synchronize(); samples.append(time.perf_counter()-started)
        same=True; max_box_difference=0.; min_iou=1.
        if reference is None: reference=detections
        for a,b in zip(reference,detections):
            if len(a)!=len(b): same=False; continue
            for x,y in zip(a,b):
                same &= x.label==y.label
                max_box_difference=max(max_box_difference,max(abs(m-n) for m,n in zip(x.box,y.box)))
                min_iou=min(min_iou,float((x.mask&y.mask).sum()/max(1,(x.mask|y.mask).sum())))
        elapsed=float(np.median(samples))
        rows.append({'batch':batch,'seconds':elapsed,'fps':len(frames)/elapsed,
                     'detections':sum(map(len,detections)),'same_counts_and_classes':bool(same),
                     'max_box_difference_px':max_box_difference,'min_mask_iou':min_iou})
        print(json.dumps(rows[-1]),flush=True)
    report={'generated_only':True,'gpu':torch.cuda.get_device_name(),'frames':len(frames),'results':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__': main()
