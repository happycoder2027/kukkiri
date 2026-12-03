"""Benchmark the real blend/smoothing stage using generated tensors only."""
from pathlib import Path
import argparse,json,statistics,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from kukkiri.temporal import TemporalStabilizer
from kukkiri.streaming import _blend_frame_gpu
from kukkiri.tracker import Track


def measure(hw,budget,n,device):
    rng=np.random.default_rng(517)
    source=rng.integers(0,255,(*hw,3),dtype=np.uint8)
    t=TemporalStabilizer(.6,max_guide_pixels=budget)
    tr=Track(0)
    rect=(100,100,740,740)
    crop=torch.full((3,640,640),120.,device=device)
    mask=np.zeros(hw,bool); mask[180:660,180:660]=True
    for fi in range(n+8): tr.boxes[fi]=(180,180,660,660); tr.masks[fi]=mask
    tr.ltx_frames=set(range(n+8))
    frame=torch.from_numpy(source).to(device)
    def sync():
        if device=="cuda": torch.cuda.synchronize()
    def blend(fi):
        _blend_frame_gpu(fi,[tr],{(0,fi):(crop,1.,rect)},frame.clone(),hw,t)
    for fi in range(6): blend(fi)
    sync(); before=dict(t.stats); start=time.perf_counter()
    for fi in range(6,n+6): blend(fi)
    sync(); elapsed=time.perf_counter()-start
    return {"seconds":elapsed,"fps":n/elapsed,"guide_hw":t.stats["guide_hw"],
            "guide_s":t.stats["guide_s"]-before.get("guide_s",0),"flow_s":t.stats.get("flow_s",0)-before.get("flow_s",0)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--frames",type=int,default=40)
    p.add_argument("--output",type=Path,default=Path("test-videos/generated-motion/temporal-blend-benchmark.json"))
    args=p.parse_args()
    cv2.setNumThreads(1); torch.set_num_threads(1)
    rows=[]
    for hw in ((1080,1080),(1080,1920)):
        for budget in (640*640,640*360):
            samples=[measure(hw,budget,args.frames,args.device) for _ in range(3)]
            rows.append({"hw":hw,"guide_budget":budget,"guide_hw":samples[0]["guide_hw"],
                         "median_fps":round(statistics.median(s["fps"] for s in samples),2),
                         "median_seconds":round(statistics.median(s["seconds"] for s in samples),4),
                         "median_flow_s":round(statistics.median(s["flow_s"] for s in samples),4)})
    report={"generated_tensors_only":True,"simulated_restoration_only":True,"device":args.device,
            "measured_frames_per_repeat":args.frames,"warmup_frames":6,"repeats":3,"results":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
