"""Generate moving geometric texture with simulated restoration flicker.

No user media or AI model weights are read. Writes before/after test videos and
numeric ground-truth error metrics for the optional temporal postprocessor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from kukkiri.temporal import TemporalStabilizer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--strength",type=float,default=.6)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parents[1]/"test-videos"/"generated-temporal")
    args=parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder=args.output_dir
    folder.mkdir(parents=True,exist_ok=True)
    stabilizer=TemporalStabilizer(args.strength)
    rng=np.random.default_rng(744)
    patch=cv2.resize(rng.integers(45,210,(24,32,3),dtype=np.uint8),(160,120),interpolation=cv2.INTER_NEAREST)
    coarse=cv2.resize(cv2.resize(patch,(16,12),interpolation=cv2.INTER_AREA),(160,120),interpolation=cv2.INTER_NEAREST)
    base=np.full((360,640,3),30,np.uint8)
    base[90:210,160:320]=patch
    source=base.copy()
    source[90:210,160:320]=coarse
    mask=np.zeros((360,640),np.uint8)
    mask[90:210,160:320]=1
    writers={name:cv2.VideoWriter(str(folder/f"generated-temporal-{name}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),24,(640,360))
             for name in ("source","raw","smoothed")}
    if not all(w.isOpened() for w in writers.values()):
        raise RuntimeError("Could not write generated test videos")
    raw_errors,smooth_errors,timings=[],[],[]
    try:
        for fi in range(72):
            transform=np.float32([[1,0,fi*1.25],[0,1,fi*.25]])
            truth=cv2.warpAffine(base,transform,(640,360),borderMode=cv2.BORDER_REFLECT)
            original=cv2.warpAffine(source,transform,(640,360),borderMode=cv2.BORDER_REFLECT)
            current_mask=cv2.warpAffine(mask,transform,(640,360),flags=cv2.INTER_NEAREST).astype(bool)
            raw=truth.astype(np.float32)
            raw[current_mask]+=20 if fi%2 else -20
            current=torch.from_numpy(raw.copy()).to(args.device).permute(2,0,1)
            alpha=torch.from_numpy(current_mask.astype(np.float32))[None].to(args.device)
            original_tensor=torch.from_numpy(original).to(args.device)
            if args.device=="cuda": torch.cuda.synchronize()
            started=time.perf_counter()
            stabilizer.begin_frame(fi,original_tensor)
            result=stabilizer.apply(0,current,alpha,(0,0,640,360))
            if args.device=="cuda": torch.cuda.synchronize()
            timings.append(time.perf_counter()-started)
            smoothed=result.permute(1,2,0).cpu().numpy()
            interior=cv2.erode(current_mask.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)
            if fi>=8:
                raw_errors.append(float(np.abs(raw[interior]-truth[interior]).mean()))
                smooth_errors.append(float(np.abs(smoothed[interior]-truth[interior]).mean()))
            writers["source"].write(original)
            writers["raw"].write(raw.round().clip(0,255).astype(np.uint8))
            writers["smoothed"].write(smoothed.round().clip(0,255).astype(np.uint8))
    finally:
        for writer in writers.values(): writer.release()
    report={"device":args.device,"strength":args.strength,"generated_frames":72,
            "raw_error":round(float(np.mean(raw_errors)),4),"smoothed_error":round(float(np.mean(smooth_errors)),4),
            "error_reduction_percent":round(100*(1-np.mean(smooth_errors)/np.mean(raw_errors)),2),
            "mean_postprocess_ms":round(1000*float(np.mean(timings[1:])),3),
            "p95_postprocess_ms":round(1000*float(np.percentile(timings[1:],95)),3),
            "stats":stabilizer.stats,"simulated_restoration_only":True}
    (folder/"generated-temporal-results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    if report["error_reduction_percent"] < 25:
        raise SystemExit("Generated flicker reduction validation failed")


if __name__=="__main__": main()
