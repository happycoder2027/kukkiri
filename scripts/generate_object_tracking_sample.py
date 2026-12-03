"""Generate two crossing objects, detector merge/split masks and an occlusion.

Only generated geometric pixels are used. Simulated restoration noise tests
object-local appearance reuse; this does not run an AI restoration model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from kukkiri import mask_review as masks,mask_objects as objects
from kukkiri.streaming import _blend_frame_gpu
from kukkiri.temporal import TemporalStabilizer
from kukkiri.tracker import Track


def generate(folder):
    folder.mkdir(parents=True,exist_ok=True)
    source=folder/"generated-objects-source.mp4"
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"mp4v"),24,(320,192))
    if not writer.isOpened(): raise RuntimeError("Could not create generated object video")
    rng=np.random.default_rng(672)
    textures=[cv2.resize(rng.integers(45,210,(10,10,3),dtype=np.uint8),size,interpolation=cv2.INTER_NEAREST)
              for size in ((40,40),(64,64))]
    frames,truths,shapes=[],[],[]
    for fi in range(72):
        original=np.full((192,320,3),30,np.uint8)
        truth=[]; geometry=[]
        for index,(x,y,w,h) in enumerate(((30+fi*3,76,40,40),(220-fi*3,64,64,64))):
            clean=np.full_like(original,30)
            clean[y:y+h,x:x+w]=textures[index]
            shape=np.zeros((192,320),bool); shape[y:y+h,x:x+w]=True
            coarse=cv2.resize(cv2.resize(textures[index],(5,5),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_NEAREST)
            original[y:y+h,x:x+w]=coarse
            truth.append(clean)
            geometry.append(shape)
        writer.write(original)
        frames.append(original); truths.append(truth); shapes.append(geometry)
    writer.release()
    project=masks.inspect_source(source)
    detector={}
    for fi,(a,b) in enumerate(shapes):
        hits=[("merged",a|b)] if (a&b).any() else [("A-before" if fi<30 else "A-after",a),("B-before" if fi<30 else "B-after",b)]
        for name,mask in hits:
            r=detector.setdefault(name,{"id":"auto-"+name,"label":"mosaic","enabled":True,"start":fi,"end":fi,"samples":{},"keyframes":[]})
            r["end"]=fi
            x0,y0,x1,y1=masks.mask_bounds(mask)
            r["samples"][str(fi)]={"box":[x0/320,y0/192,x1/320,y1/192],"mask":masks.pack_mask(mask),"score":.8}
    project["regions"]=list(detector.values())
    project["original_masks"]=masks.original_snapshot(project)
    named=[objects.create(project,name,0,72) for name in ("Object A","Object B")]
    for fi,pair in enumerate(shapes):
        for r,mask in zip(named,pair): masks.set_brush(r,fi,mask,np.zeros_like(mask))
    objects.set_hidden(project,named[0]["object_id"],32,36,True)
    masks.save(project,source.with_suffix(".kukkiri-masks.json"))
    return project,frames,truths,named


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parents[1]/"test-videos"/"generated-objects")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    cv2.setNumThreads(1); torch.set_num_threads(1)
    project,frames,truths,named=generate(args.output_dir)
    index={r["object_id"]:i for i,r in enumerate(named)}
    memory=TemporalStabilizer(.9)
    writers={key:cv2.VideoWriter(str(args.output_dir/f"generated-objects-{key}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),24,(320,192)) for key in ("raw","stable")}
    raw_error=[]; stable_error=[]; hidden_jobs=0; ownership_conflicts=0
    try:
        for fi,original in enumerate(frames):
            tracks=[]; raw_acc={}; stable_acc={}; visible={}
            owned=np.zeros((192,320),bool)
            for key,d,obj in objects.frame_detections(project,fi,(192,320)):
                if obj is None: continue
                oid=obj["object_id"]
                ownership_conflicts+=int((owned&d.mask).any()); owned|=d.mask
                if oid==named[0]["object_id"] and 32<=fi<36: hidden_jobs+=1
                tr=Track(len(tracks),object_id=oid,object_layer=obj["object_layer"],object_max_gap=120)
                tr.boxes[fi]=obj["object_pose"]; tr.object_boxes[fi]=obj["object_pose"]
                tr.masks[fi]=d.mask
                if d.erase_mask is not None: tr.erase_masks[fi]=d.erase_mask
                tracks.append(tr)
                rect=obj["object_pose"]
                x0,y0,x1,y1=rect
                noise=20 if (fi+index[oid])%2 else -20
                current=torch.from_numpy(truths[fi][index[oid]][y0:y1,x0:x1].astype(np.float32)+noise).to(args.device).permute(2,0,1)
                raw_acc[(tr.track_id,fi)]=(current.clone(),1.,rect)
                stable_acc[(tr.track_id,fi)]=(current.clone(),1.,rect)
                visible[oid]=d.mask
            raw=torch.from_numpy(original.copy()).to(args.device)
            stable=torch.from_numpy(original.copy()).to(args.device)
            ordered=sorted(tracks,key=lambda tr:tr.object_layer)
            _blend_frame_gpu(fi,ordered,raw_acc,raw,(192,320))
            _blend_frame_gpu(fi,ordered,stable_acc,stable,(192,320),memory)
            raw_np=raw.cpu().numpy(); stable_np=stable.cpu().numpy()
            for oid,mask in visible.items():
                if fi>=8 and mask.any():
                    clean=truths[fi][index[oid]].astype(np.float32)
                    raw_error.append(float(np.abs(raw_np[mask].astype(float)-clean[mask]).mean()))
                    stable_error.append(float(np.abs(stable_np[mask].astype(float)-clean[mask]).mean()))
            writers["raw"].write(raw_np)
            writers["stable"].write(stable_np)
    finally:
        for writer in writers.values(): writer.release()
    report={"frames":72,"objects":2,"hidden_object_A_frames":[32,35],"named_jobs_while_hidden":hidden_jobs,
            "ownership_conflicts":ownership_conflicts,"raw_error":round(float(np.mean(raw_error)),4),
            "stable_error":round(float(np.mean(stable_error)),4),
            "error_reduction_percent":round(100*(1-np.mean(stable_error)/np.mean(raw_error)),2),
            "temporal":memory.stats,"simulated_restoration_only":True}
    (args.output_dir/"generated-objects-results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    if hidden_jobs or ownership_conflicts or not memory.stats.get("object_gap_reuses") or report["error_reduction_percent"]<25:
        raise SystemExit("Generated object validation failed")


if __name__=="__main__": main()
