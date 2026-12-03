"""Generate a moving/growing geometric mask and an editable two-key project."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from kukkiri import mask_review as masks,mask_motion as motion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("test-videos/generated-motion"))
    folder=parser.parse_args().output_dir
    folder.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    source=folder/"generated-motion-source.mp4"
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"mp4v"),24,(320,192))
    assert writer.isOpened()
    a=np.array([30,60,60,90]); b=np.array([180,80,260,140])
    template=np.ones((20,20),np.uint8); template[:4,:4]=0; template[7:12,7:12]=0
    texture=cv2.resize(np.random.default_rng(667).integers(70,220,(8,8,3),dtype=np.uint8),(80,80),interpolation=cv2.INTER_NEAREST)
    frames=[]; shapes=[]; boxes=[]
    for fi in range(72):
        x0,y0,x1,y1=np.rint(a+(b-a)*fi/71).astype(int)
        shape=np.zeros((192,320),bool)
        shape[y0:y1,x0:x1]=cv2.resize(template,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST).astype(bool)
        frame=np.full((192,320,3),28,np.uint8)
        patch=cv2.resize(texture,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
        frame[y0:y1,x0:x1][shape[y0:y1,x0:x1]]=patch[shape[y0:y1,x0:x1]]
        cv2.putText(frame,f"GENERATED  frame {fi} / 71",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1)
        writer.write(frame); frames.append(frame); shapes.append(shape); boxes.append((x0,y0,x1,y1))
    writer.release()
    project=masks.inspect_source(source)
    region={"id":"generated-moving-object","label":"mosaic","enabled":True,"start":0,"end":71,"keyframes":[],
            "samples":{str(fi):{"box":[boxes[fi][0]/320,boxes[fi][1]/192,boxes[fi][2]/320,boxes[fi][3]/192],"mask":masks.pack_mask(shapes[fi])} for fi in (0,71)}}
    project["regions"]=[region]; project["original_masks"]=masks.original_snapshot(project)
    motion.add(region,0,(192,320))
    motion.set_key(region,71,dict(region["motion_keys"]["0"],box=[180/320,80/192,260/320,140/192]))
    masks.save(project,source.with_suffix(".kukkiri-masks.json"))
    preview=cv2.VideoWriter(str(folder/"generated-motion-overlay.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),24,(320,192))
    maximum_error=0
    for fi,frame in enumerate(frames):
        det=masks.region_at(region,fi,(192,320))
        assert det is not None
        maximum_error=max(maximum_error,max(abs(np.asarray(det.box)-boxes[fi])))
        out=frame.copy(); out[det.mask]=(out[det.mask]*.55+np.array([255,150,60])*.45).astype(np.uint8)
        cv2.rectangle(out,det.box[:2],det.box[2:],(70,220,255),1)
        preview.write(out)
    preview.release()
    report={"generated_only":True,"frames":72,"key_frames":[0,71],"interpolated_frames":70,"max_box_error_pixels":int(maximum_error)}
    assert maximum_error<=1
    (folder/"motion-key-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
