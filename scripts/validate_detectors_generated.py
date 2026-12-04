"""Load each optional checkpoint and scan freshly generated geometric footage."""
from pathlib import Path
import argparse,gc,json,subprocess,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,torch
from kukkiri.detector_backends import PRESETS,create
from kukkiri import mask_review as masks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--output-dir",type=Path,default=Path("test-videos/generated-detector-comparison"))
    args=p.parse_args()
    folder=args.output_dir.resolve(); folder.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name("generate_motion_key_sample.py")),"--output-dir",str(folder)],check=True)
    source=folder/"generated-motion-source.mp4"
    cv2.setNumThreads(1); torch.set_num_threads(1)
    report={"generated_only":True,"device":args.device,"threshold":.01,"results":[]}
    for backend in PRESETS:
        detector=create(backend,threshold=.01,device=args.device)
        started=time.perf_counter()
        project=masks.scan(source,detector,threshold=.01)
        elapsed=time.perf_counter()-started
        target=source.with_name(source.stem+f".{backend}.kukkiri-masks.json")
        masks.save(project,target)
        loaded=masks.load(target,source)
        assert loaded["detector"]["backend"]==backend
        report["results"].append({"backend":backend,"frames":loaded["frames"],"regions":len(loaded["regions"]),
                                  "enabled_regions":sum(r["enabled"] for r in loaded["regions"]),
                                  "seconds":round(elapsed,4),"checkpoint_sha256":detector.checkpoint_hash,
                                  "class_names":detector.model.names})
        del detector; gc.collect()
        if args.device=="cuda": torch.cuda.empty_cache()
    (folder/"detector-smoke-results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
