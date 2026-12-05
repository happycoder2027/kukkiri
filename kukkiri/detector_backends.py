"""Optional mosaic-trained YOLO detectors, independent of restoration weights."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import sys

import cv2
import numpy as np

CHOICES={"rfdetr":"RF-DETR (default)","lada-v4-fast":"Lada v4 Fast", "lada-v4-accurate":"Lada v4 Accurate",
         "lada-v3.1-fast":"Lada v3.1 Fast","lada-v3.1-accurate":"Lada v3.1 Accurate",
         "yolo-custom":"Custom YOLO segmentation (.pt)"}


def configure_review_batch(detector,size=0):
    """One model, ordered results; TensorRT retains its fixed engine capacity."""
    if type(size) is not int or not 0<=size<=64: raise ValueError('Detection batch size must be 0–64')
    if getattr(detector,'trt',False): return
    automatic=getattr(detector,'batch_capacity',4)
    detector.review_batch_size=size or automatic
    if hasattr(detector,'batch_capacity'): detector.batch_capacity=detector.review_batch_size
REVISION="bcf461d46d9a98981fc64b815df5178f42215cdf"
PRESETS={
    "lada-v4-fast":("lada_mosaic_detection_model_v4_fast.pt",5981796,"9a6b660d1d3e3797d39515e08b0e72fcc59815f38279faa7a4ab374ab2c1e3b4"),
    "lada-v4-accurate":("lada_mosaic_detection_model_v4_accurate.pt",45136630,"c244d7e49d8f88e264b8dc15f91fb21f5908ad8fb6f300b7bc88462d0801bc1f"),
    "lada-v3.1-fast":("lada_mosaic_detection_model_v3.1_fast.pt",6008612,"25d62894c16bba00468f3bcc160360bb84726b2f92751b5e235578bf2f9b0820"),
    "lada-v3.1-accurate":("lada_mosaic_detection_model_v3.1_accurate.pt",20518180,"2b6e5d6cd5a795a4dcc1205b817a7323a4bd3725cef1a7de3a172cb5689f0368"),
}


def preset_weights(backend,folder=None):
    from kukkiri.weights import default_dir
    from filelock import FileLock
    folder=Path(folder) if folder else default_dir().parent/"detectors"
    folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/(PRESETS[backend][0]+".lock")),timeout=300):
        return _download_preset(backend,folder)


def _download_preset(backend,folder):
    from kukkiri.weights import default_dir,_fetch
    name,size,digest=PRESETS[backend]
    folder=Path(folder) if folder else default_dir().parent/"detectors"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/name
    def valid():
        return path.is_file() and path.stat().st_size==size and hashlib.sha256(path.read_bytes()).hexdigest()==digest
    if not valid():
        log=logging.getLogger(__name__).warning
        log("Downloading %s (%.1f MB); no restoration model is downloaded",CHOICES[backend],size/1e6)
        part=path.with_suffix(".pt.part")
        checksum,got=_fetch(f"https://huggingface.co/ladaapp/lada/resolve/{REVISION}/{name}",part,size,log,retries=3)
        if got!=size or checksum.hexdigest()!=digest:
            part.unlink(missing_ok=True)
            raise RuntimeError("Detector download checksum mismatch; try again")
        part.replace(path)
    return path


def _yolo_class():
    local=Path(__file__).resolve().parent.parent/".local-runtime"/"detector-deps"
    if local.is_dir() and str(local) not in sys.path: sys.path.insert(0,str(local))
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    try:
        from ultralytics import YOLO
        from ultralytics.models.yolo.segment import SegmentationPredictor
        from ultralytics.utils.nms import non_max_suppression
    except ImportError as error:
        raise RuntimeError("Optional YOLO detector runtime is missing. Run setup-detectors.ps1 for this checkout, or install kukkiri[detectors].") from error
    class CompleteSegmentationPredictor(SegmentationPredictor):
        def preprocess(self,images):
            import torch
            prepared=getattr(self,'_kukkiri_prepared',None)
            if prepared is None or prepared[0]!=tuple(map(id,images)):
                return super().preprocess(images)
            from kukkiri.detection_pipeline import device_images
            tensor=device_images(prepared[1],prepared[2],self.device)
            tensor=tensor.half() if self.model.fp16 else tensor.float()
            return tensor/255

        def postprocess(self,preds,img,orig_imgs):
            return _complete_postprocess(self,preds,img,orig_imgs,non_max_suppression)

    class MosaicYOLO(YOLO):
        def predict(self,*args,**kwargs):
            kwargs.setdefault("predictor",CompleteSegmentationPredictor)
            return super().predict(*args,**kwargs)
    return MosaicYOLO


def _complete_postprocess(predictor,preds,img,orig_imgs,nms):
    """Offline review must not silently skip batch tails after YOLO's NMS time limit.

    The pinned segmentation API supplies raw detections and mask prototypes here.
    Keep its native mask construction, but finish every frame's bounded NMS work.
    """
    protos=preds[0][1] if isinstance(preds[0],tuple) else preds[1]
    args=predictor.args
    from kukkiri.detection_pipeline import batch_candidates,batched_postprocess_enabled,enabled,native_results
    end2end=getattr(predictor.model,"end2end",False)
    nc=len(predictor.model.names)
    fast=batched_postprocess_enabled() and getattr(img,'is_cuda',False)
    detections=batch_candidates(preds[0],args.conf,args.iou,args.classes,args.agnostic_nms,
                                max_det=args.max_det,nc=nc,end2end=end2end) if fast else None
    if detections is None:
        detections=nms(preds[0],args.conf,args.iou,args.classes,args.agnostic_nms,
                       max_det=args.max_det,nc=nc,end2end=end2end,max_time_img=float("inf"))
    if not isinstance(orig_imgs,list): raise RuntimeError("Mosaic predictor requires a source-image list")
    if enabled() and getattr(img,'is_cuda',False) and getattr(args,'retina_masks',False):
        # The CPU adapter already rejects empty masks. Checking here used to
        # block the scan thread before the full-size masks could be downloaded.
        return native_results(predictor,detections,img,orig_imgs,protos,defer_empty=fast)
    return predictor.construct_results(detections,img,orig_imgs,protos=protos)


class YoloMosaicDetector:
    trt=False
    def __init__(self,weights,*,threshold=.15,device="cuda",backend="yolo-custom"):
        path=Path(weights)
        if not path.is_file() or path.suffix.lower()!=".pt":
            raise ValueError("Choose an existing mosaic-trained YOLO segmentation .pt checkpoint")
        self.weights=str(path.resolve()); self.threshold=threshold; self.device=device; self.backend=backend
        self.batch_capacity=16 if str(device).startswith("cuda") else 4
        self.review_batch_size=self.batch_capacity
        self.cuda_scene_cuts=str(device).startswith("cuda")
        self.checkpoint_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        self.model=_yolo_class()(self.weights)
        if self.model.task!="segment": raise ValueError("This checkpoint is not a YOLO segmentation model")
        names=self.model.names
        self.class_map={}
        for cid,name in names.items():
            label=str(name).lower().replace("-","_")
            if "watermark" in label or "uncensor" in label or label=="clear": continue
            if "face" in label or "head" in label or label=="sfw": self.class_map[int(cid)]=2
            elif any(word in label for word in ("mosaic","censor","pixelat","nsfw")): self.class_map[int(cid)]=0
        if 0 not in self.class_map.values():
            raise ValueError("No mosaic/censor class names found. Use mosaic-trained segmentation weights; generic COCO models are not mosaic detectors.")

    def scan_preparer(self, *, fast_input=False):
        from kukkiri.detection_pipeline import enabled,ScanPreparer
        return ScanPreparer(self,fast_input=fast_input) if enabled() and str(self.device).startswith('cuda') else None

    def scan_submitter(self, *, remaining_frames=0):
        from kukkiri.detection_pipeline import AsyncYoloScan,batched_postprocess_enabled
        if (batched_postprocess_enabled() and self.device.startswith('cuda')
                and self.backend in ('lada-v4-fast','lada-v4-accurate')
                and os.environ.get('KUKKIRI_DETECT_ASYNC_DOWNLOAD','1')=='1'):
            graph_enabled=(remaining_frames>=1024 and self.review_batch_size==16
                           and os.environ.get('KUKKIRI_DETECT_CUDA_GRAPH','1')=='1')
            return AsyncYoloScan(self,graph_enabled=graph_enabled)
        return None

    def detect_frames(self,frames_bgr,batch_size=16):
        import torch
        from kukkiri.device import half_broken
        batch_size=max(1,min(self.batch_capacity,batch_size))
        results=[]
        start=0
        while start<len(frames_bgr):
            count=min(batch_size,self.batch_capacity)
            batch=[np.ascontiguousarray(frame.detach().cpu().numpy() if isinstance(frame,torch.Tensor) else frame)
                   for frame in frames_bgr[start:start+count]]
            predictor=getattr(self.model,'predictor',None)
            images=getattr(frames_bgr,'images',None)
            if predictor is not None:
                predictor._kukkiri_prepared=((tuple(map(id,batch)),images[start:start+len(batch)],getattr(frames_bgr,'ready',None))
                                             if images is not None else None)
            try:
                with torch.inference_mode():
                    predictions=self.model.predict(batch,conf=self.threshold,imgsz=640,device=self.device,
                                                   retina_masks=True,half=self.device.startswith("cuda") and not half_broken(),
                                                   classes=list(self.class_map),save=False,show=False,verbose=False,max_det=100)
                from kukkiri.detection_pipeline import enabled,download
                downloaded=download(predictions) if enabled() and self.device.startswith('cuda') else {}
            except torch.OutOfMemoryError:
                if len(batch)<=1: raise
                self.batch_capacity=max(1,len(batch)//2)
                self.review_batch_size=self.batch_capacity
                logging.getLogger(__name__).warning("Reducing YOLO batch to %s after GPU memory pressure",self.batch_capacity)
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                continue  # Retry the same source frames; never skip a batch.
            finally:
                if predictor is not None: predictor._kukkiri_prepared=None
            results.extend(self.adapt_predictions(batch,predictions,downloaded))
            start+=len(batch)
        if len(results)!=len(frames_bgr): raise RuntimeError("YOLO returned the wrong number of detection frames")
        return results

    def adapt_predictions(self,batch,predictions,downloaded,*,box_local=False):
        from kukkiri.detector import Detection
        from kukkiri.detection_pipeline import enabled
        from kukkiri.box_mask import BoxMask

        results=[]
        for frame,prediction in zip(batch,predictions):
            out=[]
            h,w=frame.shape[:2]
            if prediction.masks is not None:
                if id(prediction) in downloaded:
                    metadata,masks=downloaded[id(prediction)]
                    boxes,scores,classes=metadata[:,:4],metadata[:,4],metadata[:,5]
                else:
                    boxes=prediction.boxes.xyxy.detach().cpu().numpy()
                    scores=prediction.boxes.conf.detach().cpu().numpy()
                    classes=prediction.boxes.cls.detach().cpu().numpy()
                    masks=prediction.masks.data.detach().cpu().numpy()
                scale=min(1.,4096/max(h,w))
                for box,score,cid,mask in zip(boxes,scores,classes,masks):
                    label=self.class_map.get(int(cid))
                    if label is None or score<self.threshold: continue
                    if mask.shape!=(h,w): raise RuntimeError("YOLO returned non-source-aligned masks")
                    x0,y0,x1,y1=box
                    bounds=(max(0,min(w-1,int(x0))),max(0,min(h-1,int(y0))),
                            min(w,max(1,int(np.ceil(x1)))),min(h,max(1,int(np.ceil(y1)))))
                    if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]: continue
                    if box_local and scale==1 and enabled() and mask.dtype in (np.uint8,np.bool_):
                        # Native masks are cropped to their box; the hint is
                        # verified by pixel count, so foreground is never lost.
                        mask=BoxMask.from_dense(mask,bounds)
                        if mask.area: out.append(Detection(bounds,float(score),label,mask))
                        continue
                    if scale<1: mask=cv2.resize(mask,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_NEAREST)
                    mask=mask>0 if enabled() and mask.dtype in (np.uint8,np.bool_) else mask>.5
                    if mask.any(): out.append(Detection(bounds,float(score),label,mask))
            results.append(out)
        return results

    def detect_frame(self,frame_bgr):
        return self.detect_frames([frame_bgr])[0]


def create(backend,*,threshold=.15,device="cuda",weights=None):
    if backend not in CHOICES or backend=="rfdetr": raise ValueError("Choose an alternate detector backend")
    path=preset_weights(backend) if backend in PRESETS else weights
    if not path: raise ValueError("Choose custom YOLO segmentation weights first")
    return YoloMosaicDetector(path,threshold=threshold,device=device,backend=backend)
