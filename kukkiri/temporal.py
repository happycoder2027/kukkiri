"""Optional motion-compensated blending of consecutive restored region frames."""
from __future__ import annotations

from collections import OrderedDict
import math
import logging
import time

import cv2
import numpy as np


class TemporalStabilizer:
    def __init__(self, strength, *, max_history_bytes=128 * 2**20, max_guide_pixels=640*360):
        if not math.isfinite(strength) or not 0 <= strength <= .9:
            raise ValueError("temporal smoothing must be between 0 and 0.9")
        self.strength = strength
        self.max_history_bytes = max_history_bytes
        self.max_guide_pixels=max_guide_pixels
        self.history = OrderedDict()
        self.history_bytes = 0
        self.object_limits,self.object_boxes={},{}
        self.object_areas={}
        self.fi = self.hw = self.gray = self.previous_gray = None
        self.indices = self.flow = None
        self.fields = {}
        self.stats = {"blended_region_frames": 0, "scene_resets": 0, "history_drops": 0}

    def _disable(self, error):
        self.clear()
        self.strength = 0.
        self.stats["disabled_after_error"] = True
        logging.getLogger(__name__).warning("Temporal smoothing disabled; continuing with current restorations: %s", error)

    def clear(self):
        self.history.clear()
        self.object_limits.clear()
        self.object_boxes.clear()
        self.object_areas.clear()
        self.history_bytes = 0
        self.fi = self.gray = self.previous_gray = None
        self.fields.clear()

    def forget(self, key):
        self.object_limits.pop(key,None)
        self.object_boxes.pop(key,None)
        self.object_areas.pop(key,None)
        old = self.history.pop(key, None)
        if old is not None:
            self.history_bytes -= old[2].numel() * old[2].element_size()

    def _guide(self, frame):
        import torch
        h, w = frame.shape[:2]
        if self.indices is None or self.hw != (h, w):
            scale = min(1., 640 / max(h, w),math.sqrt(self.max_guide_pixels/(h*w)))
            gh, gw = max(12, round(h * scale)), max(12, round(w * scale))
            self.indices = (np.rint(np.linspace(0, h - 1, gh)).astype(np.int64),
                            np.rint(np.linspace(0, w - 1, gw)).astype(np.int64))
        iy, ix = self.indices
        if isinstance(frame, torch.Tensor):
            if frame.device.type == "cpu":
                frame = frame.detach().numpy()
            else:
                # Download only a small source guide, never a restored/full-size
                # frame. Gather before converting to float to bound GPU scratch.
                ty, tx = (torch.as_tensor(i, device=frame.device) for i in (iy, ix))
                small = frame[ty[:, None], tx[None, :]].float()
                gray = (small * small.new_tensor([.114, .587, .299])).sum(-1)
                return gray.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        return cv2.cvtColor(np.ascontiguousarray(frame[iy[:, None], ix[None, :]]), cv2.COLOR_BGR2GRAY)

    def begin_frame(self, fi, original):
        import torch
        try:
            self._begin_frame(fi, original)
        except (torch.OutOfMemoryError, cv2.error) as error:
            self._disable(error)

    def _begin_frame(self, fi, original):
        if not self.strength:
            return
        hw = tuple(original.shape[:2])
        if self.fi is None or fi != self.fi + 1 or hw != self.hw:
            self.clear()
        previous = self.gray
        started=time.perf_counter()
        gray = self._guide(original)
        self.stats["guide_s"]=round(self.stats.get("guide_s",0.)+time.perf_counter()-started,6)
        self.stats["guide_hw"]=list(gray.shape)
        if previous is not None:
            a, b = (np.bincount(g.ravel() // 8, minlength=32) for g in (previous, gray))
            if (np.abs(a - b).sum() / (2 * gray.size) > .45
                    and np.abs(previous.astype(np.float32) - gray).mean() > 51):
                for key in list(self.history):
                    if key not in self.object_limits: self.forget(key)
                previous = None
                self.stats["scene_resets"] += 1
        self.previous_gray, self.gray, self.fi, self.hw = previous, gray, fi, hw
        self.fields.clear()
        for key in list(self.history):
            if fi-self.history[key][0] > self.object_limits.get(key,1):
                self.forget(key)

    def _field(self, device):
        import torch
        if str(device) in self.fields:
            return self.fields[str(device)]
        started=time.perf_counter()
        if self.flow is None:
            self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        a, b = self.previous_gray, self.gray
        forward = self.flow.calc(a, b, None)
        backward = self.flow.calc(b, a, None)
        gh, gw = b.shape
        yy, xx = np.mgrid[:gh, :gw].astype(np.float32)
        mx, my = xx + backward[..., 0], yy + backward[..., 1]
        followed = cv2.remap(forward, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        error = np.linalg.norm(backward + followed, axis=-1)
        old = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        appearance = np.abs(old.astype(np.float32) - b)
        confidence = np.exp(-.5 * (error / 1.5)**2 - .5 * (appearance / 20.)**2)
        confidence[(error > 2.5) | (appearance > 45) | (mx < 0) | (mx > gw - 1) | (my < 0) | (my > gh - 1)] = 0
        backward[..., 0] *= (self.hw[1] - 1) / (gw - 1)
        backward[..., 1] *= (self.hw[0] - 1) / (gh - 1)
        field = np.concatenate((backward, confidence[..., None]), -1)
        result = torch.from_numpy(field).to(device).permute(2, 0, 1)[None]
        self.fields[str(device)] = result
        self.stats["flow_s"]=round(self.stats.get("flow_s",0.)+time.perf_counter()-started,6)
        return result

    def apply(self, key, crop, alpha, rect):
        """Blend before source compositing; histories never span track IDs/gaps."""
        import torch
        try:
            return self._apply(key, crop, alpha, rect)
        except (torch.OutOfMemoryError, cv2.error) as error:
            self._disable(error)
            return crop

    def _apply(self, key, crop, alpha, rect):
        import torch
        import torch.nn.functional as F

        if not self.strength:
            return crop
        previous = self.history.get(key)
        result = crop
        if previous is not None and previous[0] == self.fi - 1 and self.previous_gray is not None:
            _, old_rect, data, event = previous
            if data.device == crop.device:
                if event is not None:
                    torch.cuda.current_stream(crop.device).wait_event(event)
                    data.record_stream(torch.cuda.current_stream(crop.device))
                x0, y0, x1, y1 = rect
                ph, pw = crop.shape[-2:]
                ys, xs = torch.meshgrid(torch.linspace(y0, y1 - 1, ph, device=crop.device),
                                        torch.linspace(x0, x1 - 1, pw, device=crop.device), indexing="ij")
                global_grid = torch.stack((xs * (2 / max(1, self.hw[1] - 1)) - 1,
                                           ys * (2 / max(1, self.hw[0] - 1)) - 1), -1)[None]
                field = F.grid_sample(self._field(crop.device), global_grid, align_corners=True, padding_mode="zeros")[0]
                ox0, oy0, ox1, oy1 = old_rect
                px, py = xs + field[0], ys + field[1]
                grid = torch.stack(((px - ox0) * (2 / max(1, ox1 - ox0 - 1)) - 1,
                                     (py - oy0) * (2 / max(1, oy1 - oy0 - 1)) - 1), -1)[None]
                warped = F.grid_sample(data[None], grid, align_corners=True, padding_mode="zeros")[0]
                inside = ((px >= ox0) & (px <= ox1 - 1) & (py >= oy0) & (py <= oy1 - 1))
                weight = self.strength * field[2:3] * inside * warped[3:4] * alpha[:1]
                result = crop * (1 - weight) + warped[:3] * weight
                self.stats["blended_region_frames"] += 1
        # One frame per active region, with an aggregate bound. Oversized
        # regions safely use the current output rather than retaining history.
        self._store(key,result,alpha,rect)
        return result

    def _store(self,key,result,alpha,rect):
        import torch
        self.forget(key)
        needed = (result.numel() + alpha[:1].numel()) * 4
        if needed <= self.max_history_bytes:
            while self.history and self.history_bytes + needed > self.max_history_bytes:
                self.forget(next(iter(self.history)))
                self.stats["history_drops"] += 1
            data = torch.cat((result.detach().clamp(0, 255), alpha[:1].detach()), 0).contiguous()
            event = None
            if data.is_cuda:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(data.device))
            self.history[key] = (self.fi, tuple(rect), data, event)
            self.history_bytes += data.numel() * data.element_size()
        else:
            self.stats["history_drops"] += 1

    def apply_object(self, identity, crop, alpha, rect, object_box, max_gap):
        """User-confirmed identity survives detector split/merge and hidden gaps.

        User-defined object extents align translation/scale without following
        changing mosaic blocks. A more complete recent reference can reacquire
        a reappearing object without painting invisible frames. Rotation and
        deformation may need lower weights/new masks; this is an appearance
        prior, not an amodal reconstruction or a learned identity model.
        """
        import torch
        try:
            return self._apply_object(identity,crop,alpha,rect,object_box,max_gap)
        except (torch.OutOfMemoryError,cv2.error) as error:
            self._disable(error)
            return crop

    def _apply_object(self,identity,crop,alpha,rect,box,max_gap):
        import torch
        import torch.nn.functional as F
        if not self.strength: return crop
        key=("object",*identity)
        reference=("object-reference",*identity)
        previous=self.history.get(key)
        old_box=self.object_boxes.get(key)
        anchor=self.history.get(reference)
        if anchor is not None and (previous is None or self.fi-previous[0]>1
                                   or self.object_areas.get(key,0)<.75*self.object_areas.get(reference,0)):
            previous=anchor
            old_box=self.object_boxes.get(reference)
        result=crop
        if previous is not None and old_box is not None:
            old_fi,old_rect,data,event=previous
            age=self.fi-old_fi
            if 1<=age<=max_gap and data.device==crop.device:
                if event is not None:
                    torch.cuda.current_stream(crop.device).wait_event(event)
                    data.record_stream(torch.cuda.current_stream(crop.device))
                x0,y0,x1,y1=rect
                ys,xs=torch.meshgrid(torch.arange(y0,y1,device=crop.device,dtype=torch.float32),
                                     torch.arange(x0,x1,device=crop.device,dtype=torch.float32),indexing="ij")
                bx0,by0,bx1,by1=box
                ox0,oy0,ox1,oy1=old_box
                px=ox0+(xs-bx0)*max(1,ox1-ox0-1)/max(1,bx1-bx0-1)
                py=oy0+(ys-by0)*max(1,oy1-oy0-1)/max(1,by1-by0-1)
                ratio=((bx1-bx0)*(by1-by0))/max(1,(ox1-ox0)*(oy1-oy0))
                confidence=min(ratio,1/max(ratio,1e-6))**.5
                rx0,ry0,rx1,ry1=old_rect
                grid=torch.stack(((px-rx0)*(2/max(1,rx1-rx0-1))-1,(py-ry0)*(2/max(1,ry1-ry0-1))-1),-1)[None]
                warped=F.grid_sample(data[None],grid,align_corners=True,padding_mode="zeros")[0]
                inside=(px>=rx0)&(px<=rx1-1)&(py>=ry0)&(py<=ry1-1)
                influence=self.strength if age==1 else min(self.strength,.65)*math.exp(-(age-1)/max(1,max_gap))
                weight=influence*confidence*inside*warped[3:4]*alpha[:1]
                result=crop*(1-weight)+warped[:3]*weight
                self.stats["object_blended_frames"]=self.stats.get("object_blended_frames",0)+1
                if age>1: self.stats["object_gap_reuses"]=self.stats.get("object_gap_reuses",0)+1
                support=(alpha[:1]>.1).sum().clamp_min(1)
                actual=float(((weight*(alpha[:1]>.1)).sum()/support).item())
                self.stats["object_weight_sum"]=round(self.stats.get("object_weight_sum",0.)+actual,5)
                self.stats["object_mean_weight"]=round(self.stats["object_weight_sum"]/self.stats["object_blended_frames"],5)
        self._store(key,result,alpha,rect)
        if key in self.history:
            self.object_limits[key]=max(1,max_gap)
            self.object_boxes[key]=tuple(box)
            area=float(alpha[:1].sum().item())
            self.object_areas[key]=area
            if reference not in self.history or area>=.9*self.object_areas.get(reference,0):
                self._store(reference,result,alpha,rect)
                if reference in self.history:
                    self.object_limits[reference]=max(1,max_gap)
                    self.object_boxes[reference]=tuple(box)
                    self.object_areas[reference]=area
        return result
