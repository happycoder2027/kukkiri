"""Metadata-only AI cache estimates painted on the editor's seek slider."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QThread
from PySide6.QtGui import QColor, QPainter, QRegion
from PySide6.QtWidgets import QSlider, QStyle, QStyleOptionSlider


COLORS={'reusable':'#41b883','new':'#ee6262','unknown':'#e9b949','passthrough':'#82909e'}


def frame_spans(report,first,source_fps):
    """Worst status wins when multiple AI jobs contribute to one frame."""
    n=report['processing_frames_total']
    states=np.zeros(n,np.uint8)
    ranks={'reusable':1,'unknown':2,'new':3}
    for job in report['jobs']:
        indices=np.asarray(job['spec']['frames'],dtype=np.int64)
        indices=indices[(indices>=0)&(indices<n)]
        states[indices]=np.maximum(states[indices],ranks[job['status']])
    names=('passthrough','reusable','unknown','new')
    edges=np.r_[0,np.flatnonzero(states[1:]!=states[:-1])+1,n]
    step=source_fps/report['processing_fps']
    return [(first+round(a*step),first+round(b*step)-1,names[states[a]])
            for a,b in zip(edges[:-1],edges[1:]) if a<b]


class CacheSlider(QSlider):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cache_spans=[]

    def set_cache_spans(self,spans):
        self.cache_spans=spans
        self.update()

    def paintEvent(self,event):
        super().paintEvent(event)
        if not self.cache_spans: return
        opt=QStyleOptionSlider(); self.initStyleOption(opt)
        style=self.style()
        groove=style.subControlRect(QStyle.ComplexControl.CC_Slider,opt,QStyle.SubControl.SC_SliderGroove,self)
        handle=style.subControlRect(QStyle.ComplexControl.CC_Slider,opt,QStyle.SubControl.SC_SliderHandle,self)
        left=handle.width()/2; span=max(1,self.width()-handle.width())
        count=max(1,self.maximum()-self.minimum()+1)
        def x(frame):
            ratio=(frame-self.minimum())/count
            return left+span*(1-ratio if opt.upsideDown else ratio)
        painter=QPainter(self)
        # Some native/QSS styles repaint the groove even when asked to draw
        # only SC_SliderHandle. Keep the already painted native thumb intact.
        painter.setClipRegion(QRegion(self.rect()).subtracted(QRegion(handle)))
        painter.fillRect(QRectF(left,groove.center().y()-3,span,6),QColor(COLORS['passthrough']))
        for a,b,state in self.cache_spans:
            a=max(a,self.minimum()); b=min(b,self.maximum())
            if a>b: continue
            x0,x1=sorted((x(a),x(b+1)))
            painter.fillRect(QRectF(x0,groove.center().y()-3,max(1,x1-x0),6),QColor(COLORS[state]))


def settings(options,source,weights,model,padding):
    """Use the same CLI defaults as the actual preview request, without models."""
    from kukkiri.cli import parser
    from kukkiri.remaster import RemasterConfig
    from kukkiri.weights import default_dir,is_ltx,version_of
    args=parser().parse_args(['restore',str(source),*options])
    cfg=RemasterConfig(ltx=is_ltx(version_of(args.model)),ltx_compile=not args.no_ltx_compile,
                       max_pixels=1920*1088 if args.max_1080p else None,
                       max_fps=0. if args.keep_fps else None,mask_padding=padding,
                       small_object_boost=args.small_object_boost,
                       temporal_smoothing=args.temporal_smoothing,
                       render_cache=not args.no_render_cache,render_cache_gb=args.render_cache_gb,
                       render_cache_dir=args.render_cache_dir)
    directory=Path(args.weights or weights or default_dir(version_of(model)))
    return cfg,directory


class CacheTimelineWorker(QThread):
    def __init__(self,project,source,weights,cfg,first,stop,revision,parent,bounds_memo=None):
        super().__init__(parent)
        self.bounds_memo=bounds_memo
        self.project,self.source,self.weights,self.cfg=project,source,weights,cfg
        self.first,self.stop,self.revision=first,stop,revision
        self.result=self.error=None

    def run(self):
        from kukkiri.cache_preflight import analyze
        try:
            fps=self.project['fps']
            report=analyze(self.project,self.source,self.weights,self.cfg,
                           start_s=self.first/fps,duration_s=(self.stop-self.first)/fps,
                           cancelled=self.isInterruptionRequested,bounds_memo=self.bounds_memo)
            if not self.isInterruptionRequested():
                self.result=report,frame_spans(report,self.first,fps)
        except Exception as error:
            self.error=str(error)
