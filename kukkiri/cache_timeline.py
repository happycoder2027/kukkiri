"""Metadata-only AI cache estimates painted on the editor's seek slider."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread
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
    """The seek bar: cache state along the groove, A / B marks above it, and a
    click anywhere jumps straight to that frame (then drags from there)."""
    FLAG = 11

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cache_spans=[]
        self.marks=(None,None); self.marks_locked=False
        self.setMinimumHeight(self.FLAG+18)

    def set_cache_spans(self,spans):
        self.cache_spans=spans
        self.update()

    def set_marks(self,a,b,locked=False):
        if ((a,b),locked)!=(self.marks,self.marks_locked):
            self.marks=(a,b); self.marks_locked=locked
            self.update()

    def _geometry(self):
        opt=QStyleOptionSlider(); self.initStyleOption(opt)
        style=self.style()
        groove=style.subControlRect(QStyle.ComplexControl.CC_Slider,opt,QStyle.SubControl.SC_SliderGroove,self)
        handle=style.subControlRect(QStyle.ComplexControl.CC_Slider,opt,QStyle.SubControl.SC_SliderHandle,self)
        return opt,groove,handle

    def value_at(self,x):
        """The frame whose handle position is nearest ``x``."""
        opt,_groove,handle=self._geometry()
        return QStyle.sliderValueFromPosition(self.minimum(),self.maximum(),round(x-handle.width()/2),
                                              max(1,self.width()-handle.width()),opt.upsideDown)

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.isEnabled():
            _opt,_groove,handle=self._geometry()
            if not handle.contains(event.position().toPoint()):
                # Jump instead of a page step; the handle is then under the
                # cursor, so the press below starts a drag from here.
                self.setValue(self.value_at(event.position().x()))
        super().mousePressEvent(event)

    def paintEvent(self,event):
        super().paintEvent(event)
        a,b=self.marks
        if not self.cache_spans and a is None and b is None: return
        opt,groove,handle=self._geometry()
        left=handle.width()/2; span=max(1,self.width()-handle.width())
        count=max(1,self.maximum()-self.minimum()+1)
        def x(frame):
            ratio=(frame-self.minimum())/count
            return left+span*(1-ratio if opt.upsideDown else ratio)
        painter=QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Some native/QSS styles repaint the groove even when asked to draw
        # only SC_SliderHandle. Keep the already painted native thumb intact.
        painter.setClipRegion(QRegion(self.rect()).subtracted(QRegion(handle)))
        middle=groove.center().y()
        if a is not None or b is not None:
            # Under the cache colours: A..B shows as a frame around that stretch.
            from kukkiri.ui_theme import color
            band=QColor(color('text')); band.setAlphaF(.22)
            lo,hi=(self.minimum() if a is None else a),(self.maximum() if b is None else b)
            painter.fillRect(QRectF(x(lo),middle-5,max(2.,x(hi+1)-x(lo)),10),band)
        if self.cache_spans:
            painter.fillRect(QRectF(left,middle-3,span,6),QColor(COLORS['passthrough']))
            for first,last,state in self.cache_spans:
                first=max(first,self.minimum()); last=min(last,self.maximum())
                if first>last: continue
                x0,x1=sorted((x(first),x(last+1)))
                painter.fillRect(QRectF(x0,middle-3,max(1,x1-x0),6),QColor(COLORS[state]))
        if a is not None or b is not None:
            from kukkiri.mask_tracks import paint_mark_flags
            from kukkiri.ui_theme import color
            lo=self.minimum() if a is None else a; hi=self.maximum() if b is None else b
            style=Qt.PenStyle.DashLine if self.marks_locked else Qt.PenStyle.SolidLine
            paint_mark_flags(painter,((a,x(lo)),(b,x(hi+1))),0.,self.FLAG,middle+6,style)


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
