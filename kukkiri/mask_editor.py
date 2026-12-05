"""Local mask timeline. Video frames remain on the user's computer."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal, QProcess, QProcessEnvironment, QEvent, QThread, QItemSelectionModel
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget, QApplication,
                               QAbstractSpinBox, QLineEdit, QAbstractItemView, QProgressDialog, QScrollArea,
                               QGroupBox, QFormLayout, QDoubleSpinBox, QMenu, QInputDialog, QFrame,
                                QSplitter, QSizePolicy, QToolButton, QToolTip, QTabWidget, QButtonGroup,
                                QGridLayout, QProgressBar, QScrollBar)

from kukkiri import mask_review as masks
from kukkiri import project as kproject
from kukkiri import mask_tracks
from kukkiri.i18n import tr
from kukkiri.project_io import run_project_io
from kukkiri.ui_theme import color as theme_color


def _duration_text(seconds):
    if seconds is None: return tr('Estimating…')
    seconds=max(0,int(seconds));hours,seconds=divmod(seconds,3600);minutes,seconds=divmod(seconds,60)
    return f'{hours}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes}:{seconds:02d}'


def _help_on(text,*widgets):
    """Keep contextual explanations on their controls instead of in the layout."""
    for widget in widgets:
        existing=widget.toolTip()
        widget.setToolTip(existing+"\n\n"+text if existing else text)


class MaskCanvas(QWidget):
    edited = Signal(object)
    selected = Signal(str)
    toggled_selection = Signal(str)
    interaction = Signal()
    painted = Signal(object)
    moved = Signal(object)
    context_requested = Signal(object)
    zoom_changed = Signal(float)
    cleared = Signal()  # Clicked empty space with the select tool.
    brush_owner_changed = Signal(object)
    brush_size_requested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.frame = self.project = None
        self.display_frame=None
        self.read_only=False
        self.fi, self.region_id, self.mode = 0, None, "edit"
        self.selected_ids = set()
        self.locked_region_id = None
        self.move_drag = None
        self.overlays, self.points, self.anchor, self.drag, self.draft = True, [], None, None, []
        self.image_rect = QRectF()
        self.zoom=1.
        self.view_center=QPointF(.5,.5)
        self.pan_drag=None
        self.brush_size, self.stroke, self.cursor = 65, None, None
        self.preview_export=False
        self.mask_padding=0
        self.processing_hw=None
        self._export_cache=None
        # Set by the editor while playing: (fi, hw, overlay shape) -> prepared
        # coverage layers from the playback buffer, or None.
        self.layer_lookup=None
        self._brush_owner_hint=None
        self._brush_wheel=0.
        self.small_object_badges={}; self.small_object_badge_frame=None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_frame(self, frame, project, fi, region_id, selected_ids=None):
        self._export_cache=None
        if fi!=self.fi or project is not self.project or region_id!=self.region_id:
            self.cancel_move()
        if self.frame is not None and self.frame.shape[:2]!=frame.shape[:2]:
            self.zoom=1.; self.view_center=QPointF(.5,.5); self.zoom_changed.emit(self.zoom)
        self._cancel_pan()
        self.frame, self.project, self.fi, self.region_id = frame, project, fi, region_id
        self._update_view()
        self.selected_ids = set(selected_ids) if selected_ids is not None else ({region_id} if region_id else set())
        self.points = []
        for r in project["regions"]:
            if r["id"] == region_id and r["start"] <= fi <= r["end"]:
                if r.get("object_track"):
                    from kukkiri.mask_objects import hidden
                    if hidden(r,fi): continue
                    if self._display_detection(r,frame.shape[:2]) is None: continue
                edit=r.get("brushes",{}).get(str(fi),{})
                points = None if self.mode=="transform" or r.get("motion_keys") or edit.get("replace_base") or edit.get("replace_shape") else masks.polygon_at(r, fi)
                if points is None:
                    d = masks.region_at(r, fi, frame.shape[:2])
                    if d:
                        h, w = frame.shape[:2]
                        x0, y0, x1, y1 = d.box
                        points = [[x0 / w, y0 / h], [x1 / w, y0 / h], [x1 / w, y1 / h], [x0 / w, y1 / h]]
                if points is not None:
                    self.points = np.asarray(points).tolist()
        self.update()

    def _update_view(self):
        if self.frame is None: return
        h,w=self.frame.shape[:2]
        scale=min(self.width()/w,self.height()/h)*self.zoom
        width,height=w*scale,h*scale
        def bound(center,extent,viewport):
            return .5 if extent<=viewport else float(np.clip(center,viewport/(2*extent),1-viewport/(2*extent)))
        self.view_center=QPointF(bound(self.view_center.x(),width,self.width()),bound(self.view_center.y(),height,self.height()))
        self.image_rect=QRectF(self.width()/2-self.view_center.x()*width,self.height()/2-self.view_center.y()*height,width,height)

    def reset_view(self):
        self.finish_stroke()
        self._cancel_pan(); self.zoom=1.; self.view_center=QPointF(.5,.5)
        self._update_view(); self.zoom_changed.emit(self.zoom); self.update()

    def _cancel_pan(self):
        if self.pan_drag is not None:
            self.pan_drag=None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode=="move" else Qt.CursorShape.ArrowCursor)

    def resizeEvent(self,event):
        self._update_view()
        super().resizeEvent(event)

    def wheelEvent(self,event):
        if self.frame is None: event.ignore(); return
        if event.modifiers()&Qt.KeyboardModifier.ControlModifier:
            delta=event.angleDelta().y()/120 or event.pixelDelta().y()/40
            self._brush_wheel+=delta
            steps=math.trunc(self._brush_wheel)
            self._brush_wheel-=steps
            if steps:
                self.interaction.emit()
                self.brush_size_requested.emit(max(1,min(512,self.brush_size+steps*5)))
            event.accept(); return
        if self.pan_drag is not None or self.stroke is not None or self.move_drag is not None or self.anchor is not None or self.drag is not None:
            event.accept(); return
        delta=event.angleDelta().y()/120 or event.pixelDelta().y()/240
        if not delta: event.ignore(); return
        self.interaction.emit()
        point=event.position()
        anchor=self._normal(point)
        previous=self.zoom
        self.zoom=float(np.clip(self.zoom*1.2**float(np.clip(delta,-4,4)),.25,32.))
        if self.zoom!=previous:
            width=self.image_rect.width()*self.zoom/previous
            height=self.image_rect.height()*self.zoom/previous
            self.view_center=QPointF(anchor[0]+(self.width()/2-point.x())/width,
                                     anchor[1]+(self.height()/2-point.y())/height)
            self._update_view(); self.zoom_changed.emit(self.zoom); self.update()
        event.accept()

    def _overlay_shape(self,hw):
        # Zoom is a drawing transform, never a request for huge mask buffers.
        h,w=hw
        scale=min(self.image_rect.width()/w,self.image_rect.height()/h,1.,2048/max(h,w))
        return max(1,round(h*scale)),max(1,round(w*scale))

    def _screen(self, point):
        return QPointF(self.image_rect.x() + point[0] * self.image_rect.width(),
                       self.image_rect.y() + point[1] * self.image_rect.height())

    def _normal(self, point):
        r = self.image_rect
        return [float(np.clip((point.x() - r.x()) / max(1, r.width()), 0, 1)),
                float(np.clip((point.y() - r.y()) / max(1, r.height()), 0, 1))]

    def _display_detection(self,region,hw,apply_brush=True,project=None,fi=None):
        project=self.project if project is None else project
        fi=self.fi if fi is None else fi
        if region.get("object_track"):
            from kukkiri.mask_objects import hidden
            from kukkiri.mask_motion import object_parts
            parts=object_parts([r for r in project["regions"] if r.get("object_id")==region["object_id"]],fi)
            if not any(r["id"]==region["id"] for r in parts): return None
            if hidden(region,fi): return None
        return masks.region_at(region,fi,hw,apply_brush=apply_brush)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme_color("viewer"))
        if self.frame is None:
            return
        source = np.ascontiguousarray(self.display_frame if self.display_frame is not None else self.frame)
        ih, iw = source.shape[:2]
        h,w=self.frame.shape[:2]
        self._update_view()
        painter.drawImage(self.image_rect, QImage(source.data, iw, ih, source.strides[0], QImage.Format.Format_BGR888))
        if self.overlays or self.stroke is not None:
            layers=None
            if (self.layer_lookup is not None and self.overlays and self.stroke is None
                    and self.move_drag is None and not self.preview_export):
                layers=self.layer_lookup(self.fi,(h,w),self._overlay_shape((h,w)))
            if layers is None:
                rgba, enabled, overlap, outlines = self.coverage_layer((h, w))
                (ox, oy), (mh, mw) = (0, 0), rgba.shape[:2]
            else:
                rgba, (ox, oy), (mh, mw), overlap, outlines = layers
                enabled = None
            if self.preview_export and self.stroke is None and self.move_drag is None:
                coverage=self.export_coverage(enabled.shape)
                orange=np.zeros((*coverage.shape,4),np.uint8)
                orange[...,:3]=(255,174,45)
                orange[...,3]=np.rint(coverage*(~enabled)*150).astype(np.uint8)
                painter.drawImage(self.image_rect,QImage(orange.data,coverage.shape[1],coverage.shape[0],coverage.shape[1]*4,QImage.Format.Format_RGBA8888))
            if rgba is not None:
                ir, ch, cw = self.image_rect, rgba.shape[0], rgba.shape[1]
                sx, sy = ir.width() / mw, ir.height() / mh
                painter.drawImage(QRectF(ir.x() + ox * sx, ir.y() + oy * sy, cw * sx, ch * sy),
                                  QImage(rgba.data, cw, ch, rgba.strides[0], QImage.Format.Format_RGBA8888))
            annotation_boxes=[]
            for region, d in outlines:
                color = (QColor(*region.get("object_color",[80,170,255])) if region.get("object_track") and region["enabled"] else
                         QColor("#39e07b" if region["enabled"] else "#ff6a6a"))
                x0, y0, x1, y1 = d.box
                selected = region["id"] in self.selected_ids
                painter.setPen(QPen(QColor("#ffdc57") if selected else color, 3 if selected else 1))
                screen_box=QRectF(self._screen((x0 / w, y0 / h)),self._screen((x1 / w,y1 / h)))
                painter.drawRect(screen_box)
                if (selected or region.get('object_track')) and screen_box.intersects(QRectF(self.rect())):
                    tag=self.region_annotation(region)
                    metrics=painter.fontMetrics()
                    # A marker after the label: start key, key, keyed (between keys) or edited.
                    state=mask_tracks.key_state(self.project,region,self.fi)
                    marker=tr(mask_tracks.KEY_STATES[state][0]) if state else ''
                    extra=metrics.horizontalAdvance(marker)+22 if marker else 0
                    tag=metrics.elidedText(tag,Qt.TextElideMode.ElideRight,max(80,self.width()-16-extra))
                    anchor=self._screen((x0/w,y0/h))+QPointF(4,-4)
                    bounds=metrics.boundingRect(tag).adjusted(-3,-2,3+extra,2)
                    bounds.moveTopLeft(QPointF(min(max(3,anchor.x()),max(3,self.width()-bounds.width()-3)),
                        min(max(3,anchor.y()-bounds.height()),max(3,self.height()-bounds.height()-3))).toPoint())
                    for _ in range(len(annotation_boxes)+1):
                        if not any(bounds.intersects(old) for old in annotation_boxes): break
                        if bounds.bottom()+bounds.height()+2>=self.height(): break
                        bounds.translate(0,bounds.height()+2)
                    annotation_boxes.append(bounds)
                    painter.fillRect(bounds,QColor(0,0,0,210))
                    text_box=QRectF(bounds).adjusted(0,0,-extra,0)
                    painter.drawText(text_box,Qt.AlignmentFlag.AlignCenter,tag)
                    if marker:
                        _, fill, hollow=mask_tracks.KEY_STATES[state]
                        cx,cy,r=text_box.right()+9,bounds.center().y()+.5,5.
                        diamond=QPolygonF([QPointF(cx,cy-r),QPointF(cx+r,cy),QPointF(cx,cy+r),QPointF(cx-r,cy)])
                        painter.save()
                        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                        painter.setPen(QPen(QColor(fill),1.5))
                        painter.setBrush(Qt.BrushStyle.NoBrush if hollow else QColor(fill))
                        painter.drawPolygon(diamond)
                        painter.restore()
                        painter.drawText(QRectF(cx+r+4,bounds.top(),extra-r-13,bounds.height()),
                                         Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignLeft,marker)
            if overlap:
                painter.setPen(QColor("white"))
                painter.fillRect(QRectF(self.image_rect.x(), self.image_rect.y(), self.image_rect.width(), 25), QColor(0, 0, 0, 180))
                message=("Object overlap: front priority owns shared pixels. Keep different object identities separate."
                         if any(r.get("object_track") for r in self.project["regions"]) else
                         "Overlapping enabled masks: merge regions that belong together.")
                painter.drawText(self.image_rect.topLeft() + QPointF(5, 18), tr(message))
        points = [] if self.mode in ("paint", "erase", "move") else self.draft or self.points
        if self.move_drag is not None:
            points=[]  # The moving bounds are drawn with the preview mask.
        if points:
            painter.setPen(QPen(QColor("#ffdc57"), 2))
            painter.drawPolygon(QPolygonF([self._screen(p) for p in points]))
            for point in points:
                painter.drawEllipse(self._screen(point), 5, 5)
        if self.mode in ("paint", "erase") and self.cursor is not None and self.pan_drag is None:
            radius = self.brush_size * self.image_rect.width() / w / 2
            info=self.brush_preview()
            color=QColor(*info["color"])
            painter.setPen(QPen(QColor("#181818"),3))
            painter.drawEllipse(self.cursor, radius, radius)
            painter.setPen(QPen(color,2,Qt.PenStyle.DashLine if info["erasing"] else Qt.PenStyle.SolidLine))
            painter.drawEllipse(self.cursor, radius, radius)
            if info["erasing"]:
                painter.drawLine(self.cursor+QPointF(-4,0),self.cursor+QPointF(4,0))
            else:
                painter.drawLine(self.cursor+QPointF(-4,0),self.cursor+QPointF(4,0))
                painter.drawLine(self.cursor+QPointF(0,-4),self.cursor+QPointF(0,4))
            label=tr("Erase: {name}" if info["erasing"] else "Paint: {name}",name=info["name"])
            if info.get('layer') is not None: label+=f" · L{info['layer']}"
            label=painter.fontMetrics().elidedText(label,Qt.TextElideMode.ElideRight,max(100,self.width()-24))
            rect=painter.fontMetrics().boundingRect(label).adjusted(-6,-3,6,3)
            x=min(max(6,self.cursor.x()+radius+10),max(6,self.width()-rect.width()-6))
            y=min(max(6,self.cursor.y()+radius+8),max(6,self.height()-rect.height()-6))
            rect.moveTopLeft(QPointF(x,y).toPoint())
            painter.fillRect(rect,QColor(0,0,0,210))
            painter.setPen(color)
            painter.drawText(rect,Qt.AlignmentFlag.AlignCenter,label)
            self._notify_brush_owner(info)

    def region_annotation(self,region,project=None):
        show_badge=project is None
        project=project if project is not None else self.project
        if region.get('object_track'):
            from kukkiri.mask_objects import layer_ranks
            tag=f"{region['object_name']} · L{layer_ranks(project)[region['object_id']]}"
            if (region.get('samples',{}).get(str(self.fi),{}).get('estimated_split')
                    and str(self.fi) not in region.get('brushes',{}) and not region.get('motion_keys')):
                tag+=' · '+tr('Estimated split')
        else: tag=f"R{next(i for i,r in enumerate(project['regions'],1) if r['id']==region['id'])}"
        key='object:'+region['object_id'] if region.get('object_track') else region['id']
        badge=self.small_object_badges.get(key) if show_badge and self.small_object_badge_frame==self.fi else None
        return tag+' · '+badge if badge else tag

    def export_coverage(self,preview_hw):
        """Export alpha before temporal/fade weights; show extra coverage in orange.

        Use the real processing-resolution feather/expansion, exclusions and
        named-object ownership. Only the final display image is downsampled.
        """
        key=(preview_hw,self.mask_padding,self.processing_hw)
        if self._export_cache is not None and self._export_cache[0]==key: return self._export_cache[1]
        from kukkiri.geometry import blend_mask,mosaic_block,_region_under
        from kukkiri.mask_objects import frame_detections
        h,w=self.processing_hw or self.frame.shape[:2]
        ph,pw=preview_hw
        result=np.zeros((ph,pw),np.float32)
        margin=mosaic_block(h)+self.mask_padding+1
        for _,d,obj in frame_detections(self.project,self.fi,(h,w)):
            x0,y0,x1,y1=d.box
            rect=(max(0,x0-margin),max(0,y0-margin),min(w,x1+margin),min(h,y1+margin))
            alpha=blend_mask(d.mask,rect,(h,w),self.mask_padding)[...,0]
            if obj is not None: alpha*=(_region_under(d.mask,rect,(h,w))>.5)
            if d.erase_mask is not None: alpha[_region_under(d.erase_mask,rect,(h,w))>.5]=0
            a,b,c,e=rect
            left,top=round(a*pw/w),round(b*ph/h)
            right,bottom=max(left+1,round(c*pw/w)),max(top+1,round(e*ph/h))
            right,bottom=min(pw,right),min(ph,bottom)
            if right>left and bottom>top:
                view=result[top:bottom,left:right]
                np.maximum(view,cv2.resize(alpha,(right-left,bottom-top),interpolation=cv2.INTER_AREA),out=view)
        self._export_cache=key,result
        return result

    def coverage_layer(self, hw, project=None, fi=None, shape=None):
        """Mask coverage as one RGBA image at overlay size: excluded masks red,
        enabled masks green or their object's color, 75/255 opaque.

        Returns ``(rgba, enabled, overlap, outlines)``. Given ``project`` and
        ``fi`` (the playback buffer's snapshot, on its worker thread) it reads
        only those and ignores any edit in progress.
        """
        live=project is None
        # Pass the caller's arguments on: with None, overlay_layers also draws
        # the move or brush stroke in progress.
        enabled, excluded, overlap, outlines = self.overlay_layers(hw, project, fi, shape)
        project=self.project if live else project
        fi=self.fi if live else fi
        mh, mw = enabled.shape
        rgba = np.zeros((mh, mw, 4), np.uint8)
        rgba[excluded & ~enabled] = (255, 106, 106, 75)
        rgba[enabled] = (57, 224, 123, 75)
        if any(r.get("object_track") for r in project["regions"]):
            from kukkiri.mask_objects import frame_detections
            move_drag, stroke = (self.move_drag, self.stroke) if live else (None, None)
            editing_id=(move_drag["region_id"] if move_drag is not None else
                        stroke["region_id"] if stroke is not None else None)
            editing=next((r for r in project["regions"] if r["id"]==editing_id),None)
            editing_object=editing.get("object_id") if editing is not None else None
            parts=([r for r in project["regions"] if r["id"]!=editing_id and
                    (editing_object is None or r.get("object_id")!=editing_object)]
                   if editing_id is not None else None)
            # Object colors tint only enabled coverage; excluded pixels stay red.
            for _,det,obj in frame_detections(project,fi,(mh,mw),parts):
                if obj is not None:
                    rgba[det.mask & enabled,:3]=obj.get("object_color",[80,170,255])
            if move_drag is not None and move_drag["object_color"] is not None:
                rgba[self._move_preview((mh,mw)) & enabled,:3]=move_drag["object_color"]
            if stroke is not None and stroke.get("object_color") is not None:
                rgba[self._stroke_preview((mh,mw)) & enabled,:3]=stroke["object_color"]
        return rgba, enabled, overlap, outlines

    @staticmethod
    def cropped_layer(layers):
        """``coverage_layer`` output kept small for the playback buffer: only the
        part with coverage, with its offset and the full overlay size."""
        rgba, _, overlap, outlines = layers
        alpha = rgba[..., 3]
        rows = np.flatnonzero(alpha.any(1))
        if not rows.size:
            return None, (0, 0), rgba.shape[:2], overlap, outlines
        cols = np.flatnonzero(alpha.any(0))
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        return np.ascontiguousarray(rgba[y0:y1, x0:x1]), (int(x0), int(y0)), rgba.shape[:2], overlap, outlines

    def overlay_layers(self, hw, project=None, fi=None, shape=None):
        """One green coverage layer: overlapping masks never imply extra strength."""
        live=project is None
        project=self.project if live else project
        stroke, move_drag = (self.stroke, self.move_drag) if live else (None, None)
        ph,pw=shape or self._overlay_shape(hw)
        enabled, excluded = np.zeros((ph, pw), bool), np.zeros((ph, pw), bool)
        overlap, outlines = False, []
        for region in project["regions"]:
            if not self.overlays or (stroke is not None and region["id"] == stroke["region_id"]):
                continue
            d = self._display_detection(region,hw,project=project,fi=fi)
            if d is None:
                continue
            if move_drag is not None and region["id"]==move_drag["region_id"]:
                mask=self._move_preview((ph,pw))
                dx,dy=self.move_drag["offset"]
                gh,gw=self.move_drag["base"].shape
                x0,y0,x1,y1=self.move_drag["bounds"]
                if "target" in self.move_drag:
                    x0,y0,x1,y1=self.move_drag["target"]
                    dx=dy=0
                d=replace(d,box=(round((x0+dx)*hw[1]/gw),round((y0+dy)*hw[0]/gh),
                                 round((x1+dx)*hw[1]/gw),round((y1+dy)*hw[0]/gh)))
            else:
                mask = cv2.resize(np.ascontiguousarray(d.mask,dtype=bool).view(np.uint8), (pw, ph),
                                  interpolation=cv2.INTER_NEAREST).view(bool)
            if region["enabled"]:
                overlap = overlap or bool(np.logical_and(enabled, mask).any())
                enabled |= mask
            else:
                excluded |= mask
            outlines.append((region, d))
        if stroke is not None:
            s = stroke
            mask=self._stroke_preview((ph,pw))
            if s["enabled"]:
                overlap = overlap or bool(np.logical_and(enabled, mask).any())
                enabled |= mask
            else:
                excluded |= mask
        return enabled, excluded, overlap, outlines

    def _stroke_preview(self,shape):
        s=self.stroke
        mask=((s["visible_base"]|s["patch_add"].astype(bool))&~s["patch_erase"].astype(bool)).astype(np.uint8)
        return cv2.resize(mask,shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)

    def _locked_brush_region(self):
        """A selected named object remains the target in both brush modes."""
        regions=self.project["regions"] if self.project is not None else []
        if self.locked_region_id is not None:
            selected=next((r for r in regions if r["id"]==self.locked_region_id),None)
            explicit=True
        else:
            selected=next((r for r in regions if r["id"]==self.region_id),None)
            explicit=bool(selected and selected.get("object_track"))
        if not explicit: return None,False
        if selected is not None and selected.get("object_track"):
            from kukkiri.mask_motion import object_parts
            parts=object_parts([r for r in regions if r.get("object_id")==selected["object_id"]],self.fi)
            if not any(r["id"]==selected["id"] for r in parts) or not selected["start"]<=self.fi<=selected["end"]:
                selected=min(parts,key=lambda r:0 if r["start"]<=self.fi<=r["end"] else
                             min(abs(self.fi-r["start"]),abs(self.fi-r["end"])),default=selected)
        return selected,True

    def brush_preview(self,point=None,erasing=None):
        """Describe the exact current stroke/hover owner without editing masks."""
        erasing=(self.stroke["erasing"] if self.stroke is not None else self.mode=="erase"
                 or bool(QApplication.keyboardModifiers()&Qt.KeyboardModifier.AltModifier)) if erasing is None else bool(erasing)
        if self.stroke is not None:
            region=next((r for r in self.project["regions"] if r["id"]==self.stroke["region_id"]),None)
            locked=self.stroke.get("owner_locked",False)
        else:
            region,locked=self._locked_brush_region()
            if not locked and self.frame is not None:
                if point is None and self.cursor is not None: point=self._normal(self.cursor)
                if point is not None: region=self._brush_region(point,erasing)
                elif not erasing: region=next((r for r in self.project["regions"] if r["id"]==self.region_id),None)
        available=region is not None or (not erasing and not locked)
        color=(region.get("object_color",[80,170,255]) if region is not None and region.get("object_track") else
               [57,224,123] if available and (region is None or region["enabled"]) else
               [255,106,106] if region is not None else [150,150,150])
        name=(region.get("object_name") if region is not None and region.get("object_track") else
              "R"+str(next(i for i,r in enumerate(self.project["regions"],1) if r is region)) if region is not None else
              tr("No brush target") if not available else tr("New region"))
        layer=None
        if region is not None and region.get('object_track'):
            from kukkiri.mask_objects import layer_ranks
            layer=layer_ranks(self.project).get(region['object_id'])
        return {"region_id":region["id"] if region is not None else None,
                "object_id":region.get("object_id") if region is not None else None,
                "name":name,"color":tuple(color),"erasing":erasing,"locked":locked,
                "available":available,"enabled":region["enabled"] if region is not None else True,'layer':layer}

    def _notify_brush_owner(self,info):
        if info!=self._brush_owner_hint:
            self._brush_owner_hint=dict(info)
            self.brush_owner_changed.emit(dict(info))

    @staticmethod
    def _shift_mask(mask,dx,dy,shape=None):
        h,w=mask.shape if shape is None else shape
        source=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
        return cv2.warpAffine(source,np.float32([[1,0,dx],[0,1,dy]]),(w,h),
                              flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool)

    def _move_preview(self,shape):
        move=self.move_drag
        h,w=move["base"].shape
        if "target" in move:
            x0,y0,x1,y1=move["bounds"]; a,b,c,d=move["target"]
            template=move["base"][y0:y1,x0:x1].astype(np.uint8)
            out=np.zeros(shape,bool)
            lx,ly=min(shape[1]-1,round(a*shape[1]/w)),min(shape[0]-1,round(b*shape[0]/h))
            rx,ry=min(shape[1],max(lx+1,round(c*shape[1]/w))),min(shape[0],max(ly+1,round(d*shape[0]/h)))
            out[ly:ry,lx:rx]=cv2.resize(template,(rx-lx,ry-ly),interpolation=cv2.INTER_NEAREST).astype(bool)
            return out
        dx,dy=move["offset"]
        return self._shift_mask(move["preview"],dx*shape[1]/w,dy*shape[0]/h,shape)

    def _begin_move(self,point,corner=None):
        region=next((r for r in self.project["regions"] if r["id"]==self.region_id),None)
        d=self._display_detection(region,self.frame.shape[:2]) if region is not None else None
        h,w=self.frame.shape[:2]
        if d is None or (corner is None and not (d.box[0]<=point[0]*w<d.box[2] and d.box[1]<=point[1]*h<d.box[3])):
            return False
        gh,gw=masks.brush_shape((h,w))
        base=cv2.resize(d.mask.astype(np.uint8),(gw,gh),interpolation=cv2.INTER_NEAREST).astype(bool)
        bounds=masks.mask_bounds(base)
        if bounds is None: return False
        erase=(np.zeros_like(base) if d.erase_mask is None else
               cv2.resize(d.erase_mask.astype(np.uint8),(gw,gh),interpolation=cv2.INTER_NEAREST).astype(bool))
        ph,pw=self._overlay_shape(self.frame.shape[:2])
        self.move_drag={"region_id":region["id"],"frame":self.fi,"start":point,"offset":(0,0),
                        "base":base,"erase":erase,"bounds":bounds,
                        "correction":masks.carry_correction(region,self.fi,(h,w)),
                        "preview":cv2.resize(base.astype(np.uint8),(pw,ph),interpolation=cv2.INTER_NEAREST),
                        "object_color":region.get("object_color",[80,170,255]) if region.get("object_track") and region["enabled"] else None}
        if corner is not None:
            self.move_drag.update(corner=corner,target=bounds)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        return True

    def _move_to(self,point):
        move=self.move_drag
        if move is None: return
        h,w=move["base"].shape
        x0,y0,x1,y1=move["bounds"]
        if "corner" in move:
            opposite=((x1,y1),(x0,y1),(x0,y0),(x1,y0))[move["corner"]]
            x,y=max(0,min(w,round(point[0]*w))),max(0,min(h,round(point[1]*h)))
            a,b=min(x,opposite[0]),min(y,opposite[1])
            c,d=max(x,opposite[0]),max(y,opposite[1])
            if c>a and d>b: move["target"]=(a,b,c,d)
            self.update()
            return
        dx=round((point[0]-move["start"][0])*w)
        dy=round((point[1]-move["start"][1])*h)
        move["offset"]=(max(-x0,min(w-x1,dx)),max(-y0,min(h-y1,dy)))
        self.update()

    def cancel_move(self):
        self.move_drag=None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode=="move" else Qt.CursorShape.ArrowCursor)
        self.update()

    def finish_move(self):
        move=self.move_drag
        if move is None: return
        self.cancel_move()
        if "target" in move:
            if move["target"]==move["bounds"]: return
            x0,y0,x1,y1=move["bounds"]; a,b,c,d=move["target"]
            add=np.zeros_like(move["base"])
            add[b:d,a:c]=cv2.resize(move["base"][y0:y1,x0:x1].astype(np.uint8),(c-a,d-b),interpolation=cv2.INTER_NEAREST).astype(bool)
            erase=~add
            sx,sy=(c-a)/(x1-x0),(d-b)/(y1-y0)
            matrix=np.float32([[sx,0,a-sx*x0+(sx-1)/2],[0,sy,b-sy*y0+(sy-1)/2]])
            correction=tuple(cv2.warpAffine(layer.astype(np.uint8),matrix,add.shape[::-1],flags=cv2.INTER_NEAREST,
                                            borderMode=cv2.BORDER_CONSTANT).astype(bool) for layer in move["correction"])
            self.moved.emit({"region_id":move["region_id"],"frame":move["frame"],"add":add,"erase":erase,"correction":correction})
            return
        dx,dy=move["offset"]
        if not (dx or dy): return
        add=self._shift_mask(move["base"],dx,dy)
        erase=self._shift_mask(move["erase"],dx,dy)|(move["base"]&~add)
        correction=tuple(self._shift_mask(layer,dx,dy) for layer in move["correction"])
        self.moved.emit({"region_id":move["region_id"],"frame":move["frame"],"add":add,"erase":erase,"correction":correction})

    def _brush_region(self, point, erasing, start=None):
        locked,explicit=self._locked_brush_region()
        if explicit: return locked
        selected = next((r for r in self.project["regions"] if r["id"] == self.region_id), None)
        if selected is not None and not erasing:
            return selected  # Painting can extend the selected component.
        # Selection can outlive a detector track when stepping forward. Erasing
        # must hit current coverage, not write exclusions to an unrelated track.
        candidates = ([selected] if selected is not None else [])
        candidates += [r for enabled in (True, False) for r in reversed(self.project["regions"])
                       if r is not selected and r["enabled"] == enabled]
        hits = []
        for region in candidates:
            d = self._display_detection(region,self.frame.shape[:2])
            if d is None:
                continue
            mh, mw = d.mask.shape
            if d.mask[min(mh - 1, int(point[1] * mh)), min(mw - 1, int(point[0] * mw))]:
                return region
            hits.append((region, d.mask))
        if not erasing:
            return None
        # Test the swept circular brush too, including drags that begin outside
        # coverage. Convert grid cells to source pixels so rectangular videos
        # and low-resolution detector masks use the same brush diameter.
        h, w = self.frame.shape[:2]
        a, b = np.asarray(start if start is not None else point) * (w, h), np.asarray(point) * (w, h)
        radius = self.brush_size / 2
        for region, mask in hits:
            mh, mw = mask.shape
            lo = np.maximum(0, np.floor((np.minimum(a, b) - radius) * (mw / w, mh / h)).astype(int))
            hi = np.minimum((mw, mh), np.ceil((np.maximum(a, b) + radius) * (mw / w, mh / h)).astype(int) + 1)
            yy, xx = np.nonzero(mask[lo[1]:hi[1], lo[0]:hi[0]])
            if not len(xx):
                continue
            points = np.column_stack(((xx + lo[0]) * w / mw, (yy + lo[1]) * h / mh))
            direction = b - a
            t = np.clip((points - a) @ direction / max(float(direction @ direction), 1e-8), 0, 1)
            if (np.linalg.norm(points - a - t[:, None] * direction, axis=1) <= radius).any():
                return region
        return None

    def _init_brush(self, region, point, erasing):
        add, erase = masks.brush_layers(region, self.fi, self.frame.shape[:2])
        visible=self._display_detection(region,self.frame.shape[:2]) if region else None
        visible_base=(np.zeros_like(add,dtype=bool) if visible is None else
                      cv2.resize(visible.mask.astype(np.uint8),add.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool))
        visible_erase=(np.zeros_like(add,dtype=bool) if visible is None or visible.erase_mask is None else
                       cv2.resize(visible.erase_mask.astype(np.uint8),add.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool))
        correction=masks.carry_correction(region,self.fi,self.frame.shape[:2]) if region else (np.zeros_like(add),np.zeros_like(add))
        if region is not None and region.get("motion_keys"):
            add[:]=0; erase[:]=0
        d = masks.region_at(region, self.fi, self.frame.shape[:2], apply_brush=False) if region else None
        base = np.zeros_like(add) if d is None else cv2.resize(d.mask.astype(np.uint8),
                   (add.shape[1], add.shape[0]), interpolation=cv2.INTER_NEAREST)
        self.stroke = {"region_id": region["id"] if region else None, "frame": self.fi,
                       "base": base, "add": add, "erase": erase, "last": point, "erasing": erasing,
                       "visible_base":visible_base,"visible_erase":visible_erase,"correction":correction,
                       "patch_add":np.zeros_like(add),"patch_erase":np.zeros_like(add),
                       "enabled": region["enabled"] if region else True,
                       "owner_locked":self._locked_brush_region()[1],
                       "object_color":region.get("object_color",[80,170,255]) if region and region.get("object_track") else None}
        if region is not None and region["id"] != self.region_id:
            self.selected.emit(region["id"])

    def _begin_brush(self, point, erasing):
        region=self._brush_region(point,erasing)
        if region is None and self._locked_brush_region()[1]: return
        self._init_brush(region, point, erasing)
        self._brush_to(point)

    def _brush_to(self, point):
        stroke = self.stroke
        if stroke is not None:
            if stroke["erasing"] and stroke["region_id"] is None:
                region = self._brush_region(point, True, start=stroke["last"])
                if region is None:
                    stroke["last"] = point
                    self.update()
                    return
                self._init_brush(region, stroke["last"], True)
                stroke = self.stroke
            masks.brush_line(stroke["add"], stroke["erase"], stroke["last"], point,
                             self.brush_size, self.frame.shape[:2], stroke["erasing"])
            masks.brush_line(stroke["patch_add"],stroke["patch_erase"],stroke["last"],point,
                             self.brush_size,self.frame.shape[:2],stroke["erasing"])
            stroke["last"] = point
            self.update()

    def finish_stroke(self):
        self.finish_move()
        stroke, self.stroke = self.stroke, None
        if stroke is not None and (not stroke["erasing"] or stroke["region_id"] is not None):
            if stroke["erasing"] and stroke.get("owner_locked"):
                desired=(stroke["visible_base"]|stroke["patch_add"].astype(bool))&~stroke["patch_erase"].astype(bool)
                if np.array_equal(desired,stroke["visible_base"]):
                    self.update(); return
            self.painted.emit(stroke)
            self.update()

    def mousePressEvent(self, event):
        if self.pan_drag is not None:
            event.accept(); return
        pan_button=event.button()==Qt.MouseButton.MiddleButton or (
            event.button()==Qt.MouseButton.RightButton and not event.modifiers()&Qt.KeyboardModifier.AltModifier)
        if self.frame is not None and pan_button:
            self.interaction.emit(); self.setFocus(Qt.FocusReason.MouseFocusReason)
            if self.pan_drag is None and self.stroke is None and self.move_drag is None and self.anchor is None and self.drag is None:
                self.pan_drag={"start":event.position(),"center":QPointF(self.view_center),
                               "button":event.button(),"dragged":event.button()==Qt.MouseButton.MiddleButton}
                if self.pan_drag["dragged"]: self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept(); return
        if self.frame is None or not self.image_rect.contains(event.position()):
            return
        if self.read_only: event.accept(); return
        self.interaction.emit()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        point = self._normal(event.position())
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            hit = self._selection_hit(point)
            if hit is not None:
                self.toggled_selection.emit(hit)
            return  # Ctrl-click selects in every tool; it never paints or drags vertices.
        if self.mode in ("paint", "erase"):
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                self._begin_brush(point, self.mode == "erase" or event.button() == Qt.MouseButton.RightButton)
            return
        if self.mode == "polygon":
            if event.button() == Qt.MouseButton.RightButton:
                if len(self.draft) >= 3:
                    self.edited.emit(self.draft)
                self.draft = []
            else:
                self.draft.append(point)
            self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.mode == "rectangle":
            self.anchor, self.draft = point, []
            return
        if self.mode in ("edit","transform"):
            for i, vertex in enumerate(self.points):
                delta = self._screen(vertex) - event.position()
                if abs(delta.x()) < 10 and abs(delta.y()) < 10:
                    region=next((r for r in self.project["regions"] if r["id"]==self.region_id),None)
                    if self.mode=="transform" or (region and region.get("motion_keys")):
                        self._begin_move(point,corner=i)
                        return
                    self.drag = i
                    return
        if self._begin_move(point): return
        h, w = self.frame.shape[:2]
        for r in reversed(self.project["regions"]):
            d = self._display_detection(r,(h,w))
            if d and d.box[0] <= point[0] * w < d.box[2] and d.box[1] <= point[1] * h < d.box[3]:
                self.selected.emit(r["id"])
                self._begin_move(point)
                break
        else:
            self.cleared.emit()

    def _selection_hit(self, point):
        """Prefer a box edge when several region bounds overlap."""
        h,w = self.frame.shape[:2]
        x,y = point[0]*w, point[1]*h
        hits=[]
        scale=max(1e-6,self.image_rect.width()/w)
        for region in reversed(self.project["regions"]):
            d=self._display_detection(region,(h,w))
            if d is None:
                continue
            x0,y0,x1,y1=d.box
            border=min(abs(x-x0),abs(x-x1),abs(y-y0),abs(y-y1))*scale
            margin=8/scale
            if x0-margin <= x <= x1+margin and y0-margin <= y <= y1+margin:
                hits.append((border,region["id"]))
        edges=[hit for hit in hits if hit[0] <= 8]
        if edges:
            closest=min(hit[0] for hit in edges)
            tied=[hit for hit in edges if hit[0]<=closest+1]
            return next((rid for _,rid in tied if rid not in self.selected_ids),tied[0][1])
        return hits[0][1] if hits else None

    def _pan_to(self, position):
        pan=self.pan_drag; delta=position-pan["start"]
        if not pan["dragged"]:
            if delta.manhattanLength()<QApplication.startDragDistance(): return
            pan["dragged"]=True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        center=pan["center"]
        self.view_center=QPointF(center.x()-delta.x()/self.image_rect.width(),center.y()-delta.y()/self.image_rect.height())
        self._update_view(); self.update()

    def _right_click(self, position, global_position):
        if self.read_only: return
        if not self.image_rect.contains(position): return
        if self.mode=="polygon" and self.draft:
            if len(self.draft)>=3: self.edited.emit(self.draft)
            self.draft=[]; self.update()
            return
        point=self._normal(position)
        current=next((r for r in self.project["regions"] if r["id"]==self.region_id),None)
        det=self._display_detection(current,self.frame.shape[:2]) if current is not None else None
        h,w=self.frame.shape[:2]
        inside=det is not None and det.box[0]<=point[0]*w<=det.box[2] and det.box[1]<=point[1]*h<=det.box[3]
        if not inside:
            hit=self._selection_hit(point)
            if hit is not None: self.selected.emit(hit)
        self.context_requested.emit(global_position)

    def mouseMoveEvent(self, event):
        if self.pan_drag is not None:
            self._pan_to(event.position()); event.accept(); return
        self.cursor = event.position() if self.image_rect.contains(event.position()) else None
        point = self._normal(event.position())
        if self.move_drag is not None:
            self._move_to(point)
        elif self.stroke is not None:
            self._brush_to(point)
        elif self.anchor is not None:
            a, b = self.anchor, point
            self.draft = [[min(a[0], b[0]), min(a[1], b[1])], [max(a[0], b[0]), min(a[1], b[1])],
                          [max(a[0], b[0]), max(a[1], b[1])], [min(a[0], b[0]), max(a[1], b[1])]]
        elif self.drag is not None:
            self.points[self.drag] = point
        self.update()

    def mouseReleaseEvent(self, event):
        if self.pan_drag is not None:
            if event.button()==self.pan_drag["button"]:
                self._pan_to(event.position())
                pan,self.pan_drag=self.pan_drag,None
                self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode=="move" else Qt.CursorShape.ArrowCursor)
                self.cursor=event.position() if self.image_rect.contains(event.position()) else None
                self.update()
                if event.button()==Qt.MouseButton.RightButton and not pan["dragged"]:
                    self._right_click(pan["start"],event.globalPosition().toPoint())
            event.accept(); return
        if event.button()==Qt.MouseButton.MiddleButton:
            self.pan_drag=None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode=="move" else Qt.CursorShape.ArrowCursor)
            event.accept(); return
        if self.move_drag is not None:
            self._move_to(self._normal(event.position()))
            self.finish_move()
        elif self.stroke is not None:
            self._brush_to(self._normal(event.position()))
            self.finish_stroke()
        elif self.anchor is not None:
            if len(self.draft) == 4 and np.ptp(np.asarray(self.draft)[:, 0]) > .002 and np.ptp(np.asarray(self.draft)[:, 1]) > .002:
                self.edited.emit(copy.deepcopy(self.draft))
            self.anchor, self.draft = None, []
        elif self.drag is not None:
            self.edited.emit(copy.deepcopy(self.points))
            self.drag = None
        self.update()

    def leaveEvent(self, event):
        self.cursor = None
        self.update()
        super().leaveEvent(event)


class ContinuityBar(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(24)
        self.profile, self.frame = None, 0
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor("#40454b"))
        data=self.profile
        if not data:
            return
        first,stop=data["first"],data["stop"]
        def x(frame): return (frame-first)*self.width()/max(1,stop-first)
        for a,b in data["runs"]:
            p.fillRect(QRectF(x(a),3,max(1,x(b+1)-x(a)),18),QColor("#38b875" if data["enabled"] else "#ae6262"))
            p.fillRect(QRectF(x(a),0,3,24),QColor("#ffc857"))
        for frame in data.get("history_breaks",[]):
            p.fillRect(QRectF(x(frame),0,3,24),QColor("#be78f5"))
        for cut in data["cuts"]:
            p.fillRect(QRectF(x(cut),0,2,24),QColor("#ff6060"))
        p.setPen(QPen(QColor("#62c5ff"),2,Qt.PenStyle.DashLine))
        for a,b in data.get("memory_links",[]):
            p.drawLine(QPointF(x(a+1),12),QPointF(x(b),12))
        p.setPen(QPen(QColor("white"),2))
        p.drawLine(QPointF(x(self.frame+.5),0),QPointF(x(self.frame+.5),24))

    def mousePressEvent(self,event):
        if self.profile and event.button()==Qt.MouseButton.LeftButton:
            a,b=self.profile["first"],self.profile["stop"]
            self.seek.emit(min(b-1,max(a,a+int(event.position().x()*(b-a)/max(1,self.width())))))


class ContinuityWorker(QThread):
    def __init__(self, project, region, first, stop, cache, revision, parent):
        super().__init__(parent)
        self.args = project, region, first, stop
        self.cache, self.revision = cache, revision
        self.result = self.error = None

    def run(self):
        from kukkiri.mask_continuity import profile
        try:
            self.result, self.cache = profile(*self.args,cache=self.cache,cancelled=self.isInterruptionRequested)
        except Exception as e:
            self.error=str(e)


class PropagationWorker(QThread):
    progress = Signal(int, int)

    def __init__(self, src, project, region_id, first, stop, anchor_frame, parent=None):
        super().__init__(parent)
        self.args = src, project, region_id, first, stop
        self.anchor_frame = anchor_frame
        self.result = self.error = None

    def run(self):
        from kukkiri.mask_propagation import propagate
        def update(done, total):
            self.progress.emit(done, total)
            return not self.isInterruptionRequested()
        try:
            self.result = propagate(*self.args, anchor_frame=self.anchor_frame, progress=update)
        except Exception as e:
            self.error = str(e)


TOOL_KEYS={Qt.Key.Key_V:"edit",Qt.Key.Key_T:"transform",Qt.Key.Key_R:"rectangle",
           Qt.Key.Key_P:"polygon",Qt.Key.Key_B:"paint",Qt.Key.Key_E:"erase"}
TOOL_LETTERS={"edit":"V","transform":"T","rectangle":"R","polygon":"P","paint":"B","erase":"E"}


class MaskReviewDialog(QDialog):
    def __init__(self, parent, src, *, project_path=None, weights=None, model="kiyo-v4", sensitivity="normal", gap=6,
                 gpu=0, can_detect=True, start_s=0., duration_s=None, threshold=None, temporal_smoothing=None,
                 detector_backend=None,detector_weights=None,mask_padding=0,processing_max_pixels=None,
                 render_options=None,read_src=None,video_settings=False):
        super().__init__(parent)
        # video_settings: True (or a dict) when this video keeps its own
        # detection choices in a project; the editor then never writes them
        # to the shared defaults and the caller reads chosen_settings().
        self.own_settings=video_settings is not False
        from kukkiri.ui_controls import install_wheel_guard
        install_wheel_guard(QApplication.instance())
        self.setWindowTitle(tr("Review and edit masks"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint,True)
        self.resize(1150, 730)
        self.src = Path(src)
        # Frames are read from ``read_src`` (a repaired working copy of a
        # damaged video, else the video itself); names stay on the original.
        self.read_src = Path(read_src) if read_src else self.src
        self.project_path = Path(project_path) if project_path else kproject.default_mask_path(self.src)
        # A failed load must never turn into an empty project that Save can
        # overwrite. Report the failure to the caller and keep the file intact.
        def load_project():
            # Mask payloads checked on load (by content); saving re-checks only new ones.
            self.checked_masks={}; file_info={}
            project=(masks.load(self.project_path,self.read_src,_checked_masks=self.checked_masks,_file=file_info) if self.project_path.exists()
                     else masks.inspect_source(self.read_src))
            if "original_masks" not in project: project["original_masks"]=masks.original_snapshot(project)
            self.legacy_file=masks.is_legacy_file(file_info)
            return project
        self.project=run_project_io(parent,load_project,"Loading mask project…")
        self.start_s, self.duration_s = start_s, duration_s
        self.first_frame, self.stop_frame = masks.frame_range(self.project, start_s, duration_s)
        from kukkiri.frame_cache import FrameCache
        self.frames = FrameCache(self.read_src, self.first_frame, self.stop_frame)
        self.weights, self.model, self.sensitivity, self.gap, self.gpu = weights, model, sensitivity, gap, gpu
        self.fi, self.current_id, self.frame, self.dirty = 0, None, None, False
        self.undo_stack, self.redo_stack = [], []
        # Bumped before every recorded edit and undo/redo; prepared playback
        # layers belong to one revision.
        self.edit_revision = 0
        self.playback_buffer = None
        self.last_edit = None
        self.navigation_source = None  # Region/frame reference, not a cached video frame.
        self.worker = self.scan_temp = None
        self.warm_worker=None; self.scan_warm=False; self.warm_buffer=''; self.warm_pending=None
        self.detector_state='released'
        self.restoration_worker=None; self.resident_ready=False; self.resident_buffer=''; self.resident_pending=None
        self.resident_state='released'; self.memory_busy=False; self.render_warm=False
        self.render_worker=self.render_temp=None
        self.render_options=render_options
        self.render_stopping=False
        self.render_warnings=[]; self.render_output_tail=''
        # A/B marks bound the period to render (None: the review period start / end).
        self.mark_a=self.mark_b=None; self.render_range=None; self.render_samples=[]
        self.close_after_render=None
        self.cache_timeline_worker=None; self.cache_timeline_revision=0; self.cache_bounds_memo={}
        self.small_object_report=None; self.small_object_error=None
        self.cache_timeline_timer=QTimer(self); self.cache_timeline_timer.setSingleShot(True)
        self.cache_timeline_timer.timeout.connect(self._launch_cache_timeline)
        self.export_temporal_smoothing=temporal_smoothing
        self.preview_runs=[]; self.preview_pixels=None; self.preview_source_frame=None
        self.preview_project_digest=None; self.preview_loaded_key=None
        self.anchor_recovery_preview=None
        self.preview_timer=QTimer(self); self.preview_timer.setInterval(750)
        self.preview_timer.timeout.connect(self._poll_render)
        self.render_follow_timer=QTimer(self)
        self.render_follow_timer.setInterval(max(1,round(1000/self.project['fps'])))
        self.render_follow_timer.timeout.connect(self._advance_render_preview)
        self.propagation_worker = self.propagation_progress = None
        self.continuity_worker = None
        self.continuity_revision, self.continuity_closed = 0, False
        self.continuity_profile, self.continuity_cache_id, self.continuity_cache = None, None, {}
        self.continuity_timer=QTimer(self)
        self.continuity_timer.setSingleShot(True)
        self.continuity_timer.setInterval(100)
        self.continuity_timer.timeout.connect(self._launch_continuity)
        self.scan_log = self.scan_log_path = None
        self.canvas = MaskCanvas()
        from kukkiri.remaster import _output_size
        self.canvas.processing_hw=(_output_size(self.project["height"],self.project["width"],processing_max_pixels)
                                   or (self.project["height"],self.project["width"]))
        self.canvas.mask_padding=mask_padding
        self.canvas.edited.connect(self._edited)
        self.canvas.painted.connect(self._painted)
        self.canvas.moved.connect(self._moved)
        self.canvas.context_requested.connect(self._region_menu)
        self.canvas.selected.connect(self._select_id)
        self.canvas.toggled_selection.connect(self._toggle_region_selection)
        self.canvas.cleared.connect(self._deselect)
        from kukkiri.cache_timeline import CacheSlider
        self.timeline = CacheSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(self.first_frame, self.stop_frame - 1)
        self.timeline.valueChanged.connect(self._seek)
        self.frame_box = QSpinBox()
        self.frame_box.setRange(self.first_frame, self.stop_frame - 1)
        self.frame_box.valueChanged.connect(self.timeline.setValue)
        self.position = QLabel()
        self.position.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.play = QPushButton(tr("Play / pause"))
        self.timer = QTimer(self)
        # Coarse timers snap to the ~16 ms system tick on Windows (33 ms
        # became ~47 ms: 30 fps video played at about 21 fps). Frames follow a
        # wall clock instead, so speed and timing never drift.
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.play_speed, self.play_origin = 1., None
        self.speed = QComboBox()
        for speed in (.5, 1., 2., 4.):
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip(tr("Playback speed. Faster than the screen can show, frames are skipped to keep time; masks always match the frame shown."))
        self.speed.setAccessibleName(tr("Playback speed"))
        self.speed.currentIndexChanged.connect(self._speed_changed)
        self._set_play_interval()
        self.timer.timeout.connect(self._next_frame)
        self.canvas.interaction.connect(self.timer.stop)
        self.play.clicked.connect(self._toggle_play)
        prev, nxt = QPushButton("◀"), QPushButton("▶")
        prev.clicked.connect(lambda: self._step_frame(-1))
        nxt.clicked.connect(lambda: self._step_frame(1))
        prev.setToolTip(tr("Previous frame: Left or A"))
        nxt.setToolTip(tr("Next frame: Right or D"))
        self.overlay = QCheckBox(tr("Show masks"))
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(lambda on: (setattr(self.canvas, "overlays", on), self.canvas.update()))
        self.preview_view=QComboBox()
        self.preview_view.addItem(tr('Source'),'source')
        self.preview_view.addItem(tr('Last rendered result'),'rendered')
        self.preview_view.currentIndexChanged.connect(self._update_rendered_view)
        self.preview_view.setToolTip(tr('Switch source / final rendered pixels. Masks remain editable in source coordinates. Older render snapshots are labelled; AI clip cache entries alone are not final previews.'))
        self.tool = QComboBox()
        # Keys follow image-editor conventions (Photoshop, Figma) so they carry over:
        # V select/move, T transform, R rectangle, P pen/polygon, B brush, E eraser.
        for text, value in (("Select and move (V)", "edit"), ("Move / resize mask (T)", "transform"), ("Draw rectangle (R)", "rectangle"),
                            ("Draw polygon (P) · right-click to finish", "polygon"), ("Paint mask (B)", "paint"),
                            ("Erase mask (E)", "erase")):
            self.tool.addItem(tr(text), value)
        self.tool.currentIndexChanged.connect(self._tool_changed)
        self.tool.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tool.setMinimumContentsLength(12)
        self.tool.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        self.tool.setToolTip(tr("S edits vertices; M moves the whole mask; T resizes with corner handles. K starts position/size animation. Animated edits add a key; otherwise only this frame changes. Esc cancels a drag."))
        self.brush_size = QSpinBox()
        self.brush_size.setRange(1, 512)
        self.brush_size.setSingleStep(5)
        self.brush_size.setValue(self.canvas.brush_size)
        self.brush_size.setSuffix(" px")
        self.brush_size.setEnabled(False)
        self.brush_size.valueChanged.connect(lambda size: (setattr(self.canvas, "brush_size", size), self.canvas.update()))
        self.canvas.brush_size_requested.connect(self.brush_size.setValue)
        self.brush_size.setToolTip(tr("Brush diameter in source pixels. Right-click opens the object menu; Alt+right-click temporarily erases. With animation, painting adds a motion key."))
        self.brush_size.setToolTip(self.brush_size.toolTip() + "\n" + tr("If the selected region does not cover the brush, erasing selects a mask on the current frame. Eraser drags can start outside a mask."))
        _help_on(tr("[ / ]: decrease/increase brush diameter by 5 px."),self.brush_size)
        _help_on(tr("Ctrl+wheel: change brush diameter by 5 px per step. Tab / Shift+Tab on the canvas: next / previous visible object."),self.brush_size,self.tool)
        self.tool_help,self.brush_size_help=self.tool.toolTip(),self.brush_size.toolTip()
        add = QPushButton(tr("Add region"))
        add.clicked.connect(self._new)
        self.undo_button, self.redo_button = QPushButton(tr("Undo")), QPushButton(tr("Redo"))
        self.undo_button.clicked.connect(self._undo)
        self.redo_button.clicked.connect(self._redo)
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.forward_button = QPushButton("F →")
        self.forward_button.setAccessibleName(tr("Carry edit forward (F)"))
        self.forward_button.setToolTip(tr("Carry forward using Carry mode. If already on a later frame, apply here; otherwise advance one frame. Other regions are kept. No motion estimation."))
        self.forward_button.clicked.connect(self._forward_edit)
        self.backward_button = QPushButton("← Shift+F")
        self.backward_button.setAccessibleName(tr("Carry mask backward (Shift+F)"))
        self.backward_button.setToolTip(tr("Carry backward using Carry mode. If already on an earlier frame, apply here; otherwise step back one frame. Other regions are kept. No motion estimation; Undo is available."))
        self.backward_button.clicked.connect(self._backward_mask)
        self.carry_mode=QComboBox()
        for text,value in (("Auto (existing behavior)","auto"),("Correction only","correction"),("Selected mask exactly","exact")):
            self.carry_mode.addItem(tr(text),value)
        carry_settings=getattr(parent,"settings",None)
        if carry_settings is not None:
            self.carry_mode.setCurrentIndex(max(0,self.carry_mode.findData(carry_settings.value("mask_carry_mode","auto"))))
            self.carry_mode.currentIndexChanged.connect(lambda _:carry_settings.setValue("mask_carry_mode",self.carry_mode.currentData()))
        self.carry_mode.setToolTip(tr("Applies to F and Shift+F. Correction only carries drawings/erasures onto the destination mask. Selected mask exactly replaces that region's destination mask. Other regions are kept."))
        self.regions = QListWidget()
        self.regions.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.regions.setMinimumHeight(110)
        self.regions.setMaximumHeight(150)
        self.regions.currentRowChanged.connect(self._selected)
        self.regions.itemChanged.connect(self._enabled)
        self.regions.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.regions.customContextMenuRequested.connect(self._list_menu)
        self.project_group=QGroupBox(tr("Mask project variants"))
        project_layout=QVBoxLayout(self.project_group)
        self.project_choices=QComboBox()
        self.project_choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.project_choices.setMinimumContentsLength(20)
        self.project_choices.activated.connect(self._choose_variant)
        self.save_as_button=QPushButton(tr("Save mask project as…"))
        self.save_as_button.clicked.connect(self._save_as)
        self.project_location=QLabel(); self.project_location.setWordWrap(True)
        for widget in (self.project_choices,self.save_as_button,self.project_location): project_layout.addWidget(widget)
        self._sync_project_choices()
        self.coverage_group=QGroupBox(tr("Export mask coverage"))
        coverage_form=QFormLayout(self.coverage_group)
        self.export_preview=QCheckBox(tr("Preview export coverage (orange)"))
        self.export_preview.setChecked(mask_padding>0)
        self.canvas.preview_export=self.export_preview.isChecked()
        self.export_preview.toggled.connect(lambda on:(setattr(self.canvas,"preview_export",on),self.canvas.update()))
        self.mask_padding=QSpinBox(); self.mask_padding.setRange(0,256); self.mask_padding.setValue(mask_padding)
        self.mask_padding.setSuffix(" px")
        self.mask_padding.valueChanged.connect(self._preview_padding)
        coverage_form.addRow(self.export_preview)
        coverage_form.addRow(tr("Extra mask expansion (pixels)"),self.mask_padding)
        self.small_object_info=QLabel(); self.small_object_info.setWordWrap(True)
        coverage_form.addRow(self.small_object_info)
        _help_on(tr("Orange shows export coverage beyond green masks, including normal feathering and extra expansion. Erased areas stay protected; named or animated masks keep exact outlines. Updates after a brush stroke. Saved detection masks stay unchanged."),
                 self.coverage_group,self.export_preview,self.mask_padding)
        self.zoom_group=QGroupBox(tr('Force enlargement for an object period'))
        zoom_form=QFormLayout(self.zoom_group)
        self.zoom_object=QLabel(); self.zoom_object.setWordWrap(True)
        zoom_form.addRow(self.zoom_object)
        self.zoom_start,self.zoom_end=QSpinBox(),QSpinBox()
        for box,value in ((self.zoom_start,self.first_frame),(self.zoom_end,self.stop_frame-1)):
            box.setRange(0,self.project['frames']-1); box.setValue(value)
        zoom_range=QWidget(); zoom_row=QHBoxLayout(zoom_range); zoom_row.setContentsMargins(0,0,0,0)
        for box in (self.zoom_start,self.zoom_end): zoom_row.addWidget(box)
        zoom_form.addRow(tr('Source frames (inclusive)'),zoom_range)
        zoom_here=QWidget(); zoom_here_row=QHBoxLayout(zoom_here); zoom_here_row.setContentsMargins(0,0,0,0)
        self.zoom_set_start=QPushButton(tr('Set start to current frame'))
        self.zoom_set_end=QPushButton(tr('Set end to current frame'))
        self.zoom_set_start.clicked.connect(lambda:self.zoom_start.setValue(self.fi))
        self.zoom_set_end.clicked.connect(lambda:self.zoom_end.setValue(self.fi))
        for button in (self.zoom_set_start,self.zoom_set_end): zoom_here_row.addWidget(button)
        zoom_form.addRow(zoom_here)
        self.zoom_factor=QComboBox()
        for factor in (2,3,4): self.zoom_factor.addItem(f'×{factor}',float(factor))
        zoom_form.addRow(tr('Requested extra enlargement'),self.zoom_factor)
        self.zoom_apply=QPushButton(tr('Apply to selected object'))
        self.zoom_apply.clicked.connect(self._apply_object_zoom)
        zoom_form.addRow(self.zoom_apply)
        self.zoom_ranges=QListWidget(); self.zoom_ranges.setMaximumHeight(85)
        self.zoom_ranges.currentItemChanged.connect(lambda item,previous:self._choose_object_zoom(item))
        zoom_form.addRow(self.zoom_ranges)
        self.zoom_remove=QPushButton(tr('Remove selected enlargement period'))
        self.zoom_remove.clicked.connect(self._remove_object_zoom)
        zoom_form.addRow(self.zoom_remove)
        _help_on(tr('Select a named object, set source-frame start/end and apply. This overrides automatic size eligibility, even with automatic enhancement off, and keeps the selected restoration model including LTX. The crop retains the whole object and context, so actual enlargement may be smaller than requested. Changes split AI clips and can invalidate neighboring cached clips. Saved with the mask project.'),self.zoom_group,self.zoom_factor,self.zoom_apply)
        self.start, self.end = QSpinBox(), QSpinBox()
        for box in (self.start, self.end):
            box.setRange(0, self.project["frames"] - 1)
            box.valueChanged.connect(self._range)
        self.keys = QListWidget()
        self.keys.itemDoubleClicked.connect(lambda item: self.timeline.setValue(item.data(Qt.ItemDataRole.UserRole)))
        self.motion_group=QGroupBox(tr("Position / size keyframes"))
        motion_form=QVBoxLayout(self.motion_group)
        self.motion_start=QPushButton(tr("Start key here"))
        self.motion_start.clicked.connect(lambda:self._motion_key(seed_navigation=False))
        self.motion_start.setToolTip(tr("Capture this frame's visible mask as the first key. Then seek to another frame and press K. Existing detections stay unchanged outside the animation span."))
        self.motion_add=QPushButton(tr("Add / update motion key (K)"))
        self.motion_add.clicked.connect(lambda:self._motion_key())
        self.motion_clear=QPushButton(tr("Remove animation; restore original masks"))
        self.motion_clear.clicked.connect(lambda: self._confirm(tr("Remove this animation and restore the original masks? Undo is available.")) and self._clear_motion())
        self.motion_info=QLabel()
        self.motion_info.setWordWrap(True)
        self.motion_key_choices=QComboBox()
        self.motion_key_choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.motion_key_choices.setMinimumContentsLength(12)
        self.motion_key_choices.setPlaceholderText(tr("Choose a motion key"))
        self.motion_key_choices.activated.connect(lambda index:self.timeline.setValue(self.motion_key_choices.itemData(index)))
        self.motion_previous=QPushButton("◀ K")
        self.motion_next=QPushButton("K ▶")
        self.motion_previous.setToolTip(tr("Previous motion key"))
        self.motion_next.setToolTip(tr("Next motion key"))
        self.motion_previous.setAccessibleName(tr("Previous motion key"))
        self.motion_next.setAccessibleName(tr("Next motion key"))
        self.motion_previous.clicked.connect(lambda:self._seek_motion_key(-1))
        self.motion_next.clicked.connect(lambda:self._seek_motion_key(1))
        motion_navigation=QHBoxLayout()
        motion_navigation.addWidget(self.motion_previous)
        motion_navigation.addWidget(self.motion_key_choices,1)
        motion_navigation.addWidget(self.motion_next)
        _help_on(tr("K sets a position/size key. Jump to another frame and press K, then drag inside the mask with V to move it or use T to resize with corner handles. Frames between keys interpolate. Editing an intermediate frame adds a key; Undo is available."),
                 self.motion_group,self.motion_add,self.motion_info)
        for widget in (self.motion_start,self.motion_add,self.motion_clear,self.motion_info): motion_form.addWidget(widget)
        motion_form.addLayout(motion_navigation)
        _help_on(tr("Position, size and silhouette interpolate between neighboring keys. Paint, erase, move or resize on a generated frame to add an intermediate key; both neighboring spans update. Inspect complex shape changes and add more keys where needed."),
                 self.motion_group,self.motion_add,self.motion_info,self.motion_key_choices)
        remove_key, delete = QPushButton(tr("Delete keyframe")), QPushButton(tr("Delete region"))
        self.merge_button = QPushButton(tr("Merge selected regions (this period)"))
        self.merge_button.setToolTip(tr("Ctrl-click or Shift-click enabled regions, then merge their mask shapes into one region for this review period. The enclosing rectangle is not filled."))
        self.merge_button.clicked.connect(self._merge_regions)
        self.merge_selection_label=QLabel()
        self.merge_selection_label.setWordWrap(True)
        self.regions.itemSelectionChanged.connect(self._selection_changed)
        self.object_group=QGroupBox(tr("Moving object identity"))
        object_form=QFormLayout(self.object_group)
        object_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.object_combo=QComboBox()
        self.object_combo.currentIndexChanged.connect(lambda _:self._object_selected(select=True))
        self.object_name=QLineEdit()
        self.object_name.setPlaceholderText(tr("Name, e.g. Object A"))
        self.object_rename=QLineEdit()
        self.object_rename_button=QPushButton(tr("Rename object"))
        self.object_rename_button.clicked.connect(self._rename_object)
        self.object_rename.returnPressed.connect(self._rename_object)
        self.object_new=QPushButton(tr("New object / copy selected masks"))
        self.object_new.clicked.connect(self._new_object)
        self.object_link=QPushButton(tr("Link selected masks to this object"))
        self.object_link.setToolTip(tr("Choose the target object, Ctrl-click its detector tracks in the list, then Link. Selected tracks become one editable object in the review period; their separate rows are removed there. Undo and original detections remain available."))
        self.object_link.clicked.connect(self._link_object)
        self.object_edit=QCheckBox(tr("Paint/draw into this object"))
        self.object_edit.toggled.connect(lambda on:self._object_selected(select=on))
        self.object_redraw=QPushButton(tr("Redraw object mask: this frame"))
        self.object_redraw.setToolTip(tr("For animated masks, use T to resize or paint to edit a key. Remove animation before clearing the whole silhouette."))
        self.object_redraw.clicked.connect(self._redraw_object)
        self.object_gap=QDoubleSpinBox()
        self.object_gap.setRange(0,120)
        self.object_gap.setSuffix(" s")
        self.object_gap.valueChanged.connect(self._object_gap_changed)
        self.object_hide_end=QSpinBox()
        self.object_hide_end.setRange(0,self.project["frames"]-1)
        self.object_hide=QPushButton(tr("Hidden from current frame through end"))
        self.object_hide.clicked.connect(lambda:self._object_visibility(True))
        self.object_show=QPushButton(tr("Visible again: clear hidden interval"))
        self.object_show.clicked.connect(lambda:self._object_visibility(False))
        self.object_front=QPushButton(tr("Bring this object to front"))
        self.object_front.clicked.connect(self._object_to_front)
        self.object_layer=QSpinBox(); self.object_layer.setRange(1,10000)
        self.object_layer.valueChanged.connect(self._object_layer_changed)
        self.object_back=QPushButton(tr('Send this object to back'))
        self.object_back.clicked.connect(lambda:self._object_layer_changed(1))
        self.object_split=QPushButton(tr('Split mask islands into object slots: this frame'))
        self.object_split.clicked.connect(self._split_object_islands)
        self.object_split.setToolTip(tr('Separate disconnected mask pieces into empty existing slots on this frame. Fixed-slot mode never adds extra objects. For touching shapes, select the other slot, brush its silhouette and place it in front. Animated shapes create a motion key; neighboring frames interpolate. Undo is available.'))
        _help_on(tr('Layer 1 is the back; the highest layer is the front. Boxes may overlap. Only overlapping painted pixels are assigned to the front object; other pixels and identities stay separate.'),
                 self.object_layer,self.object_front,self.object_back)
        self.object_history_start=QPushButton(tr("Start fresh restoration here"))
        self.object_history_start.setToolTip(tr("Start new AI and blending history for this object from the current frame. Masks and object identity stay unchanged."))
        self.object_history_start.clicked.connect(lambda:self._set_object_history(True))
        self.object_history_remove=QPushButton(tr("Remove reset here"))
        self.object_history_remove.clicked.connect(lambda:self._set_object_history(False))
        self.object_history_label=QLabel()
        self.object_history_label.setWordWrap(True)
        self.anchor_set=QPushButton(tr('Keep this rendered appearance'))
        self.anchor_set.clicked.connect(self._set_anchor)
        self.anchor_enabled=QCheckBox(tr('Use appearance anchor'))
        self.anchor_enabled.toggled.connect(self._anchor_changed)
        self.anchor_strength=QSpinBox(); self.anchor_strength.setRange(0,100); self.anchor_strength.setSuffix('%')
        self.anchor_strength.setValue(90); self.anchor_strength.valueChanged.connect(self._anchor_changed)
        self.anchor_mode=QComboBox()
        self.anchor_mode.addItem(tr('Recover after occlusion, then fade'),'recovery')
        self.anchor_mode.addItem(tr('Keep fixed appearance'),'fixed')
        self.anchor_mode.currentIndexChanged.connect(self._anchor_changed)
        self.anchor_fade=QDoubleSpinBox(); self.anchor_fade.setRange(.1,10.)
        self.anchor_fade.setDecimals(1); self.anchor_fade.setSingleStep(.1); self.anchor_fade.setSuffix(' s')
        self.anchor_fade.setValue(1.); self.anchor_fade.valueChanged.connect(self._anchor_changed)
        _help_on(tr('Recovery mode helps only newly revealed pixels, then fades to current restoration over this many seconds. Continuously visible pixels keep changing. Keep the full object silhouette under a separate foreground object. The short-term history excludes this anchor; no automatic replacement of the chosen reference. Position/scale alignment cannot follow liquid deformation or rotation perfectly.'),
                 self.anchor_mode,self.anchor_fade,self.anchor_strength)
        self.anchor_remove=QPushButton(tr('Remove appearance anchor'))
        self.anchor_remove.clicked.connect(self._remove_anchor)
        self.anchor_align=QCheckBox(tr('Show anchor alignment'))
        self.anchor_align.toggled.connect(self._update_rendered_view)
        self.anchor_info=QLabel(); self.anchor_info.setWordWrap(True)
        _help_on(tr('Choose a good rendered frame before coverage, select its named object, then keep its appearance. Keep the full cup silhouette under the bill and give the bill foreground priority: only visible owned pixels are restored. The frozen reference survives partial/full coverage and shrinking. Motion keys align its extent; rotation needs a new anchor. History resets and scene cuts stop an older anchor. Works independently of temporal smoothing.'),
                 self.anchor_set,self.anchor_enabled,self.anchor_strength,self.anchor_align,self.anchor_info)
        for label,field in ((tr('Selected object'),self.object_combo),('',self.object_edit),
                            (tr('Object name'),self.object_rename),('',self.object_rename_button),
                            (tr('Object layer (back → front)'),self.object_layer),
                            ('',self.object_front),('',self.object_back),('',self.object_redraw),('',self.object_split)):
            object_form.addRow(label,field)
        def form_group(title,rows):
            group=QGroupBox(tr(title)); form=QFormLayout(group)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            for label,widget in rows: form.addRow(tr(label) if label else '',widget)
            return group
        self.assignment_group=form_group('Create and link objects',[
            ('New object name',self.object_name),('',self.object_new),('',self.object_link),
            ('',self.merge_selection_label),('',self.merge_button)])
        self.visibility_group=form_group('Occlusion and reappearance',[
            ('Retain appearance across hidden gaps',self.object_gap),
            ('Hidden interval end frame (included)',self.object_hide_end),('',self.object_hide),('',self.object_show)])
        self.history_group=form_group('Restoration history',[
            ('',self.object_history_start),('',self.object_history_remove),('',self.object_history_label)])
        self.anchor_group=form_group('Appearance anchor',[
            ('',self.anchor_set),('',self.anchor_enabled),('Anchor mode',self.anchor_mode),
            ('Anchor strength',self.anchor_strength),('Fade after reappearance',self.anchor_fade),
            ('',self.anchor_align),('',self.anchor_remove),('',self.anchor_info)])
        self.region_range_group=form_group('Selected region period',[
            ('Start frame',self.start),('End frame',self.end),('',delete)])
        self.shape_keys_group=form_group('Mask keyframes',[
            ('',self.keys),('',remove_key)])
        _help_on(tr("Define each object's estimated extent separately, even when masks overlap. Front priority clips covered pixels; mark fully hidden intervals. Object bounds keep restoration crops stable when detector blobs merge or split. Link reappearing fragments to the same object. Appearance reuse requires temporal smoothing and may need correction after pose changes."),
                 self.object_group,self.object_combo,self.object_new,self.object_edit,self.object_gap,self.object_hide,self.object_show,self.object_front)
        remove_key.clicked.connect(self._delete_key)
        delete.clicked.connect(self._confirm_delete_region)
        self.can_detect=can_detect
        self.detect = QPushButton()
        self.detect.setEnabled(can_detect)
        self.detect.clicked.connect(lambda: (self.detect_action.currentData()=="missing" or self._confirm(tr("Run the detector again and replace mask edits in this scope? Other frames are kept and Undo is available."))) and self._detect())
        self.detect_group=QGroupBox(tr('Detection task'))
        detect_form=QFormLayout(self.detect_group)
        detect_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.detect_action=QComboBox()
        self.detect_action.addItem(tr('Fill undetected frames — preserve edits'),'missing')
        self.detect_action.addItem(tr('Redetect — replace edits in range'),'redetect')
        self.detect_scope=QComboBox()
        self.detect_scope.addItem(tr('Specified time period'),'custom')
        self.detect_scope.addItem(tr('Current frame'),'frame')
        clipped=self.first_frame!=0 or self.stop_frame!=self.project['frames']
        self.detect_scope.addItem(tr('Current review clip') if clipped else tr('Entire video'),'review')
        if clipped: self.detect_scope.addItem(tr('Entire source video'),'source')
        for field in (self.detect_action,self.detect_scope):
            field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            field.setMinimumContentsLength(10)
        detect_form.addRow(tr('Operation'),self.detect_action)
        detect_form.addRow(tr('Scope'),self.detect_scope)
        self.detect_start=QLineEdit(f"{self.first_frame/self.project['fps']:.9f}".rstrip('0').rstrip('.'))
        self.detect_end=QLineEdit(f"{self.stop_frame/self.project['fps']:.9f}".rstrip('0').rstrip('.'))
        self.detect_start_here=QPushButton(tr('Use current frame as start'))
        self.detect_end_here=QPushButton(tr('Include current frame as end'))
        self.detect_start_here.clicked.connect(lambda:self.detect_start.setText(f"{self.fi/self.project['fps']:.9f}".rstrip('0').rstrip('.')))
        self.detect_end_here.clicked.connect(lambda:self.detect_end.setText(f"{(self.fi+1)/self.project['fps']:.9f}".rstrip('0').rstrip('.')))
        for label,field,button in ((tr('Start time (included)'),self.detect_start,self.detect_start_here),
                                   (tr('End time (excluded)'),self.detect_end,self.detect_end_here)):
            row=QWidget();layout=QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
            field.setPlaceholderText(tr('Seconds, mm:ss or hh:mm:ss'))
            layout.addWidget(field,1);layout.addWidget(button);detect_form.addRow(label,row)
        self.detect_task_info=QLabel();self.detect_task_info.setWordWrap(True)
        self.detect_task_info.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        detect_form.addRow(self.detect_task_info);detect_form.addRow(self.detect)
        _help_on(tr('Times refer to the source video. Start is included and end is excluded. Setting the end from the cursor includes that frame. Detection does not change the review or export cut.'),
                 self.detect_scope,self.detect_start,self.detect_end,self.detect_start_here,self.detect_end_here)
        self.detect_batch=QComboBox()
        for label,value in ((tr('Automatic'),0),('8',8),('16',16),('32',32),('64',64)):
            self.detect_batch.addItem(label,value)
        _help_on(tr('Process several frames together with one model. Try 32 or 64 if GPU memory is available; memory pressure reduces YOLO batches and retries every frame. TensorRT uses its fixed engine batch. Decode prefetch overlaps CPU decoding with inference; low GPU memory use alone does not mean detection is slow.'),self.detect_batch)
        self.detect_separate=QCheckBox(tr('Keep overlapping detections as separate objects'))
        self.detect_separate.setChecked(self.project.get('detector',{}).get('separate_instances',True))
        self.detect_slots=QSpinBox(); self.detect_slots.setRange(0,32)
        self.detect_slots.setSpecialValueText(tr('Unlimited'))
        self.detect_slots.setValue(self.project.get('detector',{}).get('object_slots',0))
        def slot_count_changed(value):
            if value: self.detect_separate.setChecked(True)
            self.detect_separate.setEnabled(not value)
        self.detect_slots.valueChanged.connect(slot_count_changed)
        slot_count_changed(self.detect_slots.value())
        _help_on(tr('Set 2 to create only Object 1 and Object 2 throughout this range, including empty slots when not detected. No new region identity is created after a gap. Assignment uses masks/motion, not semantic recognition. Joined-mask partitions are estimates and need review. 0 allows unlimited tracks.'),
                 self.detect_slots,self.detect_separate)
        _help_on(tr('A fixed-slot rescan keeps slot identities, names and layers while replacing mask edits in the selected interval. Too few slots can discard real detections. Set the known object count and check estimated partitions; missing masks remain empty.'),self.detect_slots)
        self.keep_detector_warm=QCheckBox(tr('Keep detector loaded between scans'))
        self.keep_detector_warm.setChecked(can_detect)
        self.keep_detector_warm.toggled.connect(lambda on:None if on else self._release_warm_detector())
        _help_on(tr('Retain one detector between scans in this editor, on GPU when using CUDA. Eject GPU weights to system RAM to free its GPU model memory while retaining CPU weights. Release clears both. Switching to restoration or closing the editor releases the detector. The first load still reads weights; changing weights replaces the cached model.'),
                 self.keep_detector_warm)
        self.confidence_group = QGroupBox(tr('Detection settings'))
        confidence_form = QFormLayout(self.confidence_group)
        confidence_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        from kukkiri.detector_controls import DetectorControls
        initial_backend=detector_backend if detector_backend is not None else self.project.get("detector",{}).get("backend","rfdetr")
        self.detector_controls=DetectorControls(self,settings=None if self.own_settings else getattr(parent,"settings",None),
                                                backend=initial_backend,weights=detector_weights)
        confidence_form.addRow(tr("Mosaic detector"),self.detector_controls)
        self.custom_confidence = QCheckBox(tr("Custom confidence"))
        self.custom_confidence.setChecked(threshold is not None)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(.001, 1.)
        self.confidence.setDecimals(3)
        self.confidence.setSingleStep(.01)
        self.confidence.setValue(threshold if threshold is not None else .15)
        self.confidence.setEnabled(threshold is not None)
        self.custom_confidence.toggled.connect(self.confidence.setEnabled)
        self.scan_sensitivity = QComboBox()
        for label, value in (("Normal", "normal"), ("High (also finds faint or small mosaics)", "high"),
                             ("Low (fewer false detections)", "low")):
            self.scan_sensitivity.addItem(tr(label), value)
        self.scan_sensitivity.setCurrentIndex(max(0, self.scan_sensitivity.findData(sensitivity)))
        self.scan_sensitivity.setEnabled(threshold is None)
        self.custom_confidence.toggled.connect(lambda on: self.scan_sensitivity.setEnabled(not on))
        confidence_form.addRow(tr("Detection sensitivity"), self.scan_sensitivity)
        confidence_form.addRow(self.custom_confidence, self.confidence)
        self.gap_box=QSpinBox(); self.gap_box.setRange(0,120); self.gap_box.setValue(int(self.gap))
        self.gap_box.setSuffix(tr(' frames'))
        self.gap_box.valueChanged.connect(lambda value:setattr(self,'gap',value))
        _help_on(tr('Fill missed frames between matching detections. Larger values can connect unrelated areas. Scene cuts are never bridged. Default: 6 frames.'),self.gap_box)
        confidence_form.addRow(tr('Bridge gaps up to'),self.gap_box)
        confidence_form.addRow(self.detect_separate)
        confidence_form.addRow(tr('Persistent object slots in this range'),self.detect_slots)
        confidence_form.addRow(tr('Detection batch limit'),self.detect_batch)
        confidence_form.addRow(self.keep_detector_warm)
        self.detect_resume=QCheckBox(tr('Resume saved detection progress'))
        self.detect_resume.setChecked(True)
        confidence_form.addRow(self.detect_resume)
        self.detect_resume.setToolTip(tr('Completed batches are saved in the cache folder of this video, including empty detections. Interrupted runs replay saved results to rebuild tracking, then detect the remaining frames. Uncheck to discard this run\'s saved progress and start over.'))
        self.detect_action.currentIndexChanged.connect(self._detection_details)
        self.detect_scope.currentIndexChanged.connect(self._detection_details)
        self.detect_start.textChanged.connect(self._detection_details)
        self.detect_end.textChanged.connect(self._detection_details)
        _help_on(tr("Lower values find more uncertain regions and may produce false detections. Overrides sensitivity; rerun detection to update saved masks."),
                 self.confidence_group,self.custom_confidence,self.confidence,self.scan_sensitivity)
        self.propagation_group = QGroupBox(tr("Track manual corrections"))
        propagation_form = QFormLayout(self.propagation_group)
        propagation_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.propagation_start = QLineEdit(f"{self.first_frame / self.project['fps']:.9f}".rstrip("0").rstrip("."))
        self.propagation_end = QLineEdit(f"{self.stop_frame / self.project['fps']:.9f}".rstrip("0").rstrip("."))
        self.propagation_anchors = QComboBox()
        self.propagation_anchors.addItem(tr("All manually edited frames in interval"), "all")
        self.propagation_anchors.addItem(tr("Current edited frame only"), "current")
        self.propagation_anchors.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.propagation_anchors.setMinimumContentsLength(12)
        propagation_form.addRow(tr("Track start (included)"), self.propagation_start)
        propagation_form.addRow(tr("Track end (excluded)"), self.propagation_end)
        propagation_form.addRow(tr("Correction anchors"), self.propagation_anchors)
        self.propagate_button = QPushButton(tr("Track corrections forward / backward"))
        self.propagate_button.clicked.connect(self._propagate)
        propagation_form.addRow(self.propagate_button)
        _help_on(tr("Select a region and edit a few frames. Track only its manual corrections through this interval. Original-video times: seconds, mm:ss or hh:mm:ss. Stops at scene cuts or uncertain motion; review the result. Undo is available."),
                 self.propagation_group,self.propagate_button,self.propagation_start,self.propagation_end,self.propagation_anchors)
        self.reset_start = QLineEdit(f"{self.first_frame / self.project['fps']:.9f}".rstrip("0").rstrip("."))
        self.reset_end = QLineEdit(f"{self.stop_frame / self.project['fps']:.9f}".rstrip("0").rstrip("."))
        self.reset_group = QGroupBox(tr('Restore saved original detections'))
        reset_form = QFormLayout(self.reset_group)
        reset_form.addRow(tr("Reset start (included)"), self.reset_start)
        reset_form.addRow(tr("Reset end (excluded)"), self.reset_end)
        _help_on(tr("Original-video times: seconds, mm:ss or hh:mm:ss. Only this reset uses these times; review and export periods stay unchanged."),
                 self.reset_group,self.reset_start,self.reset_end)
        self.reset_masks = QPushButton(tr('Restore this period — no detector run'))
        self.reset_masks.setToolTip(tr("Restore original detections for this period. Older projects without stored originals restore the masks as opened. Undo is available."))
        self.reset_masks.clicked.connect(lambda: self._confirm(tr("Replace the masks in this period with the saved original detections? Undo is available.")) and self._reset_masks())
        reset_form.addRow(self.reset_masks)
        self.can_detect = can_detect
        self.cancel_scan = QPushButton(tr("Cancel detection"))
        self.cancel_scan.setEnabled(False)
        self.cancel_scan.clicked.connect(self._cancel_scan)
        detect_form.addRow(self.cancel_scan)
        self.render_group=QGroupBox(tr('Rendered review'))
        render_form=QFormLayout(self.render_group)
        render_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.preview_run=QComboBox()
        self.preview_run.currentIndexChanged.connect(self._preview_run_changed)
        self.preview_info=QLabel(); self.preview_info.setWordWrap(True)
        self.render_start=QPushButton()
        self.render_start.clicked.connect(self._render_review)
        self.mark_a_box,self.mark_b_box=QSpinBox(),QSpinBox()
        for box,text in ((self.mark_a_box,tr('Period start')),(self.mark_b_box,tr('Period end'))):
            box.setRange(self.first_frame-1,self.stop_frame-1); box.setSpecialValueText(text)
            box.setValue(self.first_frame-1); box.valueChanged.connect(self._mark_boxes_changed)
        self.mark_clear=QPushButton(tr('Clear A–B')); self.mark_clear.setObjectName('ghost')
        self.mark_clear.clicked.connect(lambda:self._set_marks(None,None))
        marks_row=QWidget(); marks_layout=QHBoxLayout(marks_row); marks_layout.setContentsMargins(0,0,0,0)
        for widget in (QLabel('A'),self.mark_a_box,QLabel('B'),self.mark_b_box,self.mark_clear):
            marks_layout.addWidget(widget)
        marks_layout.addStretch(1)
        _help_on(tr('A and B bound the frames to render, inclusive. Press I / O to set them at the playhead, drag them on the timeline ruler, or right-click the ruler. Without marks the whole review period renders. They are locked while rendering.'),
                 self.mark_a_box,self.mark_b_box,self.mark_clear)
        self.render_stop=QPushButton(tr('Stop review render')); self.render_stop.setEnabled(False)
        self.render_stop.clicked.connect(self._stop_review_render)
        self.render_follow=QCheckBox(tr('Follow rendered frames')); self.render_follow.setChecked(False)
        self.render_follow.setToolTip(tr('Move the playhead along completed frames while rendering. Leave off to keep editing; A–B is fixed when you click Render.'))
        self.render_start.setEnabled(render_options is not None)
        _help_on(tr('Renders A–B with the current export settings in the background, from a snapshot of the masks taken when you click Render: keep editing meanwhile. Temporal history starts at A, so the first frames after A can differ slightly from a render that starts earlier. Cached AI clips from earlier renders with the same A are reused. Stop keeps completed preview frames and cache. Preview pixels are bounded and may be evicted; approved anchors are embedded in the mask file.'),
                 self.render_start,self.render_stop,self.preview_run,self.preview_info)
        for label,widget in ((tr('Render snapshot'),self.preview_run),('',self.preview_info),
                             (tr('Render frames'),marks_row),('',self.render_start),
                             ('',self.render_stop),('',self.render_follow)):
            render_form.addRow(label,widget)
        self.model_memory=QGroupBox(tr('Model memory'))
        memory_form=QFormLayout(self.model_memory)
        self.keep_restoration_warm=QCheckBox(tr('Keep restoration weights in GPU memory'))
        self.keep_restoration_warm.setChecked(render_options is not None)
        self.keep_restoration_warm.toggled.connect(lambda on:None if on else self._release_restoration_worker())
        self.model_to_cpu=QPushButton(tr('Eject GPU weights to system RAM'))
        self.model_to_cpu.clicked.connect(self._models_to_cpu)
        self.models_release=QPushButton(tr('Release all model memory (GPU + RAM)'))
        self.models_release.clicked.connect(self._release_all_models)
        self.model_state_label=QLabel(); self.model_state_label.setWordWrap(True)
        for widget in (self.keep_restoration_warm,self.model_to_cpu,self.models_release,self.model_state_label): memory_form.addRow(widget)
        _help_on(tr('Retain restoration weights between preview renders in this editor. Eject moves weights to RAM and frees GPU graphs/engines; the next render uploads/rebuilds them. Release drops both weights and the CUDA context. Switching detection/restoration releases the other worker. Staged LTX keeps its safe phase-based GPU/RAM policy.'),
                 self.model_memory,self.keep_restoration_warm,self.model_to_cpu,self.models_release,self.model_state_label)
        self.history_list=QListWidget()
        self.history_list.setMinimumHeight(220)
        self.history_list.currentRowChanged.connect(lambda row:self._history_go(row) if row>=0 else None)
        self._refresh_history()
        open_project = QPushButton(tr("Open mask project"))
        open_project.clicked.connect(self._open)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.status.setMaximumHeight(self.fontMetrics().lineSpacing()*3+8)
        if self.legacy_file: self.status.setText(tr('This mask file uses the older, larger format. Save writes the smaller format.'))
        mask_help = tr("Green: enabled; red: excluded. Color shows the mask, boxes show region bounds. "
                              "Only checked regions are restored, with a soft edge. Brush edits one region on this frame. "
                              "Polygon keyframes move its shape between frames. Ctrl/Shift-click selects regions to merge.")
        _help_on(mask_help,self.overlay,self.regions)
        from kukkiri.ui_theme import set_role
        from kukkiri.ui_widgets import bar, divider, icon, label as ui_label

        # Side panel: object list on top, then the page for the current step.
        sidebar = QVBoxLayout()
        sidebar.setContentsMargins(12,12,12,8); sidebar.setSpacing(6)
        list_head=QHBoxLayout(); list_head.setSpacing(6)
        list_head.addWidget(ui_label(tr('Objects and regions'),'heading'))
        list_head.addStretch()
        self.frame_only=QCheckBox(tr('This frame only'))
        self.frame_only.setToolTip(tr('List only objects that have a mask on the current frame, including hidden ones you can show again.'))
        self.frame_only.toggled.connect(lambda _on:self._update_frame_states())
        list_head.addWidget(self.frame_only)
        sidebar.addLayout(list_head)
        sidebar.addWidget(self.regions)
        self.edit_nav=QWidget()
        nav_row=QHBoxLayout(self.edit_nav); nav_row.setContentsMargins(0,6,0,0); nav_row.setSpacing(4)
        self.edit_nav_group=QButtonGroup(self); self.edit_nav_group.setExclusive(True)
        self.edit_nav_buttons={}
        for key,title in (('objects','Objects'),('keys','Keyframes'),('history','Edit history')):
            button=QPushButton(tr(title)); button.setObjectName('nav'); button.setCheckable(True)
            button.clicked.connect(lambda _=False,k=key:self._show_task(k))
            self.edit_nav_group.addButton(button); nav_row.addWidget(button); self.edit_nav_buttons[key]=button
        nav_row.addStretch()
        sidebar.addWidget(self.edit_nav)
        self.task_tabs=QTabWidget()
        self.task_tabs.setDocumentMode(True)
        self.task_tabs.tabBar().hide()
        self.task_pages={}; self.task_scrolls={}
        pages=(('detect','Detect','Choose the detector and confidence, redetect a period or reset masks.',
                (self.detect_group,self.confidence_group,self.reset_group,self.project_group,open_project)),
               ('objects','Objects','Edit names, layers and object assignments.',
                (self.object_group,self.assignment_group,self.region_range_group)),
               ('keys','Keyframes','Animate movement and shape, propagate corrections and manage occlusion.',
                (self.motion_group,self.visibility_group,self.propagation_group,self.shape_keys_group)),
               ('render','Render','Inspect cached results, render through the cursor and keep object appearance.',
                (self.render_group,self.coverage_group,self.zoom_group,self.anchor_group,self.history_group,self.model_memory)),
               ('history','Edit history','Every edit since the masks were opened. Click a step to go back to it; Save keeps the state you are on.',
                (self.history_list,)))
        for key,title,help_text,widgets in pages:
            content=QWidget(); column=QVBoxLayout(content)
            column.setContentsMargins(0,0,6,6); column.setSpacing(4)
            note=ui_label(tr(help_text),'hint',wrap=True)
            column.addWidget(note)
            for widget in widgets: column.addWidget(widget)
            column.addStretch()
            # Long labels must never widen the panel past the window: let controls shrink instead.
            for button in content.findChildren(QPushButton):
                button.setMinimumWidth(24)
                if not button.toolTip(): button.setToolTip(button.text())
            for form in content.findChildren(QFormLayout):
                form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            for text_label in content.findChildren(QLabel):
                if len(text_label.text())>28: text_label.setWordWrap(True)
            for spin in content.findChildren(QAbstractSpinBox):
                spin.setMinimumWidth(70)
            for combo in content.findChildren(QComboBox):
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(6)
                combo.setSizePolicy(QSizePolicy.Policy.Expanding,combo.sizePolicy().verticalPolicy())
            scroll=QScrollArea(); scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(content)
            index=self.task_tabs.addTab(scroll,tr(title))
            self.task_tabs.setTabToolTip(index,tr(help_text))
            self.task_pages[key]=index; self.task_scrolls[key]=scroll
        self.task_pages['project']=self.task_pages['detect']; self.task_scrolls['project']=self.task_scrolls['detect']
        sidebar.addWidget(self.task_tabs,1)

        # Viewer toolbar, canvas, transport and timeline.
        view = QVBoxLayout()
        view.setContentsMargins(0,0,0,0)
        view.setSpacing(0)
        view_bar=bar('bar'); view_tools=QHBoxLayout(view_bar)
        view_tools.setContentsMargins(10,6,10,6); view_tools.setSpacing(6)
        for button,kind,text in ((self.undo_button,'undo','Undo (Ctrl+Z)'),(self.redo_button,'redo','Redo (Ctrl+Y)')):
            button.setText(''); button.setIcon(icon(kind)); button.setObjectName('ghost'); button.setToolTip(tr(text))
            button.setAccessibleName(tr(text))
            view_tools.addWidget(button)
        view_tools.addWidget(divider(vertical=True))
        view_tools.addWidget(self.preview_view)
        view_tools.addWidget(self.overlay)
        self.tool_hint=ui_label('', 'muted')
        self.tool_hint.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.tool_hint.setMinimumWidth(1)
        view_tools.addWidget(self.tool_hint,1)
        self.brush_label=ui_label(tr("Brush diameter"),'muted')
        view_tools.addWidget(self.brush_label)
        view_tools.addWidget(self.brush_size)
        self.zoom_reset=QPushButton()
        self.zoom_reset.setObjectName('ghost')
        self.zoom_reset.setText(tr("Reset view ({percent}%)",percent=100))
        self.zoom_reset.setToolTip(tr("Wheel: zoom at the cursor. Right-drag or middle-drag: pan. Right-click without dragging: object menu or finish polygon. Reset restores the fit-to-window view. Brush size stays in source pixels."))
        self.zoom_reset.clicked.connect(self.canvas.reset_view)
        self.canvas.zoom_changed.connect(lambda zoom:self.zoom_reset.setText(tr("Reset view ({percent}%)",percent=round(100*zoom))))
        view_tools.addWidget(self.zoom_reset)
        for combo in (self.preview_view,self.carry_mode):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(9)
        view.addWidget(view_bar)
        view.addWidget(divider())
        viewer=bar('viewer'); viewer_box=QVBoxLayout(viewer); viewer_box.setContentsMargins(0,0,0,0)
        viewer_box.addWidget(self.canvas)
        # Drag the divider between the video and the controls under it to
        # give the timeline more room.
        self.view_splitter=QSplitter(Qt.Orientation.Vertical)
        self.view_splitter.setChildrenCollapsible(False); self.view_splitter.setHandleWidth(5)
        lower=QWidget(); view_lower=QVBoxLayout(lower)
        view_lower.setContentsMargins(0,0,0,0); view_lower.setSpacing(0)
        self.view_splitter.addWidget(viewer); self.view_splitter.addWidget(lower)
        self.view_splitter.setStretchFactor(0,1); self.view_splitter.setStretchFactor(1,0)
        self.view_splitter.handle(1).setToolTip(tr("Drag to resize the video and the timeline."))
        self.view_splitter.handle(1).setCursor(Qt.CursorShape.SplitVCursor)
        view.addWidget(self.view_splitter,1)
        view_lower.addWidget(divider())
        self.review_period_help=tr("Review period: {start:.2f}–{end:.2f}s. Frame numbers refer to the original video.",
                                   start=self.first_frame / self.project["fps"], end=self.stop_frame / self.project["fps"])
        _help_on(self.review_period_help,self.timeline,self.frame_box,self.position)
        transport_bar=bar('bar'); transport=QHBoxLayout(transport_bar)
        transport.setContentsMargins(10,6,10,6); transport.setSpacing(6)
        prev.setText(''); prev.setIcon(icon('prev')); prev.setObjectName('ghost')
        nxt.setText(''); nxt.setIcon(icon('next')); nxt.setObjectName('ghost')
        self.play.setText(''); self.play.setIcon(icon('play')); self.play.setToolTip(tr("Play / pause")+" (Space)")
        self.play.setAccessibleName(tr("Play / pause"))
        for widget in (prev, self.play, nxt, self.speed, self.frame_box):
            transport.addWidget(widget)
        transport.addStretch(1)
        set_role(self.position,'mono')
        self.backward_button.setText(tr("Carry back")+"  ⇧F"); self.backward_button.setObjectName('ghost')
        self.forward_button.setText(tr("Carry forward")+"  F"); self.forward_button.setObjectName('ghost')
        transport.addWidget(ui_label(tr("Carry mode"),'muted'))
        transport.addWidget(self.carry_mode)
        transport.addWidget(self.backward_button)
        transport.addWidget(self.forward_button)
        view_lower.addWidget(transport_bar)
        timeline_bar=bar('panel'); timeline_box=QVBoxLayout(timeline_bar)
        timeline_box.setContentsMargins(12,6,12,8); timeline_box.setSpacing(3)
        self.continuity_label=QLabel()
        set_role(self.continuity_label,'hint')
        self.continuity_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.continuity_bar=ContinuityBar()
        self.continuity_bar.seek.connect(self.timeline.setValue)
        self.continuity_help=tr("Source-frame continuity: green = same region with masks; amber = history starts; gray = missing mask; red = scene cut; purple = object history reset. Actual smoothing also depends on export sampling and motion confidence.")
        if temporal_smoothing is not None:
            text=(tr("Temporal smoothing is off for export; the strip shows mask continuity only.") if not temporal_smoothing else
                  tr("Export smoothing: up to {percent}% previous output. Links show eligibility, not measured blending weights.",percent=round(100*temporal_smoothing)))
            self.continuity_help+="\n\n"+text
        self.tracks=mask_tracks.TrackView()
        self.tracks.seek.connect(self.timeline.setValue)
        self.tracks.select.connect(self._track_selected)
        self.tracks.menu_requested.connect(self._track_menu)
        self.tracks.marks_changed.connect(self._set_marks)
        self.tracks.ruler_menu.connect(self._ruler_menu)
        self.track_scroll=QScrollArea(); self.track_scroll.setWidgetResizable(True)
        self.track_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.track_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.track_scroll.setWidget(self.tracks)
        # A zoomed timeline scrolls sideways with this bar (or middle-drag).
        self.track_bar=QScrollBar(Qt.Orientation.Horizontal); self.track_bar.setVisible(False)
        self.track_bar.setToolTip(tr("Drag to move along the zoomed timeline."))
        self.track_bar.valueChanged.connect(lambda value:self.tracks.set_view_start(self.first_frame+value/self.TRACK_BAR_SCALE))
        self.tracks.view_changed.connect(self._sync_track_bar)
        self.track_maximum=mask_tracks.TrackView.RULER+5*(mask_tracks.TrackView.LANE+mask_tracks.TrackView.GAP)+4
        self.track_scroll.setToolTip(tr('Object tracks: bars show where each object has a mask, hatching where it is hidden, diamonds its keys. Click a lane to select the object and jump there.')
                                     +'\n\n'+tr('Select frames: click, drag, Ctrl+click to add, Shift+click for a range, double-click for a whole run. Right-click for actions. Ctrl+wheel zooms, Shift+wheel scrolls, double-click the ruler to show everything.'))
        def indented(widget):
            # Line the slider and strips up with the lanes, which start after the name column.
            row=QHBoxLayout(); row.setContentsMargins(0,0,0,0); row.setSpacing(0)
            row.addSpacing(mask_tracks.TrackView.HEADER); row.addWidget(widget,1)
            return row
        timeline_box.addWidget(self.position)
        timeline_box.addLayout(indented(self.timeline))
        timeline_box.addWidget(self.track_scroll,1)
        timeline_box.addLayout(indented(self.track_bar))
        timeline_box.addLayout(indented(self.continuity_bar))
        timeline_box.addWidget(self.continuity_label)
        self.cache_timeline_label=QLabel()
        set_role(self.cache_timeline_label,'hint')
        self.cache_timeline_label.setVisible(render_options is not None)
        self.cache_timeline_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.cache_timeline_help=tr('Seek slider: green = estimated AI cache reuse; red = new AI inference; yellow = unknown; gray = no AI mask or outside A–B. Estimates cover A–B, or the whole review period without marks, and are recomputed only after edits. Green frames still need compositing and encoding from A to rebuild temporal history. Actual payload validation can change reuse.')
        self.cache_timeline_label.setToolTip(self.cache_timeline_help)
        self.timeline.setToolTip(self.timeline.toolTip()+'\n\n'+self.cache_timeline_help)
        timeline_box.addWidget(self.cache_timeline_label)
        # Background render progress, visible from every page while rendering.
        self.render_bar=QWidget(); render_row=QHBoxLayout(self.render_bar)
        render_row.setContentsMargins(0,0,0,0); render_row.setSpacing(8)
        self.render_progress=QProgressBar(); self.render_progress.setTextVisible(False)
        self.render_progress.setFixedSize(160,8)
        self.render_progress_label=QLabel(); set_role(self.render_progress_label,'hint')
        self.render_progress_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.render_bar_stop=QPushButton(tr('Stop render')); self.render_bar_stop.setObjectName('ghost')
        self.render_bar_stop.clicked.connect(self._stop_review_render)
        render_row.addWidget(self.render_progress); render_row.addWidget(self.render_progress_label,1)
        render_row.addWidget(self.render_bar_stop)
        self.render_bar.setVisible(False)
        timeline_box.addWidget(self.render_bar)
        timeline_box.addStretch(1)
        view_lower.addWidget(timeline_bar)

        # Tool rail: one button per tool, mirroring the tool combo (which stays the single source of truth).
        rail=bar('bar'); rail_box=QVBoxLayout(rail)
        rail_box.setContentsMargins(8,10,8,10); rail_box.setSpacing(4)
        self.tool_buttons=QButtonGroup(self); self.tool_buttons.setExclusive(True)
        for index,kind in enumerate(self.tool.itemData(i) for i in range(self.tool.count())):
            from kukkiri.ui_widgets import KeyBadgeButton
            button=KeyBadgeButton(TOOL_LETTERS.get(kind,'')); button.setObjectName('tool'); button.setCheckable(True)
            button.setIcon(icon(kind,22)); button.setIconSize(button.iconSize().expandedTo(QSize(22,22)))
            button.setToolTip(self.tool.itemText(index)); button.setAccessibleName(self.tool.itemText(index))
            button.clicked.connect(lambda _=False,i=index:self.tool.setCurrentIndex(i))
            self.tool_buttons.addButton(button,index); rail_box.addWidget(button)
        self.tool.currentIndexChanged.connect(self._sync_tool_rail)
        rail_box.addSpacing(6)
        add.setText(''); add.setIcon(icon('add',22)); add.setObjectName('ghost')
        add.setToolTip(tr("Add region")); add.setAccessibleName(tr("Add region"))
        add.setFixedSize(38,38)
        rail_box.addWidget(add)
        rail_box.addStretch()
        self.editor_help=QToolButton()
        self.editor_help.setText("?")
        self.editor_help.setObjectName('tool')
        self.editor_help.setAccessibleName(tr("Editor help"))
        keyboard_help=tr("A/D: frame (Shift: 10) · J/L: previous/next key · , / .: appears/disappears · V/T: select-move/resize · R/P: rectangle/polygon · B/E: paint/erase · [ ]: brush size · K: motion key · I/O: render A/B · F/Shift+F: carry · Delete: remove · Ctrl+Z/Y: undo/redo")
        self.editor_help.setToolTip(keyboard_help)
        self.editor_help.clicked.connect(self._show_shortcuts)
        _help_on(tr("Ctrl+wheel: change brush diameter by 5 px per step. Tab / Shift+Tab on the canvas: next / previous visible object."),self.zoom_reset,self.editor_help)
        _help_on(self.zoom_reset.toolTip(),self.editor_help)
        rail_box.addWidget(self.editor_help)
        self.tool.hide()
        self._sync_tool_rail()

        preview_widget=QWidget()
        preview_widget.setLayout(view)
        sidebar_widget = bar('panel')
        sidebar_widget.setLayout(sidebar)
        sidebar_widget.setMinimumWidth(340)
        self.editor_splitter=QSplitter(Qt.Orientation.Horizontal)
        self.editor_splitter.setChildrenCollapsible(False)
        self.editor_splitter.setHandleWidth(1)
        self.editor_splitter.addWidget(preview_widget)
        self.editor_splitter.addWidget(sidebar_widget)
        self.editor_splitter.setStretchFactor(0,1)
        self.editor_splitter.setStretchFactor(1,0)
        self.editor_splitter.setSizes([1000,400])
        self.editor_splitter.handle(1).setToolTip(tr("Drag to resize the preview and side controls."))
        body=QHBoxLayout()
        body.setContentsMargins(0,0,0,0); body.setSpacing(0)
        body.addWidget(rail)
        body.addWidget(divider(vertical=True))
        body.addWidget(self.editor_splitter,1)

        # Header: video, workflow steps, save state and Save / Cancel.
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName('primary')
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText(tr('Save and close'))
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setObjectName('ghost')
        header=bar('bar'); head=QHBoxLayout(header)
        head.setContentsMargins(14,8,14,8); head.setSpacing(10)
        title=ui_label(self.src.name,'heading')
        title.setToolTip(str(self.src))
        head.addWidget(title)
        from kukkiri.ui_widgets import first_sentence
        span=ui_label(first_sentence(self.review_period_help).rstrip('.。'),'muted')
        span.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        head.addWidget(span,1)
        self.steps=QButtonGroup(self); self.steps.setExclusive(True)
        self.step_buttons={}
        for number,(key,text) in enumerate((('detect','Detect'),('edit','Review and edit'),('render','Preview render')),1):
            button=QPushButton(f"{number}  {tr(text)}"); button.setObjectName('step'); button.setCheckable(True)
            button.clicked.connect(lambda _=False,k=key:self._show_step(k))
            self.steps.addButton(button); head.addWidget(button); self.step_buttons[key]=button
        head.addStretch(1)
        self.dirty_label=ui_label('', 'warning')
        head.addWidget(self.dirty_label)
        head.addWidget(self.buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0); layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(divider())
        self.editor_body = QWidget()
        self.editor_body.setLayout(body)
        layout.addWidget(self.editor_body, 1)
        from kukkiri.resource_monitor import Meters
        self.meters=Meters(self.gpu)
        self.meter_label=QLabel(self.meters.text())
        set_role(self.meter_label,'mono')
        self.meter_label.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Fixed)
        self.meter_label.setToolTip(tr('System-wide GPU load, VRAM used/total, CPU load and RAM used/total. Other applications are included. Updates every two seconds.'))
        self.meter_timer=QTimer(self); self.meter_timer.setInterval(2000)
        self.meter_timer.timeout.connect(lambda:self.meter_label.setText(self.meters.text()))
        self.meter_timer.start()
        set_role(self.status,'muted')
        footer_bar=bar('bar'); footer=QHBoxLayout(footer_bar)
        footer.setContentsMargins(14,6,14,6)
        footer.addWidget(self.status,1); footer.addWidget(self.meter_label)
        self.meter_label.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(divider())
        layout.addWidget(footer_bar)
        self._show_step('edit' if self.project.get('regions') else 'detect')
        self._update_dirty_label()
        self._list()
        self._seek(self.first_frame)
        self._load_preview_runs()
        self._model_memory_details()
        self._sync_marks()
        self._queue_cache_timeline()
        QApplication.instance().installEventFilter(self)
        self.canvas.setFocus()

    def _load_preview_runs(self, preferred=None):
        from kukkiri import render_preview
        selected=preferred or self.preview_run.currentData()
        self.preview_runs=render_preview.runs(self.read_src)
        self.preview_run.blockSignals(True); self.preview_run.clear()
        for run in self.preview_runs:
            label=tr('Frame {frame} · {state}',frame=int(math.floor(run['offset']+run['latest']*run['step']+1e-6)),
                     state=tr('Complete') if run.get('complete') else tr('Partial render'))
            self.preview_run.addItem(label,run['run'])
        index=self.preview_run.findData(selected)
        if index>=0: self.preview_run.setCurrentIndex(index)
        self.preview_run.blockSignals(False)
        if self.preview_runs and not getattr(self,'_preview_digest_initialized',False):
            self.preview_project_digest=run_project_io(self,lambda:render_preview.mask_digest(self.project),'Checking rendered snapshot…')
            self._preview_digest_initialized=True
        self._update_rendered_view()

    def _selected_preview(self):
        return next((r for r in self.preview_runs if r['run']==self.preview_run.currentData()),None)

    def _preview_run_changed(self):
        self.preview_loaded_key=None
        self._update_rendered_view()

    def _update_rendered_view(self, *unused):
        if not hasattr(self,'preview_info') or self.frame is None: return
        from kukkiri import render_preview
        run=self._selected_preview()
        key=(run['run'],self.fi,run['latest']) if run else None
        if key!=self.preview_loaded_key:
            result=render_preview.read_frame(self.read_src,run,self.fi) if run else None
            self.preview_pixels,self.preview_source_frame=result if result is not None else (None,None)
            self.preview_loaded_key=key
        rendered=self.preview_view.currentData()=='rendered'
        self.canvas.display_frame=self.preview_pixels if rendered else None
        if self.preview_pixels is None:
            text=tr('No cached final frame here; showing source. Render this review period first, or choose another snapshot. Older cached frames may have been evicted.')
        else:
            state=(tr('Saved masks match') if self.preview_project_digest is not None and run['mask_digest']==self.preview_project_digest
                   else tr('Earlier mask snapshot'))
            text=tr('Rendered source frame {frame} · {state}. Export settings may differ.',frame=self.preview_source_frame,state=state)
        self.preview_info.setText(text)
        self.preview_view.setToolTip(text+'\n\n'+tr('Switch source / final rendered pixels. Masks remain editable in source coordinates. Older render snapshots are labelled; AI clip cache entries alone are not final previews.'))
        region=self._object_region()
        if self.anchor_align.isChecked() and region is not None:
            from kukkiri.appearance_anchor import alignment
            if self.anchor_recovery_preview is None:
                from kukkiri.anchor_recovery import RecoveryPlanner
                self.anchor_recovery_preview=RecoveryPlanner(self.project)
            background=self.canvas.display_frame if self.canvas.display_frame is not None else self.frame
            h,w=background.shape[:2]; scale=min(1.,1024/max(h,w))
            background=cv2.resize(background,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
            self.canvas.display_frame=alignment(self.project,region['object_id'],self.fi,background,recovery=self.anchor_recovery_preview)
        self._anchor_details(); self.canvas.update()

    def _anchor_details(self):
        if not hasattr(self,'anchor_set'): return
        region=self._object_region(); anchor=region.get('appearance_anchor') if region else None
        ready=region is not None and not self._busy()
        self.anchor_set.setEnabled(ready and self.preview_view.currentData()=='rendered' and not self.anchor_align.isChecked()
                                   and self.preview_pixels is not None and self.preview_source_frame==self.fi)
        for field in (self.anchor_enabled,self.anchor_strength,self.anchor_mode,self.anchor_fade): field.blockSignals(True)
        self.anchor_enabled.setChecked(bool(anchor and anchor['enabled']))
        self.anchor_strength.setValue(round(anchor['strength']*100) if anchor else 90)
        self.anchor_mode.setCurrentIndex(self.anchor_mode.findData(anchor.get('mode','fixed') if anchor else 'recovery'))
        self.anchor_fade.setValue(anchor.get('fade_s',1.) if anchor else 1.)
        for field in (self.anchor_enabled,self.anchor_strength,self.anchor_mode,self.anchor_fade): field.blockSignals(False)
        for field in (self.anchor_enabled,self.anchor_strength,self.anchor_remove,self.anchor_align):
            field.setEnabled(ready and anchor is not None)
        self.anchor_mode.setEnabled(ready and anchor is not None)
        self.anchor_fade.setEnabled(ready and anchor is not None and self.anchor_mode.currentData()=='recovery')
        if anchor:
            from kukkiri.appearance_anchor import active
            suffix=tr('Active here') if active(self.project,region,self.fi) else tr('Inactive here: disabled, before anchor, or after history reset / scene cut')
            self.anchor_info.setText(tr('Anchor: source frame {frame} · {state}',frame=anchor['frame'],state=suffix))
            if anchor.get('mode')=='recovery':
                self.anchor_info.setText(self.anchor_info.text()+'\n'+tr('Only newly revealed pixels use the reference, fading over {seconds:.1f}s; other pixels use normal restoration.',seconds=anchor['fade_s']))
        else: self.anchor_info.setText(tr('No appearance anchor. Choose a good rendered frame and a named object.'))

    def _set_anchor(self):
        if self._busy(): return
        self.timer.stop(); self.canvas.finish_stroke()
        region=self._object_region(); run=self._selected_preview()
        if region is None or run is None or self.preview_pixels is None or self.preview_source_frame!=self.fi: return
        from kukkiri import appearance_anchor,render_preview
        ownership=render_preview.read_ownership(self.read_src,run,self.fi,region['object_id'])
        if ownership is None:
            self.status.setText(tr('This render has no saved visible mask for the selected object. Render it as a named object first.')); return
        try:
            anchor=appearance_anchor.capture(self.project,region['object_id'],self.fi,self.preview_pixels,
                                             strength=self.anchor_strength.value()/100,ownership=ownership,
                                             mode=self.anchor_mode.currentData(),fade_s=self.anchor_fade.value())
        except (ValueError,KeyError,cv2.error) as error:
            self.status.setText(str(error)); return
        self._remember('Set appearance anchor'); appearance_anchor.assign(self.project,region['object_id'],anchor)
        self.dirty=True; self._refresh()

    def _anchor_changed(self, *unused):
        if self._busy(): return
        region=self._object_region()
        if region is None or not region.get('appearance_anchor'): return
        from kukkiri.appearance_anchor import assign
        anchor=dict(region['appearance_anchor'],enabled=self.anchor_enabled.isChecked(),strength=self.anchor_strength.value()/100,
                    mode=self.anchor_mode.currentData(),fade_s=self.anchor_fade.value())
        if anchor==region['appearance_anchor']: return
        self.canvas.finish_stroke(); self._remember('Change appearance anchor'); assign(self.project,region['object_id'],anchor)
        self.dirty=True; self._refresh()

    def _remove_anchor(self):
        if self._busy(): return
        region=self._object_region()
        if region is None or not region.get('appearance_anchor'): return
        from kukkiri.appearance_anchor import assign
        self._remember('Remove appearance anchor'); assign(self.project,region['object_id'],None)
        self.dirty=True; self.anchor_align.setChecked(False); self._refresh()

    def _model_memory_details(self):
        if not hasattr(self,'model_state_label'): return
        detector={'gpu':tr('GPU'),'cpu':tr('RAM'),'released':tr('Released')}.get(self.detector_state,tr('Released'))
        restoration={'gpu':tr('GPU'),'cpu':tr('RAM'),'released':tr('Released')}.get(self.resident_state,tr('Released'))
        self.model_state_label.setText(tr('Detector: {detector} · Restoration: {restoration}',detector=detector,restoration=restoration))
        self.model_to_cpu.setEnabled(not self._busy() and self.render_worker is None and ((self.restoration_worker is not None and self.resident_state=='gpu')
                                    or (self.warm_worker is not None and self.detector_state=='gpu')))
        self.models_release.setEnabled((self.warm_worker is not None or self.restoration_worker is not None) and not self._busy()
                                       and self.render_worker is None)

    def _request_resident_render(self,args):
        request={'id':self.render_run_id,'action':'render','args':args[2:],'stop_file':str(self.render_stop_path)}
        self.resident_pending=(json.dumps(request)+'\n').encode('utf-8')
        if self.restoration_worker is None:
            process=QProcess(self); self.restoration_worker=process
            self.resident_ready=False; self.resident_buffer=''
            process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            process.readyReadStandardOutput.connect(self._resident_read)
            process.finished.connect(lambda code,*_:self._resident_exit(process,code))
            process.errorOccurred.connect(lambda error:self._resident_exit(process,1) if error==QProcess.ProcessError.FailedToStart else None)
            env=QProcessEnvironment.systemEnvironment()
            if env.value('KUKKIRI_DEVICE')!='cpu':
                env.insert('CUDA_DEVICE_ORDER','PCI_BUS_ID'); env.insert('CUDA_VISIBLE_DEVICES',str(self.gpu))
            env.insert('KUKKIRI_KEEP_MODELS','1'); env.insert('KUKKIRI_SPLIT','0'); env.insert('PYTHONWARNINGS','ignore')
            process.setProcessEnvironment(env)
            self.render_worker=process
            process.start(os.environ.get('KUKKIRI_WORKER_PYTHON',sys.executable),['-u','-m','kukkiri.restoration_worker'])
        else:
            self.render_worker=self.restoration_worker
            self._send_resident_request()

    def _send_resident_request(self):
        if self.restoration_worker is not None and self.resident_ready and self.resident_pending is not None:
            self.restoration_worker.write(self.resident_pending); self.resident_pending=None

    def _resident_read(self):
        if self.restoration_worker is None: return
        text=bytes(self.restoration_worker.readAllStandardOutput()).decode('utf-8',errors='replace')
        if getattr(self,'render_log',None): self.render_log.write(text); self.render_log.flush()
        self.resident_buffer+=text
        lines=self.resident_buffer.split('\n'); self.resident_buffer=lines.pop()[-65536:]
        for line in lines:
            if not line.startswith('kukkiri-resident: '):
                self._record_render_output(line+'\n')
                if line.strip() and self.render_worker is not None and not self.render_stopping:
                    self.status.setText(line[-240:])
                continue
            try: data=json.loads(line[len('kukkiri-resident: '):])
            except ValueError: continue
            if data.get('event')=='ready':
                self.resident_ready=True; self._send_resident_request(); continue
            if data.get('event')!='done': continue
            if self.render_worker is not None and data.get('id')==getattr(self,'render_run_id',None):
                self.resident_state=data.get('state','released')
                if data.get('error'): self.render_warnings.append(str(data['error']))
                self._render_finished(data.get('code',1))
            elif self.memory_busy and data.get('id')==getattr(self,'memory_request_id',None):
                self.memory_busy=False; self.resident_state=data.get('state','released')
                self.status.setText(str(data.get('error') or tr('Restoration weights moved to system RAM. The next render reloads them to GPU.')))
                self._model_memory_details()

    def _resident_exit(self,process,code):
        if process is not self.restoration_worker: return
        self._resident_read()
        if self.render_worker is process: self._render_finished(1)
        self.restoration_worker=None; self.resident_pending=None; self.resident_ready=False
        self.resident_state='released'; self.memory_busy=False
        process.deleteLater(); self._model_memory_details()

    def _models_to_cpu(self):
        if self._busy() or self.render_worker is not None: return
        process=self.restoration_worker or self.warm_worker
        if process is None: return
        self.memory_request_id=uuid.uuid4().hex; self.memory_busy=True
        payload=(json.dumps({'id':self.memory_request_id,'action':'cpu'})+'\n').encode('utf-8')
        self.status.setText(tr('Moving model weights to system RAM…'))
        self._model_memory_details()
        process.write(payload)

    def _release_restoration_worker(self):
        if self.restoration_worker is not None:
            process=self.restoration_worker
            process.kill(); process.waitForFinished(5000)
            self._resident_exit(process,1)

    def _release_all_models(self):
        if self.worker is not None or self.render_worker is not None: return
        self._release_warm_detector(); self._release_restoration_worker()
        self.status.setText(tr('Model workers released from GPU and system RAM.'))
        self._model_memory_details()

    def _render_span(self):
        """The inclusive frames A..B; unset marks are the review period start / end."""
        return (self.first_frame if self.mark_a is None else self.mark_a,
                self.stop_frame-1 if self.mark_b is None else self.mark_b)

    def _set_marks(self,a,b):
        if self.render_worker is not None:
            self._sync_marks()  # Undo a drag: A–B belongs to the running render.
            self.status.setText(tr('A–B is locked while rendering. Stop the render to change it.'))
            return
        clamp=lambda f:None if f is None else max(self.first_frame,min(self.stop_frame-1,int(f)))
        a,b=clamp(a),clamp(b)
        if a is not None and b is not None and a>b: a,b=b,a
        changed=(a,b)!=(self.mark_a,self.mark_b)
        self.mark_a,self.mark_b=a,b
        self._sync_marks()
        if changed: self._queue_cache_timeline()

    def _mark_here(self,which):
        """I / O: set A or B at the playhead; one past the other clears the other."""
        a,b=self.mark_a,self.mark_b
        if which=='a': a=self.fi; b=None if b is not None and b<a else b
        else: b=self.fi; a=None if a is not None and a>b else a
        self._set_marks(a,b)

    def _mark_boxes_changed(self,*unused):
        a,b=self.mark_a_box.value(),self.mark_b_box.value()
        self._set_marks(None if a<self.first_frame else a,None if b<self.first_frame else b)

    def _sync_marks(self):
        if not hasattr(self,'mark_a_box'): return
        locked=self.render_worker is not None
        self.tracks.set_marks(self.mark_a,self.mark_b,locked)
        for box,value in ((self.mark_a_box,self.mark_a),(self.mark_b_box,self.mark_b)):
            box.blockSignals(True); box.setValue(box.minimum() if value is None else value); box.blockSignals(False)
            box.setEnabled(not locked)
        marked=self.mark_a is not None or self.mark_b is not None
        self.mark_clear.setEnabled(not locked and marked)
        a,b=self.render_range if locked and self.render_range else self._render_span()
        self.render_start.setText(tr('Render A–B (frames {a}–{b})',a=a,b=b) if marked
                                  else tr('Render review period (frames {a}–{b})',a=a,b=b))

    def _ruler_menu(self,position,frame):
        locked=self.render_worker is not None
        marked=self.mark_a is not None or self.mark_b is not None
        menu=QMenu(self)
        set_a=menu.addAction(tr('Set A here')+'\tI'); set_b=menu.addAction(tr('Set B here')+'\tO')
        clear=menu.addAction(tr('Clear A–B')); menu.addSeparator()
        zoom=menu.addAction(tr('Zoom to A–B'))
        render=menu.addAction(tr('Render A–B') if marked else tr('Render review period'))
        for action in (set_a,set_b): action.setEnabled(not locked)
        clear.setEnabled(not locked and marked); zoom.setEnabled(marked)
        render.setEnabled(not locked and self.render_options is not None and not self._busy())
        chosen=menu.exec(position)
        if chosen is set_a: self._set_marks(frame,self.mark_b if self.mark_b is None or self.mark_b>=frame else None)
        elif chosen is set_b: self._set_marks(self.mark_a if self.mark_a is None or self.mark_a<=frame else None,frame)
        elif chosen is clear: self._set_marks(None,None)
        elif chosen is zoom: self.tracks.show_range(*self._render_span())
        elif chosen is render: self._render_review()

    def _render_review(self):
        if self._busy() or self.render_worker is not None or self.render_options is None: return
        a,b=self._render_span()
        self.render_range=(a,b); self.render_target=b
        self.render_samples=[]; self.render_started=time.monotonic()
        self.render_warnings=[]; self.render_output_tail=''
        self._release_warm_detector()
        self.timer.stop(); self.canvas.finish_stroke()
        try:
            from kukkiri import render_preview,health
            # Render a snapshot of the edits. The mask file itself is only
            # written by Save, so Cancel can still discard everything.
            self.render_temp=tempfile.TemporaryDirectory(prefix='kukkiri_review_render_')
            directory=Path(self.render_temp.name)
            snapshot=directory/(self.src.stem+kproject.MASK_SUFFIX)
            def save():
                masks.save(self.project,snapshot,_checked_masks=self._checked_masks())
                return render_preview.mask_digest(self.project)
            self.preview_project_digest=run_project_io(self,save,'Preparing masks for rendering…')
            self._preview_digest_initialized=True
            self.render_run_id=uuid.uuid4().hex; self.render_stopping=False
            self.render_stop_path=directory/'stop-requested'
            self.render_log_path=health.log_dir()/f'review-render-{self.render_run_id}.log'
            self.render_log_path.parent.mkdir(parents=True,exist_ok=True)
            self.render_log=self.render_log_path.open('w',encoding='utf-8')
            args=['-m','kukkiri','restore',str(self.read_src),'-o',str(directory/'review.mp4'),
                  '--mask-project',str(snapshot),*self.render_options,'--mask-padding',str(self.mask_padding.value()),
                  '--no-checkpoints',
                  '--start',str(a/self.project['fps']),
                  '--duration',str((b+1-a)/self.project['fps'])]
            self.render_log.write(' '.join(args)+'\n'); self.render_log.flush()
            self.render_warm=self.keep_restoration_warm.isChecked()
            if not self.render_warm:
                self.render_worker=QProcess(self)
                env=QProcessEnvironment.systemEnvironment()
                env.insert('KUKKIRI_REVIEW_PREVIEW_RUN',self.render_run_id)
                env.insert('KUKKIRI_REVIEW_STOP_FILE',str(self.render_stop_path))
                env.insert('KUKKIRI_SPLIT','0')
                env.insert('PYTHONWARNINGS','ignore')
                self.render_worker.setProcessEnvironment(env)
                self.render_worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
                self.render_worker.readyReadStandardOutput.connect(self._render_read)
                self.render_worker.finished.connect(self._render_finished)
                self.render_worker.errorOccurred.connect(self._render_error)
            # Editing continues: the render reads its own mask snapshot. Only
            # what would compete for the GPU or swap the project waits.
            self.render_start.setEnabled(False); self.render_stop.setEnabled(True)
            self._render_disabled=[]
            for widget in (self.project_group,self.detect,self.detect_group):
                self._render_disabled.append((widget,widget.isEnabled())); widget.setEnabled(False)
            self.preview_timer.start(); self.render_follow_timer.start(); self._anchor_details()
            self.model_memory.setEnabled(False)
            self._sync_marks(); self._update_render_progress()
            self.status.setText(tr('Rendering frames {a}–{b} in the background from the masks as they are now. Keep editing; later edits need another render.',a=a,b=b))
            if self.render_warm: self._request_resident_render(args)
            else: self.render_worker.start(os.environ.get('KUKKIRI_WORKER_PYTHON',sys.executable),args)
        except Exception as error:
            self.render_warnings.append(str(error)); self._render_finished(1)

    def _record_render_output(self,text):
        self.render_output_tail+=text
        lines=self.render_output_tail.replace('\r','\n').split('\n')
        self.render_output_tail=lines.pop()[-65536:]
        for line in lines:
            lower=line.lower()
            if any(token in lower for token in ('invalid index','unavailable','failed','traceback','error:','[error]')):
                warning=line.strip()[-500:]
                if warning and warning not in self.render_warnings:
                    self.render_warnings.append(warning)
                    self.render_warnings=self.render_warnings[-12:]

    def _render_read(self):
        if self.render_worker is None: return
        if self.render_warm: self._resident_read(); return
        text=bytes(self.render_worker.readAllStandardOutput()).decode(errors='replace')
        self._record_render_output(text)
        if getattr(self,'render_log',None): self.render_log.write(text); self.render_log.flush()
        lines=text.replace('\r','\n').strip().splitlines()
        if lines and not self.render_stopping: self.status.setText(lines[-1][-240:])

    def _render_error(self,error):
        if error==QProcess.ProcessError.FailedToStart: self._render_finished(1)

    def _poll_render(self):
        self._load_preview_runs(preferred=getattr(self,'render_run_id',None))
        self._update_render_progress()

    def _render_done_frames(self):
        """(done, total) processing frames of the running render, or None before its first frame."""
        run=next((r for r in self.preview_runs if r['run']==getattr(self,'render_run_id',None)),None)
        if run is None or run.get('first') is None or run['latest']<0: return None
        a,b=self.render_range
        total=max(1,math.ceil((b+1-a)/run['step']-1e-6))
        return min(total,run['latest']-run['first']+1),total

    def _update_render_progress(self):
        if not hasattr(self,'render_bar'): return
        if self.render_worker is None or self.render_range is None:
            self.render_bar.setVisible(False); return
        self.render_bar.setVisible(True); self.render_bar_stop.setEnabled(not self.render_stopping)
        a,b=self.render_range
        now=time.monotonic()
        clock=lambda seconds:f'{int(seconds)//60}:{int(seconds)%60:02d}'
        elapsed=clock(now-getattr(self,'render_started',now))
        progress=self._render_done_frames()
        head=tr('Stopping after the current AI batch') if self.render_stopping else tr('Rendering A–B {a}–{b}',a=a,b=b)
        if progress is None:
            self.render_progress.setRange(0,0)
            text=tr('{head}: starting (models, cached AI clips) · {elapsed}',head=head,elapsed=elapsed)
        else:
            done,total=progress
            self.render_samples.append((now,done))
            # Rate over the last few seconds, like the export progress.
            while len(self.render_samples)>2 and now-self.render_samples[1][0]>=8: self.render_samples.pop(0)
            t0,d0=self.render_samples[0]
            rate=(done-d0)/(now-t0) if now-t0>=1 else None
            self.render_progress.setRange(0,total); self.render_progress.setValue(done)
            text=tr('{head}: {done}/{total} frames ({percent}%) · {elapsed}',head=head,done=done,total=total,
                    percent=round(100*done/total),elapsed=elapsed)
            if rate:
                text+=' · '+tr('{fps:.1f} fps',fps=rate)
                if done<total: text+=' · '+tr('{eta} left',eta=clock((total-done)/rate))
        self.render_progress_label.setText(text)

    def _advance_render_preview(self):
        run=self._selected_preview()
        if self.render_worker is not None and self.render_follow.isChecked() and run is not None and run['run']==self.render_run_id:
            latest=int(math.floor(run['offset']+run['latest']*run['step']+1e-6))
            first=int(math.floor(run['offset']+(run.get('first') or 0)*run['step']+1e-6))
            frame=max(self.fi+1,first)
            if frame<=latest: self.timeline.setValue(min(self.stop_frame-1,max(self.first_frame,frame)))

    def _stop_review_render(self):
        if self.render_worker is None or self.render_stopping: return
        self.render_stop_path.touch(); self.render_stopping=True
        self.render_stop.setEnabled(False); self._update_render_progress()
        self.status.setText(tr('Stopping after the current AI batch; completed preview frames and cache will be kept.'))

    def _render_finished(self,code,*unused):
        self._render_read(); self.preview_timer.stop(); self.render_follow_timer.stop()
        self._record_render_output('\n')
        worker,self.render_worker=self.render_worker,None
        if worker is not None and not self.render_warm: worker.deleteLater()
        if getattr(self,'render_log',None): self.render_log.close(); self.render_log=None
        if self.render_temp is not None: self.render_temp.cleanup(); self.render_temp=None
        self.render_stop.setEnabled(False); self._update_render_progress()
        for widget,enabled in getattr(self,'_render_disabled',[]): widget.setEnabled(enabled)
        self._render_disabled=[]
        self.model_memory.setEnabled(True); self._model_memory_details()
        self.render_start.setEnabled(self.render_options is not None)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(True)
        self._load_preview_runs(preferred=getattr(self,'render_run_id',None))
        run=self._selected_preview()
        if code==0 and not self.render_stopping:
            target=getattr(self,'render_target',self.fi)
            from kukkiri.render_preview import read_frame
            if run is None or run['run']!=getattr(self,'render_run_id',None) or read_frame(self.read_src,run,target) is None:
                self.render_warnings.append(tr('The requested end frame is missing from the rendered preview. See the render log.'))
            elif self.render_follow.isChecked():
                self.timeline.setValue(target)
        self._refresh()
        message=tr('Review render stopped; completed frames are available.') if self.render_stopping else (
            tr('Review render complete. Switch source / rendered result to compare.') if code==0 else tr('Review render failed. Completed frames remain available.'))
        if self.render_warnings:
            message=tr('Review render finished with warnings; check before using the result.') if code==0 else message
            message+='\n'+self.render_warnings[-1]
        self.status.setText(message+' '+str(getattr(self,'render_log_path','')))
        self.status.setToolTip('\n'.join(self.render_warnings))
        self._sync_marks()
        self._queue_cache_timeline()
        if self.close_after_render is not None:
            result,self.close_after_render=self.close_after_render,None
            QTimer.singleShot(0,lambda:self.done(result))

    def _region(self):
        return next((r for r in self.project["regions"] if r["id"] == self.current_id), None)

    def _show_task(self,key):
        if not hasattr(self,'task_tabs'): return
        self.task_tabs.setCurrentIndex(self.task_pages[key])
        step='detect' if key in ('detect','project') else 'render' if key=='render' else 'edit'
        if step=='edit': self._last_edit_page=key
        if hasattr(self,'step_buttons'): self.step_buttons[step].setChecked(True)
        if hasattr(self,'edit_nav'):
            self.edit_nav.setVisible(step=='edit')
            if key in self.edit_nav_buttons: self.edit_nav_buttons[key].setChecked(True)

    def _show_step(self,step):
        self._show_task({'detect':'detect','render':'render'}.get(step,getattr(self,'_last_edit_page','objects')))

    def _sync_tool_rail(self,*_):
        if not hasattr(self,'tool_buttons'): return
        button=self.tool_buttons.button(self.tool.currentIndex())
        if button is not None: button.setChecked(True)
        self.tool_hint.setText(self.tool.currentText())
        painting=self.tool.currentData() in ('paint','erase')
        self.brush_label.setEnabled(painting)

    @property
    def dirty(self):
        return self.__dict__.get('_dirty_state',False)

    @dirty.setter
    def dirty(self,value):
        self.__dict__['_dirty_state']=value
        self._update_dirty_label()

    def _update_dirty_label(self):
        if not hasattr(self,'dirty_label'): return
        dirty=self.dirty
        self.dirty_label.setText(tr('Unsaved changes') if dirty else '')
        cancel=self.buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel.setText(tr('Cancel') if dirty else tr('Close'))

    def _confirm(self,text):
        return QMessageBox.question(self,tr("Review and edit masks"),text)==QMessageBox.StandardButton.Yes

    def _confirm_delete_region(self):
        region=self._region()
        if region is None: return
        oid=region.get("object_id")
        count=sum(1 for r in self.project["regions"] if oid and r.get("object_id")==oid)
        if count>1 and not self._confirm(tr("Delete this object and all {count} of its regions? Undo is available.",count=count)):
            return
        self._delete_region()

    def _show_shortcuts(self):
        rows=((tr('Frames'),None),('A / ←',tr('Previous frame')),('D / →',tr('Next frame')),
              ('Shift+A / Shift+←',tr('Back 10 frames')),('Shift+D / Shift+→',tr('Forward 10 frames')),
              ('J / L',tr('Previous / next key of the selected object')),
              (', / .',tr('Where the selected object appears / disappears')),('Space',tr('Play / pause')),
              (tr('Tools'),None),('V',tr('Select and move: drag a vertex to reshape, drag inside to move')),('T',tr('Move / resize mask')),
              ('R',tr('Draw rectangle')),('P',tr('Draw polygon')),('B',tr('Paint mask')),('E',tr('Erase mask')),('[ / ]',tr('Smaller / larger brush')),
              ('Ctrl+Wheel',tr('Brush diameter')),
              (tr('Editing'),None),('K',tr('Add or update a motion key')),('F',tr('Carry forward')),('Shift+F',tr('Carry back')),
              ('Delete',tr("Delete the selected key, the selected timeline frames, or the selected object's masks in the run at the playhead")),
              ('Shift+Delete',tr('Delete the runs connected to the selected timeline frames, or the whole selected object')),('Ctrl+Z',tr('Undo')),('Ctrl+Y / Ctrl+Shift+Z',tr('Redo')),
              ('Esc',tr('Cancel the current drag, clear the timeline selection, or deselect the object')),('Tab / Shift+Tab',tr('Next / previous object while painting')),
              (tr('Object tracks'),None),(tr('Click / drag'),tr('Move the playhead and select the object / select a range of frames')),
              (tr('Ctrl+click / Shift+click'),tr('Add or remove a frame / select a range from the last click')),
              (tr('Double-click'),tr('Select the connected run; on the ruler, show the whole timeline')),
              ('Ctrl+wheel / Shift+wheel',tr('Zoom / scroll the timeline')),
              (tr('Middle-drag'),tr('Move a zoomed timeline; drag the divider above the playback bar to make it taller')),
              ('I / O',tr('Set render mark A / B at the playhead')),
              (tr('Right-click the ruler'),tr('Set, clear or zoom to A–B; render A–B')),
              (tr('View'),None),(tr('Wheel'),tr('Zoom at the cursor')),(tr('Right- or middle-drag'),tr('Pan')),
              ('Alt+'+tr('Right-drag'),tr('Erase temporarily')))
        dialog=QDialog(self); dialog.setWindowTitle(tr('Keyboard shortcuts'))
        grid=QGridLayout(dialog); grid.setContentsMargins(20,16,20,16); grid.setHorizontalSpacing(24); grid.setVerticalSpacing(5)
        from kukkiri.ui_theme import set_role
        for row,(key,text) in enumerate(rows):
            if text is None:
                heading=set_role(QLabel(key),'eyebrow'); heading.setContentsMargins(0,10 if row else 0,0,2)
                grid.addWidget(heading,row,0,1,2); continue
            grid.addWidget(set_role(QLabel(key),'mono'),row,0); grid.addWidget(QLabel(text),row,1)
        close=QDialogButtonBox(QDialogButtonBox.StandardButton.Close); close.rejected.connect(dialog.reject)
        grid.addWidget(close,len(rows),0,1,2)
        dialog.exec()

    def _preview_padding(self,value):
        self.canvas.mask_padding=value
        self.canvas._export_cache=None
        self.export_preview.setChecked(True)
        self.canvas.update()
        self._queue_cache_timeline()

    def _sync_project_choices(self):
        prefix=self.src.stem+"."
        paths={self.project_path.resolve()}
        paths.update(getattr(self,"known_project_paths",set()))
        paths.update(p.resolve() for p in kproject.mask_dir(self.src).glob("*.kukkiri-masks.json") if p.name.startswith(prefix))
        self.known_project_paths=paths
        self.project_choices.blockSignals(True); self.project_choices.clear()
        for path in sorted(paths,key=lambda p:p.name.lower()):
            self.project_choices.addItem(path.name,str(path))
            self.project_choices.setItemData(self.project_choices.count()-1,str(path),Qt.ItemDataRole.ToolTipRole)
        self.project_choices.setCurrentIndex(max(0,self.project_choices.findData(str(self.project_path.resolve()))))
        self.project_choices.blockSignals(False)
        self.project_location.setText(tr("Active mask file: {name}",name=self.project_path.name))
        self.project_location.setToolTip(str(self.project_path))

    def _choose_variant(self,index):
        path=self.project_choices.itemData(index)
        if path and Path(path).resolve()!=self.project_path.resolve(): self._open_project_path(path)
        self._sync_project_choices()

    def _save_as(self):
        if self._busy(): return
        self.timer.stop()
        self.canvas.finish_stroke()
        suggested=masks.variant_path(self.src,self.detector_controls.backend.currentData())
        path,_=QFileDialog.getSaveFileName(self,tr("Save mask project as…"),str(suggested),"Mask projects (*.json)")
        if not path: return
        try:
            run_project_io(self,lambda:masks.save(self.project,Path(path),_checked_masks=self._checked_masks()),"Saving mask project…")
            self.project_path=Path(path)
            self.dirty=False
            self._sync_project_choices()
            self.status.setText(tr("Mask variant saved. Save/close to attach this file to the queue."))
        except Exception as error: QMessageBox.warning(self,tr("Review and edit masks"),str(error))

    def _motion_key(self,*,seed_navigation=True):
        if self._busy(): return
        self.timer.stop()
        self.canvas.finish_stroke()
        region=self._motion_region()
        if region is None: return
        if not seed_navigation and region.get("motion_keys"): return
        try:
            project=self._snapshot()
            target=next(r for r in project["regions"] if r["id"]==region["id"])
            if seed_navigation and not target.get("motion_keys") and self.navigation_source:
                source_id,origin=self.navigation_source
                source=next((r for r in project["regions"] if r["id"]==source_id),None)
                same=source_id==target["id"] or (source is not None and source.get("object_track") and target.get("object_track") and source["object_id"]==target["object_id"])
                if same and origin!=self.fi:
                    self._capture_motion_key(project,target,origin)
            self._capture_motion_key(project,target,self.fi)
            if target.get("object_track"):
                from kukkiri.mask_objects import set_hidden
                set_hidden(project,target["object_id"],self.fi,self.fi+1,False)
            self._remember('Set motion key')
            self.project,self.current_id,self.dirty=project,target["id"],True
            self.navigation_source=None
            self._list(); self._refresh()
            self.tool.setCurrentIndex(self.tool.findData("transform"))
            frames=sorted(map(int,target["motion_keys"]))
            name=target.get("object_name",target["id"])
            self.status.setText(tr("First motion key for {name}: frame {frame}. Seek to another frame and press K to add the next key.",name=name,frame=frames[0]) if len(frames)==1 else
                                tr("Motion key saved for {name}. Start {start}, end {end}; {count} keys.",name=name,start=frames[0],end=frames[-1],count=len(frames)))
        except ValueError as error: self.status.setText(tr(str(error)))

    def _motion_region(self):
        region=self._region()
        if region is None or not region.get("object_track"): return region
        parts=[r for r in self.project["regions"] if r.get("object_id")==region["object_id"] and r.get("motion_keys")]
        if region.get("motion_keys"): return region
        return min(parts,key=lambda r:min(abs(self.fi-int(f)) for f in r["motion_keys"]),default=self._object_region())

    def _capture_motion_key(self,project,target,frame):
        from kukkiri import mask_motion
        if target.get("object_track") and not target.get("motion_keys"):
            from kukkiri.mask_objects import hidden
            shape=masks.brush_shape(self.frame.shape[:2]); union=np.zeros(shape,bool)
            for part in project["regions"]:
                if part.get("object_id")!=target["object_id"] or not part["enabled"] or hidden(part,frame): continue
                det=masks.region_at(part,frame,self.frame.shape[:2])
                if det is not None: union|=cv2.resize(det.mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
            if not union.any(): raise ValueError("Select a region with a visible mask to start animation")
            correction=masks.carry_correction(target,frame,self.frame.shape[:2])
            mask_motion.set_mask(target,frame,union,self.frame.shape[:2],cuts=project["cuts"])
            masks.set_carry_correction(target,frame,*correction)
        else: mask_motion.add(target,frame,self.frame.shape[:2],cuts=project["cuts"])

    def _jump_key(self,direction):
        """J / L: previous or next key of the selected object (any kind shown on its lane)."""
        region=self._region()
        if region is None:
            self.status.setText(tr('Select an object to jump between its keys')); return
        parts=([r for r in self.project["regions"] if r.get("object_id")==region["object_id"]]
               if region.get("object_track") else [region])
        frames=sorted({f for r in parts for f,_kind in mask_tracks.key_frames(r,self.first_frame,self.stop_frame)})
        target=(max((f for f in frames if f<self.fi),default=None) if direction<0 else
                min((f for f in frames if f>self.fi),default=None))
        if target is None:
            self.status.setText(tr('No earlier key') if direction<0 else tr('No later key')); return
        self.timeline.setValue(target)

    def _jump_edge(self,direction):
        """, / .: previous or next frame where the selected object appears or is last seen.

        Landing where it appears presets the hidden interval to the end of
        that appearance, so a false detection is hidden with one click.
        """
        region=self._region()
        lane=next((l for l in getattr(self.tracks,'data',[]) if l["key"]==self._lane_key(region)),None) if region else None
        if lane is None:
            self.status.setText(tr('Select an object to jump between where it appears and disappears')); return
        found=mask_tracks.edges(lane["runs"])
        target=(max(((f,k) for f,k in found if f<self.fi),default=None) if direction<0 else
                min(((f,k) for f,k in found if f>self.fi),default=None))
        if target is None:
            self.status.setText(tr('No earlier appearance or disappearance') if direction<0 else tr('No later appearance or disappearance')); return
        frame,kind=target
        self.timeline.setValue(frame)
        if kind=="appear":
            end=next(b for a,b in lane["runs"] if a==frame)
            if region.get("object_track"): self.object_hide_end.setValue(end)
            self.status.setText(tr('Appears at frame {frame}, visible through {end} ({n} frames)',frame=frame,end=end,n=end-frame+1))
        else:
            self.status.setText(tr('Last seen at frame {frame}',frame=frame))

    def _seek_motion_key(self,direction):
        region=self._motion_region()
        if region is None: return
        frames=[int(f) for f in region.get("motion_keys",{}) if self.first_frame<=int(f)<self.stop_frame and direction*(int(f)-self.fi)>0]
        if frames:
            self.timer.stop()
            self.timeline.setValue(min(frames) if direction>0 else max(frames))

    def _motion_details(self,region):
        frames=sorted(map(int,region.get("motion_keys",{}))) if region is not None else []
        available=region is not None and not self._busy()
        self.motion_start.setEnabled(available and not frames)
        self.motion_add.setEnabled(available)
        self.motion_clear.setEnabled(available and bool(frames))
        self.motion_previous.setEnabled(available and any(self.first_frame<=f<self.fi for f in frames))
        self.motion_next.setEnabled(available and any(self.fi<f<self.stop_frame for f in frames))
        signature=(region["id"] if region else None,tuple(frames),self.first_frame,self.stop_frame)
        if getattr(self,"_motion_choices_signature",None)!=signature:
            self.motion_key_choices.blockSignals(True)
            self.motion_key_choices.clear()
            for frame in frames:
                if not self.first_frame<=frame<self.stop_frame: continue
                kind=("Start key" if frame==frames[0] else "End key" if frame==frames[-1] else "Intermediate key")
                self.motion_key_choices.addItem(tr("{kind}: frame {frame} ({time:.3f}s)",kind=tr(kind),frame=frame,time=frame/self.project["fps"]),frame)
            self.motion_key_choices.blockSignals(False)
            self._motion_choices_signature=signature
        self.motion_key_choices.blockSignals(True)
        self.motion_key_choices.setCurrentIndex(self.motion_key_choices.findData(self.fi))
        self.motion_key_choices.blockSignals(False)
        self.motion_key_choices.setEnabled(available and self.motion_key_choices.count()>0)
        if not frames:
            self.motion_info.setText(tr("Select a mask, then Start key here or K."))
            return
        first,last=frames[0],frames[-1]
        name=region.get("object_name",f"R{next(i for i,r in enumerate(self.project['regions'],1) if r['id']==region['id'])}")
        summary=tr("{name}: start {start} → end {end} · {count} keys",name=name,start=first,end=last,count=len(frames))
        if len(frames)==1:
            state=tr("First key set. Seek to another frame and press K.")
        elif self.fi==first: state=tr("Current frame: start key")
        elif self.fi==last: state=tr("Current frame: end key")
        elif self.fi in frames: state=tr("Current frame: intermediate key")
        elif first<self.fi<last:
            a=max(f for f in frames if f<self.fi); b=min(f for f in frames if f>self.fi)
            state=tr("Generated between {start} and {end}; edit here to add a key.",start=a,end=b)
        else: state=tr("Outside the animation span. K adds an endpoint here.")
        self.motion_info.setText(summary+"\n"+state)

    def _clear_motion(self):
        if self._busy(): return
        region=self._motion_region()
        if region is None or not region.get("motion_keys"): return
        self.canvas.cancel_move()
        self._remember('Clear motion keys')
        from kukkiri.mask_motion import clear
        clear(region)
        self.current_id=region["id"]
        self.dirty=True
        self._list(); self._refresh()

    def _object_region(self):
        oid=self.object_combo.currentData()
        parts=[r for r in self.project["regions"] if r.get("object_id")==oid] if oid else []
        selected=self._region()
        if any(r.get('object_slot') for r in parts):
            current=[r for r in parts if r['start']<=self.fi<=r['end']]
            if current: return next((r for r in current if r is selected),current[0])
        if selected is not None and any(part is selected for part in parts) and selected.get("motion_keys"): return selected
        animated=[r for r in parts if r.get("motion_keys")]
        if animated: return min(animated,key=lambda r:min(abs(self.fi-int(f)) for f in r["motion_keys"]))
        return min(parts,key=lambda r:0 if r["start"]<=self.fi<=r["end"] else min(abs(self.fi-r["start"]),abs(self.fi-r["end"])),default=None)

    def _sync_objects(self):
        from kukkiri.mask_objects import objects
        current=self.object_combo.currentData()
        region=self._region()
        if region and region.get("object_track"): current=region["object_id"]
        self.object_combo.blockSignals(True)
        self.object_combo.clear()
        self.object_combo.addItem(tr("No object selected"),None)
        for oid,r in sorted(objects(self.project).items(),key=lambda item:item[1]["object_layer"]):
            from kukkiri.mask_objects import layer_ranks
            self.object_combo.addItem(f"{r['object_name']} · L{layer_ranks(self.project)[oid]}",oid)
        self.object_combo.setCurrentIndex(max(0,self.object_combo.findData(current)))
        self.object_combo.blockSignals(False)
        self._object_selected()

    def _object_selected(self,select=False):
        r=self._object_region()
        if select and r is not None:
            self.current_id=r["id"]
            self._select_id(r["id"])
            self._details()
            self._invalidate_continuity()
        self.object_gap.blockSignals(True)
        self.object_gap.setValue(r["object_gap_s"] if r else 5.)
        self.object_gap.blockSignals(False)
        self.object_rename.setText(r["object_name"] if r else "")
        self.object_rename.setEnabled(r is not None)
        self.object_rename_button.setEnabled(r is not None)
        from kukkiri.mask_objects import layer_ranks
        ranks=layer_ranks(self.project)
        self.object_layer.blockSignals(True); self.object_layer.setRange(1,max(1,len(ranks)))
        self.object_layer.setValue(ranks.get(r['object_id'],1) if r else 1)
        self.object_layer.blockSignals(False)
        for widget in (self.object_layer,self.object_back,self.object_split): widget.setEnabled(r is not None and not self._busy())
        for widget in (self.object_edit,self.object_redraw,self.object_link,self.object_gap,self.object_hide,self.object_show,self.object_front,self.object_hide_end):
            widget.setEnabled(r is not None)
        self.object_redraw.setEnabled(r is not None and not r.get("motion_keys"))
        self._object_history_details()
        if r is None: self.object_edit.setChecked(False)
        self._refresh()

    def _object_history_details(self):
        region=self._object_region()
        breaks=sorted({frame for part in self.project["regions"]
                       if region is not None and part.get("object_id")==region["object_id"]
                       for frame in part.get("history_breaks",[])})
        available=region is not None and not self._busy()
        self.object_history_start.setEnabled(available and self.fi not in breaks)
        self.object_history_remove.setEnabled(available and self.fi in breaks)
        self.object_history_label.setText(tr("Restoration resets: {frames}",frames=", ".join(map(str,breaks)))
                                          if breaks else tr("Restoration resets: none"))

    def _set_object_history(self,enabled):
        if self._busy(): return
        self.timer.stop()
        self.canvas.finish_stroke()
        region=self._object_region()
        if region is None: return
        current=any(self.fi in part.get("history_breaks",[]) for part in self.project["regions"]
                    if part.get("object_id")==region["object_id"])
        if current==enabled: return
        from kukkiri.mask_objects import set_history_break
        self._remember('Change object history')
        set_history_break(self.project,region["object_id"],self.fi,enabled)
        self.dirty=True
        self._list(); self._refresh()
        self.status.setText(tr("Restoration history reset at frame {frame}." if enabled else
                               "Removed restoration reset at frame {frame}.",frame=self.fi))

    def _rename_object(self):
        if self._busy(): return
        region=self._object_region()
        name=self.object_rename.text().strip()
        if region is None or not name or name==region["object_name"]: return
        self._remember('Rename object')
        for part in self.project["regions"]:
            if part.get("object_id")==region["object_id"]: part["object_name"]=name
        self.dirty=True
        self._list(); self._refresh()

    def _list_menu(self,position):
        item=self.regions.itemAt(position)
        if item is not None: self.regions.setCurrentItem(item)
        self._region_menu(self.regions.viewport().mapToGlobal(position))

    def _region_menu(self,position):
        if self._busy() or self._region() is None: return
        menu=QMenu(self)
        if mask_tracks.state_at(self.project,self._region(),self.fi)==mask_tracks.HIDDEN:
            action=menu.addAction(tr("Show again from this frame"))
            action.triggered.connect(self._show_hidden_here)
            menu.addSeparator()
        if self._region().get("object_track"):
            action=menu.addAction(tr("Rename object"))
            action.triggered.connect(self._rename_from_menu)
        action=menu.addAction(tr("Delete masks in this run (Delete)"))
        action.triggered.connect(self._delete_run)
        action=menu.addAction(tr("Delete whole object / region (Shift+Delete)"))
        action.triggered.connect(self._confirm_delete_region)
        menu.exec(position)
        menu.deleteLater()

    def _rename_from_menu(self):
        region=self._region()
        if region is None or not region.get("object_track"): return
        self.object_combo.setCurrentIndex(self.object_combo.findData(region["object_id"]))
        name,ok=QInputDialog.getText(self,tr("Rename object"),tr("Object name"),text=region["object_name"])
        if ok:
            self.object_rename.setText(name)
            self._rename_object()

    def _new_object(self):
        if self._busy(): return
        from kukkiri import mask_objects
        ids={i.data(Qt.ItemDataRole.UserRole) for i in self.regions.selectedItems()}
        sources=[r["id"] for r in self.project["regions"] if r["id"] in ids and not r.get("object_track")]
        try:
            project=self._snapshot()
            r=mask_objects.create(project,self.object_name.text(),self.first_frame,self.stop_frame,sources)
            if not sources: r["start"]=r["end"]=self.fi
            elif (seed:=masks.region_at(r,self.fi,self.frame.shape[:2])) is not None:
                shape=masks.brush_shape(self.frame.shape[:2])
                add=cv2.resize(seed.mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST)
                masks.set_brush(r,self.fi,add,np.zeros_like(add))
                r["brushes"][str(self.fi)]["replace_base"]=True
            self._remember('New object')
            self.project,self.current_id,self.dirty=project,r["id"],True
            self._list()
            self.object_edit.setChecked(True)
            self.tool.setCurrentIndex(self.tool.findData("paint"))
            self._refresh()
            self.status.setText(tr("Object created. Redraw its visible mask where detector objects overlap, and reuse its identity after hidden frames."))
        except ValueError as e: self.status.setText(tr(str(e)))

    def _link_object(self):
        if self._busy(): return
        self.timer.stop()
        self.canvas.finish_stroke()
        from kukkiri import mask_objects
        oid=self.object_combo.currentData()
        ids=[i.data(Qt.ItemDataRole.UserRole) for i in self.regions.selectedItems()]
        count=sum(r['id'] in ids and not r.get('object_track') for r in self.project['regions'])
        try:
            project=self._snapshot()
            r=run_project_io(self,lambda:mask_objects.link(project,oid,ids,self.first_frame,self.stop_frame),
                             'Linking regions into object…')
            self._remember('Link to object')
            self.project,self.current_id,self.dirty=project,r["id"],True
            self._list()
            self.object_edit.setChecked(True)
            if self.regions.currentItem() is not None: self.regions.scrollToItem(self.regions.currentItem())
            self._refresh()
            self.status.setText(tr("Linked {count} detector tracks into {name}. One editable object; separate source rows removed in this period. Missing/hidden frames stay empty. Undo is available.",count=count,name=r['object_name']))
        except ValueError as e: self.status.setText(tr(str(e)))

    def _redraw_object(self):
        if self._busy(): return
        r=self._object_region()
        if r is None: return
        if r.get("motion_keys"):
            self.status.setText(tr("For animated masks, use T to resize or paint to edit a key. Remove animation before clearing the whole silhouette."))
            return
        self._remember('Redraw object')
        add,erase=masks.brush_layers(None,self.fi,self.frame.shape[:2])
        r.get("frame_shapes",{}).pop(str(self.fi),None)
        masks.set_brush(r,self.fi,add,erase)
        r["brushes"][str(self.fi)]["replace_base"]=True
        from kukkiri.mask_objects import set_hidden
        set_hidden(self.project,r["object_id"],self.fi,self.fi+1,False)
        self.current_id,self.dirty=r["id"],True
        self._list()
        self.object_edit.setChecked(True)
        self.tool.setCurrentIndex(self.tool.findData("paint"))
        self._refresh()

    def _object_gap_changed(self,value):
        if self._busy(): return
        r=self._object_region()
        if r is None: return
        self._remember('Change object gap')
        for part in self.project["regions"]:
            if part.get("object_id")==r["object_id"]: part["object_gap_s"]=value
        self.dirty=True
        self._invalidate_continuity()

    def _object_visibility(self,hidden):
        if self._busy(): return
        r=self._object_region()
        if r is None: return
        from kukkiri.mask_objects import set_hidden
        self._remember('Change visibility')
        set_hidden(self.project,r["object_id"],self.fi,max(self.fi,self.object_hide_end.value())+1,hidden)
        self.dirty=True
        self._list()
        self._refresh()

    def _object_to_front(self):
        if self._busy(): return
        r=self._object_region()
        if r is None: return
        from kukkiri.mask_objects import objects
        self._object_layer_changed(len(objects(self.project)))

    def _object_layer_changed(self,position):
        if self._busy(): return
        r=self._object_region()
        if r is None: return
        from kukkiri.mask_objects import set_layer,layer_ranks
        if layer_ranks(self.project).get(r['object_id'])==position: return
        self.canvas.finish_stroke(); self._remember('Change layer')
        set_layer(self.project,r['object_id'],position)
        self.dirty=True; self._list(); self._refresh()

    def _split_object_islands(self):
        if self._busy(): return
        region=self._region()
        if region is None: return
        from kukkiri.mask_objects import split_islands
        project=self._snapshot()
        try: targets=split_islands(project,region['id'],self.fi)
        except ValueError as error: self.status.setText(tr(str(error))); return
        self.canvas.finish_stroke(); self._remember('Split object')
        self.project=project; self.dirty=True; self._list(); self._refresh()
        self.status.setText(tr('Separated {count} masks on this frame. Check their layers and carry or animate each object as needed.',count=len(targets)+1))

    def _invalidate_continuity(self):
        if self.continuity_closed:
            return
        self.continuity_revision+=1
        self.continuity_profile=self.continuity_bar.profile=None
        self.continuity_bar.update()
        if self.continuity_worker is not None:
            self.continuity_worker.requestInterruption()
        self.continuity_timer.start(100)
        self._continuity_text()

    def _queue_cache_timeline(self):
        if self.continuity_closed or not hasattr(self,'cache_timeline_label'): return
        if self.render_worker is not None:
            # The render is writing the cache; estimate again when it ends.
            self.timeline.set_cache_spans([])
            if self.render_options is not None:
                self.cache_timeline_label.setText(tr('AI cache estimate resumes after rendering'))
            return
        self.small_object_report=None
        self.small_object_error=None
        self._small_object_details()
        self.cache_timeline_label.setVisible(self.render_options is not None)
        self.cache_timeline_revision+=1
        self.timeline.set_cache_spans([])
        if self.cache_timeline_worker is not None:
            self.cache_timeline_worker.requestInterruption()
        if self.render_options is None:
            self.cache_timeline_label.setText('')
            return
        a,b=self._render_span()
        self.cache_timeline_label.setText(tr('Estimating AI cache for frames {a}–{b}…',a=a,b=b))
        self.cache_timeline_timer.start(650)

    def _launch_cache_timeline(self):
        if self.continuity_closed or self.render_options is None: return
        if self.cache_timeline_worker is not None: return
        self.cache_timeline_timer.stop()
        if self._busy() or self.render_worker is not None:
            self.cache_timeline_timer.start(650)
            return
        from kukkiri.cache_timeline import CacheTimelineWorker,settings
        try:
            cfg,weights=settings(self.render_options,self.read_src,self.weights,self.model,self.mask_padding.value())
            snapshot=masks.project_without_original(self._snapshot())
            snapshot['cuts']=list(snapshot.get('cuts',[]))
            a,b=self._render_span()
            # Boxes of unchanged detector samples (entries check identity, so
            # a stale entry is never used; the size bound only limits memory).
            if len(self.cache_bounds_memo)>2_000_000: self.cache_bounds_memo={}
            worker=CacheTimelineWorker(snapshot,self.read_src,weights,cfg,a,b+1,
                                       self.cache_timeline_revision,self,bounds_memo=self.cache_bounds_memo)
            self.cache_timeline_worker=worker
            worker.finished.connect(self._cache_timeline_done)
            worker.start()
        except Exception as error:
            self.cache_timeline_label.setText(tr('AI cache estimate unavailable'))
            self.cache_timeline_label.setToolTip(str(error)+'\n\n'+self.cache_timeline_help)
            self.small_object_error=str(error); self._small_object_details()

    def _cache_timeline_done(self):
        worker=self.cache_timeline_worker
        if worker is None: return
        self.cache_timeline_worker=None
        if not self.continuity_closed and worker.revision==self.cache_timeline_revision:
            if worker.result is not None:
                report,spans=worker.result
                self.small_object_report=(report,worker.first,worker.stop)
                self._small_object_details()
                self.timeline.set_cache_spans(spans)
                text=tr('AI cache {a}–{b}: green {reuse} · red {new} · yellow {unknown} · gray {plain}',
                        a=worker.first,b=worker.stop-1,reuse=report['estimated_reusable_frames'],
                        new=report['estimated_new_frames'],unknown=report['unknown_frames'],plain=report['passthrough_frames'])
                self.cache_timeline_label.setText(text)
                self.cache_timeline_label.setToolTip(text+'\n\n'+self.cache_timeline_help)
            elif worker.error:
                self.cache_timeline_label.setText(tr('AI cache estimate unavailable'))
                self.cache_timeline_label.setToolTip(worker.error+'\n\n'+self.cache_timeline_help)
                self.small_object_error=worker.error; self._small_object_details()
        elif not self.continuity_closed:
            self.cache_timeline_timer.start(0)
        worker.deleteLater()

    def _object_zoom_details(self):
        if not hasattr(self,'zoom_group'): return
        region=self._object_region()
        available=region is not None and not self._busy()
        self.zoom_object.setText(tr('Object: {name}',name=region['object_name']) if region else tr('Select a named object first.'))
        for widget in (self.zoom_start,self.zoom_end,self.zoom_set_start,self.zoom_set_end,self.zoom_factor,self.zoom_apply,self.zoom_ranges):
            widget.setEnabled(available)
        intervals=region.get('object_zoom_ranges',[]) if region else []
        signature=(region['object_id'] if region else None,tuple(map(tuple,intervals)))
        if signature!=getattr(self,'_zoom_signature',None):
            self._zoom_signature=signature
            previous=self.zoom_ranges.currentItem()
            selected=previous.data(Qt.ItemDataRole.UserRole) if previous else None
            self.zoom_ranges.blockSignals(True); self.zoom_ranges.clear()
            for interval in intervals:
                first,last,factor=interval
                item=QListWidgetItem(tr('Frames {first}–{last} · requested ×{factor:g}',first=first,last=last,factor=factor))
                item.setData(Qt.ItemDataRole.UserRole,list(interval)); self.zoom_ranges.addItem(item)
                if list(interval)==selected: self.zoom_ranges.setCurrentItem(item)
            self.zoom_ranges.blockSignals(False)
        self.zoom_remove.setEnabled(available and self.zoom_ranges.currentItem() is not None)

    def _choose_object_zoom(self,item):
        if item is not None:
            first,last,factor=item.data(Qt.ItemDataRole.UserRole)
            self.zoom_start.setValue(first); self.zoom_end.setValue(last)
            self.zoom_factor.setCurrentIndex(self.zoom_factor.findData(float(factor)))
        self.zoom_remove.setEnabled(item is not None and not self._busy())

    def _apply_object_zoom(self):
        if self._busy(): return
        region=self._object_region()
        if region is None: return
        first,last=self.zoom_start.value(),self.zoom_end.value()
        if first>last:
            self.status.setText(tr('The enlargement start must not be after its end.')); return
        from kukkiri.mask_objects import set_zoom_range
        self._remember('Add small-object zoom')
        set_zoom_range(self.project,region['object_id'],first,last,self.zoom_factor.currentData())
        self.dirty=True; self._list(); self._refresh()
        self.status.setText(tr('Object enlargement period saved in this project. Save masks and rerender to apply.'))

    def _remove_object_zoom(self):
        if self._busy(): return
        region=self._object_region(); item=self.zoom_ranges.currentItem()
        if region is None or item is None: return
        from kukkiri.mask_objects import remove_zoom_range
        self._remember('Remove small-object zoom')
        remove_zoom_range(self.project,region['object_id'],item.data(Qt.ItemDataRole.UserRole))
        self.dirty=True; self._list(); self._refresh()

    def _small_object_details(self):
        if not hasattr(self,'small_object_info'): return
        self.canvas.small_object_badges={}; self.canvas.small_object_badge_frame=self.fi
        region=self._region()
        text=tr('Select a mask to inspect small-object enhancement.')
        badge=None; detail=''
        if region is not None:
            if self.render_options is None: text=tr('Small-object enhancement: render settings unavailable.')
            elif '--small-object-boost' not in self.render_options and not region.get('object_zoom_ranges'):
                text=tr('Small-object enhancement: off. Enable it under Advanced in the main window, then reopen this editor.')
                badge=tr('Enhancement off')
            elif self.small_object_error:
                text=tr('Small-object enhancement: unable to inspect the plan. Hover for details.')
                detail=self.small_object_error
            elif self.small_object_report is None: text=tr('Small-object enhancement: calculating the current review plan…')
            else:
                report,first,stop=self.small_object_report
                frame=int(math.floor((self.fi-first)*report['processing_fps']/self.project['fps']+1e-6))
                oid=region.get('object_id') if region.get('object_track') else None
                jobs=[j for j in report['jobs'] if frame in j['spec']['frames'] and j.get('small_object')
                      and (j.get('object_id')==oid if oid else j.get('region_id')==region['id'])]
                if not first<=self.fi<stop or not jobs:
                    text=tr('No planned AI mask here: check enabled masks, visibility and the review range.')
                else:
                    enhanced=[j for j in jobs if j['small_object']['applied']]
                    if enhanced:
                        gain=max(j['small_object']['gain'] for j in enhanced)
                        badge=tr('Planned boost ×{gain:.2f}',gain=gain)
                        text=(tr('Part of the overlapping AI clips will be enhanced.') if len(enhanced)<len(jobs) else tr('Small-object enhancement will apply.'))
                        text+=' '+badge
                    else:
                        badge=tr('No boost')
                        reasons={'ltx':tr('This clip uses LTX; this enhancement applies only to the primary model.'),
                                 'large':tr('At least one frame in this AI clip reaches {limit:.0f} px on its longer object side.',limit=jobs[0]['small_object']['threshold']),
                                 'context':tr('Context, padding, lookback or source bounds leave no extra enlargement.'),
                                 'force_limited':tr('Forced enlargement is configured, but the complete object and required context already fill the native crop.'),
                                 'disabled':tr('Enhancement off')}
                        text=tr('Small-object enhancement will not apply.')+' '+reasons.get(jobs[0]['small_object']['reason'],'')
                    lines=[]
                    for job in jobs:
                        info=job['small_object']; i=job['spec']['frames'].index(frame)
                        w,h=info['target_sizes'][i]; scale=info['scale']; normal=info['normal_scale']
                        step=self.project['fps']/report['processing_fps']
                        a=first+math.floor(job['spec']['frames'][0]*step+1e-6)
                        b=first+math.floor(job['spec']['frames'][-1]*step+1e-6)
                        lines.append(tr('AI clip: source frames {first}–{last}, route {route}.',first=a,last=b,route=job['spec']['route']))
                        if info.get('requested',1)>1:
                            lines.append(tr('Requested ×{requested:g}; actual extra enlargement ×{gain:.2f}. The full object and context are retained.',requested=info['requested'],gain=info['gain']))
                        sampled=first+math.floor(frame*step+1e-6)
                        if sampled!=self.fi:
                            lines.append(tr('This source frame is represented by sampled frame {frame}; keep source FPS to process every frame separately.',frame=sampled))
                        lines.append(tr('Target at processing resolution: {w}×{h} px; model input: {iw:.0f}×{ih:.0f} px (normal {nw:.0f}×{nh:.0f}). Extra enlargement ×{gain:.2f}; largest side in clip {largest:.0f} px.',
                                        w=w,h=h,iw=w*scale,ih=h*scale,nw=w*normal,nh=h*normal,gain=info['gain'],largest=info['largest_side']))
                    detail='\n'.join(lines)
            if badge:
                key='object:'+region['object_id'] if region.get('object_track') else region['id']
                self.canvas.small_object_badges[key]=badge
        self.small_object_info.setText(text)
        self.small_object_info.setToolTip(text+'\n'+detail+'\n\n'+tr('This is the plan through the current cursor, not proof that an older render snapshot used these settings. Rerender after changing settings. A small current mask can share a clip with larger frames; hidden parts of an object still count in its full extent.'))
        self.canvas.update()

    def _launch_continuity(self):
        if self.continuity_closed:
            return
        if self.continuity_worker is not None:
            return  # Completion launches the newest revision after cancellation.
        if self._busy():
            self.continuity_timer.start(100)
            return
        region=self._region()
        if region is None:
            return
        project={k:self.project[k] for k in ("width","height","cuts","fps")}
        if region.get("object_track"):
            project["regions"]=[dict(r,**{k:dict(r.get(k,{})) for k in ("samples","brushes","frame_shapes")})
                                for r in self.project["regions"] if r.get("object_track")]
        snapshot=dict(region, **{k:dict(region.get(k,{})) for k in ("samples","brushes","frame_shapes","motion_keys")})
        cache=self.continuity_cache if region["id"]==self.continuity_cache_id else {}
        worker=ContinuityWorker(project,snapshot,self.first_frame,self.stop_frame,cache,self.continuity_revision,self)
        self.continuity_worker=worker
        worker.finished.connect(self._continuity_done)
        worker.start()

    def _continuity_done(self):
        worker=self.continuity_worker
        if worker is None:
            return
        self.continuity_worker=None
        if not self.continuity_closed and worker.revision==self.continuity_revision:
            if worker.error:
                self._set_continuity_hint(tr("Could not check mask continuity"),tr("Could not check mask continuity: {error}",error=worker.error))
            elif worker.result is not None:
                self.continuity_profile=self.continuity_bar.profile=worker.result
                self.continuity_cache_id=worker.result["id"]
                self.continuity_cache=worker.cache
                self._continuity_text()
                self.continuity_bar.update()
        elif not self.continuity_closed:
            self.continuity_timer.start(0)
        worker.deleteLater()

    def _set_continuity_hint(self,summary,detail):
        self.continuity_label.setText(summary)
        tip=detail+"\n\n"+self.continuity_help
        self.continuity_label.setToolTip(tip)
        self.continuity_bar.setToolTip(tip)

    def _continuity_text(self):
        region=self._region()
        if region is None:
            self._set_continuity_hint(tr("Select a region to inspect linked frames."),tr("Select a region to inspect linked frames. Ctrl-click boxes or list rows to select several for merging."))
            return
        name=f"R{next(i for i,r in enumerate(self.project['regions'],1) if r['id']==region['id'])}"
        tag=name+" · "+region['id']
        if region.get("object_track"): tag=region["object_name"]+" · "+tag
        data=self.continuity_profile
        if not region["enabled"]:
            text=tr("Excluded region: no restoration or smoothing history.")
        elif data is None or data["id"]!=region["id"]:
            text=tr("Checking mask continuity…")
        else:
            run=next(((a,b) for a,b in data["runs"] if a<=self.fi<=b),None)
            if run is None:
                text=tr("Frame {frame}: no mask here; history is interrupted.",frame=self.fi)
                link=next(((a,b) for a,b in data.get("memory_links",[]) if a<self.fi<b),None)
                if link:
                    text=tr("Hidden/no mask here. The same object can reconnect appearance from frame {before} to {after}; nothing is painted in the gap.",before=link[0],after=link[1])
            else:
                a,b=run
                text=tr("Linked masks: frames {start}–{end} ({begin:.3f}–{finish:.3f}s).",start=a,end=b,begin=a/self.project["fps"],finish=(b+1)/self.project["fps"])
                returning=next((previous for previous,later in data.get("memory_links",[]) if later==a),None)
                text+=" "+(tr("Object reappears: eligible to reuse appearance from frame {frame}.",frame=returning) if self.fi==a and returning is not None else
                            tr("Frame {frame}: history starts here.",frame=self.fi) if self.fi==a else
                            tr("Frame {frame}: eligible for previous-frame smoothing history.",frame=self.fi))
        summary=(tr("Linked frames: {start}–{end}",start=run[0],end=run[1]) if region['enabled'] and data is not None
                 and data['id']==region['id'] and run is not None else text)
        self._set_continuity_hint(region.get('object_name',name)+" · "+summary,tag+"\n"+text)

    def _checked_masks(self):
        """Mask payloads known to be valid (keyed by content), bounded in size."""
        checked=self.__dict__.setdefault('checked_masks',{})
        if len(checked)>2_000_000: checked.clear()
        return checked

    def _busy(self):
        # A review render runs from its own mask snapshot and does not block editing.
        return self.worker is not None or self.propagation_worker is not None or self.memory_busy

    def _snapshot(self):
        # Compressed automatic samples are immutable in this editor; share them
        # between undo states instead of copying every frame's mask.
        project = dict(self.project)
        project["regions"] = [dict(r, **{key: copy.deepcopy(r[key]) if key in ("keyframes","history_breaks","object_zoom_ranges") else dict(r[key])
                                       for key in ("keyframes", "frame_shapes", "brushes", "motion_keys","history_breaks","object_zoom_ranges") if key in r})
                              for r in self.project["regions"]]
        return project

    HISTORY_LIMIT=30

    def _remember(self,label="Edit"):
        """Store the state before an edit. ``label`` names the edit in the History page."""
        self.preview_project_digest=None
        self.anchor_recovery_preview=None
        self._queue_cache_timeline()
        meta={"label":label,"frame":self.fi,"object":None,"selected":self.current_id}
        self.edit_revision+=1
        self.undo_stack.append((self._snapshot(),meta))
        # Name the object once the edit has run: a new or renamed object only
        # exists, under its final name, after this call returns.
        QTimer.singleShot(0,lambda:self._name_history_step(meta))
        if len(self.undo_stack)>self.HISTORY_LIMIT:
            self.undo_stack=self.undo_stack[-self.HISTORY_LIMIT:]
            self.history_trimmed=True
        self.redo_stack.clear()
        self.undo_button.setEnabled(True)
        self.redo_button.setEnabled(False)
        self._refresh_history()

    def _restore_snapshot(self, project):
        self.edit_revision+=1
        self.preview_project_digest=None
        self.anchor_recovery_preview=None
        previous=self._region()
        self.project, self.dirty = project, True
        self._queue_cache_timeline()
        self.last_edit = None
        self.navigation_source = None
        if not any(r["id"] == self.current_id for r in project["regions"]):
            self.current_id = None
            self._keep_object_selected(previous)
        self.undo_button.setEnabled(bool(self.undo_stack))
        self.redo_button.setEnabled(bool(self.redo_stack))
        self._list()
        self._refresh()

    def _undo(self):
        self._history_go(len(self.undo_stack)-1)

    def _redo(self):
        self._history_go(len(self.undo_stack)+1)

    def _history_go(self,target):
        """Move to the state after ``target`` edits, undoing or redoing as many steps as needed."""
        target=max(0,min(target,len(self.undo_stack)+len(self.redo_stack)))
        if self._busy() or target==len(self.undo_stack):
            self._refresh_history()
            return
        self.canvas.finish_stroke()
        current=self._snapshot()
        selected=None
        while len(self.undo_stack)>target:
            state,meta=self.undo_stack.pop()
            self.redo_stack.append((current,meta)); current=state
            selected=meta.get("selected")  # Undo brings back the selection the edit started with.
        while len(self.undo_stack)<target:
            state,meta=self.redo_stack.pop()
            self.undo_stack.append((current,meta)); current=state
            selected=None
        if selected is not None and any(r["id"]==selected for r in current["regions"]):
            self.current_id=selected
        self._restore_snapshot(current)
        self._refresh_history()

    def _name_history_step(self,meta):
        try:
            region=self._region()
            meta["object"]=region.get("object_name") if region is not None and region.get("object_track") else None
            self._refresh_history()
        except RuntimeError:
            pass  # The editor closed before the event loop ran.

    def _refresh_history(self):
        """Show every edit, oldest first; the current state is selected and undone edits are dimmed."""
        if not hasattr(self,'history_list'): return
        from kukkiri.ui_theme import color
        rows=[(tr("Earlier edits") if getattr(self,'history_trimmed',False) else tr("Opened"),None)]
        rows+=[(meta,True) for _state,meta in self.undo_stack]
        rows+=[(meta,False) for _state,meta in reversed(self.redo_stack)]
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for index,(meta,done) in enumerate(rows):
            if done is None: text=meta
            else:
                text=tr(meta["label"])+"  ·  "+tr("frame {frame}",frame=meta["frame"])
                if meta.get("object"): text+="  ·  "+meta["object"]
            item=QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole,index)
            if done is False:
                item.setForeground(color("faint"))
                item.setToolTip(tr("Undone. Click to redo up to here; a new edit discards it."))
            else:
                item.setToolTip(tr("Click to go back to the state after this step."))
            self.history_list.addItem(item)
        self.history_list.setCurrentRow(len(self.undo_stack))
        self.history_list.blockSignals(False)
        self.history_list.scrollToItem(self.history_list.currentItem())

    def _list(self):
        self.regions.blockSignals(True)
        self.regions.clear()
        slot_parts={}
        for region in self.project['regions']:
            if region.get('object_slot') and region['end']>=self.first_frame and region['start']<self.stop_frame:
                slot_parts.setdefault(region['object_id'],[]).append(region)
        representatives={}
        for oid,parts in slot_parts.items():
            representatives[oid]=next((r for r in parts if r['start']<=self.fi<=r['end']),parts[0])
            if any(r['id']==self.current_id for r in parts): self.current_id=representatives[oid]['id']
        for number, region in enumerate(self.project["regions"], 1):
            if region["end"] < self.first_frame or region["start"] >= self.stop_frame:
                continue
            if region.get('object_slot') and region is not representatives.get(region['object_id']): continue
            label = tr({"mosaic": "Mosaic", "face": "Face detection", "manual": "Manual mask"}.get(region["label"], region["label"]))
            text = f"R{number} · {region['id']} · {label} · {region['start']}–{region['end']}"
            if region.get("object_track"):
                text=f"{self.canvas.region_annotation(region,self.project)} · {region['start']}–{region['end']}"
                if region.get('object_slot'):
                    parts=slot_parts[region['object_id']]
                    text=f"{self.canvas.region_annotation(region,self.project)} · {min(p['start'] for p in parts)}–{max(p['end'] for p in parts)}"
            sample = region.get("samples", {}).get(str(self.fi))
            if sample:
                text += f" · {sample.get('score', 1):.0%}"
            item = QListWidgetItem(text)
            if region.get('object_track'):
                item.setToolTip(tr('Object: {name}. R{number} is a region label; this object keeps the same identity across frames.',
                                   name=region['object_name'],number=number))
            else:
                item.setToolTip(tr('Independent region. Link its tracks into a named object to share identity across frames.'))
            item.setData(Qt.ItemDataRole.UserRole, region["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if region["enabled"] else Qt.CheckState.Unchecked)
            self.regions.addItem(item)
            if region["id"] == self.current_id:
                self.regions.setCurrentItem(item)
        self.regions.blockSignals(False)
        self._update_frame_states()
        self._update_tracks()
        self._sync_objects()
        self._details()
        self._update_merge_selection()
        self._invalidate_continuity()

    def _update_frame_states(self):
        """Mark each list entry as visible, hidden or absent on the current frame."""
        if not hasattr(self,'regions'): return
        by_id={r["id"]:r for r in self.project["regions"]}
        only_here=hasattr(self,'frame_only') and self.frame_only.isChecked()
        self.regions.blockSignals(True)
        for i in range(self.regions.count()):
            item=self.regions.item(i)
            region=by_id.get(item.data(Qt.ItemDataRole.UserRole))
            if region is None: continue
            state=mask_tracks.state_at(self.project,region,self.fi)
            rgb=tuple(region.get("object_color") or mask_tracks.DEFAULT_COLOR) if region.get("object_track") else mask_tracks.DEFAULT_COLOR
            item.setIcon(mask_tracks.state_icon(state,rgb))
            item.setForeground(theme_color("text") if state==mask_tracks.VISIBLE else
                               theme_color("text2") if state==mask_tracks.HIDDEN else theme_color("faint"))
            base=item.data(Qt.ItemDataRole.UserRole+2)
            if base is None:
                base=item.toolTip(); item.setData(Qt.ItemDataRole.UserRole+2,base)
            item.setToolTip(tr(mask_tracks.STATE_TEXT[state])+"\n\n"+base)
            item.setHidden(only_here and state not in (mask_tracks.VISIBLE,mask_tracks.HIDDEN))
        self.regions.blockSignals(False)

    def _lane_key(self,region):
        if region is None: return None
        return region["object_id"] if region.get("object_track") else mask_tracks.UNASSIGNED

    def _update_tracks(self):
        if not hasattr(self,'tracks'): return
        self.tracks.set_lanes(mask_tracks.lanes(self.project,self.first_frame,self.stop_frame),
                              self.first_frame,self.stop_frame,self.project["fps"])
        self.tracks.set_frame(self.fi)
        self.tracks.set_selected(self._lane_key(self._region()))
        # At least a few lanes; the rest when the timeline is dragged taller.
        self.track_scroll.setMinimumHeight(min(self.tracks.minimumHeight()+2,self.track_maximum))
        self.track_scroll.setMaximumHeight(self.tracks.minimumHeight()+2)

    TRACK_BAR_SCALE=10  # Scroll steps per frame, so short zoomed views still scroll smoothly.

    def _sync_track_bar(self,view0,view1):
        if not hasattr(self,'track_bar'): return
        bar=self.track_bar
        zoomed=self.tracks.zoomed()
        if bar.isVisibleTo(self)!=zoomed: bar.setVisible(zoomed)
        if not zoomed: return
        scale=self.TRACK_BAR_SCALE
        span=view1-view0
        bar.blockSignals(True)
        bar.setRange(0,max(0,round((self.stop_frame-1-self.first_frame-span)*scale)))
        bar.setPageStep(max(1,round(span*scale))); bar.setSingleStep(max(1,round(span*scale/20)))
        bar.setValue(round((view0-self.first_frame)*scale))
        bar.blockSignals(False)

    def _track_selected(self,key,frame):
        """A click on a lane selects that object (or the unassigned region under the click)."""
        lane=next((l for l in self.tracks.data if l["key"]==key),None)
        if lane is None: return
        parts=[r for r in self.project["regions"] if r["id"] in lane["region_ids"]]
        here=[r for r in parts if mask_tracks.has_mask(r,frame)]
        target=(here or parts or [None])[0]
        if target is None or (self._region() is not None and self._lane_key(self._region())==key and key!=mask_tracks.UNASSIGNED):
            return
        self.current_id=target["id"]
        self._list()
        self._follow_selected_object()
        self._refresh()

    def _show_hidden_here(self):
        """Bring a hidden object back from this frame to the end of its hidden span."""
        region=self._region()
        if self._busy() or region is None or not region.get("object_track"): return
        span=next(((a,b) for a,b in region.get("hidden_ranges",[]) if a<=self.fi<=b),None)
        if span is None: return
        from kukkiri.mask_objects import set_hidden
        self._remember('Show again')
        set_hidden(self.project,region["object_id"],self.fi,span[1]+1,False)
        self.dirty=True
        self._list()
        self._refresh()

    def _details(self):
        region = self._region()
        self.keys.clear()
        for box, key in ((self.start, "start"), (self.end, "end")):
            box.blockSignals(True)
            box.setEnabled(region is not None)
            box.setValue(region[key] if region else self.fi)
            box.blockSignals(False)
        if region:
            from kukkiri.mask_motion import active
            motion_frames=sorted(map(int,region.get("motion_keys",{})))
            for frame in motion_frames:
                if not self.first_frame<=frame<self.stop_frame: continue
                kind=("Start key" if frame==motion_frames[0] else "End key" if frame==motion_frames[-1] else "Intermediate key")
                item=QListWidgetItem(tr("{kind}: frame {frame} ({time:.3f}s)",kind=tr(kind),frame=frame,time=frame/self.project["fps"]))
                item.setData(Qt.ItemDataRole.UserRole,frame)
                item.setData(Qt.ItemDataRole.UserRole+1,"motion")
                self.keys.addItem(item)
            for f in sorted(map(int, region.get("frame_shapes", {}))):
                if self.first_frame <= f < self.stop_frame and not active(region,f):
                    item = QListWidgetItem(f"{tr('Shape frame')}: {f}")
                    item.setData(Qt.ItemDataRole.UserRole, f)
                    item.setData(Qt.ItemDataRole.UserRole + 1, "shape")
                    self.keys.addItem(item)
            for k in region.get("keyframes", []):
                if not self.first_frame <= k["frame"] < self.stop_frame or active(region,k["frame"]):
                    continue
                item = QListWidgetItem(f"{k['frame']}  ({k['frame'] / self.project['fps']:.2f}s)")
                item.setData(Qt.ItemDataRole.UserRole, k["frame"])
                item.setData(Qt.ItemDataRole.UserRole + 1, "polygon")
                self.keys.addItem(item)
            for frame in sorted(map(int, region.get("brushes", {}))):
                if not self.first_frame <= frame < self.stop_frame or active(region,frame):
                    continue
                generated = region["brushes"][str(frame)].get("propagated", False)
                item = QListWidgetItem(f"{tr('Tracked frame') if generated else tr('Painted frame')}: {frame}")
                item.setData(Qt.ItemDataRole.UserRole, frame)
                item.setData(Qt.ItemDataRole.UserRole + 1, "brush")
                self.keys.addItem(item)

    def _selected(self, row):
        self.timer.stop()
        self.navigation_source=None
        item = self.regions.item(row)
        self.current_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        if hasattr(self,'tracks'): self.tracks.set_selected(self._lane_key(self._region()))
        self._follow_selected_object()
        self._details()
        self._invalidate_continuity()
        self._refresh()

    def _follow_selected_object(self):
        region=self._region()
        if region and region.get("object_track"):
            self.object_combo.blockSignals(True)
            self.object_combo.setCurrentIndex(self.object_combo.findData(region["object_id"]))
            self.object_combo.blockSignals(False)
            self._object_selected()

    def _selection_changed(self):
        self._update_merge_selection()
        self._refresh()

    def _update_merge_selection(self):
        count=len(self.regions.selectedItems())
        self.merge_selection_label.setText(tr("Merge selection: {count}",count=count))
        self.merge_selection_label.setToolTip(tr("Merge selection: {count} regions. Ctrl-click boxes or list rows; checkboxes enable restoration.",count=count))
        self.merge_button.setEnabled(count>=2 and not self._busy())

    def _toggle_region_selection(self, region_id):
        self.regions.blockSignals(True)
        for i in range(self.regions.count()):
            item=self.regions.item(i)
            if item.data(Qt.ItemDataRole.UserRole)==region_id:
                item.setSelected(not item.isSelected())
                if item.isSelected():
                    self.regions.setCurrentItem(item,QItemSelectionModel.SelectionFlag.NoUpdate)
                break
        selected=self.regions.selectedItems()
        current=self.regions.currentItem()
        if current is None or not current.isSelected():
            current=selected[-1] if selected else None
            self.regions.setCurrentItem(current,QItemSelectionModel.SelectionFlag.NoUpdate)
        self.current_id=current.data(Qt.ItemDataRole.UserRole) if current else None
        self.navigation_source=None
        self.regions.blockSignals(False)
        self._follow_selected_object()
        self._details()
        self._update_merge_selection()
        self._invalidate_continuity()
        self._refresh()

    def _select_id(self, region_id):
        self.navigation_source=None
        for row in range(self.regions.count()):
            if self.regions.item(row).data(Qt.ItemDataRole.UserRole) == region_id:
                self.regions.setCurrentRow(row,QItemSelectionModel.SelectionFlag.ClearAndSelect)
                return

    def _enabled(self, item):
        self._remember('Include or exclude region')
        region = next(r for r in self.project["regions"] if r["id"] == item.data(Qt.ItemDataRole.UserRole))
        region["enabled"] = item.checkState() == Qt.CheckState.Checked
        if region.get('object_slot'):
            for part in self.project['regions']:
                if part.get('object_id')==region['object_id']: part['enabled']=region['enabled']
        self.dirty = True
        self._invalidate_continuity()
        self._refresh()

    def _seek(self, frame):
        frame = max(self.first_frame, min(self.stop_frame - 1, frame))
        self.canvas.finish_stroke()
        if self.frame is not None and frame!=self.fi:
            region=self._carry_region()
            if region is not None:
                from kukkiri.mask_objects import hidden
                if not hidden(region,self.fi) and (self.canvas._display_detection(region,self.frame.shape[:2]) is not None or self._has_carry_edit(region,self.fi)):
                    self.navigation_source=(region["id"],self.fi)
        value = self.frames.get(frame)
        if value is None:
            self.timer.stop()
            self.status.setText(tr("Could not decode this frame"))
            return
        self.fi, self.frame = frame, value
        self.frames.around(frame)
        if self.timer.isActive() and not getattr(self, "_clock_seek", False):
            self.play_origin = (time.perf_counter(), frame)  # Moved by hand while playing.
        self._follow_playback(frame)
        self._update_frame_states()
        if hasattr(self,'tracks'): self.tracks.set_frame(frame)
        selected=self._region()
        if selected is not None and selected.get('object_slot') and not selected['start']<=frame<=selected['end']:
            self._list()
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(frame)
        self.frame_box.blockSignals(False)
        self.position.setText(tr("Section {elapsed:.2f}s / {length:.2f}s · Source {source:.2f}s",
                                  elapsed=(frame - self.first_frame) / self.project["fps"],
                                  length=(self.stop_frame - self.first_frame) / self.project["fps"],
                                  source=frame / self.project["fps"]))
        self.position.setToolTip(self.position.text()+"\n\n"+self.review_period_help)
        self.object_hide_end.setMinimum(frame)
        self._refresh()

    def _refresh(self):
        self._detection_details()
        self._object_history_details()
        self._object_zoom_details()
        self._small_object_details()
        obj=self._object_region() if hasattr(self,"object_combo") else None
        self.canvas.locked_region_id=obj["id"] if obj is not None and self.object_edit.isChecked() else None
        if self.frame is not None:
            selected={i.data(Qt.ItemDataRole.UserRole) for i in self.regions.selectedItems()}
            self.canvas.set_frame(self.frame, self.project, self.fi, self.current_id,selected)
        self.continuity_bar.frame=self.fi
        self.continuity_bar.update()
        self._continuity_text()
        region=self._region()
        self._motion_details(self._motion_region())
        brush_help=(tr("Animation enabled: moving, resizing or painting here updates a motion key; surrounding frames interpolate.") if region and region.get("motion_keys") else
                    tr("Brush edits affect only the current frame. Other frames keep their original segmentation; polygon keyframes still interpolate motion."))
        self.tool.setToolTip(self.tool_help+"\n\n"+brush_help)
        self.brush_size.setToolTip(self.brush_size_help+"\n\n"+brush_help)
        self._update_rendered_view()

    def _set_play_interval(self):
        # Tick at twice the shown frame rate (at most ~60 shown per second).
        rate = min(self.project["fps"] * self.play_speed, 60.)
        self.timer.setInterval(max(4, min(50, round(500 / rate))))

    def _speed_changed(self):
        self.play_speed = float(self.speed.currentData())
        self._set_play_interval()
        if self.timer.isActive():
            self.play_origin = (time.perf_counter(), self.fi)
            self._follow_playback(self.fi + 1)

    def _next_frame(self):
        """Show the frame the playback clock has reached: the newest decoded one
        up to it. Waiting for the decoder never blocks the window, and frames
        are skipped only to keep time."""
        if self._busy():
            self.timer.stop()
            return
        last = self.timeline.maximum()
        if self.play_origin is None:
            self.play_origin = (time.perf_counter(), self.fi)
        started, origin = self.play_origin
        target = min(last, origin + int((time.perf_counter() - started) * self.project["fps"] * self.play_speed + 1e-6))
        if target <= self.fi:
            if self.fi >= last:
                self._toggle_play()
            return
        frame = next((f for f in range(target, self.fi, -1) if self.frames.peek(f) is not None), None)
        if frame is None:
            if self.frames.thread is None:  # No background decoder: read it here.
                frame = self.fi + 1
            else:
                return
        self._clock_seek = True
        try:
            self.timeline.setValue(frame)
        finally:
            self._clock_seek = False

    def _toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self._stop_playback_buffer()
        else:
            if self.fi >= self.timeline.maximum():
                self.timeline.setValue(self.timeline.minimum())  # Play again from the start.
            self.play_origin = (time.perf_counter(), self.fi)
            self.timer.start()
            self._follow_playback(self.fi + 1)  # Start preparing before the first tick.

    def _playback_key(self, hw, shape):
        return id(self.project), self.edit_revision, hw, shape

    # Mask layers are prepared this far ahead while playing, within a memory
    # cap (layers are stored cropped to their masks, usually small).
    PREPARE_SECONDS, PREPARE_BYTES = 8, 384 * 2**20

    def _follow_playback(self, frame):
        """While playing, prepare mask layers for the frames ahead on a worker
        thread so painting keeps up with the frame rate; stop when paused."""
        playing=self.timer.isActive()
        self.frames.set_playing(playing)
        if not playing or not self.canvas.overlays or self.frame is None:
            self._stop_playback_buffer()
            return
        if self.playback_buffer is None:
            from kukkiri.playback_buffer import AheadBuffer
            canvas=self.canvas
            def layers(state,f):
                with masks.reuse_unpacked():
                    return canvas.cropped_layer(canvas.coverage_layer(state[1],state[0],f,state[2]))
            self.playback_buffer=AheadBuffer(layers,size=lambda v:v[0].nbytes if v[0] is not None else 0,
                                             max_bytes=self.PREPARE_BYTES)
            canvas.layer_lookup=self._playback_layers
        hw=self.frame.shape[:2]
        shape=self.canvas._overlay_shape(hw)
        # Above ~60 shown frames per second only every step-th frame is shown.
        rate=self.project["fps"]*self.play_speed
        step=max(1,round(rate/60))
        self.playback_buffer.follow(frame,self.stop_frame,self._playback_key(hw,shape),
                                    lambda:(self._snapshot(),hw,shape),step=step,
                                    depth=math.ceil(self.PREPARE_SECONDS*rate/step))

    def _playback_layers(self, fi, hw, shape):
        if self.playback_buffer is None or not self.timer.isActive():
            return None
        return self.playback_buffer.get(fi,self._playback_key(hw,shape))

    def _stop_playback_buffer(self):
        if self.playback_buffer is not None:
            self.playback_buffer.close()
            self.playback_buffer=None
            self.canvas.layer_lookup=None

    def _step_frame(self, delta):
        if self._busy():
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        self.timeline.setValue(max(self.timeline.minimum(), min(self.timeline.maximum(), self.fi + delta)))
        self.canvas.setFocus()

    def _cycle_brush_object(self,direction):
        from kukkiri.mask_objects import hidden
        from kukkiri.mask_motion import object_parts
        self.timer.stop()
        self.canvas.finish_stroke()
        groups={}
        for region in self.project['regions']:
            if region.get('object_track'): groups.setdefault(region['object_id'],[]).append(region)
        candidates=[]
        for parts in groups.values():
            available=[r for r in object_parts(parts,self.fi) if r['enabled'] and not hidden(r,self.fi)
                       and masks.region_at(r,self.fi,self.frame.shape[:2]) is not None]
            if available: candidates.append(min(available,key=lambda r:r['object_layer']))
        candidates.sort(key=lambda r:r['object_layer'])
        if not candidates:
            # Unassigned regions remain usable before the user creates objects.
            candidates=[r for r in self.project['regions'] if not r.get('object_track') and r['enabled']
                        and masks.region_at(r,self.fi,self.frame.shape[:2]) is not None]
        if candidates:
            current=self._region()
            index=next((i for i,r in enumerate(candidates) if current is not None and
                        (r.get('object_id',r['id'])==current.get('object_id',current['id']))),None)
            target=candidates[(index+direction)%len(candidates) if index is not None else (0 if direction>0 else -1)]
            if not target.get('object_track'):
                self.object_edit.setChecked(False)
                self.object_combo.setCurrentIndex(0)
            self._select_id(target['id'])
            self._refresh()
        self.canvas.setFocus()

    def eventFilter(self, watched, event):
        if (event.type() != QEvent.Type.KeyPress or not isinstance(watched, QWidget)
                or watched.window() is not self):
            return False
        if self._busy():
            return False
        key, modifiers = event.key(), event.modifiers()
        if (watched is self.canvas and self.canvas.mode in ('paint','erase')
                and key in (Qt.Key.Key_Tab,Qt.Key.Key_Backtab)
                and modifiers in (Qt.KeyboardModifier.NoModifier,Qt.KeyboardModifier.ShiftModifier)):
            self._cycle_brush_object(-1 if key==Qt.Key.Key_Backtab or modifiers&Qt.KeyboardModifier.ShiftModifier else 1)
            return True
        if key==Qt.Key.Key_Escape and self.canvas.move_drag is not None:
            self.canvas.cancel_move()
            return True
        if key==Qt.Key.Key_Escape and self.tracks.selection and modifiers==Qt.KeyboardModifier.NoModifier:
            self.tracks.clear_selection()
            return True
        if (key==Qt.Key.Key_Escape and modifiers==Qt.KeyboardModifier.NoModifier and self._region() is not None
                and not self.canvas.draft and self.canvas.anchor is None and self.canvas.stroke is None
                and not isinstance(watched,(QLineEdit,QAbstractSpinBox))):
            self._deselect()  # Last in the Esc chain: drag, timeline frames, then the object.
            return True
        control = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        if control and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self._step_frame(-1 if key == Qt.Key.Key_Left else 1)
            return True
        if isinstance(watched, (QLineEdit, QAbstractSpinBox)):
            return False  # Keep text and numeric-field editing intact.
        if key==Qt.Key.Key_Delete and modifiers in (Qt.KeyboardModifier.NoModifier,Qt.KeyboardModifier.ShiftModifier):
            wider=modifiers==Qt.KeyboardModifier.ShiftModifier
            if watched is self.keys and not wider: self._delete_key()
            elif self.tracks.selection: self._delete_track_selection(connected=wider)
            elif wider: self._confirm_delete_region()
            else: self._delete_run()
            return True
        if control and key in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            if key == Qt.Key.Key_Y or modifiers & Qt.KeyboardModifier.ShiftModifier:
                self._redo()
            else:
                self._undo()
            return True
        if key==Qt.Key.Key_F and modifiers==Qt.KeyboardModifier.ShiftModifier:
            self._backward_mask()
            return True
        if modifiers==Qt.KeyboardModifier.ShiftModifier and key in (Qt.Key.Key_Left, Qt.Key.Key_A, Qt.Key.Key_Right, Qt.Key.Key_D):
            self._step_frame(-10 if key in (Qt.Key.Key_Left, Qt.Key.Key_A) else 10)
            return True
        if modifiers != Qt.KeyboardModifier.NoModifier:
            return False
        if key in (Qt.Key.Key_Left, Qt.Key.Key_A, Qt.Key.Key_Right, Qt.Key.Key_D):
            self._step_frame(-1 if key in (Qt.Key.Key_Left, Qt.Key.Key_A) else 1)
        elif key in (Qt.Key.Key_J, Qt.Key.Key_L):
            self._jump_key(-1 if key==Qt.Key.Key_J else 1)
        elif key in (Qt.Key.Key_Comma, Qt.Key.Key_Period):
            self._jump_edge(-1 if key==Qt.Key.Key_Comma else 1)
        elif key==Qt.Key.Key_K:
            self._show_task('keys')
            self._motion_key()
        elif key in (Qt.Key.Key_I,Qt.Key.Key_O):
            self._mark_here('a' if key==Qt.Key.Key_I else 'b')
        elif key in TOOL_KEYS:
            self.tool.setCurrentIndex(self.tool.findData(TOOL_KEYS[key]))
        elif key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self.brush_size.setValue(self.brush_size.value() + (-5 if key==Qt.Key.Key_BracketLeft else 5))
        elif key == Qt.Key.Key_F:
            self._forward_edit()
        elif key == Qt.Key.Key_Space and not isinstance(watched, (QCheckBox, QPushButton, QListWidget)):
            self.play.click()
        else:
            return False
        return True

    def _tool_changed(self):
        self.canvas.finish_stroke()
        self.canvas.mode = self.tool.currentData()
        self.canvas.setCursor(Qt.CursorShape.OpenHandCursor if self.canvas.mode=="move" else Qt.CursorShape.ArrowCursor)
        self.canvas.draft = []
        self.brush_size.setEnabled(self.canvas.mode in ("paint", "erase"))
        self.canvas.update()
        self._refresh()

    def _new(self):
        self.timer.stop()
        self.object_edit.setChecked(False)
        self.current_id = None
        self.regions.setCurrentRow(-1)
        self.tool.setCurrentIndex(self.tool.findData("rectangle"))
        self._refresh()

    def _edited(self, points):
        self._remember('Edit outline')
        selected=self._region()
        obj=(self._object_region() if self.object_edit.isChecked() else
             selected if selected and selected.get("object_track") and self.canvas.mode=="edit" else None)
        if obj is not None:
            if obj.get("motion_keys"):
                shape=masks.brush_shape(self.frame.shape[:2])
                mask=np.zeros(shape,np.uint8)
                vertices=np.rint(np.asarray(points)*(shape[1]-1,shape[0]-1)).astype(np.int32)
                cv2.fillPoly(mask,[vertices],1)
                from kukkiri.mask_motion import set_mask
                set_mask(obj,self.fi,mask,self.frame.shape[:2],cuts=self.project["cuts"])
                self.current_id,self.dirty=obj["id"],True
                self._list(); self._refresh()
                return
            obj.get("brushes",{}).pop(str(self.fi),None)
            masks.set_frame_shape(obj,self.fi,points)
            from kukkiri.mask_objects import set_hidden
            set_hidden(self.project,obj["object_id"],self.fi,self.fi+1,False)
            self.current_id,self.last_edit,self.dirty=obj["id"],(obj["id"],self.fi),True
            self._list()
            self._refresh()
            return
        region = None if self.canvas.mode in ("rectangle", "polygon") else self._region()
        if region is None:
            region = masks.add_region(self.project, self.fi, points)
            self.current_id = region["id"]
        elif region.get("samples"):
            masks.set_frame_shape(region, self.fi, points)
        else:
            masks.set_keyframe(region, self.fi, points)
        self.last_edit = (region["id"], self.fi)
        self.dirty = True
        self._list()
        self._refresh()

    def _moved(self,move):
        if self._busy() or move["frame"]!=self.fi: return
        region=next((r for r in self.project["regions"] if r["id"]==move["region_id"]),None)
        if region is None: return
        self._remember('Move mask')
        if region.get("motion_keys"):
            from kukkiri.mask_motion import set_mask
            set_mask(region,self.fi,move["add"],self.frame.shape[:2],cuts=self.project["cuts"])
        else:
            region.get("frame_shapes",{}).pop(str(self.fi),None)
            masks.set_brush(region,self.fi,move["add"],move["erase"])
            region["brushes"][str(self.fi)]["replace_base"]=True
        if "correction" in move: masks.set_carry_correction(region,self.fi,*move["correction"])
        self.current_id,self.last_edit,self.dirty=region["id"],(region["id"],self.fi),True
        self.navigation_source=None
        self._list()
        self._refresh()
        message=("Motion key updated at frame {frame}; surrounding frames interpolate. Undo is available; Save keeps the animation."
                 if region.get("motion_keys") else "Moved the mask on frame {frame}. Other frames and regions are kept. Undo is available; Save keeps the move.")
        self.status.setText(tr(message,frame=self.fi))

    def _painted(self, stroke):
        self._remember('Brush stroke')
        region = next((r for r in self.project["regions"] if r["id"] == stroke["region_id"]), None)
        if region is None:
            region = {"id": "manual-" + uuid.uuid4().hex[:12], "label": "manual", "enabled": True,
                      "start": stroke["frame"], "end": stroke["frame"], "samples": {}, "keyframes": []}
            self.project["regions"].append(region)
        if region.get("motion_keys"):
            from kukkiri.mask_motion import set_mask
            desired=(stroke["visible_base"]|stroke["patch_add"].astype(bool))&~stroke["patch_erase"].astype(bool)
            if not desired.any():
                self.undo_stack.pop()
                self.status.setText(tr("A motion key needs a nonempty mask"))
                return
            set_mask(region,stroke["frame"],desired,self.frame.shape[:2],cuts=self.project["cuts"])
        elif region.get("brushes",{}).get(str(stroke["frame"]),{}).get("replace_base"):
            desired=(stroke["visible_base"]|stroke["patch_add"].astype(bool))&~stroke["patch_erase"].astype(bool)
            erase=(stroke["visible_erase"]|stroke["patch_erase"].astype(bool))&~stroke["patch_add"].astype(bool)
            masks.set_brush(region,stroke["frame"],desired,erase)
        else:
            masks.set_brush(region, stroke["frame"], stroke["add"], stroke["erase"])
        old_add,old_erase=stroke["correction"]
        patch_add=(old_add.astype(bool)&~stroke["patch_erase"].astype(bool))|stroke["patch_add"].astype(bool)
        patch_erase=(old_erase.astype(bool)&~stroke["patch_add"].astype(bool))|stroke["patch_erase"].astype(bool)
        masks.set_carry_correction(region,stroke["frame"],patch_add,patch_erase)
        if region.get("object_track"):
            from kukkiri.mask_objects import set_hidden
            set_hidden(self.project,region["object_id"],stroke["frame"],stroke["frame"]+1,False)
        self.current_id, self.dirty = region["id"], True
        self.last_edit = (region["id"], stroke["frame"])
        self._list()
        self._refresh()
        self.status.setText(tr("Edited {region} on frame {frame}. Undo is available; Save keeps the change.",
                               region=region["id"], frame=stroke["frame"]))

    def _carry_region(self):
        selected=self._region()
        if selected is not None and selected.get("object_track"):
            return self._object_region()
        return selected

    def _has_carry_edit(self,region,frame):
        return (region["start"]<=frame<=region["end"] and
                (str(frame) in region.get("brushes",{}) or masks.polygon_at(region,frame) is not None))

    def _carry_source(self,region,direction):
        """Resolve the selected region's departure frame in either direction."""
        from kukkiri.mask_objects import hidden
        def detection_at(source,frame):
            return None if source is None or hidden(source,frame) else masks.region_at(source,frame,self.frame.shape[:2])
        if region is not None and self.navigation_source is not None:
            source_id,source_frame=self.navigation_source
            source=next((r for r in self.project["regions"] if r["id"]==source_id),None)
            same_identity=(source is not None and (source_id==region["id"] or
                           (source.get("object_track") and region.get("object_track") and source["object_id"]==region["object_id"])))
            if same_identity and self.first_frame<=source_frame<self.stop_frame and direction*(self.fi-source_frame)>0:
                detection=detection_at(source,source_frame)
                if not hidden(source,source_frame) and (detection is not None or self._has_carry_edit(source,source_frame)):
                    return source,source_frame,detection
        return region,self.fi,detection_at(region,self.fi)

    def _copy_carry_mask(self,region,target,detection,correction=None):
        if region.get("motion_keys"):
            from kukkiri.mask_motion import set_mask
            if detection is None: raise ValueError("A motion key needs a nonempty mask")
            set_mask(region,target,detection.mask,self.frame.shape[:2],cuts=self.project["cuts"])
            if correction is not None: masks.set_carry_correction(region,target,*correction)
            return
        shape=masks.brush_shape(self.frame.shape[:2])
        add=(np.zeros(shape,np.uint8) if detection is None else
             cv2.resize(detection.mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST))
        erase=(np.zeros_like(add) if detection is None or detection.erase_mask is None else
               cv2.resize(detection.erase_mask.astype(np.uint8),shape[::-1],interpolation=cv2.INTER_NEAREST))
        region.get("frame_shapes",{}).pop(str(target),None)
        masks.set_brush(region,target,add,erase)
        region["brushes"][str(target)]["replace_base"]=True
        if correction is not None: masks.set_carry_correction(region,target,*correction)

    def _backward_mask(self):
        if self._busy(): return
        self.timer.stop()
        self.canvas.finish_stroke()
        region=self._carry_region()
        source,origin,detection=self._carry_source(region,-1)
        correction=(masks.carry_correction(source,origin,self.frame.shape[:2]) if source is not None else None)
        correction_only=self.carry_mode.currentData()=="correction"
        if correction_only and (correction is None or not any(layer.any() for layer in correction)):
            self.status.setText(tr("No drawing/erasing correction is recorded here. Paint or erase first, or choose Selected mask exactly."))
            return
        if detection is None and not correction_only:
            self.status.setText(tr("Select a region with a mask on this frame before copying backward"))
            return
        target=self.fi if origin>self.fi else self.fi-1
        if target<self.first_frame:
            self.status.setText(tr("Already at the first frame of this review period"))
            return
        self._remember('Carry mask back')
        try:
            if correction_only: masks.apply_correction(region,target,*correction,self.frame.shape[:2],cuts=self.project["cuts"])
            else: self._copy_carry_mask(region,target,detection,correction)
        except ValueError as error:
            self.undo_stack.pop()
            self.status.setText(tr(str(error)))
            return
        if region.get("object_track"):
            from kukkiri.mask_objects import set_hidden
            set_hidden(self.project,region["object_id"],target,target+1,False)
        self.current_id,self.last_edit,self.dirty=region["id"],(region["id"],target),True
        self.timeline.setValue(target)
        self._list()
        self._refresh()
        self.navigation_source=(region["id"],target)
        self.canvas.setFocus()
        message=("Correction from frame {source} applied to frame {frame}; automatic detections and other regions kept." if correction_only else
                 "Mask from frame {source} copied to frame {frame}. Adjust for motion; Undo is available.")
        self.status.setText(tr(message,source=origin,frame=target))

    def _forward_edit(self):
        if self._busy():
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        region=self._carry_region()
        if region is None:
            self.status.setText(tr("Select a region with a mask or correction before carrying forward"))
            return
        source,origin,detection=self._carry_source(region,1)
        if detection is None and (origin==self.fi and not self._has_carry_edit(source,origin)):
            # A completely erased mask still has a correction worth carrying.
            from kukkiri.mask_propagation import manual_frames
            from kukkiri.mask_objects import hidden
            previous=[f for f in manual_frames(region) if max(self.first_frame,region["start"])<=f<=min(self.fi,region["end"]) and not hidden(region,f)]
            if not previous:
                self.status.setText(tr("Select a region with a mask or correction before carrying forward"))
                return
            source,origin=region,max(previous)
            detection=masks.region_at(source,origin,self.frame.shape[:2])
        full_mask=(source.get("motion_keys") or source.get("object_track") or source.get("brushes",{}).get(str(origin),{}).get("replace_base")
                   or not self._has_carry_edit(source,origin))
        correction=masks.carry_correction(source,origin,self.frame.shape[:2])
        choice=self.carry_mode.currentData()
        if choice=="exact": full_mask=True
        elif choice=="correction":
            if not any(layer.any() for layer in correction):
                self.status.setText(tr("No drawing/erasing correction is recorded here. Paint or erase first, or choose Selected mask exactly."))
                return
            full_mask=False
        target = self.fi + 1 if self.fi == origin else self.fi
        if target <= origin or target >= self.stop_frame:
            return
        self._remember('Carry mask forward')
        try:
            if full_mask: self._copy_carry_mask(region,target,detection,correction)
            else: masks.apply_correction(region,target,*correction,self.frame.shape[:2],cuts=self.project["cuts"])
        except ValueError as e:
            self.undo_stack.pop()
            self.status.setText(tr(str(e)))
            return
        if region.get("object_track"):
            from kukkiri.mask_objects import set_hidden
            set_hidden(self.project,region["object_id"],target,target+1,False)
        self.current_id, self.last_edit, self.dirty = region["id"], (region["id"], target), True
        self.timeline.setValue(target)
        self._list()
        self._refresh()
        self.navigation_source=(region["id"],target)
        self.canvas.setFocus()
        message=("Mask from frame {source} copied to frame {frame}. Adjust for motion; Undo is available." if full_mask else
                 "Correction from frame {source} applied to frame {frame}; automatic detections and other regions kept.")
        self.status.setText(tr(message,source=origin,frame=target))

    def _range(self):
        if self._busy(): return
        region = self._region()
        if region is None:
            return
        self._remember('Change frame range')
        a, b = self.start.value(), self.end.value()
        region["start"], region["end"] = min(a, b), max(a, b)
        self.dirty = True
        self._invalidate_continuity()
        self._refresh()

    def _propagate(self):
        if self._busy():
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        from kukkiri.cli import _seconds
        from kukkiri.mask_propagation import manual_frames

        region = self._region()
        if region is None:
            self.status.setText(tr("Select a region to propagate"))
            return
        if region.get("motion_keys"):
            self.status.setText(tr("Use motion keys for this animation; remove animation before optical-flow tracking."))
            return
        duration = self.project["frames"] / self.project["fps"]
        try:
            start, end = _seconds(self.propagation_start.text().strip()), _seconds(self.propagation_end.text().strip())
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 1e-8):
                raise ValueError
            first, stop = masks.frame_range(self.project, start, min(end, duration) - start)
        except ValueError:
            self.status.setText(tr("Track times must satisfy 0 <= start < end <= {duration:.6f}s. Use seconds, mm:ss or hh:mm:ss.", duration=duration))
            return
        anchor = self.fi if self.propagation_anchors.currentData() == "current" else None
        anchors = [f for f in manual_frames(region) if first <= f < stop and (anchor is None or f == anchor)]
        if not anchors:
            self.status.setText(tr("No manually edited frames in this interval; paint, erase or draw an anchor first"))
            return
        self.propagation_progress = QProgressDialog(tr("Tracking manual mask corrections"), tr("Cancel"), 0, stop - first, self)
        self.propagation_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.propagation_progress.setAutoClose(False)
        self.propagation_progress.setAutoReset(False)
        self.propagation_worker = PropagationWorker(self.read_src, self._snapshot(), region["id"], first, stop, anchor, self)
        self.propagation_cancelled = False
        self.propagation_worker.progress.connect(self._propagation_update)
        self.propagation_worker.finished.connect(self._propagation_done)
        self.propagation_progress.canceled.connect(self._cancel_propagation)
        self.propagation_progress.show()
        self.editor_body.setEnabled(False)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
        self.status.setText(tr("Tracking manual mask corrections"))
        self.propagation_worker.start()

    def _propagation_update(self, done, total):
        if self.propagation_progress is not None:
            self.propagation_progress.setMaximum(max(1, total))
            self.propagation_progress.setValue(done)

    def _cancel_propagation(self):
        if self.propagation_worker is not None:
            self.propagation_cancelled = True
            self.propagation_worker.requestInterruption()

    def _propagation_done(self):
        worker = self.propagation_worker
        if worker is None:
            return
        self.propagation_worker = None
        self.propagation_progress.close()
        self.propagation_progress.deleteLater()
        self.propagation_progress = None
        self.editor_body.setEnabled(True)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(True)
        if self.propagation_cancelled:
            self.status.setText(tr("Propagation cancelled; no masks were changed"))
        elif worker.error:
            self.status.setText(tr(worker.error))
        elif worker.result:
            region, report = worker.result
            if report["frames"]:
                self._remember('Propagate correction')
                self.project = dict(self.project, regions=[region if r["id"] == region["id"] else r for r in self.project["regions"]])
                self.dirty = True
                self.last_edit = None
                self.navigation_source = None
                self._list()
                self._refresh()
            self.status.setText(tr("Tracked corrections on {frames} frames. Stopped at {stops} boundaries (cuts, manual anchors or uncertain motion). Review before saving; Undo is available.", frames=report["frames"], stops=len(report["stops"])))
            if report["stops"]:
                reasons = {"cut": tr("Scene cut"), "manual": tr("Manual anchor"), "tracking": tr("Uncertain motion"),"hidden":tr("Object hidden")}
                details = "; ".join(f"{s['frame']} ({s['frame'] / self.project['fps']:.3f}s): {reasons[s['reason']]}"
                                    for s in report["stops"][:8])
                self.status.setText(self.status.text() + "\n" + details)
        worker.deleteLater()

    def _delete_key(self):
        if self._busy():
            return
        region, item = self._region(), self.keys.currentItem()
        if region and item:
            self._remember('Delete key')
            frame = item.data(Qt.ItemDataRole.UserRole)
            if item.data(Qt.ItemDataRole.UserRole + 1) == "motion":
                from kukkiri.mask_motion import remove
                remove(region,frame)
            elif item.data(Qt.ItemDataRole.UserRole + 1) == "brush":
                region.get("brushes", {}).pop(str(frame), None)
            elif item.data(Qt.ItemDataRole.UserRole + 1) == "shape":
                region.get("frame_shapes", {}).pop(str(frame), None)
            else:
                region["keyframes"] = [k for k in region["keyframes"] if k["frame"] != frame]
            self.dirty = True
            self._list()
            self._refresh()

    def _deselect(self):
        """Select nothing: Esc, a click on empty canvas, or the object was deleted."""
        if self._region() is None and self.current_id is None: return
        self.regions.setCurrentRow(-1)
        self.regions.clearSelection()
        self.current_id=None
        if hasattr(self,'tracks'): self.tracks.set_selected(None)
        self._details(); self._refresh()

    def _keep_object_selected(self,previous):
        """After an edit removed the selected piece, keep its object selected
        through another of its pieces (the one at the playhead, else the nearest)."""
        if self._region() is not None or previous is None: return
        oid=previous.get("object_id") if previous.get("object_track") else None
        parts=[r for r in self.project["regions"] if oid and r.get("object_id")==oid]
        if not parts:
            self.current_id=None
            return
        self.current_id=min(parts,key=lambda r:0 if r["start"]<=self.fi<=r["end"] else
                            min(abs(self.fi-r["start"]),abs(self.fi-r["end"])))["id"]

    def _lane_parts(self,key):
        lane=next((l for l in self.tracks.data if l["key"]==key),None)
        return mask_tracks.lane_parts(self.project,key,lane["region_ids"] if lane else None)

    def _delete_ranges(self,targets,label):
        """Delete masks of ``targets`` [(name, parts, ranges)]; one undo step."""
        targets=[(name,parts,ranges) for name,parts,ranges in targets
                 if mask_tracks.connected_runs(parts,ranges,self.first_frame,self.stop_frame)]
        if not targets:
            self.status.setText(tr("No masks on the selected frames") if self.tracks.selection else
                                tr("The selected object has no mask on this frame"))
            return False
        self.timer.stop()
        self.canvas.cancel_move()
        self.canvas.finish_stroke()
        previous=self._region()
        self._remember(label)
        for _,parts,ranges in targets:
            masks.remove_frames(self.project,[r["id"] for r in parts],ranges)
        self._keep_object_selected(previous)
        self.dirty=True
        self._list()
        self._refresh()
        spans=", ".join(f"{a}–{b}" if a!=b else str(a) for _,_,ranges in targets for a,b in ranges[:3])
        names=", ".join(dict.fromkeys(name for name,_,_ in targets))
        self.status.setText(tr("Deleted masks of {names} on frames {frames}. Undo with Ctrl+Z.",names=names,frames=spans))
        return True

    def _delete_run(self):
        """Delete the selected object's (or region's) masks on the run of
        consecutive frames around the playhead; the rest of it stays."""
        if self._busy(): return
        region=self._region()
        if region is None:
            self.status.setText(tr("Nothing is selected. Click an object on the canvas or its lane, then press Delete."))
            return
        parts=([r for r in self.project["regions"] if r.get("object_id")==region["object_id"]]
               if region.get("object_track") else [region])
        runs=mask_tracks.connected_runs(parts,[[self.fi,self.fi]],self.first_frame,self.stop_frame)
        if not runs:
            self.status.setText(tr("The selected object has no mask on this frame"))
            return
        name=region["object_name"] if region.get("object_track") else tr("region")
        self._delete_ranges([(name,parts,runs)],'Delete run')

    def _delete_track_selection(self,connected=False):
        """Delete masks on the frames selected in the object tracks, or on the
        whole runs those frames belong to."""
        if self._busy() or not self.tracks.selection: return
        targets=[]
        for key,ranges in self.tracks.selection.items():
            lane=next((l for l in self.tracks.data if l["key"]==key),None)
            if lane is None: continue
            parts=self._lane_parts(key)
            if connected: ranges=mask_tracks.connected_runs(parts,ranges,self.first_frame,self.stop_frame)
            targets.append((lane["name"],parts,[list(r) for r in ranges]))
        if self._delete_ranges(targets,'Delete connected runs' if connected else 'Delete selected frames'):
            self.tracks.clear_selection()
        else:
            self.status.setText(tr("No masks on the selected timeline frames. Press Esc to clear the selection."))

    def _hide_track_selection(self):
        from kukkiri.mask_objects import set_hidden
        objects=[(key,ranges) for key,ranges in self.tracks.selection.items() if key!=mask_tracks.UNASSIGNED]
        if self._busy() or not objects: return
        self._remember('Hide selected frames')
        for key,ranges in objects:
            for a,b in ranges: set_hidden(self.project,key,a,b+1,True)
        self.dirty=True
        self._list(); self._refresh()

    def _select_track_runs(self):
        selection={}
        for key,ranges in self.tracks.selection.items():
            runs=mask_tracks.connected_runs(self._lane_parts(key),ranges,self.first_frame,self.stop_frame)
            if runs: selection[key]=mask_tracks._merge(ranges+runs)
        self.tracks.set_selection(selection)

    def _zoom_to_track_selection(self):
        ranges=[r for runs in self.tracks.selection.values() for r in runs]
        if ranges: self.tracks.show_range(min(a for a,_ in ranges),max(b for _,b in ranges))

    def _track_menu(self,position,key,frame):
        if self._busy(): return
        menu=QMenu(self)
        region=self._region()
        if key!=mask_tracks.UNASSIGNED and region is not None and region.get("object_id")==key:
            action=menu.addAction(tr("Rename object"))
            action.triggered.connect(self._rename_from_menu)
        count=self.tracks.selected_frames()
        if not count:
            if not menu.isEmpty(): menu.exec(position)
            menu.deleteLater()
            return
        if not menu.isEmpty(): menu.addSeparator()
        title=menu.addAction(tr("{count} frames selected",count=count) if count!=1 else tr("Frame {frame} selected",frame=frame))
        title.setEnabled(False)
        menu.addSeparator()
        action=menu.addAction(tr("Delete masks on selected frames (Delete)"))
        action.triggered.connect(lambda:self._delete_track_selection(False))
        action=menu.addAction(tr("Delete selected frames and their connected runs (Shift+Delete)"))
        action.triggered.connect(lambda:self._delete_track_selection(True))
        if any(k!=mask_tracks.UNASSIGNED for k in self.tracks.selection):
            action=menu.addAction(tr("Hide object on selected frames"))
            action.triggered.connect(self._hide_track_selection)
        menu.addSeparator()
        action=menu.addAction(tr("Select connected runs"))
        action.triggered.connect(self._select_track_runs)
        action=menu.addAction(tr("Zoom to selection"))
        action.triggered.connect(self._zoom_to_track_selection)
        if self.tracks.zoomed():
            action=menu.addAction(tr("Show whole timeline"))
            action.triggered.connect(self.tracks.show_all)
        action=menu.addAction(tr("Clear selection (Esc)"))
        action.triggered.connect(self.tracks.clear_selection)
        menu.exec(position)
        menu.deleteLater()

    def _delete_region(self):
        if self._busy():
            return
        region=self._region()
        if region is None: return
        self.canvas.cancel_move()
        self._remember('Delete region')
        oid=region.get("object_id")
        self.project["regions"] = [r for r in self.project["regions"]
                                   if (r.get("object_id")!=oid if oid else r["id"]!=region["id"])]
        self.current_id, self.dirty = None, True
        self._list()
        self._refresh()

    def _merge_regions(self):
        if self._busy():
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        ids = [item.data(Qt.ItemDataRole.UserRole) for item in self.regions.selectedItems()]
        progress = QProgressDialog(tr("Merging masks; source video is unchanged"), tr("Cancel"),
                                   0, self.stop_frame - self.first_frame, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)
        def update(done, total):
            progress.setValue(done)
            if done % 4 == 0:
                QApplication.processEvents()
            return not progress.wasCanceled()
        try:
            project, region_id = masks.merge_selected(self.project, ids, self.first_frame, self.stop_frame, update)
            self._remember('Merge regions')
            self.project, self.current_id, self.dirty = project, region_id, True
            self._list()
            self._refresh()
            self.status.setText(tr("Merged shapes into one region. Only the mask is restored, not the entire rectangle."))
            self.merge_selection_label.setText(tr("Merged into {region}: one shared region identity. Gaps and cuts still interrupt history.",region=region_id))
        except ValueError as e:
            self.status.setText(tr(str(e)))
            self.merge_selection_label.setText(tr(str(e)))
        finally:
            progress.close()
            progress.deleteLater()

    def _open(self):
        if self._busy() or self.render_worker is not None:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("Open mask project"), str(self.src.parent), "Mask projects (*.json)")
        if not path:
            return
        self._open_project_path(path)

    def _open_project_path(self,path):
        if self._busy() or self.render_worker is not None: return
        self.canvas.finish_stroke()
        try:
            if self.dirty and QMessageBox.question(self, tr("Review and edit masks"), tr("Discard unsaved mask edits?")) != QMessageBox.StandardButton.Yes:
                return
            self.timer.stop()
            def load_project():
                checked={}; file_info={}
                project=masks.load(Path(path),self.read_src,_checked_masks=checked,_file=file_info)
                self.checked_masks=checked; self.legacy_file=masks.is_legacy_file(file_info)
                if "original_masks" not in project: project["original_masks"]=masks.original_snapshot(project)
                return project
            project=run_project_io(self,load_project,"Loading mask project…")
            self.project, self.project_path, self.current_id = project, Path(path), None
            self.cache_bounds_memo={}  # Boxes of the previous project's samples.
            self.preview_project_digest=None
            self.anchor_recovery_preview=None
            self._preview_digest_initialized=False
            backend=project.get("detector",{}).get("backend","rfdetr")
            index=self.detector_controls.backend.findData(backend)
            if index>=0: self.detector_controls.backend.setCurrentIndex(index)
            self.last_edit = None
            self.navigation_source = None
            self.dirty = False
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.history_trimmed=False
            self._refresh_history()
            self.undo_button.setEnabled(False)
            self.redo_button.setEnabled(False)
            self._sync_project_choices()
            self._list()
            self._refresh()
            self._queue_cache_timeline()
            if self.legacy_file: self.status.setText(tr('This mask file uses the older, larger format. Save writes the smaller format.'))
        except Exception as e:
            QMessageBox.warning(self, tr("Review and edit masks"), str(e))

    def _detect(self):
        scope=self.detect_scope.currentData()
        self._start_detection(frame_only=scope=='frame',interval=scope=='custom',full_source=scope=='source',
                              preserve=self.detect_action.currentData()=='missing')

    def _detection_period(self):
        from kukkiri.cli import _seconds
        duration=self.project['frames']/self.project['fps']
        start,end=_seconds(self.detect_start.text().strip()),_seconds(self.detect_end.text().strip())
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end<=duration+1e-8):
            raise ValueError
        return masks.frame_range(self.project,start,min(end,duration)-start)

    def _detection_details(self,*unused):
        if not hasattr(self,'detect_task_info'): return
        scope=self.detect_scope.currentData();missing=self.detect_action.currentData()=='missing'
        custom=scope=='custom';busy=self._busy()
        for widget in (self.detect_action,self.detect_scope): widget.setEnabled(not busy)
        for widget in (self.detect_start,self.detect_end,self.detect_start_here,self.detect_end_here):
            widget.setEnabled(custom and not busy)
        valid=True
        try:
            first,stop=(self._detection_period() if custom else (self.fi,self.fi+1) if scope=='frame' else
                        (0,self.project['frames']) if scope=='source' else (self.first_frame,self.stop_frame))
            text=tr('Source frames {first}–{last} · {count} frames',first=first,last=stop-1,count=stop-first)
        except ValueError:
            valid=False
            text=tr('Enter a valid start and end time within the source video.')
        explanation=(tr('Only unscanned frames are added. Existing masks, edits and known empty frames are kept. New objects are not automatically linked to edited objects.') if missing else
                     tr('Run the selected detector again and replace mask edits in this scope. Other frames are kept. Undo is available.'))
        self.detect_task_info.setText(text)
        for widget in (self.detect_action,self.detect,self.detect_task_info): widget.setToolTip(explanation)
        self.detect.setText(tr('Fill undetected frames') if missing else tr('Redetect and replace edits'))
        self.detect.setEnabled(self.can_detect and not busy and valid)

    def _request_warm_detection(self,args):
        self.warm_request_id=uuid.uuid4().hex
        self.warm_pending=(json.dumps({'id':self.warm_request_id,'args':args[3:],'keep_gpu':True})+'\n').encode('utf-8')
        if self.warm_worker is None:
            process=QProcess(self); self.warm_worker=process; self.warm_ready=False; self.warm_buffer=''
            process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            process.readyReadStandardOutput.connect(self._warm_read)
            process.finished.connect(lambda code,*_:self._warm_exit(process,code))
            process.errorOccurred.connect(lambda error:self._warm_exit(process,1) if error==QProcess.ProcessError.FailedToStart else None)
            env=QProcessEnvironment.systemEnvironment()
            if env.value('KUKKIRI_DEVICE')!='cpu':
                env.insert('CUDA_DEVICE_ORDER','PCI_BUS_ID'); env.insert('CUDA_VISIBLE_DEVICES',str(self.gpu))
            process.setProcessEnvironment(env)
            self.worker=process
            process.start(os.environ.get('KUKKIRI_WORKER_PYTHON',sys.executable),['-u','-m','kukkiri.detection_worker'])
        else:
            self.worker=self.warm_worker
            self._send_warm_request()

    def _send_warm_request(self):
        if self.warm_worker is not None and self.warm_ready and self.warm_pending is not None:
            self.warm_worker.write(self.warm_pending); self.warm_pending=None

    def _warm_read(self):
        if self.warm_worker is None: return
        text=bytes(self.warm_worker.readAllStandardOutput()).decode('utf-8',errors='replace')
        if self.scan_log is not None: self.scan_log.write(text)
        self.warm_buffer+=text
        lines=self.warm_buffer.split('\n'); self.warm_buffer=lines.pop()[-65536:]
        for line in lines:
            if not line.startswith('kukkiri-warm: '):
                if self.worker is not None: self.scan_text=(self.scan_text+line+'\n')[-12000:]
                continue
            try: data=json.loads(line[len('kukkiri-warm: '):])
            except ValueError: continue
            if data.get('event')=='ready':
                self.warm_ready=True; self._send_warm_request(); continue
            if data.get('event')=='done' and self.memory_busy and data.get('id')==getattr(self,'memory_request_id',None):
                self.memory_busy=False; self.detector_state=data.get('report',{}).get('state','released')
                self.status.setText(str(data.get('error') or tr('Model weights moved to system RAM. The next operation reloads them to GPU.')))
                self._model_memory_details(); continue
            if self.worker is None or data.get('id')!=getattr(self,'warm_request_id',None): continue
            if data.get('event')=='progress':
                self._detection_progress(data)
            elif data.get('event')=='done':
                report=data.get('report',{})
                self.detector_state=report.get('state','cpu' if data.get('code')==0 else 'released')
                if report:
                    detail=f"warm detector: reused={report.get('reused')}; CPU acquire {report.get('load_s')}s; scan {report.get('scan_s')}s\n"
                    if self.scan_log is not None: self.scan_log.write(detail)
                    self.warm_last_report=report
                if data.get('error'): self.scan_text+=str(data['error'])
                self._scan_done(data.get('code',1))

    def _warm_exit(self,process,code):
        if process is not self.warm_worker: return
        active=self.worker is process
        if active:
            self._warm_read()
            if self.worker is process:
                self.scan_text+='\n'+tr('Warm detector worker exited before completing the request.')
                self._scan_done(1)
        self.warm_worker=None; self.warm_pending=None; self.warm_ready=False
        self.detector_state='released'; self.memory_busy=False
        process.deleteLater()
        self._model_memory_details()

    def _release_warm_detector(self):
        if self.warm_worker is not None:
            process=self.warm_worker
            process.kill(); process.waitForFinished(5000)
            self._warm_exit(process,1)

    def _start_detection(self, frame_only=False, interval=False, *, preserve=None,full_source=False):
        if self._busy() or self.render_worker is not None:
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        try:
            self.scan_first,self.scan_stop=((self.fi,self.fi+1) if frame_only else self._detection_period() if interval else
                (0,self.project['frames']) if full_source else (self.first_frame,self.stop_frame))
        except ValueError:
            self.status.setText(tr('Detection times must satisfy 0 <= start < end <= {duration:.6f}s. Use seconds, mm:ss or hh:mm:ss.',
                                   duration=self.project['frames']/self.project['fps']))
            return
        self.scan_frame_only = frame_only
        self.scan_missing=(not frame_only and self.detect_action.currentData()=='missing') if preserve is None else preserve
        self.scan_periods=[]
        if self.scan_missing:
            from kukkiri.detection_scan import uncovered
            self.scan_periods=uncovered(self.project,self.scan_first,self.scan_stop)
            if not self.scan_periods:
                self.status.setText(tr('This period is already covered. Existing work was kept; no detection was run.'))
                return
        self._release_restoration_worker()
        selected_backend=self.detector_controls.backend.currentData()
        previous=self.project.get("detector",{}).get("backend","rfdetr")
        changed=selected_backend!=previous
        if selected_backend=="yolo-custom" and not changed:
            import hashlib
            checkpoint=Path(self.detector_controls.weights.text())
            if checkpoint.is_file(): changed=hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=self.project.get("detector",{}).get("sha256")
        self.scan_project_path=masks.variant_path(self.src,selected_backend) if changed else self.project_path
        self.scan_temp = tempfile.TemporaryDirectory(prefix="kukkiri_review_")
        self.scan_output = Path(self.scan_temp.name) / "detections.json"
        self.scan_warm=self.keep_detector_warm.isChecked()
        if not self.scan_warm:
            self.worker = QProcess(self)
            self.worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.worker.readyReadStandardOutput.connect(self._scan_read)
            self.worker.finished.connect(self._scan_done)
            self.worker.errorOccurred.connect(self._scan_error)
        args = ["-m", "kukkiri", "detect", str(self.read_src), "-o", str(self.scan_output), "--model", self.model,
                "--sensitivity", self.scan_sensitivity.currentData(), "--gap", str(self.gap), "--gpu", str(self.gpu)]
        args += self.detector_controls.arguments()
        if not self.detect_resume.isChecked(): args.append('--no-resume')
        if self.detect_batch.currentData(): args+=['--batch-size',str(self.detect_batch.currentData())]
        if self.scan_missing:
            ranges_path=Path(self.scan_temp.name)/'source-frame-ranges.json'
            ranges_path.write_text(json.dumps(self.scan_periods),encoding='utf-8')
            args+=['--ranges-file',str(ranges_path)]
        if self.detect_separate.isChecked() or self.detect_slots.value(): args.append('--separate-instances')
        if self.detect_slots.value(): args+=['--object-slots',str(self.detect_slots.value())]
        if self.custom_confidence.isChecked():
            args += ["--threshold", str(self.confidence.value())]
        args += ["--start", str(self.scan_first / self.project["fps"]),
                 "--duration", str((self.scan_stop - self.scan_first) / self.project["fps"])]
        if self.weights:
            args += ["--weights", str(self.weights)]
        self.scan_text = ""
        self.scan_line_buffer=''
        self.scan_progress=None
        if not hasattr(self, 'scan_fps_timer'):
            self.scan_fps_timer = QTimer(self)
            self.scan_fps_timer.setSingleShot(True)
            self.scan_fps_timer.setInterval(1500)
            self.scan_fps_timer.timeout.connect(self._detection_fps_stale)
        self.warm_last_report=None
        self.status.setToolTip('')
        from datetime import datetime
        from kukkiri import health

        health.hide_names([str(self.src), self.src.name, str(self.read_src), self.read_src.name])
        try:
            folder = health.log_dir()
            folder.mkdir(parents=True, exist_ok=True)
            self.scan_log_path = folder / f"detection-review-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.log"
            self.scan_log = health._Tee(None, self.scan_log_path)
            self.scan_log.write(f"Detection review worker; source frames {self.scan_first}:{self.scan_stop}\n")
        except OSError:
            self.scan_log = self.scan_log_path = None
        self.detect.setEnabled(False)
        self._show_task('detect')
        for group in (self.object_group,self.assignment_group,self.visibility_group,self.history_group,
                      self.anchor_group,self.region_range_group,self.shape_keys_group,self.motion_group):
            group.setEnabled(False)
        self.project_group.setEnabled(False)
        self.coverage_group.setEnabled(False)
        self.zoom_group.setEnabled(False)
        for widget in (self.detect_action,self.detect_scope,self.detect_start,self.detect_end,self.detect_start_here,self.detect_end_here):
            widget.setEnabled(False)
        self.model_memory.setEnabled(False)
        self.reset_masks.setEnabled(False)
        self.reset_group.setEnabled(False)
        self.propagation_group.setEnabled(False)
        self.confidence_group.setEnabled(False)
        for widget in (self.canvas, self.timeline, self.frame_box, self.regions, self.start, self.end,
                       self.undo_button, self.redo_button):
            widget.setEnabled(False)
        self.cancel_scan.setEnabled(True)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
        self.status.setText(tr("Loading detector; restoration models are not loaded"))
        if self.scan_warm: self._request_warm_detection(args)
        else: self.worker.start(os.environ.get('KUKKIRI_WORKER_PYTHON',sys.executable), args)

    def _scan_read(self):
        if self.worker is None:
            return
        if self.scan_warm:
            self._warm_read(); return
        text = bytes(self.worker.readAllStandardOutput()).decode(errors="replace")
        if self.scan_log is not None:
            self.scan_log.write(text)
        self.scan_text = (self.scan_text + text)[-12000:]
        self.scan_line_buffer=getattr(self,'scan_line_buffer','')+text
        lines=self.scan_line_buffer.split('\n');self.scan_line_buffer=lines.pop()[-65536:]
        for line in lines:
            if line.startswith('detect-progress: '):
                try: self._detection_progress(json.loads(line[len('detect-progress: '):]))
                except (ValueError,KeyError,TypeError): pass
            elif line.startswith('detect:'): self.status.setText(line)

    def _detection_progress(self,data):
        self.scan_progress=data
        self._display_detection_progress(data,data.get('fps'))
        if hasattr(self,'scan_fps_timer'):
            if data['done']<data['total'] and data.get('fps') is not None:
                self.scan_fps_timer.start()
            else:
                self.scan_fps_timer.stop()

    def _detection_fps_stale(self):
        data=self.scan_progress
        if self.worker is not None and data and data['done']<data['total']:
            self._display_detection_progress(data,None)

    def _display_detection_progress(self,data,fps):
        done,total=data['done'],data['total']
        self.status.setText(tr('Detection {percent:.1f}% ({done}/{total}) · recent {fps} fps · elapsed {elapsed} · remaining {eta} · resumed {cached} saved frames',
            percent=done/max(1,total)*100,done=done,total=total,fps=f'{fps:.1f}' if fps is not None else '—',
            elapsed=_duration_text(data.get('elapsed_s')),eta=_duration_text(data.get('eta_s')),cached=data.get('cached',0)))
        if done==total:
            self.status.setText(self.status.text()+'\n'+tr('Finalizing and saving detection results…'))

    def _scan_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.scan_text += self.worker.errorString()
            if self.scan_log is not None:
                self.scan_log.write(self.worker.errorString() + "\n")
            self._scan_done(1)

    def _off_ui_thread(self, work):
        """Run pure data work in a thread while the window keeps repainting.

        Input stays queued until it returns, so nothing can edit the project
        meanwhile; callers still get the result synchronously.
        """
        from concurrent.futures import ThreadPoolExecutor, wait
        from PySide6.QtCore import QEventLoop
        with ThreadPoolExecutor(1, thread_name_prefix='kukkiri-import') as pool:
            future = pool.submit(work)
            while not wait([future], timeout=.03).done:
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            return future.result()

    def _import_detection(self):
        # Large scans (hundreds of thousands of frames) take seconds to parse,
        # validate and merge; one validation cache serves all of it.
        checked = self._checked_masks()  # The merged result then saves without re-checking.
        project = masks.load(self.scan_output, self.read_src, _checked_masks=checked)
        detected_project = project
        if getattr(self,'scan_missing',False):
            from kukkiri.detection_scan import merge_missing
            project = merge_missing(self.project,project,self.scan_first,self.scan_stop)
        elif self.scan_frame_only:
            project = masks.apply_frame_detection(self.project, project, self.scan_first)
        else:
            project = masks.apply_period_detection(self.project, project, self.scan_first, self.scan_stop, _checked_masks=checked)
        return project, detected_project

    def _scan_done(self, code, *unused):
        if self.worker is None or getattr(self,'scan_importing',False):
            return
        self._scan_read()
        if hasattr(self,'scan_fps_timer'): self.scan_fps_timer.stop()
        failed = code != 0
        if code == 0:
            try:
                self.scan_importing = True
                if self.scan_progress and self.scan_progress.get('done') == self.scan_progress.get('total'):
                    self.status.setText(self.status.text().split('\n')[0]+'\n'+tr('Loading detection results…'))
                try: project, detected_project = self._off_ui_thread(self._import_detection)
                finally: self.scan_importing = False
                self._remember('Detect mosaics')
                self.project, self.current_id, self.dirty = project, None, True
                self.project_path=self.scan_project_path
                self._sync_project_choices()
                self.last_edit = None
                self.navigation_source = None
                self._list()
                self._refresh()
                self.status.setText(tr("Detection complete. Review checked regions before saving."))
                if self.project.get('detector',{}).get('object_slots'):
                    options=self.project['detector']
                    self.status.setText(tr('Detection complete: {slots} fixed object slots; {dropped} extra proposals omitted; {estimated} frames have estimated splits. Review before saving.',
                        slots=options['object_slots'],dropped=options.get('dropped_proposals',0),estimated=options.get('estimated_split_frames',0)))
                coverage=project.get('scan_status',{})
                if coverage and not coverage['complete']:
                    read=coverage['completed_stop']-coverage['first']; expected=coverage['requested_stop']-coverage['first']
                    self.status.setText(tr('Detection partially completed: kept {read}/{expected} frames. Source frames {first}–{last} remain unscanned; existing masks there were preserved.',
                        read=read,expected=expected,first=coverage['completed_stop'],last=coverage['requested_stop']-1))
                    self.status.setToolTip(self.status.text()+'\n'+tr('The decoder ended before the reported frame count. Metadata may overestimate frames, or decoding may have stopped early. Completed detection masks were retained.'))
                if getattr(self,'scan_missing',False):
                    read=sum(b-a for a,b in detected_project.get('scanned_ranges',[]))
                    expected=sum(b-a for a,b in self.scan_periods)
                    kept=self.scan_stop-self.scan_first-expected
                    self.status.setText(tr('Supplemental detection: {read}/{expected} new frames; {kept} protected frames kept. Save to keep the additions.',read=read,expected=expected,kept=kept))
                    if read<expected:
                        self.status.setToolTip(self.status.text()+'\n'+tr('The decoder ended before the reported frame count. Metadata may overestimate frames, or decoding may have stopped early. Completed detection masks were retained.'))
            except Exception as e:
                import traceback

                failed = True
                if self.scan_log is not None:
                    self.scan_log.write(traceback.format_exc())
                self.status.setText(str(e)[-350:]); self.status.setToolTip(str(e))
        else:
            lines=[line.strip() for line in self.scan_text.splitlines() if line.strip() and not line.startswith('kukkiri-warm:')]
            summary=lines[-1][-350:] if lines else tr('Detection was cancelled or failed')
            import re
            decode_failure=re.search(r'Video decoder failed at source frame (\d+)',self.scan_text)
            if decode_failure:
                summary=tr('Video decoding failed at source frame {frame}. The unread frames were not marked as detected.',frame=decode_failure.group(1))
            self.status.setText(summary)
            self.status.setToolTip(self.scan_text[-12000:])
            self.status.setText(self.status.text()+'\n'+tr('Saved detection batches can be resumed. Keep resume enabled and run detection again.'))
        stats=getattr(self,'scan_progress',None)
        if code==0 and stats and 'elapsed_s' in stats:
            elapsed=(getattr(self,'warm_last_report',None) or {}).get('scan_s',stats['elapsed_s'])
            fps=stats.get('average_fps',stats.get('fps'))
            self.status.setText(self.status.text()+'\n'+tr('Average detection speed {fps} fps · elapsed {elapsed} · resumed {cached} saved frames',
                fps=f'{fps:.1f}' if fps is not None else '—',elapsed=_duration_text(elapsed),cached=stats.get('cached',0)))
        if self.scan_log is not None:
            self.scan_log.write(f"\nWorker exit code: {code}; review import failed: {failed}\n")
        self._close_scan_log()
        if failed and self.scan_log_path is not None:
            self.status.setText(self.status.text() + "\n" + tr("Detection log: {path}", path=self.scan_log_path))
            self.status.setToolTip(self.status.toolTip()+'\n'+str(self.scan_log_path))
        if not self.scan_warm: self.worker.deleteLater()
        self.worker = None
        self.scan_temp.cleanup()
        self.scan_temp = None
        self.detect.setEnabled(self.can_detect)
        for group in (self.object_group,self.assignment_group,self.visibility_group,self.history_group,
                      self.anchor_group,self.region_range_group,self.shape_keys_group,self.motion_group):
            group.setEnabled(True)
        self.project_group.setEnabled(True)
        self.coverage_group.setEnabled(True)
        self.zoom_group.setEnabled(True)
        self.detect_group.setEnabled(True)
        self.model_memory.setEnabled(True); self._model_memory_details()
        self.reset_masks.setEnabled(True)
        self.reset_group.setEnabled(True)
        self.propagation_group.setEnabled(True)
        self.confidence_group.setEnabled(True)
        for widget in (self.canvas, self.timeline, self.frame_box, self.regions):
            widget.setEnabled(True)
        self._details()
        self.undo_button.setEnabled(bool(self.undo_stack))
        self.redo_button.setEnabled(bool(self.redo_stack))
        self.cancel_scan.setEnabled(False)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(True)
        self._detection_details()

    def _close_scan_log(self):
        if self.scan_log is not None:
            self.scan_log.finish()
            self.scan_log.file.close()
            self.scan_log = None

    def _reset_masks(self):
        if self._busy():
            return
        from kukkiri.cli import _seconds

        duration = self.project["frames"] / self.project["fps"]
        try:
            start, end = _seconds(self.reset_start.text().strip()), _seconds(self.reset_end.text().strip())
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 1e-8):
                raise ValueError
            first, stop = masks.frame_range(self.project, start, min(end, duration) - start)
        except ValueError:
            self.status.setText(tr("Reset times must satisfy 0 <= start < end <= {duration:.6f}s. Use seconds, mm:ss or hh:mm:ss.", duration=duration))
            return
        self.timer.stop()
        self.canvas.finish_stroke()
        project = masks.reset_period(self.project, first, stop)
        self._remember('Reset masks')
        self.project, self.current_id, self.dirty = project, None, True
        self.last_edit = None
        self.navigation_source = None
        self._list()
        self._refresh()
        self.status.setText(tr("Original masks restored from {start:.3f}s to {end:.3f}s (end excluded). Undo is available; Save keeps the reset.",
                               start=first / self.project["fps"], end=stop / self.project["fps"]))

    def chosen_settings(self):
        """This video's detection and mask choices, in the project's format."""
        return {"detector_backend":self.detector_controls.backend.currentData(),
                "detector_weights":self.detector_controls.weights.text(),
                "sensitivity":self.scan_sensitivity.currentData(),
                "custom_confidence":"true" if self.custom_confidence.isChecked() else "false",
                "confidence":self.confidence.value(),"gap":self.gap_box.value(),
                "mask_padding":self.mask_padding.value()}

    def _cancel_scan(self):
        if self.worker:
            self.worker.kill()
            self.worker.waitForFinished(5000)

    def _save(self):
        if self._busy():
            return
        try:
            self.canvas.finish_stroke()
            self.timer.stop()
            def write_project():
                masks.save(self.project,self.project_path,_checked_masks=self._checked_masks())
                return masks.fingerprint(self.project)
            self.saved_fingerprint=run_project_io(self,write_project,"Saving mask project…")
            self.dirty = False
            self.accept()
        except Exception as e:
            QMessageBox.warning(self, tr("Review and edit masks"), str(e))

    def done(self, result):
        self.canvas.cancel_move()
        if self.render_worker is not None:
            # Close once the render has stopped; ask about unsaved edits first.
            if result != QDialog.DialogCode.Accepted and self.dirty:
                if QMessageBox.question(self, tr("Review and edit masks"), tr("Discard unsaved mask edits?")) != QMessageBox.StandardButton.Yes:
                    return
                self.dirty=False
            self.close_after_render=result
            self._stop_review_render()
            self.status.setText(tr('Closing after the render stops…'))
            return
        if self.propagation_worker is not None:
            self._cancel_propagation()
            self.status.setText(tr("Cancelling propagation; wait for it to finish before closing"))
            return
        if result != QDialog.DialogCode.Accepted and self.dirty:
            if QMessageBox.question(self, tr("Review and edit masks"), tr("Discard unsaved mask edits?")) != QMessageBox.StandardButton.Yes:
                return
        self.continuity_closed=True
        self.continuity_timer.stop()
        self.cache_timeline_timer.stop()
        if self.cache_timeline_worker is not None:
            self.cache_timeline_worker.requestInterruption()
            if not self.cache_timeline_worker.wait(5000):
                self.continuity_closed=False
                return
        if self.continuity_worker is not None:
            self.continuity_worker.requestInterruption()
            if not self.continuity_worker.wait(5000):
                self.continuity_closed=False
                return
        self.timer.stop()
        self.meter_timer.stop(); self.meters.close()
        self._release_warm_detector()
        self._release_restoration_worker()
        self._cancel_scan()
        self._close_scan_log()
        QApplication.instance().removeEventFilter(self)
        self.timer.stop()
        self._stop_playback_buffer()
        self.frames.close()
        super().done(result)
