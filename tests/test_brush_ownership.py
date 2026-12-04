"""Brush ownership and colored previews use generated geometric media only."""
import copy

import cv2
import numpy as np
import pytest

from kukkiri import mask_objects,mask_review as masks

editor=pytest.importorskip('kukkiri.mask_editor')


@pytest.fixture
def dialog(tmp_path,monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    from PySide6.QtCore import QCoreApplication,QEvent
    from PySide6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    source=tmp_path/'generated-overlap.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),6,(96,64))
    assert writer.isOpened()
    for _ in range(3): writer.write(np.full((64,96,3),40,np.uint8))
    writer.release()
    d=editor.MaskReviewDialog(None,source,can_detect=False)
    a=masks.add_region(d.project,0,[[20/96,.2],[50/96,.2],[50/96,.8],[20/96,.8]],0,2)
    b=masks.add_region(d.project,0,[[40/96,.2],[80/96,.2],[80/96,.8],[40/96,.8]],0,2)
    owner_a=mask_objects.create(d.project,'Generated blue object',0,3,[a['id']])
    owner_b=mask_objects.create(d.project,'Generated orange object',0,3,[b['id']])
    a['enabled']=b['enabled']=False
    d.current_id=owner_a['id']; d._list(); d._select_id(owner_a['id'])
    d.object_edit.setChecked(False)
    d.brush_size.setValue(6)
    d.show(); app.processEvents()
    yield d,owner_a,owner_b
    d.dirty=False; d.reject(); d.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


def stroke(d,point):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    position=d.canvas._screen(point).toPoint()
    QTest.mousePress(d.canvas,Qt.MouseButton.LeftButton,pos=position)
    QTest.mouseRelease(d.canvas,Qt.MouseButton.LeftButton,pos=position)


def test_named_selection_remains_owner_when_toggling_brush_and_eraser(dialog):
    d,a,b=dialog
    untouched=copy.deepcopy(b)
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    info=d.canvas.brush_preview((70/96,30/64))
    assert info['object_id']==a['object_id'] and info['color']==tuple(a['object_color'])
    assert info['locked'] and not info['erasing']
    stroke(d,(70/96,30/64))
    assert masks.region_at(a,0,(64,96)).mask[30,70]
    assert b==untouched
    d.tool.setCurrentIndex(d.tool.findData('erase'))
    assert d.canvas.brush_preview((70/96,30/64))['object_id']==a['object_id']
    assert d.canvas.brush_preview((70/96,30/64))['erasing']
    stroke(d,(70/96,30/64))
    assert not masks.region_at(a,0,(64,96)).mask[30,70]
    assert b==untouched and d.current_id==a['id']


def test_named_eraser_outside_its_mask_never_changes_an_overlapping_object(dialog):
    d,a,b=dialog
    d.tool.setCurrentIndex(d.tool.findData('erase'))
    before=copy.deepcopy(d.project)
    history=len(d.undo_stack)
    stroke(d,(70/96,30/64))
    assert d.project==before and len(d.undo_stack)==history
    assert d.current_id==a['id']


def test_hidden_named_eraser_does_not_unhide_or_acquire_the_other_object(dialog):
    d,a,b=dialog
    mask_objects.set_hidden(d.project,a['object_id'],0,1,True)
    d._refresh(); d.tool.setCurrentIndex(d.tool.findData('erase'))
    before=copy.deepcopy(d.project)
    stroke(d,(45/96,30/64))
    assert d.project==before and mask_objects.hidden(a,0)
    assert d.canvas.brush_preview((45/96,30/64))['object_id']==a['object_id']


def test_explicit_owner_wins_over_other_selection_and_stale_lock_cannot_create_region(dialog):
    d,a,b=dialog
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    d.canvas.locked_region_id=a['id']
    d.canvas.region_id=b['id']
    assert d.canvas.brush_preview((70/96,30/64))['object_id']==a['object_id']
    d.canvas.locked_region_id='deleted-owner'
    before=copy.deepcopy(d.project)
    assert not d.canvas.brush_preview((70/96,30/64))['available']
    stroke(d,(70/96,30/64))
    assert d.project==before and d.canvas.stroke is None


def test_in_progress_stroke_is_tinted_with_its_owner_color_and_zoom_keeps_source_brush_size(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    d,a,b=dialog
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    d.canvas.zoom=3.; d.canvas._update_view(); d.canvas.update()
    point=(.5,.5)
    position=d.canvas._screen(point).toPoint()
    QTest.mousePress(d.canvas,Qt.MouseButton.LeftButton,pos=position)
    try:
        QApplication.processEvents()
        info=d.canvas.brush_preview()
        assert info['object_id']==a['object_id'] and info['color']==tuple(a['object_color'])
        assert d.brush_size.value()==d.canvas.brush_size==6
        color=d.canvas.grab().toImage().pixelColor(position)
        assert color.blue()>color.red()  # Selected blue object, not orange object or unowned green.
    finally:
        QTest.mouseRelease(d.canvas,Qt.MouseButton.LeftButton,pos=position)


def test_animated_object_part_is_authoritative_for_preview_and_brush_target(dialog):
    from kukkiri import mask_motion
    d,a,b=dialog
    animated=copy.deepcopy(a); animated['id']='generated-animated-part'
    desired=np.zeros((64,96),bool); desired[15:45,60:85]=True
    mask_motion.set_mask(animated,0,desired,(64,96),cuts=[])
    mask_motion.set_mask(animated,2,desired,(64,96),cuts=[])
    d.project['regions'].append(animated)
    d._list(); d._select_id(a['id']); d.object_edit.setChecked(False)
    d.canvas.region_id=a['id']
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    assert d.canvas._display_detection(a,(64,96)) is None
    assert d.canvas.brush_preview((65/96,30/64))['region_id']==animated['id']
    mask_objects.set_hidden(d.project,a['object_id'],0,1,True)
    assert d.canvas._display_detection(a,(64,96)) is None
    assert d.canvas._display_detection(animated,(64,96)) is None


def test_tab_cycles_named_brush_owners_and_preserves_tool_and_masks(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    d,a,b=dialog
    d.tool.setCurrentIndex(d.tool.findData('erase'))
    d.canvas.setFocus()
    before=copy.deepcopy(d.project)
    QTest.keyClick(d.canvas,Qt.Key.Key_Tab)
    assert d.canvas.brush_preview()['object_id']==b['object_id']
    assert d.current_id==b['id'] and d.tool.currentData()=='erase'
    QTest.keyClick(d.canvas,Qt.Key.Key_Tab)
    assert d.canvas.brush_preview()['object_id']==a['object_id']
    QTest.keyClick(d.canvas,Qt.Key.Key_Backtab,Qt.KeyboardModifier.ShiftModifier)
    assert d.canvas.brush_preview()['object_id']==b['object_id']
    assert d.project==before and not d.dirty
    d.object_name.setFocus()
    QTest.keyClick(d.object_name,Qt.Key.Key_Tab)
    assert d.current_id==b['id'] and not d.canvas.hasFocus()


def test_tab_skips_hidden_objects_and_disabled_fragments(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    d,a,b=dialog
    mask_objects.set_hidden(d.project,b['object_id'],0,1,True)
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    d.canvas.setFocus()
    QTest.keyClick(d.canvas,Qt.Key.Key_Tab)
    assert d.canvas.brush_preview()['object_id']==a['object_id']


def test_ctrl_wheel_changes_source_brush_size_without_zooming(dialog):
    from PySide6.QtCore import QPoint,QPointF,Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    d,a,b=dialog
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    zoom=d.canvas.zoom; size=d.brush_size.value()
    before=copy.deepcopy(d.project)
    def scroll(delta,control=True):
        position=QPointF(d.canvas.width()/2,d.canvas.height()/2)
        event=QWheelEvent(position,QPointF(d.canvas.mapToGlobal(position.toPoint())),QPoint(),QPoint(0,delta),
                          Qt.MouseButton.NoButton,Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.NoModifier,
                          Qt.ScrollPhase.ScrollUpdate,False)
        QApplication.sendEvent(d.canvas,event)
    scroll(60); assert d.brush_size.value()==size
    scroll(60); assert d.brush_size.value()==d.canvas.brush_size==size+5
    scroll(-120); assert d.brush_size.value()==size
    assert d.canvas.zoom==zoom and d.project==before and not d.dirty
    d.brush_size.setValue(512); scroll(120); assert d.canvas.brush_size==512
    d.brush_size.setValue(1); scroll(-120); assert d.canvas.brush_size==1
    scroll(120,control=False); assert d.canvas.zoom>zoom
    d.tool.setCurrentIndex(d.tool.findData('edit'))
    d.brush_size.setValue(65); zoom=d.canvas.zoom
    scroll(120)
    assert d.canvas.brush_size==70 and d.canvas.zoom==zoom

