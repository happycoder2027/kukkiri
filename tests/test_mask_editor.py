import copy
from pathlib import Path
import cv2
import numpy as np
import pytest

from kukkiri import mask_review as masks

editor = pytest.importorskip("kukkiri.mask_editor")


@pytest.fixture(autouse=True)
def confirmations(monkeypatch):
    """Destructive buttons ask first; answer Yes and record the questions."""
    asked = []
    monkeypatch.setattr(editor.MaskReviewDialog, "_confirm", lambda self, text: (asked.append(text), True)[1])
    return asked


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from kukkiri import health
    monkeypatch.setattr(health, "log_dir", lambda: tmp_path / "logs")
    path = tmp_path / "generated-shapes.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (96, 64))
    assert writer.isOpened()
    for fi in range(6):
        frame = np.full((64, 96, 3), 40 + fi * 10, np.uint8)
        cv2.rectangle(frame, (10 + fi, 15), (30 + fi, 40), (200, 100, 20), -1)
        writer.write(frame)
    writer.release()
    d = editor.MaskReviewDialog(None, path, can_detect=False)
    d.show()
    app.processEvents()
    yield d
    d.dirty = False
    d.reject()
    d.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_user_can_draw_keyframes_adjust_range_and_save(dialog):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    rect = dialog.canvas.image_rect
    dialog._new()
    a = QPoint(int(rect.x() + rect.width() * .2), int(rect.y() + rect.height() * .2))
    b = QPoint(int(rect.x() + rect.width() * .4), int(rect.y() + rect.height() * .6))
    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(dialog.canvas, b)
    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, pos=b)
    assert len(dialog.project["regions"]) == 1
    dialog.end.setValue(5)
    dialog.timeline.setValue(5)
    dialog.tool.setCurrentIndex(dialog.tool.findData("edit"))
    dialog._edited([[.4, .2], [.6, .2], [.6, .6], [.4, .6]])
    region = dialog.project["regions"][0]
    assert region["start"] == 0 and region["end"] == 5
    assert [k["frame"] for k in region["keyframes"]] == [0, 5]
    dialog._save()
    saved = masks.load(dialog.project_path, dialog.src)
    assert len(saved["regions"][0]["keyframes"]) == 2


def test_compact_layout_leaves_room_for_brushing_and_has_contextual_hover_help(dialog):
    from PySide6.QtCore import QEvent,QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication,QToolTip
    app=QApplication.instance()
    dialog.resize(1150,730); app.processEvents()
    assert dialog.height()==730
    assert dialog.canvas.height()>=400
    assert not dialog.continuity_label.wordWrap()
    assert dialog.continuity_label.height()<40
    # Leave room beyond the platform font's minimum control widths.
    dialog.resize(max(1150,dialog.minimumSizeHint().width()+300),730); app.processEvents()
    dialog.editor_splitter.setSizes([0,10000]); app.processEvents()
    narrow=dialog.canvas.width()
    dialog.editor_splitter.setSizes([10000,0]); app.processEvents()
    assert dialog.canvas.width()>narrow
    tip=dialog.export_preview.toolTip()
    assert editor.tr("Orange shows export coverage beyond green masks, including normal feathering and extra expansion. Erased areas stay protected; named or animated masks keep exact outlines. Updates after a brush stroke. Saved detection masks stay unchanged.") in tip
    point=QPoint(4,4)
    app.sendEvent(dialog.export_preview,QHelpEvent(QEvent.Type.ToolTip,point,dialog.export_preview.mapToGlobal(point)))
    assert QToolTip.isVisible() and QToolTip.text()==tip
    QToolTip.hideText()
    assert '[ ]' in dialog.editor_help.toolTip()
    assert editor.tr("Brush edits affect only the current frame. Other frames keep their original segmentation; polygon keyframes still interpolate motion.") in dialog.brush_size.toolTip()


def wheel_canvas(dialog,delta,point=None):
    from PySide6.QtCore import QPoint,QPointF,Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    canvas=dialog.canvas
    point=point or QPointF(canvas.width()/2,canvas.height()/2)
    event=QWheelEvent(point,QPointF(canvas.mapToGlobal(point.toPoint())),QPoint(),QPoint(0,delta),
                      Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False)
    QApplication.sendEvent(canvas,event); QApplication.processEvents()


def test_cursor_zoom_pan_reset_and_frame_navigation_do_not_edit_masks(dialog):
    import copy
    from PySide6.QtCore import QPoint,QPointF,Qt
    from PySide6.QtTest import QTest
    before=copy.deepcopy(dialog.project)
    for _ in range(6): wheel_canvas(dialog,120)
    point=QPointF(dialog.canvas.width()*.55,dialog.canvas.height()*.45)
    anchor=dialog.canvas._normal(point)
    wheel_canvas(dialog,120,point)
    np.testing.assert_allclose(dialog.canvas._normal(point),anchor,atol=1e-9)
    zoom=dialog.canvas.zoom; center=editor.QPointF(dialog.canvas.view_center)
    start=QPoint(dialog.canvas.width()//2,dialog.canvas.height()//2)
    QTest.mousePress(dialog.canvas,Qt.MouseButton.MiddleButton,pos=start)
    QTest.mouseMove(dialog.canvas,start+QPoint(40,25))
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.MiddleButton,pos=start+QPoint(40,25))
    assert dialog.canvas.view_center!=center and dialog.canvas.stroke is None
    dialog.timeline.setValue(1)
    assert dialog.canvas.zoom==zoom
    assert dialog.project==before and not dialog.dirty
    dialog.zoom_reset.click()
    assert dialog.canvas.zoom==1. and dialog.canvas.view_center==QPointF(.5,.5)
    assert dialog.canvas.image_rect.width()<=dialog.canvas.width()+1e-6
    assert dialog.canvas.image_rect.height()<=dialog.canvas.height()+1e-6


@pytest.mark.parametrize("mode", ["edit","transform","paint","erase","rectangle","polygon"])
def test_right_drag_pans_in_every_tool_without_editing_or_opening_menu(dialog,mode):
    import copy
    from PySide6.QtCore import QPoint,Qt
    from PySide6.QtTest import QTest
    canvas=dialog.canvas
    dialog.tool.setCurrentIndex(dialog.tool.findData(mode))
    for _ in range(6): wheel_canvas(dialog,120)
    if mode=="polygon": canvas.draft=[[.2,.2],[.4,.2],[.3,.4]]
    before=copy.deepcopy(dialog.project); draft=copy.deepcopy(canvas.draft)
    center=editor.QPointF(canvas.view_center); menus=[]
    canvas.context_requested.disconnect()
    canvas.context_requested.connect(menus.append)
    start=QPoint(canvas.width()//2,canvas.height()//2)
    QTest.mousePress(canvas,Qt.MouseButton.RightButton,pos=start)
    QTest.mouseMove(canvas,start+QPoint(40,25))
    assert editor.QWidget.cursor(canvas).shape()==Qt.CursorShape.ClosedHandCursor
    QTest.mousePress(canvas,Qt.MouseButton.LeftButton,pos=start+QPoint(40,25))
    # An unrelated release must not stop a right-button pan.
    QTest.mouseRelease(canvas,Qt.MouseButton.LeftButton,pos=start+QPoint(40,25))
    assert canvas.pan_drag is not None
    QTest.mouseRelease(canvas,Qt.MouseButton.RightButton,pos=start+QPoint(40,25))
    assert canvas.view_center!=center and canvas.pan_drag is None
    assert canvas.stroke is None and canvas.move_drag is None
    assert canvas.draft==draft and dialog.project==before and not dialog.dirty
    assert not menus


def test_right_click_jitter_opens_menu_only_after_release(dialog):
    from PySide6.QtCore import QPoint,Qt
    from PySide6.QtTest import QTest
    canvas=dialog.canvas; menus=[]
    canvas.context_requested.disconnect()
    canvas.context_requested.connect(menus.append)
    start=QPoint(canvas.width()//2,canvas.height()//2)
    QTest.mousePress(canvas,Qt.MouseButton.RightButton,pos=start)
    QTest.mouseMove(canvas,start+QPoint(1,1))
    assert not menus
    QTest.mouseRelease(canvas,Qt.MouseButton.RightButton,pos=start+QPoint(1,1))
    assert len(menus)==1 and not dialog.dirty


def test_right_click_still_finishes_polygon(dialog):
    from PySide6.QtCore import QPoint,Qt
    from PySide6.QtTest import QTest
    dialog.tool.setCurrentIndex(dialog.tool.findData("polygon"))
    canvas=dialog.canvas; canvas.draft=[[.2,.2],[.4,.2],[.3,.4]]
    QTest.mouseClick(canvas,Qt.MouseButton.RightButton,pos=QPoint(canvas.width()//2,canvas.height()//2))
    assert len(dialog.project["regions"])==1 and not canvas.draft


def test_frame_navigation_cancels_pan_without_a_stray_menu(dialog):
    from PySide6.QtCore import QPoint,Qt
    from PySide6.QtTest import QTest
    canvas=dialog.canvas; menus=[]
    canvas.context_requested.disconnect()
    canvas.context_requested.connect(menus.append)
    for _ in range(6): wheel_canvas(dialog,120)
    start=QPoint(canvas.width()//2,canvas.height()//2)
    QTest.mousePress(canvas,Qt.MouseButton.RightButton,pos=start)
    QTest.mouseMove(canvas,start+QPoint(40,25))
    dialog.timeline.setValue(1)
    assert canvas.pan_drag is None
    assert editor.QWidget.cursor(canvas).shape()==Qt.CursorShape.ArrowCursor
    QTest.mouseRelease(canvas,Qt.MouseButton.RightButton,pos=start+QPoint(40,25))
    assert not menus and not dialog.dirty


def test_zoomed_brush_uses_source_pixels_and_overlay_memory_stays_bounded(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    dialog.tool.setCurrentIndex(dialog.tool.findData('paint'))
    dialog.brush_size.setValue(6)
    for _ in range(22): wheel_canvas(dialog,120)
    assert dialog.canvas.zoom<=32.
    enabled,_,_,_=dialog.canvas.overlay_layers(dialog.frame.shape[:2])
    assert max(enabled.shape)<=2048 and enabled.size<=dialog.frame.shape[0]*dialog.frame.shape[1]
    position=dialog.canvas._screen((.5,.5)).toPoint()
    QTest.mouseClick(dialog.canvas,Qt.MouseButton.LeftButton,pos=position)
    region=dialog._region()
    assert region is not None and masks.region_at(region,0,(64,96)).mask[32,48]
    assert dialog.brush_size.value()==6
    dialog.zoom_reset.click()
    assert masks.region_at(region,0,(64,96)).mask[32,48]


def finish_tracking(dialog):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    try:
        for _ in range(200):
            QApplication.processEvents()
            if dialog.propagation_worker is None:
                return
            QTest.qWait(20)
        pytest.fail("Synthetic propagation worker did not finish")
    finally:
        if dialog.propagation_worker is not None:
            dialog._cancel_propagation()
            dialog.propagation_worker.wait(5000)
            QApplication.processEvents()


def finish_continuity(dialog):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    for _ in range(200):
        QApplication.processEvents()
        if dialog.continuity_profile is not None and dialog.continuity_worker is None and not dialog.continuity_timer.isActive():
            return
        QTest.qWait(10)
    pytest.fail("Generated continuity preview did not finish")


def ctrl_box(dialog, point):
    from PySide6.QtCore import QPoint,Qt
    from PySide6.QtTest import QTest
    r=dialog.canvas.image_rect
    position=QPoint(round(r.x()+point[0]*r.width()),round(r.y()+point[1]*r.height()))
    QTest.mouseClick(dialog.canvas,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.ControlModifier,pos=position)


@pytest.mark.parametrize("mode",["edit","paint","erase","rectangle","polygon"])
def test_ctrl_canvas_multiselects_and_toggles_without_editing_in_any_tool(dialog,mode):
    import copy
    a=masks.add_region(dialog.project,0,[[.1,.2],[.3,.2],[.3,.6],[.1,.6]],0,5)
    b=masks.add_region(dialog.project,0,[[.6,.2],[.8,.2],[.8,.6],[.6,.6]],0,5)
    dialog._list()
    dialog._refresh()
    dialog.tool.setCurrentIndex(dialog.tool.findData(mode))
    before=copy.deepcopy(dialog.project)
    ctrl_box(dialog,(.2,.4))
    ctrl_box(dialog,(.7,.4))
    selected={i.data(editor.Qt.ItemDataRole.UserRole) for i in dialog.regions.selectedItems()}
    assert selected==dialog.canvas.selected_ids=={a["id"],b["id"]}
    assert dialog.merge_button.isEnabled()
    assert dialog.project==before and not dialog.undo_stack and not dialog.dirty
    ctrl_box(dialog,(.2,.4))
    assert dialog.canvas.selected_ids=={b["id"]} and not dialog.merge_button.isEnabled()


def test_ctrl_canvas_selection_across_frames_can_merge_into_one_continuous_region(dialog):
    a=masks.add_region(dialog.project,0,[[.1,.2],[.3,.2],[.3,.6],[.1,.6]])
    b=masks.add_region(dialog.project,1,[[.6,.2],[.8,.2],[.8,.6],[.6,.6]])
    dialog._list()
    dialog._refresh()
    ctrl_box(dialog,(.2,.4))
    dialog.timeline.setValue(1)
    ctrl_box(dialog,(.7,.4))
    assert dialog.canvas.selected_ids=={a["id"],b["id"]}
    dialog.merge_button.click()
    assert len(dialog.project["regions"])==1
    finish_continuity(dialog)
    assert dialog.continuity_profile["runs"]==[(0,1)]
    assert editor.tr("Frame {frame}: eligible for previous-frame smoothing history.",frame=1) in dialog.continuity_label.toolTip()
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    assert set(saved["regions"][0]["samples"])=={"0","1"}


def test_overlapping_box_borders_can_select_both_regions(dialog):
    points=[[.2,.2],[.5,.2],[.5,.6],[.2,.6]]
    a=masks.add_region(dialog.project,0,points,0,5)
    b=masks.add_region(dialog.project,0,points,0,5)
    dialog._list()
    dialog._refresh()
    ctrl_box(dialog,(.2,.4))
    ctrl_box(dialog,(.2,.4))
    assert dialog.canvas.selected_ids=={a["id"],b["id"]}


def test_continuity_hint_shows_gap_cut_and_brushing_preserves_identity(dialog):
    region,_=add_segmented_region(dialog)
    dialog.project["cuts"]=[3]
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    dialog.brush_size.setValue(6)
    stroke(dialog,(.6,.5))
    dialog.timeline.setValue(4)
    stroke(dialog,(.65,.5))  # No F/propagation: same selected ID is sufficient.
    finish_continuity(dialog)
    assert dialog.current_id==region["id"]
    assert dialog.continuity_profile["runs"]==[(0,2),(3,5)]
    dialog.timeline.setValue(3)
    assert editor.tr("Frame {frame}: history starts here.",frame=3) in dialog.continuity_label.toolTip()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(512)
    stroke(dialog,(.5,.5))
    finish_continuity(dialog)
    assert dialog.continuity_profile["runs"]==[(0,2),(4,5)]
    assert editor.tr("Frame {frame}: no mask here; history is interrupted.",frame=3) in dialog.continuity_label.toolTip()


def test_merge_counter_distinguishes_checked_boxes_from_multiselection_and_shows_error(dialog):
    points=[[.2,.2],[.4,.2],[.4,.4],[.2,.4]]
    masks.add_region(dialog.project,0,points,0,5)
    masks.add_region(dialog.project,0,points,0,5)
    dialog._list()
    assert not dialog.merge_button.isEnabled()  # Both enabled, neither selected.
    dialog.regions.selectAll()
    assert dialog.merge_button.isEnabled()
    dialog.regions.item(1).setCheckState(editor.Qt.CheckState.Unchecked)
    dialog.merge_button.click()
    assert len(dialog.project["regions"])==2
    assert dialog.merge_selection_label.text()==editor.tr("Only enabled regions can be merged. Check the intended regions first.")


def test_continuity_preview_defers_without_spinning_when_another_worker_is_busy(dialog,monkeypatch):
    monkeypatch.setattr(dialog,"_busy",lambda:True)
    # A cancelled older preview schedules its replacement immediately.
    # That replacement must back off if detection/propagation has since started.
    dialog.continuity_timer.start(0)
    dialog._launch_continuity()
    assert dialog.continuity_worker is None
    assert dialog.continuity_timer.isActive() and dialog.continuity_timer.interval()>=100
    dialog.continuity_timer.stop()


def move_point(dialog,point):
    from PySide6.QtCore import QPoint
    r=dialog.canvas.image_rect
    return QPoint(round(r.x()+point[0]*r.width()),round(r.y()+point[1]*r.height()))


@pytest.mark.parametrize("named",[False,True])
def test_move_translates_irregular_mask_and_hole_on_current_frame_and_preserves_identity(dialog,named):
    mode="edit"
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,original=add_segmented_region(dialog)
    if named:
        dialog.object_name.setText("A"); dialog.object_new.click()
        region=dialog._region()
    add,erase=masks.brush_layers(region,0,(64,96)); erase[27:32,22:27]=True
    masks.set_brush(region,0,add,erase)
    source=masks.region_at(region,0,(64,96)).mask.copy()
    other=masks.add_region(dialog.project,0,[[.8,.1],[.9,.1],[.9,.2],[.8,.2]],0,5)
    untouched=copy.deepcopy(other)
    dialog._list(); dialog._select_id(region["id"])
    dialog.tool.setCurrentIndex(dialog.tool.findData(mode))
    before=copy.deepcopy(dialog.project)
    start=move_point(dialog,(.25,.47)); end=move_point(dialog,(.5,.595))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(dialog.canvas,end)
    assert dialog.canvas.move_drag is not None and dialog.project==before
    dx,dy=dialog.canvas.move_drag["offset"]
    assert abs(dx-24)<=1 and abs(dy-8)<=1
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=end)
    expected=np.zeros_like(source); expected[dy:,dx:]=source[:-dy,:-dx]
    np.testing.assert_array_equal(masks.region_at(region,0,(64,96)).mask,expected)
    assert other==untouched and len(dialog.undo_stack)==1+(1 if named else 0)
    np.testing.assert_array_equal(masks.region_at(region,1,(64,96)).mask,original)
    assert region["id"]==before["regions"][-2]["id"]
    if named: assert region["object_id"]==before["regions"][-2]["object_id"]
    dialog._undo(); assert dialog.project==before
    dialog._redo(); dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    saved_region=next(r for r in saved["regions"] if r["id"]==region["id"])
    np.testing.assert_array_equal(masks.region_at(saved_region,0,(64,96)).mask,expected)


def test_move_clamps_at_edges_without_losing_pixels_and_can_be_carried_forward(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,original=add_segmented_region(dialog)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_V)
    assert dialog.canvas.mode=="edit"
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=move_point(dialog,(.25,.47)))
    end=move_point(dialog,(.99,.99))
    QTest.mouseMove(dialog.canvas,end)
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=end)
    moved=masks.region_at(region,0,(64,96)).mask.copy()
    assert moved.sum()==original.sum()
    assert masks.mask_bounds(moved)[2:]==(96,64)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D); QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.fi==1
    np.testing.assert_array_equal(masks.region_at(region,1,(64,96)).mask,moved)


def test_move_preview_escape_and_click_without_drag_do_not_change_masks(dialog):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    add_segmented_region(dialog)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_V)
    before=copy.deepcopy(dialog.project)
    start=move_point(dialog,(.25,.47)); end=move_point(dialog,(.5,.6))
    QTest.mouseClick(dialog.canvas,Qt.MouseButton.LeftButton,pos=start)
    assert not dialog.undo_stack
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(dialog.canvas,end)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_Escape)
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=end)
    assert dialog.isVisible() and dialog.canvas.move_drag is None
    assert dialog.project==before and not dialog.undo_stack


def test_motion_keys_interpolate_drag_and_resize_and_allow_inbetween_edits(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from kukkiri.mask_motion import pose
    add_segmented_region(dialog)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_K)
    assert dialog.tool.currentData()=="transform"
    assert set(dialog._region()["motion_keys"])=={"0"}
    dialog.timeline.setValue(4)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_K)
    r=dialog._region()
    first=pose(r,0)[0]
    a=move_point(dialog,(.25,.47)); b=move_point(dialog,(.5,.595))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=a)
    QTest.mouseMove(dialog.canvas,b); QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=b)
    end=masks.region_at(r,4,(64,96)).box
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=move_point(dialog,(end[2]/96,end[3]/64)))
    dest=move_point(dialog,((end[2]+10)/96,(end[3]+8)/64))
    QTest.mouseMove(dialog.canvas,dest); QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=dest)
    last=pose(r,4)[0]
    assert last[0]>first[0] and last[2]-last[0]>first[2]-first[0]
    mid=pose(r,2)[0]
    np.testing.assert_allclose(mid,(np.asarray(first)+last)/2)
    dialog.timeline.setValue(2)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_V)
    box=masks.region_at(r,2,(64,96)).box
    center=((box[0]+box[2])/192,(box[1]+box[3])/128)
    a=move_point(dialog,center); b=move_point(dialog,(center[0]+.04,center[1]))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=a)
    QTest.mouseMove(dialog.canvas,b); QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=b)
    assert set(r["motion_keys"])=={"0","2","4"}
    dialog._undo(); assert set(dialog._region()["motion_keys"])=={"0","4"}
    dialog._redo(); dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    assert set(saved["regions"][0]["motion_keys"])=={"0","2","4"}


def test_select_jump_then_k_creates_two_keys_even_when_target_was_missing(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    r,_=add_segmented_region(dialog)
    r["end"]=0; r["samples"]={"0":r["samples"]["0"]}
    dialog.timeline.setValue(4)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_K)
    assert set(dialog._region()["motion_keys"])=={"0","4"}
    assert all(masks.region_at(dialog._region(),fi,(64,96)) is not None for fi in range(5))
    dialog.motion_clear.click()
    assert not dialog._region().get("motion_keys") and dialog._region()["end"]==0


def test_delete_key_removes_named_object_parts_but_keeps_text_editing(dialog):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    auto,_=add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    obj=dialog._region()
    part=copy.deepcopy(obj); part.update(id="object-second-part",start=3,end=5)
    dialog.project["regions"].append(part); dialog._list()
    dialog.object_rename.setText("AB"); dialog.object_rename.setCursorPosition(1)
    QTest.keyClick(dialog.object_rename,Qt.Key.Key_Delete)
    assert dialog.object_rename.text()=="A" and len(dialog.project["regions"])==3
    before=copy.deepcopy(dialog.project)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_Delete)
    assert dialog.project["regions"]==[auto]
    dialog._undo(); assert dialog.project==before


def test_rename_updates_all_object_parts_without_changing_masks_and_is_undoable(dialog):
    import copy
    add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    r=dialog._region(); before=copy.deepcopy(dialog.project)
    oid=r["object_id"]; original=masks.region_at(r,0,(64,96)).mask.copy()
    dialog.object_rename.setText("Moving A"); dialog.object_rename_button.click()
    assert dialog._region()["object_id"]==oid and dialog._region()["object_name"]=="Moving A"
    np.testing.assert_array_equal(masks.region_at(dialog._region(),0,(64,96)).mask,original)
    dialog._undo(); assert dialog.project==before


@pytest.mark.parametrize("surface",["canvas","list"])
def test_rightclick_menu_deletes_selected_object_from_either_surface(dialog,surface):
    from PySide6.QtCore import Qt,QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    auto,_=add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    errors=[]
    def choose():
        menu=QApplication.activePopupWidget()
        try:
            assert isinstance(menu,editor.QMenu)
            texts=[a.text() for a in menu.actions()]
            assert editor.tr("Rename object") in texts
            next(a for a in menu.actions() if a.text()==editor.tr("Delete whole object / region (Shift+Delete)")).trigger()
        except Exception as error: errors.append(error)
        finally:
            if menu is not None: menu.close()
    QTimer.singleShot(0,choose)
    if surface=="canvas":
        QTest.mouseClick(dialog.canvas,Qt.MouseButton.RightButton,pos=move_point(dialog,(.25,.47)))
    else:
        item=dialog.regions.currentItem()
        dialog._list_menu(dialog.regions.visualItemRect(item).center())
    assert dialog.project["regions"]==[auto]
    assert not errors


def test_unfocused_input_wheel_scrolls_panel_without_changing_value(dialog):
    from PySide6.QtCore import QPoint,QPointF,Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication,QScrollArea
    add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    dialog._show_task('keys')
    field=dialog.object_gap; scroll=dialog.task_scrolls['keys']
    dialog.canvas.setFocus(); QApplication.processEvents()
    bar=scroll.verticalScrollBar(); bar.setValue(0)
    value=field.value()
    def wheel():
        event=QWheelEvent(QPointF(5,5),QPointF(field.mapToGlobal(QPoint(5,5))),QPoint(),QPoint(0,-120),
                          Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
        QApplication.sendEvent(field,event)
    wheel()
    assert field.value()==value and bar.value()>0
    field.setFocus(Qt.FocusReason.MouseFocusReason); QApplication.processEvents()
    assert field.hasFocus()
    wheel(); assert field.value()!=value


def test_alt_rightclick_temporarily_erases_without_opening_object_menu(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    r,_=add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    dialog.brush_size.setValue(6)
    position=move_point(dialog,(.25,30/64))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.RightButton,Qt.KeyboardModifier.AltModifier,pos=position)
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.RightButton,Qt.KeyboardModifier.AltModifier,pos=position)
    assert not masks.region_at(r,0,(64,96)).mask[30,24]


def test_delete_in_motion_key_list_removes_key_instead_of_object(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    add_segmented_region(dialog)
    dialog.motion_add.click(); dialog.timeline.setValue(4); dialog.motion_add.click()
    item=next(dialog.keys.item(i) for i in range(dialog.keys.count()) if dialog.keys.item(i).data(Qt.ItemDataRole.UserRole)==4)
    dialog.keys.setCurrentItem(item)
    QTest.keyClick(dialog.keys,Qt.Key.Key_Delete)
    assert len(dialog.project["regions"])==1 and set(dialog._region()["motion_keys"])=={"0"}


@pytest.mark.parametrize("named",[False,True])
def test_explicit_carry_modes_keep_only_drawing_or_copy_whole_selected_mask(dialog,named):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    add_segmented_region(dialog)
    if named:
        dialog.object_name.setText("A"); dialog.object_new.click()
    r=dialog._region()
    target=np.zeros((64,96),bool); target[5:12,5:12]=True
    r["samples"]["1"]={"box":[5/96,5/64,12/96,12/64],"mask":masks.pack_mask(target)}
    r["samples"]["2"]={"box":[5/96,5/64,12/96,12/64],"mask":masks.pack_mask(target)}
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint")); dialog.brush_size.setValue(6)
    stroke(dialog,(.7,.7))
    dialog.carry_mode.setCurrentIndex(dialog.carry_mode.findData("exact"))
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D); QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    exact=masks.region_at(r,1,(64,96)).mask
    assert exact[30,24] and exact[44,67] and not exact[8,8]
    dialog.carry_mode.setCurrentIndex(dialog.carry_mode.findData("correction"))
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D); QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    correction=masks.region_at(r,2,(64,96)).mask
    assert correction[8,8] and correction[44,67] and not correction[30,24]


def test_correction_only_backward_keeps_destination_and_rejects_untouched_detection(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    r,_=add_segmented_region(dialog)
    dialog.carry_mode.setCurrentIndex(dialog.carry_mode.findData("correction"))
    dialog.forward_button.click()
    assert dialog.fi==0 and not dialog.undo_stack
    dialog.timeline.setValue(2)
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint")); dialog.brush_size.setValue(6)
    stroke(dialog,(.7,.7))
    dialog.timeline.setValue(1)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F,Qt.KeyboardModifier.ShiftModifier)
    assert dialog.fi==1 and masks.region_at(r,1,(64,96)).mask[44,67]
    assert masks.region_at(r,1,(64,96)).mask[30,24]


@pytest.mark.parametrize("scenario",["copied","animation","outside_animation"])
def test_reopened_forwarded_mask_brush_commit_matches_preview_and_keeps_old_coverage(dialog,scenario):
    from PySide6.QtCore import Qt,QCoreApplication,QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from kukkiri import mask_motion
    r,_=add_segmented_region(dialog)
    dialog._copy_carry_mask(r,4,masks.region_at(r,0,(64,96)))
    if scenario!="copied":
        mask_motion.add(r,0,(64,96))
        mask_motion.add(r,1 if scenario=="outside_animation" else 5,(64,96))
    dialog._save()
    reopened=[]
    try:
        d=editor.MaskReviewDialog(None,dialog.src,can_detect=False)
        reopened.append(d); d.show(); QApplication.processEvents()
        d._select_id(r["id"]); d.timeline.setValue(4)
        before=masks.region_at(d._region(),4,(64,96)).mask.copy()
        d.tool.setCurrentIndex(d.tool.findData("paint")); d.brush_size.setValue(6)
        position=move_point(d,(.7,.5))
        QTest.mousePress(d.canvas,Qt.MouseButton.LeftButton,pos=position)
        s=d.canvas.stroke
        preview=(s["visible_base"]|s["patch_add"].astype(bool))&~s["patch_erase"].astype(bool)
        QTest.mouseRelease(d.canvas,Qt.MouseButton.LeftButton,pos=position)
        after=masks.region_at(d._region(),4,(64,96)).mask.copy()
        np.testing.assert_array_equal(after,preview)
        assert after[32,67] and np.all(after[before])
        d.timeline.setValue(3); d.timeline.setValue(4)
        np.testing.assert_array_equal(masks.region_at(d._region(),4,(64,96)).mask,after)
        d._undo(); np.testing.assert_array_equal(masks.region_at(d._region(),4,(64,96)).mask,before)
        d._redo(); d._save()
        saved=masks.load(d.project_path,d.src)
        final=next(part for part in saved["regions"] if part["id"]==r["id"])
        np.testing.assert_array_equal(masks.region_at(final,4,(64,96)).mask,after)
        add,_=masks.carry_correction(final,4,(64,96))
        assert add[32,67] and not add[30,24]
    finally:
        for d in reopened:
            d.dirty=False; d.reject(); d.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


def test_drawing_correction_moves_with_the_mask_before_carrying(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    r,_=add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint")); dialog.brush_size.setValue(6)
    stroke(dialog,(.6,.5))
    QTest.keyClick(dialog.canvas,Qt.Key.Key_V)
    a=move_point(dialog,(.25,.47)); b=move_point(dialog,(.35,.47))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=a)
    QTest.mouseMove(dialog.canvas,b)
    dx,dy=dialog.canvas.move_drag["offset"]
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=b)
    patch,_=masks.carry_correction(r,0,(64,96))
    assert patch[32+dy,57+dx] and not patch[30,24]
    dialog.carry_mode.setCurrentIndex(dialog.carry_mode.findData("correction"))
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert masks.region_at(r,1,(64,96)).mask[32+dy,57+dx]


def test_switching_detectors_creates_a_separate_variant_without_overwriting_saved_masks(dialog,monkeypatch):
    from pathlib import Path
    r,_=add_segmented_region(dialog)
    masks.save(dialog.project,dialog.project_path)
    original=dialog.project_path; contents=original.read_bytes()
    dialog.detector_controls.backend.setCurrentIndex(dialog.detector_controls.backend.findData("lada-v4-fast"))
    dialog.detect_action.setCurrentIndex(dialog.detect_action.findData('redetect'))
    calls=[]
    monkeypatch.setattr(editor.QProcess,"start",lambda self,program,args:calls.append(args))
    dialog._start_detection()
    assert calls[0][calls[0].index("--detector")+1]=="lada-v4-fast"
    fresh=masks.inspect_source(dialog.src)
    fresh["detector"]={"backend":"lada-v4-fast"}
    masks.save(fresh,dialog.scan_output)
    dialog._scan_done(0)
    assert dialog.project_path!=original and "lada-v4-fast" in dialog.project_path.name
    variant=dialog.project_path
    dialog._save()
    assert original.read_bytes()==contents and variant.exists()
    saved=masks.load(variant,dialog.src)
    assert saved["detector"]["backend"]=="lada-v4-fast"


def test_save_as_and_variant_picker_keep_both_projects(dialog,monkeypatch):
    import copy
    r,_=add_segmented_region(dialog)
    masks.save(dialog.project,dialog.project_path)
    original=dialog.project_path; contents=original.read_bytes()
    alternate=masks.variant_path(dialog.src,"experiment")
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint")); stroke(dialog,(.7,.5))
    expected=copy.deepcopy(dialog.project)
    monkeypatch.setattr(editor.QFileDialog,"getSaveFileName",lambda *a:(str(alternate),""))
    dialog._save_as()
    assert dialog.project_path==alternate and dialog.isVisible()
    assert original.read_bytes()==contents and masks.load(alternate,dialog.src)==expected
    index=dialog.project_choices.findData(str(original.resolve()))
    dialog._choose_variant(index)
    assert dialog.project_path==original and not dialog.project["regions"][0].get("brushes")
    index=dialog.project_choices.findData(str(alternate.resolve()))
    dialog._choose_variant(index)
    assert dialog.project==expected


def test_failed_alternate_detection_keeps_current_variant_binding(dialog,monkeypatch):
    original=dialog.project_path
    dialog.detector_controls.backend.setCurrentIndex(dialog.detector_controls.backend.findData("lada-v4-fast"))
    monkeypatch.setattr(editor.QProcess,"start",lambda *a:None)
    dialog._start_detection(); dialog._scan_done(1)
    assert dialog.project_path==original


def test_save_failure_keeps_edits_and_previous_file_intact(dialog,monkeypatch):
    add_segmented_region(dialog)
    masks.save(dialog.project,dialog.project_path)
    original=dialog.project_path.read_bytes()
    dialog.dirty=True
    warnings=[]
    monkeypatch.setattr(editor.QMessageBox,"warning",lambda *args:warnings.append(args[-1]))
    def fail(*args,**kwargs): raise OSError("generated write failure")
    monkeypatch.setattr(masks,"save",fail)
    dialog._save()
    assert dialog.dirty and dialog.isVisible()
    assert dialog.project_path.read_bytes()==original and warnings==["generated write failure"]


def test_export_coverage_matches_export_alpha_and_does_not_edit_saved_masks(dialog):
    import copy
    from kukkiri.geometry import blend_mask
    r,original=add_segmented_region(dialog)
    before=copy.deepcopy(dialog.project)
    dialog.mask_padding.setValue(8)
    assert dialog.export_preview.isChecked() and dialog.canvas.preview_export
    actual=dialog.canvas.export_coverage((64,96))
    expected=blend_mask(original,(0,0,96,64),(64,96),8)[...,0]
    np.testing.assert_array_equal(actual,expected)
    assert (actual>0).sum()>original.sum()
    assert dialog.project==before


def test_export_preview_honors_erased_pixels_and_reuses_coverage_between_repaints(dialog,monkeypatch):
    from kukkiri import geometry
    r,original=add_segmented_region(dialog)
    erase=np.zeros_like(original); erase[20:27,25:31]=True
    r["samples"]["0"]["erase_mask"]=masks.pack_mask(erase)
    dialog._refresh(); dialog.mask_padding.setValue(8)
    calls=[]; blend=geometry.blend_mask
    def counted(*args,**kwargs): calls.append(1); return blend(*args,**kwargs)
    monkeypatch.setattr(geometry,"blend_mask",counted)
    first=dialog.canvas.export_coverage((64,96))
    assert not first[20:27,25:31].any()
    assert dialog.canvas.export_coverage((64,96)) is first and len(calls)==1


def test_export_preview_keeps_named_object_outlines_exact(dialog):
    r,_=add_segmented_region(dialog)
    dialog._select_id(r["id"])
    dialog.object_name.setText("Generated object")
    dialog.object_new.click()
    obj=dialog._region()
    r["enabled"]=False
    dialog.mask_padding.setValue(16); dialog._refresh()
    actual=dialog.canvas.export_coverage((64,96))
    mask=masks.region_at(obj,0,(64,96)).mask
    assert actual[mask].any() and not actual[~mask].any()


def test_link_unifies_separate_track_rows_under_one_object_and_is_undoable(dialog):
    from PySide6.QtCore import Qt
    a=masks.add_region(dialog.project,0,[[.1,.2],[.3,.2],[.3,.6],[.1,.6]],0,1)
    b=masks.add_region(dialog.project,4,[[.6,.2],[.8,.2],[.8,.6],[.6,.6]],4,5)
    dialog.project['original_masks']=masks.original_snapshot(dialog.project)
    dialog._list(); dialog._select_id(a['id'])
    dialog.object_name.setText('Same moving object'); dialog.object_new.click()
    oid=dialog._region()['object_id']
    dialog.timeline.setValue(4)
    dialog.regions.selectAll(); dialog._link_object()
    assert dialog.regions.count()==1 and len(dialog.project['regions'])==1
    assert dialog._region()['object_id']==oid and dialog.object_edit.isChecked()
    assert 'Same moving object' in dialog.regions.item(0).text()
    assert 'Same moving object' in dialog.status.text() and '2' in dialog.status.text()
    assert masks.region_at(dialog._region(),0,(64,96)) is not None
    assert masks.region_at(dialog._region(),4,(64,96)) is not None
    dialog._undo()
    assert dialog.regions.count()==3
    assert {a['id'],b['id']}<={r['id'] for r in dialog.project['regions']}
    dialog._redo()
    assert dialog.regions.count()==1 and dialog.project['regions'][0]['object_id']==oid
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    assert len(saved['regions'])==1 and saved['regions'][0]['object_id']==oid


def test_variant_names_increment_and_picker_restores_detector_choice(dialog):
    a=masks.variant_path(dialog.src,"lada-v4-fast")
    project=masks.inspect_source(dialog.src); project["detector"]={"backend":"lada-v4-fast"}
    masks.save(project,a)
    b=masks.variant_path(dialog.src,"lada-v4-fast")
    assert a!=b and "-2.kukkiri-masks.json" in b.name
    masks.save(project,b)
    c=masks.variant_path(dialog.src,"lada-v4-fast")
    assert len({a,b,c})==3 and "-3.kukkiri-masks.json" in c.name
    dialog._sync_project_choices()
    dialog._choose_variant(dialog.project_choices.findData(str(a.resolve())))
    assert dialog.project_path==a and dialog.detector_controls.backend.currentData()=="lada-v4-fast"


def test_named_object_redrawing_stays_on_same_identity_above_detector_mask(dialog):
    auto,_=add_segmented_region(dialog)
    dialog.object_name.setText("Object A")
    dialog.object_new.click()
    obj=dialog._region()
    oid=obj["object_id"]
    assert obj["id"]!=auto["id"] and dialog.object_edit.isChecked()
    dialog.object_redraw.click()
    dialog.brush_size.setValue(8)
    stroke(dialog,(.7,.5))
    own=masks.region_at(obj,0,(64,96))
    assert own.mask[32,67] and not own.mask[30,24]
    assert masks.region_at(auto,0,(64,96)).mask[30,24]
    dialog.timeline.setValue(4)
    dialog.object_redraw.click()
    stroke(dialog,(.75,.5))
    assert dialog._region()["object_id"]==oid
    dialog.tool.setCurrentIndex(dialog.tool.findData("rectangle"))
    dialog._edited([[.6,.3],[.8,.3],[.8,.6],[.6,.6]])
    assert dialog._region()["object_id"]==oid
    assert len([r for r in dialog.project["regions"] if r.get("object_track")])==1
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    assert any(r.get("object_id")==oid for r in saved["regions"])


def test_object_hidden_interval_has_visual_memory_link_and_undo(dialog):
    add_segmented_region(dialog)
    dialog.object_name.setText("Object A")
    dialog.object_new.click()
    obj=dialog._region()
    dialog.timeline.setValue(2)
    dialog.object_hide_end.setValue(3)
    dialog.object_hide.click()
    assert obj["hidden_ranges"]==[[2,3]]
    finish_continuity(dialog)
    assert dialog.continuity_profile["memory_links"]==[(1,4)]
    assert dialog.canvas._display_detection(obj,(64,96)) is None
    dialog._undo()
    assert dialog._region()["hidden_ranges"]==[]


def test_object_dropdown_selects_its_mask_and_still_allows_selecting_link_sources(dialog):
    auto,_=add_segmented_region(dialog)
    dialog.object_name.setText("A")
    dialog.object_new.click()
    a=dialog._region()
    dialog._new()
    dialog.object_name.setText("B")
    dialog.object_new.click()
    b=dialog._region()
    dialog.object_combo.setCurrentIndex(dialog.object_combo.findData(a["object_id"]))
    assert dialog._region()["object_id"]==a["object_id"]
    assert dialog.canvas.locked_region_id==a["id"]
    dialog._select_id(auto["id"])
    assert dialog.object_combo.currentData()==a["object_id"]
    dialog.object_link.click()
    assert dialog._region()["object_id"]==a["object_id"]
    assert any(r.get("object_id")==b["object_id"] for r in dialog.project["regions"])


def test_linking_later_auto_fragment_keeps_named_identity_and_hidden_gap_after_save(dialog):
    first,_=add_segmented_region(dialog)
    first["end"]=1
    first["samples"]={f:s for f,s in first["samples"].items() if int(f)<=1}
    later_mask=np.zeros((64,96),bool); later_mask[20:40,60:80]=True
    later={"id":"auto-later","label":"mosaic","enabled":True,"start":4,"end":5,"keyframes":[],
           "samples":{str(f):{"box":[60/96,20/64,80/96,40/64],"mask":masks.pack_mask(later_mask)} for f in (4,5)}}
    dialog.project["regions"].append(later)
    dialog._list(); dialog._select_id(first["id"])
    dialog.object_name.setText("A"); dialog.object_new.click()
    oid=dialog._region()["object_id"]
    dialog.timeline.setValue(4)
    ctrl_box(dialog,(.7,.5))
    assert dialog.object_combo.currentData()==oid
    dialog.object_link.click()
    assert dialog._region()["object_id"]==oid
    finish_continuity(dialog)
    assert dialog.continuity_profile["runs"]==[(0,1),(4,5)]
    assert dialog.continuity_profile["memory_links"]==[(1,4)]
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    obj=next(r for r in saved["regions"] if r.get("object_id")==oid)
    assert masks.region_at(obj,2,(64,96)) is None
    np.testing.assert_array_equal(masks.region_at(obj,4,(64,96)).mask,later_mask)


def test_ctrl_multiselect_of_named_objects_keeps_both_selected_and_does_not_merge_identities(dialog):
    from kukkiri import mask_objects
    a=mask_objects.create(dialog.project,"A",0,6)
    b=mask_objects.create(dialog.project,"B",0,6)
    masks.set_frame_shape(a,0,[[.1,.2],[.3,.2],[.3,.6],[.1,.6]])
    masks.set_frame_shape(b,0,[[.6,.2],[.8,.2],[.8,.6],[.6,.6]])
    dialog._list(); dialog._refresh()
    ctrl_box(dialog,(.2,.4)); ctrl_box(dialog,(.7,.4))
    assert dialog.canvas.selected_ids=={a["id"],b["id"]}
    assert dialog.object_combo.currentData()==b["object_id"]
    dialog.merge_button.click()
    assert len(dialog.project["regions"])==2
    assert dialog.merge_selection_label.text()==editor.tr("Different objects cannot be merged; keep their identities separate")


def test_object_propagation_replaces_detector_blob_and_stops_at_hidden_interval(dialog):
    add_segmented_region(dialog)
    dialog.object_name.setText("Object A")
    dialog.object_new.click()
    dialog.object_redraw.click()
    dialog.brush_size.setValue(8)
    stroke(dialog,(.7,.5))
    obj=dialog._region()
    from kukkiri.mask_objects import set_hidden
    set_hidden(dialog.project,obj["object_id"],3,5,True)
    dialog._propagate()
    finish_tracking(dialog)
    obj=dialog._region()
    assert obj["brushes"]["1"]["replace_base"]
    mask=masks.region_at(obj,1,(64,96)).mask
    assert not mask[30,24] and mask[32,67]
    assert not obj.get("brushes",{}).get("3",{}).get("propagated")


def test_object_carry_preserves_redrawn_shape_without_restoring_detector_blob(dialog):
    add_segmented_region(dialog)
    dialog.object_name.setText("Object A")
    dialog.object_new.click()
    dialog.object_redraw.click()
    dialog.brush_size.setValue(8)
    stroke(dialog,(.7,.5))
    dialog._forward_edit()
    obj=dialog._region()
    assert dialog.fi==1 and obj["brushes"]["1"]["replace_base"]
    mask=masks.region_at(obj,1,(64,96)).mask
    assert not mask[30,24] and mask[32,67]


def test_whole_period_redetection_replaces_customization_and_can_undo(section_dialog,monkeypatch):
    import copy
    d=section_dialog
    d.detect_action.setCurrentIndex(d.detect_action.findData('redetect'))
    auto,_=add_segmented_region(d)
    d.object_name.setText("Object A")
    d.object_new.click()
    before=copy.deepcopy(d.project)
    monkeypatch.setattr(editor.QProcess,"start",lambda *a:None)
    d._start_detection(frame_only=False)
    fresh=masks.inspect_source(d.src)
    masks.add_region(fresh,2,[[.6,.2],[.8,.2],[.8,.5],[.6,.5]],2,4)
    fresh["original_masks"]=masks.original_snapshot(fresh)
    masks.save(fresh,d.scan_output)
    d._scan_done(0)
    assert not any(r.get("object_track") for r in d.project["regions"] if r["start"]<=3<=r["end"])
    assert any(r["start"]<=0<=r["end"] for r in d.project["regions"])
    d._undo()
    assert d.project==before


def test_custom_confidence_is_used_by_frame_and_period_detection(dialog, monkeypatch):
    starts = []
    monkeypatch.setattr(editor.QProcess, "start", lambda self, program, args: starts.append(args))
    dialog.custom_confidence.setChecked(True)
    dialog.confidence.setValue(.11)
    assert not dialog.scan_sensitivity.isEnabled()
    dialog._start_detection(frame_only=True)
    assert starts[-1][starts[-1].index("--threshold") + 1] == "0.11"
    assert not dialog.confidence_group.isEnabled() and not dialog.propagation_group.isEnabled()
    dialog._scan_done(1)
    dialog._start_detection()
    assert starts[-1][starts[-1].index("--threshold") + 1] == "0.11"
    dialog._scan_done(1)
    dialog.custom_confidence.setChecked(False)
    dialog.scan_sensitivity.setCurrentIndex(dialog.scan_sensitivity.findData("high"))
    dialog._start_detection()
    assert "--threshold" not in starts[-1]
    assert starts[-1][starts[-1].index("--sensitivity") + 1] == "high"
    dialog._scan_done(1)


def test_tracking_editor_thread_interval_undo_redo_and_save(dialog):
    import copy
    dialog.timeline.setValue(2)
    dialog._edited([[.15,.3], [.30,.3], [.30,.5], [.15,.5]])
    region_id = dialog.current_id
    before = copy.deepcopy(dialog.project)
    dialog.propagation_start.setText("00:00.166666667")
    dialog.propagation_end.setText("00:00.833333333")
    dialog.propagate_button.click()
    finish_tracking(dialog)
    region = dialog._region()
    assert region["id"] == region_id
    assert set(region["brushes"]) == {"1", "3", "4"}
    assert (dialog.first_frame, dialog.stop_frame) == (0, 6)
    tracked = copy.deepcopy(dialog.project)
    dialog._undo()
    assert dialog.project == before
    dialog._redo()
    assert dialog.project == tracked
    dialog._save()
    assert masks.load(dialog.project_path, dialog.src) == tracked


def test_tracking_cancel_keeps_project_and_undo_history(dialog, monkeypatch):
    import copy
    from kukkiri import mask_propagation
    def cancelled(*args, **kwargs):
        raise mask_propagation.PropagationCancelled("Propagation cancelled; no masks were changed")
    monkeypatch.setattr(mask_propagation, "propagate", cancelled)
    dialog._edited([[.2,.2], [.4,.2], [.4,.4], [.2,.4]])
    before, count = copy.deepcopy(dialog.project), len(dialog.undo_stack)
    dialog._propagate()
    finish_tracking(dialog)
    assert dialog.project == before and len(dialog.undo_stack) == count
    assert dialog.status.text() == editor.tr("Propagation cancelled; no masks were changed")


def test_cancel_running_thread_does_not_commit_or_leave_editor_locked(dialog, monkeypatch):
    import time
    import copy
    from kukkiri import mask_propagation
    def wait_for_cancel(*args, progress, **kwargs):
        for _ in range(1000):
            if not progress(0, 10):
                raise mask_propagation.PropagationCancelled("Propagation cancelled; no masks were changed")
            time.sleep(.001)
        raise AssertionError("Cancellation was not delivered")
    monkeypatch.setattr(mask_propagation, "propagate", wait_for_cancel)
    dialog._edited([[.2,.2], [.4,.2], [.4,.4], [.2,.4]])
    before, count = copy.deepcopy(dialog.project), len(dialog.undo_stack)
    dialog._propagate()
    assert not dialog.editor_body.isEnabled()
    dialog._cancel_propagation()
    finish_tracking(dialog)
    assert dialog.project == before and len(dialog.undo_stack) == count
    assert dialog.editor_body.isEnabled()


@pytest.mark.parametrize("start,end", [("0.5","0.2"), ("0","2"), ("nan","1"), ("","1"), ("0.2","0.21")])
def test_invalid_tracking_period_does_not_launch_worker(dialog, start, end):
    dialog._edited([[.2,.2], [.4,.2], [.4,.4], [.2,.4]])
    dialog.propagation_start.setText(start)
    dialog.propagation_end.setText(end)
    count = len(dialog.undo_stack)
    dialog._propagate()
    assert dialog.propagation_worker is None and len(dialog.undo_stack) == count


def test_excluding_regions_removes_them_from_approved_output(dialog):
    from PySide6.QtCore import Qt
    dialog._edited([[.2, .2], [.4, .2], [.4, .5], [.2, .5]])
    dialog.regions.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert dialog.project["regions"][0]["enabled"] is False


def test_deleting_a_keyframe_or_region_is_editable(dialog):
    dialog._edited([[.2, .2], [.4, .2], [.4, .5], [.2, .5]])
    dialog.keys.setCurrentRow(0)
    dialog._delete_key()
    assert dialog.project["regions"][0]["keyframes"] == []
    dialog._delete_region()
    assert not dialog.project["regions"]


def test_undo_and_redo_restore_deleted_regions_and_keyframe_edits(dialog):
    points = [[.2, .2], [.4, .2], [.4, .5], [.2, .5]]
    dialog._edited(points)
    region_id = dialog.current_id
    dialog._delete_region()
    dialog._undo()
    assert dialog.project["regions"][0]["id"] == region_id
    dialog._redo()
    assert dialog.project["regions"] == []


def test_editing_pauses_playback_before_committing_a_keyframe(dialog):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    rect = dialog.canvas.image_rect
    dialog._new()
    dialog.timer.start()
    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton,
                     pos=QPoint(int(rect.center().x()), int(rect.center().y())))
    assert not dialog.timer.isActive()
    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton,
                       pos=QPoint(int(rect.center().x()), int(rect.center().y())))


def test_keyboard_steps_frames_pauses_playback_and_respects_bounds(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    dialog.canvas.setFocus()
    dialog.timer.start()
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Right)
    assert dialog.fi == 1 and not dialog.timer.isActive()
    QTest.keyClick(dialog.canvas, Qt.Key.Key_D)
    assert dialog.fi == 2
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Left)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_A)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_A)
    assert dialog.fi == 0
    dialog.timeline.setValue(5)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Right)
    assert dialog.fi == 5


def test_numeric_fields_keep_arrow_editing_and_ctrl_right_can_still_step(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    dialog._edited([[.2, .2], [.4, .2], [.4, .5], [.2, .5]])
    dialog.end.setFocus()
    QTest.keyClick(dialog.end, Qt.Key.Key_Up)
    assert dialog.fi == 0 and dialog.end.value() == 1
    QTest.keyClick(dialog.end, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    assert dialog.fi == 1


def add_segmented_region(dialog):
    original = np.zeros((64, 96), bool)
    yy, xx = np.ogrid[:64, :96]
    original[(xx - 24)**2 + (yy - 30)**2 < 12**2] = True
    region = {"id": "auto-0", "label": "mosaic", "enabled": True, "start": 0, "end": 5,
              "samples": {str(fi): {"box": [.1, .2, .4, .7], "mask": masks.pack_mask(original), "score": .8}
                          for fi in range(6)}, "keyframes": []}
    dialog.project["regions"].append(region)
    dialog.current_id = region["id"]
    dialog._list()
    dialog._refresh()
    return region, original


def stroke(dialog, start, end=None, button=None):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    button = button or Qt.MouseButton.LeftButton
    rect = dialog.canvas.image_rect
    def point(p):
        return QPoint(round(rect.x() + rect.width() * p[0]), round(rect.y() + rect.height() * p[1]))
    QTest.mousePress(dialog.canvas, button, pos=point(start))
    QTest.mouseMove(dialog.canvas, point(end or start))
    QTest.mouseRelease(dialog.canvas, button, pos=point(end or start))


def test_paint_preserves_segmentation_grows_box_and_only_changes_current_frame(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region, original = add_segmented_region(dialog)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_B)
    dialog.brush_size.setValue(8)
    stroke(dialog, (.65, .5), (.8, .5))
    assert dialog.tool.currentData() == "paint"
    edited = masks.region_at(region, 0, (64, 96))
    assert edited.mask[30, 24] and edited.mask[32, 70]
    assert not edited.mask[15, 10]  # The rectangle's empty corner stays empty.
    assert edited.box[2] >= 77
    assert region["keyframes"] == []
    np.testing.assert_array_equal(masks.region_at(region, 1, (64, 96)).mask, original)
    np.testing.assert_array_equal(masks.unpack_mask(region["samples"]["0"]["mask"]), original)
    dialog._save()
    saved = masks.load(dialog.project_path, dialog.src)
    assert "0" in saved["regions"][0]["brushes"]
    np.testing.assert_array_equal(masks.region_at(saved["regions"][0], 0, (64, 96)).mask, edited.mask)


def test_eraser_and_undo_redo_restore_the_original_pixel_mask(dialog):
    region, original = add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    stroke(dialog, (24/96, 30/64))
    assert not masks.region_at(region, 0, (64, 96)).mask[30, 24]
    dialog._undo()
    region = dialog.project["regions"][0]
    np.testing.assert_array_equal(masks.region_at(region, 0, (64, 96)).mask, original)
    dialog._redo()
    region = dialog.project["regions"][0]
    assert not masks.region_at(region, 0, (64, 96)).mask[30, 24]


@pytest.mark.parametrize("old_track_ends", [True, False])
def test_erase_after_forward_and_navigation_targets_current_visible_track(dialog, old_track_ends):
    import copy
    region, original = add_segmented_region(dialog)
    if old_track_ends:
        region["end"] = 2
        region["samples"] = {f: s for f, s in region["samples"].items() if int(f) <= 2}
        target_x = 24
    else:
        target_x = 70
    visible = np.zeros((64, 96), bool)
    visible[24:38, target_x-6:target_x+7] = True
    new_track = {"id": "later-auto", "label": "mosaic", "enabled": True, "start": 3, "end": 5,
                 "keyframes": [], "samples": {str(fi): {"box": [(target_x-6)/96, 24/64, (target_x+7)/96, 38/64],
                                                       "mask": masks.pack_mask(visible)} for fi in (3,4,5)}}
    dialog.project["regions"].append(new_track)
    dialog._list()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    stroke(dialog, (24/96, 30/64))
    dialog._forward_edit()
    assert dialog.fi == 1
    dialog.timeline.setValue(4)
    before = copy.deepcopy(dialog.project)
    assert dialog.current_id == region["id"]  # The old selection survives navigation.
    stroke(dialog, (target_x/96, 30/64))
    assert not masks.region_at(new_track, 4, (64,96)).mask[30, target_x]
    assert dialog.current_id == "later-auto"
    assert "4" not in region.get("brushes", {})
    dialog._undo()
    assert dialog.project == before
    dialog._redo()
    dialog._save()
    saved = masks.load(dialog.project_path, dialog.src)
    saved_track = next(r for r in saved["regions"] if r["id"] == "later-auto")
    assert not masks.region_at(saved_track, 4, (64,96)).mask[30, target_x]
    np.testing.assert_array_equal(masks.region_at(saved_track, 3, (64,96)).mask, visible)


def test_eraser_can_start_outside_mask_then_drag_into_it(dialog):
    region, _ = add_segmented_region(dialog)
    dialog.current_id = None
    dialog._list()
    dialog._refresh()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    stroke(dialog, (2/96, 30/64), (24/96, 30/64))
    assert not masks.region_at(region, 0, (64,96)).mask[30, 24]


def test_eraser_empty_drag_does_not_create_edits_or_extend_old_track(dialog):
    import copy
    region, _ = add_segmented_region(dialog)
    region["end"] = 1
    dialog.timeline.setValue(4)
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    before, history = copy.deepcopy(dialog.project), len(dialog.undo_stack)
    stroke(dialog, (.6, .7), (.8, .7))
    assert dialog.project == before and len(dialog.undo_stack) == history
    assert dialog.canvas.stroke is None


def test_eraser_acquires_mask_crossed_between_two_off_mask_points(dialog):
    region, _ = add_segmented_region(dialog)
    dialog.current_id = None
    dialog._list()
    dialog._refresh()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    # Both ends lie outside the mask; the swept brush crosses its center.
    stroke(dialog, (2/96, 30/64), (50/96, 30/64))
    assert not masks.region_at(region, 0, (64,96)).mask[30, 24]


def test_eraser_brush_edge_can_hit_low_resolution_mask(dialog):
    original = np.zeros((32, 48), bool)
    original[10:22, 20:28] = True
    region = {"id": "grid", "label": "mosaic", "enabled": True, "start": 0, "end": 5,
              "samples": {str(f): {"box": [40/96,20/64,56/96,44/64], "mask": masks.pack_mask(original)} for f in range(6)},
              "keyframes": []}
    dialog.project["regions"] = [region]
    dialog.current_id = None
    dialog._list()
    dialog._refresh()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(10)
    # The pointer is outside; the circular brush overlaps the mask edge.
    stroke(dialog, (37/96, 30/64))
    d = masks.region_at(region, 0, (64,96))
    assert not d.mask[30,40] and d.mask[30,48]
    assert dialog.current_id == "grid"


def test_eraser_keeps_selected_region_when_coverage_overlaps(dialog):
    import copy
    region, original = add_segmented_region(dialog)
    other = copy.deepcopy(region)
    other["id"] = "other-overlapping-region"
    dialog.project["regions"].append(other)
    dialog._list()
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    stroke(dialog, (24/96,30/64))
    assert dialog.current_id == region["id"]
    assert not masks.region_at(region, 0, (64,96)).mask[30,24]
    np.testing.assert_array_equal(masks.region_at(other, 0, (64,96)).mask, original)


def test_manual_erase_on_tracked_frame_becomes_anchor_and_retains_previous_erase(dialog):
    from kukkiri.mask_propagation import manual_frames
    region, _ = add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("erase"))
    dialog.brush_size.setValue(6)
    stroke(dialog, (20/96, 30/64))
    dialog._propagate()
    finish_tracking(dialog)
    region = dialog._region()
    assert region["brushes"]["4"]["propagated"]
    dialog.timeline.setValue(4)
    before = masks.region_at(region, 4, (64,96)).mask.copy()
    stroke(dialog, (28/96, 30/64))
    mask = masks.region_at(region, 4, (64,96)).mask
    assert not mask[30, 28] and not (mask & ~before).any()
    assert not region["brushes"]["4"].get("propagated")
    assert 4 in manual_frames(region)


def test_brush_can_create_a_mask_without_a_rectangle_or_detection(dialog):
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    stroke(dialog, (.3, .4), (.6, .4))
    region = dialog.project["regions"][0]
    assert region["start"] == region["end"] == 0 and not region["keyframes"]
    assert masks.region_at(region, 0, (64, 96)).mask.any()
    assert masks.region_at(region, 1, (64, 96)) is None


def test_requested_shortcuts_and_forward_copy_only_manual_edits(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region, original = add_segmented_region(dialog)
    # The next frame's detector mask is elsewhere; it must stay there, and
    # the previous frame's automatic component must not be copied with paint.
    moved = np.zeros_like(original)
    moved[5:12, 5:12] = True
    region["samples"]["1"] = {"box": [5/96, 5/64, 12/96, 12/64], "mask": masks.pack_mask(moved)}
    untouched = masks.add_region(dialog.project, 0, [[.85,.1],[.95,.1],[.95,.2],[.85,.2]], 0, 5)
    unrelated = masks.region_at(untouched, 1, (64,96)).mask.copy()
    for key, mode in [(Qt.Key.Key_R, "rectangle"), (Qt.Key.Key_P, "polygon"), (Qt.Key.Key_V, "edit"), (Qt.Key.Key_B, "paint")]:
        QTest.keyClick(dialog.canvas, key)
        assert dialog.tool.currentData() == mode
    size = dialog.brush_size.value()
    assert size == dialog.canvas.brush_size == 65
    QTest.keyClick(dialog.canvas, Qt.Key.Key_BracketLeft)
    assert dialog.brush_size.value() == size - 5
    QTest.keyClick(dialog.canvas, Qt.Key.Key_BracketRight)
    assert dialog.brush_size.value() == size
    dialog.brush_size.setValue(6)
    stroke(dialog, (.7,.7), (.8,.7))
    QTest.keyClick(dialog.canvas, Qt.Key.Key_F)
    assert dialog.fi == 1
    copied = masks.region_at(region, 1, (64,96)).mask
    assert copied[8,8] and copied[44,70]
    assert not copied[30,24]  # Original detected component stayed on frame 0.
    np.testing.assert_array_equal(masks.region_at(untouched, 1, (64,96)).mask, unrelated)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_F)
    assert dialog.fi == 2 and "2" in region["brushes"]
    dialog._undo()
    assert "2" not in dialog._region()["brushes"]
    dialog._redo()
    assert "2" in dialog._region()["brushes"]
    dialog._save()
    reopened = masks.load(dialog.project_path, dialog.src)
    assert masks.fingerprint(reopened) == masks.fingerprint(dialog.project)
    assert len(reopened["regions"][0]["samples"]) == 6


@pytest.mark.parametrize("target_has_detection",[False,True])
def test_forward_carries_selected_auto_mask_after_jumping_back_then_d(dialog,target_has_detection):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,original=add_segmented_region(dialog)
    if not target_has_detection: del region["samples"]["2"]
    other=masks.add_region(dialog.project,0,[[.8,.1],[.9,.1],[.9,.2],[.8,.2]],0,5)
    untouched=copy.deepcopy(other)
    dialog._list()
    dialog.timeline.setValue(4)
    dialog.timeline.setValue(1)
    dialog._select_id(region["id"])
    source=np.zeros_like(original); source[8:18,55:70]=True
    region["samples"]["1"]={"box":[55/96,8/64,70/96,18/64],"mask":masks.pack_mask(source)}
    before=copy.deepcopy(dialog.project)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.fi==2 and dialog.current_id==region["id"]
    np.testing.assert_array_equal(masks.region_at(region,2,(64,96)).mask,source)
    assert other==untouched and region["samples"]==before["regions"][0]["samples"]
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.fi==3
    np.testing.assert_array_equal(masks.region_at(region,3,(64,96)).mask,source)
    dialog._undo(); dialog._undo()
    assert dialog.project==before
    dialog._redo(); dialog._redo()
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    np.testing.assert_array_equal(masks.region_at(saved["regions"][0],3,(64,96)).mask,source)


def test_forward_uses_selected_auto_region_instead_of_stale_edit_in_another_region(dialog):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    edited,_=add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    dialog.brush_size.setValue(6)
    stroke(dialog,(.8,.8))
    old=copy.deepcopy(edited)
    selected=copy.deepcopy(edited)
    selected.update(id="other-auto",label="mosaic",brushes={})
    dialog.project["regions"].append(selected)
    dialog._list(); dialog._select_id(selected["id"])
    expected=masks.region_at(selected,0,(64,96)).mask.copy()
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.current_id==selected["id"] and dialog.fi==1
    np.testing.assert_array_equal(masks.region_at(selected,1,(64,96)).mask,expected)
    assert edited==old


def test_forward_respects_selected_detector_even_with_named_object_paint_mode_enabled(dialog):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    auto,original=add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    obj=dialog._region()
    before=copy.deepcopy(obj)
    assert dialog.object_edit.isChecked()
    dialog._select_id(auto["id"])
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.current_id==auto["id"] and dialog.fi==1
    np.testing.assert_array_equal(masks.region_at(auto,1,(64,96)).mask,original)
    assert obj==before


def test_forward_carries_complete_erasure_after_navigation_without_copying_detector_base(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,original=add_segmented_region(dialog)
    moved=np.zeros_like(original); moved[5:12,60:70]=True
    region["samples"]["1"]={"box":[0.,0.,1.,1.],"mask":masks.pack_mask(original|moved)}
    masks.set_brush(region,0,np.zeros_like(original),original)
    assert masks.region_at(region,0,(64,96)) is None
    QTest.keyClick(dialog.canvas,Qt.Key.Key_D)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F)
    assert dialog.fi==1
    np.testing.assert_array_equal(masks.region_at(region,1,(64,96)).mask,moved)


def test_forward_finds_existing_manual_shape_when_reselected_outside_its_range(dialog):
    region=masks.add_region(dialog.project,0,[[.2,.2],[.4,.2],[.4,.5],[.2,.5]])
    expected=masks.region_at(region,0,(64,96)).mask
    dialog._list(); dialog.timeline.setValue(2); dialog._select_id(region["id"])
    dialog.forward_button.click()
    assert dialog.fi==2
    actual=masks.region_at(region,2,(64,96)).mask
    np.testing.assert_array_equal(actual,cv2.resize(expected.astype(np.uint8),(96,64),interpolation=cv2.INTER_NEAREST))


def test_unedited_auto_mask_can_carry_forward_directly(dialog):
    region,original=add_segmented_region(dialog)
    dialog.forward_button.click()
    assert dialog.fi==1
    np.testing.assert_array_equal(masks.region_at(region,1,(64,96)).mask,original)


def test_backward_shortcut_copies_unedited_detection_to_missing_first_frame_and_persists(dialog):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,original=add_segmented_region(dialog)
    region["start"]=1
    del region["samples"]["0"]
    other=masks.add_region(dialog.project,0,[[.8,.1],[.9,.1],[.9,.2],[.8,.2]])
    other_before=copy.deepcopy(other)
    dialog._list()
    dialog._select_id(region["id"])
    dialog.timeline.setValue(1)
    before=copy.deepcopy(dialog.project)
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F,Qt.KeyboardModifier.ShiftModifier)
    assert dialog.fi==0 and dialog.current_id==region["id"]
    np.testing.assert_array_equal(masks.region_at(region,0,(64,96)).mask,original)
    assert other==other_before
    assert region["samples"]==before["regions"][0]["samples"]
    dialog._undo()
    assert dialog.project==before
    dialog._redo()
    assert masks.region_at(dialog._region(),0,(64,96)) is not None
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    np.testing.assert_array_equal(masks.region_at(saved["regions"][0],0,(64,96)).mask,original)


@pytest.mark.parametrize("target_has_detection",[False,True])
def test_backward_copy_after_stepping_targets_displayed_first_frame(dialog,target_has_detection):
    import copy
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,_=add_segmented_region(dialog)
    source=np.zeros((64,96),bool); source[8:18,55:70]=True
    region["samples"]["1"]={"box":[55/96,8/64,70/96,18/64],"mask":masks.pack_mask(source)}
    if not target_has_detection:
        region["start"]=1
        del region["samples"]["0"]
    dialog.timeline.setValue(1)
    dialog._select_id(region["id"])
    before=copy.deepcopy(dialog.project)
    dialog._step_frame(-1)
    assert dialog.fi==0
    QTest.keyClick(dialog.canvas,Qt.Key.Key_F,Qt.KeyboardModifier.ShiftModifier)
    assert dialog.fi==0 and len(dialog.undo_stack)==1
    np.testing.assert_array_equal(masks.region_at(region,0,(64,96)).mask,source)
    assert region["samples"]==before["regions"][0]["samples"]
    assert "1" in dialog.status.text() and "0" in dialog.status.text()
    dialog._undo()
    assert dialog.project==before
    dialog._redo()
    np.testing.assert_array_equal(masks.region_at(dialog._region(),0,(64,96)).mask,source)
    dialog._save()
    saved=masks.load(dialog.project_path,dialog.src)
    np.testing.assert_array_equal(masks.region_at(saved["regions"][0],0,(64,96)).mask,source)


def test_backward_copy_after_seeking_multiple_missing_frames_then_repeats(dialog):
    region,original=add_segmented_region(dialog)
    region["start"]=3
    for fi in range(3): del region["samples"][str(fi)]
    dialog.timeline.setValue(3)
    dialog._select_id(region["id"])
    dialog.timeline.setValue(1)
    dialog.backward_button.click()
    assert dialog.fi==1 and masks.region_at(region,2,(64,96)) is None
    np.testing.assert_array_equal(masks.region_at(region,1,(64,96)).mask,original)
    dialog.backward_button.click()
    assert dialog.fi==0 and len(dialog.undo_stack)==2
    np.testing.assert_array_equal(masks.region_at(region,0,(64,96)).mask,original)


def test_backward_copy_never_uses_another_selected_regions_navigation_source(dialog):
    import copy
    region,_=add_segmented_region(dialog)
    dialog.timeline.setValue(2)
    dialog._select_id(region["id"])
    dialog._step_frame(-1)
    other=masks.add_region(dialog.project,4,[[.7,.2],[.8,.2],[.8,.4],[.7,.4]])
    dialog._list(); dialog._select_id(other["id"])
    before=copy.deepcopy(dialog.project)
    dialog.backward_button.click()
    assert dialog.fi==1 and dialog.project==before and not dialog.undo_stack


def test_backward_copy_keeps_erasures_and_selected_object_identity(dialog):
    from kukkiri import mask_objects
    auto,_=add_segmented_region(dialog)
    obj=mask_objects.create(dialog.project,"A",0,6,[auto["id"]])
    mask_objects.set_hidden(dialog.project,obj["object_id"],0,1,True)
    dialog.current_id=obj["id"]
    dialog._list(); dialog.timeline.setValue(1)
    dialog.object_edit.setChecked(True)
    add,erase=masks.brush_layers(obj,1,(64,96))
    erase[25:30,22:27]=1
    masks.set_brush(obj,1,add,erase)
    before=masks.region_at(obj,1,(64,96))
    dialog._step_frame(-1)
    assert dialog.fi==0
    dialog.backward_button.click()
    after=masks.region_at(obj,0,(64,96))
    assert dialog.fi==0 and dialog._region()["object_id"]==obj["object_id"]
    assert not mask_objects.hidden(obj,0)
    np.testing.assert_array_equal(after.mask,before.mask)
    np.testing.assert_array_equal(after.erase_mask,before.erase_mask)


def test_backward_copy_repeats_until_review_start_and_requires_current_mask(section_dialog):
    d=section_dialog
    d.timeline.setValue(4)
    d._edited([[.2,.2],[.4,.2],[.4,.6],[.2,.6]])
    identity=d.current_id
    d.backward_button.click()
    assert d.fi==3 and d.current_id==identity
    d.backward_button.click()
    assert d.fi==2
    count=len(d.undo_stack)
    d.backward_button.click()
    assert d.fi==2 and len(d.undo_stack)==count
    assert masks.region_at(d._region(),1,(64,96)) is None
    d._new()
    d.timeline.setValue(3)
    d.backward_button.click()
    assert d.fi==3 and len(d.undo_stack)==count


def test_forward_after_navigation_targets_current_frame_and_stops_at_period_end(section_dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    d = section_dialog
    d.tool.setCurrentIndex(d.tool.findData("paint"))
    stroke(d, (.6,.6))
    d._step_frame(1)
    QTest.keyClick(d.canvas, Qt.Key.Key_F)
    assert d.fi == 3 and "3" in d._region()["brushes"]
    QTest.keyClick(d.canvas, Qt.Key.Key_F)
    assert d.fi == 4
    count = len(d.undo_stack)
    QTest.keyClick(d.canvas, Qt.Key.Key_F)
    assert d.fi == 4 and len(d.undo_stack) == count


def test_corrupt_existing_project_is_never_replaced_by_an_empty_editor(dialog):
    dialog.project_path.write_text('{"version": 1}', encoding="utf-8")
    before = dialog.project_path.read_bytes()
    with pytest.raises((ValueError, KeyError)):
        editor.MaskReviewDialog(None, dialog.src, can_detect=False)
    assert dialog.project_path.read_bytes() == before


def test_outline_edit_on_detected_region_only_changes_current_frame(dialog):
    region, original = add_segmented_region(dialog)
    dialog._edited([[.6,.6],[.8,.6],[.8,.8],[.6,.8]])
    assert not region["keyframes"] and "0" in region["frame_shapes"]
    np.testing.assert_array_equal(masks.region_at(region, 1, (64,96)).mask, original)
    assert masks.region_at(region, 0, (64,96)).mask[180,180]
    dialog.keys.setCurrentRow(0)
    dialog._delete_key()
    np.testing.assert_array_equal(masks.region_at(region, 0, (64,96)).mask, original)
    dialog._undo()
    dialog._save()
    reopened = masks.load(dialog.project_path)
    np.testing.assert_array_equal(masks.region_at(reopened["regions"][0], 1, (64,96)).mask, original)


def test_drawing_rectangles_never_replaces_selected_auto_region(dialog):
    region, original = add_segmented_region(dialog)
    dialog.tool.setCurrentIndex(dialog.tool.findData("rectangle"))
    for start, end in [((.6,.6),(.7,.7)), ((.8,.7),(.9,.8))]:
        stroke(dialog, start, end)
    assert len(dialog.project["regions"]) == 3
    assert not region["keyframes"]
    for f in range(6):
        np.testing.assert_array_equal(masks.region_at(region, f, (64,96)).mask, original)


def test_edit_merge_save_and_reopen_preserves_original_samples(dialog):
    import copy
    region, original = add_segmented_region(dialog)
    dialog.project["original_masks"] = masks.original_snapshot(dialog.project)
    before = copy.deepcopy(region["samples"])
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    stroke(dialog, (.6,.6))
    other = masks.add_region(dialog.project, 0, [[.5,.2],[.7,.2],[.7,.4],[.5,.4]], 0, 5)
    dialog.project, dialog.current_id = masks.merge_selected(dialog.project, [region["id"], other["id"]], 0, 6)
    dialog._list()
    dialog._refresh()
    stroke(dialog, (.8,.6))
    expected = [masks.region_at(dialog._region(), f, (64,96)).mask.copy() for f in range(6)]
    dialog._save()
    reopened = editor.MaskReviewDialog(None, dialog.src, can_detect=False)
    try:
        assert reopened.project["original_masks"]["regions"][0]["samples"] == before
        for f in range(6):
            np.testing.assert_array_equal(masks.region_at(reopened.project["regions"][0], f, (64,96)).mask, expected[f])
    finally:
        reopened.reject()
        reopened.deleteLater()


@pytest.fixture
def section_dialog(dialog):
    from PySide6.QtCore import QCoreApplication, QEvent
    d = editor.MaskReviewDialog(dialog, dialog.src, can_detect=False, start_s=2/6, duration_s=3/6)
    d.show()
    from PySide6.QtWidgets import QApplication
    QApplication.instance().processEvents()
    yield d
    d.dirty = False
    d.reject()
    d.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_review_starts_at_selected_period_and_navigation_stays_inside(section_dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    d = section_dialog
    assert d.fi == d.timeline.minimum() == d.frame_box.minimum() == 2
    assert d.timeline.maximum() == d.frame_box.maximum() == 4
    QTest.keyClick(d.canvas, Qt.Key.Key_Left)
    assert d.fi == 2
    QTest.keyClick(d.canvas, Qt.Key.Key_D)
    QTest.keyClick(d.canvas, Qt.Key.Key_D)
    QTest.keyClick(d.canvas, Qt.Key.Key_D)
    assert d.fi == 4
    d.timer.start()
    d._next_frame()
    assert not d.timer.isActive() and d.fi == 4


def test_section_brush_saves_absolute_source_frame_numbers(section_dialog):
    d = section_dialog
    d.tool.setCurrentIndex(d.tool.findData("paint"))
    stroke(d, (.3, .4), (.6, .4))
    region = d.project["regions"][0]
    assert region["start"] == region["end"] == 2
    assert list(region["brushes"]) == ["2"]
    d._save()
    saved = masks.load(d.project_path, d.src)
    assert saved["frames"] == 6 and "2" in saved["regions"][0]["brushes"]


def test_scoped_detection_command_contains_the_selected_period(section_dialog, monkeypatch):
    calls = []
    monkeypatch.setattr(editor.QProcess, "start", lambda self, program, args: calls.append(args))
    section_dialog._detect()
    args = calls[0]
    assert float(args[args.index("--start") + 1]) == 2/6
    assert float(args[args.index("--duration") + 1]) == 3/6
    section_dialog._scan_done(1)


def test_redetect_between_a_and_b_marks_preserves_review_bounds(dialog,monkeypatch):
    d=dialog; calls=[]; releases=[]
    monkeypatch.setattr(d,'_release_restoration_worker',lambda:releases.append(True))
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:calls.append(args))
    assert d.detect_scope.currentData()=='marks'
    d.timeline.setValue(1); d._mark_here('a')
    d.timeline.setValue(3); d._mark_here('b')
    assert editor.tr('Source frames {first}–{last} · {count} frames',first=1,last=3,count=3)==d.detect_task_info.text()
    d._start_detection(marks=True)
    assert (d.scan_first,d.scan_stop)==(1,4)
    assert releases==[True]
    args=calls[0]
    assert float(args[args.index('--start')+1])==1/6
    assert float(args[args.index('--duration')+1])==.5
    assert d.first_frame==0 and d.stop_frame==6 and not d.detect_action.isEnabled()
    assert d.cancel_scan.isEnabled()
    d._scan_done(1)
    assert d.detect_group.isEnabled() and not d._busy()


def test_warm_worker_ready_protocol_reuses_process_and_can_be_released(dialog,monkeypatch):
    d=dialog; starts=[]; writes=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:starts.append(args))
    monkeypatch.setattr(editor.QProcess,'write',lambda self,payload:writes.append(bytes(payload)))
    d.keep_detector_warm.setChecked(True)
    d._start_detection(frame_only=True)
    process=d.warm_worker
    assert process is d.worker and starts==[['-u','-m','kukkiri.detection_worker']] and not writes
    d.warm_ready=True; d._send_warm_request()
    import json
    first=json.loads(writes[0]); assert '--duration' in first['args']
    d._scan_done(1)
    assert d.warm_worker is process and d.worker is None
    d.timeline.setValue(2); d._start_detection(frame_only=True)
    assert d.worker is process and len(starts)==1 and len(writes)==2
    d._scan_done(1)
    d._release_warm_detector()
    assert d.warm_worker is None and not d._busy()


def test_editor_has_live_resource_stats_without_stealing_preview_height(dialog):
    assert dialog.meter_timer.isActive() and dialog.meter_timer.interval()==2000
    assert 'RAM' in dialog.meter_label.text()
    assert dialog.meter_label.toolTip()


def test_fixed_slot_and_separation_controls_reach_detection_and_layers_are_undoable(dialog,monkeypatch):
    from kukkiri import mask_objects
    d=dialog; starts=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:starts.append(args))
    d.detect_slots.setValue(2); d._start_detection(marks=True)
    args=starts[0]
    assert '--separate-instances' in args and args[args.index('--object-slots')+1]=='2'
    d._scan_done(1)
    ordinary=masks.add_region(d.project,0,[[.2,.2],[.6,.2],[.6,.7],[.2,.7]],0,5)
    a=mask_objects.create(d.project,'Cup',0,6,[ordinary['id']])
    b=mask_objects.create(d.project,'Bill',0,6,[ordinary['id']])
    ordinary['enabled']=False
    d.current_id=a['id']; d._list(); d._select_id(a['id'])
    assert d.object_layer.value()==1
    d.object_layer.setValue(2)
    assert mask_objects.layer_ranks(d.project)[a['object_id']]==2
    assert 'L2' in d.canvas.region_annotation(a) and 'Cup' in d.canvas.region_annotation(a)
    assert any('Cup' in d.regions.item(i).text() and 'L2' in d.regions.item(i).text() for i in range(d.regions.count()))
    d._undo()
    assert mask_objects.layer_ranks(d.project)[a['object_id']]==1


def test_partial_slot_rescan_fragments_share_one_list_row_and_select_current_part(dialog):
    from kukkiri import mask_objects
    d=dialog
    obj=mask_objects.create(d.project,'Cup',0,6)
    obj.update(start=0,end=1,object_slot=1,slot_group='generated-slot-group',slot_range=[0,6])
    part=dict(obj,id='generated-later-part',start=2,end=5)
    d.project['regions'].append(part)
    d.current_id=obj['id']; d._list()
    assert d.regions.count()==1
    d.timeline.setValue(3)
    assert d.current_id==part['id'] and d.regions.count()==1
    d.regions.item(0).setCheckState(editor.Qt.CheckState.Unchecked)
    assert not any(r['enabled'] for r in d.project['regions'])


def test_warm_progress_and_success_import_only_the_requested_range(dialog,monkeypatch):
    import json
    from collections import deque
    d=dialog
    monkeypatch.setattr(editor.QProcess,'start',lambda *a:None)
    monkeypatch.setattr(editor.QProcess,'write',lambda *a:None)
    d.keep_detector_warm.setChecked(True)
    d._set_marks(1,2)
    d._start_detection(marks=True)
    fresh=masks.inspect_source(d.src)
    fresh['scanned_ranges']=[[1,3]]
    masks.add_region(fresh,1,[[.2,.2],[.6,.2],[.6,.7],[.2,.7]],1,2)
    masks.save(fresh,d.scan_output)
    events=[{'event':'ready'},{'event':'done','id':'stale-request','code':1},
            {'event':'progress','id':d.warm_request_id,'done':2,'total':2},
            {'event':'done','id':d.warm_request_id,'code':0,'report':{'reused':True,'load_s':.001,'scan_s':.02}}]
    chunks=deque([('\n'.join('kukkiri-warm: '+json.dumps(e) for e in events)+'\n').encode()])
    monkeypatch.setattr(editor.QProcess,'readAllStandardOutput',lambda self:chunks.popleft() if chunks else b'')
    d._warm_read()
    assert d.worker is None and d.warm_worker is not None and d.dirty
    assert d.warm_last_report['reused']
    assert d.project['regions'] and all(1<=r['start']<=r['end']<=2 for r in d.project['regions'])


def test_missing_detection_default_skips_edited_clip_and_preserves_it_after_save_and_undo(dialog,monkeypatch):
    import copy,json
    from pathlib import Path
    from kukkiri import mask_objects
    d=dialog
    old=masks.add_region(d.project,2,[[.2,.2],[.4,.2],[.4,.6],[.2,.6]],2,3)
    d.project['scanned_ranges']=[[2,4]];d.project['original_masks']=masks.original_snapshot(d.project)
    obj=mask_objects.create(d.project,'Edited generated cup',2,4,[old['id']]);old['enabled']=False
    obj['history_breaks']=[3];mask_objects.set_zoom_range(d.project,obj['object_id'],2,3,2.)
    before=copy.deepcopy(d.project);starts=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:starts.append(args))
    assert d.detect_action.currentData()=='missing'
    d.detect_batch.setCurrentIndex(d.detect_batch.findData(64));d._start_detection()
    args=starts[0]
    assert args[args.index('--batch-size')+1]=='64'
    assert json.loads(Path(args[args.index('--ranges-file')+1]).read_text())==[[0,2],[4,6]]
    fresh=masks.inspect_source(d.src);fresh['scanned_ranges']=[[0,2],[4,6]]
    masks.add_region(fresh,0,[[.5,.2],[.7,.2],[.7,.5],[.5,.5]],0,1)
    masks.add_region(fresh,4,[[.5,.2],[.7,.2],[.7,.5],[.5,.5]],4,5)
    fresh['original_masks']=masks.original_snapshot(fresh);masks.save(fresh,d.scan_output)
    d._scan_done(0)
    assert d.project['regions'][:len(before['regions'])]==before['regions']
    assert d.project['scanned_ranges']==[[0,6]]
    d._save();saved=masks.load(d.project_path,d.src)
    assert saved['regions'][:len(before['regions'])]==before['regions']
    d._undo();assert d.project==before


def test_known_empty_detection_period_is_not_redetected_or_model_released(dialog,monkeypatch):
    d=dialog;d.project['scanned_ranges']=[[0,6]]
    calls=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda *a:calls.append('start'))
    monkeypatch.setattr(d,'_release_restoration_worker',lambda:calls.append('release'))
    d._start_detection()
    assert calls==[] and not d._busy()
    assert editor.tr('This period is already covered. Existing work was kept; no detection was run.')==d.status.text()


def test_detection_task_explicit_redetect_time_range_bypasses_fill_and_keeps_reset_independent(dialog,monkeypatch):
    d=dialog;d.can_detect=True;d.project['scanned_ranges']=[[0,6]]
    starts=[];monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:starts.append(args))
    d.detect_action.setCurrentIndex(d.detect_action.findData('redetect'))
    d._set_marks(1,3)
    reset=(d.reset_start.text(),d.reset_end.text())
    assert d.detect.text()==editor.tr('Redetect and replace edits') and d.detect.isEnabled()
    d.detect.click()
    assert (d.scan_first,d.scan_stop)==(1,4) and not d.scan_missing
    assert '--ranges-file' not in starts[0]
    assert (d.reset_start.text(),d.reset_end.text())==reset
    d._scan_done(1)


@pytest.mark.parametrize('scope,expected',[('frame',(3,4)),('review',(2,5)),('source',(0,6))])
def test_detection_scope_selection_does_not_change_marks_or_review_cut(section_dialog,monkeypatch,scope,expected):
    d=section_dialog;d.can_detect=True;d.timeline.setValue(3);d._set_marks(3,3)
    before=(d.mark_a,d.mark_b,d.first_frame,d.stop_frame)
    monkeypatch.setattr(editor.QProcess,'start',lambda *a:None)
    d.detect_action.setCurrentIndex(d.detect_action.findData('redetect'))
    d.detect_scope.setCurrentIndex(d.detect_scope.findData(scope))
    d.detect.click();assert (d.scan_first,d.scan_stop)==expected
    d._scan_done(1)
    assert (d.mark_a,d.mark_b,d.first_frame,d.stop_frame)==before


def test_detection_progress_shows_fps_elapsed_remaining_and_reused_frames(dialog):
    d=dialog
    d._detection_progress(dict(done=60,total=100,fps=20.,elapsed_s=3.,eta_s=2.,cached=40))
    assert '20.0' in d.status.text() and '0:03' in d.status.text() and '0:02' in d.status.text()
    assert '40' in d.status.text() and '60' in d.status.text()


def test_detection_page_has_one_task_button_and_separate_settings_and_reset(dialog):
    d=dialog;content=d.task_scrolls['detect'].widget().layout()
    # Item 0 is the page's one-line explanation.
    assert [content.itemAt(i).widget() for i in range(1,4)]==[d.detect_group,d.confidence_group,d.reset_group]
    assert d.detect_group.isAncestorOf(d.detect) and d.detect_group.isAncestorOf(d.cancel_scan)
    assert d.confidence_group.isAncestorOf(d.detect_batch) and d.confidence_group.isAncestorOf(d.detect_slots)
    assert not hasattr(d,'detect_frame') and not hasattr(d,'detect_range') and not hasattr(d,'detect_missing')


def test_fragmented_detection_progress_lines_keep_fps_and_time(dialog,monkeypatch):
    import json
    from collections import deque
    d=dialog;monkeypatch.setattr(editor.QProcess,'start',lambda *a:None)
    d._start_detection(frame_only=True)
    payload='detect-progress: '+json.dumps(dict(done=2,total=6,fps=20.,elapsed_s=.1,eta_s=.2,cached=0))+'\n'
    chunks=deque([payload[:25].encode(),payload[25:].encode(),b''])
    monkeypatch.setattr(editor.QProcess,'readAllStandardOutput',lambda *a:chunks.popleft() if chunks else b'')
    d._scan_read();assert d.scan_progress is None
    d._scan_read();assert d.scan_progress['fps']==20. and '20.0' in d.status.text()
    d._scan_done(1)


def test_decode_failure_reports_frame_and_preserves_existing_project(dialog,monkeypatch):
    import copy
    d=dialog;before=copy.deepcopy(d.project)
    monkeypatch.setattr(editor.QProcess,'start',lambda *a:None)
    d._start_detection(frame_only=True)
    d.scan_text='Video decoder failed at source frame 420; completed batches are retained.\n[h264] decode_slice_header error\n'
    d._scan_done(1)
    assert d.project==before
    assert editor.tr('Video decoding failed at source frame {frame}. The unread frames were not marked as detected.',frame='420') in d.status.text()


def test_chinese_detection_task_layout_is_readable_with_generated_video(dialog):
    import os
    from pathlib import Path
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFontDatabase,QFont
    from PySide6.QtCore import QCoreApplication,QEvent
    from kukkiri import i18n
    language=i18n.language();d=None;app=QApplication.instance();original_font=app.font()
    try:
        font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/msyh.ttc'
        if font_path.is_file():
            loaded=QFontDatabase.addApplicationFont(str(font_path))
            families=QFontDatabase.applicationFontFamilies(loaded)
            if families: app.setFont(QFont(families[0],9))
        i18n.set_language('zh_CN')
        d=editor.MaskReviewDialog(dialog,dialog.src,can_detect=False)
        d.resize(1150,730);d.show();d._show_task('detect')
        d.detect_action.setCurrentIndex(d.detect_action.findData('redetect'))
        QApplication.instance().processEvents()
        assert d.detect_group.title()=='检测任务' and d.detect.text()=='重新检测并覆盖编辑'
        assert d.canvas.height()>=400
        output=Path(__file__).resolve().parents[1]/'.devdeps/generated-detection-task-cn.png'
        assert d.grab().save(str(output))
    finally:
        if d is not None:
            d.dirty=False;d.reject();d.deleteLater()
            QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
        i18n.set_language(language)
        app.setFont(original_font)


def test_regions_outside_review_period_are_hidden_but_preserved(section_dialog):
    d = section_dialog
    points = [[.2, .2], [.4, .2], [.4, .5], [.2, .5]]
    masks.add_region(d.project, 0, points, 0, 1)
    masks.add_region(d.project, 2, points, 2, 4)
    d._list()
    assert d.regions.count() == 1
    assert len(d.project["regions"]) == 2


def test_merge_selection_is_undoable_and_preserves_a_single_uniform_overlay(dialog):
    points = [[.2, .2], [.5, .2], [.5, .6], [.2, .6]]
    masks.add_region(dialog.project, 0, points, 0, 5)
    masks.add_region(dialog.project, 0, points, 0, 5)
    dialog._list()
    dialog._refresh()
    before, _, overlap, _ = dialog.canvas.overlay_layers(dialog.frame.shape[:2])
    assert before.dtype == bool and overlap
    h, w = dialog.frame.shape[:2]
    expected = np.zeros((h, w), bool)
    for r in dialog.project["regions"]:
        d = masks.region_at(r, dialog.fi, (h, w))
        expected |= cv2.resize(d.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    dialog.regions.selectAll()
    dialog._merge_regions()
    assert len(dialog.project["regions"]) == 1
    after, _, overlap, _ = dialog.canvas.overlay_layers(dialog.frame.shape[:2])
    np.testing.assert_array_equal(masks.region_at(dialog.project["regions"][0], dialog.fi, (h, w)).mask, expected)
    assert after.dtype == bool
    assert not overlap
    dialog._undo()
    assert len(dialog.project["regions"]) == 2


def test_reset_period_can_restart_editing_and_is_itself_undoable(dialog):
    dialog._edited([[.2, .2], [.4, .2], [.4, .5], [.2, .5]])
    assert len(dialog.project["regions"]) == 1
    dialog._reset_masks()
    assert not dialog.project["regions"]
    dialog._undo()
    assert len(dialog.project["regions"]) == 1


def test_independent_reset_interval_keeps_other_frames_and_survives_save(dialog):
    import copy
    region, original = add_segmented_region(dialog)
    dialog.project["original_masks"] = masks.original_snapshot(dialog.project)
    changed = [[.6,.6],[.8,.6],[.8,.8],[.6,.8]]
    for frame in range(6):
        masks.set_frame_shape(region, frame, changed)
    before = copy.deepcopy(dialog.project)
    dialog.reset_start.setText("00:00.333333333")
    dialog.reset_end.setText("00:00.666666667")
    dialog.reset_masks.click()
    def at(project, frame):
        return next(d.mask for r in project["regions"] if (d := masks.region_at(r, frame, (64,96))) is not None)
    for frame in range(6):
        expected = original if frame in (2,3) else at(before, frame)
        np.testing.assert_array_equal(at(dialog.project, frame), expected)
    assert dialog.first_frame == 0 and dialog.stop_frame == 6
    assert dialog.start_s == 0. and dialog.duration_s is None
    reset = copy.deepcopy(dialog.project)
    dialog._undo()
    for frame in range(6):
        np.testing.assert_array_equal(at(dialog.project, frame), at(before, frame))
    dialog._redo()
    assert dialog.project == reset
    dialog._save()
    assert masks.load(dialog.project_path) == reset


def test_reset_can_target_source_frames_outside_review_without_changing_review(section_dialog):
    d = section_dialog
    region, original = add_segmented_region(d)
    d.project["original_masks"] = masks.original_snapshot(d.project)
    masks.set_frame_shape(region, 0, [[.6,.6],[.8,.6],[.8,.8],[.6,.8]])
    d.reset_start.setText("00:00:00")
    d.reset_end.setText("0.166666667")
    d.reset_masks.click()
    restored = next(r for r in d.project["regions"] if r["start"] == 0)
    np.testing.assert_array_equal(masks.region_at(restored, 0, (64,96)).mask, original)
    assert (d.first_frame, d.stop_frame, d.fi) == (2,5,2)
    assert (d.timeline.minimum(), d.timeline.maximum()) == (2,4)
    assert d.start_s == 2/6 and d.duration_s == 3/6


@pytest.mark.parametrize("start,end", [("0.5","0.2"),("0","2"),("nan","1"),("","1"),
                                      ("wat","1"),("0","0"),("-1","1"),("0.2","0.21")])
def test_invalid_reset_interval_cannot_change_masks_or_undo_history(dialog, start, end):
    import copy
    add_segmented_region(dialog)
    before = copy.deepcopy(dialog.project)
    count = len(dialog.undo_stack)
    dialog.reset_start.setText(start)
    dialog.reset_end.setText(end)
    dialog.reset_masks.click()
    assert dialog.project == before and len(dialog.undo_stack) == count
    assert dialog.status.text()


def test_brush_steps_by_five_and_clamps_to_valid_range(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    assert dialog.brush_size.singleStep() == 5
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    dialog.brush_size.setValue(65)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_BracketRight)
    assert dialog.brush_size.value() == dialog.canvas.brush_size == 70
    dialog.brush_size.setValue(1)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_BracketLeft)
    assert dialog.brush_size.value() == 1
    dialog.brush_size.setValue(510)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_BracketRight)
    assert dialog.brush_size.value() == 512


def test_rerun_this_frame_sends_a_single_frame_detection_period(section_dialog, monkeypatch):
    calls = []
    monkeypatch.setattr(editor.QProcess, "start", lambda self, program, args: calls.append(args))
    section_dialog.timeline.setValue(3)
    section_dialog._start_detection(frame_only=True)
    args = calls[0]
    assert float(args[args.index("--start") + 1]) == .5
    assert float(args[args.index("--duration") + 1]) == 1/6
    assert not section_dialog.reset_masks.isEnabled()
    assert not section_dialog.reset_start.isEnabled() and not section_dialog.reset_end.isEnabled()
    section_dialog._scan_done(1)
    assert section_dialog.reset_masks.isEnabled()
    assert section_dialog.reset_start.isEnabled() and section_dialog.reset_end.isEnabled()


def test_detection_failure_log_survives_editor_closing(dialog, monkeypatch):
    monkeypatch.setattr(editor.QProcess, "start", lambda *a: None)
    dialog._start_detection()
    path = dialog.scan_log_path
    monkeypatch.setattr(editor.QProcess, "readAllStandardOutput", lambda self: b"detection failed: synthetic error\n")
    dialog._scan_done(1)
    assert path.exists() and "synthetic error" in path.read_text(encoding="utf-8")
    assert "Worker exit code: 1" in path.read_text(encoding="utf-8")
    assert str(path) in dialog.status.text()
    dialog.reject()
    assert path.exists()


def test_long_detection_error_cannot_expand_editor(dialog,monkeypatch):
    from PySide6.QtWidgets import QApplication
    d=dialog;d.resize(1150,730);QApplication.instance().processEvents()
    before=d.size()
    d.status.setText(('unbroken_error_token_'*600)+'\n'+('traceback line\n'*100))
    QApplication.instance().processEvents()
    assert d.size()==before and d.status.height()<=d.fontMetrics().lineSpacing()*3+8


def test_rendered_preview_anchor_selection_undo_and_save_use_snapshot_ownership(dialog,tmp_path):
    from kukkiri import mask_objects,render_preview,appearance_anchor
    d=dialog
    ordinary=masks.add_region(d.project,0,[[.2,.2],[.7,.2],[.7,.8],[.2,.8]],0,5)
    obj=mask_objects.create(d.project,'Generated cup',0,6,[ordinary['id']]); ordinary['enabled']=False
    d.current_id=obj['id']; d._list(); d._select_id(obj['id'])
    image=np.full((32,48,3),(90,140,190),np.uint8)
    writer=render_preview.PreviewWriter(d.src,d.project,fps=6.,step=1)
    writer.put(0,image); writer.finish(complete=True)
    d._load_preview_runs()
    assert not d.anchor_set.isEnabled()  # Must inspect rendered pixels first.
    d.preview_view.setCurrentIndex(d.preview_view.findData('rendered'))
    # Previews are JPEG: a flat colour may move by a code value.
    np.testing.assert_allclose(d.canvas.display_frame,image,atol=2)
    assert d.canvas.frame.shape==(64,96,3)  # Editing coordinates remain source-sized.
    assert d.anchor_set.isEnabled()
    d.anchor_set.click()
    anchor=obj['appearance_anchor']
    assert anchor['frame']==0 and anchor['strength']==.9
    assert anchor['mode']=='recovery' and anchor['fade_s']==1.
    assert d.anchor_fade.isEnabled()
    d.anchor_fade.setValue(.5)
    assert obj['appearance_anchor']['fade_s']==.5
    d.anchor_mode.setCurrentIndex(d.anchor_mode.findData('fixed'))
    assert obj['appearance_anchor']['mode']=='fixed' and not d.anchor_fade.isEnabled()
    d._undo()
    obj=next(r for r in d.project['regions'] if r.get('object_id')==obj['object_id'])
    assert obj['appearance_anchor']['mode']=='recovery' and d.anchor_fade.isEnabled()
    d.anchor_strength.setValue(100)
    assert obj['appearance_anchor']['strength']==1
    d.anchor_align.setChecked(True)
    assert d.canvas.display_frame is not None and not d.anchor_set.isEnabled()
    d.anchor_align.setChecked(False)
    d.anchor_remove.click()
    assert 'appearance_anchor' not in obj
    d._undo()
    restored=next(r for r in d.project['regions'] if r.get('object_id')==obj['object_id'])
    assert restored['appearance_anchor']['strength']==1
    path=tmp_path/'generated-portable-anchor.json'; masks.save(d.project,path)
    assert next(r for r in masks.load(path)['regions'] if r.get('object_track'))['appearance_anchor']==restored['appearance_anchor']
    d.timeline.setValue(3)
    assert d.canvas.display_frame is None and not d.anchor_set.isEnabled()


def test_review_render_uses_a_snapshot_follows_and_stops_without_saving(dialog,monkeypatch):
    from kukkiri import render_preview
    d=dialog; calls=[]
    before=d.project_path.read_bytes() if d.project_path.exists() else None
    masks.add_region(d.project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,5)
    d._list(); d._refresh(); d.dirty=True
    d.render_options=['--weights','generated-fake-weights','--model','kiyo-v4']
    d._set_marks(None,2)
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:calls.append((program,args)))
    d._render_review()
    assert d.render_worker is not None and not d.canvas.read_only and d.dirty
    assert (d.project_path.read_bytes() if d.project_path.exists() else None)==before
    args=calls[0][1]
    snapshot=Path(args[args.index('--mask-project')+1])
    assert snapshot!=d.project_path and masks.load(snapshot)['regions']
    assert float(args[args.index('--duration')+1])==.5
    assert float(args[args.index('--start')+1])==0.
    # Rendering does not block editing; only detection and project switches wait.
    assert '--mask-project' in args and d.object_group.isEnabled() and not d.detect.isEnabled()
    assert d.render_bar.isVisibleTo(d) and 'starting' in d.render_progress_label.text()
    image=np.full((64,96,3),120,np.uint8)
    writer=render_preview.PreviewWriter(d.src,d.project,fps=6.,step=1,run_id=d.render_run_id)
    for fi in range(3): writer.put(fi,image+fi)
    writer.finish()
    d._poll_render(); d._advance_render_preview()
    assert d.fi==0  # Follow is off by default: the playhead stays where you edit.
    assert '3/3' in d.render_progress_label.text() and d.render_progress.value()==3
    d.render_follow.setChecked(True); d.preview_view.setCurrentIndex(d.preview_view.findData('rendered'))
    d._advance_render_preview()
    assert d.fi==1
    np.testing.assert_allclose(d.canvas.display_frame,image+1,atol=2)
    d.render_follow.setChecked(False); d._advance_render_preview(); assert d.fi==1
    d._stop_review_render()
    assert d.render_stop_path.exists() and d.render_stopping
    d._render_finished(1)
    assert d.render_worker is None and d.detect.isEnabled()==d.can_detect and not d.render_bar.isVisibleTo(d)
    assert render_preview.read_frame(d.src,d._selected_preview(),1) is not None
    assert d.render_log_path.exists()


def test_resident_render_reuses_worker_and_has_cpu_and_full_ejection_controls(dialog,monkeypatch):
    import json
    from collections import deque
    d=dialog; starts=[]; writes=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:starts.append(args))
    monkeypatch.setattr(editor.QProcess,'write',lambda self,payload:writes.append(json.loads(bytes(payload))))
    d.render_options=['--weights','generated-fake-weights','--model','kiyo-v4']
    d.keep_restoration_warm.setChecked(True)
    masks.add_region(d.project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,5)
    d._list(); d._refresh(); d._render_review()
    process=d.restoration_worker
    assert process is d.render_worker and starts==[['-u','-m','kukkiri.restoration_worker']]
    def emit(data):
        chunks=deque([('kukkiri-resident: '+json.dumps(data)+'\n').encode()])
        monkeypatch.setattr(editor.QProcess,'readAllStandardOutput',lambda self:chunks.popleft() if chunks else b'')
        d._resident_read()
    emit({'event':'ready'})
    assert writes[-1]['args'][0]=='restore' and writes[-1]['id']==d.render_run_id
    emit({'event':'done','id':d.render_run_id,'code':0,'state':'gpu'})
    assert d.render_worker is None and d.restoration_worker is process and d.model_to_cpu.isEnabled()
    d._models_to_cpu()
    assert writes[-1]['action']=='cpu' and d.memory_busy
    emit({'event':'done','id':d.memory_request_id,'code':0,'state':'cpu'})
    assert not d.memory_busy and d.resident_state=='cpu'
    d._render_review()
    assert d.restoration_worker is process and len(starts)==1
    emit({'event':'done','id':d.render_run_id,'code':0,'state':'gpu'})
    d._release_all_models()
    assert d.restoration_worker is None and d.resident_state=='released'


def test_repeated_review_button_renders_a_to_b_and_keeps_warning(dialog,monkeypatch):
    from kukkiri import render_preview
    d=dialog; calls=[]
    masks.add_region(d.project,0,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],0,5)
    d.render_options=['--weights','generated-fake-weights','--model','kiyo-v4']
    d.keep_restoration_warm.setChecked(False); d.render_start.setEnabled(True)
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:calls.append(args))
    monkeypatch.setattr(editor.QProcess,'readAllStandardOutput',lambda self:b'')
    d.render_follow.setChecked(True); d.preview_view.setCurrentIndex(d.preview_view.findData('rendered'))
    for target in (2,5):
        d.timeline.setValue(target); d._mark_here('b'); d.timeline.setValue(0); d.render_start.click()
        assert d.render_target==target and d.fi==0
        assert float(calls[-1][calls[-1].index('--duration')+1])==(target+1)/6
        writer=render_preview.PreviewWriter(d.src,d.project,fps=6.,step=1,run_id=d.render_run_id)
        for fi in range(target+1): writer.put(fi,np.full((64,96,3),70+fi,np.uint8))
        writer.finish(complete=True)
        d._poll_render(); d._advance_render_preview()
        assert d.render_target==target  # Following the view cannot alter it.
        if target==5: d._record_render_output('[WARN] INVALID INDEX 420\n')
        d._render_finished(0)
        assert d.fi==target and d.render_start.isEnabled()
    assert 'INVALID INDEX 420' in d.status.text() and d.render_warnings
    assert editor.tr('Review render finished with warnings; check before using the result.') in d.status.text()


def test_cache_colors_live_on_seek_slider_and_edits_invalidate_them(dialog,monkeypatch):
    from kukkiri import cache_preflight
    from PySide6.QtWidgets import QApplication
    d=dialog; calls=[]
    def analyze(project,source,weights,cfg,**kwargs):
        calls.append(kwargs)
        return dict(processing_frames_total=4,processing_fps=6.,
                    estimated_reusable_frames=2,estimated_new_frames=2,unknown_frames=0,passthrough_frames=0,
                    jobs=[{'spec':{'frames':[0,1]},'status':'reusable'},
                          {'spec':{'frames':[2,3]},'status':'new'}])
    monkeypatch.setattr(cache_preflight,'analyze',analyze)
    d.render_options=['--model','kiyo-v4','--weights','generated-fake-weights']
    d._set_marks(None,3); d._launch_cache_timeline()
    assert d.cache_timeline_worker.wait(5000)
    QApplication.instance().processEvents()
    assert calls[-1]['start_s']==0. and calls[-1]['duration_s']==4/6
    assert d.timeline.cache_spans==[(0,1,'reusable'),(2,3,'new')]
    assert '2' in d.cache_timeline_label.text()
    image=d.timeline.grab().toImage()
    colors={image.pixelColor(x,y).name() for x in range(image.width()) for y in range(image.height())}
    assert '#41b883' in colors and '#ee6262' in colors
    d.timeline.setValue(1)  # Moving the playhead keeps the estimate; only edits redo it.
    assert d.timeline.cache_spans and not d.cache_timeline_timer.isActive()
    d._remember()
    assert not d.timeline.cache_spans


@pytest.mark.parametrize('named',[False,True])
def test_selected_mask_shows_planned_zoom_and_pixel_dimensions_without_stale_list_badges(dialog,named):
    from kukkiri import cache_preflight,mask_objects
    from kukkiri.remaster import RemasterConfig
    d=dialog
    region=masks.add_region(d.project,0,[[.2,.2],[.3,.2],[.3,.35],[.2,.35]],0,5)
    if named:
        original=region
        region=mask_objects.create(d.project,'Generated cup',0,6,[original['id']]);original['enabled']=False
    d._list();d._select_id(region['id'])
    cfg=RemasterConfig(small_object_boost=True)
    jobs=cache_preflight._plan(d.project,cache_preflight._ShapeFrames(6,(64,96),6.,1,lambda:False,None),cfg,8)
    d.render_options=['--model','kiyo-v4','--small-object-boost']
    d.small_object_report=({'processing_fps':6.,'jobs':jobs},0,6)
    d._small_object_details()
    badge=editor.tr('Planned boost ×{gain:.2f}',gain=1.5)
    assert badge in d.small_object_info.text()
    assert badge in d.canvas.region_annotation(region)
    assert badge not in d.canvas.region_annotation(region,d.project)  # Persistent list labels stay stable.
    assert 'source' in d.small_object_info.toolTip().lower() or editor.tr('AI clip: source frames {first}–{last}, route {route}.',first=0,last=5,route='primary') in d.small_object_info.toolTip()
    d.render_options=['--model','kiyo-v4']; d._small_object_details()
    assert editor.tr('Enhancement off') in d.canvas.region_annotation(region)
    d.render_options.append('--small-object-boost');d._queue_cache_timeline()
    assert not d.canvas.small_object_badges and d.small_object_report is None


def test_selected_mask_explains_ltx_instead_of_claiming_zoom(dialog):
    d=dialog
    region=masks.add_region(d.project,0,[[.1,.1],[.8,.1],[.8,.8],[.1,.8]],0,5)
    d._list();d._select_id(region['id']);d.render_options=['--small-object-boost']
    info={'applied':False,'reason':'ltx','gain':1.,'scale':2.,'normal_scale':2.,
          'largest_side':200,'threshold':128,'target_sizes':[[200,200]]*6}
    d.small_object_report=({'processing_fps':6.,'jobs':[{'spec':{'frames':list(range(6)),'route':'ltx'},
                            'region_id':region['id'],'object_id':None,'small_object':info}]},0,6)
    d._small_object_details()
    assert 'LTX' in d.small_object_info.text()
    assert editor.tr('No boost') in d.canvas.region_annotation(region)


def test_object_zoom_controls_use_independent_range_save_undo_and_remove(dialog):
    from kukkiri import mask_objects as objects
    d=dialog;region=objects.create(d.project,'Generated cup',0,6)
    d._list();d._select_id(region['id']);d._refresh()
    assert d.zoom_apply.isEnabled()
    d.timeline.setValue(2);d.zoom_set_start.click()
    d.timeline.setValue(4);d.zoom_set_end.click()
    d.zoom_factor.setCurrentIndex(d.zoom_factor.findData(3.))
    original=(region['start'],region['end'],d.first_frame,d.stop_frame)
    d.zoom_apply.click()
    assert region['object_zoom_ranges']==[[2,4,3.]]
    assert (region['start'],region['end'],d.first_frame,d.stop_frame)==original
    d._save();saved=masks.load(d.project_path,d.src)
    assert saved['regions'][0]['object_zoom_ranges']==[[2,4,3.]]
    d.zoom_ranges.setCurrentRow(0);d.zoom_remove.click()
    assert 'object_zoom_ranges' not in region
    d._undo();assert d._object_region()['object_zoom_ranges']==[[2,4,3.]]
    d.timeline.setValue(1)
    assert (d.zoom_start.value(),d.zoom_end.value())==(2,4)  # Seeking does not reset the chosen period.


def test_forced_ltx_hint_is_visible_with_automatic_enhancement_off(dialog):
    from kukkiri import mask_objects as objects
    d=dialog;region=objects.create(d.project,'Generated cup',0,6)
    objects.set_zoom_range(d.project,region['object_id'],0,5,4.)
    d._list();d._select_id(region['id']);d.render_options=['--model','kiyo-ltx-v1']
    info={'applied':True,'reason':'forced','gain':2.,'scale':4.,'normal_scale':2.,'requested':4.,
          'largest_side':140,'threshold':128,'target_sizes':[[140,140]]*6}
    d.small_object_report=({'processing_fps':6.,'jobs':[{'spec':{'frames':list(range(6)),'route':'ltx'},
        'region_id':'object:'+region['object_id'],'object_id':region['object_id'],'small_object':info}]},0,6)
    d._small_object_details()
    assert editor.tr('Planned boost ×{gain:.2f}',gain=2.) in d.small_object_info.text()
    assert 'ltx' in d.small_object_info.toolTip()
    assert editor.tr('Requested ×{requested:g}; actual extra enlargement ×{gain:.2f}. The full object and context are retained.',requested=4.,gain=2.) in d.small_object_info.toolTip()


def test_sidebar_uses_task_pages_with_fixed_object_list(dialog):
    from PySide6.QtWidgets import QApplication
    d=dialog
    expected={'objects':(d.object_group,d.assignment_group,d.region_range_group),
              'keys':(d.motion_group,d.visibility_group,d.propagation_group),
              'detect':(d.confidence_group,d.detect_group,d.reset_group),
              'render':(d.render_group,d.coverage_group,d.anchor_group,d.history_group,d.model_memory),
              'project':(d.project_group,),
              'history':(d.history_list,)}
    steps={'objects':'edit','keys':'edit','detect':'detect','render':'render','project':'detect','history':'edit'}
    assert d.task_tabs.count()==5 and not d.task_tabs.tabBar().isVisible()
    for key,groups in expected.items():
        d._show_task(key); QApplication.instance().processEvents()
        assert d.task_tabs.currentIndex()==d.task_pages[key]
        assert d.regions.isVisible()
        assert all(d.task_scrolls[key].isAncestorOf(group) for group in groups)
        assert d.step_buttons[steps[key]].isChecked()
        assert d.edit_nav.isVisible()==(steps[key]=='edit')
    d._show_step('render'); assert d.task_tabs.currentIndex()==d.task_pages['render']
    d._show_step('edit'); assert d.task_tabs.currentIndex()==d.task_pages['history']
    d._show_task('objects')


def test_tool_rail_mirrors_the_tool_choice(dialog):
    d=dialog
    for index in range(d.tool.count()):
        d.tool_buttons.button(index).click()
        assert d.tool.currentIndex()==index and d.tool_buttons.checkedId()==index
    d.tool.setCurrentIndex(d.tool.findData('paint'))
    assert d.tool_buttons.checkedId()==d.tool.findData('paint') and d.brush_label.isEnabled()


def test_unsaved_state_is_shown_and_cancel_becomes_close(dialog):
    from PySide6.QtWidgets import QDialogButtonBox
    cancel=dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel)
    dialog.dirty=True
    assert dialog.dirty_label.text() and cancel.text()==editor.tr('Cancel')
    dialog.dirty=False
    assert not dialog.dirty_label.text() and cancel.text()==editor.tr('Close')


def test_deleting_a_multi_region_object_asks_first(dialog,monkeypatch,confirmations):
    import copy
    first,_=add_segmented_region(dialog)
    second=copy.deepcopy(first); second['id']='auto-1'
    dialog.project['regions'].append(second)
    for region in dialog.project['regions']: region['object_id']='obj-a'
    dialog.current_id=second['id']; dialog._list()
    monkeypatch.setattr(editor.MaskReviewDialog,'_confirm',lambda self,text:(confirmations.append(text),False)[1])
    dialog._confirm_delete_region()
    assert len(confirmations)==1 and len(dialog.project['regions'])==2
    monkeypatch.setattr(editor.MaskReviewDialog,'_confirm',lambda self,text:True)
    dialog._confirm_delete_region()
    assert dialog.project['regions']==[]


def test_frame_redetection_callback_replaces_edits_and_can_be_undone(dialog, monkeypatch):
    region, _ = add_segmented_region(dialog)
    dialog.project["original_masks"] = masks.original_snapshot(dialog.project)
    dialog._edited([[.6, .2], [.8, .2], [.8, .5], [.6, .5]])
    dialog.timeline.setValue(3)
    monkeypatch.setattr(editor.QProcess, "start", lambda *a: None)
    dialog._start_detection(frame_only=True)
    fresh = masks.inspect_source(dialog.src)
    mask = np.zeros((64, 96), bool)
    mask[20:40, 40:60] = True
    fresh["regions"] = [{"id": "fresh", "label": "mosaic", "enabled": True, "start": 3, "end": 3,
                          "samples": {"3": {"box": [40/96, 20/64, 60/96, 40/64], "mask": masks.pack_mask(mask)}},
                          "keyframes": []}]
    fresh["original_masks"] = masks.original_snapshot(fresh)
    masks.save(fresh, dialog.scan_output)
    dialog._scan_done(0)
    current = [masks.region_at(r, 3, (64, 96)) for r in dialog.project["regions"]]
    current = [d for d in current if d is not None]
    assert len(current) == 1
    np.testing.assert_array_equal(current[0].mask, mask)
    dialog._undo()
    assert len(dialog.project["regions"]) == 1
    np.testing.assert_array_equal(masks.region_at(dialog.project["regions"][0], 3, (64, 96)).mask,
                                  masks.unpack_mask(region["samples"]["3"]["mask"]))
    assert masks.region_at(dialog.project["regions"][0], 0, (64, 96)).box[0] >= 57


def test_video_settings_stay_with_the_video_not_the_shared_defaults(tmp_path, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "generated-settings.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (96, 64))
    for fi in range(3): writer.write(np.full((64, 96, 3), 50 + fi, np.uint8))
    writer.release()
    parent = QWidget()
    parent.settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    d = editor.MaskReviewDialog(parent, path, can_detect=False, sensitivity="high", gap=9, threshold=.3,
                                mask_padding=4, video_settings=True)
    try:
        d.detector_controls.backend.setCurrentIndex(d.detector_controls.backend.count() - 1)
        d.gap_box.setValue(11)
        assert not parent.settings.contains("detector_backend")
        chosen = d.chosen_settings()
        assert (chosen["sensitivity"], chosen["gap"], chosen["custom_confidence"], chosen["mask_padding"]) == ("high", 11, "true", 4)
        assert chosen["confidence"] == pytest.approx(.3) and d.gap == 11
    finally:
        d.dirty = False
        d.reject(); d.deleteLater(); parent.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_edit_history_lists_named_steps_and_jumps_back_and_forward(dialog):
    d=dialog
    d._show_task('history')
    assert d.history_list.count()==1 and d.history_list.item(0).text()==editor.tr("Opened")
    original=copy.deepcopy(d.project)
    d.timeline.setValue(1)
    for name in ("A","B"):
        d.object_name.setText(name); d._new_object()
    assert d.history_list.count()==3
    assert d.history_list.item(1).text().startswith(editor.tr("New object"))
    assert editor.tr("frame {frame}",frame=1) in d.history_list.item(1).text()
    d.history_list.setCurrentRow(0)
    assert d.project["regions"]==original["regions"] and len(d.redo_stack)==2
    assert d.history_list.currentRow()==0 and d.history_list.count()==3
    d.history_list.setCurrentRow(2)
    assert [r.get("object_name") for r in d.project["regions"] if r.get("object_track")]==["A","B"]
    d.history_list.setCurrentRow(1)
    d.object_name.setText("C"); d._new_object()
    assert d.history_list.count()==3 and not d.redo_stack


def test_object_list_shows_whether_each_object_is_on_this_frame(dialog):
    from kukkiri import mask_objects, mask_tracks
    d=dialog
    a=mask_objects.create(d.project,"A",0,6)
    a["end"]=5; a["samples"]={str(f):{"box":[.1,.1,.3,.3],"score":1.} for f in range(6)}
    b=mask_objects.create(d.project,"B",0,6)
    b["start"],b["end"],b["samples"]=4,5,{"4":{"box":[.5,.5,.7,.7]},"5":{"box":[.5,.5,.7,.7]}}
    mask_objects.set_hidden(d.project,a["object_id"],2,4,True)
    d._list(); d.timeline.setValue(2)
    states={d.regions.item(i).data(editor.Qt.ItemDataRole.UserRole):d.regions.item(i).toolTip().split("\n")[0]
            for i in range(d.regions.count())}
    assert states[a["id"]]==editor.tr(mask_tracks.STATE_TEXT[mask_tracks.HIDDEN])
    assert states[b["id"]]==editor.tr(mask_tracks.STATE_TEXT[mask_tracks.ABSENT])
    d.frame_only.setChecked(True)
    hidden={d.regions.item(i).data(editor.Qt.ItemDataRole.UserRole):d.regions.item(i).isHidden() for i in range(d.regions.count())}
    assert hidden[b["id"]] and not hidden[a["id"]]
    d.current_id=a["id"]; d._show_hidden_here()
    assert a["hidden_ranges"]==[] and mask_tracks.state_at(d.project,a,2)==mask_tracks.VISIBLE
    assert d.undo_stack[-1][1]["label"]=="Show again"
    d.frame_only.setChecked(False)


def test_track_lanes_select_objects_and_seek(dialog):
    from kukkiri import mask_objects
    d=dialog
    a=mask_objects.create(d.project,"A",0,6); a["end"]=5; a["samples"]={str(f):{"box":[.1,.1,.3,.3]} for f in range(6)}
    b=mask_objects.create(d.project,"B",0,6); b["end"]=5; b["samples"]={str(f):{"box":[.5,.5,.7,.7]} for f in range(6)}
    d.current_id=a["id"]; d._list()
    assert [lane["name"] for lane in d.tracks.data][:2]==["B","A"]
    assert d.tracks.selected==a["object_id"]
    d.tracks.select.emit(b["object_id"],3); d.tracks.seek.emit(3)
    assert d.current_id==b["id"] and d.fi==3 and d.tracks.frame==3 and d.tracks.selected==b["object_id"]


def test_shortcuts_follow_image_editor_conventions(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from kukkiri import mask_objects
    d=dialog
    assert d.tool.findData("move")==-1
    for key,mode in ((Qt.Key.Key_T,"transform"),(Qt.Key.Key_R,"rectangle"),(Qt.Key.Key_P,"polygon"),
                     (Qt.Key.Key_B,"paint"),(Qt.Key.Key_E,"erase"),(Qt.Key.Key_V,"edit")):
        QTest.keyClick(d.canvas,key); assert d.tool.currentData()==mode
    assert [d.tool_buttons.button(i).key for i in range(d.tool.count())]==["V","T","R","P","B","E"]
    QTest.keyClick(d.canvas,Qt.Key.Key_D,Qt.KeyboardModifier.ShiftModifier)
    assert d.fi==5  # 10 frames forward, clamped to the 6-frame clip
    QTest.keyClick(d.canvas,Qt.Key.Key_Left,Qt.KeyboardModifier.ShiftModifier)
    assert d.fi==0
    obj=mask_objects.create(d.project,"A",0,6); obj["end"]=5
    obj["samples"]={str(f):{"box":[.1,.1,.3,.3]} for f in range(6)}
    obj["keyframes"]=[{"frame":f,"points":[[.1,.1],[.3,.1],[.3,.3]]} for f in (2,4)]
    d.current_id=obj["id"]; d._list()
    QTest.keyClick(d.canvas,Qt.Key.Key_L); assert d.fi==2
    QTest.keyClick(d.canvas,Qt.Key.Key_L); assert d.fi==4
    QTest.keyClick(d.canvas,Qt.Key.Key_J); assert d.fi==2
    QTest.keyClick(d.canvas,Qt.Key.Key_J); assert d.fi==2 and d.status.text()==editor.tr("No earlier key")


def test_comma_and_period_jump_where_the_object_appears_and_disappears(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from kukkiri import mask_objects
    d=dialog
    QTest.keyClick(d.canvas,Qt.Key.Key_Period)
    assert d.status.text()==editor.tr('Select an object to jump between where it appears and disappears')
    obj=mask_objects.create(d.project,"A",0,6); obj["end"]=5
    obj["samples"]={str(f):{"box":[.1,.1,.3,.3]} for f in (0,1,3,5)}
    d.current_id=obj["id"]; d._list(); d._update_tracks(); d.timeline.setValue(0)
    lane=d.tracks.data[0]
    assert lane["runs"]==[[0,1],[3,3],[5,5]] and ("gap",2,2) in lane["flags"]
    QTest.keyClick(d.canvas,Qt.Key.Key_Period)
    assert d.fi==1 and d.status.text()==editor.tr('Last seen at frame {frame}',frame=1)
    QTest.keyClick(d.canvas,Qt.Key.Key_Period)
    assert d.fi==3 and d.object_hide_end.value()==3
    QTest.keyClick(d.canvas,Qt.Key.Key_Comma); assert d.fi==1
    d.timeline.setValue(5)
    QTest.keyClick(d.canvas,Qt.Key.Key_Period)
    assert d.status.text()==editor.tr('No later appearance or disappearance')


def test_playback_buffer_layers_match_live_painting_and_follow_edits(dialog):
    import time
    add_segmented_region(dialog)
    dialog.object_name.setText("Object A")
    dialog.object_new.click()
    hw=dialog.frame.shape[:2]
    shape=dialog.canvas._overlay_shape(hw)
    for frame in range(dialog.first_frame,dialog.stop_frame):
        dialog.timeline.setValue(frame)
        live=dialog.canvas.coverage_layer(hw)
        with masks.reuse_unpacked():
            prepared=dialog.canvas.coverage_layer(hw,dialog._snapshot(),frame,shape)
        assert np.array_equal(live[0],prepared[0]) and np.array_equal(live[1],prepared[1])
        assert live[2]==prepared[2] and [r["id"] for r,_ in live[3]]==[r["id"] for r,_ in prepared[3]]
    dialog.timeline.setValue(dialog.first_frame)
    dialog._toggle_play()
    try:
        assert dialog.playback_buffer is not None
        end=time.monotonic()+5
        while dialog._playback_layers(dialog.fi+1,hw,shape) is None:
            assert time.monotonic()<end
            time.sleep(.005)
        dialog._remember("Generated edit")
        assert dialog._playback_layers(dialog.fi+1,hw,shape) is None
    finally:
        dialog._toggle_play()
    assert dialog.playback_buffer is None and dialog.canvas.layer_lookup is None


def add_two_runs(dialog):
    region, original = add_segmented_region(dialog)
    del region["samples"]["3"]  # Runs 0–2 and 4–5.
    dialog._list(); dialog._refresh()
    return region


def press(dialog, key, modifier=None):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyClick(dialog.canvas, key, modifier or Qt.KeyboardModifier.NoModifier)


def test_delete_removes_only_the_connected_run_at_the_playhead_and_undoes(dialog):
    from PySide6.QtCore import Qt
    add_two_runs(dialog)
    dialog.timeline.setValue(1)
    press(dialog, Qt.Key.Key_Delete)
    frames = sorted(int(f) for r in dialog.project["regions"] for f in r["samples"])
    assert frames == [4, 5]
    dialog._undo()
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [0, 1, 2, 4, 5]
    dialog.timeline.setValue(3)  # No mask here: nothing changes.
    press(dialog, Qt.Key.Key_Delete)
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [0, 1, 2, 4, 5]
    dialog.timeline.setValue(4)
    press(dialog, Qt.Key.Key_Delete, Qt.KeyboardModifier.ShiftModifier)  # The whole region.
    assert dialog.project["regions"] == []


def test_timeline_selection_clicks_and_delete_selected_frames(dialog):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    add_two_runs(dialog)
    tracks = dialog.tracks
    tracks.resize(tracks.HEADER + 600, tracks.height())
    def click(frame, modifier=Qt.KeyboardModifier.NoModifier):
        y = round(tracks._lane_top(0) + tracks.LANE / 2)
        QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, modifier, QPoint(round(tracks._x(frame)), y))
    key = tracks.data[0]["key"]
    click(1)  # Moves the playhead only: Delete must keep meaning "this run".
    assert tracks.selection == {} and dialog.fi == 1
    click(1, Qt.KeyboardModifier.ControlModifier)
    assert tracks.selection == {key: [[1, 1]]}
    click(4, Qt.KeyboardModifier.ControlModifier)
    assert tracks.selection == {key: [[1, 1], [4, 4]]} and dialog.fi == 1
    click(4, Qt.KeyboardModifier.ControlModifier)
    assert tracks.selection == {key: [[1, 1]]}
    click(5, Qt.KeyboardModifier.ShiftModifier)  # From the last click (frame 4), like a file list.
    assert tracks.selection == {key: [[4, 5]]}
    click(1, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert tracks.selection == {key: [[1, 5]]}
    press(dialog, Qt.Key.Key_Escape)
    assert tracks.selection == {}
    click(1); click(2, Qt.KeyboardModifier.ShiftModifier)
    press(dialog, Qt.Key.Key_Delete)
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [0, 4, 5]
    assert tracks.selection == {}
    click(5, Qt.KeyboardModifier.ControlModifier)
    press(dialog, Qt.Key.Key_Delete, Qt.KeyboardModifier.ShiftModifier)  # Its connected run 4–5.
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [0]


def test_delete_after_clicking_a_lane_and_jumping_removes_the_run_at_the_playhead(dialog):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    add_two_runs(dialog)
    tracks = dialog.tracks
    tracks.resize(tracks.HEADER + 600, tracks.height())
    y = round(tracks._lane_top(0) + tracks.LANE / 2)
    QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(round(tracks._x(3)), y))
    assert dialog.fi == 3 and tracks.selection == {}  # Frame 3 has no mask.
    QTest.keyClick(tracks, Qt.Key.Key_Period)  # Where it appears again.
    assert dialog.fi == 4
    QTest.keyClick(tracks, Qt.Key.Key_Delete)
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [0, 1, 2]


def test_timeline_double_click_selects_the_run_and_menu_lists_actions(dialog):
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    add_two_runs(dialog)
    tracks = dialog.tracks
    tracks.resize(tracks.HEADER + 600, tracks.height())
    y = round(tracks._lane_top(0) + tracks.LANE / 2)
    QTest.mouseDClick(tracks, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(round(tracks._x(1)), y))
    key = tracks.data[0]["key"]
    assert tracks.selection == {key: [[0, 2]]}
    seen = []
    def choose():
        menu = QApplication.activePopupWidget()
        seen.extend(a.text() for a in menu.actions())
        next(a for a in menu.actions() if a.text() == editor.tr("Delete masks on selected frames (Delete)")).trigger()
        menu.close()
    QTimer.singleShot(0, choose)
    QTest.mouseClick(tracks, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(round(tracks._x(1)), y))
    assert editor.tr("Delete selected frames and their connected runs (Shift+Delete)") in seen
    assert sorted(int(f) for r in dialog.project["regions"] for f in r["samples"]) == [4, 5]


def test_playback_follows_a_wall_clock_at_the_chosen_speed(dialog, monkeypatch):
    from PySide6.QtCore import Qt
    assert dialog.timer.timerType() == Qt.TimerType.PreciseTimer
    for f in range(dialog.first_frame, dialog.stop_frame): dialog.frames.get(f)
    clock = [100.]
    monkeypatch.setattr(editor.time, "perf_counter", lambda: clock[0])
    dialog.speed.setCurrentIndex(dialog.speed.findData(2.))
    dialog.timeline.setValue(0)
    dialog._toggle_play()
    try:
        clock[0] += 1 / 6  # Two frames at 2x of a 6 fps video.
        dialog._next_frame()
        assert dialog.fi == 2
        clock[0] += .01  # Not yet time for the next frame.
        dialog._next_frame()
        assert dialog.fi == 2
        dialog.timeline.setValue(1)  # A seek by hand restarts the clock there.
        clock[0] += 1 / 12
        dialog._next_frame()
        assert dialog.fi == 2
        clock[0] += 10
        dialog._next_frame(); dialog._next_frame()
        assert dialog.fi == dialog.stop_frame - 1 and not dialog.timer.isActive()
    finally:
        if dialog.timer.isActive(): dialog._toggle_play()


@pytest.mark.parametrize("named",[False,True])
def test_coverage_shows_moves_and_brush_strokes_while_the_mouse_is_held(dialog,named):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,_=add_segmented_region(dialog)
    if named:
        dialog.object_name.setText("A"); dialog.object_new.click()
    hw=dialog.frame.shape[:2]
    resting=dialog.canvas.coverage_layer(hw)[1].copy()
    dialog.tool.setCurrentIndex(dialog.tool.findData("edit"))
    start=move_point(dialog,(.25,.47)); end=move_point(dialog,(.5,.595))
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(dialog.canvas,end)
    held=dialog.canvas.coverage_layer(hw)
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=end)
    released=dialog.canvas.coverage_layer(hw)
    assert not np.array_equal(held[1],resting)
    assert (held[1]!=released[1]).mean()<.01  # The preview is the result.
    np.testing.assert_array_equal(held[0][...,3]>0,released[0][...,3]>0)
    dialog.tool.setCurrentIndex(dialog.tool.findData("paint"))
    dialog.brush_size.setValue(10)
    before=dialog.canvas.coverage_layer(hw)[1].sum()
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=move_point(dialog,(.85,.15)))
    QTest.mouseMove(dialog.canvas,move_point(dialog,(.9,.25)))
    assert dialog.canvas.stroke is not None
    assert dialog.canvas.coverage_layer(hw)[1].sum()>before  # Paint shows before release.
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton,pos=move_point(dialog,(.9,.25)))


def test_selection_follows_the_object_when_its_selected_piece_is_deleted(dialog):
    from PySide6.QtCore import Qt
    add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    oid=dialog._region()["object_id"]
    masks.remove_frames(dialog.project,[dialog._region()["id"]],[[3,3]])  # Two pieces: 0–2 and 4–5.
    dialog._list()
    first=next(r for r in dialog.project["regions"] if r.get("object_id")==oid and r["start"]==0)
    dialog.current_id=first["id"]; dialog._list()
    dialog.timeline.setValue(1)
    press(dialog,Qt.Key.Key_Delete)
    region=dialog._region()
    assert region is not None and region["object_id"]==oid and region["start"]==4
    assert dialog.tracks.selected==oid
    dialog.timeline.setValue(4)
    press(dialog,Qt.Key.Key_Delete)  # Delete keeps working on the same object.
    assert not any(r.get("object_id")==oid for r in dialog.project["regions"])
    assert dialog._region() is None
    dialog._undo()
    assert dialog._region() is not None and dialog._region()["object_id"]==oid


def test_esc_and_empty_canvas_clicks_deselect_and_delete_explains_it(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    region,_=add_segmented_region(dialog)
    press(dialog,Qt.Key.Key_Escape)
    assert dialog._region() is None and dialog.tracks.selected is None
    press(dialog,Qt.Key.Key_Delete)
    assert dialog.project["regions"]==[region]
    assert dialog.status.text()==editor.tr("Nothing is selected. Click an object on the canvas or its lane, then press Delete.")
    dialog._select_id(region["id"])
    assert dialog._region() is region
    dialog.tool.setCurrentIndex(dialog.tool.findData("edit"))
    QTest.mouseClick(dialog.canvas,Qt.MouseButton.LeftButton,pos=move_point(dialog,(.9,.9)))
    assert dialog._region() is None


def test_object_track_menu_offers_rename_on_the_lane_name(dialog):
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    add_segmented_region(dialog)
    dialog.object_name.setText("A"); dialog.object_new.click()
    dialog._deselect()
    tracks=dialog.tracks
    seen=[]
    def look():
        menu=QApplication.activePopupWidget()
        seen.extend(a.text() for a in menu.actions())
        menu.close()
    QTimer.singleShot(0,look)
    y=round(tracks._lane_top(0)+tracks.LANE/2)
    QTest.mouseClick(tracks,Qt.MouseButton.RightButton,Qt.KeyboardModifier.NoModifier,QPoint(40,y))
    assert seen==[editor.tr("Rename object")] and tracks.selection=={}
    assert dialog._region()["object_name"]=="A"


def test_a_b_marks_from_keys_ruler_and_boxes_lock_while_rendering(dialog,monkeypatch):
    from PySide6.QtCore import QPoint
    d=dialog
    d.render_options=['--weights','generated-fake-weights','--model','kiyo-v4']
    assert d._render_span()==(0,5) and editor.tr('Render review period (frames {a}–{b})',a=0,b=5)==d.render_start.text()
    d.timeline.setValue(4); d._mark_here('a')
    d.timeline.setValue(2); d._mark_here('b')  # B before A clears A.
    assert (d.mark_a,d.mark_b)==(None,2) and d.tracks.marks==(None,2)
    d.timeline.setValue(1); d._mark_here('a')
    assert d._render_span()==(1,2) and d.mark_a_box.value()==1 and d.mark_b_box.value()==2
    assert editor.tr('Render A–B (frames {a}–{b})',a=1,b=2)==d.render_start.text()
    d.mark_b_box.setValue(4); assert d._render_span()==(1,4) and d.tracks.marks==(1,4)
    d.tracks.marks_changed.emit(3,4); assert d._render_span()==(3,4)  # Dragged on the ruler.
    calls=[]
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:calls.append(args))
    d.keep_restoration_warm.setChecked(False); d.render_start.setEnabled(True); d.render_start.click()
    args=calls[-1]
    assert float(args[args.index('--start')+1])==.5 and float(args[args.index('--duration')+1])==2/6
    assert d.tracks.marks_locked and not d.mark_a_box.isEnabled()
    d._mark_here('a'); d._set_marks(None,None)
    assert d._render_span()==(3,4) and 'locked' in d.status.text()
    # Edits and frame steps keep working during the render.
    d._step_frame(1); assert d.fi==2
    region=masks.add_region(d.project,d.fi,[[.2,.2],[.6,.2],[.6,.8],[.2,.8]],d.fi,5)
    d._list(); d._select_id(region['id']); d._delete_run()
    assert not any(r['id']==region['id'] for r in d.project['regions'])
    d._render_finished(1)
    assert not d.tracks.marks_locked and d.mark_clear.isEnabled()
    d.mark_clear.click(); assert (d.mark_a,d.mark_b)==(None,None) and d.tracks.marks==(None,None)


def test_ruler_and_seek_bar_draw_a_and_b_in_their_own_colours(dialog):
    from kukkiri.ui_theme import color
    d=dialog
    d.tracks.resize(600,d.tracks.height()); d.timeline.resize(600,d.timeline.height()); d._set_marks(2,3)
    assert d.timeline.marks==(2,3)
    def colours(widget,rows):
        image=widget.grab().toImage()
        return {image.pixelColor(x,y).name() for x in range(image.width()) for y in rows}
    for widget in (d.tracks,d.timeline):
        seen=colours(widget,range(2,8))
        assert color('mark_a').name() in seen and color('mark_b').name() in seen
    d._set_marks(2,None)
    seen=colours(d.timeline,range(2,8))
    assert color('mark_a').name() in seen and color('mark_b').name() not in seen
    d.tracks.set_marks(2,3,True)
    assert color('mark_b').name() in colours(d.tracks,range(2,8))


def test_pressing_i_or_o_again_on_the_same_frame_clears_that_mark(dialog):
    d=dialog
    d.timeline.setValue(1); d._mark_here('a'); d.timeline.setValue(4); d._mark_here('b')
    assert (d.mark_a,d.mark_b)==(1,4)
    d._mark_here('b'); assert (d.mark_a,d.mark_b)==(1,None)
    d.timeline.setValue(1); d._mark_here('a'); assert (d.mark_a,d.mark_b)==(None,None)
    d._mark_here('a'); assert d.mark_a==1  # A third press sets it again.


def test_clicking_the_seek_bar_jumps_to_that_frame_and_drags_from_there(dialog):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    d=dialog; bar=d.timeline
    bar.resize(600,bar.height()); d.timeline.setValue(0)
    handle=bar._geometry()[2]
    def x_of(frame):
        return round(handle.width()/2+(bar.width()-handle.width())*frame/(bar.maximum()-bar.minimum()))
    y=bar._geometry()[1].center().y()
    QTest.mouseClick(bar,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,QPoint(x_of(4),y))
    assert d.fi==4
    QTest.mouseClick(bar,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,QPoint(x_of(1),y))
    assert d.fi==1
    QTest.mousePress(bar,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,QPoint(x_of(5),y))
    assert d.fi==5 and bar.isSliderDown()
    QTest.mouseMove(bar,QPoint(x_of(2),y)); assert d.fi==2
    QTest.mouseRelease(bar,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,QPoint(x_of(2),y))


def test_closing_during_a_render_stops_it_then_closes(dialog,monkeypatch):
    d=dialog
    d.render_options=['--weights','generated-fake-weights','--model','kiyo-v4']
    monkeypatch.setattr(editor.QProcess,'start',lambda self,program,args:None)
    d.keep_restoration_warm.setChecked(False); d._render_review()
    d.done(editor.QDialog.DialogCode.Rejected)
    assert d.isVisible() and d.render_stopping and d.close_after_render is not None
    closed=[]
    monkeypatch.setattr(editor.QDialog,'done',lambda self,result:closed.append(result))
    d._render_finished(130)
    from PySide6.QtWidgets import QApplication
    for _ in range(5): QApplication.instance().processEvents()
    assert closed


def test_zoomed_timeline_scrolls_with_its_bar_and_resizes_with_the_divider(dialog):
    d=dialog
    assert not d.track_bar.isVisibleTo(d)
    d.tracks.MIN_SPAN=1  # The generated clip has only 6 frames.
    d.tracks.show_range(1,1)
    assert d.track_bar.isVisibleTo(d)
    d.track_bar.setValue(d.track_bar.maximum())
    assert abs(d.tracks.view1-(d.stop_frame-1))<1e-6
    d.tracks.show_all()
    assert not d.track_bar.isVisibleTo(d)
    assert d.view_splitter.count()==2 and d.view_splitter.widget(1).isAncestorOf(d.tracks)


def test_canvas_label_shows_the_objects_key_state(dialog):
    from kukkiri import mask_objects as objects, mask_motion as motion, mask_tracks
    d=dialog
    region=objects.create(d.project,'Generated cup',0,6)
    for f in (1,4): masks.set_brush(region,f,np.pad(np.ones((20,30),bool),((20,24),(30,36))),np.zeros((64,96),bool))
    region['start'],region['end']=0,5
    motion.add(region,1,(64,96)); motion.add(region,4,(64,96))
    d._list(); d._select_id(region['id'])
    def green_pixels():
        d.canvas.repaint()
        image=d.canvas.grab().toImage()
        return sum(image.pixelColor(x,y).name()=='#3fb97a' for x in range(0,image.width(),1) for y in range(0,min(image.height(),400)))
    d.timeline.setValue(1)
    assert mask_tracks.key_state(d.project,region,1)=='start' and green_pixels()>0
    d.timeline.setValue(2)
    assert mask_tracks.key_state(d.project,region,2)=='keyed' and green_pixels()==0

