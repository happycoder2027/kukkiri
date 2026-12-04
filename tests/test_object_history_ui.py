"""Object history reset UI and continuity; generated pixels only, CPU only."""
import copy
import cv2,numpy as np,pytest
from kukkiri import mask_review as masks,mask_objects
from kukkiri.mask_continuity import profile

editor=pytest.importorskip("kukkiri.mask_editor")


@pytest.fixture
def dialog(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import QCoreApplication,QEvent
    from PySide6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    source=tmp_path/"generated-history-geometry.mp4"
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"mp4v"),6,(96,64))
    assert writer.isOpened()
    for frame in range(6):
        pixels=np.full((64,96,3),35,np.uint8)
        pixels[20:40,20+frame:40+frame]=(180,100,60)
        writer.write(pixels)
    writer.release()
    d=editor.MaskReviewDialog(None,source,can_detect=False)
    points=[[.2,.2],[.45,.2],[.45,.6],[.2,.6]]
    original=masks.add_region(d.project,0,points,0,5)
    obj=mask_objects.create(d.project,"Generated object",0,6,[original["id"]])
    for r in d.project["regions"]:
        if not r.get("object_track"): r["enabled"]=False
    d.current_id=obj["id"]; d._list(); d._select_id(obj["id"])
    d.show(); app.processEvents()
    yield d
    d.dirty=False; d.reject(); d.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


def current_object(dialog):
    return next(r for r in dialog.project["regions"] if r.get("object_track"))


def test_object_history_reset_and_remove_are_undoable_without_changing_shapes(dialog):
    before=copy.deepcopy(current_object(dialog))
    dialog.timeline.setValue(2)
    dialog.timer.start()
    dialog.object_history_start.click()
    obj=current_object(dialog)
    assert obj["history_breaks"]==[2] and not dialog.timer.isActive()
    assert {k:v for k,v in obj.items() if k!="history_breaks"}==before
    assert not dialog.object_history_start.isEnabled() and dialog.object_history_remove.isEnabled()
    assert "2" in dialog.object_history_label.text()
    dialog._undo()
    assert current_object(dialog).get("history_breaks",[])==[]
    dialog._redo()
    assert current_object(dialog)["history_breaks"]==[2]
    dialog.object_history_remove.click()
    assert current_object(dialog).get("history_breaks",[])==[]
    assert dialog.object_history_start.isEnabled() and not dialog.object_history_remove.isEnabled()
    dialog._undo()
    assert current_object(dialog)["history_breaks"]==[2]


def test_reset_positions_follow_navigation_and_survive_save_reload(dialog):
    dialog.timeline.setValue(0); dialog.object_history_start.click()
    dialog.timeline.setValue(4); dialog.object_history_start.click()
    assert current_object(dialog)["history_breaks"]==[0,4]
    dialog.timeline.setValue(2)
    assert dialog.object_history_start.isEnabled() and not dialog.object_history_remove.isEnabled()
    dialog.timeline.setValue(4)
    assert not dialog.object_history_start.isEnabled() and dialog.object_history_remove.isEnabled()
    name=current_object(dialog)["object_name"]
    dialog._save()
    loaded=masks.load(dialog.project_path,dialog.src)
    obj=next(r for r in loaded["regions"] if r.get("object_track"))
    assert obj["history_breaks"]==[0,4] and obj["object_name"]==name


def test_continuity_break_splits_run_without_becoming_scene_cut(dialog):
    obj=current_object(dialog)
    mask_objects.set_history_break(dialog.project,obj["object_id"],3,True)
    data,_=profile(dialog.project,obj,0,6)
    assert data["runs"]==[(0,2),(3,5)]
    assert data["cuts"]==[] and data["history_breaks"]==[3] and data["memory_links"]==[]


def test_hidden_gap_cannot_reconnect_across_history_break(dialog):
    obj=current_object(dialog)
    mask_objects.set_hidden(dialog.project,obj["object_id"],2,4,True)
    data,cache=profile(dialog.project,obj,0,6)
    assert data["runs"]==[(0,1),(4,5)] and data["memory_links"]==[(1,4)]
    mask_objects.set_history_break(dialog.project,obj["object_id"],3,True)
    updated,_=profile(dialog.project,obj,0,6,cache=cache)
    assert updated["runs"]==data["runs"] and updated["memory_links"]==[]


def test_continuity_unions_history_breaks_from_object_parts(dialog):
    obj=current_object(dialog)
    another=copy.deepcopy(obj); another["id"]+="-part"
    another["history_breaks"]=[4]
    obj["history_breaks"]=[2]
    dialog.project["regions"].append(another)
    data,_=profile(dialog.project,obj,0,6)
    assert data["history_breaks"]==[2,4] and data["runs"]==[(0,1),(2,3),(4,5)]
    assert data["memory_links"]==[]


def test_continuity_bar_draws_purple_reset_tick(dialog):
    bar=editor.ContinuityBar(); bar.resize(120,24)
    bar.profile={"first":0,"stop":6,"enabled":True,"runs":[(0,2),(3,5)],"cuts":[],"history_breaks":[3]}
    bar.frame=0; bar.show()
    from PySide6.QtWidgets import QApplication
    QApplication.instance().processEvents()
    rendered=bar.grab().toImage()
    assert rendered.pixelColor(60,5).name()=="#be78f5"
    bar.close(); bar.deleteLater()
