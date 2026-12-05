"""The main window keeps its queue, cuts, masks and settings in the open project."""
import json
import os
from pathlib import Path

import pytest

gui = pytest.importorskip("kukkiri.gui")
from kukkiri import project as kp


@pytest.fixture
def make_window(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: settings)
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(gui.MainWindow, "_check_update", lambda self: None)
    monkeypatch.delenv(kp.ENV, raising=False)
    windows = []

    def make(project):
        w = gui.MainWindow(project)
        windows.append(w)
        return w

    yield make
    for w in windows:
        w.proc = None
        w.close()
        w.deleteLater()
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    kp.activate(None)


@pytest.fixture
def videos(tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    paths = []
    for name in ("generated-a.mp4", "generated-b.mp4"):
        path = folder / name
        path.write_bytes(b"generated metadata only")
        paths.append(path)
    return paths


def test_queue_cuts_and_order_come_back_with_the_project(make_window, tmp_path, videos):
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    w = make_window(proj)
    assert w.project_btn.text() == "Demo"
    w.add_files([str(p) for p in videos])
    w.add_files([str(videos[0])])
    assert len(w.jobs) == 2
    w.set_section(1, "0:10", "5")
    w.table.selectRow(1)
    w._move_selected(-1)
    again = make_window(kp.Project.open(proj.root))
    assert [j.src.name for j in again.jobs] == ["generated-b.mp4", "generated-a.mp4"]
    assert (again.jobs[0].start, again.jobs[0].duration) == ("0:10", "5")
    assert sorted(os.listdir(videos[0].parent)) == ["generated-a.mp4", "generated-b.mp4"]


def test_removed_video_keeps_its_cut_when_added_again(make_window, tmp_path, videos):
    w = make_window(kp.Project.create(tmp_path / "Demo.kukkiri"))
    w.add_files([str(videos[0])])
    w.set_section(0, "1:00", "")
    w.table.selectRow(0)
    w._remove_selected()
    assert not w.project.videos
    w.add_files([str(videos[0])])
    assert w.jobs[0].start == "1:00"


def test_export_settings_belong_to_each_project(make_window, tmp_path, videos):
    a = make_window(kp.Project.create(tmp_path / "A.kukkiri"))
    a.codec.setCurrentIndex(a.codec.findData("hevc"))
    assert kp.Project.open(tmp_path / "A.kukkiri").setting("codec") == "hevc"
    a.theme.setCurrentIndex(a.theme.findData("light"))
    assert "theme" not in kp.Project.open(tmp_path / "A.kukkiri").data["settings"]
    b = make_window(kp.Project.create(tmp_path / "B.kukkiri"))
    assert b.codec.currentData() == "hevc"  # new projects start from the latest choices
    b.codec.setCurrentIndex(b.codec.findData("h264"))
    reopened = make_window(kp.Project.open(tmp_path / "A.kukkiri"))
    assert reopened.codec.currentData() == "hevc"


def test_restore_writes_into_the_project_with_the_videos_own_detection(make_window, tmp_path, videos, monkeypatch):
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    w = make_window(proj)
    w.add_files([str(videos[0])])
    w.gap.setValue(8)
    proj.set_video_settings(proj.find(videos[0]), {"sensitivity": "high", "mask_padding": 12})
    w._next()
    args = starts[0]
    assert Path(args[args.index("-o") + 1]).parent == proj.root / "output"
    assert args[args.index("--sensitivity") + 1] == "high"
    assert args[args.index("--mask-padding") + 1] == "12"
    assert args[args.index("--gap") + 1] == "8"
    assert os.environ[kp.ENV] == str(proj.root)


def test_finished_video_stays_done_until_its_masks_change(make_window, tmp_path, videos, monkeypatch):
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: None)
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    w = make_window(proj)
    w.add_files([str(videos[0])])
    entry = proj.find(videos[0])
    masks = proj.folder("masks", entry["id"]) / "generated-a.kukkiri-masks.json"
    masks.parent.mkdir(parents=True)
    masks.write_text("{}")
    w.jobs[0].mask_project = masks
    w._next()
    w.jobs[0].output.parent.mkdir(parents=True, exist_ok=True)
    w.jobs[0].output.write_bytes(b"generated output")
    w._done = True
    w._finished(0, None)
    assert w.jobs[0].status == "Done"
    w.proc = None
    again = make_window(kp.Project.open(proj.root))
    assert again.jobs[0].status == "Done" and again.jobs[0].output == w.jobs[0].output
    masks.write_text('{"changed": true}')
    os.utime(masks, ns=(1, 1))
    third = make_window(kp.Project.open(proj.root))
    assert third.jobs[0].status == "Waiting"
    assert third.table.item(0, gui._STATUS).text() == gui.tr("Waiting · masks changed")


def test_missing_video_can_be_located(make_window, tmp_path, videos, monkeypatch):
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    w = make_window(proj)
    w.add_files([str(videos[0])])
    vid = proj.find(videos[0])["id"]
    moved = tmp_path / "moved.mp4"
    videos[0].rename(moved)
    again = make_window(kp.Project.open(proj.root))
    assert again.jobs[0].status == "Missing"
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *a, **k: (str(moved), ""))
    again._relink(0)
    assert again.jobs[0].status == "Waiting" and again.jobs[0].src == moved
    assert kp.Project.open(proj.root).entry(vid)["path"] == str(moved)


def test_old_sibling_files_move_into_the_project(make_window, tmp_path, videos, monkeypatch):
    old = videos[0].with_name("generated-a.kukkiri-masks.json")
    old.write_text("{}")
    proj = kp.Project.create(tmp_path / "Demo.kukkiri")
    w = make_window(proj)
    w.add_files([str(videos[0])])
    assert w.jobs[0].mask_project is None
    monkeypatch.setattr(gui.QMessageBox, "question", lambda *a, **k: gui.QMessageBox.StandardButton.Yes)
    w._import_legacy()
    assert not old.exists()
    assert w.jobs[0].mask_project == proj.folder("masks", proj.find(videos[0])["id"]) / old.name
    assert json.loads((proj.root / kp.FILE).read_text(encoding="utf-8"))["videos"][0]["masks"]


def test_startup_opens_the_most_recent_project(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from kukkiri import gui_project

    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui_project, "default_root", lambda: tmp_path / "Default.kukkiri")
    first = gui_project.startup_project(settings)
    assert first.root == tmp_path / "Default.kukkiri" and (first.root / kp.FILE).is_file()
    other = kp.Project.create(tmp_path / "Other.kukkiri")
    gui_project.remember(settings, first)
    gui_project.remember(settings, other)
    assert gui_project.recent(settings) == [other.root, first.root]
    assert gui_project.startup_project(settings).root == other.root
