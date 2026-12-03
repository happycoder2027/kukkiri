import os

import pytest

gui = pytest.importorskip("kukkiri.gui")


@pytest.fixture
def window(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: settings)
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(gui.MainWindow, "_check_update", lambda self: None)
    w = gui.MainWindow()
    yield w
    w.proc = None  # Worker starts are mocked; there is no running restore to stop.
    w.close()
    app.processEvents()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_gui_persists_coverage_and_passes_flags_to_worker(window, tmp_path, monkeypatch):
    w = window
    assert (w.gap.value(), w.min_track_length.value(), w.mask_padding.value()) == (6, 2, 0)
    w.gap.setValue(18)
    w.min_track_length.setValue(1)
    w.mask_padding.setValue(24)
    assert [int(w.settings.value(key)) for key in ("gap", "min_track_length", "mask_padding")] == [18, 1, 24]
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    src = tmp_path / "input.mp4"
    src.write_bytes(b"")
    w.add_files([str(src)])
    w._next()
    args = starts[0]
    for flag, value in (("--gap", "18"), ("--min-track-length", "1"), ("--mask-padding", "24")):
        assert args[args.index(flag) + 1] == value


def test_default_coverage_keeps_worker_defaults(window, tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    src = tmp_path / "input.mp4"
    src.write_bytes(b"")
    window.add_files([str(src)])
    window._next()
    assert not {"--gap", "--min-track-length", "--mask-padding"}.intersection(starts[0])


def test_temporal_smoothing_persists_and_reaches_restore_worker(window, tmp_path, monkeypatch):
    assert window.temporal_smoothing.value() == 0
    window.temporal_smoothing.setValue(60)
    assert int(window.settings.value("temporal_smoothing")) == 60
    args = start_worker(window,tmp_path,monkeypatch)
    assert args[args.index("--temporal-smoothing")+1] == "0.6"


def test_temporal_smoothing_remains_available_in_whole_picture_mode(window, tmp_path, monkeypatch):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    window.temporal_smoothing.setValue(40)
    assert window.temporal_smoothing.isEnabled()
    args=start_worker(window,tmp_path,monkeypatch)
    assert args[args.index("--temporal-smoothing")+1] == "0.4"


def test_custom_confidence_persists_and_overrides_preset_in_worker(window, tmp_path, monkeypatch):
    window.sensitivity.setCurrentIndex(window.sensitivity.findData("high"))
    assert not window.confidence.isEnabled()
    window.custom_confidence.setChecked(True)
    window.confidence.setValue(.125)
    assert not window.sensitivity.isEnabled() and window.confidence.isEnabled()
    assert window.settings.value("custom_confidence") == "true"
    assert float(window.settings.value("confidence")) == .125
    args = start_worker(window, tmp_path, monkeypatch)
    assert args[args.index("--threshold") + 1] == "0.125"
    assert "--sensitivity" not in args


def test_whole_picture_disables_custom_confidence_and_unchecking_restores_it(window):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.custom_confidence.setChecked(True)
    window.full_frame.setChecked(True)
    assert not window.custom_confidence.isEnabled() and not window.confidence.isEnabled()
    window.full_frame.setChecked(False)
    assert window.confidence.isEnabled() and not window.sensitivity.isEnabled()
    window.custom_confidence.setChecked(False)
    assert window.sensitivity.isEnabled() and not window.confidence.isEnabled()


def test_readding_source_attaches_saved_masks_after_gui_restart(window, tmp_path, monkeypatch):
    from kukkiri import mask_review as masks
    src = tmp_path / "synthetic.mp4"
    src.write_bytes(b"generated identity only")
    project = masks.new_project(src, 96,64,6.,6)
    masks.add_region(project, 0, [[.2,.2],[.4,.2],[.4,.4],[.2,.4]], 0,5)
    path = src.with_suffix(".kukkiri-masks.json")
    masks.save(project, path)
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    window.add_files([str(src)])
    assert window.jobs[0].mask_project == path
    window._next()
    assert starts[0][starts[0].index("--mask-project") + 1] == str(path)


def start_worker(window, tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    src = tmp_path / "input.mp4"
    src.write_bytes(b"")
    window.add_files([str(src)])
    window._next()
    return starts[0]


def test_whole_picture_reaches_worker_and_disables_ignored_options(window, tmp_path, monkeypatch):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.gap.setValue(12)
    window.skip_check.setChecked(True)
    window.full_frame.setChecked(True)
    assert all(not control.isEnabled() for control in (window.sensitivity, window.gap, window.min_track_length,
                                                       window.mask_padding, window.compile_ltx, window.skip_check))
    args = start_worker(window, tmp_path, monkeypatch)
    assert "--full-frame" in args
    assert not {"--gap", "--skip-check", "--no-ltx-compile"}.intersection(args)
    assert window.settings.value("full_frame") == "true"


def test_whole_picture_clears_checked_options_instead_of_locking_them_checked(window):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.skip_check.setChecked(True)
    window.compile_ltx.setChecked(True)
    window.full_frame.setChecked(True)
    assert not window.skip_check.isChecked() and not window.compile_ltx.isChecked()
    assert window.settings.value("skip_check") == "false"
    assert window.settings.value("compile_ltx") == "false"
    window.full_frame.setChecked(False)
    assert window.skip_check.isEnabled() and window.compile_ltx.isEnabled()
    window.skip_check.click()
    window.compile_ltx.click()
    assert window.skip_check.isChecked() and window.compile_ltx.isChecked()
    window.skip_check.click()
    window.compile_ltx.click()
    assert not window.skip_check.isChecked() and not window.compile_ltx.isChecked()


@pytest.mark.parametrize("compile_ltx,flag", [(False, True), (True, False)])
def test_gui_controls_ltx_preparation(window, tmp_path, monkeypatch, compile_ltx, flag):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.compile_ltx.setChecked(compile_ltx)
    args = start_worker(window, tmp_path, monkeypatch)
    assert ("--no-ltx-compile" in args) == flag


def test_whole_picture_cannot_be_sent_with_vr_or_kiyo_v4(window):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    window.vr.setCurrentIndex(window.vr.findData("sbs"))
    assert not window.full_frame.isChecked() and not window.full_frame.isEnabled()
    assert window.gap.isEnabled()
    window.vr.setCurrentIndex(0)
    assert window.full_frame.isEnabled()
    window.full_frame.setChecked(True)
    window.model.setCurrentIndex(window.model.findData("kiyo-v4"))
    assert not window.full_frame.isChecked() and not window.full_frame.isEnabled()


def test_preparation_details_are_shown_in_gui_status(window, tmp_path, monkeypatch):
    start_worker(window, tmp_path, monkeypatch)
    detail = "Loading LTX weights for whole-picture restoration"
    monkeypatch.setattr(gui.QProcess, "readAllStandardOutput", lambda self: f"preparing: {detail}\n".encode())
    window._read()
    assert window.jobs[0].status == detail


def test_ltx_details_replace_stale_weight_loading_status(window, tmp_path, monkeypatch):
    start_worker(window, tmp_path, monkeypatch)
    detail = "Encoding whole-picture frames: frames 1-17 of 1802"
    monkeypatch.setattr(gui.QProcess, "readAllStandardOutput", lambda self: f"ltx: {detail}\n".encode())
    window._read()
    assert window.jobs[0].status == detail


def test_chinese_labels_distinguish_skip_check_and_whole_picture(window):
    window.language.setCurrentIndex(window.language.findData("zh_CN"))
    assert "跳过初始" in window.skip_check.text()
    assert "仍使用自动检测" in window.skip_check.text()
    assert "全画面修复" in window.full_frame.text()
    window.language.setCurrentIndex(window.language.findData("en"))


def test_reviewed_project_is_forwarded_to_the_worker(window, tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, program, args: starts.append(args))
    src, project = tmp_path / "input.mp4", tmp_path / "review.json"
    src.write_bytes(b"")
    window.add_files([str(src)])
    window.jobs[0].mask_project = project
    window._next()
    assert starts[0][starts[0].index("--mask-project") + 1] == str(project)


def test_queue_time_period_is_forwarded_to_mask_review(window, tmp_path, monkeypatch):
    from kukkiri import mask_editor
    calls = []
    class Dialog:
        def __init__(self, *a, **kw):
            calls.append(kw)
        def exec(self):
            return gui.QDialog.DialogCode.Rejected
        def deleteLater(self):
            pass
    monkeypatch.setattr(mask_editor, "MaskReviewDialog", Dialog)
    src = tmp_path / "input.mp4"
    src.write_bytes(b"")
    window.add_files([str(src)])
    window.set_section(0, "01:02.5", "00:05")
    window.table.selectRow(0)
    window.custom_confidence.setChecked(True)
    window.confidence.setValue(.12)
    window._review_masks()
    assert calls[0]["start_s"] == 62.5 and calls[0]["duration_s"] == 5.
    assert calls[0]["threshold"] == .12
