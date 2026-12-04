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


def test_small_object_boost_is_persisted_and_shared_by_preview_and_export(window,tmp_path,monkeypatch):
    assert window.small_object_boost.isChecked()
    assert '--small-object-boost' in window._review_render_options()
    args=start_worker(window,tmp_path,monkeypatch)
    assert '--small-object-boost' in args
    window.small_object_boost.setChecked(False)
    assert window.settings.value('small_object_boost')=='false'
    assert '--small-object-boost' not in window._review_render_options()


def test_alternate_detector_persists_and_reaches_automatic_restore_worker(window,tmp_path,monkeypatch):
    window.detector_controls.backend.setCurrentIndex(window.detector_controls.backend.findData("lada-v4-fast"))
    assert window.settings.value("detector_backend")=="lada-v4-fast"
    args=start_worker(window,tmp_path,monkeypatch)
    assert args[args.index("--detector")+1]=="lada-v4-fast"


def test_active_mask_variant_is_remembered_when_readding_source_and_cut_is_kept(window,tmp_path):
    source=tmp_path/"generated-variant-source.mp4"; source.write_bytes(b"generated metadata only")
    baseline=source.with_suffix(".kukkiri-masks.json"); baseline.write_text("original")
    variant=source.with_name(source.stem+".lada-v4-fast.kukkiri-masks.json"); variant.write_text("variant")
    window.add_files([str(source)])
    job=window.jobs[0]; job.mask_project=variant
    window.set_section(0,"12","3")
    window._remember_mask_project(job)
    window.add_files([str(source)])
    assert window.jobs[-1].mask_project==variant
    assert (window.jobs[-1].start,window.jobs[-1].duration)==("12","3")
    assert baseline.read_text()=="original"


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


def test_review_render_inherits_export_controls_and_uses_a_single_gpu(window):
    window.temporal_smoothing.setValue(65)
    window.keep_fps.setChecked(True)
    window.max_1080p.setChecked(True)
    window.render_cache_gb.setValue(4.)
    args=window._review_render_options()
    assert args[args.index('--temporal-smoothing')+1]=='0.65'
    assert args[args.index('--render-cache-gb')+1]=='4.0'
    assert '--weights' in args and '--model' in args
    assert '--keep-fps' in args and '--max-1080p' in args
    assert '--gpus' not in args


def test_temporal_smoothing_remains_available_in_whole_picture_mode(window, tmp_path, monkeypatch):
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    window.temporal_smoothing.setValue(40)
    assert window.temporal_smoothing.isEnabled()
    args=start_worker(window,tmp_path,monkeypatch)
    assert args[args.index("--temporal-smoothing")+1] == "0.4"


def test_queue_again_keeps_cut_masks_old_output_and_uses_updated_settings(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QProcess
    source=tmp_path/"generated-source.mp4"
    source.write_bytes(b"generated source metadata only; no decoder is used")
    masks=tmp_path/"generated-reviewed.json"
    masks.write_bytes(b"generated mask placeholder; workers are mocked")
    window.add_files([str(source)])
    window.set_section(0,"00:12.5","00:05")
    job=window.jobs[0]
    job.mask_project=masks
    window.temporal_smoothing.setValue(40)
    window.table.selectRow(0)
    starts=[]
    monkeypatch.setattr(gui.QProcess,"start",lambda self,program,args: starts.append(args))
    monkeypatch.setattr(gui,"missing",lambda *a: False)
    window._start_queue()
    previous=job.output
    previous.write_bytes(b"generated output from the 40 percent run")
    window._finished(0,QProcess.ExitStatus.NormalExit)
    assert job.status == "Done" and window.requeue_btn.isEnabled()
    assert starts[0][starts[0].index("--temporal-smoothing")+1] == "0.4"
    window.temporal_smoothing.setValue(60)
    window.requeue_btn.click()
    assert window.jobs[0] is job and job.status == "Waiting"
    assert (job.start,job.duration,job.mask_project) == ("00:12.5","00:05",masks)
    assert window.table.cellWidget(0,gui._TRIM).isEnabled()
    assert window.table.cellWidget(0,gui._PROGRESS).value() == 0
    assert window.table.item(0,gui._ETA).text() == window.table.item(0,gui._SPEED).text() == ""
    assert not window.requeue_btn.isEnabled()
    window._start_queue()
    args=starts[1]
    for flag,value in (("--temporal-smoothing","0.6"),("--start","00:12.5"),("--duration","00:05"),("--mask-project",str(masks))):
        assert args[args.index(flag)+1] == value
    assert job.output != previous and "(2)" in job.output.name
    assert previous.read_bytes() == b"generated output from the 40 percent run"
    assert masks.read_bytes() == b"generated mask placeholder; workers are mocked"


def test_queue_again_only_resets_selected_finished_rows(window, tmp_path):
    for i in range(3):
        path=tmp_path/f"generated-{i}.mp4"
        path.write_bytes(b"generated metadata only")
        window.add_files([str(path)])
        window.set_section(i,str(i+1),"3")
        window._set(i,"Done",100,"","")
    window.table.setSelectionMode(gui.QAbstractItemView.SelectionMode.MultiSelection)
    window.table.selectRow(0)
    window.table.selectRow(2)
    window.requeue_btn.click()
    assert [j.status for j in window.jobs] == ["Waiting","Done","Waiting"]
    assert [(j.start,j.duration) for j in window.jobs] == [("1","3"),("2","3"),("3","3")]
    assert window.table.cellWidget(1,gui._PROGRESS).value() == 1000


def test_queue_again_is_unavailable_for_active_work_and_non_finished_selection(window, tmp_path):
    source=tmp_path/"generated-source.mp4"
    source.write_bytes(b"generated metadata only")
    window.add_files([str(source)])
    assert not window.requeue_btn.isEnabled()
    window.table.selectRow(0)
    assert not window.requeue_btn.isEnabled()
    window._set(0,"Done",100,"","")
    assert window.requeue_btn.isEnabled()
    window.proc=object()  # Simulate a different active worker; never start/kill a process.
    window._update_requeue()
    assert not window.requeue_btn.isEnabled()
    window._requeue_selected()
    assert window.jobs[0].status == "Done"
    window.proc=None
    window._update_requeue()
    window.language.setCurrentIndex(window.language.findData("zh_CN"))
    assert window.requeue_btn.text() == "重新排队"


def test_queue_again_skips_all_existing_output_names(window, tmp_path, monkeypatch):
    source=tmp_path/"generated-source.mp4"
    source.write_bytes(b"generated metadata only")
    window.add_files([str(source)])
    job=window.jobs[0]
    name=gui._output_name(job,window.model.currentData())
    previous=tmp_path/name
    second=tmp_path/name.replace(".mp4"," (2).mp4")
    for path in (previous,second):
        path.write_bytes(b"generated completed output")
    job.output=second
    window._set(0,"Done",100,"","")
    window.table.selectRow(0)
    window.requeue_btn.click()
    monkeypatch.setattr(gui.QProcess,"start",lambda *a: None)
    window._next()
    assert job.output.name == name.replace(".mp4"," (3).mp4")
    assert previous.read_bytes() == second.read_bytes() == b"generated completed output"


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
    window.temporal_smoothing.setValue(90)
    window._review_masks()
    assert calls[0]["start_s"] == 62.5 and calls[0]["duration_s"] == 5.
    assert calls[0]["threshold"] == .12
    assert calls[0]["temporal_smoothing"] == .9


def test_cut_range_survives_remove_readd_and_new_window(window,tmp_path):
    source=tmp_path/"generated-saved-section.mp4"
    source.write_bytes(b"generated metadata only")
    window.add_files([str(source)])
    window.set_section(0,"01:02.5","00:05")
    window.table.selectRow(0)
    window._remove_selected()
    window.add_files([str(source)])
    assert (window.jobs[0].start,window.jobs[0].duration)==("01:02.5","00:05")
    reopened=gui.MainWindow()
    try:
        reopened.add_files([str(source)])
        assert (reopened.jobs[0].start,reopened.jobs[0].duration)==("01:02.5","00:05")
        assert reopened.table.item(0,gui._SECTION).text()==window.table.item(0,gui._SECTION).text()
    finally:
        reopened.close()
        reopened.deleteLater()


def test_clear_cut_resets_finished_row_and_persisted_default_keeps_masks_and_output(window,tmp_path,monkeypatch):
    source=tmp_path/"generated-source.mp4"
    source.write_bytes(b"generated metadata only")
    window.add_files([str(source)])
    window.set_section(0,"12","5")
    job=window.jobs[0]
    job.mask_project=tmp_path/"generated-masks.json"
    output=tmp_path/"generated-previous-output.mp4"
    output.write_bytes(b"generated previous output")
    job.output=output
    window._set(0,"Done",100,"","")
    window.table.selectRow(0)
    assert window.clear_cut_btn.isEnabled()
    window.clear_cut_btn.click()
    assert (job.start,job.duration,job.status)==("","","Waiting")
    assert job.mask_project==tmp_path/"generated-masks.json"
    assert job.output==output and output.read_bytes()==b"generated previous output"
    assert window._load_section(source)==("","")
    assert not window.clear_cut_btn.isEnabled()
    starts=[]
    monkeypatch.setattr(gui.QProcess,"start",lambda self,program,args: starts.append(args))
    window._next()
    assert "--start" not in starts[0] and "--duration" not in starts[0]


def test_saved_cut_is_per_video_and_ignored_if_source_changes(window,tmp_path):
    a,b=tmp_path/"generated-a.mp4",tmp_path/"generated-b.mp4"
    a.write_bytes(b"generated A")
    b.write_bytes(b"generated B")
    window.add_files([str(a),str(b)])
    window.set_section(0,"2","3")
    assert window._load_section(a)==("2","3")
    assert window._load_section(b)==("","")
    a.write_bytes(b"generated replacement with different identity")
    assert window._load_section(a)==("","")


def test_clear_cut_respects_multiselection_and_active_worker(window,tmp_path):
    for i in range(3):
        source=tmp_path/f"generated-{i}.mp4"
        source.write_bytes(b"generated metadata only")
        window.add_files([str(source)])
        window.set_section(i,str(i+1),"5")
    window.table.setSelectionMode(gui.QAbstractItemView.SelectionMode.MultiSelection)
    window.table.selectRow(0)
    window.table.selectRow(2)
    window.proc=object()
    window._update_requeue()
    assert not window.clear_cut_btn.isEnabled()
    window._clear_selected_cuts()
    assert all(j.duration=="5" for j in window.jobs)
    window.proc=None
    window._update_requeue()
    window.clear_cut_btn.click()
    assert [(j.start,j.duration) for j in window.jobs]==[("",""),("2","5"),("","")]
    assert window._load_section(window.jobs[1].src)==("2","5")


@pytest.mark.parametrize("start,duration",[("nan","5"),("0","0"),("-1","5"),("0","inf"),("bad","5")])
def test_invalid_saved_cut_is_ignored(window,tmp_path,start,duration):
    import json
    source=tmp_path/"generated-invalid-cut.mp4"
    source.write_bytes(b"generated metadata only")
    stat=source.stat()
    window.settings.setValue(gui._section_key(source),json.dumps({"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,"start":start,"duration":duration}))
    window.add_files([str(source)])
    assert (window.jobs[0].start,window.jobs[0].duration)==("","")
