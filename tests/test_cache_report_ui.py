"""Cache preflight UI uses generated file identities and no media/GPU work."""
from pathlib import Path
import pytest
gui=pytest.importorskip("kukkiri.gui")


@pytest.fixture
def window(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtCore import QCoreApplication,QEvent,QSettings
    from PySide6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    settings=QSettings(str(tmp_path/"settings.ini"),QSettings.Format.IniFormat)
    settings.setValue("language","en")
    monkeypatch.setattr(gui,"QSettings",lambda *args:settings)
    monkeypatch.setattr(gui,"_nvidia_gpus",lambda:[])
    monkeypatch.setattr(gui.MainWindow,"_check_update",lambda self:None)
    w=gui.MainWindow()
    yield w
    w.proc=None; w.close(); app.processEvents(); w.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


def add_job(window,tmp_path,number=0,reviewed=True):
    source=tmp_path/f"generated-identity-{number}.mp4"
    source.write_bytes(b"generated metadata only; never decoded")
    window.add_files([str(source)])
    job=window.jobs[-1]
    if reviewed:
        job.mask_project=tmp_path/f"generated-{number}.kukkiri-masks.json"
        job.mask_project.write_text("generated placeholder; load mocked",encoding="utf-8")
    return job


def report(**updates):
    result={"estimated":True,"estimated_reusable_jobs":3,"estimated_new_jobs":2,"unknown_jobs":1,
            "estimated_reusable_frames":40,"estimated_new_frames":20,"unknown_frames":10,
            "passthrough_frames":30,"partial_reuse_frames":5,"processing_frames_total":100,
            "blend_frames_total":100,"has_history":True,"cache_enabled":True,
            "note":"Rendering validates exact input pixels and dependencies."}
    result.update(updates)
    return result


def test_report_button_requires_idle_single_reviewed_flat_job(window,tmp_path):
    assert not window.cache_report_btn.isEnabled()
    first=add_job(window,tmp_path,0,reviewed=False)
    window.table.selectRow(0)
    assert not window.cache_report_btn.isEnabled()
    first.mask_project=tmp_path/"generated-mask.json"; first.mask_project.write_text("generated")
    window._update_requeue()
    assert window.cache_report_btn.isEnabled()
    window.proc=object(); window._update_requeue()
    assert not window.cache_report_btn.isEnabled()
    window.proc=None; window._update_requeue()
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    assert not window.cache_report_btn.isEnabled()
    window.full_frame.setChecked(False)
    window.vr.setCurrentIndex(window.vr.findData("sbs"))
    assert not window.cache_report_btn.isEnabled()
    window.vr.setCurrentIndex(window.vr.findData(""))
    assert window.cache_report_btn.isEnabled()
    add_job(window,tmp_path,1)
    window.table.setSelectionMode(gui.QAbstractItemView.SelectionMode.MultiSelection)
    window.table.clearSelection()
    window.table.selectRow(0); window.table.selectRow(1)
    assert not window.cache_report_btn.isEnabled()


def test_report_loads_and_analyzes_inside_worker_with_frozen_settings(window,tmp_path,monkeypatch):
    import cv2,torch
    from kukkiri import cache_preflight,mask_review,project_io
    job=add_job(window,tmp_path)
    window.table.selectRow(0); window.set_section(0,"00:02.5","00:03")
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.compile_ltx.setChecked(True); window.max_1080p.setChecked(True); window.keep_fps.setChecked(True)
    window.mask_padding.setValue(12); window.temporal_smoothing.setValue(40); window.render_cache_gb.setValue(2.5)
    state={"inside":False}; calls=[]; messages=[]; project={"generated":True}
    def load(path,source):
        assert state["inside"] and path==job.mask_project and source==job.src
        return project
    def analyze(loaded,source,weights,cfg,**kwargs):
        assert state["inside"] and loaded is project and source==job.src
        assert weights==Path(window.weights.text())
        assert cfg.ltx and cfg.ltx_compile and cfg.max_pixels==1920*1088 and cfg.max_fps==0.
        assert cfg.mask_padding==12 and cfg.temporal_smoothing==.4
        assert cfg.render_cache and cfg.render_cache_gb==2.5
        assert kwargs=={"start_s":2.5,"duration_s":3.}
        calls.append(True)
        return report()
    def worker(parent,operation,message):
        assert parent is window and message=="Checking cache reuse…"
        state["inside"]=True
        try: return operation()
        finally: state["inside"]=False
    def forbidden(*a,**kw): pytest.fail("Preflight must not decode media or query CUDA")
    monkeypatch.setattr(cv2,"VideoCapture",forbidden)
    monkeypatch.setattr(torch.cuda,"is_available",forbidden)
    monkeypatch.setattr(mask_review,"load",load)
    monkeypatch.setattr(cache_preflight,"analyze",analyze)
    monkeypatch.setattr(project_io,"run_project_io",worker)
    monkeypatch.setattr(gui.QMessageBox,"information",lambda parent,title,text:messages.append((title,text)))
    window._check_cache_reuse()
    assert calls==[True] and messages[0][0]=="Estimated cache reuse"
    text=messages[0][1]
    assert "reusable: 3; new: 2; unknown: 1" in text
    assert "fully reusable: 40; new work: 20; unknown: 10; passthrough: 30" in text
    assert "Partially reusable frames: 5" in text and "video encoding still run" in text
    assert job.status=="Waiting"


def test_no_history_and_disabled_cache_are_explained(window):
    unknown=gui._cache_report_text(report(has_history=False,partial_reuse_frames=0))
    assert "No matching render history" in unknown and "Partially reusable" not in unknown
    disabled=gui._cache_report_text(report(cache_enabled=False,has_history=False))
    assert "Caching is disabled" in disabled and "No matching render history" not in disabled
    empty=gui._cache_report_text(report(has_history=False,available_cache_entries=0,cache_folder='generated-cache'))
    assert 'No reusable AI clips were found' in empty and 'Cache folder: generated-cache' in empty
    assert 'Reuse is unknown' not in empty


def test_report_failure_keeps_queue_and_mask_project(window,tmp_path,monkeypatch):
    from kukkiri import mask_review,project_io
    job=add_job(window,tmp_path); window.table.selectRow(0)
    previous=job.mask_project.read_bytes(); warnings=[]
    def load(*args): raise ValueError("generated invalid mask project")
    monkeypatch.setattr(mask_review,"load",load)
    monkeypatch.setattr(project_io,"run_project_io",lambda parent,operation,message:operation())
    monkeypatch.setattr(gui.QMessageBox,"warning",lambda parent,title,text:warnings.append(text))
    window._check_cache_reuse()
    assert warnings==["generated invalid mask project"] and job.status=="Waiting"
    assert job.mask_project.read_bytes()==previous
