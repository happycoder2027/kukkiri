"""Recovery control tests use generated identities and mocked workers only."""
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


def worker_args(window,tmp_path,monkeypatch,reviewed=True):
    source=tmp_path/"generated-checkpoint-identity.mp4"
    source.write_bytes(b"generated metadata only; no decoding")
    window.add_files([str(source)])
    if reviewed:
        window.jobs[0].mask_project=tmp_path/"generated-reviewed-mask.json"
        window.jobs[0].mask_project.write_text("generated placeholder; worker mocked")
    calls=[]
    monkeypatch.setattr(gui.QProcess,"start",lambda self,program,args:calls.append(args))
    window._next()
    return calls[0]


def test_checkpoints_default_on_and_available_without_selection(window,tmp_path,monkeypatch):
    assert window.checkpoint.isChecked() and window.checkpoint_seconds.value()==120
    assert window.checkpoint.isEnabled() and window.checkpoint_seconds.isEnabled()
    assert window.checkpoint_seconds.minimum()==10 and window.checkpoint_seconds.maximum()==3600
    args=worker_args(window,tmp_path,monkeypatch)
    assert "--no-checkpoints" not in args and "--checkpoint-seconds" not in args
    assert not window.checkpoint.isEnabled() and not window.checkpoint_seconds.isEnabled()


def test_checkpoint_preferences_persist_and_reach_reviewed_worker(window,tmp_path,monkeypatch):
    window.checkpoint_seconds.setValue(30)
    window.checkpoint.setChecked(False)
    assert window.settings.value("checkpoint")=="false"
    assert int(window.settings.value("checkpoint_seconds"))==30
    assert window.checkpoint.isEnabled() and not window.checkpoint_seconds.isEnabled()
    args=worker_args(window,tmp_path,monkeypatch)
    assert "--no-checkpoints" in args and args[args.index("--checkpoint-seconds")+1]=="30"


def test_checkpoint_controls_disable_for_cache_off_full_frame_vr_and_active_worker(window):
    window.render_cache.setChecked(False)
    assert not window.checkpoint.isEnabled() and not window.checkpoint_seconds.isEnabled()
    window.render_cache.setChecked(True)
    window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
    window.full_frame.setChecked(True)
    assert not window.checkpoint.isEnabled()
    window.full_frame.setChecked(False)
    window.vr.setCurrentIndex(window.vr.findData("sbs"))
    assert not window.checkpoint.isEnabled()
    window.vr.setCurrentIndex(window.vr.findData(""))
    window.proc=object(); window._update_requeue()
    assert not window.checkpoint.isEnabled() and not window.checkpoint_seconds.isEnabled()
    window.proc=None; window._update_requeue()
    assert window.checkpoint.isEnabled() and window.checkpoint_seconds.isEnabled()


@pytest.mark.parametrize("mode",["automatic","cache-off","full-frame","vr"])
def test_checkpoint_flags_are_not_sent_for_unsupported_jobs(window,tmp_path,monkeypatch,mode):
    window.checkpoint.setChecked(False); window.checkpoint_seconds.setValue(30)
    if mode=="cache-off": window.render_cache.setChecked(False)
    if mode=="full-frame":
        window.model.setCurrentIndex(window.model.findData("kiyo-ltx-v1"))
        window.full_frame.setChecked(True)
    if mode=="vr": window.vr.setCurrentIndex(window.vr.findData("sbs"))
    args=worker_args(window,tmp_path,monkeypatch,reviewed=mode!="automatic")
    assert "--no-checkpoints" not in args and "--checkpoint-seconds" not in args


def test_checkpoint_tooltip_explains_matching_resume_and_cache_clear_protection(window):
    text=window.checkpoint.toolTip()
    assert "matching source, masks and settings" in text
    assert "survive Clear render cache" in text and "staged LTX" in text
