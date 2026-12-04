import threading
import pytest

qt=pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QTimer
from kukkiri.project_io import run_project_io


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    return qt.QApplication.instance() or qt.QApplication([])


def test_project_io_runs_outside_gui_thread_and_keeps_qt_timers_alive(app):
    gate=threading.Event(); gui_thread=threading.get_ident(); ticks=[]
    def release(): ticks.append(True); gate.set()
    QTimer.singleShot(30,release)
    def operation():
        assert threading.get_ident()!=gui_thread
        assert gate.wait(3),"The GUI event loop froze during project I/O"
        return "project loaded"
    assert run_project_io(None,operation,"Loading mask project…")=="project loaded"
    assert ticks


def test_project_io_does_not_close_early_on_escape_and_propagates_errors(app):
    gate=threading.Event()
    def dismiss():
        dialog=app.activeModalWidget()
        assert dialog is not None
        dialog.reject()
        QTimer.singleShot(20,gate.set)
    QTimer.singleShot(10,dismiss)
    def operation():
        assert gate.wait(3)
        raise OSError("generated write failure")
    with pytest.raises(OSError,match="generated write failure"):
        run_project_io(None,operation,"Saving mask project…")
