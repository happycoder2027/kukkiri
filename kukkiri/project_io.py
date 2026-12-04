"""Keep mask-project disk work and validation off Qt's GUI thread."""
from PySide6.QtCore import QThread,Qt
from PySide6.QtWidgets import QProgressDialog
from kukkiri.i18n import tr


class ProjectIOWorker(QThread):
    def __init__(self,operation,parent=None):
        super().__init__(parent)
        self.operation=operation
        self.result=self.error=None

    def run(self):
        try: self.result=self.operation()
        except Exception as error: self.error=error


class _BusyProgress(QProgressDialog):
    def reject(self):
        pass  # Do not leave a worker accessing the editor after it closes.

    def closeEvent(self,event):
        event.ignore()


def run_project_io(parent,operation,message):
    """Return the operation's value while Qt continues repainting/handling timers.

    The modal progress protects the project's mutable state during the operation.
    Writes keep mask_review.save's validation, backup and atomic-replace behavior.
    """
    progress=_BusyProgress(tr(message),"",0,0,parent)
    progress.setWindowTitle(tr("Review and edit masks"))
    progress.setCancelButton(None)
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setAutoClose(False); progress.setAutoReset(False)
    worker=ProjectIOWorker(operation)
    worker.finished.connect(progress.accept)
    worker.start()
    try:
        progress.exec()
        worker.wait()
        if worker.error is not None: raise worker.error
        return worker.result
    finally:
        progress.hide(); progress.deleteLater(); worker.deleteLater()
