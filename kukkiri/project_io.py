"""Keep mask-project disk work and validation off Qt's GUI thread."""
import time
from PySide6.QtCore import QThread,Qt,Signal,Slot
from PySide6.QtWidgets import QLabel,QProgressDialog
from kukkiri.i18n import tr


class ProjectIOWorker(QThread):
    stage=Signal(str,int,int,float)

    def __init__(self,operation,parent=None,*,stages=False):
        super().__init__(parent)
        self.operation,self.stages=operation,stages
        self.result=self.error=None

    def run(self):
        started=time.perf_counter()
        def report(text,done=-1,total=-1):
            self.stage.emit(text,done,total,time.perf_counter()-started)
        try: self.result=self.operation(report) if self.stages else self.operation()
        except Exception as error: self.error=error


class _BusyProgress(QProgressDialog):
    """A modal progress that cannot be dismissed; with stages, a short log of
    what has been done so far, each line with its start time."""
    LINES=8

    def __init__(self,*args):
        super().__init__(*args)
        self.title=self.labelText(); self.lines=[]

    def reject(self):
        pass  # Do not leave a worker accessing the editor after it closes.

    def closeEvent(self,event):
        event.ignore()

    @Slot(str,int,int,float)
    def add_stage(self,text,done,total,elapsed):
        line=f"{elapsed:5.1f} s   {text}"
        if total>0:
            line+=f"  {done:,} / {total:,}"
        if self.lines and self.lines[-1][0]==text:
            self.lines[-1]=(text,f"{self.lines[-1][1].split('   ',1)[0]}   {line.split('   ',1)[1]}")
        else:
            self.lines.append((text,line))
        if total>0: self.setRange(0,total); self.setValue(done)
        else: self.setRange(0,0)
        self.setLabelText('\n'.join([self.title,'',*(entry for _key,entry in self.lines[-self.LINES:])]))


def run_project_io(parent,operation,message,*,stages=False):
    """Return the operation's value while Qt continues repainting/handling timers.

    The modal progress protects the project's mutable state during the operation.
    Writes keep mask_review.save's validation, backup and atomic-replace behavior.
    With ``stages`` the operation receives ``report(text, done=-1, total=-1)``;
    each new text is a log line and a counted stage drives the bar.
    """
    progress=_BusyProgress(tr(message),"",0,0,parent)
    progress.setWindowTitle(tr("Review and edit masks"))
    progress.setCancelButton(None)
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setAutoClose(False); progress.setAutoReset(False)
    if stages:
        label=QLabel(progress.labelText()); label.setTextFormat(Qt.TextFormat.PlainText)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        progress.setLabel(label)
        progress.setMinimumWidth(progress.fontMetrics().horizontalAdvance('x')*70)
    worker=ProjectIOWorker(operation,stages=stages)
    worker.stage.connect(progress.add_stage)
    worker.finished.connect(progress.accept)
    worker.start()
    try:
        progress.exec()
        worker.wait()
        if worker.error is not None: raise worker.error
        return worker.result
    finally:
        progress.hide(); progress.deleteLater(); worker.deleteLater()
