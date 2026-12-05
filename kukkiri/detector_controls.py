"""Shared detector selection for restoration and mask review."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QLineEdit,QPushButton,QFileDialog,QLabel
from kukkiri.detector_backends import CHOICES
from kukkiri.i18n import tr


class DetectorControls(QWidget):
    changed=Signal()
    def __init__(self,parent=None,*,settings=None,backend=None,weights=None):
        super().__init__(parent)
        self.settings=settings
        self.backend=QComboBox()
        for value,label in CHOICES.items(): self.backend.addItem(tr(label),value)
        saved=backend if backend is not None else settings.value("detector_backend","rfdetr") if settings else "rfdetr"
        self.backend.setCurrentIndex(max(0,self.backend.findData(saved)))
        self.weights=QLineEdit(weights if weights is not None else settings.value("detector_weights","") if settings else "")
        self.weights.setPlaceholderText(tr("Custom mosaic-trained YOLO .pt checkpoint"))
        self.browse=QPushButton(tr("Browse")); self.browse.clicked.connect(self._browse)
        row=QHBoxLayout(); row.setContentsMargins(0,0,0,0); row.addWidget(self.weights,1); row.addWidget(self.browse)
        layout=QVBoxLayout(self); layout.setContentsMargins(0,0,0,0); layout.addWidget(self.backend); layout.addLayout(row)
        self.help=QLabel()
        self.help.setWordWrap(True); layout.addWidget(self.help)
        self.backend.currentIndexChanged.connect(self._changed)
        self.weights.textChanged.connect(self._changed)
        self._sync()
        self.retranslate()

    def retranslate(self):
        for i,(value,label) in enumerate(CHOICES.items()): self.backend.setItemText(i,tr(label))
        self.weights.setPlaceholderText(tr("Custom mosaic-trained YOLO .pt checkpoint"))
        self.browse.setText(tr("Browse"))
        self.help.setText(tr("Detector choice does not change the restoration model. Lada presets download on first use. Redetect and Save to use new detections. A different detector creates a separate mask file."))

    def _sync(self):
        custom=self.backend.currentData()=="yolo-custom"
        self.weights.setEnabled(custom); self.browse.setEnabled(custom)

    def _changed(self):
        self._sync()
        if self.settings:
            self.settings.setValue("detector_backend",self.backend.currentData())
            self.settings.setValue("detector_weights",self.weights.text())
        self.changed.emit()

    def _browse(self):
        path,_=QFileDialog.getOpenFileName(self,tr("Choose mosaic detector checkpoint"),self.weights.text(),"YOLO checkpoints (*.pt)")
        if path: self.weights.setText(path)

    def arguments(self):
        return detector_arguments(self.backend.currentData(),self.weights.text())


def detector_arguments(backend,weights=""):
    if not backend or backend=="rfdetr": return []
    args=["--detector",backend]
    if backend=="yolo-custom": args += ["--detector-weights",str(weights or "").strip()]
    return args
