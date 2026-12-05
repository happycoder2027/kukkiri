from __future__ import annotations

import json
import hashlib
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QLocale, QProcess, QProcessEnvironment, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPalette
from kukkiri.cli import LTX_MIN_VRAM_GB, VIDEO_EXTS, _seconds, collect_videos
from kukkiri.constants import DISCORD_INVITES, HF_REPO, PUBLIC_REPO
from kukkiri.i18n import LANGUAGES, set_language, system_language, tr
from kukkiri.mux import partial_path
from kukkiri.split import BUSY_EXIT, job_dir
from kukkiri.weights import MODELS as ALL_MODELS
from kukkiri.weights import default_dir, download_size, is_ltx, missing, version_of

from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStyle,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

MAC = sys.platform == "darwin"
MODELS = [m for m in ALL_MODELS if not (MAC and is_ltx(version_of(m)))]

_PROGRESS_RE = re.compile(r"^(\w+):\s+([\d.]+)%(?:, ([\d.]+) min left(?: in this pass)?)?(?:, (\d+) fps)?")
_LOG_NOISE_RE = re.compile(
    r"INVALID INDEX|Unable to load package|^nanobind:|^- (leaked|\.\.\. skipped)"
    r"|rf-detr - (Using a different number of positional encodings|Using patch size|Checkpoint has \d+ classes)"
    r"|tensorrt\.plugin module is experimental|Unable to import quantiz|torch\._opaque_base is deprecated"
    r"|register_opaque_type is deprecated|typ='reference' is deprecated|Not enough SMs to use max_autotune"
    r"|^watch it while it restores:"
)
_NOISE_RE = re.compile(r"WARN|Warning|^W\d{4} |\[TRT\] \[W\]|^PyNvVideoCodec:|Unable to import quantiz")


def split_progress(line: str) -> list[str]:
    m = _PROGRESS_RE.match(line)
    rest = line[m.end():].strip() if m else ""
    return [line[:m.end()], rest] if rest else [line]


COLS = ["File", "", "Section", "Status", "Progress", "Speed", "Time left"]
_TRIM, _SECTION, _STATUS, _PROGRESS, _SPEED, _ETA = range(1, 7)


def _cache_size(size):
    if size is None:
        return tr("Unavailable")
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def _cache_usage(usage, label):
    if usage is None:
        return tr("Unavailable")
    return tr(label, size=_cache_size(usage.size), count=usage.count)


THEMES = {
    "light": dict(bg="#f6eedd", card="#fbf6ea", text="#221d1a", muted="#6b6056", rule="#e2d5bc", accent="#d8394f", code="#ede2ca"),
    "dark": dict(bg="#17130f", card="#1d1813", text="#f1e9e2", muted="#a59a91", rule="#2e2721", accent="#f4606f", code="#231d18"),
}
_QSS = """
QWidget {{ background: {bg}; color: {text}; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10pt; }}
QLineEdit, QPlainTextEdit, QTableWidget {{ background: {card}; border: 1px solid {rule}; border-radius: 6px;
    selection-background-color: {accent}; selection-color: #ffffff; }}
QLineEdit {{ padding: 5px 8px; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {muted}; }}
QPlainTextEdit {{ padding: 4px; font-family: Consolas, "SF Mono", Menlo, monospace; font-size: 9pt; }}
QPushButton {{ background: {card}; border: 1px solid {rule}; border-radius: 8px; padding: 6px 16px; font-weight: 600; }}
QPushButton:hover {{ border-color: {muted}; }}
QPushButton:pressed {{ background: {code}; }}
QPushButton:disabled {{ color: {muted}; }}
QPushButton#primary {{ background: {accent}; border-color: {accent}; color: #ffffff; }}
QPushButton#primary:hover {{ border-color: {text}; }}
QPushButton#primary:disabled {{ background: {rule}; border-color: {rule}; color: {muted}; }}
QPushButton:flat {{ background: transparent; border: none; color: {muted}; }}
QPushButton:flat:checked {{ color: {accent}; }}
QTableWidget {{ gridline-color: {rule}; }}
QTableWidget::item {{ padding: 4px; }}
QTableWidget::item:selected {{ background: {code}; color: {text}; }}
QHeaderView::section {{ background: {code}; color: {muted}; border: none; border-bottom: 1px solid {rule};
    border-right: 1px solid {rule}; padding: 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {code}; border: none; }}
QProgressBar {{ background: {code}; border: none; border-radius: 5px; margin: 8px 8px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 5px; }}
QComboBox {{ background: {card}; border: 1px solid {rule}; border-radius: 6px; padding: 4px 8px; }}
QComboBox:focus {{ border-color: {muted}; }}
QComboBox QAbstractItemView {{ background: {card}; selection-background-color: {code}; selection-color: {text}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {muted}; border-radius: 3px; background: {card}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QToolButton {{ background: transparent; border: none; padding: 2px; }}
QToolButton:hover {{ color: {accent}; }}
QToolButton:disabled {{ color: {rule}; }}
QStatusBar {{ color: {muted}; }}
QStatusBar::item {{ border: none; }}
QMessageBox, QDialog {{ background: {bg}; }}
"""


def apply_theme(app: QApplication) -> None:
    from kukkiri.ui_controls import install_wheel_guard
    install_wheel_guard(app)
    dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    t = THEMES["dark" if dark else "light"]
    app.setStyle("Fusion")
    pal = app.palette()
    for role, key in ((QPalette.ColorRole.Window, "bg"), (QPalette.ColorRole.Base, "card"), (QPalette.ColorRole.Text, "text"),
                      (QPalette.ColorRole.WindowText, "text"), (QPalette.ColorRole.Button, "card"),
                      (QPalette.ColorRole.ButtonText, "text"), (QPalette.ColorRole.Highlight, "accent"),
                      (QPalette.ColorRole.PlaceholderText, "muted"), (QPalette.ColorRole.AlternateBase, "code")):
        pal.setColor(role, QColor(t[key]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)
    app.setStyleSheet(_QSS.format(**t))


@dataclass
class Job:
    src: Path
    start: str
    duration: str
    status: str = "Waiting"
    status_args: dict | None = None
    output: Path | None = None
    mask_project: Path | None = None
    read_src: Path | None = None  # repaired working copy of a damaged video


PREPARING = ("Checking video", "Repairing video")


def _clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _section_text(job: Job) -> str:
    if job.duration:
        start = _seconds(job.start or "0")
        return f"{_clock(start)} - {_clock(start + _seconds(job.duration))}"
    return tr("from {start}", start=job.start) if job.start else tr("whole video")


def _section_times(start, duration):
    start,duration=start.strip(),duration.strip()
    for text,is_duration in ((start,False),(duration,True)):
        if text:
            value=_seconds(text)
            if not math.isfinite(value) or value<0 or (is_duration and value<=0):
                raise ValueError("Invalid section time")
    return start,duration


def _section_key(source):
    path=os.path.normcase(str(Path(source).resolve()))
    return "sections/"+hashlib.sha256(path.encode("utf-8")).hexdigest()


class SectionDialog(QDialog):

    def __init__(self, parent, job: Job) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Restore only part of this video"))
        self.setMinimumWidth(380)
        self.start = QLineEdit(job.start)
        self.start.setPlaceholderText(tr("from the beginning (e.g. 37:45)"))
        self.duration = QLineEdit(job.duration)
        self.duration.setPlaceholderText(tr("to the end (e.g. 0:30 for 30 seconds)"))
        form = QFormLayout()
        form.addRow(tr("Start"), self.start)
        form.addRow(tr("Duration"), self.duration)
        self.error = QLabel("")
        buttons = QDialogButtonBox()
        buttons.addButton(tr("OK"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        whole = buttons.addButton(tr("Whole video"), QDialogButtonBox.ButtonRole.ResetRole)
        whole.clicked.connect(lambda: (self.start.clear(), self.duration.clear(), self.accept()))
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.error)
        lay.addWidget(buttons)

    def _ok(self) -> None:
        try:
            _section_times(self.start.text(),self.duration.text())
        except ValueError:
            self.error.setText(tr("Times are seconds, mm:ss or hh:mm:ss."))
            return
        self.accept()


def support_links() -> list[tuple[str, str]]:
    links = [("GitHub", f"https://github.com/{PUBLIC_REPO}/issues"),
             ("Hugging Face", f"https://huggingface.co/{HF_REPO}/discussions")]
    if len(DISCORD_INVITES) == 1:
        links.append((tr("Discord (unofficial)"), DISCORD_INVITES[0]))
    else:
        links += [(tr("Discord {n} (unofficial)", n=i), url) for i, url in enumerate(DISCORD_INVITES, 1)]
    return links


class SupportDialog(QDialog):

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Support"))
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        for name, url in support_links():
            link = QLabel(f'<a href="{url}">{name}</a>')
            link.setOpenExternalLinks(True)
            link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            layout.addWidget(link)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class CheckDialog(QDialog):

    MARKS = {"ok": ("✓", "#3a9a5b"), "info": ("•", None), "warn": ("!", "#d08a1c"), "fail": ("✗", "#d8394f")}

    def __init__(self, parent, args: list[str]) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("System check"))
        self.setMinimumWidth(560)
        self.args = args
        self.grid = QGridLayout()
        self.grid.setColumnStretch(2, 1)
        buttons = QDialogButtonBox()
        self.again = buttons.addButton(tr("Check again"), QDialogButtonBox.ButtonRole.ActionRole)
        self.again.clicked.connect(self.run)
        buttons.addButton(tr("Close"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(self.grid)
        lay.addStretch(1)
        lay.addWidget(buttons)
        self.proc: QProcess | None = None
        self.run()

    def _clear(self) -> None:
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()

    def run(self) -> None:
        self._clear()
        self.grid.addWidget(QLabel(tr("Checking…")), 0, 0, 1, 3)
        self.again.setEnabled(False)
        self.proc = QProcess(self)
        self.proc.finished.connect(self._done)
        self.proc.start(os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable), self.args)

    def _done(self, code: int, _status) -> None:
        out = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        err = bytes(self.proc.readAllStandardError()).decode(errors="replace")
        self._clear()
        rows = []
        for line in out.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        if code != 0 or not rows:
            self.grid.addWidget(QLabel(tr("The check could not run (exit {code}):", code=code)), 0, 0, 1, 3)
            tail = QLabel((err or out).strip()[-600:])
            tail.setWordWrap(True)
            self.grid.addWidget(tail, 1, 0, 1, 3)
        for i, r in enumerate(rows):
            mark, color = self.MARKS.get(r["status"], ("•", None))
            m = QLabel(mark)
            if color:
                m.setStyleSheet(f"color: {color}; font-weight: 700;")
            name = QLabel(tr(r["item"], **r.get("item_args", {})))
            name.setStyleSheet("font-weight: 600;")
            detail = QLabel(tr(r["detail"], **r.get("args", {})))
            detail.setWordWrap(True)
            detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            for c, w in enumerate((m, name, detail)):
                self.grid.addWidget(w, i, c, Qt.AlignmentFlag.AlignTop)
        self.again.setEnabled(True)
        self.proc = None


from kukkiri.resource_monitor import Meters


def _output_name(job: Job, model: str) -> str:
    if not (job.start or job.duration):
        return f"{job.src.stem}.kukkiri-{model}.mp4"
    tag = "_".join(t.replace(":", "-") for t in (job.start or "0", job.duration) if t)
    return f"{job.src.stem}.kukkiri-{model}.{tag}.mp4"


APP_DEFAULT_MODEL = "kiyo-ltx-v1"


ALL_GPUS = -1


def _nvidia_gpus() -> list[tuple[int, str, float]]:
    try:
        import pynvml

        pynvml.nvmlInit()
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            out.append((i, name.decode() if isinstance(name, bytes) else name, pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**30))
        return out
    except Exception:
        return []


def _default_model(vr: bool, gpus: list[tuple[int, str, float]], gpu: int) -> str:
    gb = next((g for i, _, g in gpus if i == gpu), 0.0)
    return APP_DEFAULT_MODEL if not vr and APP_DEFAULT_MODEL in MODELS and gb >= LTX_MIN_VRAM_GB else MODELS[0]


STAGED_LTX_GB = 15
STAGED_LTX_BIG_GB = 20


def find_player() -> list[str] | None:
    import shutil

    if sys.platform == "win32":
        found = []
        try:
            import winreg

            for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\vlc.exe") as k:
                        found.append(winreg.QueryValue(k, None))
                except OSError:
                    pass
        except ImportError:
            pass
        found += [str(Path(os.environ[v]) / "VideoLAN" / "VLC" / "vlc.exe")
                  for v in ("ProgramFiles", "ProgramFiles(x86)") if os.environ.get(v)]
        found.append(shutil.which("vlc"))
        player = next((f for f in found if f and Path(f).is_file()), None)
        return [player] if player else None
    if sys.platform == "darwin":
        return ["open", "-a", "VLC"] if Path("/Applications/VLC.app").exists() else None
    player = shutil.which("vlc")
    return [player] if player else None


def _remove_partial(output: Path | None) -> None:
    if output:
        try:
            partial_path(output).unlink(missing_ok=True)
        except OSError:
            pass


def _cache_report_text(report):
    lines=[tr("AI clips — estimated reusable: {reusable}; new: {new}; unknown: {unknown}.",
              reusable=report.get("estimated_reusable_jobs",0),
              new=report.get("estimated_new_jobs",report.get("new_jobs",0)),unknown=report.get("unknown_jobs",0)),
           tr("Processing frames — fully reusable: {reusable}; new work: {new}; unknown: {unknown}; passthrough: {passthrough}.",
              reusable=report.get("estimated_reusable_frames",0),
              new=report.get("estimated_new_frames",report.get("new_frames",0)),
              unknown=report.get("unknown_frames",0),passthrough=report.get("passthrough_frames",0)),
           tr("Total processing frames: {total}; frames replayed for blending/output: {blend}.",
              total=report.get("processing_frames_total",0),blend=report.get("blend_frames_total",0))]
    if report.get("partial_reuse_frames",0):
        lines.append(tr("Partially reusable frames: {partial}. Some objects or clips can be reused while other work in those frames must run.",
                        partial=report["partial_reuse_frames"]))
    if not report.get("cache_enabled",True):
        lines.append(tr("Caching is disabled; AI clips will be recomputed."))
    elif report.get("available_cache_entries")==0:
        lines.append(tr("No reusable AI clips were found in this cache folder. This run will generate them."))
    elif not report.get("has_history",False):
        lines.append(tr("No matching render history exists yet. Reuse is unknown until a render records it."))
    if report.get("cache_folder"):
        lines.append(tr("Cache folder: {folder}",folder=report['cache_folder']))
    lines.append(tr("Refinement, overlap merging, temporal blending and video encoding still run."))
    if report.get("note"): lines.append(tr(report["note"]))
    return "\n\n".join(lines)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        from kukkiri import __version__

        self.setWindowTitle(f"kukkiri {__version__}")
        if not QApplication.instance().property("kukkiri_theme"):
            apply_theme(QApplication.instance())
            QApplication.instance().setProperty("kukkiri_theme", True)
        self.resize(1040, 640)
        self.setAcceptDrops(True)
        self.settings = QSettings("kukkiri", "kukkiri")
        set_language(self.settings.value("language", "") or system_language(QLocale.system().name()))
        self.jobs: list[Job] = []
        self._prepare_pool = None
        self._closing = False
        self.proc: QProcess | None = None
        self.current: int | None = None
        self.cancelled = False
        self._partial = ""
        self._skip_reason = ""
        self._texts: list[tuple] = []
        self._hint = "Add videos or drop them here. Double-click a row to watch it while it is restored, or to open it when done."
        self._status_key = self._hint

        self.language = QComboBox()
        for code, name in LANGUAGES.items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(self.settings.value("language", "")
                                                             or system_language(QLocale.system().name())))
        self.language.currentIndexChanged.connect(self._language_changed)
        self.check_btn = QPushButton()
        self.check_btn.setFlat(True)
        self.check_btn.clicked.connect(self._system_check)
        self.support_btn = QPushButton()
        self.support_btn.setFlat(True)
        self.support_btn.clicked.connect(lambda: SupportDialog(self).exec())
        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(self.support_btn)
        top.addWidget(self.check_btn)
        top.addWidget(self.language)

        self.model = QComboBox()
        for m in MODELS:
            self.model.addItem(m, m)
        saved = self.settings.value("model", "")
        self.gpus = _nvidia_gpus()
        self.gpu = QComboBox()
        for i, name, gb in self.gpus:
            self.gpu.addItem(f"GPU {i}: {name} ({gb:.0f} GB)", i)
        if len(self.gpus) > 1:
            self.gpu.addItem(tr("All GPUs (each video split across them)"), ALL_GPUS)
            self._t(lambda text: self.gpu.setItemText(self.gpu.count() - 1, text), "All GPUs (each video split across them)")
        self.gpu.setCurrentIndex(max(0, self.gpu.findData(int(self.settings.value("gpu", 0) or 0))))
        self.gpu.currentIndexChanged.connect(self._gpu_changed)
        start = saved if saved in MODELS else _default_model(bool(self.settings.value("vr", "")), self.gpus, max(0, self._gpu()))
        self.model.setCurrentIndex(max(0, self.model.findData(start)))
        self.weights = QLineEdit(self.settings.value("weights", "") or str(default_dir(self._version())))
        from kukkiri.detector_controls import DetectorControls
        self.detector_controls=DetectorControls(self,settings=self.settings)
        self.model.currentIndexChanged.connect(self._model_changed)
        self.outdir = QLineEdit(self.settings.value("outdir", ""))
        self.sensitivity = QComboBox()
        for key, value in (("Normal", "normal"), ("High (also finds faint or small mosaics)", "high"),
                           ("Low (fewer false detections)", "low")):
            self.sensitivity.addItem(tr(key), value)
            self._t(lambda text, i=self.sensitivity.count() - 1: self.sensitivity.setItemText(i, text), key)
        self.sensitivity.setCurrentIndex(max(0, self.sensitivity.findData(self.settings.value("sensitivity", "normal"))))
        self.sensitivity.currentIndexChanged.connect(
            lambda: self.settings.setValue("sensitivity", self.sensitivity.currentData()))
        self.custom_confidence = QCheckBox()
        self._t(self.custom_confidence.setText, "Custom confidence")
        self.custom_confidence.setChecked(self.settings.value("custom_confidence", "false") == "true")
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(.001, 1.)
        self.confidence.setDecimals(3)
        self.confidence.setSingleStep(.01)
        self.confidence.setValue(float(self.settings.value("confidence", .15)))
        self._t(self.confidence.setToolTip, "Lower values find more uncertain regions and may produce false detections. Overrides sensitivity; rerun detection to update saved masks.")
        self.confidence.setEnabled(self.custom_confidence.isChecked())
        self.sensitivity.setEnabled(not self.custom_confidence.isChecked())
        self.custom_confidence.toggled.connect(lambda on: (
            self.settings.setValue("custom_confidence", "true" if on else "false"),
            self.confidence.setEnabled(on), self.sensitivity.setEnabled(not on)))
        self.confidence.valueChanged.connect(lambda value: self.settings.setValue("confidence", value))
        confidence_row = QWidget()
        confidence_layout = QHBoxLayout(confidence_row)
        confidence_layout.setContentsMargins(0, 0, 0, 0)
        confidence_layout.addWidget(self.custom_confidence)
        confidence_layout.addWidget(self.confidence)
        self.gap, self.min_track_length, self.mask_padding = QSpinBox(), QSpinBox(), QSpinBox()
        for box, key, low, high, default in ((self.gap, "gap", 0, 120, 6),
                                            (self.min_track_length, "min_track_length", 1, 30, 2),
                                            (self.mask_padding, "mask_padding", 0, 256, 0)):
            box.setRange(low, high)
            box.setValue(int(self.settings.value(key, default)))
            box.valueChanged.connect(lambda value, k=key: self.settings.setValue(k, value))
        self._t(self.gap.setToolTip, "Fill missed frames between matching detections. Larger values can connect unrelated areas. Scene cuts are never bridged. Default: 6 frames.")
        self._t(self.min_track_length.setToolTip, "Minimum track span, including filled gaps. Set to 1 to keep single-frame finds; this can restore false detections. Default: 2 frames.")
        self._t(self.mask_padding.setToolTip, "Expand masks by this many extra pixels at processing resolution, including VR eye resolution. Covers mosaic edges but may redraw surrounding detail. Default: 0 pixels.")
        self.small_object_boost=QCheckBox()
        self._t(self.small_object_boost.setText,'Enhance small objects (local zoom)')
        self.small_object_boost.setChecked(self.settings.value('small_object_boost','true')=='true')
        self.small_object_boost.toggled.connect(lambda on:self.settings.setValue('small_object_boost','true' if on else 'false'))
        self._t(self.small_object_boost.setToolTip,'Enlarge small targets up to 4x inside the existing primary-model input while retaining context. Helps tiny mosaic blocks survive model downsampling. Large/LTX crops and VR keep their original path. No additional model pass; compare off if detail looks artificial.')
        self.temporal_smoothing = QSpinBox()
        self.temporal_smoothing.setRange(0, 90)
        self.temporal_smoothing.setSingleStep(5)
        self.temporal_smoothing.setSuffix(" %")
        self._t(self.temporal_smoothing.setSpecialValueText, "Off")
        self.temporal_smoothing.setValue(int(self.settings.value("temporal_smoothing", 0)))
        self.temporal_smoothing.valueChanged.connect(lambda value: self.settings.setValue("temporal_smoothing", value))
        self._t(self.temporal_smoothing.setToolTip, "Maximum influence of the previous restored frame after motion alignment. Try 40% to reduce texture flicker. Higher values may soften detail and add processing time. Cuts, gaps and unreliable motion reduce or reset history.")
        self.render_cache=QCheckBox()
        self._t(self.render_cache.setText,"Reuse restored AI clips")
        self.render_cache.setChecked(self.settings.value("render_cache","true")=="true")
        self._t(self.render_cache.setToolTip,"Reuse unchanged AI results after editing masks. Blending is replayed in order. Each source video uses a sibling <filename>.kukkiri-cache folder with its own disk budget.")
        self.render_cache_gb=QDoubleSpinBox()
        self.render_cache_gb.setRange(.1,10000.)
        self.render_cache_gb.setDecimals(1)
        self.render_cache_gb.setSingleStep(1.)
        self.render_cache_gb.setSuffix(" GB")
        self.render_cache_gb.setValue(float(self.settings.value("render_cache_gb",10.)))
        self.render_cache.toggled.connect(lambda on:(self.settings.setValue("render_cache","true" if on else "false"),self._restore_cache_controls()))
        self.render_cache_gb.valueChanged.connect(lambda value:self.settings.setValue("render_cache_gb",value))
        self.clear_render_cache=QPushButton()
        self._t(self.clear_render_cache.setText,"Cache details…")
        self.clear_render_cache.clicked.connect(self._show_cache_details)
        self.cache_overview=QLabel()
        self.cache_overview.setWordWrap(True)
        self.cache_overview.setTextFormat(Qt.TextFormat.PlainText)
        self._cache_pool = None
        self._cache_future = None
        self._cache_request = None
        self._cache_data = None
        self._cache_poll = QTimer(self)
        self._cache_poll.setInterval(60)
        self._cache_poll.timeout.connect(self._poll_cache_overview)
        cache_row=QWidget()
        cache_layout=QHBoxLayout(cache_row); cache_layout.setContentsMargins(0,0,0,0)
        cache_layout.addWidget(self.cache_overview,1); cache_layout.addWidget(self.clear_render_cache)
        self.checkpoint=QCheckBox()
        self._t(self.checkpoint.setText,"Save recovery checkpoints")
        self.checkpoint.setChecked(self.settings.value("checkpoint","true")=="true")
        self._t(self.checkpoint.setToolTip,"Automatically resume an interrupted run with matching source, masks and settings. Available for reviewed masks in flat video with AI clip caching; excludes automatic detection, split runs and staged LTX. Restoration recovery files are stored beside the source video and kept when clearing caches.")
        self.checkpoint_seconds=QSpinBox()
        self.checkpoint_seconds.setRange(10,3600)
        self.checkpoint_seconds.setSingleStep(10)
        self.checkpoint_seconds.setSuffix(" s")
        self.checkpoint_seconds.setValue(int(self.settings.value("checkpoint_seconds",120)))
        self._t(self.checkpoint_seconds.setToolTip,"Save recovery progress at safe frame boundaries near this interval.")
        self.checkpoint.toggled.connect(lambda on:(self.settings.setValue("checkpoint","true" if on else "false"),self._restore_cache_controls()))
        self.checkpoint_seconds.valueChanged.connect(lambda value:self.settings.setValue("checkpoint_seconds",value))
        self.vr = QComboBox()
        for key, value in (("No (flat video)", ""), ("Side-by-side 180°", "sbs"),
                           ("Side-by-side 180°, fisheye mosaic (blocks bend into fans near the bottom)", "sbs-fisheye")):
            self.vr.addItem(tr(key), value)
            self._t(lambda text, i=self.vr.count() - 1: self.vr.setItemText(i, text), key)
        self.vr.setCurrentIndex(max(0, self.vr.findData(self.settings.value("vr", ""))))
        self.vr.currentIndexChanged.connect(lambda: self.settings.setValue("vr", self.vr.currentData()))
        self.codec = QComboBox()
        for key, value in (("H.264 (plays everywhere)", "h264"), ("HEVC (smaller files, needs a newer player)", "hevc")):
            self.codec.addItem(tr(key), value)
            self._t(lambda text, i=self.codec.count() - 1: self.codec.setItemText(i, text), key)
        self.codec.setCurrentIndex(max(0, self.codec.findData(self.settings.value("codec", "h264"))))
        self.codec.currentIndexChanged.connect(lambda: self.settings.setValue("codec", self.codec.currentData()))
        self.quality = QComboBox()
        for key, value in (("Same as the source", "same"), ("Smaller files (a little softer)", "smaller"),
                           ("Higher (bigger files)", "higher")):
            self.quality.addItem(tr(key), value)
            self._t(lambda text, i=self.quality.count() - 1: self.quality.setItemText(i, text), key)
        self.quality.setCurrentIndex(max(0, self.quality.findData(self.settings.value("quality", "same"))))
        self.quality.currentIndexChanged.connect(lambda: self.settings.setValue("quality", self.quality.currentData()))
        self.max_1080p = QCheckBox()
        self.skip_check = QCheckBox()
        self.keep_fps = QCheckBox()
        for box, key in ((self.max_1080p, "max_1080p"), (self.skip_check, "skip_check"), (self.keep_fps, "keep_fps")):
            box.setChecked(self.settings.value(key, "false") == "true")
            box.toggled.connect(lambda on, k=key: self.settings.setValue(k, "true" if on else "false"))
        self._t(self.max_1080p.setText, "Limit to 1080p (faster for 4K videos)")
        self._t(self.skip_check.setText, "Skip initial mosaic check (still uses automatic detection)")
        self._t(self.skip_check.setToolTip, "Only bypasses the initial input check. Does not force restoration or enable whole-picture mode; automatic detection and face exclusion still apply.")
        self._t(self.keep_fps.setText, "Keep 60 fps videos at their full frame rate (kiyo-ltx, about twice as slow)")
        self.full_frame = QCheckBox()
        self._t(self.full_frame.setText, "Restore whole picture (kiyo-ltx; redraws everything)")
        self._t(self.full_frame.setToolTip, "Use for synthetic test mosaics or when automatic detection misses the mosaic. Redraws the entire picture, including faces and areas without a mosaic. Requires kiyo-ltx and flat video. Detection settings do not apply.")
        self.mode_note = QLabel(self)
        self.mode_note.setWordWrap(True)
        self._t(self.mode_note.setText, "Whole-picture mode: the initial check and LTX compilation are off; detection settings do not apply.")
        self.full_frame.setChecked(self.settings.value("full_frame", "false") == "true")
        self.full_frame.toggled.connect(lambda on: self.settings.setValue("full_frame", "true" if on else "false"))
        self.full_frame.toggled.connect(self._restore_mode_changed)
        self.compile_ltx = QCheckBox()
        self._t(self.compile_ltx.setText, "Compile LTX (longer preparation, faster processing)")
        self._t(self.compile_ltx.setToolTip, "Leave off for short tests: skips compilation and blank-clip warmup. Enable for longer automatic restores to improve processing speed. Model weights still need to load on every run. Whole-picture mode skips compilation.")
        self.compile_ltx.setChecked(self.settings.value("compile_ltx", "false") == "true")
        self.compile_ltx.toggled.connect(lambda on: self.settings.setValue("compile_ltx", "true" if on else "false"))
        self.vr.currentIndexChanged.connect(self._restore_mode_changed)
        self._restore_mode_changed()
        from kukkiri.health import ram_bytes

        card_gb = max((gb for _, _, gb in self.gpus), default=0.0)
        pc_gb = (ram_bytes()[1] or 0) / 2**30
        self.gpu_memory, self.ram_limit, self.gpu_time = QComboBox(), QComboBox(), QComboBox()
        for box, key, default, values, unit in ((self.gpu_memory, "gpu_memory", "All (default)",
                                                 [v for v in (8, 12, 16, 24, 32, 48) if v < card_gb - 0.5], "GB"),
                                                (self.ram_limit, "ram_limit", "All (default)",
                                                 [v for v in (16, 24, 32, 48, 64) if v < pc_gb - 0.5], "GB"),
                                                (self.gpu_time, "gpu_time", "100% (default)", [75, 50, 25], "%")):
            box.addItem(tr(default), "")
            self._t(lambda text, b=box: b.setItemText(0, text), default)
            for v in values:
                box.addItem(f"{v} GB" if unit == "GB" else f"{v}%", str(v))
            box.setCurrentIndex(max(0, box.findData(self.settings.value(key, ""))))
            box.currentIndexChanged.connect(lambda _i, b=box, k=key: self.settings.setValue(k, b.currentData()))
        self._t(self.gpu_memory.setToolTip, "The most graphics memory kukkiri aims to use. Lower it to leave room for games or other apps. kiyo-ltx needs at least 8 GB and gets slower with less.")
        self._t(self.ram_limit.setToolTip, "The most system memory kukkiri aims to use. Lower it if your PC slows down while restoring. Below 32 GB, kiyo-ltx gets slower.")
        self._t(self.gpu_time.setToolTip, "How much of the graphics card's time kukkiri takes. At 50%, it pauses as long as it works, so games and other apps stay smooth. Restoring takes longer.")
        self.resource_heading = QLabel()
        self.resource_heading.setStyleSheet("font-weight: bold; margin-top: 6px")
        self._t(self.resource_heading.setText, "Resource use")
        info = QLabel()
        info.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation).pixmap(14, 14))
        info.setStyleSheet("margin-top: 6px")
        resource_row = QWidget()
        row = QHBoxLayout(resource_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.resource_heading)
        row.addWidget(info)
        row.addStretch()
        for widget in (self.resource_heading, info):
            self._t(widget.setToolTip, "Still being tested. If kukkiri runs out of memory, set these back to their defaults.")
        form = QFormLayout()
        whole_row = QWidget()
        whole_layout = QVBoxLayout(whole_row)
        whole_layout.setContentsMargins(0, 0, 0, 0)
        whole_layout.addWidget(self.full_frame)
        whole_layout.addWidget(self.mode_note)
        for key, field in (("Model", self.model), ("Weights folder", self._with_browse(self.weights, "weights")),
                           ("", whole_row), ("", self.compile_ltx),
                           ("Output folder", self._with_browse(self.outdir, "outdir")),
                           ("Detection sensitivity", self.sensitivity), *([] if MAC else [("VR video", self.vr)]),
                           ("Mosaic detector",self.detector_controls),
                           ("", confidence_row),
                           ("Fill detection gaps (frames)", self.gap),
                           ("Minimum track length (frames)", self.min_track_length),
                           ("Extra mask expansion (pixels)", self.mask_padding),
                           ('',self.small_object_boost),
                           ("Temporal smoothing", self.temporal_smoothing),
                           ("",self.render_cache), ("Render cache budget",self.render_cache_gb), ("On disk",cache_row),
                           ("",self.checkpoint),("Recovery interval",self.checkpoint_seconds),
                           ("Video format", self.codec), ("Output quality", self.quality), *([("GPU", self.gpu)] if len(self.gpus) > 1 else []),
                           ("", self.max_1080p),
                           ("", self.skip_check),
                           ("", self.keep_fps),
                           ("", resource_row),
                           *([] if MAC else [("GPU memory", self.gpu_memory)]), ("RAM", self.ram_limit),
                           *([] if MAC else [("GPU time", self.gpu_time)])):
            label = QLabel()
            if key:
                self._t(label.setText, key)
            form.addRow(label, field)
            form.setRowVisible(form.rowCount() - 1, False)

        self.table = QTableWidget(0, len(COLS))
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(_TRIM, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(_TRIM, 34)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._open_output)

        self.add_btn = QPushButton()
        self.add_btn.clicked.connect(self._pick_files)
        self.folder_btn = QPushButton()
        self.folder_btn.clicked.connect(self._pick_folder)
        self.remove_btn = QPushButton()
        self.remove_btn.clicked.connect(self._remove_selected)
        self.review_btn = QPushButton()
        self.review_btn.clicked.connect(self._review_masks)
        self.requeue_btn = QPushButton()
        self.requeue_btn.setEnabled(False)
        self.requeue_btn.clicked.connect(self._requeue_selected)
        self.clear_cut_btn=QPushButton()
        self.clear_cut_btn.setEnabled(False)
        self.clear_cut_btn.clicked.connect(self._clear_selected_cuts)
        self.cache_report_btn=QPushButton()
        self.cache_report_btn.setEnabled(False)
        self.cache_report_btn.clicked.connect(self._check_cache_reuse)
        self.table.itemSelectionChanged.connect(self._update_requeue)
        top.insertWidget(0, self.requeue_btn)
        top.insertWidget(1, self.clear_cut_btn)
        top.insertWidget(2,self.cache_report_btn)
        self.up_btn, self.down_btn = QToolButton(), QToolButton()
        self.up_btn.setText("▲")
        self.down_btn.setText("▼")
        self.up_btn.clicked.connect(lambda: self._move_selected(-1))
        self.down_btn.clicked.connect(lambda: self._move_selected(1))
        self.advanced_btn = QPushButton()
        self.advanced_btn.setFlat(True)
        self.advanced_btn.setCheckable(True)
        self.advanced_btn.toggled.connect(lambda on: [form.setRowVisible(row, on) for row in range(form.rowCount())])
        self.advanced_btn.toggled.connect(self._refresh_cache_overview)
        self.advanced_btn.setChecked(bool(self.outdir.text()))
        self.previews = QCheckBox()
        self.previews.setChecked(self.settings.value("previews", "false") == "true")
        self.previews.toggled.connect(lambda on: self.settings.setValue("previews", "true" if on else "false"))
        self.run_btn = QPushButton()
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._start_queue)
        self.cancel_btn = QPushButton()
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setEnabled(False)
        self.pause_btn = QPushButton()
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._pause)
        self.pause_btn.setEnabled(False)
        self.watch_btn = QPushButton()
        self.watch_btn.clicked.connect(lambda: self._watch(self.current))
        self.watch_btn.setEnabled(False)
        buttons = QHBoxLayout()
        for b in (self.add_btn, self.folder_btn, self.remove_btn, self.review_btn, self.up_btn, self.down_btn, self.advanced_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.previews, self.watch_btn, self.run_btn, self.pause_btn, self.cancel_btn):
            buttons.addWidget(b)
        self._watch_index = None
        self._watched: set = set()
        self._leftovers: list[Path] = []
        self._watch_timer = QTimer(self)
        self._watch_timer.timeout.connect(self._update_watch)
        self._watch_timer.start(1000)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setFixedHeight(130)
        self._full_log: list[str] = []
        self._log_stage, self._log_tick = None, 0.0
        log_label = QLabel()
        self.save_log_btn = QPushButton()
        self.save_log_btn.setFlat(True)
        self.save_log_btn.clicked.connect(self._save_log)
        log_row = QHBoxLayout()
        log_row.addWidget(log_label)
        log_row.addStretch(1)
        log_row.addWidget(self.save_log_btn)

        for setter, key in ((self.check_btn.setText, "System check"), (self.add_btn.setText, "Add videos"),
                            (self.folder_btn.setText, "Add folder"), (self.remove_btn.setText, "Remove"),
                            (self.review_btn.setText, "Review masks"),
                            (self.requeue_btn.setText, "Queue again"),
                            (self.clear_cut_btn.setText, "Clear cut"),
                            (self.cache_report_btn.setText,"Check cache reuse"),
                            (self.cache_report_btn.setToolTip,"Estimate AI clip reuse for the selected reviewed video using saved masks and cache records. No video decoding or GPU inference."),
                            (self.clear_cut_btn.setToolTip, "Clear selected videos' cut ranges and their saved defaults. They return to Waiting for full-length export. Reviewed masks and previous outputs are kept. Available when the queue is idle."),
                            (self.requeue_btn.setToolTip, "When idle, put selected finished videos back in Waiting. Keep their cut ranges and reviewed masks, then press Start to use the current settings. Previous output files are kept."),
                            (self.up_btn.setToolTip, "Move up"), (self.down_btn.setToolTip, "Move down"),
                            (self.advanced_btn.setText, "Advanced"),
                            (self.previews.setText, "Before/after previews"),
                            (self.run_btn.setText, "Start"), (self.cancel_btn.setText, "Stop"),
                            (lambda t: self.pause_btn.setText(tr("Resume") if self.pause_btn.isChecked() else t), "Pause"),
                            (self.pause_btn.setToolTip, "Pause the restore to use the PC for something else. Resume carries on where it stopped."),
                            (self.watch_btn.setText, "Watch"),
                            (self.watch_btn.setToolTip, "Play the video being restored while it is restored, in VLC"),
                            (log_label.setText, "Log"), (self.outdir.setPlaceholderText, "next to each input"),
                            (self.save_log_btn.setText, "Save log"),
                            (self.support_btn.setText, "Support"),
                            (self.previews.setToolTip, "Also write up to 3 short side-by-side clips (with a kukkiri "
                             "watermark) of the most restored moments, next to each restored video")):
            self._t(setter, key)

        root = QVBoxLayout()
        root.addLayout(top)
        root.addLayout(form)
        root.addWidget(self.table, 1)
        root.addLayout(buttons)
        root.addLayout(log_row)
        root.addWidget(self.log)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)

        self.meters = Meters(max(0, self._gpu()))
        self.limits_label = QLabel()
        self.limits_label.setStyleSheet("font-weight: bold")
        self.statusBar().addPermanentWidget(self.limits_label)
        for box in (self.gpu_memory, self.ram_limit, self.gpu_time):
            box.currentIndexChanged.connect(lambda _i: self._update_limits_label())
        self.meter_label = QLabel()
        self.statusBar().addPermanentWidget(self.meter_label)
        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: self.meter_label.setText(self.meters.text()))
        self._timer.start(2000)
        self._retranslate()
        QTimer.singleShot(2000, self._check_update)


    def _check_update(self) -> None:
        from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest

        from kukkiri import __version__, update

        self._installed = __version__
        if (app := update.install_dir()) is not None:
            update.finish(app, __version__)
        self._net = QNetworkAccessManager(self)
        req = QNetworkRequest(QUrl(update.latest_url()))
        req.setRawHeader(b"Accept", b"application/vnd.github+json")
        req.setTransferTimeout(5000)
        reply = self._net.get(req)
        reply.finished.connect(lambda: self._update_reply(reply))

    def _update_reply(self, reply) -> None:
        from kukkiri import update

        reply.deleteLater()
        try:
            rel = update.parse(json.loads(bytes(reply.readAll()).decode()))
        except (ValueError, TypeError, AttributeError):
            return
        app = update.install_dir()
        from datetime import date

        if rel is None or not update.newer(rel.version, self._installed) or self.settings.value("update_skip", "") == rel.version:
            return
        if self.settings.value("update_later", "") == f"{rel.version} {date.today().isoformat()}":
            return
        if app is not None and rel.version in update.failed(app):
            return
        self._offer_update(rel, app)

    def _offer_update(self, rel, app) -> None:
        from PySide6.QtWidgets import QTextBrowser

        from kukkiri import update

        how = update.kind(rel, app)
        dlg = QDialog(self)
        dlg.setWindowTitle("kukkiri")
        dlg.resize(640, 480)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(tr("kukkiri {latest} is available (this is {installed}).", latest=rel.version,
                                installed=self._installed)))
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(rel.notes or "")
        lay.addWidget(notes)
        if how == "manual":
            lay.addWidget(QLabel(tr("To update: {command}", command="pip install -U kukkiri  /  docker pull "
                                                                   "ghcr.io/treehog2/kukkiri:latest")))
        elif how == "full":
            lay.addWidget(QLabel(tr("This update replaces Python and PyTorch too: the full installer, a 3.2 GB download.")))
        else:
            link = QLabel(f'<a href="{rel.setup_url}">{tr("Or download the full installer (3.2 GB)")}</a>')
            link.setOpenExternalLinks(True)
            lay.addWidget(link)
        buttons = QDialogButtonBox()
        go = buttons.addButton(tr("Open release page") if how == "manual" else tr("Update"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Later"), QDialogButtonBox.ButtonRole.RejectRole)
        skip = buttons.addButton(tr("Skip this version"), QDialogButtonBox.ButtonRole.DestructiveRole)
        if how != "manual" and self.proc is not None:
            go.setEnabled(False)
            go.setToolTip(tr("Available when the current restore has ended"))
        lay.addWidget(buttons)
        clicked = []
        buttons.clicked.connect(lambda b: (clicked.append(b), dlg.accept()))
        dlg.exec()
        if not clicked or clicked[0] not in (go, skip) or how == "manual":
            from datetime import date

            self.settings.setValue("update_later", f"{rel.version} {date.today().isoformat()}")
            if clicked and clicked[0] is go:
                QDesktopServices.openUrl(QUrl(rel.page))
            return
        if clicked[0] is skip:
            self.settings.setValue("update_skip", rel.version)
        elif clicked[0] is go and self.proc is None:
            self._download_update(rel, app, how)

    def _download_update(self, rel, app, how: str) -> None:
        import tempfile

        from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
        from PySide6.QtWidgets import QProgressDialog

        folder = Path(tempfile.gettempdir()) / "kukkiri-update"
        folder.mkdir(exist_ok=True)
        if how == "full" and rel.setup_sha256 is None:
            return self._update_failed(rel, app, tr("the release does not list the installer's checksum"))
        dest = folder / ("kukkiri.whl" if how == "code" else f"kukkiri-setup-{rel.version}.exe")
        for old in folder.iterdir():
            if old != dest:
                old.unlink(missing_ok=True) if old.is_file() else None
        try:
            out = open(dest, "wb")
        except OSError as e:
            return self._update_failed(rel, app, str(e))
        self.run_btn.setEnabled(False)
        net = self._net if getattr(self, "_net", None) else QNetworkAccessManager(self)
        write_err: list = []

        def save():
            if write_err:
                return
            try:
                out.write(bytes(reply.readAll()))
            except OSError as e:
                write_err.append(e)
                reply.abort()

        reply = net.get(QNetworkRequest(QUrl(rel.wheel_url if how == "code" else rel.setup_url)))
        bar = QProgressDialog(tr("Downloading the update"), tr("Cancel"), 0, 1000, self)
        bar.setWindowTitle("kukkiri")
        bar.setWindowModality(Qt.WindowModality.WindowModal)
        bar.setMinimumDuration(0)
        reply.readyRead.connect(save)
        reply.downloadProgress.connect(lambda got, total: bar.setValue(int(1000 * got / total)) if total > 0 else None)
        bar.canceled.connect(reply.abort)

        def done():
            save()
            try:
                out.close()
            except OSError as e:
                write_err.append(e)
            bar.close()
            reply.deleteLater()
            err = reply.error()
            if write_err or err != QNetworkReply.NetworkError.NoError:
                dest.unlink(missing_ok=True)
                self.run_btn.setEnabled(True)
                if write_err:
                    self._update_failed(rel, app, str(write_err[0]))
                elif err != QNetworkReply.NetworkError.OperationCanceledError:
                    self._update_failed(rel, app, reply.errorString())
                return
            self._check_and_hand_over(rel, app, how, dest)

        reply.finished.connect(done)

    def _check_and_hand_over(self, rel, app, how: str, dest: Path) -> None:
        import threading

        from kukkiri import update

        self._status("Checking the update.")
        result: list = []

        def work():
            try:
                if how == "code":
                    update.stage(dest, rel, app)
                    dest.unlink(missing_ok=True)
                else:
                    want = self._fetch_text(rel.setup_sha256).split()[0].lower()
                    if update.sha256(dest) != want:
                        raise update.UpdateError(tr("the download does not match the release (checksum)"))
                result.append(None)
            except Exception as e:
                result.append(e)

        threading.Thread(target=work, daemon=True).start()
        timer = QTimer(self)

        def poll():
            if not result:
                return
            timer.stop()
            self.run_btn.setEnabled(True)
            if result[0] is not None:
                return self._update_failed(rel, app, str(result[0]))
            if self.proc is not None:
                return self._status("The update is ready: it is applied the next time kukkiri starts.")
            if how == "code":
                ok = QProcess.startDetached(str(app / "pythonw.exe"), [str(app / "kukkiri-gui.pyw")], str(app))
            else:
                ok = QProcess.startDetached(str(dest), [], str(dest.parent))
            if not (ok[0] if isinstance(ok, tuple) else ok):
                if how == "code":
                    return self._status("The update is ready: it is applied the next time kukkiri starts.")
                return self._update_failed(rel, app, tr("Windows did not start the installer"))
            QApplication.quit()

        timer.timeout.connect(poll)
        timer.start(200)

    def _fetch_text(self, url: str) -> str:
        import urllib.request

        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read().decode()

    def _update_failed(self, rel, app, why: str) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("kukkiri")
        box.setText(tr("The update failed: {why}", why=why))
        full = box.addButton(tr("Download the full installer"), QMessageBox.ButtonRole.AcceptRole) if app else None
        page = box.addButton(tr("Open release page"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(tr("Close"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if full is not None and box.clickedButton() is full:
            QDesktopServices.openUrl(QUrl(rel.setup_url))
        elif box.clickedButton() is page:
            QDesktopServices.openUrl(QUrl(rel.page))


    def _t(self, setter, key: str) -> None:
        self._texts.append((setter, key))
        setter(tr(key))

    def _language_changed(self) -> None:
        code = self.language.currentData()
        self.settings.setValue("language", code)
        set_language(code)
        self._retranslate()

    def _update_limits_label(self) -> None:
        boxes = [("RAM", self.ram_limit, "GB")] if MAC else [("GPU memory", self.gpu_memory, "GB"),
                                                             ("RAM", self.ram_limit, "GB"), ("GPU time", self.gpu_time, "%")]
        on = [f"{tr(name)} {box.currentData()}{' GB' if unit == 'GB' else '%'}" for name, box, unit in boxes
              if box.currentData()]
        self.limits_label.setText(tr("Limits on") + ": " + ", ".join(on) if on else "")
        self.limits_label.setToolTip(tr("Set under Advanced, Resource use") if on else "")
        self.limits_label.setVisible(bool(on))

    def _retranslate(self) -> None:
        self._update_limits_label()
        self.detector_controls.retranslate()
        for setter, key in self._texts:
            setter(tr(key))
        self.table.setHorizontalHeaderLabels([tr(c) if c else "" for c in COLS])
        for i, m in enumerate(MODELS):
            if is_ltx(version_of(m)):
                self.model.setItemText(i, f"{m} ({tr('best quality, needs an 8 GB GPU')})")
        for row, job in enumerate(self.jobs):
            self.table.item(row, _SECTION).setText(_section_text(job))
            self.table.item(row, _STATUS).setText(tr(job.status, **(job.status_args or {})))
            self.table.cellWidget(row, _TRIM).setToolTip(tr("Restore only part of this video"))
        self._display_cache_overview()
        self.statusBar().showMessage(tr(self._status_key))

    def _status(self, key: str) -> None:
        self._status_key = key
        self.statusBar().showMessage(tr(key))

    def _log_full(self, line: str) -> None:
        if _LOG_NOISE_RE.search(line):
            return
        from datetime import datetime

        if line == getattr(self, "_full_last", None):
            if _PROGRESS_RE.match(line):
                return
            self._full_rep = getattr(self, "_full_rep", 1) + 1
            return
        if getattr(self, "_full_rep", 1) > 1:
            self._full_log.append(f"         x {self._full_rep}")
        self._full_last, self._full_rep = line, 1
        self._full_log.append(f"{datetime.now():%H:%M:%S} {line}")
        del self._full_log[:-20000]

    def _save_log(self) -> None:
        import platform
        from datetime import datetime

        from kukkiri import __version__

        default = str(Path.home() / f"kukkiri-log-{datetime.now():%Y%m%d-%H%M%S}.txt")
        path, _ = QFileDialog.getSaveFileName(self, tr("Save log"), default, "Text (*.txt)")
        if not path:
            return
        head = [f"kukkiri {__version__}, model {self.model.currentData()}, {platform.platform()}, "
                f"Python {platform.python_version()}", ""]
        pending = [f"         x {self._full_rep}"] if getattr(self, "_full_rep", 1) > 1 else []
        Path(path).write_text(self._scrub("\n".join(head + self._full_log + pending)) + "\n", encoding="utf-8")
        self.statusBar().showMessage(tr("Log saved to {path}", path=path), 8000)

    def _scrub(self, text: str) -> str:
        folders = list(dict.fromkeys(str(p.parent) for job in self.jobs for p in (job.src, job.output) if p is not None))
        names = list(dict.fromkeys(job.src.stem for job in self.jobs if len(job.src.stem) > 3))
        for n, f in sorted(enumerate(folders, 1), key=lambda x: -len(x[1])):
            if len(f) > 3:
                text = text.replace(f, f"<folder {n}>").replace(f.replace("\\", "/"), f"<folder {n}>")
        for n, name in sorted(enumerate(names, 1), key=lambda x: -len(x[1])):
            text = text.replace(name, f"<video {n}>")
        home = str(Path.home())
        return text.replace(home, "~").replace(home.replace("\\", "/"), "~")

    def _system_check(self) -> None:
        CheckDialog(self, ["-m", "kukkiri", "check", "--weights", self.weights.text(),
                           "--model", self.model.currentData(),
                           *(["--gpu", "0"] if self._gpu() == ALL_GPUS else self._gpu_args())]).exec()

    def _gpu(self) -> int:
        return self.gpu.currentData() if self.gpu.count() else 0

    def _gpu_args(self) -> list[str]:
        if len(self.gpus) < 2:
            return []
        return ["--gpus", "all"] if self._gpu() == ALL_GPUS else ["--gpu", str(self._gpu())]

    def _gpu_changed(self) -> None:
        self.settings.setValue("gpu", self._gpu())
        if hasattr(self, "meters"):
            self.meters.close()
            self.meters = Meters(max(0, self._gpu()))


    def _version(self) -> str:
        return version_of(self.model.currentData())

    def _model_changed(self) -> None:
        self.settings.setValue("model", self.model.currentData())
        if not self.settings.value("weights", ""):
            self.weights.setText(str(default_dir(self._version())))
        if hasattr(self, "compile_ltx"):
            self._restore_mode_changed()

    def _restore_mode_changed(self) -> None:
        ltx = is_ltx(self._version())
        available = ltx and not self.vr.currentData() and not MAC
        if not available:
            self.full_frame.setChecked(False)
        self.full_frame.setEnabled(available)
        whole = self.full_frame.isChecked()
        self.mode_note.setVisible(whole)
        if whole:
            self.skip_check.setChecked(False)
        if whole or not ltx:
            self.compile_ltx.setChecked(False)
        for widget in (self.sensitivity, self.custom_confidence, self.gap, self.min_track_length, self.mask_padding, self.skip_check):
            widget.setEnabled(not whole)
        self.confidence.setEnabled(not whole and self.custom_confidence.isChecked())
        self.sensitivity.setEnabled(not whole and not self.custom_confidence.isChecked())
        self.detector_controls.setEnabled(not whole and not self.vr.currentData())
        self.compile_ltx.setEnabled(ltx and not whole)
        self._restore_cache_controls()

    def _restore_cache_controls(self):
        available=not self.full_frame.isChecked() and not self.vr.currentData()
        self.render_cache.setEnabled(available)
        self.render_cache_gb.setEnabled(available and self.render_cache.isChecked())
        self.clear_render_cache.setEnabled(bool(self.jobs))
        checkpoint_available=available and self.render_cache.isChecked() and self.proc is None
        self.checkpoint.setEnabled(checkpoint_available)
        self.checkpoint_seconds.setEnabled(checkpoint_available and self.checkpoint.isChecked())
        if hasattr(self,"cache_report_btn"): self._update_cache_report()

    def _cache_clear_sources(self):
        if not hasattr(self,"table"): return []
        rows=sorted({item.row() for item in self.table.selectedIndexes() if item.row()<len(self.jobs)})
        return [self._decode_src(self.jobs[row]) for row in rows]

    def _cache_inventory_targets(self):
        selected = sorted({item.row() for item in self.table.selectedIndexes() if item.row()<len(self.jobs)})
        jobs = (self.jobs[row] for row in selected) if selected else iter(self.jobs)
        targets = {}
        for job in jobs:
            source = self._decode_src(job)
            if source not in targets or targets[source] is None:
                targets[source] = job.mask_project
        return bool(selected), tuple(targets.items())

    def _refresh_cache_overview(self, *_):
        if not hasattr(self, "advanced_btn") or not self.advanced_btn.isChecked():
            return
        self._cache_request = self._cache_inventory_targets()
        self._cache_data = None
        self._display_cache_overview()
        self._start_cache_overview()

    def _start_cache_overview(self):
        if self._cache_future is not None or self._cache_request is None:
            return
        from kukkiri.cache_inventory import inspect
        selected, targets = self._cache_request
        self._cache_request = None
        if not targets:
            return
        if self._cache_pool is None:
            self._cache_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cache-overview")
        self._cache_future = self._cache_pool.submit(inspect, targets)
        self._cache_scope = selected
        self._cache_poll.start()

    def _poll_cache_overview(self):
        future = self._cache_future
        if future is None or not future.done():
            return
        self._cache_future = None
        self._cache_poll.stop()
        if self._cache_request is not None:
            self._start_cache_overview()
            return
        try:
            self._cache_data = future.result()
        except OSError:
            self._cache_data = ()
        self._display_cache_overview()

    def _display_cache_overview(self):
        from kukkiri.cache_inventory import totals
        if not self.jobs:
            message = tr("Add a video to see its caches and masks.")
        elif self._cache_data is None:
            message = tr("Reading cache usage…")
        elif not self._cache_data:
            message = tr("Unavailable")
        else:
            render, detection, masks = totals(self._cache_data)
            scope = tr("Selection") if self._cache_scope else tr("Queue")
            message = tr("{scope} · Render {render} · Detection {detection} · Saved mask projects {masks}",
                         scope=scope,render=_cache_size(render),detection=_cache_size(detection),masks=masks)
        self.cache_overview.setText(message)

    def _show_cache_details(self):
        from kukkiri.cache_inventory import inspect
        from kukkiri.detection_checkpoint import default_dir as detection_dir
        from kukkiri.project_io import run_project_io

        selected, targets = self._cache_inventory_targets()
        if not targets:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Cache and saved masks"))
        dialog.resize(820, 350)
        layout = QVBoxLayout(dialog)
        table = QTableWidget(0, 4, dialog)
        table.setHorizontalHeaderLabels([tr(key) for key in ("File", "Render cache", "Detection cache", "Saved mask projects")])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        table.setColumnWidth(0, 185)
        layout.addWidget(table)
        note = QLabel(dialog)
        note.setWordWrap(True)
        if self.proc is not None:
            note.setText(tr("Wait for restoration to finish before clearing caches."))
        elif not selected:
            note.setText(tr("Select videos in the queue to clear their caches."))
        elif os.environ.get("KUKKIRI_RENDER_CACHE_DIR"):
            note.setText(tr("The configured render cache is shared. Clearing it affects all videos using that folder."))
        else:
            note.setText(tr("Clearing removes cached results and detection progress. Saved mask projects are kept."))
        layout.addWidget(note)
        status = QLabel(dialog)
        status.setWordWrap(True)
        status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=dialog)
        clear = buttons.addButton(tr("Clear render and detection caches"), QDialogButtonBox.ButtonRole.ActionRole)
        refresh = buttons.addButton(tr("Refresh"), QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def reload():
            clear.setEnabled(False)
            try:
                rows = run_project_io(dialog,lambda:inspect(targets),"Reading cache usage…")
            except OSError as error:
                status.setText(str(error))
                return False
            table.setRowCount(len(rows))
            for index, row in enumerate(rows):
                projects = [tr("{file} · {size}",file=mask.path.name,size=_cache_size(mask.size)) +
                            (" · " + tr("In use") if mask.active else "") for mask in row.masks]
                for column, (value, tip) in enumerate((
                        (row.source.name, str(row.source)),
                        (_cache_usage(row.render,"{size} · {count} files"),str(row.render_root)),
                        (_cache_usage(row.detection,"{size} · {count} records"),str(detection_dir(row.source))),
                        ("\n".join(projects) or tr("None"),"\n".join(str(mask.path) for mask in row.masks)))):
                    item = QTableWidgetItem(value)
                    item.setToolTip(tip)
                    table.setItem(index,column,item)
            table.resizeRowsToContents()
            has_cache = any(usage is None or usage.count for row in rows for usage in (row.render,row.detection))
            clear.setEnabled(selected and self.proc is None and has_cache)
            return True

        def clear_and_reload():
            cleared = self._clear_render_cache()
            if reload() and cleared is not None:
                status.setText(tr("Render and detection caches cleared.") if cleared else
                               tr("Some caches could not be cleared. Finish any active scans and check folder permissions, then try again."))

        clear.clicked.connect(clear_and_reload)
        refresh.clicked.connect(reload)
        reload()
        dialog.exec()
        dialog.deleteLater()

    def _cache_report_row(self):
        if self.proc is not None or self.full_frame.isChecked() or self.vr.currentData(): return None
        rows={item.row() for item in self.table.selectedIndexes() if item.row()<len(self.jobs)}
        if len(rows)!=1: return None
        row=next(iter(rows))
        return row if self.jobs[row].mask_project else None

    def _update_cache_report(self):
        self.cache_report_btn.setEnabled(self._cache_report_row() is not None)

    def _check_cache_reuse(self):
        row=self._cache_report_row()
        if row is None: return
        from kukkiri import cache_preflight,mask_review
        from kukkiri.project_io import run_project_io
        from kukkiri.remaster import RemasterConfig
        job=self.jobs[row]
        # Capture the settings and paths before the modal worker starts.
        source,project_path,weights=self._decode_src(job),Path(job.mask_project),Path(self.weights.text())
        try:
            start=_seconds(job.start or "0")
            duration=_seconds(job.duration) if job.duration else None
            ltx=is_ltx(self._version())
            cfg=RemasterConfig(ltx=ltx,ltx_compile=self.compile_ltx.isChecked() if ltx else True,
                               max_pixels=1920*1088 if self.max_1080p.isChecked() else None,
                               max_fps=0. if self.keep_fps.isChecked() else None,
                               mask_padding=self.mask_padding.value(),temporal_smoothing=self.temporal_smoothing.value()/100,
                               small_object_boost=self.small_object_boost.isChecked(),
                               render_cache=self.render_cache.isChecked(),render_cache_gb=self.render_cache_gb.value())
            def check():
                project=mask_review.load(project_path,source)
                return cache_preflight.analyze(project,source,weights,cfg,start_s=start,duration_s=duration)
            report=run_project_io(self,check,"Checking cache reuse…")
            QMessageBox.information(self,tr("Estimated cache reuse"),_cache_report_text(report))
        except Exception as error:
            QMessageBox.warning(self,tr("Check cache reuse"),str(error))

    def _clear_render_cache(self):
        if self.proc is not None: return
        sources=self._cache_clear_sources()
        if not sources: return
        from kukkiri.detection_checkpoint import clear_source_cache
        from kukkiri.render_cache import ClipCache,default_dir as cache_dir
        from kukkiri.project_io import run_project_io
        try:
            roots={os.path.normcase(str(cache_dir(source).absolute())):cache_dir(source) for source in sources}
            detection_sources = {os.path.normcase(str(source.absolute())): source for source in sources}
            budget=int(self.render_cache_gb.value()*2**30)
            def clear():
                errors=False
                for root in roots.values():
                    cache=ClipCache(root,max_bytes=budget)
                    cache.clear()
                    errors=bool(cache.stats.get("errors")) or errors
                for source in detection_sources.values():
                    errors = not clear_source_cache(source) or errors
                return errors
            errors=run_project_io(self,clear,"Clearing render and detection caches…")
            if errors:
                QMessageBox.warning(self,tr("Clear render and detection caches"),tr("Some caches could not be cleared. Finish any active scans and check folder permissions, then try again."))
            else:
                self._status("Render and detection caches cleared.")
                self.log.appendPlainText(tr("Render and detection caches cleared."))
            return not errors
        except Exception as error:
            QMessageBox.warning(self,tr("Clear render and detection caches"),str(error))
            return False
        finally:
            self._refresh_cache_overview()

    def _with_browse(self, edit: QLineEdit, key: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(edit)
        b = QPushButton()
        self._t(b.setText, "Browse")

        def browse():
            d = QFileDialog.getExistingDirectory(self, tr("Choose folder"), edit.text() or str(Path.home()))
            if d:
                edit.setText(d)
                self.settings.setValue(key, d)

        b.clicked.connect(browse)
        if key != "weights":
            edit.textChanged.connect(lambda text: self.settings.setValue(key, text))
        row.addWidget(b)
        return row


    def add_files(self, paths: list[str]) -> None:
        for path in collect_videos(paths):
            if path.suffix.lower() not in VIDEO_EXTS:
                continue
            start,duration=self._load_section(path)
            job = Job(path, start, duration)
            saved_masks = self._load_mask_project(path) or path.with_suffix(".kukkiri-masks.json")
            if saved_masks.exists():
                job.mask_project = saved_masks
                self.full_frame.setChecked(False)
            self.jobs.append(job)
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, text in enumerate([path.name, "", _section_text(job), tr(job.status), "", "", ""]):
                self.table.setItem(r, c, QTableWidgetItem(text))
            if job.mask_project:
                self.table.item(r, 0).setToolTip(f"{tr('Reviewed masks')}: {job.mask_project}")
                self.log.appendPlainText(f"{tr('Reviewed masks')}: {job.mask_project}")
            self._trim_button(r, job)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            self.table.setCellWidget(r, _PROGRESS, bar)
            self._prepare_source(job)
        self._restore_cache_controls()
        self._refresh_cache_overview()

    def _decode_src(self, job):
        """The file this job's editor, detection and restoration read."""
        if job.read_src is None:
            return job.src
        from kukkiri.working_source import decode_source
        return decode_source(job.src, job.mask_project)

    def _prepare_source(self, job):
        """Check a newly added video for damage; repair it into a working copy if needed.

        Damaged videos (missing or overlapping frames) are numbered differently
        by the editor, detection and restoration decoders, which displaces masks.
        One constant-frame-rate copy gives all three the same frames.
        """
        from kukkiri import working_source
        if os.environ.get("KUKKIRI_SOURCE_CHECK", "1") == "0":
            return
        if working_source.existing(job.src) is not None:
            job.read_src = working_source.copy_path(job.src)
            return
        if self._prepare_pool is None:
            self._prepare_pool = ThreadPoolExecutor(1, thread_name_prefix="source-check")
        state = {"progress": None, "result": None}
        self._set(self.jobs.index(job), "Checking video", 0, "", "")

        def progress(fraction):
            state["progress"] = fraction

        def work():
            try:
                state["result"] = ("ok", *working_source.ensure(
                    job.src, progress=progress, cancel=lambda: job not in self.jobs or self._closing))
            except Exception as error:
                state["result"] = ("error", type(error).__name__, str(error).splitlines()[0][:200] if str(error) else "")

        self._prepare_pool.submit(work)
        timer = QTimer(self)

        def poll():
            if job not in self.jobs:
                if state["result"] is not None: timer.stop()
                return
            row = self.jobs.index(job)
            if state["result"] is None:
                if state["progress"] is not None:
                    if job.status != "Repairing video": self._set(row, "Repairing video")
                    self._set(row, pct=100*state["progress"])
                return
            timer.stop()
            kind, *rest = state["result"]
            if kind == "ok":
                path, health = rest
                if path != job.src:
                    job.read_src = path
                    reason = health.summary() if health is not None else ""
                    self.log.appendPlainText(f"{job.src.name}: {tr('Damaged video ({reason}); using a repaired working copy so masks stay on the right frames.', reason=reason)}")
                    if job.mask_project and self._decode_src(job) == job.src:
                        self.log.appendPlainText(f"{job.src.name}: {tr('Its existing masks were made on the damaged file and stay on it; detect again to use the repaired copy.')}")
                elif health is not None and health.unreadable:
                    self.log.appendPlainText(f"{job.src.name}: {tr('The video could not be read for a damage check.')}")
            else:
                self.log.appendPlainText(f"{job.src.name}: {tr('Could not repair the video: {error}', error=' '.join(rest).strip())}")
            self._set(row, "Waiting", 0, "", "")

        timer.timeout.connect(poll)
        timer.start(250)

    def _remember_mask_project(self,job):
        if not job.mask_project: return
        try:
            stamp=job.src.stat()
            key=_section_key(job.src).replace("sections/","mask_projects/",1)
            self.settings.setValue(key,json.dumps({"size":stamp.st_size,"mtime_ns":stamp.st_mtime_ns,"path":str(job.mask_project.resolve())}))
            self.settings.sync()
        except OSError: pass

    def _load_mask_project(self,source):
        try:
            key=_section_key(source).replace("sections/","mask_projects/",1)
            saved=json.loads(self.settings.value(key,"") or "{}")
            stamp=source.stat()
            path=Path(saved.get("path",""))
            if saved.get("size")==stamp.st_size and saved.get("mtime_ns")==stamp.st_mtime_ns and path.is_file(): return path
        except (OSError,ValueError,TypeError): pass
        return None

    def set_section(self, row: int, start: str, duration: str) -> None:
        job = self.jobs[row]
        job.start, job.duration = _section_times(start,duration)
        key=_section_key(job.src)
        if not (job.start or job.duration):
            self.settings.remove(key)
        else:
            try:
                stat=job.src.stat()
                self.settings.setValue(key,json.dumps({"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,
                                                       "start":job.start,"duration":job.duration}))
            except OSError:
                pass
        self.settings.sync()
        self.table.item(row, _SECTION).setText(_section_text(job))
        self._update_requeue()

    def _load_section(self, source):
        try:
            saved=json.loads(self.settings.value(_section_key(source),"") or "{}")
            stat=source.stat()
            if saved.get("size")==stat.st_size and saved.get("mtime_ns")==stat.st_mtime_ns:
                return _section_times(saved["start"],saved["duration"])
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            pass
        return "",""

    def _clear_selected_cuts(self):
        if self.proc is not None:
            return
        rows=sorted({i.row() for i in self.table.selectedIndexes()})
        changed=False
        for row in rows:
            if self.jobs[row].start or self.jobs[row].duration:
                self.set_section(row,"","")
                self._set(row,"Waiting",0,"","")
                changed=True
        if changed:
            self._status("Cuts cleared and saved defaults removed. Press Start to export the full video.")
        self._update_requeue()

    def _edit_section(self, job: Job) -> None:
        if job.status != "Waiting":
            return
        d = SectionDialog(self, job)
        if d.exec() == QDialog.DialogCode.Accepted and job in self.jobs:
            self.set_section(self.jobs.index(job), d.start.text(), d.duration.text())

    def _last_folder(self) -> str:
        last = self.settings.value("last_folder", "") or ""
        return last if last and Path(last).is_dir() else str(Path.home())

    def _review_masks(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        if len(rows) != 1:
            QMessageBox.information(self, "kukkiri", tr("Select one video to review its masks"))
            return
        row, job = rows[0], self.jobs[rows[0]]
        if job.status in PREPARING:
            QMessageBox.information(self, "kukkiri", tr("This video is being checked for damage. Review it when the check finishes."))
            return
        if row == self.current and self.proc is not None:
            QMessageBox.information(self, "kukkiri", tr("The current restoration keeps running. Review this video after it finishes."))
            return
        if self.vr.currentData():
            QMessageBox.information(self, "kukkiri", tr("Mask projects currently support flat video; set VR video to No."))
            return
        try:
            from kukkiri.mask_editor import MaskReviewDialog

            dialog = MaskReviewDialog(self, job.src, project_path=job.mask_project, weights=self.weights.text(),
                                      read_src=self._decode_src(job),
                                      model=self.model.currentData(), sensitivity=self.sensitivity.currentData(),
                                      threshold=self.confidence.value() if self.custom_confidence.isChecked() else None,
                                      temporal_smoothing=self.temporal_smoothing.value()/100,
                                      detector_backend=self.detector_controls.backend.currentData(),
                                      detector_weights=self.detector_controls.weights.text(),
                                      mask_padding=self.mask_padding.value(),
                                      processing_max_pixels=1920*1088 if self.max_1080p.isChecked() else None,
                                      render_options=self._review_render_options() if self.proc is None else None,
                                      gap=self.gap.value(), gpu=max(0, self._gpu()), can_detect=self.proc is None,
                                      start_s=_seconds(job.start or "0"),
                                      duration_s=_seconds(job.duration) if job.duration else None)
            result=dialog.exec()
            if hasattr(dialog,"detector_controls"):
                selected=dialog.detector_controls.backend.currentData()
                self.detector_controls.backend.setCurrentIndex(self.detector_controls.backend.findData(selected))
                self.detector_controls.weights.setText(dialog.detector_controls.weights.text())
            if result == QDialog.DialogCode.Accepted:
                if hasattr(dialog,"mask_padding"): self.mask_padding.setValue(dialog.mask_padding.value())
                job.mask_project = dialog.project_path
                self._remember_mask_project(job)
                self._update_cache_report()
                self.full_frame.setChecked(False)
                self.table.item(row, 0).setToolTip(f"{tr('Reviewed masks')}: {job.mask_project}")
                if job.status != "Waiting":
                    self._set(row, "Waiting", 0, "", "")
                self.log.appendPlainText(f"{tr('Reviewed masks')}: {job.mask_project}")
                if hasattr(dialog, "project"):
                    from kukkiri.mask_review import fingerprint
                    saved=getattr(dialog,"saved_fingerprint",None) or fingerprint(dialog.project)
                    self._log_full(f"reviewed masks saved: {saved}; "
                                   f"{len(dialog.project['regions'])} regions")
            dialog.deleteLater()
        except Exception as e:
            QMessageBox.warning(self, tr("Review masks"), str(e))
        finally:
            self._refresh_cache_overview()

    def _review_render_options(self):
        """Freeze the active export controls for an editor review subprocess."""
        args=['--weights',self.weights.text(),'--model',self.model.currentData(),
              '--temporal-smoothing',str(self.temporal_smoothing.value()/100),
              '--render-cache-gb',str(self.render_cache_gb.value())]
        if not self.render_cache.isChecked(): args.append('--no-render-cache')
        if self.small_object_boost.isChecked(): args.append('--small-object-boost')
        if not self.compile_ltx.isChecked(): args.append('--no-ltx-compile')
        if self.max_1080p.isChecked(): args.append('--max-1080p')
        if self.keep_fps.isChecked(): args.append('--keep-fps')
        if self.codec.currentData()!='h264': args+=['--codec',self.codec.currentData()]
        if self.quality.currentData()!='same': args+=['--quality',self.quality.currentData()]
        for flag,box in (('--gpu-memory',self.gpu_memory),('--ram',self.ram_limit),('--gpu-time',self.gpu_time)):
            if box.currentData() and not (MAC and flag!='--ram'): args += [flag,box.currentData()]
        # A review is one continuous timeline so final frames can be followed
        # in order. Multi-GPU split exports remain available in the main queue.
        if len(self.gpus)>1: args+=['--gpu',str(max(0,self._gpu()))]
        return args

    def _pick_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Add videos"), self._last_folder(), f"{tr('Videos')} ({exts})")
        if files:
            self.settings.setValue("last_folder", str(Path(files[0]).parent))
        self.add_files(files)

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, tr("Add a folder of videos"), self._last_folder())
        if d:
            self.settings.setValue("last_folder", str(Path(d).parent))
            self.add_files([d])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([u.toLocalFile() for u in e.mimeData().urls()])

    def _trim_button(self, row: int, job: Job) -> None:
        trim = QToolButton()
        trim.setText("✂")
        trim.setToolTip(tr("Restore only part of this video"))
        trim.clicked.connect(lambda _=False, j=job: self._edit_section(j))
        trim.setEnabled(job.status == "Waiting")
        self.table.setCellWidget(row, _TRIM, trim)

    def _move_selected(self, step: int) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=step > 0)
        if not rows or not 0 <= rows[0] + step < len(self.jobs):
            return
        for r in rows:
            self._swap_rows(r, r + step)
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for r in rows:
            self.table.selectRow(r + step)
        self.table.setSelectionMode(mode)

    def _swap_rows(self, a: int, b: int) -> None:
        self.jobs[a], self.jobs[b] = self.jobs[b], self.jobs[a]
        for c in range(len(COLS)):
            if c in (_TRIM, _PROGRESS):
                continue
            item_a, item_b = self.table.takeItem(a, c), self.table.takeItem(b, c)
            self.table.setItem(a, c, item_b)
            self.table.setItem(b, c, item_a)
        bar_a, bar_b = self.table.cellWidget(a, _PROGRESS), self.table.cellWidget(b, _PROGRESS)
        value_a, value_b = bar_a.value(), bar_b.value()
        for bar, value in ((bar_a, value_b), (bar_b, value_a)):
            bar.reset() if value < bar.minimum() else bar.setValue(value)
        self._trim_button(a, self.jobs[a])
        self._trim_button(b, self.jobs[b])
        if self.current in (a, b):
            self.current = b if self.current == a else a

    def _remove_selected(self) -> None:
        import shutil

        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            if r == self.current:
                continue
            job = self.jobs[r]
            if job.status == "Stopped" and job.output:
                from kukkiri.split import JobBusy, _lock, _unlock

                try:
                    held = _lock(job_dir(job.output))
                except (JobBusy, OSError):
                    held = None
                if held is not None:
                    try:
                        shutil.rmtree(job_dir(job.output), ignore_errors=True)
                        _remove_partial(job.output)
                    finally:
                        _unlock(job_dir(job.output), held)
            self.table.removeRow(r)
            del self.jobs[r]
            if self.current is not None and r < self.current:
                self.current -= 1
        self._update_requeue()

    def _requeue_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedIndexes()
                       if i.row() < len(self.jobs) and self.jobs[i.row()].status == "Done"})

    def _update_requeue(self) -> None:
        self._restore_cache_controls()
        self._refresh_cache_overview()
        self.requeue_btn.setEnabled(self.proc is None and bool(self._requeue_rows()))
        rows={i.row() for i in self.table.selectedIndexes() if i.row()<len(self.jobs)}
        self.clear_cut_btn.setEnabled(self.proc is None and any(self.jobs[i].start or self.jobs[i].duration for i in rows))

    def _requeue_selected(self) -> None:
        if self.proc is not None:
            return
        rows = self._requeue_rows()
        for row in rows:
            self._set(row, "Waiting", 0, "", "")
        if rows:
            self._status("Queued again. Adjust settings, then press Start. Cut ranges and reviewed masks are kept.")
        self._update_requeue()

    def _set(self, row: int, status: str | None = None, pct: float | None = None, eta: str | None = None,
             speed: str | None = None, **status_args) -> None:
        if status is not None:
            job = self.jobs[row]
            job.status, job.status_args = status, status_args or None
            self.table.item(row, _STATUS).setText(tr(status, **status_args))
            self.table.cellWidget(row, _TRIM).setEnabled(status == "Waiting")
        if pct is not None:
            self.table.cellWidget(row, _PROGRESS).setValue(int(pct * 10))
        if eta is not None:
            self.table.item(row, _ETA).setText(eta)
        if speed is not None:
            self.table.item(row, _SPEED).setText(speed)
        self._update_requeue()


    def _start_queue(self) -> None:
        if (self.full_frame.isChecked() or self.vr.currentData()) and any(j.mask_project and j.status != "Done" for j in self.jobs):
            QMessageBox.warning(self, "kukkiri", tr("Reviewed masks use region restoration. Turn off whole-picture mode and VR."))
            return
        weights = Path(self.weights.text())
        if missing(weights, self._version()):
            msg = tr("kukkiri needs the {model} model weights (about {size}). Download them now into\n{weights}?",
                     model=self.model.currentData(), weights=weights, size=download_size(self._version(), weights))
            if QMessageBox.question(self, "kukkiri", msg) != QMessageBox.StandardButton.Yes:
                return
        for i, j in enumerate(self.jobs):
            if j.status not in ("Waiting", "Stopped", "Done", *PREPARING):
                self._set(i, "Waiting", 0, "", "")
        self.run_btn.setEnabled(False)
        self.cancelled = False
        self._status(self._hint)
        self._next()

    def _next(self) -> None:
        waiting = [i for i, j in enumerate(self.jobs) if j.status in ("Waiting", "Stopped")]
        self.current = waiting[0] if waiting and not self.cancelled else None
        if self.current is None:
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.pause_btn.setEnabled(False)
            self._status("Stopped." if self.cancelled else "Queue finished.")
            self._update_requeue()
            return
        job = self.jobs[self.current]
        outdir = Path(self.outdir.text()) if self.outdir.text() else job.src.parent
        model = self.model.currentData()
        job.output = outdir / _output_name(job, model)
        n = 2
        while job.output.exists():
            job.output = outdir / _output_name(job, model).replace(".mp4", f" ({n}).mp4")
            n += 1
        args = ["-m", "kukkiri", "restore", str(self._decode_src(job)), "-o", str(job.output), "--weights", self.weights.text(),
                "--model", model]
        if job.mask_project:
            args += ["--mask-project", str(job.mask_project)]
        if self.full_frame.isChecked():
            args.append("--full-frame")
        elif is_ltx(version_of(model)) and not self.compile_ltx.isChecked():
            args.append("--no-ltx-compile")
        if self.previews.isChecked():
            args.append("--previews")
        if self.temporal_smoothing.value():
            args += ["--temporal-smoothing", str(self.temporal_smoothing.value() / 100)]
        if self.small_object_boost.isChecked(): args.append('--small-object-boost')
        if not self.full_frame.isChecked() and not self.vr.currentData():
            if not self.render_cache.isChecked(): args.append("--no-render-cache")
            if self.render_cache_gb.value()!=10.:
                args += ["--render-cache-gb",str(self.render_cache_gb.value())]
            if job.mask_project and self.render_cache.isChecked():
                if not self.checkpoint.isChecked(): args.append("--no-checkpoints")
                if self.checkpoint_seconds.value()!=120:
                    args += ["--checkpoint-seconds",str(self.checkpoint_seconds.value())]
        if not self.full_frame.isChecked():
            if not job.mask_project and not self.vr.currentData(): args += self.detector_controls.arguments()
            if self.custom_confidence.isChecked():
                args += ["--threshold", str(self.confidence.value())]
            elif self.sensitivity.currentData() != "normal":
                args += ["--sensitivity", self.sensitivity.currentData()]
            for flag, box, default in (("--gap", self.gap, 6), ("--min-track-length", self.min_track_length, 2),
                                        ("--mask-padding", self.mask_padding, 0)):
                if box.value() != default:
                    args += [flag, str(box.value())]
        if self.max_1080p.isChecked():
            args.append("--max-1080p")
        if self.skip_check.isChecked() and not self.full_frame.isChecked():
            args.append("--skip-check")
        if self.keep_fps.isChecked():
            args.append("--keep-fps")
        if self.vr.currentData() and not MAC:
            args += ["--vr", "sbs"] + (["--vr-lens", "fisheye"] if self.vr.currentData() == "sbs-fisheye" else [])
        args += self._gpu_args()
        if self.codec.currentData() != "h264":
            args += ["--codec", self.codec.currentData()]
        if self.quality.currentData() != "same":
            args += ["--quality", self.quality.currentData()]
        for flag, box in (("--gpu-memory", self.gpu_memory), ("--ram", self.ram_limit), ("--gpu-time", self.gpu_time)):
            if box.currentData() and not (MAC and flag != "--ram"):
                args += [flag, box.currentData()]
        if job.start:
            args += ["--start", job.start]
        if job.duration:
            args += ["--duration", job.duration]
        self._partial = ""
        self._skip_reason = ""
        self._done = False
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONWARNINGS", "ignore")
        env.insert("KUKKIRI_KEEP_PART", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._log_stage, self._log_held = None, None
        self._log_full(f"--- {job.src.name} -> {job.output}")
        self._log_full("$ kukkiri " + " ".join(args[2:] if args[:2] == ["-m", "kukkiri"] else args))
        self.log.appendPlainText(f"--- {job.src.name} -> {job.output}")
        self._set(self.current, "Starting", 0, "", "")
        self.cancel_btn.setEnabled(True)
        self.pause_btn.setEnabled(True)
        self.proc.start(os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable), args)

    def _read(self) -> None:
        text = self._partial + bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        parts = re.split(r"[\r\n]", text)
        self._partial = parts.pop()
        for line in (q for p in parts for q in split_progress(p.strip())):
            if not line:
                continue
            m = _PROGRESS_RE.match(line)
            if not m:
                if getattr(self, "_log_held", None):
                    self._log_full(self._log_held)
                    self._log_held = None
                self._log_full(line)
            if m:
                stage, pct, eta, fps = m.group(1), float(m.group(2)), m.group(3), m.group(4)
                now = time.monotonic()
                if stage != self._log_stage or now - self._log_tick >= 120:
                    self._log_stage, self._log_tick, self._log_held = stage, now, None
                    self._log_full(line)
                else:
                    self._log_held = line
                label = {"remaster": "Restoring", "remux": "Finishing", "preparing": "Preparing",
                         "download": "Downloading weights", "detect": "Finding mosaics",
                         "ltx": "Restoring with LTX"}.get(stage, stage)
                left = "{n} min (this pass)" if "in this pass" in line else "{n} min"
                self._set(self.current, label, pct, tr(left, n=f"{float(eta):.1f}") if eta else "",
                          f"{fps} fps" if fps else "")
                continue
            if line.startswith("done:"):
                self._done = True
            elif line.startswith("skipped:"):
                self._skip_reason = line[len("skipped:"):].strip()
            elif line.startswith("check:"):
                self._set(self.current, "Checking")
            elif line.startswith("cutting"):
                self._set(self.current, "Cutting section")
            elif line.startswith(("preparing: ", "ltx: ")):
                self._set(self.current, line.split(": ", 1)[1])
            if not _NOISE_RE.search(line) and not _LOG_NOISE_RE.search(line):
                self.log.appendPlainText(line)

    def _finished(self, code: int, _status) -> None:
        self.pause_btn.blockSignals(True)
        self.pause_btn.setChecked(False)
        self.pause_btn.setText(tr("Pause"))
        self.pause_btn.blockSignals(False)
        row, job = self.current, self.jobs[self.current]
        if getattr(self, "_log_held", None):
            self._log_full(self._log_held)
            self._log_held = None
        self._log_full(f"(exit code {code}{f' = 0x{code & 0xFFFFFFFF:08X}' if code < 0 or code > 255 else ''})")
        self._end_watch(row, done=(code == 0 or self._done) and not (self.cancelled and not self._done))
        if self.cancelled and not self._done:
            self._set(row, "Stopped", 0, "", "")
            if job.output and job.output.exists():
                job.output.unlink()
            _remove_partial(job.output)
        elif code == 0 or self._done:
            self._set(row, "Done", 100, "", "")
        elif code == 2:
            reason = self._skip_reason.split("(")[0].strip() or "nothing to restore"
            self._set(row, "Skipped: {reason}", 0, "", "", reason=tr(reason))
        else:
            self._set(row, "Failed (exit {code}), see log", None, "", "", code=code)
            if code != BUSY_EXIT:
                _remove_partial(job.output)
        self.proc = None
        self._refresh_cache_overview()
        self._next()

    def _restore_tree(self):
        try:
            import psutil

            root = psutil.Process(int(self.proc.processId()))
            return [root, *root.children(recursive=True)]
        except Exception:
            return []

    def _pause(self, on: bool) -> None:
        if self.proc is None:
            return
        tree = self._restore_tree()
        if not tree:
            self.pause_btn.blockSignals(True)
            self.pause_btn.setChecked(False)
            self.pause_btn.blockSignals(False)
            return
        for p in tree:
            try:
                p.suspend() if on else p.resume()
            except Exception:
                pass
        self.pause_btn.setText(tr("Resume") if on else tr("Pause"))
        self._status("Paused." if on else "Restoring.")
        self._log_full("paused" if on else "resumed")
        if self.current is not None and on:
            self._set(self.current, "Paused")

    def _cancel(self) -> None:
        if self.proc is None:
            return
        if self.pause_btn.isChecked():
            self._pause(False)
        self.cancelled = True
        self.proc.terminate()
        if not self.proc.waitForFinished(5000):
            self.proc.kill()

    def _open_output(self, row: int, col: int) -> None:
        if col == _TRIM:
            return
        if row == self.current and self.proc is not None:
            self._watch(row)
            return
        out = self.jobs[row].output
        if out and out.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def _watchable(self, row: int | None) -> Path | None:
        from kukkiri.watch import FragmentIndex, playlist_path

        if row is None or row != self.current or self.proc is None or not self.jobs[row].output:
            return None
        part = partial_path(self.jobs[row].output)
        if self._watch_index is None or self._watch_index.part != part:
            self._watch_index = FragmentIndex(part)
        if not part.exists():
            return None
        playlist = playlist_path(part)
        try:
            return playlist if self._watch_index.write(playlist) else None
        except OSError:
            return None

    def _update_watch(self) -> None:
        self.watch_btn.setEnabled(self._watchable(self.current) is not None)
        tip = tr("Play the video being restored while it is restored, in VLC")
        gpu = self._gpu()
        gbs = [gb for i, _, gb in self.gpus if gpu in (i, ALL_GPUS)]
        limit = self.gpu_memory.currentData()
        if gbs and limit:
            gbs = [min(gb, float(limit)) for gb in gbs]
        if is_ltx(version_of(self.model.currentData())) and gbs and min(gbs) < STAGED_LTX_BIG_GB:
            tip += "\n" + tr("With kiyo-ltx on a GPU with less than 15 GB of memory (20 GB for videos above 1080p) the "
                             "video is restored in passes and written in the last one: Watch turns on near the end.")
        if self.watch_btn.toolTip() != tip:
            self.watch_btn.setToolTip(tip)

    def _end_watch(self, row: int, done: bool) -> None:
        from kukkiri.watch import playlist_path

        job, index, self._watch_index = self.jobs[row], self._watch_index, None
        self._clean_leftovers()
        if not job.output:
            return
        part = partial_path(job.output)
        playlist = playlist_path(part)
        files = [part, playlist, playlist.with_name(playlist.name + ".tmp")]
        if done and id(job) in self._watched and index is not None and index.part == part and part.exists():
            index.write(playlist, finished=True)
            self._leftovers += files
            return
        self._leftovers += files
        self._clean_leftovers()

    def _clean_leftovers(self) -> None:
        keep = []
        for p in self._leftovers:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                keep.append(p)
        self._leftovers = keep

    def _watch(self, row: int | None) -> None:
        part = self._watchable(row)
        if part is None:
            return
        self._watched.add(id(self.jobs[row]))
        player = find_player()
        if player is None:
            QMessageBox.information(self, "kukkiri", tr(
                "To watch a video while it is restored, install VLC (videolan.org): kukkiri opens it there and it keeps "
                "playing as the restore goes on. The finished video plays in any player."))
            return
        QProcess.startDetached(player[0], player[1:] + [str(part)])

    def closeEvent(self, e):
        if self.proc is not None:
            if QMessageBox.question(self, "kukkiri", tr("A video is still being restored. Stop it and quit?")) != (
                QMessageBox.StandardButton.Yes
            ):
                e.ignore()
                return
            self._cancel()
        self._clean_leftovers()
        self._cache_poll.stop()
        if self._cache_pool is not None:
            self._cache_pool.shutdown(wait=False, cancel_futures=True)
        self._closing = True  # Stops a working-copy build; its partial file is removed.
        if self._prepare_pool is not None:
            self._prepare_pool.shutdown(wait=False, cancel_futures=True)
        self._timer.stop(); self.meters.close()
        e.accept()


def main() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("kukkiri.app")
    if MAC:
        os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    app = QApplication(sys.argv)
    app.setApplicationName("kukkiri")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    win = MainWindow()
    win.add_files(sys.argv[1:])
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
