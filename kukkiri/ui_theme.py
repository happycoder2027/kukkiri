"""Shared look for every kukkiri window: colour tokens, the application stylesheet and painter colours.

Widgets opt into roles with ``setObjectName`` (``primary``, ``danger``, ``ghost``, ``bar``, ``panel`` …)
or the ``role`` property on labels (``title``, ``heading``, ``muted``, ``hint``, ``chip``), so no window
needs its own ``setStyleSheet`` calls.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

MODES = ("dark", "light", "system")

THEMES = {
    "dark": dict(
        bg="#121418", panel="#16191D", surface="#1C1F24", raised="#22262C", hover="#262B32",
        border="#2C3138", divider="#22262C", text="#E7E9EC", text2="#C4C9D0", muted="#8B929C",
        faint="#6F7680", accent="#2F6BEB", accent_hover="#3D78F5", on_accent="#FFFFFF",
        selection="#1F2630", success="#3FB97A", success_text="#7FD6A4", success_bg="#163324",
        warning="#E8A23A", warning_text="#F2B865", warning_bg="#3A2A12", danger="#E5534B",
        danger_text="#FF8C82", danger_border="#5A2E2E", viewer="#0B0C0E", code="#0E1013",
        mask="#FF8A3D", mark_a="#38B6FF", mark_b="#D76BFF", chevron="dark"),
    "light": dict(
        bg="#F4F5F7", panel="#FFFFFF", surface="#FFFFFF", raised="#F0F2F5", hover="#E9ECF0",
        border="#D5D9DF", divider="#E4E7EB", text="#1B1F24", text2="#3A414B", muted="#5F6773",
        faint="#8A919B", accent="#2F6BEB", accent_hover="#2559C9", on_accent="#FFFFFF",
        selection="#E3ECFD", success="#1F8A50", success_text="#1F7A47", success_bg="#E0F3E8",
        warning="#B26B00", warning_text="#8A5300", warning_bg="#FBEFD9", danger="#C93A32",
        danger_text="#B3302A", danger_border="#EBC2BF", viewer="#1A1C20", code="#F7F8FA",
        mask="#E86A1A", mark_a="#0A84D6", mark_b="#A13BD1", chevron="light"),
}

_ICONS = Path(__file__).resolve().parent / "ui_icons"
_active = dict(THEMES["dark"])
_active_mode = "dark"


def resolve_mode(mode: str | None, app: QApplication | None = None) -> str:
    """Map a saved preference (dark/light/system) to a concrete palette name."""
    if mode in ("dark", "light"):
        return mode
    if mode == "system" and app is not None:
        return "dark" if app.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"
    return "dark"


def tokens() -> dict:
    """The active colour tokens (hex strings)."""
    return _active


def color(name: str) -> QColor:
    return QColor(_active[name])


def active_mode() -> str:
    return _active_mode


def _icon(name: str) -> str:
    return (_ICONS / name).as_posix()


_QSS = """
* {{ outline: none; }}
QWidget {{ color: {text}; font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC",
    "Helvetica Neue", Arial, sans-serif; font-size: 10pt; }}
QWidget:disabled {{ color: {faint}; }}
QMainWindow, QDialog, QMessageBox, QFileDialog {{ background: {bg}; }}
QWidget#bar, QWidget#panel, QStatusBar {{ background: {panel}; }}
QWidget#viewer {{ background: {viewer}; }}
QFrame#divider {{ background: {divider}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#vdivider {{ background: {divider}; border: none; max-width: 1px; min-width: 1px; }}

QLabel {{ background: transparent; }}
QLabel[role="title"] {{ font-size: 13pt; font-weight: 600; }}
QLabel[role="heading"] {{ font-size: 10.5pt; font-weight: 600; }}
QLabel[role="eyebrow"] {{ color: {muted}; font-size: 8.5pt; font-weight: 600; letter-spacing: 0.5px; }}
QLabel[role="muted"] {{ color: {muted}; }}
QLabel[role="hint"] {{ color: {muted}; font-size: 9pt; }}
QLabel[role="mono"] {{ color: {text2}; font-family: "Cascadia Mono", Consolas, "SF Mono", Menlo, monospace; font-size: 9pt; }}
QLabel[role="warning"] {{ color: {warning_text}; }}
QLabel[role="success"] {{ color: {success_text}; }}
QLabel[role="brand"] {{ font-size: 12pt; font-weight: 700; }}

QPushButton {{ background: {raised}; color: {text}; border: 1px solid {border}; border-radius: 8px;
    padding: 6px 14px; font-weight: 600; min-height: 18px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:pressed {{ background: {selection}; }}
QPushButton:checked {{ background: {selection}; border-color: {accent}; }}
QPushButton:disabled {{ color: {faint}; background: transparent; border-color: {divider}; }}
QPushButton#primary {{ background: {accent}; border-color: {accent}; color: {on_accent}; }}
QPushButton#primary:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton#primary:disabled {{ background: {raised}; border-color: {raised}; color: {faint}; }}
QPushButton#danger {{ color: {danger_text}; border-color: {danger_border}; }}
QPushButton#danger:disabled {{ color: {faint}; border-color: {divider}; }}
QPushButton#ghost, QPushButton:flat {{ background: transparent; border-color: transparent; color: {text2}; }}
QPushButton#ghost:hover, QPushButton:flat:hover {{ background: {hover}; color: {text}; }}
QPushButton#ghost:checked, QPushButton:flat:checked {{ background: {selection}; color: {text}; border-color: transparent; }}
QPushButton#link {{ background: transparent; border: none; color: {accent}; padding: 2px 0; font-weight: 500; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}
QPushButton#nav {{ background: transparent; border: none; border-radius: 7px; color: {muted}; padding: 7px 12px;
    text-align: left; font-weight: 500; }}
QPushButton#nav:hover {{ background: {hover}; color: {text}; }}
QPushButton#nav:checked {{ background: {selection}; color: {text}; font-weight: 600; }}
QPushButton#step {{ border-radius: 15px; padding: 5px 14px; font-weight: 600; color: {muted};
    background: transparent; }}
QPushButton#step:checked {{ color: {text}; border-color: {accent}; background: {selection}; }}
QPushButton#step:hover {{ color: {text}; }}

QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 4px 8px; color: {text2}; }}
QToolButton:hover {{ background: {hover}; color: {text}; }}
QToolButton:checked {{ background: {accent}; color: {on_accent}; }}
QToolButton:disabled {{ color: {faint}; }}
QToolButton#tool {{ min-width: 38px; max-width: 38px; min-height: 38px; max-height: 38px; padding: 0;
    font-size: 12pt; font-weight: 600; border-radius: 9px; }}
QToolButton#outlined {{ border-color: {border}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}

QLineEdit, QAbstractSpinBox, QComboBox {{ background: {surface}; color: {text}; border: 1px solid {border};
    border-radius: 7px; padding: 5px 9px; min-height: 18px; selection-background-color: {accent};
    selection-color: {on_accent}; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{ border-color: {faint}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ color: {faint}; background: {bg};
    border-color: {divider}; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ border: none; width: 24px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url("{chevron_down}"); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {raised}; border: 1px solid {border}; border-radius: 8px; padding: 4px;
    selection-background-color: {selection}; selection-color: {text}; outline: none; }}
QAbstractSpinBox {{ padding-right: 22px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; width: 20px; background: transparent;
    subcontrol-origin: border; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; margin-top: 2px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; margin-bottom: 2px; }}
QAbstractSpinBox::up-arrow {{ image: url("{chevron_up}"); width: 9px; height: 9px; }}
QAbstractSpinBox::down-arrow {{ image: url("{chevron_down}"); width: 9px; height: 9px; }}

QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {faint}; border-radius: 4px; background: {surface}; }}
QCheckBox::indicator:hover {{ border-color: {text2}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{check}"); }}
QCheckBox::indicator:disabled {{ border-color: {divider}; background: {bg}; }}
QCheckBox::indicator:checked:disabled {{ background: {border}; border-color: {border}; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {faint}; border-radius: 8px; background: {surface}; }}
QRadioButton::indicator:checked {{ border: 4px solid {accent}; background: {on_accent}; }}

QGroupBox {{ background: {surface}; border: 1px solid {divider}; border-radius: 10px; margin-top: 22px;
    padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 2px;
    color: {text}; font-weight: 600; padding: 0 2px; background: transparent; }}

QTableWidget, QTableView, QListWidget, QListView, QTreeView {{ background: {surface}; alternate-background-color: {surface};
    border: 1px solid {divider}; border-radius: 10px; gridline-color: {divider}; selection-background-color: {selection};
    selection-color: {text}; }}
QTableView::item {{ padding: 4px 8px; border-bottom: 1px solid {divider}; }}
QTableView::item:selected {{ background: {selection}; color: {text}; }}
QListView::item {{ padding: 5px 8px; border-radius: 6px; }}
QListView::item:hover {{ background: {hover}; }}
QListView::item:selected {{ background: {selection}; color: {text}; }}
QHeaderView {{ background: transparent; border: none; }}
QHeaderView::section {{ background: {surface}; color: {muted}; border: none; border-bottom: 1px solid {divider};
    padding: 8px; font-size: 8.5pt; font-weight: 600; }}
QTableCornerButton::section {{ background: {surface}; border: none; }}

QProgressBar {{ background: {raised}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; margin: 0 8px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}

QPlainTextEdit, QTextEdit, QTextBrowser {{ background: {surface}; border: 1px solid {divider}; border-radius: 8px; padding: 4px; }}
QPlainTextEdit#log {{ background: {code}; color: {text2}; border: none; border-radius: 0; padding: 8px 16px;
    font-family: "Cascadia Mono", Consolas, "SF Mono", Menlo, monospace; font-size: 9pt; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 6px 12px; margin-right: 2px; border-radius: 7px;
    font-weight: 600; }}
QTabBar::tab:hover {{ color: {text}; background: {hover}; }}
QTabBar::tab:selected {{ color: {text}; background: {selection}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {border}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {faint}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSlider::groove:horizontal {{ height: 4px; background: {raised}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {text}; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; }}

QSplitter::handle {{ background: {divider}; }}
QSplitter::handle:hover {{ background: {accent}; }}

QMenu {{ background: {raised}; border: 1px solid {border}; border-radius: 9px; padding: 5px; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 6px; background: transparent; }}
QMenu::item:selected {{ background: {hover}; }}
QMenu::item:disabled {{ color: {faint}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 4px 6px; }}

QToolTip {{ background: {raised}; color: {text}; border: 1px solid {border}; border-radius: 6px; padding: 6px 8px; }}
QStatusBar {{ color: {muted}; border-top: 1px solid {divider}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {muted}; }}
QMessageBox {{ background: {bg}; }}
QDialogButtonBox QPushButton {{ min-width: 72px; }}
"""


def stylesheet(name: str) -> str:
    t = THEMES[name]
    return _QSS.format(**t, check=_icon("check.svg"), chevron_down=_icon(f"chevron-down-{t['chevron']}.svg"),
                       chevron_up=_icon(f"chevron-up-{t['chevron']}.svg"))


def apply_theme(app: QApplication, mode: str | None = None) -> str:
    """Style the whole application. ``mode`` is dark, light or system; returns the palette used."""
    global _active_mode
    from kukkiri.ui_controls import install_wheel_guard

    install_wheel_guard(app)
    name = resolve_mode(mode, app)
    _active.clear()
    _active.update(THEMES[name])
    _active_mode = name
    app.setStyle("Fusion")
    pal = app.palette()
    t = _active
    for role, key in ((QPalette.ColorRole.Window, "bg"), (QPalette.ColorRole.Base, "surface"),
                      (QPalette.ColorRole.AlternateBase, "raised"), (QPalette.ColorRole.Text, "text"),
                      (QPalette.ColorRole.WindowText, "text"), (QPalette.ColorRole.Button, "raised"),
                      (QPalette.ColorRole.ButtonText, "text"), (QPalette.ColorRole.Highlight, "accent"),
                      (QPalette.ColorRole.HighlightedText, "on_accent"), (QPalette.ColorRole.PlaceholderText, "faint"),
                      (QPalette.ColorRole.ToolTipBase, "raised"), (QPalette.ColorRole.ToolTipText, "text"),
                      (QPalette.ColorRole.Link, "accent"), (QPalette.ColorRole.Mid, "border"),
                      (QPalette.ColorRole.Dark, "border"), (QPalette.ColorRole.Light, "hover")):
        pal.setColor(role, QColor(t[key]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(t["faint"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(t["faint"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(t["faint"]))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet(name))
    app.setProperty("kukkiri_theme", name)
    return name


def set_role(widget: QWidget, role: str) -> QWidget:
    """Tag a label with a text role (title, heading, eyebrow, muted, hint, mono, warning, success)."""
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget
