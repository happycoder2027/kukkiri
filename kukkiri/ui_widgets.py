"""Small building blocks shared by the main window, the settings window and the mask editor."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from kukkiri.ui_theme import color, set_role

_SENTENCE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def divider(vertical: bool = False) -> QFrame:
    line = QFrame()
    line.setObjectName("vdivider" if vertical else "divider")
    return line


def label(text: str = "", role: str | None = None, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    if role:
        set_role(widget, role)
    widget.setWordWrap(wrap)
    return widget


def bar(name: str = "bar") -> QWidget:
    """A panel-coloured strip (top bar, action bar, side panel)."""
    widget = QWidget()
    widget.setObjectName(name)
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    return widget


def first_sentence(text: str) -> str:
    text = " ".join((text or "").split())
    parts = [p for p in _SENTENCE.split(text) if p]
    return parts[0] if parts else ""


class SettingRow(QWidget):
    """Label and one-line hint on the left, the control on the right.

    The hint is the first sentence of the control's tooltip, so translations and wording live in one place;
    the full tooltip stays available on hover.
    """

    def __init__(self, title: QWidget, field: QWidget | None, hint_from: QWidget | None = None) -> None:
        super().__init__()
        self.title, self.field = title, field
        self.hint_from = hint_from if hint_from is not None else (field if field is not None else title)
        self.hint = label(role="hint", wrap=True)
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(2)
        text.addWidget(title)
        text.addWidget(self.hint)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 10, 0, 10)
        row.setSpacing(24)
        row.addLayout(text, 1)
        if field is None:
            self.refresh()
            return
        field.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        holder = QWidget()
        holder.setFixedWidth(280)
        hold = QHBoxLayout(holder)
        hold.setContentsMargins(0, 0, 0, 0)
        hold.addWidget(field)
        row.addWidget(holder, 0, Qt.AlignmentFlag.AlignVCenter)
        self.refresh()

    def refresh(self) -> None:
        hint = first_sentence(self.hint_from.toolTip())
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        if self.title is not self.hint_from:
            self.title.setToolTip(self.hint_from.toolTip())


class SettingsPage(QScrollArea):
    def __init__(self, title: QLabel, blurb: QLabel) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        self.column = QVBoxLayout(content)
        self.column.setContentsMargins(32, 24, 32, 24)
        self.column.setSpacing(0)
        set_role(title, "title")
        set_role(blurb, "muted")
        blurb.setWordWrap(True)
        self.column.addWidget(title)
        self.column.addSpacing(4)
        self.column.addWidget(blurb)
        self.column.addSpacing(10)
        self.column.addStretch(1)
        self.rows: list[SettingRow] = []
        self.setWidget(content)

    def _insert(self, widget: QWidget) -> None:
        self.column.insertWidget(self.column.count() - 1, widget)

    def add_row(self, title: QWidget, field: QWidget | None = None, hint_from: QWidget | None = None) -> SettingRow:
        row = SettingRow(title, field, hint_from)
        if self.rows:
            self._insert(divider())
        self._insert(row)
        self.rows.append(row)
        return row

    def add_widget(self, widget: QWidget) -> None:
        self._insert(widget)

    def add_section(self, heading: QLabel) -> None:
        set_role(heading, "eyebrow")
        self.column.insertSpacing(self.column.count() - 1, 18)
        self._insert(heading)
        self.column.insertSpacing(self.column.count() - 1, 2)


class SettingsDialog(QDialog):
    """A window with a category list on the left and one scrolling page per category."""

    shown = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.resize(940, 680)
        self.nav = bar("panel")
        self.nav.setFixedWidth(210)
        self.nav_column = QVBoxLayout(self.nav)
        self.nav_column.setContentsMargins(10, 14, 10, 14)
        self.nav_column.setSpacing(2)
        self.nav_column.addStretch(1)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.stack = QStackedWidget()
        self.pages: dict[str, SettingsPage] = {}
        self.buttons: dict[str, QPushButton] = {}
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.nav)
        body.addWidget(divider(vertical=True))
        body.addWidget(self.stack, 1)
        self.footer = QHBoxLayout()
        self.footer.setContentsMargins(16, 10, 16, 12)
        self.footer.addStretch(1)
        self.close_btn = QPushButton()
        self.close_btn.setObjectName("primary")
        self.close_btn.clicked.connect(self.close)
        self.footer.addWidget(self.close_btn)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(body, 1)
        root.addWidget(divider())
        root.addLayout(self.footer)

    def add_page(self, key: str, nav_label: QPushButton, title: QLabel, blurb: QLabel) -> SettingsPage:
        page = SettingsPage(title, blurb)
        nav_label.setObjectName("nav")
        nav_label.setCheckable(True)
        index = self.stack.addWidget(page)
        nav_label.clicked.connect(lambda _=False, i=index: self.stack.setCurrentIndex(i))
        self.group.addButton(nav_label)
        self.nav_column.insertWidget(self.nav_column.count() - 1, nav_label)
        if index == 0:
            nav_label.setChecked(True)
        self.pages[key], self.buttons[key] = page, nav_label
        return page

    def add_nav_footer(self, widget: QWidget) -> None:
        self.nav_column.addWidget(widget)

    def show_page(self, key: str) -> None:
        self.buttons[key].setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])

    def refresh(self) -> None:
        for page in self.pages.values():
            for row in page.rows:
                row.refresh()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.shown.emit(True)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.shown.emit(False)


def _draw_icon(kind: str, color, size: int):
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QBrush, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

    ratio = 2
    pix = QPixmap(size * ratio, size * ratio)
    pix.setDevicePixelRatio(ratio)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 20.0
    pen = QPen(color, 1.7 * s)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    def poly(points, fill=False):
        shape = QPolygonF([QPointF(x * s, y * s) for x, y in points])
        if fill:
            p.setBrush(QBrush(color))
        p.drawPolygon(shape)
        p.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "edit":
        poly([(5, 3), (5, 16), (8.5, 12.5), (11, 17.5), (13, 16.5), (10.5, 11.5), (15, 11.5)], fill=True)
    elif kind == "move":
        p.drawLine(QPointF(10 * s, 3 * s), QPointF(10 * s, 17 * s))
        p.drawLine(QPointF(3 * s, 10 * s), QPointF(17 * s, 10 * s))
        for a, b, c in (((7.5, 5.5), (10, 3), (12.5, 5.5)), ((7.5, 14.5), (10, 17), (12.5, 14.5)),
                        ((5.5, 7.5), (3, 10), (5.5, 12.5)), ((14.5, 7.5), (17, 10), (14.5, 12.5))):
            path = QPainterPath(QPointF(a[0] * s, a[1] * s))
            path.lineTo(b[0] * s, b[1] * s)
            path.lineTo(c[0] * s, c[1] * s)
            p.drawPath(path)
    elif kind == "transform":
        p.drawRect(QRectF(5 * s, 5 * s, 10 * s, 10 * s))
        p.setBrush(QBrush(color))
        for x, y in ((5, 5), (15, 5), (5, 15), (15, 15)):
            p.drawRect(QRectF((x - 1.8) * s, (y - 1.8) * s, 3.6 * s, 3.6 * s))
    elif kind == "rectangle":
        p.drawRoundedRect(QRectF(3.5 * s, 5.5 * s, 13 * s, 9 * s), 1.5 * s, 1.5 * s)
    elif kind == "polygon":
        pts = [(10, 3.5), (16.5, 8.2), (14, 16), (6, 16), (3.5, 8.2)]
        poly(pts)
        p.setBrush(QBrush(color))
        for x, y in pts:
            p.drawEllipse(QPointF(x * s, y * s), 1.5 * s, 1.5 * s)
    elif kind == "paint":
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(10 * s, 10 * s), 5.5 * s, 5.5 * s)
    elif kind == "erase":
        dashed = QPen(pen)
        dashed.setDashPattern([1.6, 1.6])
        p.setPen(dashed)
        p.drawEllipse(QPointF(10 * s, 10 * s), 6 * s, 6 * s)
        p.setPen(pen)
        p.drawLine(QPointF(6.5 * s, 13.5 * s), QPointF(13.5 * s, 6.5 * s))
    elif kind == "add":
        p.drawRoundedRect(QRectF(3.5 * s, 3.5 * s, 13 * s, 13 * s), 2.5 * s, 2.5 * s)
        p.drawLine(QPointF(10 * s, 7 * s), QPointF(10 * s, 13 * s))
        p.drawLine(QPointF(7 * s, 10 * s), QPointF(13 * s, 10 * s))
    elif kind == "play":
        poly([(6.5, 4), (16, 10), (6.5, 16)], fill=True)
    elif kind in ("prev", "next"):
        pts = [(13, 5), (7, 10), (13, 15)] if kind == "prev" else [(7, 5), (13, 10), (7, 15)]
        path = QPainterPath(QPointF(pts[0][0] * s, pts[0][1] * s))
        for x, y in pts[1:]:
            path.lineTo(x * s, y * s)
        p.drawPath(path)
    elif kind in ("undo", "redo"):
        path = QPainterPath()
        if kind == "undo":
            path.moveTo(5 * s, 9 * s); path.lineTo(12 * s, 9 * s)
            path.cubicTo(17 * s, 9 * s, 17 * s, 16 * s, 12 * s, 16 * s); path.lineTo(8 * s, 16 * s)
            p.drawPath(path)
            p.drawPolyline(QPolygonF([QPointF(8 * s, 5.5 * s), QPointF(4.5 * s, 9 * s), QPointF(8 * s, 12.5 * s)]))
        else:
            path.moveTo(15 * s, 9 * s); path.lineTo(8 * s, 9 * s)
            path.cubicTo(3 * s, 9 * s, 3 * s, 16 * s, 8 * s, 16 * s); path.lineTo(12 * s, 16 * s)
            p.drawPath(path)
            p.drawPolyline(QPolygonF([QPointF(12 * s, 5.5 * s), QPointF(15.5 * s, 9 * s), QPointF(12 * s, 12.5 * s)]))
    p.end()
    return pix


def icon(kind: str, size: int = 20):
    """A small stroke icon in the theme's text colour, white when the button is checked."""
    from PySide6.QtGui import QIcon

    from kukkiri.ui_theme import color

    result = QIcon()
    result.addPixmap(_draw_icon(kind, color("text2"), size), QIcon.Mode.Normal, QIcon.State.Off)
    result.addPixmap(_draw_icon(kind, color("on_accent"), size), QIcon.Mode.Normal, QIcon.State.On)
    result.addPixmap(_draw_icon(kind, color("faint"), size), QIcon.Mode.Disabled, QIcon.State.Off)
    return result


class KeyBadgeButton(QToolButton):
    """Tool button that shows its keyboard shortcut as a small letter in the corner."""

    def __init__(self, key: str = "", parent=None) -> None:
        super().__init__(parent)
        self.key = key

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.key:
            return
        from PySide6.QtGui import QFont, QPainter

        p = QPainter(self)
        font = QFont(self.font())
        font.setPointSizeF(max(6.5, font.pointSizeF() - 3))
        font.setBold(True)
        p.setFont(font)
        p.setPen(color("on_accent") if self.isChecked() else color("faint"))
        p.drawText(self.rect().adjusted(0, 0, -3, -1), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, self.key)
