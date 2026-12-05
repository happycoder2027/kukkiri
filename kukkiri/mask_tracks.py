"""Per-object tracks for the mask reviewer: where each object has a mask,
where it is hidden, and where its keys are, drawn as lanes under one ruler
like a video editor's timeline.

The data half is plain Python so it can be tested without Qt. Presence is
worked out from the project's records, never by decoding masks:

* polygon keyframes interpolate, so they cover the region's whole range;
* motion keys cover the span between their first and last key;
* detector samples, outline frames and brush frames cover their own frame.
"""

from __future__ import annotations

import math

from kukkiri.i18n import tr

UNASSIGNED = "unassigned"
DEFAULT_COLOR = (80, 170, 255)
UNASSIGNED_COLOR = (111, 118, 128)

# Per-frame states shown in the object list and on the lanes.
VISIBLE, HIDDEN, ABSENT, EXCLUDED = "visible", "hidden", "absent", "excluded"


def _hidden(region, frame):
    return any(a <= frame <= b for a, b in region.get("hidden_ranges", []))


def _motion_span(region):
    keys = region.get("motion_keys") or {}
    if not keys:
        return None
    frames = [int(k) for k in keys]
    return max(region["start"], min(frames)), min(region["end"], max(frames))


def has_mask(region, frame) -> bool:
    """True when the region has a mask record on ``frame`` (hidden or not)."""
    if not region["start"] <= frame <= region["end"]:
        return False
    if region.get("keyframes"):
        return True
    span = _motion_span(region)
    if span and span[0] <= frame <= span[1]:
        return True
    key = str(frame)
    return key in region.get("samples", {}) or key in region.get("frame_shapes", {}) or key in region.get("brushes", {})


def presence_runs(region, first, stop) -> list[list[int]]:
    """Inclusive frame runs within [first, stop) where the region has a mask."""
    a, b = max(region["start"], first), min(region["end"], stop - 1)
    if a > b:
        return []
    if region.get("keyframes"):
        return [[a, b]]
    frames = set()
    for name in ("samples", "frame_shapes", "brushes"):
        for key in region.get(name, {}):
            try:
                frame = int(key)
            except ValueError:
                continue
            if a <= frame <= b:
                frames.add(frame)
    runs = _runs(sorted(frames))
    span = _motion_span(region)
    if span and span[0] <= b and span[1] >= a:
        runs = _merge(runs + [[max(a, span[0]), min(b, span[1])]])
    return runs


def _runs(frames) -> list[list[int]]:
    runs: list[list[int]] = []
    for frame in frames:
        if runs and frame == runs[-1][1] + 1:
            runs[-1][1] = frame
        else:
            runs.append([frame, frame])
    return runs


def _merge(runs) -> list[list[int]]:
    result: list[list[int]] = []
    for a, b in sorted(runs):
        if result and a <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def _subtract(runs, cuts) -> list[list[int]]:
    """Remove the inclusive ranges ``cuts`` from ``runs``."""
    result = []
    for a, b in runs:
        pieces = [[a, b]]
        for c, d in cuts:
            remaining = []
            for x, y in pieces:
                if y < c or x > d:
                    remaining.append([x, y])
                    continue
                if x < c:
                    remaining.append([x, c - 1])
                if y > d:
                    remaining.append([d + 1, y])
            pieces = remaining
        result += pieces
    return result


def _clip(runs, first, stop):
    return [[max(a, first), min(b, stop - 1)] for a, b in runs if b >= first and a < stop]


def lane_parts(project, key, region_ids=None) -> list[dict]:
    """The regions behind a lane: an object's parts, or the given unassigned regions."""
    if key == UNASSIGNED:
        wanted = set(region_ids or ())
        return [r for r in project["regions"] if not r.get("object_track") and (not wanted or r["id"] in wanted)]
    return [r for r in project["regions"] if r.get("object_id") == key]


def connected_runs(parts, ranges, first, stop) -> list[list[int]]:
    """The runs of consecutive frames with a mask (any part, hidden or not)
    that touch the inclusive frame ``ranges``: what "connected" means for deleting."""
    runs = _merge([run for r in parts for run in presence_runs(r, first, stop)])
    return [run for run in runs if any(a <= run[1] and b >= run[0] for a, b in ranges)]


def key_frames(region, first, stop) -> list[tuple[int, str]]:
    """Keys a person set on this region: (frame, kind) inside [first, stop)."""
    found = {}
    for key in region.get("motion_keys", {}):
        found[int(key)] = "motion"
    for key in region.get("keyframes", []):
        found.setdefault(int(key["frame"]), "shape")
    for key in region.get("frame_shapes", {}):
        found.setdefault(int(key), "shape")
    for key, edit in region.get("brushes", {}).items():
        if not edit.get("propagated"):
            found.setdefault(int(key), "brush")
    return sorted((f, kind) for f, kind in found.items() if first <= f < stop)


KEY_STATES = {
    # state: (label, diamond fill, hollow)
    "start": ("Start key", "#3FB97A", False),
    "key": ("Key", "#FFFFFF", False),
    "keyed": ("Keyed", "#FFFFFF", True),
    "edit": ("Edited", "#C4C9D0", False),
}


def key_state(project, region, frame) -> str | None:
    """What a person set for this object (or independent region) at ``frame``.

    "start": the first motion or shape key of an animation; "key": another
    key, or a single-frame shape; "keyed": between keys, so the keys drive
    the mask; "edit": a painted frame; None: the detector's mask.
    """
    parts = ([r for r in project["regions"] if r.get("object_id") == region["object_id"]]
             if region.get("object_track") else [region])
    keyed = False
    edited = False
    for r in parts:
        for keys in (sorted(int(k) for k in r.get("motion_keys", {})),
                     sorted({int(k["frame"]) for k in r.get("keyframes", [])})):
            if not keys:
                continue
            if frame == keys[0]:
                return "start" if len(keys) > 1 else "key"
            if frame in keys:
                return "key"
            keyed = keyed or keys[0] < frame < keys[-1]
        if str(frame) in r.get("frame_shapes", {}):
            return "key"
        edit = r.get("brushes", {}).get(str(frame))
        edited = edited or (edit is not None and not edit.get("propagated"))
    return "edit" if edited else "keyed" if keyed else None


def short_limit(fps) -> int:
    """Runs or gaps up to about a quarter second are suspicious on noisy video."""
    return max(3, round(float(fps) / 4))


def edges(runs) -> list[tuple[int, str]]:
    """Frames where the object appears (first frame of a run) or is last seen."""
    found = []
    for a, b in runs:
        found.append((a, "appear"))
        if b != a:
            found.append((b, "disappear"))
    return found


def flags(runs, hidden, cuts, limit) -> list[tuple[str, int, int]]:
    """Short appearances ("blip") and short absences ("gap") worth a look.

    Gaps the user hid on purpose, and gaps at a scene cut, are not flagged.
    """
    found = [("blip", a, b) for a, b in runs if b - a + 1 <= limit]
    for (_, b), (a, _) in zip(runs, runs[1:]):
        lo, hi = b + 1, a - 1
        if hi - lo + 1 <= limit and not any(h0 <= hi and h1 >= lo for h0, h1 in hidden)                 and not any(lo <= c <= hi + 1 for c in cuts):
            found.append(("gap", lo, hi))
    return sorted(found, key=lambda f: f[1])


def lanes(project, first, stop) -> list[dict]:
    """One lane per named object (front layer first), then one for unassigned regions."""
    named: dict[str, list] = {}
    loose = []
    for region in project["regions"]:
        if region["end"] < first or region["start"] >= stop:
            continue
        if region.get("object_track"):
            named.setdefault(region["object_id"], []).append(region)
        else:
            loose.append(region)
    result = []
    order = sorted(named.items(), key=lambda item: max(r.get("object_layer", 0) for r in item[1]), reverse=True)
    for oid, parts in order:
        head = parts[0]
        runs = _merge([run for r in parts for run in presence_runs(r, first, stop)])
        hidden = _clip(_merge([list(h) for h in head.get("hidden_ranges", [])]), first, stop)
        result.append({
            "key": oid, "region_ids": [r["id"] for r in parts], "name": head.get("object_name") or oid,
            "color": tuple(head.get("object_color") or DEFAULT_COLOR), "enabled": any(r["enabled"] for r in parts),
            "runs": _subtract(runs, hidden), "hidden": [h for h in hidden if any(a <= h[1] and b >= h[0] for a, b in runs)],
            "keys": sorted({k for r in parts for k in key_frames(r, first, stop)}),
        })
        lane = result[-1]
        lane["flags"] = flags(lane["runs"], hidden, project.get("cuts", []), short_limit(project.get("fps", 24)))
    if loose:
        result.append({
            "key": UNASSIGNED, "region_ids": [r["id"] for r in loose], "name": tr("Unassigned regions"),
            "color": UNASSIGNED_COLOR, "enabled": any(r["enabled"] for r in loose),
            "runs": _merge([run for r in loose if r["enabled"] for run in presence_runs(r, first, stop)]),
            "hidden": [], "keys": sorted({k for r in loose for k in key_frames(r, first, stop)}), "flags": [],
        })
    return result


def state_at(project, region, frame) -> str:
    """Whether a list entry (an object, or one independent region) shows on ``frame``."""
    if region.get("object_track"):
        parts = [r for r in project["regions"] if r.get("object_id") == region["object_id"]]
    else:
        parts = [region]
    if not any(r["enabled"] for r in parts):
        return EXCLUDED
    present = [r for r in parts if r["enabled"] and has_mask(r, frame)]
    if not present:
        return ABSENT
    if all(_hidden(r, frame) for r in present):
        return HIDDEN
    return VISIBLE


STATE_TEXT = {
    VISIBLE: "Visible on this frame",
    HIDDEN: "Hidden on this frame. Right-click it and choose Show again from this frame.",
    ABSENT: "No mask on this frame",
    EXCLUDED: "Excluded from restoration",
}


# ---- widget ---------------------------------------------------------------------
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal  # noqa: E402
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen  # noqa: E402
from PySide6.QtWidgets import QSizePolicy, QWidget  # noqa: E402


def _add_range(runs, a, b):
    return _merge(runs + [[min(a, b), max(a, b)]])


def _toggle_frame(runs, frame):
    if any(a <= frame <= b for a, b in runs):
        return _subtract(runs, [[frame, frame]])
    return _add_range(runs, frame, frame)


def paint_mark_flags(p, marks, top, flag_h, bottom, style=Qt.PenStyle.SolidLine):
    """A / B marks as a coloured line from ``top`` to ``bottom`` and a pennant:
    A (blue) opens to the right, B (violet) to the left, each with its frame."""
    from kukkiri.ui_theme import color
    font = p.font(); font.setBold(True); font.setPixelSize(max(9, int(flag_h) - 6)); p.setFont(font)
    for name, (frame, x) in zip("AB", marks):
        if frame is None:
            continue
        tint = color("mark_a" if name == "A" else "mark_b")
        p.setPen(QPen(tint, 2., style))
        p.drawLine(QPointF(x, top), QPointF(x, bottom))
        text = f"{name} {frame}" if name == "A" else f"{frame} {name}"
        width = p.fontMetrics().horizontalAdvance(text) + 10
        flag = QPainterPath()
        if name == "A":
            flag.moveTo(x, top); flag.lineTo(x + width, top); flag.lineTo(x + width - 4, top + flag_h / 2)
            flag.lineTo(x + width, top + flag_h); flag.lineTo(x, top + flag_h)
            rect = QRectF(x + 2, top, width - 6, flag_h)
        else:
            flag.moveTo(x, top); flag.lineTo(x - width, top); flag.lineTo(x - width + 4, top + flag_h / 2)
            flag.lineTo(x - width, top + flag_h); flag.lineTo(x, top + flag_h)
            rect = QRectF(x - width + 4, top, width - 6, flag_h)
        flag.closeSubpath()
        p.fillPath(flag, tint)
        p.setPen(QColor("#FFFFFF"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class TrackView(QWidget):
    """Lanes of object presence and keys under a time ruler, with a playhead.

    Like a video editor's timeline: click a lane to select that object and
    move the playhead there, drag to select a range of frames, Ctrl+click to
    add or remove frames, Shift+click to select a range from the last click,
    and double-click to select the connected run. Right-click opens actions for the
    selection. Ctrl+wheel zooms around the cursor, Shift+wheel scrolls, and
    double-clicking the ruler shows the whole timeline; middle-drag (or the
    scroll bar under it) moves a zoomed timeline. Click a key diamond to
    jump to it exactly; click or drag the ruler to move only the playhead.
    A and B marks bound the period to render: drag them on the ruler, or
    right-click the ruler to set or clear them. They are locked while rendering.
    """

    seek = Signal(int)
    select = Signal(str, int)  # lane key, frame
    selection_changed = Signal()
    menu_requested = Signal(object, str, int)  # global position, lane key, frame
    marks_changed = Signal(object, object)  # A, B frames (None: not set)
    ruler_menu = Signal(object, int)  # global position, frame
    view_changed = Signal(float, float)  # first and last visible frame

    # INSET matches half the seek slider's handle, so a frame sits at the same
    # x here as on the slider placed HEADER pixels in from the same left edge
    # (when the whole timeline is shown).
    HEADER, RULER, LANE, GAP, INSET = 132, 18, 24, 3, 6
    MIN_SPAN = 20  # Zooming stops when this many frames fill the lanes.

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: list[dict] = []
        self.first, self.stop, self.frame, self.fps = 0, 1, 0, 30.
        self.view0, self.view1 = 0., 0.
        self.selected: str | None = None
        self.selection: dict[str, list[list[int]]] = {}
        self.anchor: tuple[str, int] | None = None
        self._dragging = None
        self.marks: tuple = (None, None)
        self.marks_locked = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._height()

    def set_lanes(self, data, first, stop, fps):
        stop = max(first + 1, stop)
        if (first, stop) != (self.first, self.stop):
            self.view0, self.view1 = float(first), float(stop - 1)
            self.selection, self.anchor = {}, None
        self.data, self.first, self.stop, self.fps = data, first, stop, fps or 30.
        keys = {lane["key"] for lane in data}
        if any(key not in keys for key in self.selection):
            self.selection = {k: v for k, v in self.selection.items() if k in keys}
            self.selection_changed.emit()
        self._clamp_view()
        self._height()
        self._invalidate()

    def set_frame(self, frame):
        if frame != self.frame:
            self.frame = frame
            # Page the view along when the playhead leaves it.
            span = self.view1 - self.view0
            if frame > self.view1:
                self.view0 = frame - .1 * span; self.view1 = self.view0 + span; self._clamp_view()
                self._static = None; self.view_changed.emit(self.view0, self.view1)
            elif frame < self.view0:
                self.view1 = frame + .1 * span; self.view0 = self.view1 - span; self._clamp_view()
                self._static = None; self.view_changed.emit(self.view0, self.view1)
            self.update()

    def set_selected(self, key):
        if key != self.selected:
            self.selected = key
            self._invalidate()

    # A/B marks
    def set_marks(self, a, b, locked=False):
        if (a, b, locked) != (*self.marks, self.marks_locked):
            self.marks, self.marks_locked = (a, b), locked
            self._invalidate()

    def mark_range(self):
        """The frames A..B, with unset marks meaning the period start / end."""
        a, b = self.marks
        return (self.first if a is None else a), (self.stop - 1 if b is None else b)

    def _mark_near(self, x):
        near = [(abs(self._x(f) - x), name) for name, f in zip("ab", self.marks) if f is not None]
        near = [item for item in near if item[0] <= 6]
        return min(near)[1] if near else None

    def _paint_marks(self, p, half):
        from kukkiri.ui_theme import color
        a, b = self.marks
        if a is None and b is None:
            return
        lo, hi = self.mark_range()
        p.save()
        p.setClipRect(QRectF(self.HEADER, 0, self.width() - self.HEADER, self.height()))
        # Dim the lanes outside A..B and band the ruler between them.
        shade = QColor(color("bg")); shade.setAlphaF(.55)
        x0, x1 = self._x(lo) - half, self._x(hi) + half
        if x0 > self.HEADER:
            p.fillRect(QRectF(self.HEADER, self.RULER, x0 - self.HEADER, self.height() - self.RULER), shade)
        if x1 < self.width():
            p.fillRect(QRectF(x1, self.RULER, self.width() - x1, self.height() - self.RULER), shade)
        band = QColor(color("text")); band.setAlphaF(.14)
        p.fillRect(QRectF(x0, 0, max(2., x1 - x0), self.RULER), band)
        style = Qt.PenStyle.DashLine if self.marks_locked else Qt.PenStyle.SolidLine
        paint_mark_flags(p, ((a, x0), (b, x1)), 0., self.RULER, self.height(), style)
        p.restore()

    # selection
    def set_selection(self, selection, anchor=None):
        self.selection = {k: v for k, v in selection.items() if v}
        if anchor is not None:
            self.anchor = anchor
        self.selection_changed.emit()
        self._invalidate()

    def clear_selection(self):
        if self.selection:
            self.set_selection({})

    def selected_frames(self) -> int:
        return sum(b - a + 1 for runs in self.selection.values() for a, b in runs)

    # zoom and scrolling
    def _full(self):
        return float(self.first), float(max(self.first, self.stop - 1))

    def _clamp_view(self):
        lo, hi = self._full()
        span = min(max(self.view1 - self.view0, min(self.MIN_SPAN, hi - lo)), hi - lo)
        self.view0 = min(max(self.view0, lo), hi - span)
        self.view1 = self.view0 + span

    def zoomed(self):
        return (self.view0, self.view1) != self._full()

    def show_all(self):
        self.view0, self.view1 = self._full()
        self._invalidate()

    def show_range(self, a, b):
        pad = max(2, (b - a) * .05)
        self.view0, self.view1 = a - pad, b + pad
        self._clamp_view()
        self._invalidate()

    def zoom_at(self, factor, x):
        anchor = self.view0 + (x - self.HEADER - self.INSET) / self._scale()
        span = (self.view1 - self.view0) / factor
        fraction = (anchor - self.view0) / max(1e-9, self.view1 - self.view0)
        self.view0 = anchor - fraction * span
        self.view1 = self.view0 + span
        self._clamp_view()
        self._invalidate()

    def pan(self, frames):
        self.view0 += frames; self.view1 += frames
        self._clamp_view()
        self._invalidate()

    def set_view_start(self, frame):
        """Scroll a zoomed timeline so ``frame`` is at its left edge."""
        if abs(frame - self.view0) > 1e-6:
            self.pan(frame - self.view0)

    def _height(self):
        rows = max(1, len(self.data))
        self.setFixedHeight(self.RULER + rows * (self.LANE + self.GAP) + 2)

    def sizeHint(self):
        return QSize(600, self.height())

    # geometry
    def _scale(self):
        return max(1, self.width() - self.HEADER - 2 * self.INSET) / max(1e-9, self.view1 - self.view0 or 1)

    def _x(self, frame):
        return self.HEADER + self.INSET + (frame - self.view0) * self._scale()

    def _frame_at(self, x):
        frame = round(self.view0 + (x - self.HEADER - self.INSET) / self._scale())
        return max(self.first, min(self.stop - 1, frame))

    def _lane_at(self, y):
        index = int((y - self.RULER) // (self.LANE + self.GAP))
        return index if 0 <= index < len(self.data) and y >= self.RULER else None

    def _lane_top(self, index):
        return self.RULER + index * (self.LANE + self.GAP)

    def _clock(self, frame):
        seconds = frame / self.fps
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}" if seconds < 60 else f"{int(seconds // 60)}:{int(seconds % 60):02d}"

    def _step(self):
        seconds = (self.view1 - self.view0 + 1) / self.fps
        width = max(1, self.width() - self.HEADER)
        for step in (1 / self.fps, .1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600):
            if step * width / max(seconds, 1e-6) >= 70:
                return step
        return 3600

    def _invalidate(self):
        """Lanes or the view changed: draw them again on the next paint."""
        self._static = None
        self.update()
        self.view_changed.emit(self.view0, self.view1)

    def resizeEvent(self, event):
        self._static = None
        super().resizeEvent(event)

    def changeEvent(self, event):
        from PySide6.QtCore import QEvent
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange, QEvent.Type.FontChange,
                            QEvent.Type.LanguageChange, QEvent.Type.EnabledChange):
            self._static = None  # Theme, font or language changes.
        super().changeEvent(event)

    def paintEvent(self, _event):
        from PySide6.QtGui import QPixmap
        from kukkiri.ui_theme import color

        # Lanes are drawn once into a pixmap; moving the playhead only redraws it.
        ratio = self.devicePixelRatioF()
        if getattr(self, "_static", None) is None or self._static.size() != self.size() * ratio:
            self._static = QPixmap(self.size() * ratio)
            self._static.setDevicePixelRatio(ratio)
            self._static.fill(Qt.GlobalColor.transparent)
            painter = QPainter(self._static)
            self._paint_lanes(painter)
            painter.end()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._static)
        x = self._x(self.frame)
        if self.HEADER <= x <= self.width():
            p.setPen(QPen(color("text"), 2))
            p.drawLine(QPointF(x, 2), QPointF(x, self.height()))
            # The playhead's frame number on the ruler, kept inside the lanes area.
            small = QFont(self.font()); small.setPointSizeF(max(7., small.pointSizeF() - 1.5)); small.setBold(True)
            p.setFont(small)
            label = str(self.frame)
            width = p.fontMetrics().horizontalAdvance(label) + 8
            left = min(max(self.HEADER, x - width / 2), self.width() - width)
            tag = QRectF(left, 1, width, self.RULER - 3)
            p.fillRect(tag, color("text"))
            p.setPen(color("bg"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_lanes(self, p):
        from kukkiri.ui_theme import color

        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small = QFont(self.font())
        small.setPointSizeF(max(7., small.pointSizeF() - 1.5))
        p.setFont(small)
        muted, text, faint = color("muted"), color("text"), color("faint")
        lanes_area = QRectF(self.HEADER, 0, self.width() - self.HEADER, self.height())
        # Ruler
        step = self._step()
        grid = []
        p.save(); p.setClipRect(lanes_area)
        p.setPen(faint)
        tick = math.ceil(self.view0 / self.fps / step - 1e-9) * step
        while tick * self.fps <= self.view1 + 1e-6:
            x = self._x(tick * self.fps)
            p.drawLine(QPointF(x, self.RULER - 4), QPointF(x, self.RULER))
            label = self._clock(tick * self.fps) if step >= .1 else f"{round(tick * self.fps)}"
            p.drawText(QRectF(x + 3, 0, 80, self.RULER - 2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
            grid.append(x)
            tick += step
        p.restore()
        if self.zoomed():
            # Where the visible part sits in the whole timeline.
            lo, hi = self._full()
            full = max(1., hi - lo)
            bar = QRectF(self.HEADER, self.RULER - 2, self.width() - self.HEADER, 2)
            p.fillRect(bar, color("surface"))
            p.fillRect(QRectF(bar.x() + bar.width() * (self.view0 - lo) / full, bar.y(),
                              max(3., bar.width() * (self.view1 - self.view0) / full), 2), muted)
            p.setPen(muted)
            p.drawText(QRectF(4, 0, self.HEADER - 8, self.RULER - 2), Qt.AlignmentFlag.AlignVCenter,
                       tr("Zoomed · double-click ruler for all"))
        if not self.data:
            p.setPen(muted)
            p.drawText(QRectF(self.HEADER, self.RULER, self.width() - self.HEADER, self.LANE),
                       Qt.AlignmentFlag.AlignVCenter, tr("No masks yet. Detect mosaics or add a region."))
        half = self._scale() / 2
        mark = QColor("#ffdc57")
        # Faint time gridlines under the lanes make positions easier to read.
        line = QColor(color("divider"))
        p.save(); p.setClipRect(QRectF(self.HEADER, self.RULER, self.width() - self.HEADER, self.height()))
        p.setPen(QPen(line, 1))
        for x in grid:
            p.drawLine(QPointF(x, self.RULER), QPointF(x, self.height()))
        p.restore()
        for index, lane in enumerate(self.data):
            top = self._lane_top(index)
            selected = lane["key"] == self.selected
            if selected:
                p.fillRect(QRectF(0, top - 1, self.width(), self.LANE + 2), color("selection"))
            swatch = QColor(*lane["color"])
            p.fillRect(QRectF(4, top + 6, 8, 8), swatch)
            font = QFont(small)
            font.setBold(selected)
            p.setFont(font)
            p.setPen(text if lane["enabled"] else faint)
            name = p.fontMetrics().elidedText(lane["name"], Qt.TextElideMode.ElideRight, self.HEADER - 24)
            p.drawText(QRectF(18, top, self.HEADER - 20, self.LANE), Qt.AlignmentFlag.AlignVCenter, name)
            p.setFont(small)
            p.save(); p.setClipRect(lanes_area)
            track = QRectF(self.HEADER, top + 2, self.width() - self.HEADER, self.LANE - 4)
            p.fillRect(track, color("surface"))
            p.setPen(QPen(line, 1))
            for x in grid:
                p.drawLine(QPointF(x, top + 2), QPointF(x, top + self.LANE - 2))
            fill = QColor(swatch)
            fill.setAlphaF(.85 if lane["enabled"] else .3)
            for x0, x1 in self._spans(lane["runs"], half):
                p.fillRect(QRectF(x0, top + 4, max(1.5, x1 - x0), self.LANE - 8), fill)
            hatch = QColor(swatch)
            hatch.setAlphaF(.45)
            for x0, x1 in self._spans(lane["hidden"], half):
                p.fillRect(QRectF(x0, top + 4, max(1.5, x1 - x0), self.LANE - 8), QBrush(hatch, Qt.BrushStyle.BDiagPattern))
            warn = color("danger")
            shown = set()
            for kind, a, b in lane.get("flags", []):
                # A small red marker above the span (visible even for one
                # frame); gaps also get a dashed line where the mask is missing.
                # Off-screen spans and repeats on the same pixel are skipped.
                if b < self.view0 - 1 or a > self.view1 + 1: continue
                x0, x1 = self._x(a) - half, self._x(b) + half
                if (kind, round((x0 + x1) / 2)) in shown: continue
                shown.add((kind, round((x0 + x1) / 2)))
                if kind == "gap":
                    p.setPen(QPen(warn, 1.5, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(x0, top + self.LANE / 2), QPointF(x1, top + self.LANE / 2))
                mid = (x0 + x1) / 2
                marker = QPainterPath()
                marker.moveTo(mid - 3.5, top); marker.lineTo(mid + 3.5, top); marker.lineTo(mid, top + 5); marker.closeSubpath()
                p.fillPath(marker, warn)
            p.setPen(QPen(color("bg"), 1.5))
            shown = set()
            for frame, kind in lane["keys"]:
                if not self.view0 - 1 <= frame <= self.view1 + 1: continue
                x, y, r = self._x(frame), top + self.LANE / 2, 6. if kind != "brush" else 4.
                if (round(x), kind) in shown: continue
                shown.add((round(x), kind))
                path = QPainterPath()
                path.moveTo(x, y - r); path.lineTo(x + r, y); path.lineTo(x, y + r); path.lineTo(x - r, y); path.closeSubpath()
                p.fillPath(path, QColor("#FFFFFF") if kind == "motion" else QColor("#F2B865") if kind == "shape" else color("text2"))
                p.drawPath(path)
            # Selected frames: a light band with a yellow outline, like the
            # selected mask outline on the canvas.
            for a, b in self.selection.get(lane["key"], []):
                if b < self.view0 - 1 or a > self.view1 + 1: continue
                band = QRectF(self._x(a) - half, top + 1, max(2., self._x(b) - self._x(a) + 2 * half), self.LANE - 2)
                shade = QColor(mark); shade.setAlphaF(.28)
                p.fillRect(band, shade)
                p.setPen(QPen(mark, 1.2))
                p.drawRect(band)
            p.restore()
        self._paint_marks(p, half)

    def _spans(self, runs, half):
        """Screen spans of the visible ``runs``, joined where they touch on screen."""
        spans = []
        scale, base = self._scale(), self.HEADER + self.INSET - self.view0 * self._scale()
        for a, b in runs:
            if b < self.view0 - 1 or a > self.view1 + 1: continue
            x0, x1 = base + a * scale - half, base + b * scale + half
            if spans and x0 <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], x1)
            else:
                spans.append([x0, x1])
        return spans

    def _key_near(self, lane, x):
        best = None
        for frame, _kind in lane["keys"]:
            distance = abs(self._x(frame) - x)
            if distance <= 6 and (best is None or distance < best[0]):
                best = (distance, frame)
        return None if best is None else best[1]

    def _target(self, pos):
        """(lane index, frame) under ``pos``; a key diamond snaps the frame."""
        index = self._lane_at(pos.y())
        frame = self._frame_at(pos.x())
        if index is not None:
            key = self._key_near(self.data[index], pos.x())
            frame = key if key is not None else frame
        return index, frame

    def mousePressEvent(self, event):
        pos = event.position()
        index, frame = self._target(pos)
        modifiers = event.modifiers()
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if event.button() == Qt.MouseButton.RightButton:
            if index is None and pos.x() >= self.HEADER:  # The ruler: A/B marks.
                self.ruler_menu.emit(event.globalPosition().toPoint(), frame)
            elif index is not None and pos.x() < self.HEADER:  # The lane name: object actions only.
                key = self.data[index]["key"]
                self.select.emit(key, self.frame)
                self.menu_requested.emit(event.globalPosition().toPoint(), key, self.frame)
            elif index is not None:
                key = self.data[index]["key"]
                implicit = not any(a <= frame <= b for a, b in self.selection.get(key, []))
                if implicit:
                    self.set_selection({key: [[frame, frame]]}, (key, frame))
                self.select.emit(key, frame)
                self.menu_requested.emit(event.globalPosition().toPoint(), key, frame)
                # A frame selected only for the menu must not linger and
                # redirect a later Delete away from the playhead.
                if implicit and self.selection == {key: [[frame, frame]]}:
                    self.clear_selection()
            return
        if event.button() == Qt.MouseButton.MiddleButton and self.zoomed():
            self._dragging = ("pan", pos.x(), self.view0)  # Grab the timeline and move it.
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = None
        if pos.x() < self.HEADER:
            if index is not None:
                self.select.emit(self.data[index]["key"], self.frame)
            return
        if index is None:  # The ruler: drag an A/B mark, or move only the playhead.
            name = self._mark_near(pos.x())
            if name is not None and not self.marks_locked:
                self._dragging = "mark-" + name
                return
            self.seek.emit(frame)
            self._dragging = "scrub"
            return
        key = self.data[index]["key"]
        if shift and self.anchor is not None:
            start = self.anchor[1]
            runs = self.selection.get(key, []) if ctrl else []
            selection = dict(self.selection) if ctrl else {}
            selection[key] = _add_range(runs, start, frame)
            self.set_selection(selection)
        elif ctrl:
            selection = dict(self.selection)
            selection[key] = _toggle_frame(selection.get(key, []), frame)
            self.set_selection(selection, (key, frame))
        else:
            # A plain click moves the playhead and selects the object; frames
            # are selected only by dragging, Ctrl/Shift+click or double-click,
            # so Delete keeps acting on the run at the playhead.
            self.clear_selection()
            self.anchor = (key, frame)
            self.select.emit(key, frame)
            self.seek.emit(frame)
            self._dragging = "select"

    def mouseDoubleClickEvent(self, event):
        pos = event.position()
        if event.button() != Qt.MouseButton.LeftButton or pos.x() < self.HEADER:
            return
        index, frame = self._target(pos)
        if index is None:
            self.show_all()
            return
        lane = self.data[index]
        run = next(([a, b] for a, b in _merge(lane["runs"] + lane["hidden"]) if a <= frame <= b), None)
        if run is not None:
            selection = dict(self.selection) if event.modifiers() & Qt.KeyboardModifier.ControlModifier else {}
            selection[lane["key"]] = _add_range(selection.get(lane["key"], []), *run)
            self.set_selection(selection, (lane["key"], run[0]))

    def mouseMoveEvent(self, event):
        pos = event.position()
        if isinstance(self._dragging, tuple) and event.buttons() & Qt.MouseButton.MiddleButton:
            _, x, start = self._dragging
            self.set_view_start(start - (pos.x() - x) / self._scale())
            return
        if isinstance(self._dragging, str) and event.buttons() & Qt.MouseButton.LeftButton:
            frame = self._frame_at(pos.x())
            if self._dragging.startswith("mark-"):
                a, b = self.marks
                if self._dragging == "mark-a":
                    a = min(frame, b) if b is not None else frame
                else:
                    b = max(frame, a) if a is not None else frame
                if (a, b) != self.marks:
                    self.set_marks(a, b)
                    self.marks_changed.emit(a, b)
                return
            if self._dragging == "select" and self.anchor is not None:
                key, start = self.anchor
                if frame != start or self.selection:
                    self.set_selection({key: [[min(start, frame), max(start, frame)]]})
            self.seek.emit(frame)
            return
        index = self._lane_at(pos.y())
        if index is None:
            name = self._mark_near(pos.x()) if pos.x() >= self.HEADER else None
            if name is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor if not self.marks_locked else Qt.CursorShape.ForbiddenCursor)
                self.setToolTip(tr("A–B is locked while rendering.") if self.marks_locked
                                else tr("Drag to move {mark}.", mark=name.upper()))
                return
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(tr("Click or drag to move the playhead. Double-click to show the whole timeline. Right-click to set A or B for rendering. Middle-drag moves a zoomed timeline.")
                            if pos.x() >= self.HEADER else "")
            return
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lane = self.data[index]
        frame = self._frame_at(pos.x()) if pos.x() >= self.HEADER else None
        tip = lane["name"]
        if frame is not None:
            key = self._key_near(lane, pos.x())
            tip += f" · {tr('frame')} {key if key is not None else frame}"
            if key is not None:
                kind = dict(lane["keys"])[key]
                tip += " · " + tr({"motion": "Motion key", "shape": "Shape key", "brush": "Brush edit"}[kind])
            elif any(a <= frame <= b for a, b in lane["hidden"]):
                tip += " · " + tr("hidden")
            for kind, a, b in lane.get("flags", []):
                if a <= frame <= b:
                    tip += "\n" + (tr("Short appearance: frames {a}–{b} ({n} frames), often a false detection", a=a, b=b, n=b - a + 1)
                                   if kind == "blip" else
                                   tr("Short gap: frames {a}–{b} ({n} frames), often a missed detection", a=a, b=b, n=b - a + 1))
        self.setToolTip(tip)

    def mouseReleaseEvent(self, _event):
        if isinstance(self._dragging, tuple):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dragging = None

    def wheelEvent(self, event):
        modifiers = event.modifiers()
        delta = event.angleDelta()
        if modifiers & Qt.KeyboardModifier.ControlModifier and delta.y():
            self.zoom_at(1.25 ** (delta.y() / 120), event.position().x())
            event.accept()
        elif (modifiers & Qt.KeyboardModifier.ShiftModifier and delta.y()) or delta.x():
            amount = delta.x() or delta.y()
            self.pan(-amount / 120 * .15 * (self.view1 - self.view0))
            event.accept()
        else:
            event.ignore()  # Plain wheel scrolls the lanes.


_ICONS: dict = {}


def state_icon(state, rgb):
    """Small list icon: filled dot = visible, ring = hidden, dash = no mask, cross = excluded."""
    from PySide6.QtGui import QIcon, QPixmap

    key = (state, tuple(rgb))
    if key in _ICONS:
        return _ICONS[key]
    size = 14
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    tint = QColor(*rgb)
    grey = QColor(*UNASSIGNED_COLOR)
    if state == VISIBLE:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint)
        p.drawEllipse(QRectF(2, 2, 10, 10))
    elif state == HIDDEN:
        p.setPen(QPen(tint, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(3, 3, 8, 8))
    elif state == ABSENT:
        p.setPen(QPen(grey, 2))
        p.drawLine(QPointF(3, 7), QPointF(11, 7))
    else:
        p.setPen(QPen(grey, 1.6))
        p.drawLine(QPointF(4, 4), QPointF(10, 10))
        p.drawLine(QPointF(10, 4), QPointF(4, 10))
    p.end()
    _ICONS[key] = QIcon(pixmap)
    return _ICONS[key]
