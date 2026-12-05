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


class TrackView(QWidget):
    """Lanes of object presence and keys under a time ruler, with a playhead.

    Click a lane to select that object and move the playhead there; click a
    key diamond to jump to it exactly.
    """

    seek = Signal(int)
    select = Signal(str, int)  # lane key, frame

    # INSET matches half the seek slider's handle, so a frame sits at the same
    # x here as on the slider placed HEADER pixels in from the same left edge.
    HEADER, RULER, LANE, GAP, INSET = 132, 18, 20, 3, 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: list[dict] = []
        self.first, self.stop, self.frame, self.fps = 0, 1, 0, 30.
        self.selected: str | None = None
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._height()

    def set_lanes(self, data, first, stop, fps):
        self.data, self.first, self.stop, self.fps = data, first, max(first + 1, stop), fps or 30.
        self._height()
        self.update()

    def set_frame(self, frame):
        if frame != self.frame:
            self.frame = frame
            self.update()

    def set_selected(self, key):
        if key != self.selected:
            self.selected = key
            self.update()

    def _height(self):
        rows = max(1, len(self.data))
        self.setFixedHeight(self.RULER + rows * (self.LANE + self.GAP) + 2)

    def sizeHint(self):
        return QSize(600, self.height())

    # geometry
    def _scale(self):
        return max(1, self.width() - self.HEADER - 2 * self.INSET) / max(1, self.stop - 1 - self.first)

    def _x(self, frame):
        return self.HEADER + self.INSET + (frame - self.first) * self._scale()

    def _frame_at(self, x):
        frame = self.first + round((x - self.HEADER - self.INSET) / self._scale())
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
        seconds = (self.stop - self.first) / self.fps
        width = max(1, self.width() - self.HEADER)
        for step in (.1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600):
            if step * width / max(seconds, 1e-6) >= 70:
                return step
        return 3600

    def paintEvent(self, _event):
        from kukkiri.ui_theme import color

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small = QFont(self.font())
        small.setPointSizeF(max(7., small.pointSizeF() - 1.5))
        p.setFont(small)
        muted, text, faint = color("muted"), color("text"), color("faint")
        # Ruler
        step = self._step()
        p.setPen(faint)
        seconds = self.first / self.fps
        tick = (int(seconds / step) + 1) * step if seconds % step else seconds
        while tick * self.fps < self.stop:
            x = self._x(tick * self.fps)
            p.drawLine(QPointF(x, self.RULER - 4), QPointF(x, self.RULER))
            p.drawText(QRectF(x + 3, 0, 80, self.RULER - 2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       self._clock(tick * self.fps))
            tick += step
        if not self.data:
            p.setPen(muted)
            p.drawText(QRectF(self.HEADER, self.RULER, self.width() - self.HEADER, self.LANE),
                       Qt.AlignmentFlag.AlignVCenter, tr("No masks yet. Detect mosaics or add a region."))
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
            track = QRectF(self.HEADER, top + 2, self.width() - self.HEADER, self.LANE - 4)
            p.fillRect(track, color("surface"))
            fill = QColor(swatch)
            fill.setAlphaF(.85 if lane["enabled"] else .3)
            half = self._scale() / 2
            for a, b in lane["runs"]:
                x0, x1 = self._x(a) - half, self._x(b) + half
                p.fillRect(QRectF(x0, top + 4, max(1.5, x1 - x0), self.LANE - 8), fill)
            hatch = QColor(swatch)
            hatch.setAlphaF(.45)
            for a, b in lane["hidden"]:
                x0, x1 = self._x(a) - half, self._x(b) + half
                p.fillRect(QRectF(x0, top + 4, max(1.5, x1 - x0), self.LANE - 8), QBrush(hatch, Qt.BrushStyle.BDiagPattern))
            warn = color("danger")
            for kind, a, b in lane.get("flags", []):
                # A small red marker above the span (visible even for one
                # frame); gaps also get a dashed line where the mask is missing.
                x0, x1 = self._x(a) - half, self._x(b) + half
                if kind == "gap":
                    p.setPen(QPen(warn, 1.5, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(x0, top + self.LANE / 2), QPointF(x1, top + self.LANE / 2))
                mid = (x0 + x1) / 2
                marker = QPainterPath()
                marker.moveTo(mid - 3.5, top); marker.lineTo(mid + 3.5, top); marker.lineTo(mid, top + 5); marker.closeSubpath()
                p.fillPath(marker, warn)
            p.setPen(QPen(color("bg"), 1))
            for frame, kind in lane["keys"]:
                x, y, r = self._x(frame), top + self.LANE / 2, 4.5 if kind != "brush" else 3.
                path = QPainterPath()
                path.moveTo(x, y - r); path.lineTo(x + r, y); path.lineTo(x, y + r); path.lineTo(x - r, y); path.closeSubpath()
                p.fillPath(path, QColor("#FFFFFF") if kind == "motion" else QColor("#F2B865") if kind == "shape" else color("text2"))
                p.drawPath(path)
        # Playhead across ruler and lanes
        x = self._x(self.frame)
        p.setPen(QPen(color("text"), 2))
        p.drawLine(QPointF(x, 2), QPointF(x, self.height()))

    def _key_near(self, lane, x):
        best = None
        for frame, _kind in lane["keys"]:
            distance = abs(self._x(frame) - x)
            if distance <= 6 and (best is None or distance < best[0]):
                best = (distance, frame)
        return None if best is None else best[1]

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        index = self._lane_at(pos.y())
        frame = self._frame_at(pos.x()) if pos.x() >= self.HEADER else self.frame
        if index is not None:
            lane = self.data[index]
            key = self._key_near(lane, pos.x()) if pos.x() >= self.HEADER else None
            frame = key if key is not None else frame
            self.select.emit(lane["key"], frame)
        if pos.x() >= self.HEADER:
            self.seek.emit(frame)
        self._dragging = pos.x() >= self.HEADER

    def mouseMoveEvent(self, event):
        pos = event.position()
        if getattr(self, "_dragging", False) and event.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(self._frame_at(pos.x()))
            return
        index = self._lane_at(pos.y())
        if index is None:
            self.setToolTip("")
            return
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
        self._dragging = False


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
