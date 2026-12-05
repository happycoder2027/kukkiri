"""Object tracks: presence, hidden spans, keys and per-frame state, from project records only."""
from kukkiri import mask_tracks as mt


def region(rid, start, end, **extra):
    data = {"id": rid, "start": start, "end": end, "enabled": True, "label": "mosaic", "samples": {}, "keyframes": []}
    data.update(extra)
    return data


def project(*regions):
    return {"regions": list(regions), "frames": 100, "fps": 10., "cuts": []}


def obj(rid, oid, start, end, **extra):
    return region(rid, start, end, object_track=True, object_id=oid, object_name=oid.upper(),
                  object_layer=extra.pop("layer", 0), object_color=[255, 0, 0], hidden_ranges=extra.pop("hidden", []), **extra)


def test_presence_comes_from_samples_shapes_brushes_and_keys():
    samples = region("r", 0, 50, samples={str(f): {} for f in (2, 3, 4, 9)}, brushes={"20": {"add": 1}})
    assert mt.presence_runs(samples, 0, 100) == [[2, 4], [9, 9], [20, 20]]
    assert mt.presence_runs(samples, 3, 10) == [[3, 4], [9, 9]]
    keyed = region("k", 10, 30, keyframes=[{"frame": 12, "points": []}])
    assert mt.presence_runs(keyed, 0, 100) == [[10, 30]]
    moving = region("m", 0, 60, samples={"1": {}}, motion_keys={"40": {}, "55": {}})
    assert mt.presence_runs(moving, 0, 100) == [[1, 1], [40, 55]]


def test_lanes_put_front_objects_first_and_split_hidden_spans():
    back = obj("b1", "back", 0, 40, layer=0, samples={str(f): {} for f in range(0, 41)})
    front = obj("f1", "front", 10, 60, layer=1, hidden=[[20, 29]],
                samples={str(f): {} for f in range(10, 61)}, motion_keys={"15": {}, "50": {}},
                brushes={"33": {"add": 1}, "34": {"propagated": True}})
    loose = region("u", 70, 80, samples={"75": {}})
    lanes = mt.lanes(project(back, front, loose), 0, 100)
    assert [lane["key"] for lane in lanes] == ["front", "back", mt.UNASSIGNED]
    f = lanes[0]
    assert f["runs"] == [[10, 19], [30, 60]] and f["hidden"] == [[20, 29]]
    assert f["keys"] == [(15, "motion"), (33, "brush"), (50, "motion")]
    assert lanes[2]["runs"] == [[75, 75]] and lanes[2]["region_ids"] == ["u"]


def test_object_parts_share_one_lane():
    a = obj("a1", "a", 0, 9, samples={str(f): {} for f in range(0, 10)})
    b = obj("a2", "a", 20, 29, samples={str(f): {} for f in range(20, 30)})
    (lane,) = mt.lanes(project(a, b), 0, 100)
    assert lane["runs"] == [[0, 9], [20, 29]] and lane["region_ids"] == ["a1", "a2"]


def test_state_at_tells_visible_hidden_absent_and_excluded():
    a = obj("a1", "a", 0, 30, hidden=[[10, 19]], samples={str(f): {} for f in range(0, 31)})
    b = obj("a2", "a", 50, 60, samples={"55": {}})
    off = region("off", 0, 30, enabled=False, samples={"5": {}})
    p = project(a, b, off)
    assert mt.state_at(p, a, 5) == mt.VISIBLE
    assert mt.state_at(p, a, 12) == mt.HIDDEN
    assert mt.state_at(p, a, 40) == mt.ABSENT
    assert mt.state_at(p, b, 55) == mt.VISIBLE  # any part of the object counts
    assert mt.state_at(p, off, 5) == mt.EXCLUDED


def test_edges_and_flags_point_at_short_appearances_and_gaps():
    runs = [[0, 30], [33, 34], [40, 80], [84, 90]]
    assert mt.edges(runs)[:3] == [(0, "appear"), (30, "disappear"), (33, "appear")]
    assert mt.edges([[5, 5]]) == [(5, "appear")]
    assert mt.short_limit(24) == 6 and mt.short_limit(8) == 3
    found = mt.flags(runs, hidden=[], cuts=[], limit=6)
    assert found == [("gap", 31, 32), ("blip", 33, 34), ("gap", 35, 39), ("gap", 81, 83)]
    # Hidden on purpose or split by a scene cut: not flagged.
    assert ("gap", 31, 32) not in mt.flags(runs, hidden=[[31, 32]], cuts=[], limit=6)
    assert ("gap", 81, 83) not in mt.flags(runs, hidden=[], cuts=[84], limit=6)


def test_lanes_carry_flags():
    o = obj("o1", "o", 0, 60, samples={str(f): {} for f in list(range(0, 20)) + [25] + list(range(28, 61))})
    (lane,) = mt.lanes(project(o), 0, 100)
    assert lane["flags"] == [("blip", 25, 25), ("gap", 26, 27)]  # 10 fps: limit 3, so the 5-frame gap is fine


def test_remove_frames_splits_regions_and_drops_empty_pieces():
    from kukkiri import mask_review as masks
    sample = {"box": [.1, .1, .5, .5], "mask": None}
    region = {"id": "r", "enabled": True, "start": 0, "end": 9, "keyframes": [],
              "samples": {str(f): dict(sample) for f in range(10)},
              "brushes": {"7": {"add": None, "erase": None}}, "motion_keys": {}}
    other = {"id": "o", "enabled": True, "start": 0, "end": 9, "keyframes": [], "samples": {"3": dict(sample)}}
    project = {"regions": [region, other], "original_masks": {"regions": [dict(region)]}}
    assert masks.remove_frames(project, ["r"], [[3, 4]]) == 1
    first, second = [r for r in project["regions"] if r["id"].startswith("r")]
    assert (first["id"], first["start"], first["end"], sorted(first["samples"], key=int)) == ("r", 0, 2, ["0", "1", "2"])
    assert (second["start"], second["end"], list(second["brushes"])) == (5, 9, ["7"])
    assert first["motion_keys"] is not second["motion_keys"]
    assert project["regions"][-1] is other  # Other regions are untouched.
    assert len(project["original_masks"]["regions"][0]["samples"]) == 10
    masks.remove_frames(project, ["o"], [[0, 9]])
    assert all(r["id"] != "o" for r in project["regions"])


def test_connected_runs_follow_consecutive_masks_across_parts():
    a = {"id": "a", "start": 0, "end": 4, "object_track": True, "object_id": "x", "samples": {str(f): {} for f in (0, 1, 2)}}
    b = {"id": "b", "start": 3, "end": 9, "object_track": True, "object_id": "x", "samples": {str(f): {} for f in (3, 4, 7, 8)}}
    loose = {"id": "c", "start": 0, "end": 9, "samples": {"5": {}}}
    project = {"regions": [a, b, loose]}
    parts = mt.lane_parts(project, "x")
    assert parts == [a, b]
    assert mt.connected_runs(parts, [[1, 1]], 0, 10) == [[0, 4]]
    assert mt.connected_runs(parts, [[5, 7]], 0, 10) == [[7, 8]]
    assert mt.connected_runs(parts, [[5, 6]], 0, 10) == []
    assert mt.lane_parts(project, mt.UNASSIGNED, ["c"]) == [loose]


def test_track_view_zoom_keeps_the_frame_under_the_cursor_and_follows_the_playhead():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    view = mt.TrackView()
    view.resize(132 + 12 + 1000, 60)
    view.set_lanes([], 0, 1001, 25)
    x = view._x(400)
    view.zoom_at(4, x)
    assert view.zoomed() and abs(view.view1 - view.view0 - 250) < 1e-6
    assert view._frame_at(x) == 400
    view.zoom_at(1000, x)
    assert view.view1 - view.view0 == view.MIN_SPAN
    view.show_all()
    view.show_range(100, 199)
    view.set_frame(900)  # Pages the view so the playhead stays visible.
    assert view.view0 <= 900 <= view.view1
    view.show_all()
    assert not view.zoomed()


def test_track_view_redraws_lanes_only_when_they_change():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    view = mt.TrackView()
    view.resize(400, 60)
    view.set_lanes([{"key": "a", "region_ids": [], "name": "A", "color": (1, 2, 3), "enabled": True,
                     "runs": [[0, 50]], "hidden": [], "keys": [], "flags": [("blip", f, f) for f in range(0, 99, 2)]}], 0, 100, 25)
    view.show(); QApplication.processEvents()  # Pending resize events first.
    view.grab()
    cached = view._static
    assert cached is not None
    view.set_frame(40)
    view.grab()
    assert view._static is cached
    view.set_selection({"a": [[3, 4]]})
    assert view._static is None


def test_key_state_names_start_keys_keys_keyed_frames_and_edits():
    a = {"id": "a", "start": 0, "end": 40, "object_track": True, "object_id": "x",
         "motion_keys": {"10": {}, "20": {}}, "brushes": {"30": {}, "35": {"propagated": True}}}
    b = {"id": "b", "start": 0, "end": 40, "object_track": True, "object_id": "x", "frame_shapes": {"25": {}}}
    loose = {"id": "c", "start": 0, "end": 40, "keyframes": [{"frame": 5}]}
    project = {"regions": [a, b, loose]}
    assert [mt.key_state(project, b, f) for f in (9, 10, 15, 20, 25, 30, 35)] == [None, "start", "keyed", "key", "key", "edit", None]
    assert mt.key_state(project, loose, 5) == "key"  # A single shape key starts no animation.


def test_middle_drag_moves_a_zoomed_timeline_and_reports_the_view():
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    view = mt.TrackView()
    view.resize(132 + 12 + 1000, 60)
    view.set_lanes([], 0, 1001, 25)
    seen = []
    view.view_changed.connect(lambda a, b: seen.append((a, b)))
    view.show_range(400, 499)
    start = view.view0
    def mouse(kind, x, buttons):
        return QMouseEvent(kind, QPointF(x, 40), QPointF(x, 40), Qt.MouseButton.MiddleButton, buttons, Qt.KeyboardModifier.NoModifier)
    view.mousePressEvent(mouse(QMouseEvent.Type.MouseButtonPress, 600, Qt.MouseButton.MiddleButton))
    view.mouseMoveEvent(mouse(QMouseEvent.Type.MouseMove, 400, Qt.MouseButton.MiddleButton))
    view.mouseReleaseEvent(mouse(QMouseEvent.Type.MouseButtonRelease, 400, Qt.MouseButton.NoButton))
    assert view.view0 > start and seen[-1] == (view.view0, view.view1)  # Dragged left: later frames.
    view.set_view_start(10)
    assert abs(view.view0 - 10) < 1e-6
