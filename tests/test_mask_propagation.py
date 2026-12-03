"""Only self-generated geometric videos are decoded in these tests."""
import copy

import cv2
import numpy as np
import pytest

from kukkiri import mask_review as masks
from kukkiri.mask_propagation import propagate, manual_frames, PropagationCancelled


@pytest.fixture
def moving(tmp_path):
    rng = np.random.default_rng(735)
    source = tmp_path / "generated-moving-mosaic.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (192, 128))
    assert writer.isOpened()
    background = rng.integers(15, 65, (128, 192, 3), dtype=np.uint8)
    patch = cv2.resize(rng.integers(85, 240, (8, 8, 3), dtype=np.uint8), (48, 40), interpolation=cv2.INTER_NEAREST)
    for f in range(24):
        frame = background.copy()
        x, y = 32 + 2*f, 28 + f
        frame[y:y+40, x:x+48] = patch
        writer.write(frame)
    writer.release()
    project = masks.inspect_source(source)
    region = {"id": "auto", "label": "mosaic", "enabled": True, "start": 0, "end": 23,
              "samples": {}, "keyframes": []}
    for f in range(24):
        base = np.zeros((128, 192), bool)
        base[8:16, 150:160] = True  # An unrelated automatic part must stay put.
        region["samples"][str(f)] = {"box": [150/192, 8/128, 160/192, 16/128], "mask": masks.pack_mask(base)}
    project["regions"] = [region]
    project["original_masks"] = masks.original_snapshot(project)
    return source, project, region


def paint(region, frame, *, erase=False):
    add, remove = np.zeros((128, 192), bool), np.zeros((128, 192), bool)
    x, y = 46 + frame*2, 40 + frame
    (remove if erase else add)[y:y+12, x:x+14] = True
    masks.set_brush(region, frame, add, remove)
    return add, remove


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def test_forward_backward_corrections_follow_motion_keep_auto_and_save(moving, tmp_path):
    source, project, region = moving
    paint(region, 12)
    before = copy.deepcopy(project)
    result, report = propagate(source, project, "auto", 2, 23)
    assert report["frames"] == 20 and not report["stops"]
    assert project == before
    assert result["samples"] == region["samples"]
    for f in (2, 5, 11, 13, 18, 22):
        expected = np.zeros((128, 192), bool)
        expected[40+f:52+f, 46+2*f:60+2*f] = True
        found = masks.unpack_mask(result["brushes"][str(f)]["add"])
        assert iou(found, expected) > .90
        d = masks.region_at(result, f, (128, 192))
        assert d.mask[10, 155]  # Automatic segmentation is not translated.
    assert "0" not in result["brushes"] and "23" not in result["brushes"]
    project["regions"][0] = result
    path = tmp_path / "generated-masks.json"
    masks.save(project, path)
    loaded = masks.load(path, source)
    assert loaded == project
    restored = masks.reset_period(loaded, 2, 23)
    assert all(not r.get("brushes") for r in restored["regions"])


def test_multiple_anchors_and_reruns_never_use_generated_frames_as_anchors(moving):
    source, project, region = moving
    paint(region, 4)
    paint(region, 19)
    result, report = propagate(source, project, "auto", 0, 24)
    assert report["frames"] == 22
    assert manual_frames(result) == [4, 19]
    for f in (4, 19):
        assert result["brushes"][str(f)] == region["brushes"][str(f)]
    project["regions"][0] = result
    rerun, again = propagate(source, project, "auto", 0, 24)
    assert again["anchors"] == [4, 19]
    assert rerun == result
    # Painting a generated frame explicitly makes it a new protected anchor.
    a, e = masks.brush_layers(rerun, 10, (128, 192))
    masks.set_brush(rerun, 10, a, e)
    assert manual_frames(rerun) == [4, 10, 19]


def test_erase_moves_and_current_only_protects_other_manual_edits(moving):
    source, project, region = moving
    paint(region, 4, erase=True)
    paint(region, 19)
    result, report = propagate(source, project, "auto", 0, 24, anchor_frame=4)
    expected = np.zeros((128, 192), bool)
    expected[50:62, 66:80] = True
    assert iou(masks.unpack_mask(result["brushes"]["10"]["erase"]), expected) > .90
    assert result["brushes"]["19"] == region["brushes"]["19"]
    assert "20" not in result["brushes"]
    assert {"frame": 19, "reason": "manual"} in report["stops"]


def test_known_cut_stops_both_directions_and_other_anchor_can_restart(moving):
    source, project, region = moving
    paint(region, 4)
    project["cuts"] = [8]
    result, report = propagate(source, project, "auto", 0, 24)
    assert "7" in result["brushes"] and "8" not in result["brushes"]
    assert {"frame": 8, "reason": "cut"} in report["stops"]
    paint(region, 12)
    result, report = propagate(source, project, "auto", 0, 24)
    assert "8" in result["brushes"] and "7" in result["brushes"]
    assert all(r["reason"] == "cut" for r in report["stops"])


def test_cancellation_and_decode_failure_are_atomic(moving, monkeypatch):
    source, project, region = moving
    paint(region, 4)
    before = copy.deepcopy(project)
    with pytest.raises(PropagationCancelled):
        propagate(source, project, "auto", 0, 24, progress=lambda done, total: done < 3)
    assert project == before
    class Broken:
        def isOpened(self): return True
        def get(self, _): return 0
        def set(self, *args): pass
        def read(self): return False, None
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Broken())
    with pytest.raises(ValueError, match="decode"):
        propagate(source, project, "auto", 0, 24)
    assert project == before


def test_manual_polygon_moves_without_leaving_static_shape_behind(moving):
    source, project, _ = moving
    region = masks.add_region(project, 4, [[54/192,44/128], [68/192,44/128], [68/192,56/128], [54/192,56/128]])
    result, report = propagate(source, project, region["id"], 0, 24)
    assert report["frames"] == 23
    d = masks.region_at(result, 23, (128, 192))
    expected = np.zeros((128, 192), bool)
    expected[63:76, 92:107] = True
    assert iou(d.mask, expected) > .75
    assert not d.mask[48, 58]  # The anchor's old location must not remain.
    a, e = masks.brush_layers(result, 23, (128, 192))
    masks.set_brush(result, 23, a, e)
    assert result["brushes"]["23"]["replace_shape"]
    assert 23 in manual_frames(result)


def test_no_anchors_and_invalid_intervals_do_not_change_project(moving):
    source, project, _ = moving
    before = copy.deepcopy(project)
    with pytest.raises(ValueError, match="No manually"):
        propagate(source, project, "auto", 0, 24)
    with pytest.raises(ValueError, match="interval"):
        propagate(source, project, "auto", 5, 5)
    assert project == before


def test_new_scene_cut_is_detected_without_detector_scan(tmp_path):
    source = tmp_path / "generated-cut.avi"
    w = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 6, (96, 64))
    for i in range(6):
        w.write(np.full((64, 96, 3), 20 if i < 3 else 240, np.uint8))
    w.release()
    p = masks.inspect_source(source)
    r = masks.add_region(p, 1, [[.2,.2], [.4,.2], [.4,.4], [.2,.4]])
    result, report = propagate(source, p, r["id"], 0, 6)
    assert {"frame": 3, "reason": "cut"} in report["stops"]
    assert "3" not in result["brushes"]


def test_occlusion_stops_tracking_before_painting_background(moving):
    from kukkiri import mask_propagation
    source, project, region = moving
    paint(region, 4)
    gray = mask_propagation._gray
    # Test the reliability guard directly with a local disappearance, keeping
    # most of the surrounding frame identical and the scene-cut gate false.
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 4)
    _, f = cap.read()
    cap.release()
    a = gray(f, (128, 192))
    b = a.copy()
    b[28:100, 32:130] = 10
    add, erase = mask_propagation.correction_layers(region, 4, (128, 192))
    assert not mask_propagation._scene_cut(a, b)
    _, _, reliable = mask_propagation._Motion().warp(a, b, add, erase)
    assert not reliable


def test_rotation_zoom_subpixel_motion_preserves_shape_from_anchor(tmp_path):
    import runpy
    from pathlib import Path
    demo = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "generate_propagation_sample.py"))
    source, project, truth = demo["generate"](tmp_path)
    result, report = propagate(source, project, "generated-region", 0, 96)
    scores = [iou(masks.unpack_mask(edit["add"]), truth[int(f)])
              for f, edit in result["brushes"].items() if edit.get("propagated")]
    assert report["frames"] == 92
    assert min(scores) > .88 and np.mean(scores) > .93
    assert result["samples"] == project["regions"][0]["samples"]


def test_saved_propagated_masks_reach_crop_and_restore_blending(moving, tmp_path):
    import torch
    from kukkiri.streaming import JobSource, restore_stream
    source, project, region = moving
    paint(region, 12)
    propagated, report = propagate(source, project, "auto", 0, 24)
    path = tmp_path / "generated-restoration-masks.json"
    masks.save(dict(project, regions=[propagated]), path)
    project = masks.load(path, source)
    class Frames:
        fps = 12
        def __getitem__(self, frame):
            return torch.full((128, 192, 3), 10, dtype=torch.uint8)
        def iter_batches(self):
            for start in range(0, 24, 4):
                yield [self[f] for f in range(start, min(24, start + 4))]
        def release(self, frame): pass
        def stop(self): pass
    class Restorer:
        device = "cpu"
        def restore_canvas(self, crops):
            return np.full(crops.shape, 200, dtype=np.uint8)
    frames, jobs, stats = Frames(), JobSource(24), {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    masks.produce_jobs(project, frames, jobs, stats)
    assert "error" not in stats
    output = []
    touched = restore_stream(jobs, frames, Restorer(), lambda fi, value: output.append((fi, value.clone())), min_ahead=1)
    assert touched == set(range(24)) and stats["reviewed_frames"] == touched
    for fi, value in output:
        assert (value[46+fi, 53+2*fi] == 200).all()  # Propagated patch center.
        assert (value[0, 0] == 10).all()
    assert masks.load(path, source) == project


@pytest.mark.parametrize("command", ["restore", "detect"])
@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "0", "1.01", "bad"])
def test_invalid_confidence_rejected_before_decoding(command, value):
    from kukkiri import cli
    args = [command, "not-opened.mp4", "--threshold", value]
    if command == "detect":
        args += ["-o", "unused.json"]
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    assert e.value.code == 2


@pytest.mark.parametrize("threshold,expected", [(None, .16), (.11, .11)])
def test_detection_cli_threshold_reaches_model_and_saved_project(moving, monkeypatch, tmp_path, threshold, expected):
    from kukkiri import cli, health, weights, detector
    source, project, _ = moving
    monkeypatch.setattr(cli, "env_problem", lambda: None)
    monkeypatch.setattr(health, "start_log_file", lambda *a: None)
    monkeypatch.setattr(weights, "detector_checkpoint", lambda p: p / "generated-detector.pth")
    values = []
    class Detector:
        def __init__(self, *a, threshold, **kw):
            values.append(threshold)
    monkeypatch.setattr(detector, "CensorDetector", Detector)
    def scan(*args, threshold, **kwargs):
        assert threshold == pytest.approx(expected)
        return dict(project, detector={"threshold": threshold})
    monkeypatch.setattr(masks, "scan", scan)
    output = tmp_path / "generated-detected.json"
    args = ["detect", str(source), "-o", str(output), "--device", "cpu", "--sensitivity", "high"]
    if threshold is not None:
        args += ["--threshold", str(threshold)]
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    assert e.value.code == 0 and values == pytest.approx([expected])
    assert masks.load(output, source)["detector"]["threshold"] == pytest.approx(expected)
