import queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import cli, remaster, split
from kukkiri.detector import Detection
from kukkiri.geometry import blend_mask, clip_window, frame_window
from kukkiri.streaming import JobSource, SpanEmitter, _blend_frame_gpu
from kukkiri.tracker import GappedTracker, Track


def det(x=20, y=20, width=24, height=24, label=0):
    mask = np.zeros((96, 96), bool)
    mask[y:y + height, x:x + width] = True
    # Detector masks need not have the same resolution as the video.
    return Detection((x * 10, y * 10, (x + width) * 10, (y + height) * 10), 0.9, label, mask)


def test_gap_masks_move_instead_of_jumping_to_an_endpoint():
    tr = Track(0)
    tr.add(0, det())
    tr.add(4, det(x=28))
    for fi in range(5):
        expected = det(x=20 + fi * 2)
        assert tr.boxes[fi] == expected.box
        np.testing.assert_array_equal(tr.masks[fi], expected.mask)


def test_gap_masks_resize_with_the_region_and_do_not_mutate_detections():
    a, b = det(), det(x=28, y=24, width=32, height=32)
    original_a, original_b = a.mask.copy(), b.mask.copy()
    tr = Track(0)
    tr.add(0, a)
    tr.add(2, b)
    np.testing.assert_array_equal(tr.masks[1], det(x=24, y=22, width=28, height=28).mask)
    np.testing.assert_array_equal(a.mask, original_a)
    np.testing.assert_array_equal(b.mask, original_b)


def test_gap_keeps_both_endpoint_silhouettes():
    a, b = det(), det(x=28)
    a.mask[25:38, 25:38] = False
    tr = Track(0)
    tr.add(0, a)
    tr.add(2, b)
    np.testing.assert_array_equal(tr.masks[1], det(x=24).mask)


def test_box_only_detections_can_still_bridge_a_gap():
    tr = Track(0)
    tr.add(0, Detection((0, 0, 20, 20), 0.9))
    tr.add(2, Detection((4, 0, 24, 20), 0.9))
    assert tr.boxes[1] == (2, 0, 22, 20) and not tr.masks


@pytest.mark.parametrize("gap,expected", [(0, 2), (6, 2), (12, 1)])
def test_configured_gap_bridges_only_within_the_limit(gap, expected):
    tk, tracks = GappedTracker(max_gap=gap, min_length=1), []
    for fi in range(12):
        tracks += tk.push(fi, [det()] if fi in (0, 11) else [])
    tracks += tk.finish()
    assert len(tracks) == expected
    if expected == 1:
        assert sorted(tracks[0].boxes) == list(range(12))
        assert sorted(tracks[0].masks) == list(range(12))


def run_detection(monkeypatch, per_frame, cuts=None, gap=12, min_length=1, padding=12):
    n = len(per_frame)
    monkeypatch.setattr(remaster, "_cut_flags", lambda *a: (cuts or [False] * n, None))
    class Detector:
        def detect_frames(self, batch, batch_size=32):
            return per_frame
    bq = queue.Queue()
    bq.put([torch.zeros((96, 96, 3), dtype=torch.uint8)] * n)
    bq.put(None)
    source = JobSource(n)
    stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    remaster._detect_loop(Detector(), bq, GappedTracker(max_gap=gap, min_length=min_length),
                          SpanEmitter(min_length=min_length), source, stats, 0.3, mask_padding=padding)
    return source, stats


def test_long_gap_schedules_every_frame_with_padding(monkeypatch):
    source, stats = run_detection(monkeypatch, [[det()]] + [[]] * 10 + [[det()]])
    assert sorted(source.by_frame) == list(range(12))
    assert all(source.by_frame[fi][0].mask_padding == 12 for fi in range(12))
    assert stats["n_tracks"] == 1


def test_gap_does_not_cross_scene_cuts_or_extend_track_ends(monkeypatch):
    source, stats = run_detection(monkeypatch, [[], [det()], [], [], [det()], []],
                                  cuts=[False, False, False, True, False, False])
    assert sorted(source.by_frame) == [1, 4]
    assert stats["n_tracks"] == 2


@pytest.mark.parametrize("minimum,frames", [(1, [0]), (2, [])])
def test_single_frame_finds_are_optional(monkeypatch, minimum, frames):
    source, _ = run_detection(monkeypatch, [[det()], []], min_length=minimum)
    assert sorted(source.by_frame) == frames


def test_faces_stay_excluded_with_coverage_settings(monkeypatch):
    source, stats = run_detection(monkeypatch, [[det(label=2)]] * 3)
    assert not source.by_frame and stats["n_face_tracks"] == 1


def test_padding_expands_alpha_and_actual_blended_output():
    mask = np.zeros((100, 100), bool)
    mask[40:60, 40:60] = True
    rect = (0, 0, 100, 100)
    original = blend_mask(mask, rect, (100, 100))
    expanded = blend_mask(mask, rect, (100, 100), padding=10)
    assert (expanded >= original).all()
    assert original[50, 32, 0] == 0 and expanded[50, 32, 0] == 1
    frame = np.zeros((100, 100, 3), np.uint8)
    tr = Track(0, masks={0: mask}, mask_padding=10)
    acc = {(0, 0): (torch.full((3, 100, 100), 200.0), 1.0, rect)}
    assert _blend_frame_gpu(0, [tr], acc, frame, (100, 100))
    assert (frame[50, 32] == 200).all() and (frame[0, 0] == 0).all()


def test_padding_grows_both_canvas_types_without_crossing_vr_eye_bounds():
    tr = Track(0, boxes={0: (400, 400, 500, 500)})
    original = frame_window(tr, 0, (960, 1920), 256)
    tr.mask_padding = 100
    padded = frame_window(tr, 0, (960, 1920), 256)
    assert padded[2] - padded[0] > original[2] - original[0]
    tr.bounds = (0, 960)
    for rect in (frame_window(tr, 0, (960, 1920), 256), clip_window(tr, [0], (960, 1920))):
        assert 0 <= rect[0] < rect[2] <= 960
        assert 0 <= rect[1] < rect[3] <= 960


@pytest.mark.parametrize("field,value", [("gap", -1), ("gap", 121), ("min_length", 0),
                                          ("min_length", 31), ("mask_padding", -1), ("mask_padding", 257)])
def test_invalid_config_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        remaster.RemasterConfig(**{field: value})


def test_cli_parses_coverage_settings(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_restore", lambda args: seen.append(args) or 0)
    monkeypatch.setattr(cli, "_nvidia_gpu_count", lambda: 1)
    with pytest.raises(SystemExit) as result:
        cli.main(["restore", "input.mp4", "--gap", "12", "--min-track-length", "1", "--mask-padding", "16"])
    assert result.value.code == 0
    assert (seen[0].gap, seen[0].min_track_length, seen[0].mask_padding) == (12, 1, 16)


@pytest.mark.parametrize("flag,value", [("--gap", "-1"), ("--gap", "121"), ("--gap", "1.5"),
                                        ("--min-track-length", "0"), ("--mask-padding", "257")])
def test_cli_rejects_invalid_coverage_before_processing(flag, value):
    with pytest.raises(SystemExit) as result:
        cli.main(["restore", "input.mp4", flag, value])
    assert result.value.code == 2


def test_changing_coverage_invalidates_split_resume_identity(tmp_path):
    src = tmp_path / "input.mp4"
    src.write_bytes(b"video")
    cfg = remaster.RemasterConfig(gap=12, min_length=1, mask_padding=16)
    identity = split._identity(src, cfg, None, tmp_path)
    assert identity != split._identity(src, remaster.RemasterConfig(), None, tmp_path)
    assert (identity["config"]["gap"], identity["config"]["min_length"], identity["config"]["mask_padding"]) == (12, 1, 16)


def test_cli_passes_coverage_into_the_restoration_config(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_RAN", [False])
    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    args = SimpleNamespace(model="kiyo-v4", max_1080p=False, sensitivity="high", keep_fps=False,
                           full_frame=False, codec="h264", gap=18, min_track_length=1, mask_padding=24,
                           threshold=None, ffmpeg="ffmpeg", previews=False, temporal_smoothing=.6)
    seen = []
    def restore(*a, config, **kw):
        seen.append(config)
        return SimpleNamespace(output="output.mp4", frames_touched=1, frames=1, total_s=1)
    assert cli._run_remaster(restore, tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path, args) == 0
    assert (seen[0].gap, seen[0].min_length, seen[0].mask_padding) == (18, 1, 24)
    assert seen[0].temporal_smoothing == .6


def test_face_only_result_explains_why_no_frames_were_restored(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_RAN", [False])
    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    args = SimpleNamespace(model="kiyo-v4", max_1080p=False, sensitivity="high", keep_fps=False,
                           full_frame=False, codec="h264", threshold=None, ffmpeg="ffmpeg", previews=False)
    result = SimpleNamespace(output="output.mp4", frames_touched=0, frames=73, total_s=1,
                             n_face_tracks=1, n_tracks=0)
    cli._run_remaster(lambda *a, **kw: result, tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path, args)
    message = capsys.readouterr().err
    assert "classified the detected regions as faces" in message
    assert "no mosaics found" not in message
