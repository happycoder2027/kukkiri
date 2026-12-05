import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import mask_review as masks, remaster, cli
from kukkiri.streaming import JobSource

RECT = [[.2, .2], [.4, .2], [.4, .5], [.2, .5]]


@pytest.fixture
def project(tmp_path):
    source = tmp_path / "synthetic.mp4"
    source.write_bytes(b"synthetic source identity; pixels are not needed by these tests")
    return masks.new_project(source, 100, 80, 10., 10)


class Frames:
    def __init__(self, n=10, fps=10):
        self.n, self.fps = n, fps
        self.stopped = False
    def iter_batches(self):
        for start in range(0, self.n, 4):
            yield [torch.zeros((80, 100, 3), dtype=torch.uint8)] * min(4, self.n - start)
    def stop(self):
        self.stopped = True


def produce(project, n=10, fps=10, offset=0.):
    source = JobSource(n)
    stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    masks.produce_jobs(project, Frames(n, fps), source, stats, offset_s=offset)
    assert "error" not in stats, stats
    return source, stats


def test_compressed_mask_roundtrip_and_corruption():
    original = np.random.default_rng(3).random((31, 47)) > .5
    packed = masks.pack_mask(original)
    np.testing.assert_array_equal(masks.unpack_mask(packed), original)
    with pytest.raises(ValueError):
        masks.unpack_mask({"shape": [1, 1], "data": packed["data"]})


def test_validation_checks_payloads_without_expanding_pixels_and_reuses_originals(project,monkeypatch):
    grid=np.zeros((1080,1920),bool); grid[100:200,300:500]=True
    packed=masks.pack_mask(grid)
    project["regions"]=[{"id":"generated","label":"mosaic","enabled":True,"start":0,"end":1,
                         "samples":{str(f):{"box":[.1,.1,.5,.5],"mask":copy.deepcopy(packed)} for f in (0,1)},"keyframes":[]}]
    project["original_masks"]=masks.original_snapshot(project)
    def forbidden(*a,**kw): pytest.fail("Validation must not expand full pixel grids")
    monkeypatch.setattr(np,"unpackbits",forbidden)
    calls=[]; original=masks._mask_payload
    def payload(value): calls.append(value); return original(value)
    monkeypatch.setattr(masks,"_mask_payload",payload)
    masks.validate(project)
    assert len(calls)==1  # Same packed coverage and original snapshot checked once.
    bad=project["original_masks"]["regions"][0]["samples"]["0"]["mask"]
    bad["data"]="invalid!"
    with pytest.raises(ValueError): masks.validate(project)


@pytest.mark.parametrize("corruption",["truncated","trailing","wrong-size","invalid-base64"])
def test_fast_validation_preserves_compressed_stream_checks(project,corruption):
    import base64
    grid=np.ones((32,40),bool); packed=masks.pack_mask(grid)
    raw=base64.b64decode(packed["data"])
    if corruption=="truncated": packed["data"]=base64.b64encode(raw[:-1]).decode()
    elif corruption=="trailing": packed["data"]=base64.b64encode(raw+b"extra").decode()
    elif corruption=="wrong-size": packed["shape"]=[33,40]
    else: packed["data"]="not base64!"
    project["regions"]=[{"id":"generated","enabled":True,"start":0,"end":0,
                         "samples":{"0":{"box":[0,0,1,1],"mask":packed}},"keyframes":[]}]
    with pytest.raises(ValueError): masks.validate(project)


def test_validation_cache_does_not_accept_boolean_dimensions_as_integer_keys(project):
    packed=masks.pack_mask(np.ones((1,8),bool))
    project["regions"]=[{"id":"generated","enabled":True,"start":0,"end":1,
                         "samples":{str(f):{"box":[0,0,1,1],"mask":copy.deepcopy(packed)} for f in (0,1)},"keyframes":[]}]
    project["regions"][0]["samples"]["1"]["mask"]["shape"][0]=True
    with pytest.raises(ValueError,match="grid size"): masks.validate(project)


def test_projects_are_bound_to_the_source_and_survive_save_load(project, tmp_path):
    masks.add_region(project, 0, RECT, 0, 9)
    path = tmp_path / "masks.json"
    masks.save(project, path)
    assert masks.load(path, Path(project["source"]["path"])) == project
    Path(project["source"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="different or changed"):
        masks.load(path, Path(project["source"]["path"]))


def test_save_keeps_previous_project_as_a_recoverable_backup(project, tmp_path):
    path = tmp_path / "masks.json"
    masks.add_region(project, 0, RECT, 0, 9)
    masks.save(project, path)
    first = path.read_bytes()
    masks.add_region(project, 4, RECT)
    masks.save(project, path)
    assert path.with_name(path.name + ".bak").read_bytes() == first
    assert len(masks.load(path)["regions"]) == 2


def test_carry_eraser_preserves_other_destination_edits(project):
    region = masks.add_region(project, 0, RECT, 0, 9)
    add, erase = masks.brush_layers(region, 0, (80,100))
    erase[25:30,25:30] = 1
    masks.set_brush(region, 0, add, erase)
    add, erase = masks.brush_layers(region, 1, (80,100))
    add[60:65,60:65] = 1
    masks.set_brush(region, 1, add, erase)
    masks.carry_edit(region, 0, 1, (80,100))
    result = masks.region_at(region, 1, (80,100))
    assert result.mask[62,62] and not result.mask[27,27]
    assert not masks.region_at(region, 0, (80,100)).mask[62,62]


def test_keyframes_interpolate_motion_and_scale_to_processing_resolution(project):
    region = masks.add_region(project, 0, RECT, 0, 8)
    shifted = [[x + .4, y + .2] for x, y in RECT]
    masks.set_keyframe(region, 8, shifted)
    det = masks.region_at(region, 4, (160, 200))
    assert det.box == (80, 48, 121, 96) or det.box == (80, 48, 120, 96)
    assert det.mask.any() and masks.region_at(region, 9, (160, 200)) is None


def test_only_enabled_regions_are_scheduled_including_single_frame_edits(project):
    excluded = masks.add_region(project, 0, RECT, 0, 9)
    excluded["label"], excluded["enabled"] = "face", False
    masks.add_region(project, 3, RECT)
    source, stats = produce(project)
    assert list(source.by_frame) == [3]
    assert stats["n_tracks"] == 1


def test_reviewed_classification_is_not_reclassified_by_the_detector(project):
    approved = masks.add_region(project, 0, RECT, 0, 9)
    approved["label"] = "face"  # Deliberately checked by the user in review.
    source, stats = produce(project)
    assert sorted(source.by_frame) == list(range(10))
    assert stats["n_detections"] == 10


def test_trimming_and_fps_reduction_map_back_to_original_frames(project):
    masks.add_region(project, 2, RECT, 2, 8)
    source, _ = produce(project, n=5, fps=5, offset=.2)
    assert sorted(source.by_frame) == [0, 1, 2, 3]  # Original frames 2,4,6,8.


def test_scene_cuts_split_restoration_clips(project):
    masks.add_region(project, 0, RECT, 0, 9)
    project["cuts"] = [5]
    source, stats = produce(project)
    assert stats["n_tracks"] == 2
    assert source.by_frame[4][0].track_id != source.by_frame[5][0].track_id


def test_empty_review_never_falls_back_to_automatic_detection(project):
    source, stats = produce(project)
    assert source.n_jobs == 0 and stats["n_frames"] == 10


def test_mask_changes_invalidate_resume_identity(project, tmp_path):
    from kukkiri.split import _identity
    masks.add_region(project, 0, RECT, 0, 9)
    cfg = remaster.RemasterConfig(mask_review=copy.deepcopy(project))
    before = _identity(Path(project["source"]["path"]), cfg, None, tmp_path)
    project["regions"][0]["enabled"] = False
    after = _identity(Path(project["source"]["path"]), remaster.RemasterConfig(mask_review=project), None, tmp_path)
    assert before != after


def test_reviewed_models_do_not_load_or_run_the_detector(monkeypatch, project, tmp_path):
    from kukkiri import detector, device, restorer
    monkeypatch.setattr(detector, "CensorDetector", lambda *a, **kw: pytest.fail("detector must not load"))
    monkeypatch.setattr(restorer, "VideoRestorer", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(device, "pick", lambda: device.Device.CPU)
    monkeypatch.setattr(device, "half_broken", lambda: False)
    monkeypatch.setattr(remaster, "_small_card", lambda: False)
    det, _ = remaster._build_models(tmp_path, remaster.RemasterConfig(mask_review=project), .2, 1)
    assert det is None


def test_review_cannot_be_mixed_with_whole_picture_or_vr(project):
    with pytest.raises(ValueError):
        remaster.RemasterConfig(mask_review=project, full_frame=True)
    with pytest.raises(ValueError):
        remaster.RemasterConfig(mask_review=project, vr="sbs")


def test_cli_review_config_preserves_section_offset(monkeypatch, project, tmp_path):
    monkeypatch.setattr(cli, "_RAN", [False])
    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    args = SimpleNamespace(model="kiyo-v4", max_1080p=False, sensitivity="normal", keep_fps=False,
                           full_frame=False, codec="h264", threshold=None, ffmpeg="ffmpeg", previews=False,
                           _mask_review=project)
    def restore(*a, config, **kw):
        assert config.mask_review == project and config.review_offset_s == .2
        return SimpleNamespace(output="out.mp4", frames_touched=1, frames=1, total_s=0)
    assert cli._run_remaster(restore, tmp_path / "cut.mp4", tmp_path / "out.mp4", tmp_path, args,
                             original=Path(project["source"]["path"]), section=(.2, .5)) == 0


@pytest.mark.parametrize("merged", [False, True])
def test_saved_regions_flow_through_the_original_crop_and_blend_pipeline(monkeypatch, project, tmp_path, merged):
    from kukkiri.streaming import restore_stream
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    region = masks.add_region(project, 0, RECT, 0, 9)
    project["original_masks"] = masks.original_snapshot(project)
    if merged:
        add, erase = masks.brush_layers(region, 3, (80,100))
        masks.brush_line(add, erase, (.3,.4), (.5,.4), 4, (80,100))
        masks.set_brush(region, 3, add, erase)
        other = masks.add_region(project, 3, [[.35,.2],[.6,.2],[.6,.5],[.35,.5]], 3,6)
        project, _ = masks.merge_selected(project, [region["id"], other["id"]], 0,10)
    path = tmp_path / "saved-masks.json"
    masks.save(project, path)
    project = masks.load(path)
    before_file, before_project = path.read_bytes(), copy.deepcopy(project)
    class Store(Frames):
        device, hw = "cpu", (80, 100)
        def __init__(self):
            super().__init__()
            self.values = [torch.full((80, 100, 3), 10 + i, dtype=torch.uint8) for i in range(10)]
        def __getitem__(self, frame):
            return self.values[frame]
        def iter_batches(self):
            for start in range(0, 10, 4):
                yield self.values[start:start + 4]
        def release(self, frame):
            pass
    class SyntheticRestorer:
        device = "cpu"
        def restore_canvas(self, crops):
            return np.full(crops.shape, 200, dtype=np.uint8)
    store, source = Store(), JobSource(10)
    stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    masks.produce_jobs(project, store, source, stats)
    output = []
    touched = restore_stream(source, store, SyntheticRestorer(), lambda fi, frame: output.append((fi, frame.clone())), min_ahead=1)
    assert touched == set(range(10))
    assert stats["reviewed_frames"] == touched
    assert project == before_project and path.read_bytes() == before_file
    assert masks.load(path) == before_project
    assert [fi for fi, _ in output] == list(range(10))
    for fi, frame in output:
        assert (frame[25, 30] == 200).all()
        assert (frame[0, 0] == 10 + fi).all()  # Background remains untouched.


def test_staged_planning_retains_masks_for_earlier_jobs(project):
    from kukkiri import staged
    project["frames"] = 220
    masks.add_region(project, 0, RECT, 0, 219)
    class PlanningFrames(Frames):
        _low = 0
        def __len__(self):
            return self.n
        def release(self, frame):
            self._low = frame + 1
    frames = PlanningFrames(n=220)
    stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    events = staged.plan(lambda recorder: masks.produce_jobs(project, frames, recorder, stats), frames, 220)
    assert "error" not in stats
    jobs = [event[1] for event in events if event[0] == "job"]
    assert len(jobs) >= 3
    assert all(frame in track.boxes and frame in track.masks for _, track, span, _ in jobs for frame in span)


@pytest.mark.parametrize("omitted_frame", [None, 3])
@pytest.mark.parametrize("temporal_smoothing", [0., .6])
def test_reviewed_restore_reaches_final_mux_and_rejects_missing_frames(tmp_path, monkeypatch, caplog, capsys, omitted_frame, temporal_smoothing):
    """Exercise statistics JSON and the real encoder/muxer on generated media."""
    import json
    import logging
    import shutil
    import subprocess
    from kukkiri import streaming, health
    from kukkiri.video_io import probe

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("needs ffmpeg and ffprobe")
    monkeypatch.setenv("KUKKIRI_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(health, "start_heartbeat", lambda **kw: None)
    src, dst = tmp_path / "generated-shapes.mp4", tmp_path / "restored-shapes.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=100x80:rate=10:duration=1", "-f", "lavfi", "-i",
                    "sine=duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    project = masks.new_project(src, 100,80,10.,10)
    a = masks.add_region(project, 0, RECT, 0,9)
    b = masks.add_region(project, 3, [[.35,.2],[.6,.2],[.6,.5],[.35,.5]], 3,6)
    project["original_masks"] = masks.original_snapshot(project)
    project, _ = masks.merge_selected(project, [a["id"], b["id"]], 0,10)
    mask_path = tmp_path / "masks.json"
    masks.save(project, mask_path)
    before = mask_path.read_bytes()

    class SyntheticRestorer:
        device = "cpu"
        def warm(self, size):
            pass
        def restore_canvas(self, crops):
            return np.full(crops.shape, 200, dtype=np.uint8)
    monkeypatch.setattr(remaster, "_load_models", lambda *a: (None, SyntheticRestorer()))
    if omitted_frame is not None:
        original_restore = streaming.restore_stream
        def omit(*a, **kw):
            return original_restore(*a, **kw) - {omitted_frame}
        monkeypatch.setattr(streaming, "restore_stream", omit)
    progress = []
    caplog.set_level(logging.INFO, logger="kukkiri.remaster")
    (tmp_path/'primary.pth').write_bytes(b'generated fake model identity; inference is mocked')
    from kukkiri.render_cache import default_dir as render_cache_dir
    monkeypatch.delenv('KUKKIRI_RENDER_CACHE_DIR',raising=False)
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'user-cache'))
    monkeypatch.setenv('XDG_CACHE_HOME',str(tmp_path/'user-cache'))
    from kukkiri import render_identity
    namespace=render_identity.model_namespace
    def shared_fingerprints(weights,cfg,root,*args):
        assert root==render_cache_dir() and root!=render_cache_dir(src)
        return namespace(weights,cfg,root,*args)
    monkeypatch.setattr(render_identity,'model_namespace',shared_fingerprints)
    cache_root=tmp_path/'cache' if omitted_frame is not None else render_cache_dir(src)
    config = remaster.RemasterConfig(mask_review=masks.project_without_original(masks.load(mask_path)),
                                     temporal_smoothing=temporal_smoothing,
                                     render_cache_dir=str(cache_root) if omitted_frame is not None else None)
    if omitted_frame is not None:
        with pytest.raises(RuntimeError, match="Saved masks were scheduled but not restored on 1 frames"):
            remaster._remaster_once(src, dst, tmp_path, config=config, progress=progress.append)
        assert not dst.exists()
        assert not any(ev.stage == "remux" for ev in progress)
    else:
        result = remaster._remaster_once(src, dst, tmp_path, config=config, progress=progress.append)
        assert result.frames == result.frames_touched == 10
        assert probe(dst)["nb_frames"] == 10
        assert progress[-1].stage == "remux" and progress[-1].pct == 100.
        report = next(r.message for r in caplog.records if r.message.startswith("remaster (detect + restore + encode):"))
        stats = json.loads(report[report.index("{"):])
        assert stats["n_reviewed_frames"] == stats["n_frames_touched"] == 10
        assert "reviewed_frames" not in stats
        timing_line = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("performance: "))
        timing = json.loads(timing_line.removeprefix("performance: "))
        assert timing["primary_clips"] >= 1 and timing["primary_s"] >= 0
        assert timing["ltx_clips"] == 0 and timing["ltx_s"] == 0
        if temporal_smoothing:
            assert timing["temporal"]["blended_region_frames"] > 0
    assert mask_path.read_bytes() == before
    assert list(cache_root.glob('kukkiri-v1-*.kclip'))  # Pending cache writes drain on success and failure.


def test_box_only_detections_do_not_restore_the_whole_context_crop(project):
    region = {"id": "auto-0", "label": "mosaic", "enabled": True, "start": 0, "end": 0,
              "samples": {"0": {"box": [.2, .2, .4, .5], "mask": None}}, "keyframes": []}
    detection = masks.region_at(region, 0, (80, 100))
    assert detection.mask is not None and detection.mask.any()
    assert not detection.mask[0, 0] and detection.mask[70, 70]


def test_native_decoder_stride_prevents_frame_rate_metadata_drift(project):
    masks.add_region(project, 9, RECT)
    frames = Frames(n=10, fps=9.)
    frames.stride = 1
    source = JobSource(10)
    stats = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": []}
    masks.produce_jobs(project, frames, source, stats)
    assert sorted(source.by_frame) == [9]


def test_painted_masks_reach_the_restoration_scheduler_and_eraser_can_remove_a_frame(project):
    region = masks.add_region(project, 0, RECT, 0, 9)
    add, erase = masks.brush_layers(region, 3, (80, 100))
    erase[:] = 1
    masks.set_brush(region, 3, add, erase)
    source, _ = produce(project)
    assert sorted(source.by_frame) == [0, 1, 2, 4, 5, 6, 7, 8, 9]


def test_paint_after_erase_restores_only_the_repainted_pixels(project):
    region = masks.add_region(project, 0, RECT, 0, 9)
    add, erase = masks.brush_layers(region, 0, (80, 100))
    masks.brush_line(add, erase, (.3, .3), (.3, .3), 20, (80, 100), erasing=True)
    masks.brush_line(add, erase, (.3, .3), (.3, .3), 4, (80, 100), erasing=False)
    masks.set_brush(region, 0, add, erase)
    det = masks.region_at(region, 0, (80, 100))
    assert det.mask[24, 30] and not det.mask[24, 36]


def test_brush_edits_do_not_enable_an_excluded_region(project):
    region = masks.add_region(project, 0, RECT, 0, 9)
    region["enabled"] = False
    add, erase = masks.brush_layers(region, 0, (80, 100))
    masks.brush_line(add, erase, (.3, .3), (.4, .4), 8, (80, 100))
    masks.set_brush(region, 0, add, erase)
    assert region["enabled"] is False
    source, _ = produce(project)
    assert source.n_jobs == 0


def test_small_eraser_holes_survive_the_final_blend_rim(project):
    from kukkiri.streaming import _blend_frame_gpu
    from kukkiri.tracker import Track
    region = masks.add_region(project, 0, RECT, 0, 9)
    add, erase = masks.brush_layers(region, 0, (80, 100))
    erase[25, 30] = 1
    masks.set_brush(region, 0, add, erase)
    detection = masks.region_at(region, 0, (80, 100))
    track = Track(0)
    track.add(0, detection)
    track.erase_masks[0] = detection.erase_mask
    frame = np.full((80, 100, 3), 10, np.uint8)
    rect = (0, 0, 100, 80)
    acc = {(0, 0): (torch.full((3, 80, 100), 200.), 1., rect)}
    _blend_frame_gpu(0, [track], acc, frame, (80, 100))
    assert (frame[25, 30] == 10).all()
    assert (frame[25, 29] == 200).all()


@pytest.mark.parametrize("start,duration,bounds", [(0., None, (0, 10)), (.2, .3, (2, 5)),
                                                    (.25, .3, (3, 6)), (.8, 5., (8, 10))])
def test_review_frame_range_uses_the_source_time_period(project, start, duration, bounds):
    assert masks.frame_range(project, start, duration) == bounds


@pytest.mark.parametrize("start,duration", [(-1., None), (1., None), (0., 0.), (0., -1.)])
def test_empty_or_invalid_review_period_is_rejected(project, start, duration):
    with pytest.raises(ValueError):
        masks.frame_range(project, start, duration)


def auto_region(region_id, start, end):
    return {"id": region_id, "label": "mosaic", "enabled": True, "start": start, "end": end,
            "keyframes": [], "samples": {str(f): {"box": [.2, .2, .4, .5], "mask": None} for f in range(start, end + 1)}}


def test_scoped_rescan_keeps_automatic_masks_outside_the_period(project):
    project["regions"] = [auto_region("auto-0", 0, 9)]
    project["cuts"] = [3, 8]
    detected = copy.deepcopy(project)
    detected["regions"] = [auto_region("auto-0", 3, 5)]
    detected["cuts"] = []
    merged = masks.merge_scan(project, detected, 3, 6)
    assert sorted((r["start"], r["end"]) for r in merged["regions"]) == [(0, 2), (3, 5), (6, 9)]
    assert merged["cuts"] == [3, 8]
    assert len({r["id"] for r in merged["regions"]}) == 3


def test_scoped_rescan_keeps_brush_edits_without_duplicate_regions(project):
    project["regions"] = [auto_region("auto-0", 0, 9)]
    region = project["regions"][0]
    add, erase = masks.brush_layers(region, 4, (80, 100))
    masks.brush_line(add, erase, (.25, .3), (.3, .3), 4, (80, 100))
    masks.set_brush(region, 4, add, erase)
    detected = copy.deepcopy(project)
    detected["regions"] = [auto_region("auto-0", 3, 5)]
    merged = masks.merge_scan(project, detected, 3, 6)
    assert len(merged["regions"]) == 1
    assert "4" in merged["regions"][0]["brushes"]


def test_rescan_manual_overlap_on_one_frame_does_not_delete_entire_auto_track(project):
    manual = masks.add_region(project, 4, RECT)
    detected = copy.deepcopy(project)
    detected["regions"] = [auto_region("auto-0", 0,9)]
    result = masks.merge_scan(project, detected, 0,10)
    auto = next(r for r in result["regions"] if r["id"].startswith("auto-"))
    for frame in [0,3,5,9]:
        assert masks.region_at(auto, frame, (80,100)) is not None
    assert manual in result["regions"]


def test_detection_reads_only_the_requested_period_and_keeps_absolute_frames(tmp_path):
    import cv2
    from kukkiri.detector import Detection
    source = tmp_path / "generated-section-test.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 48))
    assert writer.isOpened()
    for _ in range(8):
        writer.write(np.full((48, 64, 3), 40, np.uint8))
    writer.release()
    class Detector:
        weights = "synthetic-detector"
        seen = 0
        def detect_frames(self, batch, batch_size=4):
            self.seen += len(batch)
            mask = np.zeros((48, 64), bool)
            mask[10:30, 10:30] = True
            return [[Detection((10, 10, 30, 30), .9, 0, mask)] for _ in batch]
    detector, progress = Detector(), []
    project = masks.scan(source, detector, start_s=.5, duration_s=.75,
                          progress=lambda done, total: progress.append((done, total)))
    assert detector.seen == 3 and project["frames"] == 8
    assert project["scanned_ranges"] == [[2, 5]]
    assert list(project["regions"][0]["samples"]) == ["2", "3", "4"]
    assert progress[-1] == (3, 3)


def test_early_decoder_end_keeps_results_and_never_overwrites_unscanned_tail(tmp_path,monkeypatch):
    import cv2
    from kukkiri.detector import Detection
    source=tmp_path/'generated-short-stream.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),4,(64,48))
    assert writer.isOpened()
    for _ in range(8): writer.write(np.full((48,64,3),40,np.uint8))
    writer.release()
    actual=masks.inspect_source(source)
    declared=dict(actual,frames=234)  # Same 226-frame discrepancy as the real log.
    monkeypatch.setattr(masks,'inspect_source',lambda src:dict(declared))
    class Detector:
        weights='generated-detector'
        def detect_frames(self,batch,**kw):
            mask=np.zeros((48,64),bool);mask[10:30,10:30]=True
            return [[Detection((10,10,30,30),.9,0,mask)] for _ in batch]
    detected=masks.scan(source,Detector(),object_slots=2)
    assert detected['frames']==234 and detected['scanned_ranges']==[[0,8]]
    assert detected['scan_status']=={'complete':False,'first':0,'completed_stop':8,'requested_stop':234}
    assert all(r['end']==7 for r in detected['regions'])
    path=tmp_path/'generated-partial.json';masks.save(detected,path)
    previous=dict(declared,regions=[],cuts=[])
    tail=masks.add_region(previous,20,[[.6,.6],[.8,.6],[.8,.8],[.6,.8]],20,30)
    previous['original_masks']=masks.original_snapshot(previous)
    merged=masks.apply_period_detection(previous,masks.load(path,source),0,234)
    assert any(r['id']==tail['id'] for r in merged['regions'])
    assert merged['scanned_ranges']==[[0,8]] and not merged['scan_status']['complete']
    assert any(masks.region_at(r,3,(48,64)) is not None for r in merged['regions'])


def test_review_batches_fill_trt_engine_and_preserve_every_detection(tmp_path, monkeypatch):
    import cv2
    from kukkiri.detector import Detection
    source = tmp_path / "generated-batch-shapes.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64,48))
    assert writer.isOpened()
    for f in range(64):
        writer.write(np.full((48,64,3), 40 if f < 35 else 220, np.uint8))
    writer.release()
    class Detector:
        weights = "synthetic-detector"
        _trt_batch = 32
        def __init__(self, trt):
            self.trt, self.seen, self.calls = trt, 0, []
            self.mask = np.zeros((48,64), bool)
            self.mask[10:30,10:30] = True
        def detect_frames(self, batch, batch_size):
            self.calls.append((len(batch), batch_size))
            result = [[] if f in (7,8) else [Detection((10,10,30,30),.9,0,self.mask)]
                      for f in range(self.seen, self.seen + len(batch))]
            self.seen += len(batch)
            return result
    pack = masks.pack_mask
    packed = []
    def counted(mask):
        packed.append(1)
        return pack(mask)
    monkeypatch.setattr(masks, "pack_mask", counted)
    pytorch, trt = Detector(False), Detector(True)
    reference = masks.scan(source, pytorch)
    packed.clear()
    accelerated = masks.scan(source, trt)
    assert accelerated == reference
    assert trt.calls == [(32,32),(32,32)]
    assert pytorch.calls == [(4,4)] * 16
    assert trt.seen == 64 and accelerated["cuts"] == [35]
    assert len(packed) == sum(len(r["samples"]) for r in accelerated["regions"])
    assert accelerated["regions"][0]["samples"]["7"]["interpolated"]


def test_review_reencodes_earlier_masks_when_tracker_repairs_a_detection(tmp_path):
    import cv2
    from kukkiri.detector import Detection
    source = tmp_path / "generated-repair-shapes.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64,48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((48,64,3), 40, np.uint8))
    writer.release()
    full = np.zeros((48,64), bool)
    full[10:30,10:30] = True
    damaged = full.copy()
    damaged[15:30,10:30] = False
    class Detector:
        weights = "synthetic-detector"
        def detect_frames(self, batch, batch_size):
            return [[Detection((10,10,30,30),.9,0,mask)] for mask in (full, damaged, full)]
    project = masks.scan(source, Detector())
    np.testing.assert_array_equal(masks.unpack_mask(project["regions"][0]["samples"]["1"]["mask"]), full)


@pytest.mark.parametrize("kind", ["empty", "sparse", "dense", "noncontiguous"])
def test_fast_mask_bounds_match_pixel_coordinates(kind):
    mask = np.zeros((108,192), bool)
    if kind in ("dense", "noncontiguous"):
        mask[3:105,7:180] = True
    elif kind == "sparse":
        mask[10,20] = mask[98,150] = True
    if kind == "noncontiguous":
        mask = mask[::-1,::2]
    ys, xs = np.nonzero(mask)
    expected = (int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)) if len(xs) else None
    assert masks.mask_bounds(mask) == expected


def test_paint_only_masks_skip_empty_erase_projection(project):
    region = masks.add_region(project, 0, RECT, 0,9)
    add, erase = masks.brush_layers(region, 0, (80,100))
    add[55:65,60:70] = 1
    masks.set_brush(region, 0, add, erase)
    det = masks.region_at(region, 0, (80,100))
    assert det.mask[60,65] and det.erase_mask is None


def test_merge_unions_shapes_into_one_region_without_filling_the_rectangle(project):
    masks.add_region(project, 0, RECT, 0, 9)
    masks.add_region(project, 0, [[x + .4, y] for x, y in RECT], 0, 9)
    ids = [r["id"] for r in project["regions"]]
    merged, region_id = masks.merge_selected(project, ids, 0, 10)
    assert len(project["regions"]) == 2 and len(merged["regions"]) == 1
    region = merged["regions"][0]
    detection = masks.region_at(region, 4, (80, 100))
    assert detection.box[0] <= 20 and detection.box[2] >= 80
    assert detection.mask[25, 30] and detection.mask[25, 70]
    assert not detection.mask[25, 50]  # Gap inside the enclosing rectangle remains unmasked.
    source, stats = produce(merged)
    assert stats["n_tracks"] == 1 and source.n_jobs == 1
    assert all(len(tracks) == 1 for tracks in source.by_frame.values())
    assert region["id"] == region_id and region["manual_union"] is True


def test_merge_preserves_regions_outside_selected_period(project):
    a = masks.add_region(project, 0, RECT, 0, 9)
    b = masks.add_region(project, 0, [[x + .1, y] for x, y in RECT], 0, 9)
    merged, region_id = masks.merge_selected(project, [a["id"], b["id"]], 3, 6)
    assert len(merged["regions"]) == 5
    union = next(r for r in merged["regions"] if r["id"] == region_id)
    assert (union["start"], union["end"]) == (3, 5)
    source, _ = produce(merged)
    assert len(source.by_frame[0]) == 2 and len(source.by_frame[4]) == 1 and len(source.by_frame[9]) == 2


def test_merged_masks_keep_eraser_exclusions_until_explicitly_repainted(project):
    a = masks.add_region(project, 0, RECT, 0, 9)
    b = masks.add_region(project, 0, [[x + .4, y] for x, y in RECT], 0, 9)
    add, erase = masks.brush_layers(a, 0, (80, 100))
    erase[25, 30] = 1
    masks.set_brush(a, 0, add, erase)
    merged, _ = masks.merge_selected(project, [a["id"], b["id"]], 0, 10)
    region = merged["regions"][0]
    detection = masks.region_at(region, 0, (80, 100))
    assert detection.erase_mask[25, 30] and not detection.mask[25, 30]
    add, erase = masks.brush_layers(region, 0, (80, 100))
    add[25, 30] = 1
    masks.set_brush(region, 0, add, erase)
    detection = masks.region_at(region, 0, (80, 100))
    assert detection.mask[25, 30]
    assert detection.erase_mask is None or not detection.erase_mask[25, 30]


def test_merge_cancellation_and_excluded_regions_leave_original_unchanged(project):
    a = masks.add_region(project, 0, RECT, 0, 9)
    b = masks.add_region(project, 0, RECT, 0, 9)
    original = copy.deepcopy(project)
    with pytest.raises(ValueError, match="cancelled"):
        masks.merge_selected(project, [a["id"], b["id"]], 0, 10, progress=lambda *a: False)
    assert project == original
    b["enabled"] = False
    with pytest.raises(ValueError, match="enabled"):
        masks.merge_selected(project, [a["id"], b["id"]], 0, 10)


def test_reset_period_restores_original_detections_and_keeps_edits_outside(project):
    project["regions"] = [auto_region("auto-0", 0, 9)]
    project["original_masks"] = masks.original_snapshot(project)
    masks.set_keyframe(project["regions"][0], 0, [[x + .4, y] for x, y in RECT])
    reset = masks.reset_period(project, 3, 6)
    restored = next(r for r in reset["regions"] if r["start"] == 3)
    assert masks.region_at(restored, 4, (80, 100)).box[0] == 20
    before = next(r for r in reset["regions"] if r["start"] == 0)
    assert masks.region_at(before, 1, (80, 100)).box[0] >= 60
    assert masks.region_at(project["regions"][0], 4, (80, 100)).box[0] >= 60


def test_rerun_frame_replaces_only_that_frame_and_updates_originals(project):
    project["regions"] = [auto_region("auto-0", 0, 9)]
    project["original_masks"] = masks.original_snapshot(project)
    detected = dict(project, regions=[auto_region("fresh", 4, 4)])
    detected.pop("original_masks")
    detected["regions"][0]["label"], detected["regions"][0]["enabled"] = "face", False
    result = masks.apply_frame_detection(project, detected, 4)
    source, _ = produce(result)
    assert sorted(source.by_frame) == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    original = masks.original_project(result)
    assert any(r["start"] == 4 and r["end"] == 4 and r["label"] == "face" for r in original["regions"])


def test_original_masks_survive_save_reload_without_becoming_restore_inputs(project, tmp_path):
    project["regions"] = [auto_region("auto-0", 0, 9)]
    project["original_masks"] = masks.original_snapshot(project)
    project["regions"][0]["enabled"] = False
    path = tmp_path / "masks.json"
    masks.save(project, path)
    loaded = masks.load(path, Path(project["source"]["path"]))
    assert loaded["original_masks"]["regions"][0]["enabled"] is True
    assert loaded["regions"][0]["enabled"] is False
    assert "original_masks" not in masks.project_without_original(loaded)


def test_save_rechecks_only_masks_not_checked_before_and_backups_survive_more_saves(project, tmp_path, monkeypatch):
    path = tmp_path / "generated.json"
    masks.add_region(project, 1, [[.1, .1], [.5, .1], [.5, .5], [.1, .5]], 1, 3)
    masks.set_brush(project["regions"][0], 2, np.ones((80, 100), bool), np.zeros((80, 100), bool))
    masks.save(project, path)
    checked = {}
    loaded = masks.load(path, _checked_masks=checked)
    assert checked
    decoded = []
    original = masks._mask_payload
    monkeypatch.setattr(masks, "_mask_payload", lambda value: decoded.append(1) or original(value))
    masks.save(loaded, path, _checked_masks=checked)
    assert not decoded  # Nothing new to check.
    stroke = np.zeros((80, 100), bool); stroke[10:30, 20:60] = True
    masks.set_brush(loaded["regions"][0], 3, stroke, np.zeros((80, 100), bool))
    masks.save(loaded, path, _checked_masks=checked)
    assert decoded  # The new brush payload is checked.
    second = path.read_bytes()
    masks.set_brush(loaded["regions"][0], 1, np.ones((80, 100), bool), np.zeros((80, 100), bool))
    masks.save(loaded, path, _checked_masks=checked)
    # The backup keeps the previous save even though it is linked, not copied.
    assert path.with_name(path.name + ".bak").read_bytes() == second != path.read_bytes()
    masks.save(loaded, path, _checked_masks=checked)
    assert path.with_name(path.name + ".bak").read_bytes() != second


def _brushed(project):
    masks.add_region(project, 1, RECT, 1, 5)
    stroke = np.zeros((80, 100), bool); stroke[10:30, 20:60] = True
    for frame in (2, 3):  # The same stroke twice: one stored payload.
        masks.set_brush(project["regions"][0], frame, stroke, np.zeros((80, 100), bool))
    project["original_masks"] = masks.original_snapshot(project)
    return project


def test_saved_file_stores_each_distinct_mask_once_and_loads_the_same_project(project, tmp_path):
    import json
    path = tmp_path / "generated.json"
    _brushed(project)
    masks.save(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    inline = json.dumps(project, separators=(",", ":"))
    assert data["version"] == masks.FILE_VERSION and '"data"' not in path.read_text(encoding="utf-8")
    assert len(data["mask_payloads"]) == len(set(data["mask_payloads"]))
    assert inline.count('"data"') > len(data["mask_payloads"])  # Duplicates were folded.
    assert path.stat().st_size < len(inline)
    loaded = masks.load(path)
    assert loaded == project
    assert masks.fingerprint(loaded) == masks.fingerprint(project)


def test_version_1_file_is_no_longer_read(project, tmp_path):
    import json
    path = tmp_path / "generated.json"
    _brushed(project)
    path.write_text(json.dumps(project), encoding="utf-8")  # The older inline layout.
    with pytest.raises(ValueError, match="Unsupported mask file version"):
        masks.load(path)


@pytest.mark.parametrize("bad", [5, -1, "0", None])
def test_bad_payload_reference_is_rejected(project, tmp_path, bad):
    import json
    path = tmp_path / "generated.json"
    _brushed(project)
    masks.save(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    def first_ref(value):
        if isinstance(value, dict):
            if "payload" in value: return value
            value = list(value.values())
        if isinstance(value, list):
            for item in value:
                if (found := first_ref(item)) is not None: return found
    first_ref(data["regions"])["payload"] = bad if bad != 5 else len(data["mask_payloads"])
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        masks.load(path)


def test_load_reports_its_stages(project, tmp_path):
    path = tmp_path / "generated.json"
    _brushed(project)
    masks.save(project, path)
    stages = []
    masks.load(path, progress=lambda text, done=-1, total=-1: stages.append(text))
    assert stages[0].startswith("Reading the mask file") and stages[-1].startswith("Checking regions")
    assert any("1 mask regions" in text for text in stages)
