"""Damaged videos get one working copy that every reader numbers identically (generated clips only)."""
import json
import os
import subprocess
from pathlib import Path

import cv2
import pytest

from kukkiri import mask_review, working_source
from kukkiri.detection_scan import DecodeFailure, FFmpegCapture

FRAMES = 120  # 4 s at 30 fps


def _clip(path: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=4",
                    "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _with_gap(clean: Path, path: Path) -> Path:
    data = clean.read_bytes()
    path.write_bytes(data[:len(data)*2//5] + data[len(data)*2//5 + len(data)//8:])
    return path


def _opencv_frames(path):
    cap = cv2.VideoCapture(str(path)); count = 0
    while cap.read()[0]: count += 1
    cap.release(); return count


def _detection_frames(path):
    project = mask_review.inspect_source(path)
    cap = FFmpegCapture(path, project, 0, project['frames']); count = 0
    try:
        while cap.read()[0]: count += 1
    except DecodeFailure:
        return -count
    finally:
        cap.release()
    return count


@pytest.fixture
def clean(tmp_path):
    return _clip(tmp_path/'clean.mkv')


def test_clean_video_needs_no_copy(clean):
    health = working_source.check(clean)
    assert not health.needs_copy and health.frames == FRAMES and health.summary() == 'no damage found'
    assert working_source.ensure(clean) == (clean, health)
    assert working_source.existing(clean) is None


def test_missing_data_is_repaired_onto_one_timeline_that_readers_agree_on(clean, tmp_path):
    damaged = _with_gap(clean, tmp_path/'damaged.mkv')
    health = working_source.check(damaged)
    assert health.needs_copy and health.missing > 0 and health.frames < FRAMES

    copy, reported = working_source.ensure(damaged)
    assert copy == working_source.copy_path(damaged) and reported.needs_copy
    assert copy.parent == damaged.with_name(damaged.name + '.kukkiri-cache')
    # The copy holds the whole timeline; the editor and detection count it alike.
    assert _opencv_frames(copy) == _detection_frames(copy) == FRAMES
    assert not working_source.check(copy).needs_copy

    built = copy.stat().st_mtime_ns
    assert working_source.ensure(damaged) == (copy, None)  # reused, not rebuilt
    assert copy.stat().st_mtime_ns == built


def test_copy_is_dropped_when_the_original_changes(clean, tmp_path):
    damaged = _with_gap(clean, tmp_path/'damaged.mkv')
    copy, _ = working_source.ensure(damaged)
    assert working_source.existing(damaged) == copy
    stat = damaged.stat()
    os.utime(damaged, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert working_source.existing(damaged) is None
    assert working_source.decode_source(damaged) == damaged


def test_mask_projects_keep_the_file_they_were_made_on(clean, tmp_path):
    damaged = _with_gap(clean, tmp_path/'damaged.mkv')
    copy, _ = working_source.ensure(damaged)
    on_original, on_copy = tmp_path/'original.kukkiri-masks.json', tmp_path/'copy.kukkiri-masks.json'
    on_original.write_text(json.dumps(mask_review.new_project(damaged, 160, 96, 30., FRAMES)))
    on_copy.write_text(json.dumps(mask_review.new_project(copy, 160, 96, 30., FRAMES)))
    assert working_source.decode_source(damaged) == copy
    assert working_source.decode_source(damaged, tmp_path/'missing.json') == copy
    assert working_source.decode_source(damaged, on_copy) == copy
    assert working_source.decode_source(damaged, on_original) == damaged


def test_frame_count_disagreeing_with_the_projects_count_needs_a_copy(clean, monkeypatch):
    # OpenCV sizes projects; a different real count means readers disagree.
    assert working_source.check(clean).expected_frames == FRAMES
    monkeypatch.setattr(working_source, '_opencv_frames', lambda source: FRAMES+30)
    health = working_source.check(clean)
    assert health.needs_copy and health.summary() == f'{FRAMES+30} frames expected, {FRAMES} present'


def test_gpu_decoder_count_disagreeing_with_the_project_needs_a_copy(clean, monkeypatch):
    # Undecodable frames can remain packets; NVDEC's own count exposes them.
    monkeypatch.setattr(working_source, '_nvdec_frames', lambda source: FRAMES-7)
    health = working_source.check(clean)
    assert health.needs_copy and health.summary() == f'{FRAMES} frames expected, GPU decoder reports {FRAMES-7}'
    monkeypatch.setattr(working_source, '_nvdec_frames', lambda source: 0)  # no CUDA: no opinion
    assert not working_source.check(clean).needs_copy


def test_mp4_without_its_index_is_reported_unreadable(tmp_path):
    clip = tmp_path/'clip.mp4'
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
    data = clip.read_bytes()
    cut = tmp_path/'cut.mp4'
    cut.write_bytes(data[:len(data)//2] if data.find(b'moov') > len(data)//2 else data[data.find(b'mdat')-4:])
    health = working_source.check(cut)
    assert health.unreadable and not health.needs_copy and health.summary().startswith('unreadable')


def test_gui_checks_added_videos_and_reads_the_working_copy(clean, tmp_path, monkeypatch):
    gui = pytest.importorskip("kukkiri.gui")
    from PySide6.QtWidgets import QApplication
    import time
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path/'config'))
    monkeypatch.setenv("KUKKIRI_SOURCE_CHECK", "1")
    monkeypatch.setattr(gui.MainWindow, "_check_update", lambda self: None)
    from PySide6.QtCore import QSettings
    from kukkiri import i18n
    # Never read or write the person's own app settings (language, projects).
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("language", "en")
    monkeypatch.setattr(gui, "QSettings", lambda *args: settings)
    monkeypatch.setattr(i18n, "_lang", i18n.language())  # Restored after the test.
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()
    try:
        damaged = _with_gap(clean, tmp_path/'damaged.mkv')
        window.add_files([str(clean), str(damaged)])
        deadline = time.monotonic() + 120
        while any(job.status in gui.PREPARING for job in window.jobs) and time.monotonic() < deadline:
            app.processEvents(); time.sleep(.02)
        by_name = {job.src.name: job for job in window.jobs}
        assert all(job.status == "Waiting" for job in window.jobs)
        assert by_name['clean.mkv'].read_src is None and window._decode_src(by_name['clean.mkv']) == clean
        assert window._decode_src(by_name['damaged.mkv']) == working_source.copy_path(damaged)
        assert 'repaired working copy' in window.log.toPlainText()
        assert str(tmp_path) not in window.log.toPlainText()  # names only, no folders
    finally:
        window.close(); app.processEvents()
