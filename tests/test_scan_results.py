"""Tracking in a child process gives the same project as on the coordinator thread (generated clips only)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from kukkiri import mask_instances as instances, mask_review as masks, scan_results
from kukkiri.detector import Detection

HW = (64, 96)
FRAMES = 30


def rect(x, y=18, w=18, h=24, score=.9):
    mask = np.zeros(HW, bool); mask[y:y+h, x:x+w] = True
    return instances.from_mask(mask, HW, score)


@pytest.fixture
def video(tmp_path):
    source = tmp_path/'generated-results-process.mp4'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 10, (96, 64))
    assert writer.isOpened()
    for fi in range(FRAMES):
        writer.write(np.full((64, 96, 3), 35 if fi < 17 else 200, np.uint8))  # one scene cut
    writer.release(); return source


class Detector:
    """Pipelined (coordinator) scan with deterministic generated proposals."""
    backend = 'generated'; weights = 'generated-fake-weights'; device = 'cpu'; review_batch_size = 4

    def __init__(self): self.cursor = 0

    def scan_preparer(self):
        from kukkiri.detection_pipeline import PreparedFrames, scene_counts
        self.cursor = 0
        return SimpleNamespace(prepare=lambda frames: PreparedFrames(frames, scene_counts=[scene_counts(f) for f in frames]),
                               close=lambda: None, workers=1)

    def detect_frames(self, frames, **kwargs):
        output = []
        for frame in range(self.cursor, self.cursor+len(frames)):
            if frame % 7 == 3: output.append([])                                   # gap
            elif frame % 3 == 0: output.append([rect(4, w=40)])                   # joined pair
            else: output.append([rect(4, w=18), rect(26, w=18), rect(60, y=4, w=20, h=12)])
            output[-1] += [Detection((0, 0, 8, 8), .5, 1, None)]                   # ignored label
        self.cursor += len(frames)
        return output


def _scan(source, mode, monkeypatch, detector=None, **options):
    monkeypatch.setenv('KUKKIRI_DETECT_RESULTS_PROCESS', mode)
    detector = detector or Detector()
    project = masks.scan(source, detector, **options)
    assert detector.last_scan_timing['results_process'] is (mode == '1')
    return project, detector.last_scan_timing


@pytest.mark.parametrize('slots', [0, 3])
def test_child_process_tracking_matches_the_coordinator_thread(video, monkeypatch, tmp_path, slots):
    monkeypatch.setenv('KUKKIRI_DEVICE', 'cpu'); monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE', '1')
    expected, _ = _scan(video, '0', monkeypatch, object_slots=slots)
    actual, timing = _scan(video, '1', monkeypatch, object_slots=slots, checkpoint_dir=tmp_path/'progress')
    strip = lambda project: {k: v for k, v in project.items() if k not in ('regions', 'original_masks', 'detector')}
    def regions(project):  # object groups get fresh ids per scan
        return [{k: v for k, v in r.items() if k not in ('id', 'object_id', 'slot_group')} for r in project['regions']]
    assert strip(actual) == strip(expected) and actual['cuts'] == [17]
    assert regions(actual) == regions(expected) and sum(len(r['samples']) for r in actual['regions']) > 0
    assert actual['detector'].get('dropped_proposals') == expected['detector'].get('dropped_proposals')
    assert timing['frames'] == FRAMES and timing['tracking_s'] > 0 and 'results_send_s' in timing
    if slots: assert timing['slot_native_splits'] > 0


def test_child_process_resumes_saved_batches(video, monkeypatch, tmp_path):
    monkeypatch.setenv('KUKKIRI_DEVICE', 'cpu'); monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE', '1')
    expected, _ = _scan(video, '0', monkeypatch, object_slots=3)

    def stop_after_twelve(done, total):
        if done >= 12: raise RuntimeError('generated interruption')
    with pytest.raises(RuntimeError, match='generated interruption'):
        _scan(video, '1', monkeypatch, object_slots=3, checkpoint_dir=tmp_path/'progress', progress=stop_after_twelve)
    detector = Detector()

    def advance(count):  # replayed frames are not detected again
        detector.cursor += count
    resumed, timing = _scan(video, '1', monkeypatch, detector, object_slots=3, checkpoint_dir=tmp_path/'progress', on_resume=advance)
    assert timing['checkpoint_frames'] >= 12
    assert [(r['object_slot'], r['samples']) for r in resumed['regions']] == [
        (r['object_slot'], r['samples']) for r in expected['regions']]


def test_child_process_errors_reach_the_scan():
    results = scan_results.ResultsProcess(width=96, height=64, first=0, object_slots=0, gap=6,
                                          separate_instances=False, parallel_split=False)
    try:
        results.consume(5, [False], [[]])  # out of order: the child refuses it
        with pytest.raises(RuntimeError, match='out of order'):
            results.finish()
    finally:
        results.close()
    assert results.process.poll() is not None


def test_only_long_scans_use_a_child_process(monkeypatch):
    monkeypatch.delenv('KUKKIRI_DETECT_RESULTS_PROCESS', raising=False)
    assert not scan_results.use_process(scan_results.MIN_PROCESS_FRAMES-1)
    assert scan_results.use_process(scan_results.MIN_PROCESS_FRAMES)
    monkeypatch.setenv('KUKKIRI_DETECT_RESULTS_PROCESS', '0')
    assert not scan_results.use_process(10**6)
