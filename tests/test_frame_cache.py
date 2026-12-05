"""Reviewer frame cache: correct frames, background fill behind the playhead, bounded memory."""
import time

import cv2
import numpy as np
import pytest

from kukkiri.frame_cache import FrameCache


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "steps.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for f in range(40):
        out.write(np.full((24, 32, 3), f * 6, np.uint8))
    out.release()
    return path


def level(frame):
    return round(float(frame.mean()) / 6)


def wait_for(condition, timeout=10.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition(): return True
        time.sleep(.01)
    return False


def test_frames_are_correct_read_only_and_reused(clip):
    cache = FrameCache(clip, prefetch=False)
    try:
        assert [level(cache.get(f)) for f in (5, 6, 30, 2)] == [5, 6, 30, 2]
        frame = cache.get(30)
        assert not frame.flags.writeable and cache.hits == 1
        assert cache.get(30) is frame
    finally:
        cache.close()


def test_background_fills_behind_the_playhead_first(clip):
    cache = FrameCache(clip, budget=24 * 32 * 3 * 12)  # 12 frames
    try:
        cache.get(30); cache.around(30)
        assert wait_for(lambda: all(f in cache.frames for f in range(23, 30)))
        assert level(cache.frames[25]) == 25
        hits = cache.hits
        for f in range(29, 24, -1):  # stepping back reuses decoded frames
            assert level(cache.get(f)) == f; cache.around(f)
        assert cache.hits == hits + 5
    finally:
        cache.close()
    assert not cache.thread.is_alive()


def test_memory_is_bounded_and_recent_visits_survive(clip):
    cache = FrameCache(clip, budget=24 * 32 * 3 * 8, prefetch=False)  # 8 frames
    try:
        for f in (3, 20):
            cache.get(f)
        cache.center = 35
        for f in range(30, 40):  # background fills around a new playhead
            cache._store(f, np.zeros((24, 32, 3), np.uint8))
        assert len(cache.frames) <= 8 and {3, 20} <= set(cache.frames)
    finally:
        cache.close()


def test_playing_fills_mostly_ahead_and_peek_never_decodes(clip):
    budget = 32 * 24 * 3 * 16  # 16 frames.
    cache = FrameCache(clip, budget=budget)
    try:
        assert cache.peek(5) is None and cache.misses == 0
        cache.get(10)
        cache.set_playing(True)
        cache.around(10)
        assert wait_for(lambda: cache.ahead(10) >= 12)
        assert level(cache.peek(11)) == 11 and cache.misses == 1
        lo, hi = cache._window(10)
        assert hi - 10 > 10 - lo  # The buffer is ahead of the playhead.
        cache.set_playing(False)
        lo, hi = cache._window(10)
        assert 10 - lo > hi - 10
    finally:
        cache.close()
