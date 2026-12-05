"""Decoded-frame cache for the mask reviewer.

Stepping backwards or jumping makes the video decoder seek to the previous
keyframe and decode forward again: about a second per step on 4K video.
``FrameCache`` keeps decoded frames around the playhead and fills them in a
background thread with its own decoder (frames behind the playhead first,
since forward steps are cheap sequential reads), so stepping in either
direction and returning to a recent frame reuse decoded frames.

Frames are returned read-only; they are shared with the cache.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

import cv2

DEFAULT_BUDGET = 1.5 * 2**30


def _budget():
    try:
        return float(os.environ.get("KUKKIRI_REVIEW_FRAME_CACHE_GB", "")) * 2**30
    except ValueError:
        return DEFAULT_BUDGET


class FrameCache:
    def __init__(self, src, first=0, stop=None, *, budget=None, prefetch=True):
        self.src = str(src)
        self.cap = cv2.VideoCapture(self.src)
        self.first = first
        self.stop = stop if stop is not None else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.budget = _budget() if budget is None else budget
        self.frames: OrderedDict[int, object] = OrderedDict()
        self.frame_bytes = 0
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.center = None
        self.closed = False
        self.hits = self.misses = 0
        # Frames the user actually looked at survive window eviction (a few),
        # so jumping back to a recent frame is instant.
        self.visited: OrderedDict[int, None] = OrderedDict()
        self.foreground = 0
        self.playing = False
        self.thread = None
        if prefetch:
            self.thread = threading.Thread(target=self._prefetch, name="review-frame-prefetch", daemon=True)
            self.thread.start()

    # Window sized to the memory budget: two thirds behind, one third ahead
    # while stepping (backward steps are the expensive ones); while playing,
    # most of it ahead, as a playback buffer.
    def capacity(self):
        return max(8, int(self.budget // self.frame_bytes)) if self.frame_bytes else 8

    def _window(self, center):
        n = self.capacity()
        behind = n // 8 if self.playing else (2 * n) // 3
        return max(self.first, center - behind), min(self.stop - 1, center + n - behind - 1)

    def set_playing(self, playing):
        """Keep the window mostly ahead of the playhead while playing."""
        with self.wake:
            if self.playing != playing:
                self.playing = playing
                self.wake.notify()

    def peek(self, i):
        """The cached frame ``i`` or None, without decoding."""
        with self.lock:
            frame = self.frames.get(i)
            if frame is not None:
                self.frames.move_to_end(i)
            return frame

    def ahead(self, i):
        """How many consecutive frames after ``i`` are decoded."""
        with self.lock:
            n = 0
            while i + n + 1 in self.frames:
                n += 1
            return n

    def _store(self, i, frame):
        frame.setflags(write=False)
        with self.lock:
            self.frame_bytes = self.frame_bytes or frame.nbytes
            self.frames[i] = frame
            self.frames.move_to_end(i)
            limit = self.capacity()
            if len(self.frames) > limit:
                lo, hi = self._window(self.center if self.center is not None else i)
                # Evict frames outside the wanted window first, oldest use first,
                # keeping recently visited ones.
                # (While playing, frames already shown go first: the ones ahead
                # are the buffer.)
                for k in [k for k in self.frames if not lo <= k <= hi and k != i
                          and (self.playing or k not in self.visited)]:
                    if len(self.frames) <= limit: break
                    del self.frames[k]
                for k in [k for k in self.frames if k != i and k not in self.visited]:
                    if len(self.frames) <= limit: break
                    del self.frames[k]
                while len(self.frames) > limit:
                    self.frames.popitem(last=False)
        return frame

    def _visit(self, i):
        self.visited[i] = None
        self.visited.move_to_end(i)
        while len(self.visited) > max(2, self.capacity() // 4):
            self.visited.popitem(last=False)

    def get(self, i):
        """The decoded frame ``i`` (read-only), or None if it cannot be decoded."""
        with self.lock:
            frame = self.frames.get(i)
            if frame is not None:
                self.frames.move_to_end(i)
                self._visit(i)
                self.hits += 1
                return frame
            self.misses += 1
            self.foreground += 1  # the prefetcher yields the CPU meanwhile
        try:
            if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != i:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = self.cap.read()
        finally:
            with self.wake:
                self.foreground -= 1
                self.wake.notify()
        if not ok:
            return None
        with self.lock:
            self._visit(i)
        return self._store(i, frame)

    def around(self, i):
        """Prefetch the window around ``i`` in the background."""
        with self.wake:
            if self.center != i:
                self.center = i
                self.wake.notify()

    def _next_run(self):
        """The block to decode next, or None.

        Refill behind the playhead (decoding forward from the window start)
        once half of the cached frames behind it have been used, then ahead
        likewise. Blocks keep seeks rare while stepping one frame at a time.
        """
        c = self.center
        lo, hi = self._window(c)
        have = self.frames.keys()
        if not self.playing:
            behind = next((f for f in range(c - 1, lo - 1, -1) if f not in have), None)
            if behind is not None and c - behind <= max(1, (c - lo) // 2):
                return lo, behind
        ahead = next((f for f in range(c + 1, hi + 1) if f not in have), None)
        # While playing keep the whole window ahead filled.
        if ahead is not None and (self.playing or ahead - c <= max(1, (hi - c) // 2)):
            return ahead, hi
        return None

    def _prefetch(self):
        cap = None
        try:
            while True:
                with self.wake:
                    while not self.closed and (self.center is None or self._next_run() is None):
                        self.wake.wait()
                    if self.closed:
                        return
                    a, b = self._next_run()
                if cap is None:
                    cap = cv2.VideoCapture(self.src)
                with self.wake:
                    while self.foreground and not self.closed:
                        self.wake.wait()
                if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != a:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
                for f in range(a, b + 1):
                    with self.wake:
                        while self.foreground and not self.closed:
                            self.wake.wait()
                    ok, frame = cap.read()
                    if not ok:
                        with self.lock:
                            self.center = None  # unreadable here; wait for the next seek
                        break
                    if f not in self.frames:
                        self._store(f, frame)
                    with self.lock:
                        # A jump away abandons the block; small steps keep it.
                        if self.closed or self.center is None or not self._window(self.center)[0] <= f <= self._window(self.center)[1]:
                            break
        finally:
            if cap is not None:
                cap.release()

    def close(self):
        with self.wake:
            self.closed = True
            self.wake.notify()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.cap.release()
        with self.lock:
            self.frames.clear()
