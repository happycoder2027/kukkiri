"""Prepare per-frame display layers ahead of playback on a worker thread.

The mask reviewer builds each frame's mask coverage image when it paints.
On large frames with several masks that can take longer than one frame
interval, so playback falls behind the video's frame rate. While playing,
``AheadBuffer`` builds the next frames' layers from a snapshot of the
project in the background; painting then only draws them.

Results belong to a key (edit revision, frame and overlay size, ...). A new
key discards everything prepared for the old one, so an edit or a resize
never shows stale masks.
"""
from __future__ import annotations

import threading


class AheadBuffer:
    def __init__(self, compute, depth=8, *, size=None, max_bytes=None):
        """``compute(state, frame)`` returns the layers for ``frame``; it runs on
        the worker thread and must read nothing but ``state``. ``depth`` counts
        prepared frames; ``size(value)`` and ``max_bytes`` bound their memory."""
        self.compute = compute
        self.depth = depth
        self.size, self.max_bytes = size, max_bytes
        self.lock = threading.Condition()
        self.key = self.state = None
        self.playhead = self.stop = None
        self.step = 1
        self.results: dict[int, object] = {}
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="review-playback-buffer", daemon=True)
        self.thread.start()

    def follow(self, frame, stop, key, make_state, *, step=1, depth=None):
        """Prepare ``frame`` and every ``step``-th frame after it (before ``stop``)
        for ``key``; ``depth`` of them at most.

        ``make_state()`` is called on the caller's thread when the key changes.
        """
        with self.lock:
            if key != self.key:
                self.key, self.state = key, make_state()
                self.results.clear()
            self.playhead, self.stop, self.step = frame, stop, max(1, step)
            if depth is not None:
                self.depth = max(1, depth)
            for f in [f for f in self.results if not frame <= f < frame + self.depth * self.step]:
                del self.results[f]
            self.lock.notify()

    def prepared(self):
        """How many frames are ready from the playhead on."""
        with self.lock:
            return sum(1 for f in self.results if self.playhead is not None and f >= self.playhead)

    def get(self, frame, key):
        """Prepared layers for ``frame`` under ``key``, or None."""
        with self.lock:
            return self.results.get(frame) if key == self.key else None

    def _next(self):
        if self.playhead is None:
            return None
        if self.max_bytes is not None and self.size is not None:
            if sum(self.size(v) for v in self.results.values() if v is not None) >= self.max_bytes:
                return None
        return next((f for f in range(self.playhead, min(self.stop, self.playhead + self.depth * self.step), self.step)
                     if f not in self.results), None)

    def _run(self):
        while True:
            with self.lock:
                while not self.closed and self._next() is None:
                    self.lock.wait()
                if self.closed:
                    return
                frame, key, state = self._next(), self.key, self.state
            try:
                value = self.compute(state, frame)
            except Exception:
                value = None  # Painting computes this frame itself.
            with self.lock:
                if key == self.key and self.playhead is not None and self.playhead <= frame:
                    self.results[frame] = value

    def close(self):
        with self.lock:
            self.closed = True
            self.results.clear()
            self.lock.notify()
        self.thread.join(timeout=2)
