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
    def __init__(self, compute, depth=8):
        """``compute(state, frame)`` returns the layers for ``frame``; it runs on
        the worker thread and must read nothing but ``state``."""
        self.compute = compute
        self.depth = depth
        self.lock = threading.Condition()
        self.key = self.state = None
        self.playhead = self.stop = None
        self.results: dict[int, object] = {}
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="review-playback-buffer", daemon=True)
        self.thread.start()

    def follow(self, frame, stop, key, make_state):
        """Prepare ``frame`` and the frames after it (before ``stop``) for ``key``.

        ``make_state()`` is called on the caller's thread when the key changes.
        """
        with self.lock:
            if key != self.key:
                self.key, self.state = key, make_state()
                self.results.clear()
            self.playhead, self.stop = frame, stop
            for f in [f for f in self.results if not frame <= f < frame + self.depth]:
                del self.results[f]
            self.lock.notify()

    def get(self, frame, key):
        """Prepared layers for ``frame`` under ``key``, or None."""
        with self.lock:
            return self.results.get(frame) if key == self.key else None

    def _next(self):
        if self.playhead is None:
            return None
        return next((f for f in range(self.playhead, min(self.stop, self.playhead + self.depth))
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
