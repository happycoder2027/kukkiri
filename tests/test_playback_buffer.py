import threading
import time

from kukkiri.playback_buffer import AheadBuffer


def wait_for(condition, timeout=5):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end
        time.sleep(.005)


def test_prepares_frames_ahead_for_the_current_key_only():
    calls = []
    lock = threading.Lock()

    def compute(state, frame):
        with lock: calls.append((state, frame))
        if frame == 3: raise RuntimeError("generated failure")
        return state, frame

    buffer = AheadBuffer(compute, depth=4)
    try:
        buffer.follow(1, 10, "a", lambda: "A")
        wait_for(lambda: all(buffer.results.get(f, 0) != 0 for f in range(1, 5)))
        assert buffer.get(2, "a") == ("A", 2)
        assert buffer.get(3, "a") is None  # A failure leaves the frame to the painter.
        assert buffer.get(2, "b") is None
        buffer.follow(3, 6, "a", lambda: "unused")
        wait_for(lambda: 5 in buffer.results)
        assert set(buffer.results) == {3, 4, 5}  # Never past ``stop`` or behind the playhead.
        buffer.follow(3, 6, "b", lambda: "B")
        assert buffer.get(4, "a") is None
        wait_for(lambda: buffer.get(4, "b") == ("B", 4))
    finally:
        buffer.close()
    assert not buffer.thread.is_alive()
