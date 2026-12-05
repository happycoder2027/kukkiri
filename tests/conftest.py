"""Keep CPU test workers small, including pytest-xdist subprocesses."""
import os


def pytest_configure(config):
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    # GUI tests add placeholder files; tests of the damage check enable it.
    os.environ.setdefault('KUKKIRI_SOURCE_CHECK','0')
    import cv2
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
