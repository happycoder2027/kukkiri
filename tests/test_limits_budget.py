import os

import pytest
import torch

from kukkiri import limits


@pytest.mark.parametrize("gb, want", [("8", "1.0"), ("12", "1.5"), ("16", "2.0"), ("48", "2.0")])
def test_gpu_memory_limit_sets_a_frame_budget(monkeypatch, gb, want):
    monkeypatch.setattr(limits, "_APPLIED", [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(os, "nice", lambda n: 0, raising=False)
    for k in ("KUKKIRI_FRAME_BUDGET_GB", "KUKKIRI_PRIMARY_BATCH"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, gb)
    limits.apply()
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == want


def test_a_set_frame_budget_wins(monkeypatch):
    monkeypatch.setattr(limits, "_APPLIED", [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(os, "nice", lambda n: 0, raising=False)
    monkeypatch.setenv(limits.GPU_MEMORY_ENV, "8")
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "x")
    monkeypatch.delenv("KUKKIRI_PRIMARY_BATCH")
    monkeypatch.setenv("KUKKIRI_FRAME_BUDGET_GB", "3")
    limits.apply()
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "3"


def test_split_takes_the_smallest_selected_gpu(monkeypatch):
    import subprocess

    from kukkiri import cli

    class R:
        stdout, returncode = "24576\n4096\n", 0

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    monkeypatch.setattr(cli, "_parse_gpus", lambda spec: [int(g) for g in spec.split(",")])

    class A:
        gpus = "0,1"

    assert cli._small_gpus(A()) is True
    A.gpus = "0"
    assert cli._small_gpus(A()) is False


def test_failed_gpu_query_falls_back_to_this_card(monkeypatch):
    import subprocess

    from kukkiri import cli, remaster

    class R:
        stdout, returncode = "", 9

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    monkeypatch.setattr(cli, "_parse_gpus", lambda spec: [0, 1])
    monkeypatch.setattr(remaster, "_small_card", lambda: True)

    class A:
        gpus = "0,1"

    assert cli._small_gpus(A()) is True
