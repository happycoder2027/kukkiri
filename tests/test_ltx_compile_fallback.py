from pathlib import Path

import torch

from kukkiri.ltx import LtxRestorer


def test_compile_fallback_reports_the_cause_instead_of_generic_footer(monkeypatch, caplog):
    restorer = object.__new__(LtxRestorer)
    restorer.compiled = True
    restorer.weights_dir = Path("weights")
    restorer.device = torch.device("cuda")
    restorer.resident_blocks = None
    warmed = []

    def warm(self, n):
        warmed.append((n, self.compiled))
        if self.compiled:
            raise RuntimeError("Missing compiler headers\nSet TORCHDYNAMO_VERBOSE=1 for the internal stack trace")

    def initialize(self, weights_dir, device, compile, resident_blocks):
        self.compiled = compile

    monkeypatch.setattr(LtxRestorer, "_warm_clips", warm)
    monkeypatch.setattr(LtxRestorer, "__init__", initialize)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: None)
    restorer.warm(96)
    assert warmed == [(96, True), (96, False)]
    assert "RuntimeError: Missing compiler headers" in caplog.text
    assert not restorer._warming
