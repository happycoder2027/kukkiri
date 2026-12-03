import os
from types import SimpleNamespace

import pytest
import torch

from kukkiri import ltx


def test_quantization_compiler_failure_falls_back_and_is_not_retried(monkeypatch):
    monkeypatch.setattr(ltx, "_ROW_QUANTIZER", None)
    monkeypatch.setattr(ltx, "_ROW_QUANTIZER_FAILED", False)
    monkeypatch.delenv("KUKKIRI_FUSED_INT8", raising=False)
    attempts = []
    def unavailable(*a, **kw):
        attempts.append(kw)
        raise RuntimeError("synthetic compiler failure")
    monkeypatch.setattr(torch, "compile", unavailable)
    sentinel = object()
    monkeypatch.setattr(ltx, "_quantize_rows_eager", lambda rows: sentinel)
    rows = SimpleNamespace(is_cuda=True)
    assert ltx._quantize_rows(rows) is sentinel
    assert ltx._quantize_rows(rows) is sentinel
    assert len(attempts) == 1
    assert attempts[0]["options"]["eager_numerics.division_rounding"] is True


@pytest.mark.skipif(os.environ.get("KUKKIRI_TEST_CUDA") != "1", reason="explicit GPU benchmark opt-in")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_row_quantization_exactly_matches_eager_cuda(dtype, monkeypatch):
    monkeypatch.delenv("KUKKIRI_FUSED_INT8", raising=False)
    monkeypatch.setattr(ltx, "_ROW_QUANTIZER_FAILED", False)
    torch.manual_seed(4)
    for shape in [(17,128),(128,4096),(513,1536)]:
        rows = torch.randn(shape, device="cuda", dtype=dtype)
        rows[0] = 0
        rows[1,0] = 127
        expected = ltx._quantize_rows_eager(rows)
        actual = ltx._quantize_rows(rows)
        for left,right in zip(expected,actual):
            torch.testing.assert_close(left,right,rtol=0,atol=0)


@pytest.mark.skipif(os.environ.get("KUKKIRI_TEST_CUDA") != "1", reason="explicit GPU benchmark opt-in")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_rescaling_preserves_bias_rounding(dtype,monkeypatch):
    monkeypatch.delenv("KUKKIRI_FUSED_INT8",raising=False)
    monkeypatch.setattr(ltx,"_ROW_DEQUANTIZER_FAILED",False)
    torch.manual_seed(6)
    product=torch.randint(-10000,10000,(513,4096),device='cuda',dtype=torch.int32)
    scale=torch.rand((513,1),device='cuda')*.01
    weight_scale=torch.rand((4096,),device='cuda')*.01
    for bias in [None,torch.randn((4096,),device='cuda',dtype=dtype)]:
        expected=ltx._dequantize_rows_eager(product,scale,weight_scale,bias,dtype)
        actual=ltx._dequantize_rows(product,scale,weight_scale,bias,dtype)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
