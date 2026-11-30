"""LayerNorm (``var_mean`` statistics) compiles and matches eager, in FP32
statistics over FP16 activations as Phi computes it."""

from __future__ import annotations

import pytest
import torch

import megabake

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


class _LayerNorm(torch.nn.Module):
    def __init__(self, width: int, dtype):
        super().__init__()
        self.norm = torch.nn.LayerNorm(width, eps=1e-5, device="cuda", dtype=dtype)
        torch.nn.init.normal_(self.norm.weight)
        torch.nn.init.normal_(self.norm.bias)

    def forward(self, x):
        return self.norm(x)


@pytest.mark.parametrize(("rows", "width", "dtype"), [(1, 2560, torch.float16), (77, 2560, torch.float16), (16, 1000, torch.bfloat16)])
def test_layer_norm_matches_eager(rows, width, dtype):
    torch.manual_seed(0)
    model = _LayerNorm(width, dtype)
    x = torch.randn(1, rows, width, device="cuda", dtype=dtype) * 3 + 1
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False, mode="prefill", scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = model(x)
        actual = compiled(x)
    error = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert error < 1e-2, error
