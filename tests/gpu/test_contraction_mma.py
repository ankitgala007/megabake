"""Regime-2 warp-MMA contractions (bodies/cuda/contraction.py) against eager
PyTorch: products Hopper's WGMMA body cannot take (an odd N with a bias, FP16,
a batched product with an N-contiguous right operand), tails in M, N and K."""

from __future__ import annotations

import pytest
import torch

import megabake

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _mma_on(monkeypatch):
    monkeypatch.setenv("MEGABAKE_CONTRACTION_MMA", "1")


class _Linear(torch.nn.Module):
    def __init__(self, k: int, n: int, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n, k, device="cuda", dtype=dtype) / k**0.5)
        self.bias = torch.nn.Parameter(torch.randn(n, device="cuda", dtype=dtype))

    def forward(self, x):
        return torch.nn.functional.gelu(torch.nn.functional.linear(x, self.weight, self.bias))


class _Bmm(torch.nn.Module):
    def forward(self, a, b):
        return torch.bmm(a, b)


def _compile(model):
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False, mode="prefill", scheduler="phase")
    return backend, torch.compile(model, backend=backend, fullgraph=True, dynamic=False)


def _error(actual, expected) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _bodies(backend) -> list[str]:
    return [phase.body.name for phase in backend.megabake_last_compiled.plan.phases]


@pytest.mark.parametrize(("m", "k", "n", "dtype"), [(77, 2560, 1000, torch.float16), (130, 1152, 333 * 8, torch.bfloat16)])
def test_mma_linear_with_epilogue_matches_eager(m, k, n, dtype, request):
    if (m, n) == (77, 1000):
        # Its FP16 product feeds a GELU phase: the open race of
        # contraction.mma_contraction_enabled.
        request.applymarker(pytest.mark.xfail(reason="open race: MMA result read by a later phase", strict=False))
    torch.manual_seed(0)
    model = _Linear(k, n, dtype)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    backend, compiled = _compile(model)
    with torch.no_grad():
        expected = model(x)
        actual = compiled(x)
    assert any(name.startswith("contraction_mma") for name in _bodies(backend)), _bodies(backend)
    assert not any(name.startswith("generic_contraction") for name in _bodies(backend))
    assert _error(actual, expected) < 1e-2


def test_mma_batched_product_with_n_contiguous_right_operand():
    torch.manual_seed(1)
    a = torch.randn(4, 77, 80, device="cuda", dtype=torch.float16)
    b = torch.randn(4, 80, 96, device="cuda", dtype=torch.float16)
    backend, compiled = _compile(_Bmm())
    with torch.no_grad():
        expected = torch.bmm(a, b)
        actual = compiled(a, b)
    assert any(name.startswith("contraction_mma") for name in _bodies(backend)), _bodies(backend)
    assert _error(actual, expected) < 1e-2
