"""The attention row body keeps constant shared scratch whatever the key
count: it walks each row's keys in tiles of PREFILL_KV_TILE (online
statistics), so a 16,384-key prefill fits as a 128-key one does."""

from __future__ import annotations

import ast

import pytest
import torch

from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.bodies.cuda.attention_common import PREFILL_KV_TILE, row_scratch_bytes
from megabake.bodies.cuda.sm90.attention import AttentionBodyProvider
from megabake.graph import Region
from tests.unit.test_bodies import _regions


class _Attention(torch.nn.Module):
    def forward(self, query, key, value):
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)


def _target():
    return TargetFacts("sm90a", 32, 1024, 232448, 255, 132, True, True)


class _BooleanMaskAttention(torch.nn.Module):
    """Hugging Face eager's shape: scores plus ``where(mask, 0, min)`` for a
    boolean mask computed in the graph (causal and padding), an FP32
    softmax rounded back, then ``@ value`` (a typed_where mask whose
    condition the body reads as a tensor)."""

    def forward(self, query, key, value, padding):
        rows = torch.arange(query.shape[2]).view(1, 1, -1, 1)
        columns = torch.arange(key.shape[2]).view(1, 1, 1, -1)
        visible = (columns <= rows) & padding
        scores = (query @ key.transpose(-1, -2)) * query.shape[-1] ** -0.5
        zero = torch.zeros((), dtype=scores.dtype)
        fill = torch.full((), torch.finfo(scores.dtype).min, dtype=scores.dtype)
        scores = scores + torch.where(visible, zero, fill)
        return torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype) @ value


def _attention_region(keys: int, head_dim: int = 64, boolean_mask: bool = False) -> Region:
    query = torch.randn(1, 4, keys, head_dim, dtype=torch.bfloat16)
    key = torch.randn(1, 4, keys, head_dim, dtype=torch.bfloat16)
    if boolean_mask:
        padding = torch.ones(1, 1, 1, keys, dtype=torch.bool)
        regions = _regions(_BooleanMaskAttention(), query, key, key, padding)
    else:
        regions = _regions(_Attention(), query, key, key)
    for region in regions:
        for candidate in region.fusion_candidates:
            if candidate.tensor_program is not None and candidate.tensor_program.family == "attention":
                return Region(
                    id=candidate.id, source_op_ids=candidate.source_op_ids,
                    external_inputs=candidate.external_inputs, live_outputs=candidate.live_outputs,
                    tensor_programs=(candidate.tensor_program,), semantics=candidate.semantics,
                )
    raise AssertionError("no attention region")


@pytest.mark.parametrize("keys", [1024, 16384])
def test_prefill_scratch_does_not_grow_with_the_keys(keys, monkeypatch):
    # The scalar row body (the tensor-core prefill body has its own test below).
    monkeypatch.setenv("MEGABAKE_PREFILL_MMA", "0")
    region = _attention_region(keys)
    provider = AttentionBodyProvider()
    proposed = provider.get_candidates(region, _target(), SelectionPolicy(mode="prefill"))
    assert proposed.rejections == ()
    (config,) = proposed.configurations
    assert config.name == "attention_prefill_rows"
    # Four warps, each a tile of scores and its query row: 3 KiB at any length.
    assert config.scratch.size_bytes == row_scratch_bytes(64, keys) == 4 * (PREFILL_KV_TILE + 64) * 4
    widened = provider.widen(region.tensor_programs[0], config, 256)
    assert widened.scratch.size_bytes == 8 * (PREFILL_KV_TILE + 64) * 4
    body = provider.emit(region.tensor_programs[0], widened)
    ast.parse(body.source)
    assert f"cutlass.range(key_start, key_stop, {PREFILL_KV_TILE})" in body.source
    # The causal bound stops each row's key loop at its own query.
    assert "causal_stop" in body.source


@pytest.mark.parametrize("keys", [1024, 16384])
def test_tensor_core_prefill_scratch_does_not_grow_with_the_keys(keys):
    from megabake.bodies.cuda.attention_common import prefill_mma_scratch_bytes

    region = _attention_region(keys)
    provider = AttentionBodyProvider()
    policy = SelectionPolicy(mode="prefill", table_launch=True)
    (config,) = provider.get_candidates(region, _target(), policy).configurations
    # Q rows of four warps plus a K and a V tile of 64 keys: 24 KiB at head_dim 64.
    assert config.scratch.size_bytes == prefill_mma_scratch_bytes(64) == (64 + 128) * 128
    body = provider.emit(region.tensor_programs[0], provider.widen(region.tensor_programs[0], config, 256))
    ast.parse(body.source)
    assert "mma_16816(" in body.source and "ldmatrix_x4(" in body.source


@pytest.mark.parametrize(("head_dim", "boolean_mask"), [(256, False), (64, True), (128, True)])
def test_tensor_core_prefill_takes_wide_heads_and_boolean_masks(head_dim, boolean_mask):
    from megabake.bodies.cuda.attention_common import _prefill_mma_rejection, prefill_mma_scratch_bytes

    region = _attention_region(128, head_dim, boolean_mask)
    program = region.tensor_programs[0]
    assert _prefill_mma_rejection(program, region.semantics, 128) is None
    provider = AttentionBodyProvider()
    policy = SelectionPolicy(mode="prefill", table_launch=True)
    (config,) = provider.get_candidates(region, _target(), policy).configurations
    assert config.scratch.size_bytes >= prefill_mma_scratch_bytes(head_dim)
    body = provider.emit(program, provider.widen(program, config, 256))
    ast.parse(body.source)
    assert "mma_16816(" in body.source
    if head_dim > 128:
        # Two 128-dim P V parts, each staging K and V again.
        assert body.source.count("# Pass 2, dimensions") == 2
    if boolean_mask:
        assert "mask_key" in body.source and "if not tensor_bindings" in body.source
