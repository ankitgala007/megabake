"""Regime-1 warp-row contraction source (bodies/cuda/contraction.py) on the
CPU: a CTA's tiles share one cp.async ring (cross-tile pipelining), and an
RMSNorm recomputed in front of the contraction folds into its activation
staging."""

from __future__ import annotations

import ast

import torch

from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.bodies.cuda.contraction import (
    UniversalContractionProvider,
    emit_warp_row_body,
    fusable_norm,
)
from megabake.graph import Region
from megabake.ops.norm import RMSNorm
from tests.unit.test_bodies import _regions


def _target():
    return TargetFacts("sm90a", 32, 1024, 232448, 255, 132, True, True)


class _NormedProjection(torch.nn.Module):
    """Hugging Face's RMSNorm, then a decode projection of its output."""

    def forward(self, hidden, norm_weight, weight):
        hidden_f32 = hidden.float()
        variance = hidden_f32.pow(2).mean(-1, keepdim=True)
        normed = norm_weight * (hidden_f32 * torch.rsqrt(variance + 1e-5)).to(hidden.dtype)
        return normed.view(1, -1) @ weight.t()


class _GateUp(torch.nn.Module):
    def forward(self, x, gate, up):
        return torch.nn.functional.silu(x @ gate.t()) * (x @ up.t())


def _programs(module, *args):
    """(region, program) of each contraction candidate, and the RMSNorm's program."""
    contractions, norm = [], None
    for region in _regions(module, *args):
        for candidate in (region, *region.fusion_candidates):
            program = getattr(candidate, "tensor_program", None) or (
                candidate.tensor_programs[0] if getattr(candidate, "tensor_programs", None) else None
            )
            if program is None or any(program is seen for _, seen in contractions):
                continue
            if isinstance(candidate.semantics, RMSNorm):
                norm = program
            elif program.family == "contraction":
                contractions.append(
                    (
                        Region(
                            id=candidate.id, source_op_ids=candidate.source_op_ids,
                            external_inputs=candidate.external_inputs,
                            live_outputs=candidate.live_outputs, tensor_programs=(program,),
                            semantics=candidate.semantics,
                        ),
                        program,
                    )
                )
    return contractions, norm


def _warp_row(region, program):
    provider = UniversalContractionProvider()
    policy = SelectionPolicy(mode="decode", table_launch=True)
    (config,) = provider.get_candidates(region, _target(), policy).configurations
    return config


def test_paired_tiles_share_one_ring():
    bf16 = torch.bfloat16
    contractions, _ = _programs(
        _GateUp(), torch.randn(1, 2048, dtype=bf16), torch.randn(8192, 2048, dtype=bf16),
        torch.randn(8192, 2048, dtype=bf16),
    )
    region, program = next((r, p) for r, p in contractions if len(p.loads) >= 3)
    config = _warp_row(region, program)
    body = emit_warp_row_body(program, config)
    ast.parse(body.source)
    # The kernel prologue fills the ring once; the last steps of a tile issue
    # the next tile's first steps; the ring drains once, after the tiles.
    assert body.source.count("next_row_n0 = ") == 1
    assert "elif tile + workers < " in body.source
    assert body.source.count("cute.arch.cp_async_wait_group(0)") == 1


def test_recomputed_norm_folds_into_the_activation_staging():
    bf16 = torch.bfloat16
    contractions, norm = _programs(
        _NormedProjection(), torch.randn(1, 1, 2048, dtype=bf16), torch.randn(2048, dtype=bf16),
        torch.randn(512, 2048, dtype=bf16),
    )
    assert norm is not None
    region, program = contractions[0]
    assert fusable_norm(norm, program) is None
    config = _warp_row(region, program)
    body = emit_warp_row_body(program, config, norm=norm)
    ast.parse(body.source)
    # The norm's inputs are bound after the output; its sum is reduced over
    # the CTA, and each feature stored into the staged activation.
    assert "tensor_bindings[3]" in body.source and "norm_partials[warp] = norm_total" in body.source
    assert "cute.make_tensor(ring + " in body.source and "x_base + cutlass.Int64(x_column)" not in body.source
    plain = emit_warp_row_body(program, config)
    assert body.scratch_elements == plain.scratch_elements + config.participants.participating_threads // 32
