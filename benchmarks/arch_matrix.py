"""Multi-architecture canary matrix: one MegaBake launch per cell, its share
of speed of light, and the bodies its phases run.

Each canary is a Hugging Face decoder built from a config (seeded random
weights, no checkpoint download), chosen so that together they cover the
shapes a single-model benchmark never meets:

- ``llama_gqa_bf16``: Llama-3.2-1B's layout (GQA 32/8, head_dim 64, 128k vocab).
- ``qwen3_qknorm_bf16``: Qwen3-4B's width (q/k RMSNorm, GQA 32/8, head_dim
  128, 152k vocab), 4 layers.
- ``gemma3_hd256_bf16``: Gemma-3-4B's width (head_dim 256, GQA 8/4, 262k
  vocab) with attention-logit and final-logit softcapping, eager attention,
  4 layers.
- ``phi_layernorm_fp16_odd``: Phi-2's layout in FP16 (LayerNorm, GELU, biases,
  partial rotary, head_dim 80, an odd 50,257 vocabulary), eager attention
  (its score and value matmuls reach the post-grad graph as 3-D bmm).
- ``deepseek_bmm_bf16``: DeepSeek-V2's absorbed multi-head latent attention
  (a custom module, ``_LatentAttentionLM``): per head, queries project into
  the 512-wide KV latent and the attention output back out of it with 3-D
  ``torch.bmm`` ([16, seq, 128] @ [16, 128, 512] and [16, seq, 512] @
  [16, 512, 128]); prefill only (no cache layout of its own to decode with).

Cells: decode at ``--contexts`` (default 16 and 1024, with greedy argmax
inside the graph) and prefill over ``--prompt-tokens`` (default 128). Per
cell: ``launch_count`` (CUDA kernels of one call), the megakernel's device
time, its share of the speed-of-light floor (``benchmarks/full_model``'s
floor: every parameter and the active KV cache from HBM, and in prefill the
dense FLOPs at peak), the phase count by body name, and the
``generic_contraction`` phase count. ``--check`` exits non-zero unless every
cell compiled to one launch with zero generic contractions and at least
``--min-sol`` of speed of light.

``--tree`` imports MegaBake from another checkout (a baseline worktree), so
one script measures both sides of a before/after comparison:

    .venv/bin/python benchmarks/arch_matrix.py
    .venv/bin/python benchmarks/arch_matrix.py --tree ../baseline --out artifacts/arch_matrix_before
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _tree_from_argv() -> Path:
    for index, value in enumerate(sys.argv):
        if value == "--tree" and index + 1 < len(sys.argv):
            return Path(sys.argv[index + 1]).resolve()
        if value.startswith("--tree="):
            return Path(value.split("=", 1)[1]).resolve()
    return Path(__file__).resolve().parents[1]


# The checkout under test comes first, before anything the environment installed.
_TREE = _tree_from_argv()
sys.path.insert(0, str(_TREE))
sys.path.insert(0, str(_TREE / "src"))

import torch

from benchmarks import full_model as fm
from megabake.benchmark_harness import compile_same_post_grad, numeric_gate


@dataclass(frozen=True)
class Canary:
    name: str
    family: str
    dtype: torch.dtype
    attention: str
    config: dict[str, Any] = field(default_factory=dict)
    # Decoder layers (None: --layers); production-width canaries take fewer.
    layers: int | None = None
    modes: tuple[str, ...] = ("decode", "prefill")


CANARIES = {
    "llama_gqa_bf16": Canary(
        "llama_gqa_bf16",
        "llama",
        torch.bfloat16,
        "sdpa",
        dict(
            vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_attention_heads=32,
            num_key_value_heads=8, head_dim=64, rms_norm_eps=1e-5, tie_word_embeddings=True,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            max_position_embeddings=8192,
        ),
    ),
    "qwen3_qknorm_bf16": Canary(
        "qwen3_qknorm_bf16",
        "qwen3",
        torch.bfloat16,
        "sdpa",
        dict(
            vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_attention_heads=32,
            num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, tie_word_embeddings=True,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
            max_position_embeddings=8192,
        ),
        layers=4,
    ),
    "gemma3_hd256_bf16": Canary(
        "gemma3_hd256_bf16",
        "gemma3_text",
        torch.bfloat16,
        "eager",
        dict(
            vocab_size=262144, hidden_size=2560, intermediate_size=10240, num_attention_heads=8,
            num_key_value_heads=4, head_dim=256, query_pre_attn_scalar=256, rms_norm_eps=1e-6,
            # A window past every cache below: sliding layers attend as full ones.
            sliding_window=4096, final_logit_softcapping=30.0, attn_logit_softcapping=50.0,
            tie_word_embeddings=True, max_position_embeddings=8192,
        ),
        layers=4,
    ),
    "phi_layernorm_fp16_odd": Canary(
        "phi_layernorm_fp16_odd",
        "phi",
        torch.float16,
        "eager",
        dict(
            vocab_size=50257, hidden_size=2560, intermediate_size=10240, num_attention_heads=32,
            num_key_value_heads=32, hidden_act="gelu_new", layer_norm_eps=1e-5,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.4},
            tie_word_embeddings=False, max_position_embeddings=8192,
        ),
    ),
    "deepseek_bmm_bf16": Canary(
        "deepseek_bmm_bf16",
        "latent",
        torch.bfloat16,
        "eager",
        dict(
            vocab_size=102400, hidden_size=2048, intermediate_size=10944, num_attention_heads=16,
            head_dim=128, kv_lora_rank=512, rms_norm_eps=1e-6,
        ),
        modes=("prefill",),
    ),
}


class _LatentAttentionLM(torch.nn.Module):
    """A DeepSeek-V2-style decoder with absorbed multi-head latent attention:
    the KV cache is one 512-wide latent per token, shared by every head;
    queries are absorbed into it (q @ W_UK per head, a 3-D bmm) and the
    attention output is lifted back per head (o_latent @ W_UV, a 3-D bmm).
    RMSNorm, a SiLU-gated MLP and an untied LM head around it."""

    def __init__(self, config: dict[str, Any], layers: int):
        super().__init__()
        hidden, heads, head_dim = config["hidden_size"], config["num_attention_heads"], config["head_dim"]
        rank, inter = config["kv_lora_rank"], config["intermediate_size"]
        self.heads, self.head_dim, self.eps = heads, head_dim, config["rms_norm_eps"]
        self.embed = torch.nn.Embedding(config["vocab_size"], hidden)
        self.layers = torch.nn.ModuleList()
        for _ in range(layers):
            layer = torch.nn.Module()
            layer.attn_norm = torch.nn.Parameter(torch.ones(hidden))
            layer.q = torch.nn.Linear(hidden, heads * head_dim, bias=False)
            layer.kv = torch.nn.Linear(hidden, rank, bias=False)
            layer.w_uk = torch.nn.Parameter(torch.randn(heads, head_dim, rank) * head_dim**-0.5)
            layer.w_uv = torch.nn.Parameter(torch.randn(heads, rank, head_dim) * rank**-0.5)
            layer.o = torch.nn.Linear(heads * head_dim, hidden, bias=False)
            layer.mlp_norm = torch.nn.Parameter(torch.ones(hidden))
            layer.gate = torch.nn.Linear(hidden, inter, bias=False)
            layer.up = torch.nn.Linear(hidden, inter, bias=False)
            layer.down = torch.nn.Linear(inter, hidden, bias=False)
            self.layers.append(layer)
        self.norm = torch.nn.Parameter(torch.ones(hidden))
        self.lm_head = torch.nn.Linear(hidden, config["vocab_size"], bias=False)
        self.config = type("Config", (), {"use_cache": False, **config, "num_hidden_layers": layers})()

    def _rms(self, x, weight):
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return weight * (x.float() * torch.rsqrt(variance + self.eps)).to(x.dtype)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)  # [1, S, H]
        length = x.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        for layer in self.layers:
            h = self._rms(x, layer.attn_norm)[0]  # [S, H]
            q = layer.q(h).view(length, self.heads, self.head_dim).transpose(0, 1)  # [heads, S, d]
            latent = layer.kv(h)  # [S, rank]
            q_latent = torch.bmm(q, layer.w_uk)  # [heads, S, rank]
            scores = torch.matmul(q_latent, latent.t()) * self.head_dim**-0.5
            scores = torch.where(causal, scores, torch.full((), float("-inf"), dtype=scores.dtype, device=scores.device))
            weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            o_latent = torch.matmul(weights, latent)  # [heads, S, rank]
            o = torch.bmm(o_latent, layer.w_uv)  # [heads, S, d]
            x = x + layer.o(o.transpose(0, 1).reshape(1, length, -1))
            h = self._rms(x, layer.mlp_norm)
            x = x + layer.down(torch.nn.functional.silu(layer.gate(h)) * layer.up(h))
        return self.lm_head(self._rms(x, self.norm))


def _config(canary: Canary, layers: int):
    from transformers import AutoConfig

    config = AutoConfig.for_model(canary.family, num_hidden_layers=layers, **canary.config)
    if getattr(config, "layer_types", None):
        config.layer_types = ["full_attention"] * layers
    return config


def _model(canary: Canary, layers: int) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    if canary.family == "latent":
        with torch.device("cuda"):
            model = _LatentAttentionLM(canary.config, layers).to(canary.dtype)
        for parameter in model.parameters():
            if parameter.dim() >= 2 and parameter.shape[0] != canary.config["num_attention_heads"]:
                torch.nn.init.normal_(parameter, std=0.02)
        return model.eval()
    config = _config(canary, layers)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(
            config, attn_implementation=canary.attention, dtype=canary.dtype
        )
    model.config.use_cache = False
    return model.eval()


def _decode_setup(canary: Canary, layers: int, context: int, capacity: int, calls: int) -> fm.DecodeSetup:
    """``full_model.decode_setup`` for a canary built from its config."""
    from transformers import StaticCache

    model = _model(canary, layers)
    cache_ = StaticCache(config=model.config, max_cache_len=capacity)
    token = torch.full((1, 1), 504, device="cuda")
    positions = [torch.tensor([[context + i]], device="cuda") for i in range(calls + 1)]
    with torch.no_grad():
        model(input_ids=token, position_ids=positions[0], cache_position=positions[0].view(-1),
              past_key_values=cache_, use_cache=True)
    counters = [layer.cumulative_length for layer in cache_.layers if hasattr(layer, "cumulative_length")]

    def call_kwargs(index):
        return dict(input_ids=token, position_ids=positions[index], cache_position=positions[index].view(-1),
                    past_key_values=cache_, use_cache=True)

    generator = torch.Generator().manual_seed(0)
    for layer in cache_.layers:
        for tensor in (layer.keys, layer.values):
            tensor.zero_()
            rows = torch.randn(tensor[:, :, :context].shape, generator=generator) * 0.02
            tensor[:, :, :context].copy_(rows.to(tensor.dtype))
    filled = [(t, t.clone()) for layer in cache_.layers for t in (layer.keys, layer.values)]
    state = [tensor for layer in cache_.layers for tensor in (layer.keys, layer.values)] + counters
    kv_layers = [(layer.keys, layer.values) for layer in cache_.layers if hasattr(layer, "keys")]
    return fm.DecodeSetup(model, cache_, capacity, call_kwargs, counters, kv_layers, state, filled, context)


def _phase_bodies(compiled) -> dict[str, int]:
    names = collections.Counter(re.sub(r"_\d+x\d+$", "", phase.body.name) for phase in compiled.plan.phases)
    return dict(sorted(names.items(), key=lambda item: -item[1]))


def _run(cell: dict, model, call_kwargs, reset, kv_layers, counters, args, sol: dict) -> dict:
    target = fm._ArgmaxWrapper(model).eval() if cell["mode"] == "decode" and args.argmax else model
    torch._dynamo.reset()
    reset()
    started = time.perf_counter()
    with torch.no_grad():
        same = compile_same_post_grad(target, (), call_kwargs(0), mode=cell["mode"], variants=args.variants)
    cell["setup_s"] = round(time.perf_counter() - started, 1)
    cell["compile_errors"] = dict(same.errors)
    if "megabake" in same.errors:
        raise RuntimeError(same.errors["megabake"])
    compiled = same.megabake_compiled
    bodies = _phase_bodies(compiled)
    cell["phases"] = len(compiled.plan.phases)
    cell["barriers"] = sum(phase.barrier is not None for phase in compiled.plan.phases)
    cell["phase_bodies"] = bodies
    cell["generic_contraction_phases"] = sum(
        count for name, count in bodies.items() if name.startswith("generic_contraction")
    )
    cell["launch_policy"] = compiled.generated.launch.launch_policy
    with torch.no_grad():
        reset()
        try:
            cell["verify"] = numeric_gate(
                same, kv_layers,
                integer_state=[(counter, counter.detach().clone() + 1) for counter in counters],
                argmax=args.argmax and cell["mode"] == "decode",
            )
        except Exception as error:  # noqa: BLE001 - report, keep timing
            cell["verify"] = {"error": f"{type(error).__name__}: {error}"}
    backends = {}
    for variant in args.variants:
        if variant in same.errors:
            backends[variant] = {"error": same.errors[variant]}
            continue
        reset()

        def call(index, variant=variant, same=same):
            torch.compiler.cudagraph_mark_step_begin()
            return same(variant=variant, **call_kwargs(index))

        with torch.no_grad():
            entry = fm._measure(f"{cell['name']}_{variant}", call, args, args.out / "traces")
        entry.pop("kernel_names", None)
        entry["pct_sol_kernel"] = round(100.0 * sol["sol_floor_us"] / entry["kernel_duration_us"], 2)
        entry["pct_sol_pipelined"] = round(100.0 * sol["sol_floor_us"] / entry["pipelined_call_us"], 2)
        backends[variant] = entry
    cell["backends"] = backends
    reset()
    del same
    return cell


def run_cell(canary: Canary, mode: str, context: int | None, args) -> dict:
    name = f"{canary.name}_{mode}" + (f"_{context}" if context is not None else "")
    layers = canary.layers or args.layers
    cell: dict[str, Any] = {
        "name": name, "canary": canary.name, "mode": mode, "attention": canary.attention, "layers": layers,
    }
    model = setup = None
    try:
        if mode == "decode":
            calls = fm._calls_needed(args)
            capacity = fm.decode_capacity(context, calls)
            setup = _decode_setup(canary, layers, context, capacity, calls)
            model = setup.model
            cell.update(context=context, capacity=capacity, argmax=args.argmax)
            sol = fm._sol_floor(model, "decode", 1, context, 1)
            result = _run(cell, model, setup.call_kwargs, setup.reset, setup.kv_layers, setup.counters, args, sol)
        else:
            model = _model(canary, layers)
            prompt = (fm.PROMPT * -(-args.prompt_tokens // len(fm.PROMPT)))[: args.prompt_tokens]
            ids = torch.tensor([prompt], device="cuda")
            kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            cell.update(prompt_tokens=len(prompt))
            sol = fm._sol_floor(model, "prefill", len(prompt), 0, 1)
            result = _run(cell, model, lambda index: kwargs, lambda: None, (), (), args, sol)
        result.update(sol)
    except Exception as error:  # noqa: BLE001 - one failed cell does not stop the matrix
        traceback.print_exc()
        cell["error"] = f"{type(error).__name__}: {str(error)[:2000]}"
        result = cell
    finally:
        del model, setup
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    megabake = result.get("backends", {}).get("megabake", {})
    print(
        f"{name}: launches={megabake.get('launch_count')} kernel_us={megabake.get('kernel_duration_us')} "
        f"sol={megabake.get('pct_sol_kernel')}% generic_contraction={result.get('generic_contraction_phases')} "
        f"error={result.get('error') or megabake.get('error')}",
        flush=True,
    )
    return result


def _check(cell: dict, min_sol: float) -> list[str]:
    problems = []
    if "error" in cell:
        return [f"{cell['name']}: {cell['error'][:200]}"]
    megabake = cell["backends"].get("megabake", {})
    if megabake.get("launch_count") != 1:
        problems.append(f"{cell['name']}: launch_count {megabake.get('launch_count')} != 1")
    if cell.get("generic_contraction_phases"):
        problems.append(f"{cell['name']}: {cell['generic_contraction_phases']} generic_contraction phases")
    if (megabake.get("pct_sol_kernel") or 0) < min_sol:
        problems.append(f"{cell['name']}: {megabake.get('pct_sol_kernel')}% SOL < {min_sol}%")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=Path, default=_TREE, help="MegaBake checkout to import (default: this one)")
    parser.add_argument("--canaries", nargs="+", choices=tuple(CANARIES), default=list(CANARIES))
    parser.add_argument("--modes", nargs="+", choices=("prefill", "decode"), default=["decode", "prefill"])
    parser.add_argument("--contexts", type=int, nargs="+", default=[16, 1024])
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument(
        "--layers", type=int, default=8, help="decoder layers of the canaries without their own count"
    )
    parser.add_argument("--variants", nargs="+", choices=fm.VARIANTS, default=["megabake"])
    parser.add_argument("--no-argmax", dest="argmax", action="store_false", help="decode without in-graph argmax")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--min-sol", type=float, default=60.0)
    parser.add_argument("--check", action="store_true", help="exit 1 unless every cell meets the bars")
    parser.add_argument("--out", type=Path, default=Path("artifacts/arch_matrix"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fm._probe_cudnn_sdp()
    cells = []
    for name in args.canaries:
        canary = CANARIES[name]
        if "decode" in args.modes and "decode" in canary.modes:
            cells.extend(run_cell(canary, "decode", context, args) for context in args.contexts)
        if "prefill" in args.modes and "prefill" in canary.modes:
            cells.append(run_cell(canary, "prefill", None, args))
    problems = [problem for cell in cells for problem in _check(cell, args.min_sol)]
    report = {
        "tree": str(args.tree),
        "gpu": torch.cuda.get_device_name(),
        "layers": args.layers,
        "argmax": args.argmax,
        "min_sol": args.min_sol,
        "canaries": {name: {"family": CANARIES[name].family, "dtype": str(CANARIES[name].dtype),
                            "attention": CANARIES[name].attention,
                            "layers": CANARIES[name].layers or args.layers, **CANARIES[name].config}
                     for name in args.canaries},
        "summary": [
            {
                "cell": cell["name"],
                "launch_count": cell.get("backends", {}).get("megabake", {}).get("launch_count"),
                "kernel_us": cell.get("backends", {}).get("megabake", {}).get("kernel_duration_us"),
                "sol_floor_us": cell.get("sol_floor_us"),
                "pct_sol_kernel": cell.get("backends", {}).get("megabake", {}).get("pct_sol_kernel"),
                "generic_contraction_phases": cell.get("generic_contraction_phases"),
                "phases": cell.get("phases"),
                "error": cell.get("error"),
            }
            for cell in cells
        ],
        "problems": problems,
        "cells": cells,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"wrote {args.out / 'report.json'}")
    for problem in problems:
        print("FAIL", problem)
    if args.check and problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
