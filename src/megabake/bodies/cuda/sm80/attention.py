"""Softmax attention for targets without Hopper's producer ring (sm80, sm86,
sm89, and the Blackwell parts sm100's own provider does not take: sm103,
sm120, sm121): the shared CuTe bodies of ``attention_common`` (online-tiled
rows, split-context decode with absorbed K/V scatters and prologues, flex
score/mask mods, the captured numerics), behind the ``sm80_attention``
provider. Decode reads K/V rows from global memory: staging them needs the
shared memory Hopper's ring lends."""

from __future__ import annotations

from ...interface import TargetFacts
from ..attention_common import AttentionProviderBase

SM80_ATTENTION_ARCHITECTURES = frozenset({"sm80", "sm86", "sm89", "sm103", "sm120", "sm121"})


class AttentionBodyProvider(AttentionProviderBase):
    provider_name = "sm80_attention"
    staged_rows = False

    def target_supported(self, target: TargetFacts) -> str | None:
        if target.architecture not in SM80_ATTENTION_ARCHITECTURES:
            return "provider targets sm80, sm86, sm89, sm103, sm120 and sm121"
        if target.threads_per_warp != 32:
            return "provider requires 32-thread warps"
        if not target.supports_warp_mma:
            return "provider requires warp-level MMA (sm80+)"
        return None
