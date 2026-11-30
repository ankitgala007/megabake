"""Ampere and Ada (sm80, sm86, sm89): pure CuTe-DSL contractions (cp.async
warp-row decode GEMVs, warp-MMA tensor-core GEMMs) and softmax attention on
CUDA cores and warp-level MMA. No TMA, WGMMA or cluster launch."""

from ...interface import Generation
from ..contraction import UniversalContractionProvider
from .attention import AttentionBodyProvider

AMPERE_ARCHITECTURES = frozenset({"sm80", "sm86", "sm89"})

GENERATION = Generation(
    architectures=AMPERE_ARCHITECTURES,
    providers=(UniversalContractionProvider(), AttentionBodyProvider()),
)
