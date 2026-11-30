"""Thin pure-CuTe-DSL adapters between MegaBake's megakernel and reusable
kernel building blocks (upstream CUTLASS, FlashAttention-4 and QuACK pieces,
or MegaBake's own bodies), so those are used as they ship rather than
copied and edited:

- ``tile_scheduler``: ``MegaBakeDynamicTileScheduler``, persistent tile
  scheduling over a phase's CTAs (static for one round, an atomic work queue
  past it) with group-M swizzled tile coordinates.
- ``smem_view``: ``SmemSliceAllocator``, typed and aligned views of the
  shared-memory slice a phase's scratch union gives a body.
- ``epilogue``: ``EpilogueOpAdapter``, a body's captured post expression as a
  ``@cute.jit`` epilogue callable.
"""

from .epilogue import EpilogueOpAdapter
from .smem_view import SmemSliceAllocator
from .tile_scheduler import (
    MegaBakeDynamicTileScheduler,
    TileSchedulerParams,
    swizzled_tile_coordinates,
)

__all__ = [
    "EpilogueOpAdapter",
    "MegaBakeDynamicTileScheduler",
    "SmemSliceAllocator",
    "TileSchedulerParams",
    "swizzled_tile_coordinates",
]
