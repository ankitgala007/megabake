"""bodies/cuda/adapters: the dynamic tile scheduler visits every tile of a
phase exactly once (one static round, or a work queue past it, reset for the
next call), its group-M swizzle is a bijection, and the shared-slice
allocator carves aligned, non-overlapping views."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

cutlass = pytest.importorskip("cutlass")
cute = pytest.importorskip("cutlass.cute")

from cutlass.cute.runtime import from_dlpack

from megabake.bodies.cuda.adapters import (
    MegaBakeDynamicTileScheduler,
    SmemSliceAllocator,
    TileSchedulerParams,
)


def _run_scheduler(tiles_m: int, tiles_n: int, workers: int, calls: int):
    params = TileSchedulerParams(tiles_m, tiles_n, group_m=4)

    @cute.kernel
    def kernel(hits: cute.Tensor, coordinates: cute.Tensor, counters: cute.Tensor):
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        broadcast = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), 4)
        scheduler = MegaBakeDynamicTileScheduler.create(params, block, workers, counters, 0, broadcast)
        work = scheduler.initial_work_tile_info()
        while work.is_valid_tile:
            m, n, _ = work.tile_idx
            if thread == 0:
                cute.arch.atomic_add(hits.iterator + m * tiles_n + n, cutlass.Int32(1), sem="relaxed", scope="gpu")
            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()

    @cute.jit
    def host(hits: cute.Tensor, coordinates: cute.Tensor, counters: cute.Tensor):
        kernel(hits, coordinates, counters).launch(grid=(workers, 1, 1), block=(64, 1, 1), smem=64)

    hits = torch.zeros(tiles_m * tiles_n, dtype=torch.int32, device="cuda")
    coordinates = torch.zeros(2, dtype=torch.int32, device="cuda")
    counters = torch.zeros(4, dtype=torch.int32, device="cuda")
    args = (from_dlpack(hits), from_dlpack(coordinates), from_dlpack(counters))
    compiled = cute.compile(host, *args)
    for _ in range(calls):
        compiled(*args)
    torch.cuda.synchronize()
    return hits, counters


@pytest.mark.parametrize(("tiles_m", "tiles_n", "workers"), [(4, 8, 40), (16, 32, 24), (9, 7, 13)])
def test_every_tile_runs_once_per_call(tiles_m, tiles_n, workers):
    calls = 3
    hits, counters = _run_scheduler(tiles_m, tiles_n, workers, calls)
    assert hits.tolist() == [calls] * (tiles_m * tiles_n)
    # The queue counter is back to zero after every call.
    assert counters[0].item() == 0


def test_shared_slice_allocator_aligns_and_bounds():
    allocator = SmemSliceAllocator(1024, capacity=256)
    first = allocator.address(10, alignment=16)
    second = allocator.address(32, alignment=128)
    assert (first, second) == (1024, 1024 + 128)
    assert allocator.remaining == 256 - 160
    with pytest.raises(ValueError, match="cannot hold"):
        allocator.address(200)
