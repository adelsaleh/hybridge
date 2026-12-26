"""Cell chunks for batched tensor operations on the host and on a GPU.

Vectorized element work needs temporaries proportional to the number of cells it
treats at once, about ``n_u^2 + m n_u + m^2`` numbers per cell for a condensed HDG
operator (``n_u`` cell and ``m`` trace unknowns of one cell). :func:`run_cell_chunks` splits the cells into
contiguous ranges of bounded memory and calls one function per range:

- on the host the ranges run on the shared thread pool of
  :mod:`hybridge.runtime.threads`, because stacked NumPy products and solves treat
  one matrix after the other; OpenBLAS is limited to one thread meanwhile
  (:mod:`hybridge.runtime.blas_threads`), since its threads slow small matrices down;
- on a GPU they run one after the other, each on all of its cells at once.

The function writes only to the entries of its own cells, so the result does not
depend on the chunks.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from hybridge.runtime.blas_threads import single_blas_thread
from hybridge.runtime.optional import require_cupy
from hybridge.runtime.threads import _run_chunks, host_threads

# Measured 2026-12-26 on the advection-reaction assembly on tetrahedra.
# Host with 24 threads: at p = 1, 2, 4, 6 and 8, chunks of 8 MiB were within 5 % of the fastest size between
# 2 and 64 MiB; on meshes of 6 to 3072 cells, a smallest chunk of 4 MiB was within 1 ms of the fastest.
# RTX PRO 5000, p = 1 to 8: 1 GiB was within 4 % of the fastest size between 64 MiB and 4 GiB.
HOST_CHUNK_BYTES = 8 << 20  # temporaries of one host thread
HOST_MIN_CHUNK_BYTES = 4 << 20  # smaller ranges are not split further to occupy more threads
DEVICE_CHUNK_BYTES = 1 << 30  # temporaries of one device chunk
DEVICE_CHUNK_FRACTION = 0.25  # of the free device memory, when that is smaller


def free_device_bytes() -> int:
    """Free memory of the current device in bytes, counting the unused blocks held by the CuPy pool."""
    cp = require_cupy()
    free, _ = cp.cuda.runtime.memGetInfo()
    return int(free) + int(cp.get_default_memory_pool().free_bytes())


def cell_ranges(count: int, *, bytes_per_cell: int, xp=np, chunk_cells: int | None = None) -> list[tuple[int, int]]:
    """Contiguous ranges ``(start, stop)`` covering ``count`` cells.

    ``bytes_per_cell`` is the size of the temporaries of one cell. ``chunk_cells``
    fixes the largest number of cells per range; by default it follows from
    ``HOST_CHUNK_BYTES`` per thread, or on a GPU from ``DEVICE_CHUNK_BYTES`` and
    ``DEVICE_CHUNK_FRACTION`` of the free device memory.
    """
    count = int(count)
    if count == 0:
        return []
    per_cell = max(1, int(bytes_per_cell))
    if chunk_cells is not None:
        if int(chunk_cells) < 1:
            raise ValueError(f"chunk_cells must be positive; got {chunk_cells!r}")
        chunks = -(-count // int(chunk_cells))
    elif xp is np:
        chunks = max(-(-count * per_cell // HOST_CHUNK_BYTES), min(host_threads(), count * per_cell // HOST_MIN_CHUNK_BYTES))
    else:
        limit = min(DEVICE_CHUNK_BYTES, int(DEVICE_CHUNK_FRACTION * free_device_bytes()))
        chunks = -(-count // max(1, limit // per_cell))
    bounds = np.linspace(0, count, min(count, max(1, chunks)) + 1).astype(np.int64)
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def run_cell_chunks(function: Callable[[int, int], None], count: int, *, bytes_per_cell: int, xp=np,
                    chunk_cells: int | None = None) -> int:
    """Call ``function(start, stop)`` on the ranges of :func:`cell_ranges`; return the number of ranges.

    ``function`` must write only to the entries of the cells ``start:stop``. Host
    ranges run on the thread pool with one OpenBLAS thread each, device ranges in
    order on the current stream.
    """
    ranges = cell_ranges(count, bytes_per_cell=bytes_per_cell, xp=xp, chunk_cells=chunk_cells)
    if xp is np:
        with single_blas_thread():
            _run_chunks(function, ranges)
    else:
        for start, stop in ranges:
            function(start, stop)
    return len(ranges)


__all__ = ["cell_ranges", "free_device_bytes", "run_cell_chunks"]
