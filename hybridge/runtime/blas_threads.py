"""One OpenBLAS thread while NumPy solves and multiplies stacks of small matrices.

The NumPy wheels call OpenBLAS, which by default uses one thread per CPU inside each matrix
operation. Cell matrices are too small for that. On a 24-core Xeon w7-3455, one
``np.linalg.solve`` with 120 unknowns and 145 right-hand sides (a tetrahedron at p = 7) took
0.5 ms with one OpenBLAS thread and 116 ms with 24, from a single calling thread and on an
idle machine (NumPy 2.5.3, measured 2026-12-26). The OpenBLAS threads also keep spinning for a
while after an operation: an assembly on 3072 tetrahedra took 45 ms instead of 18 ms when it
followed the dot products of a residual norm.

:func:`single_blas_thread` limits OpenBLAS to one thread for the duration of a ``with`` block
or of a function it decorates. The cores are then used by the cell chunks of
:mod:`hybridge.runtime.threads`. MKL, and with it PyPardiso, has its own setting
(:mod:`hybridge.linalg.pardiso_runtime`) and is not affected.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import threading

# Names of the thread-count functions: NumPy wheels (64-bit and 32-bit integers), then system builds of OpenBLAS.
_FUNCTION_NAMES = (
    "scipy_openblas_{}_num_threads64_",
    "scipy_openblas_{}_num_threads",
    "openblas_{}_num_threads64_",
    "openblas_{}_num_threads",
)
_LOCK = threading.Lock()
_users = 0  # open single_blas_thread blocks in all threads
_previous = 1  # thread count to restore when the last block closes


@lru_cache(maxsize=1)
def _thread_functions():
    """The ``(get, set)`` thread-count functions of the OpenBLAS linked to ``numpy.linalg``, or ``None`` with another BLAS."""
    from numpy.linalg import _umath_linalg

    try:
        library = ctypes.CDLL(_umath_linalg.__file__)  # a symbol lookup includes the libraries this one links to
    except OSError:
        return None
    for name in _FUNCTION_NAMES:
        try:
            getter, setter = getattr(library, name.format("get")), getattr(library, name.format("set"))
        except AttributeError:
            continue
        getter.argtypes, getter.restype = [], ctypes.c_int
        setter.argtypes, setter.restype = [ctypes.c_int], None
        return getter, setter
    return None


def blas_threads() -> int | None:
    """Threads OpenBLAS uses for one NumPy matrix operation, or ``None`` when NumPy does not use OpenBLAS."""
    functions = _thread_functions()
    return None if functions is None else int(functions[0]())


@contextmanager
def single_blas_thread():
    """Run the block with one OpenBLAS thread per calling thread, then restore the former count.

    The setting belongs to the process. Blocks may be nested or open in several threads at
    once: the first one sets the limit and the last one to close restores the former count.
    With a BLAS other than OpenBLAS the block runs unchanged.
    """
    global _users, _previous
    functions = _thread_functions()
    if functions is None:
        yield
        return
    getter, setter = functions
    with _LOCK:
        if _users == 0:
            _previous = int(getter())
            setter(1)
        _users += 1
    try:
        yield
    finally:
        with _LOCK:
            _users -= 1
            if _users == 0:
                setter(_previous)


__all__ = ["blas_threads", "single_blas_thread"]
