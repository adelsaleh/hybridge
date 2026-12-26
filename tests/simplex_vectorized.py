"""Helpers of the tests of the vectorized NumPy/CuPy HDG path on simplices.

``MODULES`` parametrizes a test over NumPy and CuPy; the CuPy cases are skipped without a
CUDA device. The reference is the test oracle of the tetrahedral plan
(``simplex_hdg_mesh``, ``simplex_hdg_transport``), whose functions of space take points
``(n, d)``, while the package calls ``f(x, y[, z])`` with one array per coordinate.
"""

from __future__ import annotations

import numpy as np
import pytest


def cuda_available() -> bool:
    """Whether CuPy finds a CUDA device."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - no usable CUDA runtime
        return False


cuda_only = pytest.mark.skipif(not cuda_available(), reason="needs CuPy and a CUDA device")
MODULES = ("numpy", pytest.param("cupy", marks=cuda_only))
# Oblique to every face of the test meshes, as in test_simplex_hdg_advection_geometry.py.
BETA = {2: np.array([1.0, 0.45]), 3: np.array([1.0, 0.65, 0.3])}


def module(name: str):
    """The array module ``"numpy"`` or ``"cupy"``."""
    if name == "numpy":
        return np
    import cupy as cp

    return cp


def host(array) -> np.ndarray:
    """``array`` as a NumPy array."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def on_points(function):
    """Turn a function of points ``(n, d)`` into ``f(x, y[, z])``; CuPy coordinates are evaluated on the host."""

    def evaluate(*coordinates):
        """Evaluate at coordinate arrays of one common shape, and return an array of the same kind."""
        points = np.stack([host(x).ravel() for x in coordinates], axis=1)
        values = np.asarray(function(points)).reshape(coordinates[0].shape)
        if isinstance(coordinates[0], np.ndarray):
            return values
        import cupy as cp

        return cp.asarray(values)

    return evaluate


def max_difference(a, b) -> float:
    """Largest entry of ``|a - b|`` relative to ``max(1, max |b|)``."""
    a, b = host(a), host(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.abs(a - b).max(initial=0.0) / max(1.0, np.abs(b).max(initial=0.0)))
