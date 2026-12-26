r"""Coefficients of a curved element on its straight parent triangle.

Let ``G`` be the Jacobian of the map from the parent triangle to the curved
element, ``g = det G`` and ``s`` the ratio of curved to straight length element
on a face. With the scalar unknown and the trace composed with the map and the
flux transformed by ``q = G q~ / g`` (contravariant Piola map), the HDG
equations of the curved element are those of the parent triangle with

===============================  =====================================
physical quantity                value on the parent triangle
===============================  =====================================
reaction ``r``, source ``f``     ``g r``, ``g f``
inverse diffusion ``K``          ``G^T K G / g``
velocity ``b`` in the volume     ``g G^{-1} b``
``b . n`` and ``tau`` on faces   ``s b . n`` and ``s tau``
===============================  =====================================

``b . n`` uses the true normal. The assembly kernels therefore need no change:
the functions below convert sampled coefficients, on the curved elements only.
The formulas are plain array expressions valid for NumPy and CuPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybridge.core.space import DGSpace, DGTraceSpace


@dataclass(frozen=True)
class VolumeMetric:
    """Maps from the parent triangles to the curved elements at volume points.

    ``gradient`` is ``G`` with shape ``(num_curved, nq, 2, 2)`` and
    ``determinant`` is ``g`` with shape ``(num_curved, nq)``.
    """

    elements: np.ndarray
    gradient: np.ndarray
    determinant: np.ndarray


def volume_metric(space: DGSpace, reference_points=None) -> VolumeMetric:
    """Return the metric at reference points, by default the volume quadrature of ``space``.

    The metric at the volume quadrature points is kept with ``space``.
    """
    geometry = space.mesh.geometry
    if geometry is None:
        raise ValueError("volume_metric needs a mesh with curved elements")
    if reference_points is not None:
        return VolumeMetric(geometry.elements, *geometry.parent_jacobians(reference_points))
    cached = getattr(space, "_curved_volume_metric", None)
    if cached is None:
        cached = VolumeMetric(geometry.elements, *geometry.parent_jacobians(space.quad_data.Krf_quads))
        space._curved_volume_metric = cached
    return cached


def pull_back_velocity(velocity, metric: VolumeMetric):
    """Return ``g G^{-1} b`` for velocities ``(num_curved, nq, 2)``."""
    out = velocity.copy()
    gradient = metric.gradient
    out[..., 0] = gradient[..., 1, 1] * velocity[..., 0] - gradient[..., 0, 1] * velocity[..., 1]
    out[..., 1] = gradient[..., 0, 0] * velocity[..., 1] - gradient[..., 1, 0] * velocity[..., 0]
    return out


def pull_back_inverse_diffusion(inverse, metric: VolumeMetric):
    """Return ``G^T K G / g`` for tensors ``(num_curved, nq, 4)`` ordered 00, 01, 10, 11.

    Symmetric tensors give results that are symmetric to the last bit, which
    the symmetric local solver requires.
    """
    g00, g01 = metric.gradient[..., 0, 0], metric.gradient[..., 0, 1]
    g10, g11 = metric.gradient[..., 1, 0], metric.gradient[..., 1, 1]
    k00, k01, k10, k11 = (inverse[..., component] for component in range(4))
    a00, a01 = k00 * g00 + k01 * g10, k00 * g01 + k01 * g11
    a10, a11 = k10 * g00 + k11 * g10, k10 * g01 + k11 * g11
    out = inverse.copy()
    out[..., 0] = g00 * a00 + g10 * a10
    out[..., 1] = g00 * a01 + g10 * a11
    symmetric = k01 == k10
    out[..., 2] = symmetric * out[..., 1] + ~symmetric * (g01 * a00 + g11 * a10)
    out[..., 3] = g01 * a01 + g11 * a11
    return out / metric.determinant[..., None]


def parent_velocity(velocity, space: DGSpace):
    """Return volume velocities ``(K, nq, 2)`` with the curved elements pulled back.

    An affine mesh returns the input.
    """
    if space.mesh.geometry is None:
        return velocity
    metric = volume_metric(space)
    out = velocity.copy()
    out[metric.elements] = pull_back_velocity(velocity[metric.elements], metric)
    return out


def parent_face_values(values, space: DGSpace, trace_space: DGTraceSpace):
    """Return face values ``(K, 3, nq)`` times the length ratio ``s`` of curved faces.

    An affine mesh returns the input.
    """
    geometry = space.mesh.geometry
    if geometry is None:
        return values
    out = np.array(values, copy=True)
    out[geometry.elements] *= geometry.face_scale(trace_space.quads)
    return out


__all__ = [
    "VolumeMetric",
    "parent_face_values",
    "parent_velocity",
    "pull_back_inverse_diffusion",
    "pull_back_velocity",
    "volume_metric",
]
