r"""Numba kernels for the maps of curved elements and edges.

An edge from ``x_a`` to ``x_b`` with frame ``B`` and half angle ``alpha`` is

.. math::

    c(t) = \tfrac{1-t}{2} x_a + \tfrac{1+t}{2} x_b + \tfrac{1-t^2}{4} B e(\alpha, t),

and an element with affine map ``A xi + b`` and curved edges ``f`` is

.. math::

    F(\xi) = A \xi + b + \sum_f \lambda_a \lambda_b\, B_f e(\alpha_f, \lambda_b - \lambda_a).

``a`` and ``b`` are the first and second vertex of the mesh edge, in the
direction stored by the mesh, whatever the side of the element.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from hybridge.runtime.optional import njit

# Gradients of the barycentric coordinates of conv{(-1,-1), (1,-1), (-1,1)}.
_BARYCENTRIC_GRADIENTS = ((-0.5, -0.5), (0.5, 0.0), (0.0, 0.5))


@njit(cache=True)
def _sinc(x):
    """``sin(x) / x``."""
    return 1.0 if x == 0.0 else np.sin(x) / x


@njit(cache=True)
def _sinc_derivative(x):
    """Derivative of ``sin(x) / x``, by its power series for ``|x| < 1``."""
    if abs(x) >= 1.0:
        return (np.cos(x) - np.sin(x) / x) / x
    term = 1.0 / 3.0
    total = term
    square = x * x
    for k in range(10):
        term *= -square / ((2 * k + 2) * (2 * k + 5))
        total += term
    return -x * total


@njit(cache=True)
def arc_blend(alpha, t):
    r"""Return ``e(alpha, t)`` and its derivative in ``t``.

    ``e = 4 (c - chord) / (1 - t^2)`` for the arc ``c = (cos(alpha t),
    sin(alpha t))`` of the unit circle. With ``a = (1 + t)/2`` and
    ``b = (1 - t)/2`` it equals

    ``(2 alpha^2 sinc(alpha a) sinc(alpha b),
    2 alpha [sinc(alpha a) cos(alpha b) - cos(alpha a) sinc(alpha b)])``,

    which is smooth up to ``t = -1`` and ``t = 1``.
    """
    u = 0.5 * alpha * (1.0 + t)
    v = 0.5 * alpha * (1.0 - t)
    sinc_u, sinc_v = _sinc(u), _sinc(v)
    slope_u, slope_v = _sinc_derivative(u), _sinc_derivative(v)
    cos_u, cos_v = np.cos(u), np.cos(v)
    square = alpha * alpha
    radial = 2.0 * square * sinc_u * sinc_v
    tangential = 2.0 * alpha * (sinc_u * cos_v - cos_u * sinc_v)
    d_radial = alpha * square * (slope_u * sinc_v - sinc_u * slope_v)
    d_tangential = square * (slope_u * cos_v + sinc_u * np.sin(v) + np.sin(u) * sinc_v + cos_u * slope_v)
    return radial, tangential, d_radial, d_tangential


@njit(cache=True, parallel=True)
def evaluate_curved_elements(points, matrices, vectors, face_edges, face_forward,
                             frames, half_angles, mapped, jacobians):
    """Evaluate the maps of curved elements and their derivatives.

    Parameters
    ----------
    points
        Reference points ``(nq, 2)``.
    matrices, vectors
        Affine maps of the parent triangles, ``(n, 2, 2)`` and ``(n, 2)``.
    face_edges, face_forward
        Curved-edge row of each local face (-1 if straight) and whether the
        element runs along the edge in its stored direction, ``(n, 3)``.
    frames, half_angles
        Blend data of the curved edges.
    mapped, jacobians
        Output points ``(n, nq, 2)`` and derivatives
        ``jacobians[k, q, i, j] = d F_i / d xi_j``.
    """
    gradients = _BARYCENTRIC_GRADIENTS
    for k in prange(matrices.shape[0]):
        for q in range(points.shape[0]):
            r, s = points[q, 0], points[q, 1]
            barycentric = (-0.5 * (r + s), 0.5 * (1.0 + r), 0.5 * (1.0 + s))
            for i in range(2):
                mapped[k, q, i] = matrices[k, i, 0] * r + matrices[k, i, 1] * s + vectors[k, i]
                jacobians[k, q, i, 0] = matrices[k, i, 0]
                jacobians[k, q, i, 1] = matrices[k, i, 1]
            for face in range(3):
                edge = face_edges[k, face]
                if edge < 0:
                    continue
                start, stop = face, (face + 1) % 3
                if not face_forward[k, face]:
                    start, stop = stop, start
                lam_a, lam_b = barycentric[start], barycentric[stop]
                e0, e1, d0, d1 = arc_blend(half_angles[edge], lam_b - lam_a)
                weight = lam_a * lam_b
                for i in range(2):
                    value = frames[edge, i, 0] * e0 + frames[edge, i, 1] * e1
                    slope = frames[edge, i, 0] * d0 + frames[edge, i, 1] * d1
                    mapped[k, q, i] += weight * value
                    for j in range(2):
                        grad_a, grad_b = gradients[start][j], gradients[stop][j]
                        jacobians[k, q, i, j] += (
                            (lam_b * grad_a + lam_a * grad_b) * value + weight * slope * (grad_b - grad_a))


@njit(cache=True, parallel=True)
def evaluate_curved_edges(t, starts, stops, frames, half_angles, points, tangents):
    """Evaluate curved edges and their derivatives in the edge coordinate.

    ``points`` and ``tangents`` are outputs of shape ``(n, nq, 2)``.
    """
    for edge in prange(starts.shape[0]):
        for q in range(t.shape[0]):
            e0, e1, d0, d1 = arc_blend(half_angles[edge], t[q])
            left, right = 0.5 * (1.0 - t[q]), 0.5 * (1.0 + t[q])
            weight = left * right
            for i in range(2):
                value = frames[edge, i, 0] * e0 + frames[edge, i, 1] * e1
                slope = frames[edge, i, 0] * d0 + frames[edge, i, 1] * d1
                points[edge, q, i] = left * starts[edge, i] + right * stops[edge, i] + weight * value
                tangents[edge, q, i] = (
                    0.5 * (stops[edge, i] - starts[edge, i]) - 0.5 * t[q] * value + weight * slope)
