r"""Numba kernels for the maps of curved elements and edges.

An edge from ``x_a`` to ``x_b`` with frame ``B``, half angle ``alpha`` and
polynomial coefficients ``c_k`` is

.. math::

    c(t) = \tfrac{1-t}{2} x_a + \tfrac{1+t}{2} x_b + \tfrac{1-t^2}{4} E(t), \qquad
    E(t) = B e(\alpha, t) + \sum_k c_k t^k,

and an element with affine map ``A xi + b`` and curved edges ``f`` is

.. math::

    F(\xi) = A \xi + b + \sum_f \lambda_a \lambda_b\, E_f(\lambda_b - \lambda_a).

Arcs have no coefficients; polynomial edges have ``B = 0``.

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


@njit(cache=True)
def _add_polynomial(coefficients, t, value, slope):
    """Add ``sum_k c_k t^k`` and its derivative to one component of ``E`` and ``dE/dt``."""
    polynomial, derivative = 0.0, 0.0
    for k in range(coefficients.shape[0] - 1, -1, -1):
        derivative = derivative * t + polynomial
        polynomial = polynomial * t + coefficients[k]
    return value + polynomial, slope + derivative


@njit(cache=True)
def _evaluate_point(r, s, matrix, vector, face_edges, face_forward, frames, half_angles, coefficients):
    """Return ``F`` and the entries of ``dF/dxi`` of one element at the reference point ``(r, s)``."""
    gradients = _BARYCENTRIC_GRADIENTS
    barycentric = (-0.5 * (r + s), 0.5 * (1.0 + r), 0.5 * (1.0 + s))
    x = matrix[0, 0] * r + matrix[0, 1] * s + vector[0]
    y = matrix[1, 0] * r + matrix[1, 1] * s + vector[1]
    j00, j01, j10, j11 = matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]
    for face in range(3):
        edge = face_edges[face]
        if edge < 0:
            continue
        start, stop = face, (face + 1) % 3
        if not face_forward[face]:
            start, stop = stop, start
        lam_a, lam_b = barycentric[start], barycentric[stop]
        e0, e1, d0, d1 = arc_blend(half_angles[edge], lam_b - lam_a)
        weight = lam_a * lam_b
        frame = frames[edge]
        value_x, value_y = frame[0, 0] * e0 + frame[0, 1] * e1, frame[1, 0] * e0 + frame[1, 1] * e1
        slope_x, slope_y = frame[0, 0] * d0 + frame[0, 1] * d1, frame[1, 0] * d0 + frame[1, 1] * d1
        if coefficients.shape[2]:
            value_x, slope_x = _add_polynomial(coefficients[edge, 0], lam_b - lam_a, value_x, slope_x)
            value_y, slope_y = _add_polynomial(coefficients[edge, 1], lam_b - lam_a, value_y, slope_y)
        x += weight * value_x
        y += weight * value_y
        for j in range(2):
            grad_a, grad_b = gradients[start][j], gradients[stop][j]
            first, second = lam_b * grad_a + lam_a * grad_b, grad_b - grad_a
            if j == 0:
                j00 += first * value_x + weight * slope_x * second
                j10 += first * value_y + weight * slope_y * second
            else:
                j01 += first * value_x + weight * slope_x * second
                j11 += first * value_y + weight * slope_y * second
    return x, y, j00, j01, j10, j11


@njit(cache=True, parallel=True)
def evaluate_curved_elements(points, matrices, vectors, face_edges, face_forward,
                             frames, half_angles, coefficients, mapped, jacobians):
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
    frames, half_angles, coefficients
        Blend data of the curved edges, ``(m, 2, 2)``, ``(m,)`` and ``(m, 2, n_c)``.
    mapped, jacobians
        Output points ``(n, nq, 2)`` and derivatives
        ``jacobians[k, q, i, j] = d F_i / d xi_j``.
    """
    for k in prange(matrices.shape[0]):
        for q in range(points.shape[0]):
            x, y, j00, j01, j10, j11 = _evaluate_point(
                points[q, 0], points[q, 1], matrices[k], vectors[k], face_edges[k], face_forward[k],
                frames, half_angles, coefficients)
            mapped[k, q, 0], mapped[k, q, 1] = x, y
            jacobians[k, q, 0, 0], jacobians[k, q, 0, 1] = j00, j01
            jacobians[k, q, 1, 0], jacobians[k, q, 1, 1] = j10, j11


@njit(cache=True)
def _invert_point(x, y, matrix, vector, face_edges, face_forward, frames, half_angles, coefficients):
    """Solve ``F(xi) = (x, y)`` by Newton steps from the parent triangle.

    Returns whether the steps converged and the reference point.
    """
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    dx, dy = x - vector[0], y - vector[1]
    r = (matrix[1, 1] * dx - matrix[0, 1] * dy) / determinant
    s = (matrix[0, 0] * dy - matrix[1, 0] * dx) / determinant
    for _ in range(30):
        px, py, j00, j01, j10, j11 = _evaluate_point(
            r, s, matrix, vector, face_edges, face_forward, frames, half_angles, coefficients)
        determinant = j00 * j11 - j01 * j10
        if determinant == 0.0:
            return False, r, s
        dx, dy = x - px, y - py
        step_r = (j11 * dx - j01 * dy) / determinant
        step_s = (j00 * dy - j10 * dx) / determinant
        length = max(abs(step_r), abs(step_s))
        damping = min(1.0, 0.5 / length) if length > 0.0 else 1.0
        r += damping * step_r
        s += damping * step_s
        if length < 1.0e-13:
            return True, r, s
        if abs(r) > 10.0 or abs(s) > 10.0:
            return False, r, s
    return length < 1.0e-10, r, s


@njit(cache=True, parallel=True)
def invert_curved_elements(points, rows, matrices, vectors, face_edges, face_forward,
                           frames, half_angles, coefficients, reference, converged):
    """Find the reference points of ``points[p]`` in the curved elements ``rows[p]``."""
    for p in prange(points.shape[0]):
        k = rows[p]
        converged[p], reference[p, 0], reference[p, 1] = _invert_point(
            points[p, 0], points[p, 1], matrices[k], vectors[k], face_edges[k], face_forward[k],
            frames, half_angles, coefficients)


@njit(cache=True, parallel=True)
def locate_in_curved_elements(points, lower, upper, matrices, vectors, face_edges, face_forward,
                              frames, half_angles, coefficients, tolerance, rows):
    """Write the curved element that contains each point into ``rows``, or -1.

    ``lower`` and ``upper`` are bounding boxes of the elements; ``tolerance``
    applies to the reference coordinates.
    """
    for p in prange(points.shape[0]):
        x, y = points[p, 0], points[p, 1]
        rows[p] = -1
        for k in range(matrices.shape[0]):
            if x < lower[k, 0] or x > upper[k, 0] or y < lower[k, 1] or y > upper[k, 1]:
                continue
            found, r, s = _invert_point(x, y, matrices[k], vectors[k], face_edges[k], face_forward[k],
                                        frames, half_angles, coefficients)
            if found and r >= -1.0 - tolerance and s >= -1.0 - tolerance and r + s <= tolerance:
                rows[p] = k
                break


@njit(cache=True, parallel=True)
def evaluate_curved_edges(t, starts, stops, frames, half_angles, coefficients, points, tangents):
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
                if coefficients.shape[2]:
                    value, slope = _add_polynomial(coefficients[edge, i], t[q], value, slope)
                points[edge, q, i] = left * starts[edge, i] + right * stops[edge, i] + weight * value
                tangents[edge, q, i] = (
                    0.5 * (stops[edge, i] - starts[edge, i]) - 0.5 * t[q] * value + weight * slope)
