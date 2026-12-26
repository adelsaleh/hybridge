r"""Boundary curves followed by curved mesh edges.

A curve maps a scalar parameter to a point of the plane. A mesh edge follows a
curve between two parameter values; in the edge coordinate ``t`` in ``[-1, 1]``
it is

.. math::

    c(t) = \tfrac{1-t}{2} x_a + \tfrac{1+t}{2} x_b + \tfrac{1-t^2}{4} E(t),

where ``x_a`` and ``x_b`` are its end points. Circles and ellipses are exact:
their smooth function is ``E(t) = B e(alpha, t)`` with a ``2 x 2`` frame ``B``
and a half angle ``alpha`` (``edge_blend``); ``e`` is evaluated by
:func:`hybridge.core.curved_kernels.arc_blend`. Other curves are replaced on
each edge by the polynomial of degree ``q`` that interpolates them at the
``q + 1`` Gauss-Lobatto points; ``E`` is then a polynomial of degree ``q - 2``
(``edge_polynomials``) and the distance to the curve is ``O(h^(q+1))``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hybridge.core.quadrature import _legendre_gauss_lobatto


def _finite_pair(values, name: str) -> tuple[float, float]:
    """Return two finite floats or raise ``ValueError``."""
    pair = tuple(float(value) for value in values)
    if len(pair) != 2 or not np.all(np.isfinite(pair)):
        raise ValueError(f"{name} must contain two finite numbers")
    return pair


def _parameter_pairs(parameters) -> np.ndarray:
    """Return edge parameters as a float array of shape ``(n, 2)``."""
    pairs = np.asarray(parameters, dtype=np.float64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.all(np.isfinite(pairs)):
        raise ValueError("parameters must be finite with shape (num_edges, 2)")
    return pairs


def _blend_polynomials(points: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Return the coefficients of ``E`` for edges through ``points`` ``(n, q + 1, 2)``.

    ``nodes`` are the edge coordinates of the points, -1 and 1 included. The
    result ``(n, 2, q - 1)`` holds the coefficients of ``1, t, t^2, ...``.
    """
    inner = nodes[1:-1]
    chord = 0.5 * ((1.0 - inner)[:, None] * points[:, :1] + (1.0 + inner)[:, None] * points[:, -1:])
    values = 4.0 * (points[:, 1:-1] - chord) / (1.0 - inner**2)[:, None]
    solve = np.linalg.inv(np.vander(inner, increasing=True))
    return np.einsum("ij,njd->ndi", solve, values)


def _polynomial_degree(degree) -> int:
    """Return a valid degree of polynomial edges."""
    if int(degree) != degree or not 2 <= degree <= 12:
        raise ValueError("the degree of a polynomial edge must be an integer from 2 to 12")
    return int(degree)


class _Curve:
    """Default edge data: no polynomial part."""

    def edge_polynomials(self, parameters) -> np.ndarray:
        """Return the polynomial coefficients of edges, here none: ``(n, 2, 0)``."""
        return np.zeros((_parameter_pairs(parameters).shape[0], 2, 0))


class _AngularCurve(_Curve):
    """Closed curve whose parameter is an angle of period ``2 pi``."""

    def neighbour_pairs(self, parameters, pairs) -> np.ndarray:
        """Tell which ``pairs`` of points are neighbours along the closed curve.

        ``parameters`` holds the angle of every point on the curve and
        ``pairs`` the indices of two of them per row.
        """
        parameters = np.asarray(parameters, dtype=np.float64)
        rank = np.empty(parameters.size, dtype=np.int64)
        rank[np.argsort(parameters, kind="stable")] = np.arange(parameters.size)
        distance = np.abs(rank[pairs[:, 1]] - rank[pairs[:, 0]])
        return (distance == 1) | (distance == parameters.size - 1)

    def edge_parameters(self, start, stop) -> np.ndarray:
        """Return ``(start, stop)`` angles of the shorter arc between two angles."""
        start = np.asarray(start, dtype=np.float64)
        turn = np.remainder(np.asarray(stop, dtype=np.float64) - start + np.pi, 2.0 * np.pi) - np.pi
        return np.stack((start, start + turn), axis=-1)


@dataclass(frozen=True)
class EllipseCurve(_AngularCurve):
    """Ellipse ``center + A (cos s, sin s)``, parametrized by the angle ``s``.

    Parameters
    ----------
    center
        Center of the ellipse.
    semi_axes
        Lengths of the two semi-axes.
    angle
        Angle in radians from the x axis to the first semi-axis.
    """

    center: tuple[float, float]
    semi_axes: tuple[float, float]
    angle: float = 0.0

    def __post_init__(self) -> None:
        """Validate the parameters and store them as floats."""
        object.__setattr__(self, "center", _finite_pair(self.center, "center"))
        object.__setattr__(self, "semi_axes", _finite_pair(self.semi_axes, "semi_axes"))
        object.__setattr__(self, "angle", float(self.angle))
        if min(self.semi_axes) <= 0.0:
            raise ValueError("semi_axes must be positive")
        if not np.isfinite(self.angle):
            raise ValueError("angle must be finite")

    @property
    def axes(self) -> np.ndarray:
        """Matrix whose columns are the two semi-axis vectors."""
        cosine, sine = np.cos(self.angle), np.sin(self.angle)
        return np.array([[cosine, -sine], [sine, cosine]]) * np.asarray(self.semi_axes)

    @property
    def scale(self) -> float:
        """Largest coordinate magnitude on the curve, used for tolerances."""
        return float(np.max(np.abs(self.center)) + max(self.semi_axes))

    def point(self, parameter) -> np.ndarray:
        """Return the points at ``parameter``, with shape ``(..., 2)``."""
        s = np.asarray(parameter, dtype=np.float64)
        return np.asarray(self.center) + np.stack((np.cos(s), np.sin(s)), axis=-1) @ self.axes.T

    def parameter(self, points) -> np.ndarray:
        """Return the angle in ``(-pi, pi]`` of points on or near the curve."""
        relative = np.asarray(points, dtype=np.float64) - np.asarray(self.center)
        unit = relative @ np.linalg.inv(self.axes).T
        return np.arctan2(unit[..., 1], unit[..., 0])

    def edge_blend(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """Return the frames ``(n, 2, 2)`` and half angles ``(n,)`` of edges."""
        pairs = _parameter_pairs(parameters)
        middle = 0.5 * (pairs[:, 0] + pairs[:, 1])
        half_angle = 0.5 * (pairs[:, 1] - pairs[:, 0])
        if np.any(np.abs(half_angle) >= 0.5 * np.pi):
            raise ValueError("an edge must cover less than half of its ellipse; refine the boundary")
        cosine, sine = np.cos(middle), np.sin(middle)
        rotation = np.stack((np.stack((cosine, -sine), axis=-1), np.stack((sine, cosine), axis=-1)), axis=-2)
        return self.axes @ rotation, half_angle


class CircleCurve(EllipseCurve):
    """Circle of the given ``center`` and ``radius``, parametrized by the angle."""

    def __init__(self, center, radius: float) -> None:
        """Store the circle as an ellipse with equal semi-axes."""
        super().__init__(center, (radius, radius))

    @property
    def radius(self) -> float:
        """Radius of the circle."""
        return self.semi_axes[0]

    def __repr__(self) -> str:
        """Describe the circle by its center and radius."""
        return f"CircleCurve(center={self.center}, radius={self.radius})"


@dataclass(frozen=True)
class SegmentCurve(_Curve):
    """Straight segment from ``start`` to ``stop``, parametrized on ``[0, 1]``.

    An edge on a segment is straight. It goes through the code of curved
    elements and must reproduce the affine element.
    """

    start: tuple[float, float]
    stop: tuple[float, float]

    def __post_init__(self) -> None:
        """Validate the end points and store them as floats."""
        object.__setattr__(self, "start", _finite_pair(self.start, "start"))
        object.__setattr__(self, "stop", _finite_pair(self.stop, "stop"))
        if self.start == self.stop:
            raise ValueError("start and stop must differ")

    @property
    def scale(self) -> float:
        """Largest coordinate magnitude on the segment, used for tolerances."""
        return float(np.max(np.abs((self.start, self.stop))))

    def point(self, parameter) -> np.ndarray:
        """Return the points at ``parameter``, with shape ``(..., 2)``."""
        s = np.asarray(parameter, dtype=np.float64)[..., None]
        return (1.0 - s) * np.asarray(self.start) + s * np.asarray(self.stop)

    def parameter(self, points) -> np.ndarray:
        """Return the parameter of the orthogonal projection onto the line."""
        direction = np.asarray(self.stop) - np.asarray(self.start)
        relative = np.asarray(points, dtype=np.float64) - np.asarray(self.start)
        return relative @ direction / (direction @ direction)

    def neighbour_pairs(self, parameters, pairs) -> np.ndarray:
        """Tell which ``pairs`` of points are neighbours along the segment."""
        parameters = np.asarray(parameters, dtype=np.float64)
        rank = np.empty(parameters.size, dtype=np.int64)
        rank[np.argsort(parameters, kind="stable")] = np.arange(parameters.size)
        return np.abs(rank[pairs[:, 1]] - rank[pairs[:, 0]]) == 1

    def edge_parameters(self, start, stop) -> np.ndarray:
        """Return the ``(start, stop)`` parameters of edges."""
        return np.stack(np.broadcast_arrays(np.asarray(start, dtype=np.float64),
                                            np.asarray(stop, dtype=np.float64)), axis=-1)

    def edge_blend(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """Return zero frames and half angles: the edge equals its chord."""
        count = _parameter_pairs(parameters).shape[0]
        return np.zeros((count, 2, 2)), np.zeros(count)


@dataclass(frozen=True)
class PolarCurve(_AngularCurve):
    """Closed curve ``center + r(s) (cos s, sin s)`` with polynomial edges.

    Parameters
    ----------
    center
        Point from which the radius is measured.
    radius
        Vectorized smooth function ``r(s) > 0`` of period ``2 pi``.
    degree
        Degree ``q`` of the polynomial that replaces the curve on each edge. Solutions of
        degree ``p`` keep their rates with ``q >= p + 1``; a lower degree adds an error
        ``O(h^(q+1/2))`` to the flux and to transport along a closed wall.
    """

    center: tuple[float, float]
    radius: Callable
    degree: int = 4

    def __post_init__(self) -> None:
        """Validate the parameters."""
        object.__setattr__(self, "center", _finite_pair(self.center, "center"))
        object.__setattr__(self, "degree", _polynomial_degree(self.degree))
        radii = np.asarray(self.radius(np.linspace(-np.pi, np.pi, 721)), dtype=np.float64)
        if radii.shape != (721,) or not np.all(np.isfinite(radii)) or np.min(radii) <= 0.0:
            raise ValueError("radius must be a vectorized function with finite positive values")
        object.__setattr__(self, "_largest_radius", float(np.max(radii)))

    @property
    def scale(self) -> float:
        """Largest coordinate magnitude on the curve, used for tolerances."""
        return float(np.max(np.abs(self.center))) + self._largest_radius

    def point(self, parameter) -> np.ndarray:
        """Return the points at ``parameter``, with shape ``(..., 2)``."""
        s = np.asarray(parameter, dtype=np.float64)
        return np.asarray(self.center) + self.radius(s)[..., None] * np.stack((np.cos(s), np.sin(s)), axis=-1)

    def parameter(self, points) -> np.ndarray:
        """Return the angle in ``(-pi, pi]`` of points seen from the center."""
        relative = np.asarray(points, dtype=np.float64) - np.asarray(self.center)
        return np.arctan2(relative[..., 1], relative[..., 0])

    def edge_blend(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """Return zero frames and half angles: the edges have no arc part."""
        pairs = _parameter_pairs(parameters)
        if np.any(np.abs(pairs[:, 1] - pairs[:, 0]) >= np.pi):
            raise ValueError("an edge must cover less than half of its curve; refine the boundary")
        return np.zeros((pairs.shape[0], 2, 2)), np.zeros(pairs.shape[0])

    def edge_polynomials(self, parameters) -> np.ndarray:
        """Return the coefficients of the interpolating polynomials, ``(n, 2, degree - 1)``."""
        pairs = _parameter_pairs(parameters)
        nodes = _legendre_gauss_lobatto(self.degree + 1)[0]
        angles = 0.5 * ((1.0 - nodes) * pairs[:, :1] + (1.0 + nodes) * pairs[:, 1:])
        return _blend_polynomials(self.point(angles), nodes)


class PolynomialCurve(_Curve):
    """Polynomial edges given by their points, for example sampled on a CAD curve.

    Parameters
    ----------
    points
        Points ``(num_edges, q + 1, 2)`` of each edge at the ``q + 1``
        Gauss-Lobatto points of ``[-1, 1]``, end vertices included.

    Notes
    -----
    Edge ``i`` covers the parameters ``[2 i, 2 i + 1]``, see ``parameters``. The
    edges need not be connected.
    """

    def __init__(self, points) -> None:
        """Validate and store the edge points."""
        points = np.array(points, dtype=np.float64, copy=True)
        if points.ndim != 3 or points.shape[2] != 2 or not np.all(np.isfinite(points)):
            raise ValueError("points must be finite with shape (num_edges, degree + 1, 2)")
        self.degree = _polynomial_degree(points.shape[1] - 1)
        points.setflags(write=False)
        self.points = points
        self._coefficients = _blend_polynomials(points, _legendre_gauss_lobatto(self.degree + 1)[0])

    def __repr__(self) -> str:
        """Describe the edges by their number and degree."""
        return f"PolynomialCurve({self.points.shape[0]} edges of degree {self.degree})"

    @property
    def parameters(self) -> np.ndarray:
        """Parameters at the two ends of every edge, ``(num_edges, 2)``."""
        first = 2.0 * np.arange(self.points.shape[0])
        return np.stack((first, first + 1.0), axis=1)

    @property
    def scale(self) -> float:
        """Largest coordinate magnitude of the edge points, used for tolerances."""
        return float(np.max(np.abs(self.points), initial=1.0e-300))

    def point(self, parameter) -> np.ndarray:
        """Return the points at ``parameter``, with shape ``(..., 2)``."""
        s = np.asarray(parameter, dtype=np.float64)
        edge = np.floor(0.5 * s).astype(np.int64)
        t = 2.0 * (s - 2.0 * edge) - 1.0
        powers = t[..., None] ** np.arange(self.degree - 1)
        blend = np.einsum("...di,...i->...d", self._coefficients[edge], powers)
        left, right = 0.5 * (1.0 - t)[..., None], 0.5 * (1.0 + t)[..., None]
        return left * self.points[edge, 0] + right * self.points[edge, -1] + left * right * blend

    def edge_blend(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """Return zero frames and half angles: the edges have no arc part."""
        count = _parameter_pairs(parameters).shape[0]
        return np.zeros((count, 2, 2)), np.zeros(count)

    def edge_polynomials(self, parameters) -> np.ndarray:
        """Return the coefficients of whole edges, ``(n, 2, degree - 1)``."""
        pairs = _parameter_pairs(parameters)
        edge = np.floor(0.5 * np.min(pairs, axis=1)).astype(np.int64)
        if np.any(np.sort(pairs, axis=1) != self.parameters[edge]):
            raise ValueError("a mesh edge must cover one whole edge of a PolynomialCurve")
        reverse = pairs[:, 0] > pairs[:, 1]
        signs = np.where(reverse[:, None], (-1.0) ** np.arange(self.degree - 1), 1.0)
        return self._coefficients[edge] * signs[:, None]


__all__ = ["CircleCurve", "EllipseCurve", "PolarCurve", "PolynomialCurve", "SegmentCurve"]
