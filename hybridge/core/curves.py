r"""Boundary curves followed by curved mesh edges.

A curve maps a scalar parameter to a point of the plane. A mesh edge follows a
curve between two parameter values; in the edge coordinate ``t`` in ``[-1, 1]``
it is

.. math::

    c(t) = \tfrac{1-t}{2} x_a + \tfrac{1+t}{2} x_b + \tfrac{1-t^2}{4} E(t),

where ``x_a`` and ``x_b`` are its end points. Every curve here gives the smooth
function ``E`` of an edge as ``E(t) = B e(alpha, t)`` with a ``2 x 2`` frame
``B`` and a half angle ``alpha``; ``e`` is evaluated by
:func:`hybridge.core.curved_kernels.arc_blend`. Circles and ellipses are exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


@dataclass(frozen=True)
class EllipseCurve:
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
class SegmentCurve:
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


__all__ = ["CircleCurve", "EllipseCurve", "SegmentCurve"]
