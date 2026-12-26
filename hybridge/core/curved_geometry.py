r"""Geometry of the elements that own a curved edge.

:class:`CurvedEdges` lists the curved edges of a mesh by their end vertices.
:class:`CurvedGeometry` attaches them to the numbering of one mesh and
evaluates the element maps

.. math::

    F_K(\xi) = A_K \xi + b_K + \sum_f \lambda_a \lambda_b E_f(\lambda_b - \lambda_a),

which follow the curve on every curved edge ``f`` and are affine on the other
edges. All other elements of the mesh stay affine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybridge.core import curved_kernels
from hybridge.runtime.precision import REAL_DTYPE

_VALIDITY_LATTICE = 8
_SMALLEST_JACOBIAN_RATIO = 1.0e-8


@dataclass(frozen=True, eq=False)
class CurvedEdges:
    """Curved edges of a mesh, independent of its edge numbering.

    Parameters
    ----------
    curves
        Boundary curves of :mod:`hybridge.core.curves`.
    vertices
        End vertices of each curved edge, ``(num_curved, 2)``.
    curve_ids
        Index into ``curves`` of each edge.
    parameters
        Curve parameters at the two end vertices, ``(num_curved, 2)``.
    """

    curves: tuple
    vertices: np.ndarray
    curve_ids: np.ndarray
    parameters: np.ndarray

    def __post_init__(self) -> None:
        """Validate the shapes and store contiguous arrays."""
        object.__setattr__(self, "curves", tuple(self.curves))
        vertices = np.ascontiguousarray(self.vertices, dtype=np.int64)
        curve_ids = np.ascontiguousarray(self.curve_ids, dtype=np.int64)
        parameters = np.ascontiguousarray(self.parameters, dtype=np.float64)
        count = curve_ids.shape[0]
        if curve_ids.ndim != 1 or vertices.shape != (count, 2) or parameters.shape != (count, 2):
            raise ValueError("vertices and parameters must have shape (num_curved, 2) and curve_ids (num_curved,)")
        if count and (curve_ids.min() < 0 or curve_ids.max() >= len(self.curves)):
            raise ValueError("curve_ids must index curves")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "curve_ids", curve_ids)
        object.__setattr__(self, "parameters", parameters)

    @property
    def size(self) -> int:
        """Number of curved edges."""
        return int(self.curve_ids.shape[0])

    @classmethod
    def along(cls, curves, node_coords, edges, *, tolerance: float | None = None) -> "CurvedEdges":
        """Find the edges that run along the given curves.

        An edge belongs to a curve if its end vertices lie on the curve and no
        other vertex of the mesh lies between them on the curve.

        Parameters
        ----------
        curves
            Boundary curves.
        node_coords, edges
            Vertices and candidate edges of the mesh, usually its boundary edges.
        tolerance
            Largest distance of a vertex from a curve. The default is 256
            rounding units of the coordinates.
        """
        curves = tuple(curves)
        nodes = np.asarray(node_coords, dtype=np.float64)
        edges = np.asarray(edges, dtype=np.int64)
        used = np.unique(edges)
        vertices, curve_ids, parameters = [], [], []
        for index, curve in enumerate(curves):
            limit = _position_tolerance(curve) if tolerance is None else float(tolerance)
            values = curve.parameter(nodes[used])
            distance = np.linalg.norm(curve.point(values) - nodes[used], axis=-1)
            on_curve = distance <= limit
            local = np.full(nodes.shape[0], -1, dtype=np.int64)
            local[used[on_curve]] = np.arange(np.count_nonzero(on_curve))
            values = values[on_curve]
            pairs = local[edges]
            candidates = np.flatnonzero(np.all(pairs >= 0, axis=1))
            if candidates.size == 0:
                continue
            pairs = pairs[candidates]
            selected = curve.neighbour_pairs(values, pairs)
            vertices.append(edges[candidates[selected]])
            curve_ids.append(np.full(np.count_nonzero(selected), index, dtype=np.int64))
            parameters.append(curve.edge_parameters(values[pairs[selected, 0]], values[pairs[selected, 1]]))
        if not vertices:
            return cls(curves, np.empty((0, 2)), np.empty(0), np.empty((0, 2)))
        return cls(curves, np.concatenate(vertices), np.concatenate(curve_ids), np.concatenate(parameters))


def _position_tolerance(curve) -> float:
    """Distance from ``curve`` explained by rounding of the vertex coordinates."""
    return 256.0 * float(np.finfo(REAL_DTYPE).eps) * curve.scale


def _reference_lattice(resolution: int) -> np.ndarray:
    """Return the equispaced points of the reference triangle, vertices included."""
    i, j = np.meshgrid(np.arange(resolution + 1), np.arange(resolution + 1), indexing="ij")
    inside = i + j <= resolution
    return np.stack((i[inside], j[inside]), axis=1) * (2.0 / resolution) - 1.0


def _outward_normals(tangents: np.ndarray) -> np.ndarray:
    """Return unit normals on the right-hand side of the tangents."""
    normals = np.stack((tangents[..., 1], -tangents[..., 0]), axis=-1)
    return normals / np.linalg.norm(tangents, axis=-1, keepdims=True)


class CurvedGeometry:
    """Maps, Jacobians and normals of the curved elements of one mesh.

    Parameters
    ----------
    mesh
        Mesh that provides vertices, edge numbering, orientations and affine
        maps (:class:`hybridge.core.mesh.DGMesh`).
    curved_edges
        Its curved edges. Their end vertices must lie on the curves.
    check
        Reject elements whose map is not invertible.

    Attributes
    ----------
    edge_ids, edge_slot
        Mesh edges that are curved, and the row of each mesh edge in
        ``edge_ids`` (-1 if straight).
    elements, element_slot
        Elements with a curved edge, and the row of each element in
        ``elements`` (-1 if affine).
    face_edges, face_forward
        For each curved element and local face, the row of its curved edge (-1 if
        straight) and whether the element follows the edge in the direction of
        ``mesh.edges``.
    """

    def __init__(self, mesh, curved_edges: CurvedEdges, *, check: bool = True) -> None:
        """Resolve the curved edges on ``mesh`` and check the element maps."""
        self.curved_edges = curved_edges
        nodes = np.asarray(mesh.node_coords, dtype=np.float64)
        self.edge_ids, reverse = self._find_edges(mesh, curved_edges)
        self.edge_slot = np.full(mesh.num_edg, -1, dtype=np.int64)
        self.edge_slot[self.edge_ids] = np.arange(self.edge_ids.size)

        parameters = np.where(reverse[:, None], curved_edges.parameters[:, ::-1], curved_edges.parameters)
        self._frames = np.zeros((self.edge_ids.size, 2, 2))
        self._half_angles = np.zeros(self.edge_ids.size)
        polynomials = []
        ends = nodes[np.asarray(mesh.edges)[self.edge_ids]]
        for index, curve in enumerate(curved_edges.curves):
            rows = np.flatnonzero(curved_edges.curve_ids == index)
            if rows.size == 0:
                continue
            distance = np.linalg.norm(curve.point(parameters[rows]) - ends[rows], axis=-1)
            if np.max(distance) > _position_tolerance(curve):
                raise ValueError(
                    f"end vertices of curved edges are up to {np.max(distance):.3e} away from {curve}; "
                    "move them onto the curve first")
            self._frames[rows], self._half_angles[rows] = curve.edge_blend(parameters[rows])
            polynomials.append((rows, curve.edge_polynomials(parameters[rows])))
        width = max((values.shape[2] for _, values in polynomials), default=0)
        self._coefficients = np.zeros((self.edge_ids.size, 2, width))
        for rows, values in polynomials:
            self._coefficients[rows, :, :values.shape[2]] = values
        self._starts = np.ascontiguousarray(ends[:, 0])
        self._stops = np.ascontiguousarray(ends[:, 1])

        slots = self.edge_slot[np.asarray(mesh.loc2glob_edge)]
        self.elements = np.flatnonzero(np.any(slots >= 0, axis=1))
        self.element_slot = np.full(mesh.num_tri, -1, dtype=np.int64)
        self.element_slot[self.elements] = np.arange(self.elements.size)
        self.face_edges = np.ascontiguousarray(slots[self.elements])
        self.face_forward = np.ascontiguousarray(np.asarray(mesh.orientations)[self.elements])
        self._matrices = np.ascontiguousarray(mesh.aff_mats[self.elements], dtype=np.float64)
        self._vectors = np.ascontiguousarray(mesh.aff_vecs[self.elements], dtype=np.float64)
        self._parent_normals = np.ascontiguousarray(mesh.normals[self.elements], dtype=np.float64)
        if check:
            self._check_jacobians()

    @staticmethod
    def _find_edges(mesh, curved_edges) -> tuple[np.ndarray, np.ndarray]:
        """Return the mesh edge of each curved edge and whether it is reversed."""
        edges = np.asarray(mesh.edges)
        base = int(mesh.node_coords.shape[0])
        keys = np.sort(edges, axis=1) @ np.array([base, 1], dtype=np.int64)
        order = np.argsort(keys)
        wanted = np.sort(curved_edges.vertices, axis=1) @ np.array([base, 1], dtype=np.int64)
        if np.unique(wanted).size != wanted.size:
            raise ValueError("a mesh edge is listed twice as a curved edge")
        position = np.minimum(np.searchsorted(keys, wanted, sorter=order), max(keys.size - 1, 0))
        edge_ids = order[position]
        if np.any(keys[edge_ids] != wanted):
            raise ValueError("a curved edge joins two vertices that are not joined by a mesh edge")
        return edge_ids, edges[edge_ids, 0] != curved_edges.vertices[:, 0]

    def _check_jacobians(self) -> None:
        """Reject elements whose map folds or degenerates."""
        if self.elements.size == 0:
            return
        ratio = np.min(self.jacobian_ratio(_reference_lattice(_VALIDITY_LATTICE)), axis=1)
        worst = int(np.argmin(ratio))
        if ratio[worst] <= _SMALLEST_JACOBIAN_RATIO:
            x, y = self._vectors[worst] - (self._matrices[worst, :, 0] + self._matrices[worst, :, 1]) / 3.0
            raise ValueError(
                f"the map of curved element {int(self.elements[worst])} near ({x:.4g}, {y:.4g}) is not invertible "
                f"(smallest Jacobian ratio {ratio[worst]:.3e}): a curved edge crosses another edge, or two "
                "boundary edges meet at a flat angle; refine the mesh near the boundary")

    def evaluate(self, reference_points) -> tuple[np.ndarray, np.ndarray]:
        """Return the mapped points ``(n, nq, 2)`` and ``dF/dxi`` ``(n, nq, 2, 2)``.

        ``n`` is the number of curved elements, in the order of ``elements``.
        """
        points = np.ascontiguousarray(reference_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"reference_points must have shape (num_points, 2); got {points.shape}")
        mapped = np.empty((self.elements.size, points.shape[0], 2))
        jacobians = np.empty((self.elements.size, points.shape[0], 2, 2))
        curved_kernels.evaluate_curved_elements(
            points, self._matrices, self._vectors, self.face_edges, self.face_forward,
            self._frames, self._half_angles, self._coefficients, mapped, jacobians)
        return mapped, jacobians

    def invert(self, points, rows) -> np.ndarray:
        """Return the reference coordinates of ``points`` ``(n, 2)`` in the curved elements ``rows``."""
        points = np.ascontiguousarray(points, dtype=np.float64)
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        reference = np.empty_like(points)
        converged = np.empty(points.shape[0], dtype=np.bool_)
        curved_kernels.invert_curved_elements(
            points, rows, self._matrices, self._vectors, self.face_edges, self.face_forward,
            self._frames, self._half_angles, self._coefficients, reference, converged)
        if not np.all(converged):
            worst = int(np.argmin(converged))
            raise ValueError(f"point {tuple(points[worst])} is too far from curved element "
                             f"{int(self.elements[rows[worst]])} to be mapped to its reference triangle")
        return reference

    def locate(self, points, owners, *, tolerance: float = 1.0e-10) -> np.ndarray:
        """Correct the elements found for ``points`` on the straight parent triangles.

        ``owners`` holds the element whose parent triangle contains each point,
        -1 if there is none. Points owned by an affine element keep it, because
        the curved elements only exchange area across their curved edges. The
        others get the curved element that contains them, or -1.
        """
        points = np.ascontiguousarray(points, dtype=np.float64)
        owners = np.array(owners, copy=True)
        open_points = np.flatnonzero((owners < 0) | (self.element_slot[owners] >= 0))
        if open_points.size == 0 or self.elements.size == 0:
            return owners
        lower, upper = self._bounding_boxes()
        rows = np.empty(open_points.size, dtype=np.int64)
        curved_kernels.locate_in_curved_elements(
            points[open_points], lower, upper, self._matrices, self._vectors, self.face_edges, self.face_forward,
            self._frames, self._half_angles, self._coefficients, float(tolerance), rows)
        owners[open_points] = np.where(rows >= 0, self.elements[rows], -1)
        return owners

    def _bounding_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return corners ``(n, 2)`` of boxes around the curved elements.

        The boxes of 17 points per edge are enlarged by a tenth of their size,
        more than an edge can deviate from the polygon through these points.
        """
        points = self.face_points(np.linspace(-1.0, 1.0, 17)).reshape(self.elements.size, -1, 2)
        lower, upper = points.min(axis=1), points.max(axis=1)
        margin = 0.1 * np.max(upper - lower, axis=1, keepdims=True)
        return np.ascontiguousarray(lower - margin), np.ascontiguousarray(upper + margin)

    def map_points(self, reference_points) -> np.ndarray:
        """Return the images of reference points in every curved element."""
        return self.evaluate(reference_points)[0]

    def parent_jacobians(self, reference_points) -> tuple[np.ndarray, np.ndarray]:
        """Return ``G`` and ``g = det G`` of the maps from the parent triangles.

        ``G = dF/dxi A^-1`` has shape ``(n, nq, 2, 2)`` and is the identity on a
        straight element.
        """
        _, jacobians = self.evaluate(reference_points)
        gradient = jacobians @ np.linalg.inv(self._matrices)[:, None]
        return gradient, _determinant(gradient)

    def jacobian_ratio(self, reference_points) -> np.ndarray:
        """Return ``det dF/dxi / det A``, with shape ``(n, nq)``."""
        _, jacobians = self.evaluate(reference_points)
        return _determinant(jacobians) / _determinant(self._matrices)[:, None]

    def evaluate_edges(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Return points and ``dc/dt`` of the curved edges, both ``(m, nq, 2)``.

        ``t`` runs from -1 to 1 in the direction of ``mesh.edges``.
        """
        t = np.ascontiguousarray(t, dtype=np.float64)
        points = np.empty((self.edge_ids.size, t.size, 2))
        tangents = np.empty_like(points)
        curved_kernels.evaluate_curved_edges(
            t, self._starts, self._stops, self._frames, self._half_angles, self._coefficients, points, tangents)
        return points, tangents

    def edge_scale(self, t) -> np.ndarray:
        """Return the ratio of curved to straight length element, ``(m, nq)``."""
        _, tangents = self.evaluate_edges(t)
        half_chord = 0.5 * np.linalg.norm(self._stops - self._starts, axis=1)
        return np.linalg.norm(tangents, axis=-1) / half_chord[:, None]

    def face_points(self, t) -> np.ndarray:
        """Return points on the faces of the curved elements, ``(n, 3, nq, 2)``.

        ``t`` runs from vertex ``f`` to vertex ``f + 1`` of the element. Both
        elements of a curved edge get the same points, read in opposite
        directions.
        """
        t = np.asarray(t, dtype=np.float64)
        ones = np.ones_like(t)
        reference = np.stack((np.stack((t, -ones), axis=1), np.stack((-t, t), axis=1),
                              np.stack((-ones, -t), axis=1)))
        points = np.einsum("kij,fqj->kfqi", self._matrices, reference) + self._vectors[:, None, None]
        return self._replace_curved(points, self.evaluate_edges(t)[0], self.evaluate_edges(-t)[0])

    def face_normals(self, t) -> np.ndarray:
        """Return the unit outward normals on the faces, ``(n, 3, nq, 2)``."""
        t = np.asarray(t, dtype=np.float64)
        normals = np.repeat(self._parent_normals[:, :, None], t.size, axis=2)
        return self._replace_curved(normals, _outward_normals(self.evaluate_edges(t)[1]),
                                    -_outward_normals(self.evaluate_edges(-t)[1]))

    def face_scale(self, t) -> np.ndarray:
        """Return the length-element ratio on the faces, ``(n, 3, nq)``, 1 if straight."""
        t = np.asarray(t, dtype=np.float64)
        ones = np.ones((self.elements.size, 3, t.size))
        return self._replace_curved(ones, self.edge_scale(t), self.edge_scale(-t))

    def _replace_curved(self, faces, forward, backward) -> np.ndarray:
        """Overwrite the values on curved faces with those of their edges."""
        for along, values in ((self.face_forward, forward), (~self.face_forward, backward)):
            rows, local = np.nonzero((self.face_edges >= 0) & along)
            faces[rows, local] = values[self.face_edges[rows, local]]
        return faces


def _determinant(matrices: np.ndarray) -> np.ndarray:
    """Determinant of an array of 2 x 2 matrices."""
    return matrices[..., 0, 0] * matrices[..., 1, 1] - matrices[..., 0, 1] * matrices[..., 1, 0]


__all__ = ["CurvedEdges", "CurvedGeometry"]
