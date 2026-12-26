r"""Affine simplicial meshes in two and three dimensions, on the host or on a GPU.

A mesh is given by its vertex coordinates ``vertices`` ``(n_v, d)`` and its cells
``cells`` ``(n_K, d + 1)``. Local vertex ``k`` of cell ``K`` is the image of vertex
``k`` of the reference simplex (:mod:`hybridge.core.simplex.reference`) under

.. math::

    x_K(\xi) = A_K \xi + b_K, \qquad A_K[:, k-1] = (X_k - X_0)/2, \qquad
    b_K = X_0 + \sum_{k \ge 1} (X_k - X_0)/2,

so local face ``f`` of a cell is the image of face ``f`` of the reference simplex and
:math:`J_K = |\det A_K|` is the ratio of the cell volume to :math:`2^d/d!`.

**Faces.** A face is identified by the increasing tuple of its mesh vertex numbers.
This order is the global vertex order of the face, in which the trace basis of the
face is defined. Cell ``K`` lists the vertices of its local face ``f`` as
``cells[K, face_vertices[f]]`` and sees the face through the permutation
``sigma[i]`` = rank of its ``i``-th vertex among the face vertices, stored as the
index ``orientations[K, f]`` in :func:`~hybridge.core.simplex.reference.face_permutations`.

All arrays are plain and element-major, so that vectorized, Numba and CUDA code can
read the same data. :meth:`SimplexMesh.on_device` returns the same mesh with CuPy
arrays. :class:`hybridge.core.mesh.DGMesh` is the two-dimensional mesh of the
triangle solvers; the two classes are to be merged later (``TODO.md``, "Tetrahedral
Elements"), and until then they orient faces differently.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from itertools import permutations
from typing import Any

import numpy as np

from hybridge.core.simplex.reference import face_permutations, reference_simplex
from hybridge.runtime.optional import array_module, require_cupy, require_cupy_device
from hybridge.runtime.precision import REAL_DTYPE


@dataclass(frozen=True, eq=False)
class SimplexMesh:
    r"""Affine simplicial mesh of dimension ``d`` (2 or 3) with its faces, orientations and geometry.

    Build it with :func:`simplex_mesh`. Real arrays are ``REAL_DTYPE`` and index
    arrays ``int64``; all of them are NumPy arrays, or all of them CuPy arrays
    (:meth:`on_device`). Shapes, for ``n_K`` cells and ``n_F`` faces:

    - ``vertices`` ``(n_v, d)`` and ``cells`` ``(n_K, d + 1)``, as given.
    - ``affine_matrices`` ``(n_K, d, d)``, ``affine_shifts`` ``(n_K, d)`` and
      ``inverse_matrices`` ``(n_K, d, d)``: ``A_K``, ``b_K`` and ``A_K^{-1}``;
      ``jacobians`` ``(n_K,)``: ``|det A_K|``.
    - ``faces`` ``(n_F, d)``: the vertex numbers of every face in increasing order;
      the faces are sorted lexicographically.
    - ``cell_faces`` ``(n_K, d + 1)``: the face number of local face ``f`` of cell ``K``.
    - ``orientations`` ``(n_K, d + 1)``: the index in ``face_permutations(d)`` of the
      permutation through which cell ``K`` sees its local face ``f``.
    - ``face_ratios`` ``(n_K, d + 1)``: ``|F_{K,f}| / |F^|`` with ``|F^| = 2^{d-1}/(d-1)!``.
    - ``normals`` ``(n_K, d + 1, d)``: unit outward normal of local face ``f``.
    - ``face_cells`` and ``face_sides`` ``(n_F, 2)``: the cells sharing each face, in
      increasing order, and the local face number in each; ``-1`` in column 1 on the boundary.
    """

    dim: int
    vertices: Any
    cells: Any
    affine_matrices: Any
    affine_shifts: Any
    inverse_matrices: Any
    jacobians: Any
    faces: Any
    cell_faces: Any
    orientations: Any
    face_ratios: Any
    normals: Any
    face_cells: Any
    face_sides: Any

    @property
    def xp(self):
        """The array module of the mesh arrays: NumPy or CuPy."""
        return array_module(self.vertices)

    @property
    def num_cells(self) -> int:
        """Number of cells ``n_K``."""
        return int(self.cells.shape[0])

    @property
    def num_faces(self) -> int:
        """Number of faces ``n_F``, interior and boundary."""
        return int(self.faces.shape[0])

    @cached_property
    def is_boundary_face(self):
        """Boolean mask ``(n_F,)``: ``True`` for the faces of exactly one cell."""
        return self.face_cells[:, 1] < 0

    @cached_property
    def interior_faces(self):
        """Numbers of the faces shared by two cells, increasing, shape ``(n_I,)``."""
        return self.xp.flatnonzero(~self.is_boundary_face)

    @cached_property
    def boundary_faces(self):
        """Numbers of the faces of exactly one cell, increasing, shape ``(n_B,)``."""
        return self.xp.flatnonzero(self.is_boundary_face)

    @cached_property
    def h(self) -> float:
        """Largest edge length over all cells."""
        corners = self.vertices[self.cells]
        squares = [((corners[:, i] - corners[:, j]) ** 2).sum(axis=1).max() for i, j in reference_simplex(self.dim).edges]
        return float(max(float(value) for value in squares) ** 0.5)

    def map_points(self, reference_points, start: int = 0, stop: int | None = None):
        """Physical points ``x_K(xi)`` of reference points ``(n, d)`` on the cells ``start:stop``, shape ``(cells, n, d)``."""
        xp = self.xp
        xi = xp.asarray(reference_points, dtype=REAL_DTYPE)
        rows = slice(start, stop)
        return xp.matmul(xi[None], self.affine_matrices[rows].transpose(0, 2, 1)) + self.affine_shifts[rows][:, None, :]

    def pull_back(self, points, start: int = 0, stop: int | None = None):
        """Reference coordinates ``A_K^{-1}(x - b_K)`` of physical points ``(cells, n, d)``, one set per cell of ``start:stop``."""
        xp = self.xp
        rows = slice(start, stop)
        shifted = xp.asarray(points, dtype=REAL_DTYPE) - self.affine_shifts[rows][:, None, :]
        return xp.matmul(shifted, self.inverse_matrices[rows].transpose(0, 2, 1))

    def map_face_points(self, face_reference_points, faces=None):
        """Physical points of reference-face points ``(n, d - 1)`` on the given faces (default all), shape ``(faces, n, d)``.

        Vertex ``i`` of the reference face goes to mesh vertex ``self.faces[F, i]``:
        this is the parametrization of the face in its global vertex order, in
        which the trace basis is defined.
        """
        xp = self.xp
        bary = reference_simplex(self.dim - 1).barycentric(np.asarray(face_reference_points, dtype=np.float64))
        corners = self.vertices[self.faces if faces is None else self.faces[faces]]
        return xp.matmul(xp.asarray(bary, dtype=REAL_DTYPE)[None], corners)

    def on_device(self) -> "SimplexMesh":
        """Return this mesh with CuPy arrays on the current device; uploaded once per device and kept on the host mesh."""
        if self.xp is not np:
            return self
        cp = require_cupy_device()
        mirrors = self.__dict__.setdefault("_device_mirrors", {})
        device = int(cp.cuda.Device().id)
        if device not in mirrors:
            mirrors[device] = SimplexMesh(**{
                item.name: self.dim if item.name == "dim" else cp.asarray(getattr(self, item.name))
                for item in fields(self)
            })
        return mirrors[device]

    def on_host(self) -> "SimplexMesh":
        """Return this mesh with NumPy arrays (itself when it is already on the host)."""
        if self.xp is np:
            return self
        cp = require_cupy()
        return SimplexMesh(**{
            item.name: self.dim if item.name == "dim" else cp.asnumpy(getattr(self, item.name)) for item in fields(self)
        })

    def clear_device_mirrors(self) -> None:
        """Forget the CuPy copies made by :meth:`on_device`, so that their memory can be reused."""
        self.__dict__.pop("_device_mirrors", None)


def _number_faces(face_vertex_numbers: np.ndarray):
    """Number the distinct rows of ``(n, d)`` increasing vertex tuples in lexicographic order.

    Returns ``(faces, numbers, first, second)``: the distinct tuples ``(n_F, d)``,
    the number of every input row ``(n,)``, and for every face the first and the
    second input row that show it (``-1`` when there is only one). Raises
    ``ValueError`` when three rows are equal.
    """
    count, dim = face_vertex_numbers.shape
    order = np.lexsort(face_vertex_numbers[:, ::-1].T)  # stable: equal rows stay in input order
    ordered = face_vertex_numbers[order]
    starts = np.ones(count, dtype=bool)
    starts[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    positions = np.flatnonzero(starts)
    multiplicity = np.diff(np.append(positions, count))
    if np.any(multiplicity > 2):
        raise ValueError("a face is shared by more than two cells")
    numbers = np.empty(count, dtype=np.int64)
    numbers[order] = np.cumsum(starts) - 1
    second = np.full(positions.size, -1, dtype=np.int64)
    shared = multiplicity == 2
    second[shared] = order[positions[shared] + 1]
    return ordered[positions], numbers, order[positions], second


def simplex_mesh(vertices, cells) -> SimplexMesh:
    """Compute the affine maps, faces, orientations, face ratios and normals of a mesh, on the host.

    ``vertices`` has shape ``(n_v, d)`` with ``d`` 2 or 3, and ``cells`` shape
    ``(n_K, d + 1)``. The vertex order of a cell may have either sign of
    ``det A_K``. Raises ``ValueError`` for a cell of zero volume or a face shared by
    more than two cells. All operations are vectorized over the cells.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    cells = np.ascontiguousarray(cells, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3) or cells.ndim != 2 or cells.shape[1] != vertices.shape[1] + 1:
        raise ValueError(f"need vertices (n_v, 2 or 3) and cells (n_K, d + 1); got {vertices.shape} and {cells.shape}")
    if cells.shape[0] == 0:
        raise ValueError("the mesh has no cells")
    if cells.min() < 0 or cells.max() >= vertices.shape[0]:
        raise ValueError(f"cells refer to vertices outside range({vertices.shape[0]})")
    dim = vertices.shape[1]
    simplex = reference_simplex(dim)

    corners = vertices[cells]  # (n_K, d+1, d)
    edges = corners[:, 1:, :] - corners[:, :1, :]  # row k-1 is X_k - X_0
    matrices = 0.5 * edges.transpose(0, 2, 1)
    shifts = corners[:, 0, :] + 0.5 * edges.sum(axis=1)
    determinants = np.linalg.det(matrices)
    # Compared with the size of the cell itself, so that graded meshes keep their small cells.
    size = np.max(np.abs(edges), axis=(1, 2)) ** dim
    flat = np.abs(determinants) <= 1e-14 * size
    if np.any(flat):
        raise ValueError(f"{int(flat.sum())} cell(s) have zero volume; the first is cell {int(np.argmax(flat))}")
    inverses = np.linalg.inv(matrices)

    local = cells[:, np.asarray(simplex.face_vertices)]  # (n_K, d+1, d): vertices of face f in the cell's order
    faces, numbers, first, second = _number_faces(np.sort(local, axis=2).reshape(-1, dim))

    # sigma[i] = rank of the i-th vertex among the face vertices, encoded in base d.
    ranks = np.argsort(np.argsort(local, axis=2), axis=2)
    lookup = np.full(dim**dim, -1, dtype=np.int64)
    place = dim ** np.arange(dim - 1, -1, -1)
    lookup[np.asarray(face_permutations(dim)) @ place] = np.arange(len(face_permutations(dim)))
    orientations = lookup[ranks @ place]

    face_corners = vertices[local]  # (n_K, d+1, d, d)
    tangents = 0.5 * (face_corners[:, :, 1:, :] - face_corners[:, :, :1, :])
    ratios = np.sqrt(np.linalg.det(np.matmul(tangents, tangents.transpose(0, 1, 3, 2))))
    # A_K^{-T} n^_f points outward for either sign of det A_K.
    normals = np.matmul(simplex.outward_normals[None], inverses)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)

    slots = np.stack((first, second), axis=1)
    boundary = slots < 0
    real = {"dtype": REAL_DTYPE}
    return SimplexMesh(
        dim=dim,
        vertices=np.ascontiguousarray(vertices, **real),
        cells=cells,
        affine_matrices=np.ascontiguousarray(matrices, **real),
        affine_shifts=np.ascontiguousarray(shifts, **real),
        inverse_matrices=np.ascontiguousarray(inverses, **real),
        jacobians=np.ascontiguousarray(np.abs(determinants), **real),
        faces=np.ascontiguousarray(faces),
        cell_faces=np.ascontiguousarray(numbers.reshape(-1, dim + 1)),
        orientations=np.ascontiguousarray(orientations),
        face_ratios=np.ascontiguousarray(ratios, **real),
        normals=np.ascontiguousarray(normals, **real),
        face_cells=np.where(boundary, -1, slots // (dim + 1)),
        face_sides=np.where(boundary, -1, slots % (dim + 1)),
    )


def kuhn_box_mesh(divisions, lower=-1.0, upper=1.0, *, dim: int | None = None) -> SimplexMesh:
    r"""Kuhn (Freudenthal) mesh of the box :math:`\prod_k [\text{lower}_k, \text{upper}_k]`.

    ``divisions`` is the number of boxes per direction, one integer per direction
    or one integer for all ``dim`` directions; ``lower`` and ``upper`` are scalars or
    one value per direction. Every small box is cut into ``d!`` simplices around the
    diagonal from its lowest to its highest corner: for each permutation ``pi`` of
    the axes, the simplex with vertices ``c, c + e_{pi_0}, c + e_{pi_0} + e_{pi_1}, ...``
    (``e_k`` one grid step along axis ``k``). All boxes use the same diagonal
    direction, so the mesh is conforming. Vertices are numbered with axis 0
    fastest. For an odd ``pi`` the last two vertices are exchanged, so that every
    cell has ``det A_K > 0``.
    """
    if np.ndim(divisions) == 0:
        if dim is None:
            raise ValueError("give dim (2 or 3) with a single number of divisions")
        counts = np.full(int(dim), int(divisions), dtype=np.int64)
    else:
        counts = np.asarray(divisions, dtype=np.int64)
        if dim is not None and counts.size != dim:
            raise ValueError(f"divisions has {counts.size} entries but dim is {dim}")
    size = counts.size
    if size not in (2, 3) or np.any(counts < 1):
        raise ValueError(f"divisions must be 2 or 3 positive integers; got {divisions!r}")
    low, high = np.broadcast_to(np.asarray(lower, float), size), np.broadcast_to(np.asarray(upper, float), size)
    if np.any(high <= low):
        raise ValueError("upper must be larger than lower in every direction")

    axes = [np.linspace(low[k], high[k], counts[k] + 1) for k in range(size)]
    grids = np.meshgrid(*axes, indexing="ij")
    vertices = np.stack([grid.ravel(order="F") for grid in grids], axis=1)  # axis 0 fastest
    strides = np.concatenate(([1], np.cumprod(counts[:-1] + 1)))
    origins = np.stack(np.meshgrid(*[np.arange(n) for n in counts], indexing="ij"), axis=-1).reshape(-1, size)
    steps = []
    for pi in permutations(range(size)):
        path = np.concatenate(([0], np.cumsum(strides[list(pi)])))
        inversions = sum(pi[i] > pi[j] for i in range(size) for j in range(i + 1, size))
        if inversions % 2 == 1:
            path[[-2, -1]] = path[[-1, -2]]
        steps.append(path)
    cells = (origins @ strides)[:, None, None] + np.stack(steps)[None]
    return simplex_mesh(vertices, cells.reshape(-1, size + 1))


__all__ = ["SimplexMesh", "kuhn_box_mesh", "simplex_mesh"]
