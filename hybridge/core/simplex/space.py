r"""Discontinuous polynomial spaces on simplicial meshes in two and three dimensions.

:class:`SimplexDGSpace` joins a :class:`~hybridge.core.simplex.mesh.SimplexMesh`, a
volume basis of :math:`P_p(K)` (``n_u`` functions) and a trace basis of
:math:`P_p(F)` (``n_t`` functions per face, in the global vertex order of the face).
Cell coefficients have shape ``(n_K, n_u)`` and trace coefficients ``(n_F, n_t)``.

Every method is written with batched array operations and runs on NumPy or CuPy
arrays, chosen by ``xp``. Functions of space are called as in the rest of
:mod:`hybridge`, with one array per coordinate: ``f(x, y)`` or ``f(x, y, z)``. On a GPU
they receive CuPy arrays and must accept them.

The module sits above :mod:`hybridge.core.quadrature`, which owns the reference
integrals. :class:`hybridge.core.space.DGSpace` is the two-dimensional space of the
triangle solvers; the two are to be merged later.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import numpy as np

from hybridge.core.quadrature import ReferenceElementData, _evaluate_basis, _evaluate_simplex_basis
from hybridge.core.simplex.chunks import run_cell_chunks
from hybridge.core.simplex.mesh import SimplexMesh
from hybridge.core.simplex.reference import simplex_face_rule, simplex_volume_rule
from hybridge.runtime.optional import array_module, require_cupy, require_cupy_device
from hybridge.runtime.precision import REAL_DTYPE


@lru_cache(maxsize=64)
def _reference_element(dim: int, order: int, basis_type: str) -> ReferenceElementData:
    """One shared set of reference integrals per dimension, degree and volume basis."""
    build = ReferenceElementData.triangle if dim == 2 else ReferenceElementData.tetrahedron
    return build(order, basis_type=basis_type)


@dataclass(frozen=True, eq=False)
class SimplexReferenceTables:
    r"""Reference integrals of one volume basis ``phi`` and one trace basis ``mu`` as NumPy or CuPy arrays.

    ``o`` runs over the ``d!`` face orientations and ``f`` over the ``d + 1`` faces.

    - ``mass`` ``(n_u, n_u)``: :math:`\int_{\hat K} \phi_i \phi_j`.
    - ``derivative`` ``(d, n_u, n_u)``: :math:`\int_{\hat K} \phi_i\, \partial_k \phi_j`.
    - ``face_mass`` ``(d + 1, n_u, n_u)``: :math:`\int_{\hat F} (\phi_i \phi_j) \circ F_f`.
    - ``trace_element`` ``(d! (d + 1), n_t, n_u)``: entry ``o (d + 1) + f`` holds
      :math:`\int_{\hat F} (\mu_a \circ \sigma_o)(\phi_i \circ F_f)`.
    - ``trace_mass`` ``(n_t, n_t)``: :math:`\int_{\hat F} \mu_a \mu_b`.
    """

    mass: Any
    derivative: Any
    face_mass: Any
    trace_element: Any
    trace_mass: Any


class SimplexDGSpace:
    """Polynomials of degree ``order`` on every cell and every face of a simplicial mesh.

    ``basis_type`` names the volume basis and ``trace_basis`` the basis on faces (names
    of ``ReferenceElementData``). The default ``"orthonormal"`` makes the reference
    mass matrices identities, so the mass matrix of an affine cell is ``J_K`` times
    the identity. Attributes: ``mesh``, ``order``, ``dim``, ``reference``
    (:class:`~hybridge.core.quadrature.ReferenceElementData`), ``trace_reference``
    (its ``ReferenceTraceTables``), ``n_u`` and ``n_t``.
    """

    def __init__(self, mesh: SimplexMesh, order: int, *, basis_type: str = "orthonormal",
                 trace_basis: str = "orthonormal"):
        """Select the mesh, the degree and the two bases; reference integrals are shared between spaces."""
        if not isinstance(mesh, SimplexMesh):
            raise TypeError(f"mesh must be a SimplexMesh; got {type(mesh).__name__}")
        self.mesh = mesh.on_host()
        self.order = int(order)
        self.dim = mesh.dim
        self.reference = _reference_element(self.dim, self.order, str(basis_type))
        self.basis_type = self.reference.basis_type
        self.trace_reference = self.reference.trace_tables(trace_basis)
        self.trace_basis = self.trace_reference.trace_basis
        self.n_u = int(self.reference.el_dof)
        self.n_t = int(self.trace_reference.face_dof)
        self._tables: dict[Any, SimplexReferenceTables] = {}

    def __repr__(self) -> str:
        """Short description with the mesh size, the degree and the bases."""
        return (f"SimplexDGSpace(dim={self.dim}, order={self.order}, cells={self.mesh.num_cells}, "
                f"basis_type={self.basis_type!r}, trace_basis={self.trace_basis!r})")

    @property
    def num_cell_dofs(self) -> int:
        """Number of cell unknowns ``n_K n_u``."""
        return self.mesh.num_cells * self.n_u

    @property
    def num_interior_trace_dofs(self) -> int:
        """Number of trace unknowns on the interior faces, ``n_I n_t``: the size of the condensed system."""
        return int(self.mesh.interior_faces.size) * self.n_t

    def mesh_for(self, xp) -> SimplexMesh:
        """The mesh with arrays of the module ``xp`` (NumPy or CuPy)."""
        return self.mesh if xp is np else self.mesh.on_device()

    def tables(self, xp=np) -> SimplexReferenceTables:
        """The reference integrals as ``REAL_DTYPE`` arrays of the module ``xp``; one copy per device is kept."""
        key = None if xp is np else int(require_cupy_device().cuda.Device().id)
        if key not in self._tables:
            self._tables[key] = SimplexReferenceTables(
                mass=xp.asarray(self.reference.exact_mass),
                derivative=xp.asarray(self.reference.derivative_matrices),
                face_mass=xp.asarray(self.reference.face_mass),
                trace_element=xp.asarray(self.trace_reference.trace_element_coupling),
                trace_mass=xp.asarray(self.trace_reference.trace_mass),
            )
        return self._tables[key]

    # -- quadrature ---------------------------------------------------------

    @cached_property
    def _rule_cache(self) -> dict:
        """Quadrature points, weights and basis values, by kind, exact degree and device."""
        return {}

    def _volume_rule(self, degree: int, xp):
        """Host points ``(nq, d)`` and, in the module ``xp``, weights ``(nq,)`` and basis values ``(nq, n_u)``."""
        key = ("volume", int(degree), None if xp is np else int(xp.cuda.Device().id))
        if key not in self._rule_cache:
            points, weights = simplex_volume_rule(self.dim, int(degree))
            basis = _evaluate_basis(self.basis_type, self.order, points)
            self._rule_cache[key] = (points, xp.asarray(weights, dtype=REAL_DTYPE), xp.asarray(basis, dtype=REAL_DTYPE))
        return self._rule_cache[key]

    def _face_rule(self, degree: int, xp):
        """Host points ``(nq, d - 1)`` and, in the module ``xp``, weights ``(nq,)`` and trace basis values ``(nq, n_t)``."""
        key = ("face", int(degree), None if xp is np else int(xp.cuda.Device().id))
        if key not in self._rule_cache:
            points, weights = simplex_face_rule(self.dim, int(degree))
            basis = _evaluate_simplex_basis(self.trace_basis, self.dim - 1, self.order, points, gradients=False)
            self._rule_cache[key] = (points, xp.asarray(weights, dtype=REAL_DTYPE), xp.asarray(basis, dtype=REAL_DTYPE))
        return self._rule_cache[key]

    # -- moments and projections --------------------------------------------

    def cell_moments(self, function, start: int = 0, stop: int | None = None, *, degree: int | None = None, xp=np):
        r"""Moments :math:`\int_K f \phi_i` on the cells ``start:stop``, shape ``(cells, n_u)``.

        ``function`` is a constant, a callable ``f(x, y[, z])``, or cell coefficients
        ``(n_K, n_u)`` of a polynomial of this space. A callable is integrated with
        a rule exact for total degree ``degree`` (default ``2p + 2``); the other two
        are integrated exactly. The cells are treated at once; loop over chunks for
        a large mesh (:meth:`all_cell_moments`).
        """
        mesh = self.mesh_for(xp)
        jacobians = mesh.jacobians[start:stop, None]
        if callable(function):
            points, weights, basis = self._volume_rule(2 * self.order + 2 if degree is None else degree, xp)
            values = _evaluate(function, mesh.map_points(points, start, stop), xp)
            return jacobians * ((values * weights) @ basis)
        if np.ndim(function) == 0:
            points, weights, basis = self._volume_rule(2 * self.order, xp)
            return jacobians * (float(function) * (weights @ basis))[None]
        coefficients = self._cell_coefficients(function, xp)[start:stop]
        return jacobians * (coefficients @ self.tables(xp).mass)

    def _cell_coefficients(self, values, xp):
        """Check the shape ``(n_K, n_u)`` of cell coefficients and return them in the module ``xp``."""
        if tuple(values.shape) != (self.mesh.num_cells, self.n_u):
            raise ValueError(f"cell coefficients must have shape {(self.mesh.num_cells, self.n_u)}; got {tuple(values.shape)}")
        return _to_module(values, xp)

    def _volume_bytes(self, degree: int) -> int:
        """Bytes of the temporaries of one cell in a volume quadrature exact for ``degree``."""
        return 8 * (2 * self.dim + 3) * (int(degree) // 2 + 1) ** self.dim + 8 * self.n_u

    def all_cell_moments(self, function, *, degree: int | None = None, xp=np, chunk_cells: int | None = None):
        """:meth:`cell_moments` of every cell, computed in chunks of cells; shape ``(n_K, n_u)``."""
        degree = 2 * self.order + 2 if degree is None else int(degree)
        self._volume_rule(degree, xp)  # tabulated once, before the threads start
        self.tables(xp)
        out = xp.empty((self.mesh.num_cells, self.n_u), dtype=REAL_DTYPE)

        def fill(start, stop):
            """Moments of the cells ``start:stop``."""
            out[start:stop] = self.cell_moments(function, start, stop, degree=degree, xp=xp)

        run_cell_chunks(fill, self.mesh.num_cells, bytes_per_cell=self._volume_bytes(degree), xp=xp, chunk_cells=chunk_cells)
        return out

    def project(self, function, *, degree: int | None = None, xp=np) -> "SimplexDGField":
        """L2 projection of a function of space onto the cell polynomials, with a rule exact for ``degree`` (default ``2p + 2``)."""
        moments = self.all_cell_moments(function, degree=degree, xp=xp) / self.mesh_for(xp).jacobians[:, None]
        return SimplexDGField(self, moments @ self._inverse(self.reference.exact_mass, xp))

    def project_trace(self, function, faces=None, *, degree: int | None = None, xp=np):
        r"""L2 projection of ``function`` onto the trace space of the given faces (default all), shape ``(faces, n_t)``.

        ``function`` is a constant or a callable ``f(x, y[, z])``; ``faces`` holds face
        numbers. The coefficients solve :math:`G \hat g_F = \int_{\hat F} \mu(s)\, g(x_F(s))\,ds`
        in the global vertex order of the face; the face measure cancels. The rule
        is exact for degree ``degree`` (default ``2p + 2``).
        """
        mesh = self.mesh_for(xp)
        points, weights, basis = self._face_rule(2 * self.order + 2 if degree is None else degree, xp)
        count = mesh.num_faces if faces is None else int(faces.size)
        inverse = self._inverse(self.trace_reference.trace_mass, xp)
        if not callable(function):
            return xp.broadcast_to(float(function) * (weights @ basis) @ inverse, (count, self.n_t)).copy()
        selected = xp.arange(count) if faces is None else xp.asarray(faces)
        out = xp.empty((count, self.n_t), dtype=REAL_DTYPE)

        def fill(start, stop):
            """Project on the faces ``selected[start:stop]``."""
            values = _evaluate(function, mesh.map_face_points(points, selected[start:stop]), xp)
            out[start:stop] = ((values * weights) @ basis) @ inverse

        run_cell_chunks(fill, count, bytes_per_cell=8 * (2 * self.dim + 3) * len(points), xp=xp)
        return out

    @staticmethod
    def _inverse(matrix, xp):
        """Inverse of a small symmetric reference mass matrix, computed in ``float64`` on the host."""
        return xp.asarray(np.linalg.inv(np.asarray(matrix, dtype=np.float64)), dtype=REAL_DTYPE)


@dataclass(frozen=True, eq=False)
class SimplexDGField:
    """A piecewise polynomial: a :class:`SimplexDGSpace` and coefficients ``(n_K, n_u)`` on the host or on a GPU."""

    space: SimplexDGSpace
    coefficients: Any

    def __post_init__(self) -> None:
        """Check the shape of the coefficients."""
        expected = (self.space.mesh.num_cells, self.space.n_u)
        if tuple(self.coefficients.shape) != expected:
            raise ValueError(f"coefficients must have shape {expected}; got {tuple(self.coefficients.shape)}")

    @property
    def xp(self):
        """The array module of the coefficients: NumPy or CuPy."""
        return array_module(self.coefficients)

    def on_host(self) -> "SimplexDGField":
        """The same field with NumPy coefficients."""
        return self if self.xp is np else SimplexDGField(self.space, require_cupy().asnumpy(self.coefficients))

    def values_at(self, reference_points):
        """Values at reference points ``(n, d)`` on every cell, shape ``(n_K, n)``."""
        basis = _evaluate_basis(self.space.basis_type, self.space.order, np.asarray(reference_points, dtype=np.float64))
        return self.coefficients @ self.xp.asarray(basis, dtype=REAL_DTYPE).T

    def l2_error(self, exact=0.0, *, degree: int | None = None, chunk_cells: int | None = None) -> float:
        r"""Return :math:`\|u_h - u\|_{L^2}` over the mesh for ``exact`` a constant or a callable ``u(x, y[, z])``.

        The rule is exact for total degree ``degree``; the default ``4p + 3`` is the
        rule with ``2p + 2`` points per direction. A rule of degree ``2p`` can
        underestimate the error, because it nearly interpolates where ``u_h`` is
        most accurate.
        """
        xp, space = self.xp, self.space
        degree = 4 * space.order + 3 if degree is None else int(degree)
        mesh = space.mesh_for(xp)
        points, weights, basis = space._volume_rule(degree, xp)
        squares = xp.empty(mesh.num_cells, dtype=REAL_DTYPE)

        def fill(start, stop):
            """Squared error of the cells ``start:stop``."""
            difference = self.coefficients[start:stop] @ basis.T
            if callable(exact):
                difference -= _evaluate(exact, mesh.map_points(points, start, stop), xp)
            elif float(exact) != 0.0:
                difference -= float(exact)
            squares[start:stop] = mesh.jacobians[start:stop] * ((difference * difference) @ weights)

        run_cell_chunks(fill, mesh.num_cells, bytes_per_cell=space._volume_bytes(degree), xp=xp, chunk_cells=chunk_cells)
        return float(squares.sum()) ** 0.5


def _to_module(array, xp):
    """Return ``array`` as a ``REAL_DTYPE`` array of the module ``xp``, copied between host and GPU when needed."""
    if xp is np and array_module(array) is not np:
        array = require_cupy().asnumpy(array)
    return xp.asarray(array, dtype=REAL_DTYPE)


def _evaluate(function, points, xp):
    """Call ``function(x, y[, z])`` at points ``(cells, n, d)`` and return its values as an array ``(cells, n)``."""
    values = xp.asarray(function(*(points[..., k] for k in range(points.shape[-1]))), dtype=REAL_DTYPE)
    return xp.broadcast_to(values, points.shape[:-1])


__all__ = ["SimplexDGField", "SimplexDGSpace", "SimplexReferenceTables"]
