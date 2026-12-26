r"""HDG local blocks of ``beta . grad u + alpha u = f`` on simplicial meshes, with batched array operations.

**Form.** On a cell ``K`` with unit outward normal ``n``, for every ``v`` in ``P_p(K)``,

.. math::

    -(u, \beta\cdot\nabla v)_K + \langle \beta\cdot n\, \hat u + \tau (u - \hat u), v\rangle_{\partial K}
    + (\alpha u, v)_K = (f, v)_K ,

and on every interior face the sum over its two cells of
:math:`\langle \beta\cdot n\, \hat u + \tau (u - \hat u), \mu\rangle_F` vanishes. This is the form of the
triangle solver (:mod:`hybridge.solvers.advection_reaction`), with
:math:`\gamma = \tau - \beta\cdot n` the weight of the trace.

**Blocks.** The advection field and the reaction are constant on each cell, so ``tau`` and
``gamma`` are constant on each face. With ``J = |det A_K|``, ``b = A_K^{-1} beta``,
``r_f = |F_f| / |F^|`` and the reference integrals of
:class:`~hybridge.core.simplex.space.SimplexReferenceTables`,

.. math::

    A &= \alpha J M - J \sum_k b_k (D^k)^T + \sum_f \tau_f r_f E^f, \\
    B^T[f] &= \gamma_f r_f P_f, \qquad C[f] = \tau_f r_f P_f, \qquad D[f] = \gamma_f r_f G,

where ``P_f`` is the trace-element table of face ``f`` in its orientation. The first line
is one matrix product: a ``(cells, 2 d + 2)`` array of weights times a
``(2 d + 2, n_u^2)`` array of reference matrices. ``B`` and ``C`` differ only by a factor per face,
so the table is gathered once.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hybridge.core.simplex.space import SimplexDGSpace, SimplexReferenceTables
from hybridge.hdg.simplex_condensation import LocalBlocks
from hybridge.hdg.stabilization import upwind_factor
from hybridge.runtime.optional import array_module, require_cupy
from hybridge.runtime.precision import REAL_DTYPE

# |beta.n| below this many rounding units of |beta| is rounding of zero: the face is parallel to beta.
_PARALLEL_ROUNDING_UNITS = 64


def stacked_volume_operators(tables: SimplexReferenceTables):
    """Return the reference matrices ``M``, ``(D^k)^T`` and ``E^f`` as the rows of one array ``(2 d + 2, n_u^2)``."""
    xp = array_module(tables.mass)
    matrices = xp.concatenate((tables.mass[None], tables.derivative.transpose(0, 2, 1), tables.face_mass))
    return matrices.reshape(matrices.shape[0], -1)


def advection_reaction_blocks(operators, trace_element, trace_mass, *, inverse_matrices, jacobians, face_ratios,
                              orientations, beta, reaction, tau, gamma, gauge, moments) -> LocalBlocks:
    """Local blocks of ``c`` cells from plain arrays, NumPy or CuPy.

    Reference data: ``operators`` ``(2 d + 2, n_u^2)`` of :func:`stacked_volume_operators`,
    ``trace_element`` ``(d! (d + 1), n_t, n_u)`` and ``trace_mass`` ``(n_t, n_t)``. Per cell:
    ``inverse_matrices`` ``(c, d, d)``, ``jacobians`` ``(c,)``, ``face_ratios`` and
    ``orientations`` ``(c, d + 1)``, ``beta`` ``(c, d)``, ``reaction`` ``(c,)``, ``tau``,
    ``gamma`` and ``gauge`` ``(c, d + 1)``, and the source moments ``moments`` ``(c, n_u)``.
    ``gauge`` is added to ``gamma`` in ``D`` only (:func:`inactive_face_gauge`).
    """
    xp = array_module(beta)
    count, faces = face_ratios.shape
    n_t, n_u = trace_element.shape[1:]
    velocity = xp.matmul(inverse_matrices, beta[:, :, None])[:, :, 0]
    weights = xp.concatenate(((reaction * jacobians)[:, None], -jacobians[:, None] * velocity, tau * face_ratios), axis=1)
    a = (weights @ operators).reshape(count, n_u, n_u)
    table = trace_element[orientations * faces + xp.arange(faces)]  # (c, d+1, n_t, n_u)
    b_t = ((gamma * face_ratios)[:, :, None, None] * table).reshape(count, faces * n_t, n_u)
    c = ((tau * face_ratios)[:, :, None, None] * table).reshape(count, faces * n_t, n_u)
    d = ((gamma + gauge) * face_ratios)[:, :, None, None] * trace_mass
    return LocalBlocks(a=a, b_t=b_t, c=c, d=d, f=moments)


def advection_face_weights(beta, normals, stabilization=None):
    """Return ``(tau, gamma)`` ``(n_K, d + 1)`` for an advection field ``beta`` ``(n_K, d)`` constant on each cell.

    ``stabilization``: ``None`` or ``"upwind"`` (``tau = |beta.n|``), ``ScaledUpwind(k)``
    (``k |beta.n|``), ``"lax-friedrichs"`` (``2 |beta.n|``), or an absolute ``tau`` as a scalar
    or an array that broadcasts to ``(n_K, d + 1)``. ``"conflict-averaged-upwind"`` equals
    upwind when ``beta.n`` is single-valued. ``gamma = tau - beta.n``. A value of
    ``beta.n`` at rounding level relative to ``|beta|`` is set to zero, so that a face
    parallel to ``beta`` is recognized as such from both sides.
    """
    xp = array_module(beta)
    normal_flux = xp.matmul(normals, beta[:, :, None])[:, :, 0]
    limit = _PARALLEL_ROUNDING_UNITS * np.finfo(REAL_DTYPE).eps * xp.sqrt((beta * beta).sum(axis=1))
    normal_flux = xp.where(xp.abs(normal_flux) <= limit[:, None], 0.0, normal_flux)
    factor = upwind_factor(stabilization)
    if factor is not None:
        tau = factor * xp.abs(normal_flux)
    elif isinstance(stabilization, str) or callable(stabilization):
        raise ValueError(f"unsupported advection stabilization on simplices: {stabilization!r}")
    else:
        tau = xp.broadcast_to(xp.asarray(stabilization, dtype=REAL_DTYPE), normal_flux.shape).copy()
    return tau, tau - normal_flux


def inactive_face_gauge(tau, gamma, face_cells, face_sides):
    """Weights ``(n_K, d + 1)`` that make the trace equation of an inactive interior face solvable.

    When ``tau`` and ``gamma`` vanish on both sides of a face (``beta`` is parallel to it),
    its trace appears in no equation and its row of the condensed matrix is zero. The
    first cell of such a face gets the weight ``max tau`` (1 if every ``tau`` is zero),
    which sets that trace to zero and changes nothing else; every other weight is zero.

    Raises ``ValueError`` when ``gamma`` vanishes on both sides of a face but ``tau`` does
    not: ``beta`` then leaves both cells through the face, the trace is undetermined and
    the matrix would be singular.
    """
    xp = array_module(tau)
    interior = xp.flatnonzero(face_cells[:, 1] >= 0)
    first = face_cells[interior, 0], face_sides[interior, 0]
    second = face_cells[interior, 1], face_sides[interior, 1]
    no_trace = (gamma[first] == 0) & (gamma[second] == 0)
    inactive = no_trace & (tau[first] == 0) & (tau[second] == 0)
    conflicts = int((no_trace & ~inactive).sum())
    if conflicts:
        raise ValueError(
            f"the advection field leaves both cells through {conflicts} interior face(s), where the upwind trace is "
            "undetermined; use a field with a continuous normal component or a larger stabilization such as "
            "'lax-friedrichs' (conflict averaging is not available on simplices yet)"
        )
    largest = float(tau.max())
    gauge = xp.zeros_like(tau)
    gauge[first] = xp.where(inactive, largest if largest > 0.0 else 1.0, 0.0)
    return gauge


def _cellwise(value, shape: tuple[int, ...], name: str, xp):
    """Return a constant or an array of cell values as a ``REAL_DTYPE`` array of ``shape`` in the module ``xp``."""
    entries = value if isinstance(value, (tuple, list)) else (value,)
    if any(callable(entry) or hasattr(entry, "coefficients") or hasattr(entry, "components") for entry in entries):
        raise TypeError(f"{name} must be constant on each cell: a constant or an array of shape {shape}; "
                        "variable coefficients are not available on simplices yet")
    if xp is np and array_module(value) is not np:
        value = require_cupy().asnumpy(value)
    array = xp.asarray(value, dtype=REAL_DTYPE)
    if array.shape not in (shape, shape[1:]):
        raise ValueError(f"{name} must have shape {shape[1:]} or {shape}; got {tuple(array.shape)}")
    return xp.ascontiguousarray(xp.broadcast_to(array, shape))


class SimplexAdvectionReaction:
    """Advection-reaction problem on a :class:`SimplexDGSpace` with coefficients constant on each cell.

    Calling the object with ``(start, stop)`` returns the :class:`LocalBlocks` of these
    cells, as :func:`hybridge.hdg.simplex_condensation.assemble_trace_system` expects.

    ``beta`` has shape ``(d,)`` or ``(n_K, d)``; ``reaction`` is a constant or has shape
    ``(n_K,)``; ``source`` is a constant, a callable ``f(x, y[, z])`` or cell coefficients
    ``(n_K, n_u)``, integrated with a rule exact for ``source_degree`` (default ``2p + 2``);
    ``stabilization`` is described in :func:`advection_face_weights`. ``xp`` (NumPy or
    CuPy) selects where the blocks are computed.
    """

    def __init__(self, space: SimplexDGSpace, *, beta, reaction=0.0, source=0.0, stabilization=None,
                 source_degree: int | None = None, xp=np):
        """Move the coefficients to ``xp`` and compute the face weights of all cells."""
        mesh = space.mesh_for(xp)
        self.space, self.xp, self.mesh = space, xp, mesh
        self.beta = _cellwise(beta, (mesh.num_cells, space.dim), "beta", xp)
        self.reaction = _cellwise(reaction, (mesh.num_cells,), "reaction", xp)
        self.source: Any = source
        self.source_degree = 2 * space.order + 2 if source_degree is None else int(source_degree)
        self.tau, self.gamma = advection_face_weights(self.beta, mesh.normals, stabilization)
        self.gauge = inactive_face_gauge(self.tau, self.gamma, mesh.face_cells, mesh.face_sides)
        # Tabulated here because the calls below run on several threads.
        self.tables = space.tables(xp)
        self.operators = stacked_volume_operators(self.tables)
        space.cell_moments(source, 0, 1, degree=self.source_degree, xp=xp)

    def __call__(self, start: int, stop: int) -> LocalBlocks:
        """Local blocks of the cells ``start:stop``."""
        mesh, cells = self.mesh, slice(start, stop)
        return advection_reaction_blocks(
            self.operators, self.tables.trace_element, self.tables.trace_mass,
            inverse_matrices=mesh.inverse_matrices[cells], jacobians=mesh.jacobians[cells],
            face_ratios=mesh.face_ratios[cells], orientations=mesh.orientations[cells], beta=self.beta[cells],
            reaction=self.reaction[cells], tau=self.tau[cells], gamma=self.gamma[cells], gauge=self.gauge[cells],
            moments=self.space.cell_moments(self.source, start, stop, degree=self.source_degree, xp=self.xp),
        )


__all__ = [
    "SimplexAdvectionReaction",
    "advection_face_weights",
    "advection_reaction_blocks",
    "inactive_face_gauge",
    "stacked_volume_operators",
]
