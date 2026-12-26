"""Advection-reaction HDG solver on simplicial meshes in two and three dimensions (NumPy or CuPy).

:func:`solve_advection_reaction_simplex` runs the vectorized path: local blocks
(:mod:`hybridge.transport.simplex`), static condensation and scalar COO or CSR assembly
(:mod:`hybridge.hdg.simplex_condensation`), a global solve with PyPardiso or AMGX, and the
reconstruction of the cell unknowns. The triangle solver with Numba and CUDA kernels is
:mod:`hybridge.solvers.advection_reaction`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Mapping

import numpy as np

from hybridge.core.simplex.space import SimplexDGField, SimplexDGSpace
from hybridge.hdg.simplex_condensation import (
    MATRIX_FORMATS,
    TraceLayout,
    TraceSystem,
    assemble_trace_system,
    expand_trace,
    reconstruct_cells,
    trace_layout,
)
from hybridge.linalg.results import LinearSolveConvergenceError
from hybridge.runtime.blas_threads import single_blas_thread
from hybridge.runtime.optional import array_module, require_cupy, require_cupy_device
from hybridge.runtime.precision import REAL_DTYPE
from hybridge.transport.simplex import SimplexAdvectionReaction

BACKENDS = ("numpy", "cupy")
SOLVERS = ("pypardiso", "direct", "amgx")


@dataclass(frozen=True, eq=False)
class SimplexSolveInfo:
    """Global solve: its ``solver``, ``relative_residual`` and ``iterations`` (AMGX only).

    The residual ``||b - S x|| / ||b||`` is recomputed from the assembled system.
    """

    solver: str
    relative_residual: float
    iterations: int | None = None


@dataclass(frozen=True, eq=False)
class SimplexAdvectionReactionResult:
    """Result of :func:`solve_advection_reaction_simplex`; its arrays are on the host or the GPU, as ``backend``.

    ``solution``: the cell polynomials (:class:`SimplexDGField`). ``trace`` ``(n_F, n_t)``: the
    trace on all faces, each in its global vertex order. ``system``: the condensed matrix and
    right-hand side (``None`` when every face is on the boundary). ``info``: the global
    solve, or ``None``. ``timings``: seconds per stage (``setup``, ``layout``, ``assembly``,
    ``solve``, ``reconstruction``).
    """

    solution: SimplexDGField
    trace: Any
    system: TraceSystem | None
    info: SimplexSolveInfo | None
    timings: dict[str, float] = field(default_factory=dict)


def _solve_on_host(system: TraceSystem, solver: str, rtol: float, threads):
    """Solve with PyPardiso (``threads`` MKL threads) or SciPy's direct solver; return host values and the solve information."""
    from hybridge.linalg.pardiso_runtime import pardiso_thread_limit
    from hybridge.linalg.system import solve_global_system

    matrix, rhs = system.csr_matrix(), system.rhs
    if array_module(rhs) is not np:
        matrix, rhs = matrix.get(), require_cupy().asnumpy(rhs)
    empty = np.empty(0, dtype=np.int64)

    def solve():
        """One direct solve of the assembled matrix."""
        return solve_global_system(empty, empty, empty, rhs, rhs.size, solver=solver, preconditioner=None,
                                   assembled_matrix=matrix, rtol=rtol)

    if solver == "pypardiso":
        with pardiso_thread_limit(threads):
            result = solve()
    else:
        result = solve()
    if result.x is None:
        raise LinearSolveConvergenceError(f"the {solver} solve returned no solution (info={result.info})")
    return result.x, matrix, rhs, None


def _solve_with_amgx(system: TraceSystem, rtol: float, maxiter, config: Mapping[str, Any] | None, verbose):
    """Solve on the GPU with AMGX on the scalar CSR matrix; return device values and the iteration count."""
    from hybridge.linalg.amgx.device_solver import PyAMGXCsrDeviceSolver
    from hybridge.linalg.gpu.sparse import scipy_csr_to_cupy

    cp = require_cupy_device()
    if system.layout.size >= np.iinfo(np.int32).max:
        raise ValueError(f"AMGX needs 32-bit indices; the matrix has {system.layout.size} stored values")
    matrix, rhs = system.csr_matrix(), system.rhs
    if array_module(rhs) is np:
        matrix, rhs = scipy_csr_to_cupy(matrix), cp.asarray(rhs)
    solver = PyAMGXCsrDeviceSolver(config=config, tolerance=rtol, maxiter=maxiter, verbose=verbose, borrow_csr=True)
    try:
        solver.setup(matrix)
        x, info = solver.solve(rhs)
    finally:
        solver.close(suppress_errors=True)
    return x, matrix, rhs, info["amgx_iterations"]


@single_blas_thread()  # OpenBLAS threads of the residual norms would keep spinning into the next assembly
def solve_advection_reaction_simplex(
        space: SimplexDGSpace,
        *,
        beta,
        reaction=0.0,
        source=0.0,
        boundary=0.0,
        stabilization=None,
        backend: str = "numpy",
        solver: str | None = None,
        matrix_format: str = "csr",
        source_degree: int | None = None,
        boundary_degree: int | None = None,
        rtol: float = 1e-12,
        maxiter: int | None = None,
        amgx_config: Mapping[str, Any] | None = None,
        pardiso_threads: int | str = 16,
        keep_local_solutions: bool = True,
        chunk_cells: int | None = None,
        layout: TraceLayout | None = None,
        verbose: bool | int = 0,
) -> SimplexAdvectionReactionResult:
    """Solve ``beta . grad u + reaction u = source`` with the trace prescribed on every boundary face.

    The boundary treatment is ``boundary_mode="eliminate"`` of the triangle solver: the
    L2 projection of ``boundary`` is the trace on all boundary faces; with the upwind
    stabilization it does not enter the solution where ``beta`` leaves the domain.

    Parameters
    ----------
    space
        :class:`SimplexDGSpace` in two or three dimensions, any degree.
    beta, reaction, stabilization
        Advection field ``(d,)`` or ``(n_K, d)``, reaction (constant or ``(n_K,)``) and
        stabilization; see :class:`~hybridge.transport.simplex.SimplexAdvectionReaction`
        and :func:`~hybridge.transport.simplex.advection_face_weights`.
    source, boundary
        Constants or callables ``f(x, y[, z])``; ``source`` may also be cell coefficients. With
        ``backend="cupy"`` callables receive CuPy arrays. ``source_degree`` and
        ``boundary_degree`` are the exact degrees of their quadrature rules (default ``2p + 2``).
    backend
        ``"numpy"`` (chunks on the host thread pool) or ``"cupy"`` (chunks on the GPU).
    solver
        ``"pypardiso"`` (default with NumPy; ``pardiso_threads`` threads), ``"direct"`` (SciPy, small systems) or
        ``"amgx"`` (default with CuPy; ``amgx_config``, ``rtol``, ``maxiter``). Any solver
        works with either backend.
    matrix_format
        ``"csr"`` (assembled directly) or ``"coo"``.
    keep_local_solutions
        Keep ``A^{-1} B`` of every cell for the reconstruction (faster) or solve the local
        systems a second time (no memory beyond one chunk).
    layout
        A :class:`TraceLayout` of the same mesh, degree, format and backend, to reuse.

    Raises :class:`LinearSolveConvergenceError` when the recomputed relative residual is not
    finite or exceeds ``10 rtol`` (AMGX) or ``1e-8`` (direct solvers).
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}; got {backend!r}")
    solver = ("pypardiso" if backend == "numpy" else "amgx") if solver is None else solver
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}; got {solver!r}")
    if matrix_format not in MATRIX_FORMATS:
        raise ValueError(f"matrix_format must be one of {MATRIX_FORMATS}; got {matrix_format!r}")
    xp = np if backend == "numpy" else require_cupy_device()
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def record(stage: str) -> None:
        """Store the seconds since the previous call under ``stage``, after the GPU has finished."""
        nonlocal clock
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        timings[stage] = now - clock
        clock = now

    mesh = space.mesh_for(xp)
    problem = SimplexAdvectionReaction(space, beta=beta, reaction=reaction, source=source, stabilization=stabilization,
                                       source_degree=source_degree, xp=xp)
    known = xp.zeros((mesh.num_faces, space.n_t), dtype=REAL_DTYPE)
    known[mesh.boundary_faces] = space.project_trace(boundary, mesh.boundary_faces, degree=boundary_degree, xp=xp)
    record("setup")
    if layout is None:
        layout = trace_layout(mesh, space.n_t, matrix_format)
    elif (layout.n_t, layout.num_block_rows) != (space.n_t, int(mesh.interior_faces.size)):
        raise ValueError("the given layout belongs to another mesh or degree")
    record("layout")
    system, solutions = assemble_trace_system(space, problem, known, layout=layout,
                                              keep_local_solutions=keep_local_solutions, chunk_cells=chunk_cells)
    record("assembly")
    info = None
    trace = known
    if layout.num_rows:
        if solver == "amgx":
            x, matrix, rhs, iterations = _solve_with_amgx(system, rtol, maxiter, amgx_config, verbose)
        else:
            x, matrix, rhs, iterations = _solve_on_host(system, solver, rtol, pardiso_threads)
        size = float((rhs @ rhs) ** 0.5)
        residual = rhs - matrix @ x
        relative = float((residual @ residual) ** 0.5) / (size if size > 0.0 else 1.0)
        info = SimplexSolveInfo(solver=solver, relative_residual=relative, iterations=iterations)
        if not relative <= (10.0 * rtol if solver == "amgx" else 1e-8):
            raise LinearSolveConvergenceError(
                f"{solver} stopped at the relative residual {relative:.3e} (iterations: {iterations}, rtol: {rtol:.1e})")
        if xp is np and array_module(x) is not np:
            x = require_cupy().asnumpy(x)
        trace = expand_trace(space, x, known)
    record("solve")
    coefficients = reconstruct_cells(space, trace, solutions=solutions, local_blocks=problem, chunk_cells=chunk_cells)
    record("reconstruction")
    return SimplexAdvectionReactionResult(solution=SimplexDGField(space, coefficients), trace=trace,
                                          system=system if layout.num_rows else None, info=info, timings=timings)


__all__ = ["SimplexAdvectionReactionResult", "SimplexSolveInfo", "solve_advection_reaction_simplex"]
