"""Compact HDG solver for linear advection-reaction problems.

This module is the :mod:`hybridge` rewrite of the legacy
``adv_rea_vec_msh4.py`` solver.  The numerical structure is the same HDG
trace formulation, but the public API works with :class:`DGSpace`,
:class:`DGField`, and :class:`VectorDGField` objects instead of raw mesh and
quadrature tuples.
"""

from __future__ import annotations

from hybridge.core.mesh import require_affine

from hybridge.runtime.precision import REAL_DTYPE

import time
import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import numpy as np

from hybridge.hdg import condensation as hdg_assembly
from hybridge.solvers.capabilities import (
    normalize_assembly_backend,
    normalize_trace_basis,
    validate_advection_backend_configuration,
)
from hybridge.hdg.cuda.launch import RawCudaBlockSize, resolve_raw_cuda_block_size
from hybridge.transport.tsle_bsr import RawAdvectionTsleWorkspace
from hybridge.transport.raw_cuda import RawAdvectionFactorWorkspace
import hybridge.hdg.coefficients as hdg_coefficients
import hybridge.hdg.stabilization as hdg_stabilization
from hybridge.linalg.reduction import (
    KnownDofReduction,
    eliminate_known_dofs,
    expand_known_dofs,
)
from hybridge.linalg.results import SolveResult, diagonal_scale_system
from hybridge.linalg.system import assemble_global_matrix, solve_global_system
from hybridge.linalg.ordering import (
    GraphOrderingResult,
    SparsePatternPlotResult,
    save_upwind_reordered_matrix_patterns,
    upwind_scc_trace_ordering,
)
from hybridge.core.element_coefficients import ElementCoefficient
from hybridge.core.quadrature_coefficients import QuadratureVectorField, QuadratureScalar
from hybridge.core.space import DGField, DGSpace, VectorDGField
from hybridge.hdg.coefficients import (
    _is_callable_beta,
    _prepare_beta_data,
)
from hybridge.runtime.logging import (
    _detailed_logging,
    _timed_call,
    _verbosity_level,
)
from hybridge.hdg.coefficients import _require_same_space_dg_field_for_backend
from hybridge.solvers.advection_stages import TransportAssemblyInputs, reuse_cached_transport_operator


ReturnKey = Literal[
    "trace",
    "trace_coeffs",
    "matrix_rows",
    "matrix_cols",
    "matrix_data",
    "local_solver",
    "element_boundary_mats",
    "ordering_result",
    "global_solve_result",
    "timings",
    "result",
]
AssemblyBackend = Literal["numpy", "numba", "cupy", "raw-cuda", "auto"]


_UNSET = object()


@dataclass(frozen=True)
class AdvectionReactionTimings:
    """Wall-clock timings for the main HDG solve phases."""

    preparation: float
    assembly: float
    solve: float
    reconstruction: float
    total: float
    boundary_elimination: float = 0.0
    trace_ordering: float = 0.0
    details: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AdvectionReactionResult:
    """Container returned by :func:`solve_advection_reaction_hdg`.

    ``field`` is the solution as a :class:`DGField`; for device-resident
    solves it is backed by ``field_device`` and downloads only when host
    coefficients are read. It is None only for assembly-only results.
    """

    field: DGField | None
    trace: np.ndarray | None
    timings: AdvectionReactionTimings
    field_device: Any = None
    trace_device: Any = None
    trace_reduced_device: Any = None
    local_response_device: Any = None
    matrix_rows: np.ndarray | None = None
    matrix_cols: np.ndarray | None = None
    matrix_data: np.ndarray | None = None
    rhs: np.ndarray | None = None
    solve_matrix_rows: np.ndarray | None = None
    solve_matrix_cols: np.ndarray | None = None
    solve_matrix_data: np.ndarray | None = None
    solve_rhs: np.ndarray | None = None
    boundary_trace: np.ndarray | None = None
    reduction: KnownDofReduction | None = None
    local_solver: np.ndarray | None = None
    element_boundary_mats: np.ndarray | None = None
    boundary_mode: Literal["penalty", "eliminate", "zero-flux"] = "penalty"
    trace_ordering: Literal["none", "upwind-scc"] = "none"
    assembly_backend: AssemblyBackend = "numpy"
    ordering_result: GraphOrderingResult | None = None
    global_solve_result: SolveResult | None = None
    matrix_pattern_plots: SparsePatternPlotResult | None = None


@dataclass(frozen=True)
class AdvectionReactionHDGOptions:
    """Configuration for :class:`AdvectionReactionHDGSolver`.

    The options mirror the keyword arguments accepted by
    :func:`solve_advection_reaction_hdg`, excluding the problem data and
    ``return_``.  Keeping the configuration in a dataclass gives repeated-solve
    workflows a stable object that can be copied with small overrides instead
    of rebuilding long keyword dictionaries by hand.
    """

    solver: str | None = "BICGSTAB"
    preconditioner: Any = "ilu"
    solver_rtol: float = 1e-13
    solver_atol: float = 0.0
    maxiter: int | None = None
    restart: int | None = None
    petsc_preset: str = "gmres_ilu"
    petsc_levels: int | None = None
    petsc_options: dict | None = None
    petsc_divtol: float = 1e4
    petsc_monitor: bool = False
    cupyx_solver: str = "bicgstab"
    amgx_config: dict | None = None
    amgx_retry_attempts: tuple[dict[str, Any], ...] | None = None
    ilu_drop_tol: float | None = None
    ilu_fill_factor: float | None = None
    ilu_failure: Literal["raise", "none"] = "raise"
    scale_system: bool | None = None
    boundary_penalty: float = 1e20
    boundary_mode: Literal["penalty", "eliminate", "zero-flux"] = "penalty"
    trace_ordering: Literal["none", "upwind-scc"] = "none"
    trace_ordering_flux_tolerance: float = 0.0
    upwind_diagonal_regularization: float = 0.0
    ilu_permc_spec: str | None = None
    matrix_pattern_dir: str | None = None
    matrix_pattern_prefix: str = "advection_reaction_trace_matrix"
    matrix_pattern_max_points: int = 2_000_000
    matrix_pattern_dpi: int = 250
    matrix_pattern_only: bool = False
    assembly_backend: AssemblyBackend = "numpy"
    trace_basis: Literal["legacy-lagrange", "legendre-modal", "bernstein"] = "legacy-lagrange"
    raw_local_assembly: Literal["precomputed", "fused", "split3", "tensor", "auto"] = "precomputed"
    raw_lu_mode: Literal["safe", "coop"] | None = None  # None: coop for fused/split3
    raw_block_size: RawCudaBlockSize = "auto"
    raw_matrix_format: Literal["auto", "coo", "csr", "bsr"] = "auto"
    materialize_host_system: bool = False
    materialize_host_solution: bool | None = None
    advection_stabilization: Any = None
    cache_local_solvers: bool = False
    cache_operator: bool = False  # Retain the operator across explicit set_source updates.
    initial_guess: Any = None
    verbose: bool | int = True

    def with_overrides(self, **overrides) -> "AdvectionReactionHDGOptions":
        """Return a copy with selected option values replaced.

        Unknown option names raise ``TypeError`` so misspelled solver settings
        fail early instead of being silently ignored in a repeated-solve loop.
        """
        if not overrides:
            return self
        valid = {field.name for field in fields(type(self))}
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise TypeError(f"unknown advection-reaction solver option(s): {', '.join(unknown)}")
        return replace(self, **overrides)

    def as_solve_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for :func:`solve_advection_reaction_hdg`."""
        return {field.name: getattr(self, field.name) for field in fields(type(self))}


def _require_beta_field_for_backend(beta, space: DGSpace, *, backend: str) -> VectorDGField | QuadratureVectorField:
    """Return a two-component VectorDGField or QuadratureVectorField, or raise a backend-specific error.

    The advection field's components must share one DG space on the solution mesh; that
    space may differ from ``space`` in degree and basis family (the kernels
    contract its coefficients with cross-space reference tables, see
    :mod:`hybridge.transport.advection_field`). A :class:`QuadratureVectorField` gives the advection field
    at the quadrature points of ``space`` and its trace space.
    """
    if isinstance(beta, QuadratureVectorField):
        beta.check(space)
        return beta
    if isinstance(beta, VectorDGField):
        from hybridge.transport.advection_field import advection_field_space
        advection_field_space(beta, space)
        return beta
    if _is_callable_beta(beta):
        raise TypeError(
            f"assembly_backend='{backend}' requires beta to be a VectorDGField; "
            "project callables first with VectorDGField((beta_x, beta_y), space)."
        )
    raise TypeError(
        f"assembly_backend='{backend}' requires beta to be a VectorDGField; "
        "wrap coefficient data with (space * space).field(...)."
    )


def _quadrature_transport_inputs(source, beta, reaction, space: DGSpace, trace_space, *, device: bool):
    """Convert element-local coefficients to quadrature-point coefficients; flag any quadrature input.

    An :class:`ElementCoefficient` advection field becomes a (per-side) :class:`QuadratureVectorField`, a scalar one a
    :class:`QuadratureScalar` (device arrays for raw-CUDA). Returns ``(source, beta, reaction, flag)``.
    """
    if isinstance(beta, ElementCoefficient):
        beta = QuadratureVectorField.from_element_coefficient(beta, space, trace_space=trace_space, device=device)
    if isinstance(reaction, ElementCoefficient):
        reaction = QuadratureScalar.from_element_coefficient(reaction, space, device=device)
    if isinstance(source, ElementCoefficient):
        source = QuadratureScalar.from_element_coefficient(source, space, device=device)
    # Raw CUDA reduces a quadrature source to its moments before any kernel runs, so only the host
    # backends and pointwise advection or reaction are restricted to the quadrature-capable kernels.
    flag = (isinstance(beta, QuadratureVectorField) or isinstance(reaction, QuadratureScalar)
            or (isinstance(source, QuadratureScalar) and not device))
    return source, beta, reaction, flag


def _quadrature_source_field(source, space: DGSpace, *, device: bool):
    """Return a quadrature source as the DG field with the same moments (host or device); others unchanged."""
    if not isinstance(source, QuadratureScalar):
        return source
    source.check(space)
    return (source.to_device() if device else source.to_host()).project(name="source_h")


def _tensor_inputs(space: DGSpace, source, beta, reaction) -> bool:
    """Return whether tensor TSLE accepts these inputs: DG coefficients, advection field in the solution basis."""
    if any(isinstance(value, (QuadratureScalar, QuadratureVectorField, ElementCoefficient))
           for value in (source, beta, reaction)):
        return False
    if not isinstance(beta, VectorDGField):
        return False
    field_space = beta.components[0].space
    return field_space is space or field_space.is_compatible(space)


def _resolve_local_assembly(space: DGSpace, trace_basis: str, raw_local_assembly: str, *, bsr_output: bool,
                            raw_lu_mode, cache_operator: bool = False, workspace=None,
                            tensor_inputs: bool = False) -> str:
    """Defer eligible automatic choices until actual device inputs are available."""
    if raw_local_assembly != "auto":
        return raw_local_assembly
    if not bsr_output or raw_lu_mode == "safe" or cache_operator:
        return "fused"
    return "auto"


def _with_implied_options(options: AdvectionReactionHDGOptions, explicit) -> AdvectionReactionHDGOptions:
    """Zero-flux raw-CUDA assembly runs only in the fused or split3 kernels; imply auto.

    ``"auto"`` calibrates equivalent pipelines when BSR output allows. An explicitly passed ``raw_local_assembly`` is kept and
    still validated.
    """
    if ("raw_local_assembly" not in explicit and options.boundary_mode == "zero-flux"
            and normalize_assembly_backend(options.assembly_backend) == "raw-cuda"):
        return options.with_overrides(raw_local_assembly="auto")
    return options


class AdvectionReactionHDGSolver:
    r"""Stateful HDG solver/cache for linear advection-reaction problems.

    This class is the reusable counterpart to
    :func:`solve_advection_reaction_hdg`.  It keeps the mesh/space, solver
    options, problem data, and the most recent assembled/solved artifacts on one
    object so driver code can run repeated solves without manually threading a
    large collection of arrays through the application.

    The first implementation is deliberately conservative about reuse: changing
    the mesh, space, or any PDE coefficient clears assembled matrices,
    reductions, orderings, preconditioners, and solution fields.  The class
    still exposes those cached artifacts after each solve, which gives adaptive
    and continuation workflows a stable place to inspect or reuse data at a
    higher level.  More fine-grained reuse, for example preserving a matrix when
    only the source changes, can be added behind this API without changing user
    code.

    Parameters
    ----------
    space
        Scalar DG solution space.
    source, beta, reaction, boundary_condition
        Optional initial problem data.  Either provide all four here or call
        :meth:`set_problem` before :meth:`solve`.
    options
        Optional :class:`AdvectionReactionHDGOptions` instance.  Keyword
        arguments matching option names may also be supplied and are applied as
        overrides.

    Examples
    --------
    One-shot use with explicit setup::

        solver = AdvectionReactionHDGSolver(
            space,
            assembly_backend="numba",
            boundary_mode="eliminate",
            trace_ordering="upwind-scc",
        )
        solver.set_problem(source_h, beta_h, reaction_h, exact)
        result = solver.solve()

    Repeated source updates::

        solver.set_source(next_source_h)
        next_result = solver.solve()

    Mesh adaptivity::

        solver.set_space(new_space)
        solver.set_problem(new_source_h, new_beta_h, new_reaction_h, boundary)
        result = solver.solve()

    Notes
    -----
    ``set_discrete_problem`` is an alias for ``set_problem`` intended for code
    that already projects coefficients into DG fields before solving.  It keeps
    performance-oriented drivers explicit without adding a separate coefficient
    ownership model.

    Without an ``options`` object, raw-CUDA assembly with
    ``boundary_mode="zero-flux"`` implies ``raw_local_assembly="auto"`` unless
    another kernel is passed. Eligible face-BSR pipelines are calibrated once
    for each device/workload and cached. Solves warm-start from the previous
    trace when no ``initial_guess`` is given.
    """

    def __init__(
            self,
            space: DGSpace,
            *,
            source: Any = _UNSET,
            beta: Any = _UNSET,
            reaction: Any = _UNSET,
            boundary_condition: Callable | object = _UNSET,
            options: AdvectionReactionHDGOptions | None = None,
            **option_overrides,
    ) -> None:
        """Initialize a reusable advection-reaction solver for one DG space."""
        self.space = space
        self.options = (options or AdvectionReactionHDGOptions()).with_overrides(**option_overrides)
        if options is None:
            self.options = _with_implied_options(self.options, option_overrides.keys())

        self.source = None
        self.beta = None
        self.reaction = None
        self.boundary_condition = None
        self._problem_is_set = False
        self._raw_cuda_response_workspace = None
        self._raw_cuda_factor_workspace = RawAdvectionFactorWorkspace()
        self._operator_cache = {}
        self._raw_cuda_tsle_workspace = RawAdvectionTsleWorkspace()
        self._raw_cuda_amgx_retry_solver_cache: dict[Any, Any] = {}

        self.clear_cache()

        provided = (
            source is not _UNSET,
            beta is not _UNSET,
            reaction is not _UNSET,
            boundary_condition is not _UNSET,
        )
        if any(provided):
            boundary_optional = self.options.boundary_mode == "zero-flux"
            if not all(provided[:3]) or (not provided[3] and not boundary_optional):
                raise ValueError(
                    "source, beta, reaction, and boundary_condition must be provided together "
                    "unless boundary_mode='zero-flux'"
                )
            self.set_problem(
                source,
                beta,
                reaction,
                None if boundary_condition is _UNSET else boundary_condition,
            )

    @property
    def mesh(self):
        """Mesh owned by the current DG space."""
        return self.space.mesh

    @property
    def degree(self) -> int:
        """Polynomial degree of the current solution space."""
        return self.space.order

    @property
    def edg_dof(self) -> int:
        """Number of trace degrees of freedom per mesh edge."""
        return self.space.quad_data.edg_dof

    def with_options(self, **overrides) -> "AdvectionReactionHDGSolver":
        """Update solver options in place and clear stale solve artifacts.

        This is intended for repeated experiments where the discretized problem
        is unchanged but solver controls such as tolerances, boundary mode, or
        backend are changed.  The method conservatively clears all assembled
        data because several options affect matrix layout and boundary
        treatment.
        """
        self.options = self.options.with_overrides(**overrides)
        self._raw_cuda_last_trace_reduced = None
        self.clear_cache()
        return self

    def set_space(self, space: DGSpace, *, keep_problem: bool = True) -> "AdvectionReactionHDGSolver":
        """Replace the DG space and invalidate all computed artifacts.

        Parameters
        ----------
        space
            New scalar solution space, typically built on an adapted mesh.
        keep_problem
            If ``True`` the stored problem inputs are kept.  This is convenient
            when they are callables or externally refreshed DG fields.  If the
            stored inputs are DG fields tied to the old space, call
            :meth:`set_problem` or :meth:`set_discrete_problem` before solving.
            If ``False``, problem inputs are also cleared.
        """
        self.space = space
        self._raw_cuda_last_trace_reduced = None
        self._raw_cuda_response_workspace = None
        self._raw_cuda_tsle_workspace.clear()
        if not keep_problem:
            self.clear_problem()
        self.clear_cache()
        return self

    def set_mesh(
            self,
            mesh,
            *,
            order: int | None = None,
            basis_type: str | None = None,
            name: str | None = None,
            keep_problem: bool = True,
            **space_kwargs,
    ) -> "AdvectionReactionHDGSolver":
        """Build and install a new :class:`DGSpace` from ``mesh``.

        This is a convenience for adaptive workflows.  By default it preserves
        the current polynomial degree, basis family, and space name unless
        explicit replacements are supplied.
        """
        new_space = DGSpace(
            mesh,
            self.space.order if order is None else order,
            basis_type=self.space.reference.basis_type if basis_type is None else basis_type,
            name=self.space.name if name is None else name,
            **space_kwargs,
        )
        return self.set_space(new_space, keep_problem=keep_problem)

    def clear_problem(self) -> "AdvectionReactionHDGSolver":
        """Remove stored PDE inputs and invalidate all computed data."""
        self.source = None
        self.beta = None
        self.reaction = None
        self.boundary_condition = None
        self._problem_is_set = False
        self._raw_cuda_last_trace_reduced = None
        self.clear_cache()
        return self

    def set_problem(self, source, beta, reaction, boundary_condition: Callable | float | None = None) -> "AdvectionReactionHDGSolver":
        """Set PDE data and invalidate assembled/solved artifacts.

        The inputs are the same objects accepted by
        :func:`solve_advection_reaction_hdg`.  NumPy/CuPy assembly accepts
        analytic callables and supported array-like coefficient data; Numba and
        raw-CUDA assembly require already-discretized :class:`DGField` source and
        reaction inputs plus a two-component :class:`VectorDGField` beta.  The
        class stores the objects by reference; if mutable input is changed
        externally, call one of the ``set_*`` methods or :meth:`clear_cache`
        before solving.
        """
        self.source = source
        self.beta = beta
        self.reaction = reaction
        self.boundary_condition = hdg_assembly.normalize_boundary_condition(
            boundary_condition,
            require_none=self.options.boundary_mode == "zero-flux",
        )
        self._problem_is_set = self._has_complete_problem()
        self.clear_cache(preserve_retry_preconditioners=True)
        return self

    def set_discrete_problem(
            self,
            source_h,
            beta_h: VectorDGField,
            reaction_h,
            boundary_condition: Callable | float | None = None,
    ) -> "AdvectionReactionHDGSolver":
        """Set already-discretized coefficient data.

        ``source_h`` and ``reaction_h`` should be :class:`DGField` objects in
        this solver's space; use ``space.zeros`` or ``space.constant`` for exact
        zero/constant coefficients.  ``beta_h`` should be a projected
        two-component :class:`VectorDGField`.  This method is an explicit alias
        for :meth:`set_problem`; it documents the intended use in
        high-performance loops where projection is managed outside the solver.
        """
        return self.set_problem(source_h, beta_h, reaction_h, boundary_condition)

    def set_source(self, source, *, boundary_condition=_UNSET) -> "AdvectionReactionHDGSolver":
        """Replace RHS data, retaining an operator enabled by ``cache_operator``.

        Optional prescribed boundary values may change too. Call ``set_beta``,
        ``set_reaction``, ``set_problem`` or ``clear_cache`` when coefficients
        have changed, including in-place edits to their arrays.
        """
        self._require_problem_or_partial_update()
        self.source = source
        if boundary_condition is not _UNSET:
            self.boundary_condition = hdg_assembly.normalize_boundary_condition(
                boundary_condition, require_none=self.options.boundary_mode == "zero-flux")
        self._problem_is_set = self._has_complete_problem()
        self.clear_cache(preserve_retry_preconditioners=True, preserve_operator=True)
        return self

    def set_beta(self, beta) -> "AdvectionReactionHDGSolver":
        """Replace the advection coefficient and invalidate cached artifacts."""
        self._require_problem_or_partial_update()
        self.beta = beta
        self._problem_is_set = self._has_complete_problem()
        self.clear_cache(preserve_retry_preconditioners=True)
        return self

    def set_reaction(self, reaction) -> "AdvectionReactionHDGSolver":
        """Replace the reaction coefficient and invalidate cached artifacts."""
        self._require_problem_or_partial_update()
        self.reaction = reaction
        self._problem_is_set = self._has_complete_problem()
        self.clear_cache(preserve_retry_preconditioners=True)
        return self

    def set_boundary_condition(self, boundary_condition: Callable | float | None) -> "AdvectionReactionHDGSolver":
        """Replace the Dirichlet trace data and invalidate cached artifacts."""
        self._require_problem_or_partial_update()
        self.boundary_condition = hdg_assembly.normalize_boundary_condition(
            boundary_condition,
            require_none=self.options.boundary_mode == "zero-flux",
        )
        self._problem_is_set = self._has_complete_problem()
        self.clear_cache(preserve_retry_preconditioners=True)
        return self

    def _close_raw_cuda_amgx_retry_solvers(self) -> None:
        """Release stateful AMGX fallback solvers owned by this instance."""
        solvers = getattr(self, "_raw_cuda_amgx_retry_solver_cache", {})
        for solver in set(solvers.values()):
            solver.close(suppress_errors=True)
        solvers.clear()

    def close(self) -> None:
        """Release persistent device solver state owned by this instance."""
        self._close_raw_cuda_amgx_retry_solvers()
        self._raw_cuda_tsle_workspace.clear()
        self._raw_cuda_factor_workspace = RawAdvectionFactorWorkspace()
        self._raw_cuda_response_workspace = None
        self.clear_cache()

    def __enter__(self):
        """Return the solver; :meth:`close` runs when the ``with`` block exits."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release device state without suppressing a caller exception."""
        self.close()
        return False

    def __del__(self):
        """Best-effort release of persistent AMGX retry state."""
        try:
            self._close_raw_cuda_amgx_retry_solvers()
        except Exception:
            pass

    def clear_cache(
            self, *, preserve_retry_preconditioners: bool = False, preserve_operator: bool = False,
    ) -> "AdvectionReactionHDGSolver":
        """Clear assembled matrices, factorization/preconditioner, and solution.

        Problem inputs and solver options are preserved.  This method is useful
        when external mutable arrays/callables have changed but the Python object
        identities stored on the solver are the same.
        """
        if not preserve_operator:
            self._operator_cache.clear()
        if not hasattr(self, "_raw_cuda_last_trace_reduced"):
            self._raw_cuda_last_trace_reduced = None
        if not preserve_retry_preconditioners:
            self._close_raw_cuda_amgx_retry_solvers()
        self._tangent_boundary_bsr_assembly = None
        self.result: AdvectionReactionResult | None = None
        self.field: DGField | None = None
        self.trace: np.ndarray | None = None

        self.rows: np.ndarray | None = None
        self.cols: np.ndarray | None = None
        self.data: np.ndarray | None = None
        self.rhs: np.ndarray | None = None
        self.solve_rows: np.ndarray | None = None
        self.solve_cols: np.ndarray | None = None
        self.solve_data: np.ndarray | None = None
        self.solve_rhs: np.ndarray | None = None
        self.boundary_trace: np.ndarray | None = None
        self.reduction: KnownDofReduction | None = None

        self.local_solver: np.ndarray | None = None
        self.element_boundary_mats: np.ndarray | None = None
        self.ordering_result: GraphOrderingResult | None = None
        self.matrix_pattern_plots: SparsePatternPlotResult | None = None

        self.global_solve_result: SolveResult | None = None
        self.preconditioner = None
        self.timings: AdvectionReactionTimings | None = None
        return self

    def clear_factorization(self) -> "AdvectionReactionHDGSolver":
        """Drop the cached preconditioner/factorization from the last solve."""
        self._operator_cache.pop("preconditioner", None)
        for key in list(self._raw_cuda_amgx_retry_solver_cache):
            if isinstance(key, tuple) and key[0] == "fixed-operator":
                self._raw_cuda_amgx_retry_solver_cache.pop(key).close(suppress_errors=True)
        self.preconditioner = None
        if self.global_solve_result is not None:
            self.global_solve_result.preconditioner = None
        return self

    def clear_solution(self) -> "AdvectionReactionHDGSolver":
        """Drop only the latest trace, field, and solve diagnostics."""
        self.field = None
        self.trace = None
        self.global_solve_result = None
        self.preconditioner = None
        self.timings = None
        self.result = None
        return self

    def assemble_trace_system(self, **option_overrides) -> AdvectionReactionResult:
        """Assemble/order the trace system and return before the global solve.

        This calls :meth:`solve` with ``matrix_pattern_only=True`` and stores the
        assembled matrix data on the solver object.  It is useful for diagnostic
        runs and for workflows that want to inspect the trace sparsity before
        choosing a linear solver.
        """
        previous_options = self.options
        try:
            return self.solve(matrix_pattern_only=True, **option_overrides)
        finally:
            self.options = previous_options

    def assemble_tangent_boundary_raw_cuda_bsr(self, *, cache_local_response: bool = False):
        """Assemble the zero-normal-flux transport trace operator as face BSR.

        This class-level assembler is the no-solve counterpart of the fused
        raw-CUDA device path. It is intended for tangent guiding-center
        velocities, for which boundary trace unknowns are excluded and the
        numerical normal flux is set to zero on boundary faces.
        """
        self._require_problem()
        options = self.options
        if normalize_assembly_backend(options.assembly_backend) != "raw-cuda":
            raise ValueError(
                "tangent-boundary BSR assembly requires assembly_backend='raw-cuda'"
            )
        if options.boundary_mode != "zero-flux":
            raise ValueError(
                "tangent-boundary BSR assembly requires boundary_mode='zero-flux'"
            )
        require_affine(self.space.mesh, "tangent-boundary BSR assembly")
        local_assembly = _resolve_local_assembly(
            self.space, normalize_trace_basis(options.trace_basis), options.raw_local_assembly,
            bsr_output=True, raw_lu_mode=options.raw_lu_mode, workspace=self._raw_cuda_tsle_workspace,
            tensor_inputs=_tensor_inputs(self.space, self.source, self.beta, self.reaction),
        )
        if local_assembly not in {"fused", "split3", "tensor", "auto"}:
            raise ValueError(
                "tangent-boundary BSR assembly requires raw_local_assembly='fused', 'split3', 'tensor', or 'auto'"
            )
        from hybridge.core.device import as_cupy_trace_space
        from hybridge.transport.cuda import assemble_reduced_system_cuda
        from hybridge.core.device import as_cupy_space, as_cupy_vector_coefficients

        cspace = as_cupy_space(self.space)
        trace_space = self.space.trace_space(
            normalize_trace_basis(options.trace_basis)
        )
        trace_ref = as_cupy_trace_space(trace_space, device=cspace.device_id)
        beta = _require_beta_field_for_backend(
            self.beta, self.space, backend="raw-cuda"
        )
        beta_coeffs = as_cupy_vector_coefficients(beta, cspace)
        block_size = (
            options.raw_block_size
            if local_assembly in {"split3", "tensor", "auto"}
            else resolve_raw_cuda_block_size(
                options.raw_block_size,
                equation="advection-reaction",
                order=self.space.order,
            )
        )
        assembly = assemble_reduced_system_cuda(
            self.source,
            self.reaction,
            None,
            beta_coeffs,
            cspace,
            trace_ref,
            backend="raw-cuda",
            raw_block_size=block_size,
            raw_local_assembly=local_assembly,
            raw_lu_mode=options.raw_lu_mode,
            raw_matrix_format="bsr",
            zero_boundary_flux=True,
            raw_tsle_workspace=self._raw_cuda_tsle_workspace,
            advection_stabilization=hdg_stabilization.resolve_transport_stabilization(
                options.advection_stabilization, self.beta),
            raw_cache_local_response=cache_local_response,
            raw_response_workspace=self._raw_cuda_response_workspace,
            beta_space=beta.components[0].space,
        )
        if assembly.matrix_format != "bsr":
            raise RuntimeError("raw-CUDA tangent-boundary assembly did not return BSR")
        self._tangent_boundary_bsr_assembly = assembly
        if cache_local_response:
            self._raw_cuda_response_workspace = assembly.raw.local_response
        return assembly

    def solve(
            self,
            *,
            source: Any = _UNSET,
            beta: Any = _UNSET,
            reaction: Any = _UNSET,
            boundary_condition: Callable | object = _UNSET,
            initial_guess: Any = _UNSET,
            **option_overrides,
    ) -> AdvectionReactionResult:
        """Assemble, solve, reconstruct, cache, and return the HDG result.

        Optional problem arguments update the stored problem before the solve.
        Optional keyword arguments matching :class:`AdvectionReactionHDGOptions`
        override options for this call and become the solver's stored options.
        """
        if option_overrides:
            self.with_options(**option_overrides)

        provided = (
            source is not _UNSET,
            beta is not _UNSET,
            reaction is not _UNSET,
            boundary_condition is not _UNSET,
        )
        if any(provided):
            boundary_optional = self.options.boundary_mode == "zero-flux"
            if not all(provided[:3]) or (not provided[3] and not boundary_optional):
                raise ValueError(
                    "source, beta, reaction, and boundary_condition must be provided together "
                    "unless boundary_mode='zero-flux'"
                )
            self.set_problem(
                source,
                beta,
                reaction,
                None if boundary_condition is _UNSET else boundary_condition,
            )

        self._require_problem()
        solve_kwargs = self.options.as_solve_kwargs()
        if initial_guess is not _UNSET:
            solve_kwargs["initial_guess"] = initial_guess
        elif solve_kwargs.get("initial_guess") is None:
            solve_kwargs["initial_guess"] = self._raw_cuda_last_trace_reduced
        result = solve_advection_reaction_hdg(
            self.source,
            self.beta,
            self.reaction,
            self.boundary_condition,
            self.space,
            return_=("result",),
            _raw_response_workspace=self._raw_cuda_response_workspace,
            _raw_tsle_workspace=self._raw_cuda_tsle_workspace,
            _raw_amgx_retry_solver_cache=self._raw_cuda_amgx_retry_solver_cache,
            _operator_cache=self._operator_cache,
            _raw_factor_workspace=self._raw_cuda_factor_workspace,
            **solve_kwargs,
        )
        self._store_result(result)
        return result

    def _require_problem_or_partial_update(self) -> None:
        """Allow coefficient setters before a complete problem is available."""
        if self.source is None and self.beta is None and self.reaction is None and self.boundary_condition is None:
            return

    def _has_complete_problem(self) -> bool:
        """Return whether all PDE inputs required for a solve are available."""
        if self.source is None or self.beta is None or self.reaction is None:
            return False
        return self.boundary_condition is not None or self.options.boundary_mode == "zero-flux"

    def _require_problem(self) -> None:
        """Raise when the reusable solver does not hold a complete PDE problem."""
        self._problem_is_set = self._has_complete_problem()
        if not self._problem_is_set:
            raise RuntimeError(
                "no complete advection-reaction problem is set; call set_problem(...) "
                "or pass source, beta, reaction, and boundary_condition to solve(...); "
                "boundary_condition may be omitted only for boundary_mode='zero-flux'"
            )

    def _store_result(self, result: AdvectionReactionResult) -> None:
        """Copy result artifacts into named cache attributes."""
        self.result = result
        self.field = result.field
        self.trace = result.trace
        self.timings = result.timings

        self.rows = result.matrix_rows
        self.cols = result.matrix_cols
        self.data = result.matrix_data
        self.rhs = result.rhs
        self.solve_rows = result.solve_matrix_rows
        self.solve_cols = result.solve_matrix_cols
        self.solve_data = result.solve_matrix_data
        self.solve_rhs = result.solve_rhs
        self.boundary_trace = result.boundary_trace
        self.reduction = result.reduction

        self.local_solver = result.local_solver
        self.element_boundary_mats = result.element_boundary_mats
        self.ordering_result = result.ordering_result
        self.matrix_pattern_plots = result.matrix_pattern_plots
        self.global_solve_result = result.global_solve_result
        self.preconditioner = None if result.global_solve_result is None else result.global_solve_result.preconditioner
        trace_reduced_device = getattr(result, "trace_reduced_device", None)
        if trace_reduced_device is not None:
            self._raw_cuda_last_trace_reduced = trace_reduced_device
        local_response_device = getattr(result, "local_response_device", None)
        if local_response_device is not None:
            self._raw_cuda_response_workspace = local_response_device


def solve_advection_reaction_hdg(
        source,
        beta,
        reaction,
        boundary_condition: Callable | float | None,
        space: DGSpace,
        *,
        solver: str | None = "BICGSTAB",
        preconditioner="ilu",
        solver_rtol: float = 1e-13,
        solver_atol: float = 0.0,
        maxiter: int | None = None,
        restart: int | None = None,
        petsc_preset: str = "gmres_ilu",
        petsc_levels: int | None = None,
        petsc_options: dict | None = None,
        petsc_divtol: float = 1e4,
        petsc_monitor: bool = False,
        cupyx_solver: str = "bicgstab",
        amgx_config: dict | None = None,
        amgx_retry_attempts: tuple[dict[str, Any], ...] | None = None,
        ilu_drop_tol: float | None = None,
        ilu_fill_factor: float | None = None,
        ilu_failure: Literal["raise", "none"] = "raise",
        scale_system: bool | None = None,
        boundary_penalty: float = 1e20,
        boundary_mode: Literal["penalty", "eliminate", "zero-flux"] = "penalty",
        trace_ordering: Literal["none", "upwind-scc"] = "none",
        trace_ordering_flux_tolerance: float = 0.0,
        upwind_diagonal_regularization: float = 0.0,
        ilu_permc_spec: str | None = None,
        matrix_pattern_dir: str | None = None,
        matrix_pattern_prefix: str = "advection_reaction_trace_matrix",
        matrix_pattern_max_points: int = 2_000_000,
        matrix_pattern_dpi: int = 250,
        matrix_pattern_only: bool = False,
        assembly_backend: AssemblyBackend = "numpy",
        trace_basis: Literal["legacy-lagrange", "legendre-modal", "bernstein"] = "legacy-lagrange",
        raw_local_assembly: Literal["precomputed", "fused", "split3", "tensor", "auto"] = "precomputed",
        raw_lu_mode: Literal["safe", "coop"] | None = None,
        raw_block_size: RawCudaBlockSize = "auto",
        raw_matrix_format: Literal["auto", "coo", "csr", "bsr"] = "auto",
        materialize_host_system: bool = False,
        materialize_host_solution: bool | None = None,
        advection_stabilization=None,
        cache_local_solvers: bool = False,
        cache_operator: bool = False,
        initial_guess=None,
        verbose: bool | int = True,
        return_: Iterable[ReturnKey] = ("result",),
        _raw_response_workspace=None,
        _raw_tsle_workspace=None,
        _raw_amgx_retry_solver_cache=None,
        _operator_cache=None,
        _raw_factor_workspace=None,
):
    r"""Solve :math:`\beta\cdot\nabla u + r u = f` with an HDG trace system.

    Parameters
    ----------
    source
        Source coefficient.  NumPy/CuPy assembly accepts analytic callables,
        :class:`DGField`, source moment arrays, or source values on ``space``
        volume quadrature points.  Numba/raw-CUDA assembly requires a same-space
        :class:`DGField`; use ``space.project_callable``, ``space.zeros``, or
        ``space.constant`` before calling those backends. A
        :class:`~hybridge.core.quadrature_coefficients.QuadratureScalar` source
        (values at the volume quadrature points) is accepted by NumPy, Numba and
        raw-CUDA: it enters the load vector through its moments, so it is
        replaced by the DG field with the same moments.
    beta
        Advection coefficient.  NumPy/CuPy assembly accepts a tuple of two
        callables, a two-component :class:`VectorDGField`, a tuple of two
        :class:`DGField` objects, or compatible DG coefficient data.
        Numba/raw-CUDA assembly requires a two-component :class:`VectorDGField`
        whose components share one DG space on the same mesh; its degree and
        basis may differ from ``space`` (for example a higher-degree Poisson
        flux). The advection field is evaluated exactly at the solution quadrature
        points, without projection. NumPy, Numba and raw-CUDA (fused, split3)
        also accept a :class:`~hybridge.core.quadrature_coefficients.QuadratureVectorField`,
        the advection field given by its values at the volume and trace face quadrature
        points (for example exact values of an analytic advection), or an
        element-local :class:`~hybridge.core.element_coefficients.ElementCoefficient`.
    reaction
        Reaction coefficient.  NumPy/CuPy assembly accepts scalar constants,
        analytic callables, :class:`DGField`, DG coefficient arrays, or reaction
        values on volume quadrature points.  Numba/raw-CUDA assembly requires a
        same-space :class:`DGField`; use ``space.zeros`` or ``space.constant``
        for exact zero/constant coefficients. NumPy, Numba and raw-CUDA
        (fused, split3) also accept a
        :class:`~hybridge.core.quadrature_coefficients.QuadratureScalar`
        (values at the volume quadrature points).
    boundary_condition
        Dirichlet trace callable ``g(x, y)`` or real scalar constant. With
        ``boundary_mode="zero-flux"``, this must be ``None``; supplied boundary
        data is rejected because exterior numerical fluxes are forced to zero.
    space
        Scalar solution DG space.
    solver
        Global trace solver name.  The default is ``"BICGSTAB"`` with ILU
        preconditioning.  Use ``"direct"`` or ``None`` for sparse direct solve.
        ``"amgx"``/``"pyamgx"`` and ``"cupyx"`` select GPU global solves
        after whichever assembly backend produced the host trace system.
    cupyx_solver
        Cupyx sparse Krylov method used when ``solver="cupyx"``.  Aliases such
        as ``solver="cupyx_bicgstab"`` select the method inline.
    preconditioner
        Preconditioner passed to :func:`hybridge.linalg.system.solve_global_system`.
        The default ``"ilu"`` builds a SciPy ILU preconditioner.
    scale_system
        Controls left Jacobi row scaling before a Krylov solve.  ``None`` keeps
        the historical default: SciPy Krylov solves are scaled and PETSc solves
        are unscaled.  Set ``True`` or ``False`` to force the same policy when
        comparing solver backends.
    boundary_penalty
        Penalty used to impose boundary trace coefficients in the full trace
        system.
    boundary_mode
        ``"penalty"`` keeps the legacy full trace system with large boundary
        diagonal entries.  ``"eliminate"`` removes prescribed boundary trace
        dofs, solves only for free trace dofs, then reconstructs the full trace.
        ``"zero-flux"`` solves the same interior-edge reduced system but sets
        all exterior numerical-flux weights to zero and requires
        ``boundary_condition=None``.  This mode is implemented for the Numba projected backend
        and the raw-CUDA fused backend; raw-CUDA currently keeps
        ``trace_ordering="none"``.
    trace_ordering
        ``"upwind-scc"`` builds an experimental edge-block ordering from the
        directed upwind graph and applies it as a symmetric matrix permutation
        before the global solve.  The default ``"none"`` keeps the assembled
        ordering.
    trace_ordering_flux_tolerance
        Mean face-normal flux tolerance used to classify inflow/outflow faces
        for ``trace_ordering="upwind-scc"``.
    ilu_permc_spec
        SuperLU ``spilu`` column permutation.  If omitted, the default is
        ``"COLAMD"`` without trace ordering and ``"NATURAL"`` with
        ``trace_ordering="upwind-scc"`` so SuperLU does not discard the
        experimental ordering.
    matrix_pattern_dir
        Optional directory where sparsity-pattern plots of the solve matrix are
        written before and after upwind SCC reordering.  When this is set, the
        upwind ordering is computed even if ``trace_ordering="none"``.
    matrix_pattern_only
        If ``True``, assemble/order/plot the matrix and return before the
        global solve.  This is useful for diagnosing large cases where ILU is
        expensive.
    assembly_backend
        Assembly backend.  ``"numpy"`` is the established vectorized reference
        path.  ``"numba"`` uses the fused projected-coefficient trace assembly
        backend and requires same-space ``DGField`` source/reaction inputs plus
        a ``VectorDGField`` beta (any DG space on the same mesh).  ``"auto"`` currently keeps the stable NumPy
        path. ``"cupy"`` assembles the dense local condensation and trace
        operators on the GPU and reconstructs from a device trace with batched
        CuPy solves. Compatible Cupyx solves consume device COO/RHS directly;
        host solvers, host-built preconditioners, and explicit system diagnostics
        materialize the global trace system. ``"raw-cuda"`` uses the CUDA
        boundary-eliminated trace formalism and raw CUDA kernels; with AMGX it
        can keep the assembled CSR, RHS, reduced trace, and reconstructed field
        on the CUDA device unless host materialization is requested.
    materialize_host_system
        For device-resident CuPy/Cupyx and raw-CUDA/AMGX paths, copy trace
        COO/RHS and boundary data back to host. The default ``False`` keeps them
        device-resident unless requested by diagnostics such as ``return_=``
        ``("matrix_rows", ...)``.
    materialize_host_solution
        Build host-side ``DGField`` and trace arrays from a GPU backend result.
        The default ``None`` materializes host solution objects for CPU backends
        and keeps GPU backend solutions device-resident. Set ``True`` for
        host-side error norms, plotting, and package post-processing. Requesting
        ``return_=("trace", ...)`` also forces host trace materialization.
    raw_matrix_format
        Raw CUDA matrix output format. ``"auto"`` uses direct CSR only for fused
        raw CUDA with device AMGX and no host-system diagnostics; ``"bsr"``
        explicitly assembles one dense block per interacting trace-face pair and
        uploads those device buffers directly to AMGX. Other configurations keep
        the COO fallback.
    advection_stabilization
        Optional HDG advection stabilization :math:`\tau` on element faces.
        ``None`` selects conflict-averaged upwind for DG velocity fields or
        coefficient arrays, and standard upwind for two analytic callables.
        ``"upwind"`` or ``ScaledUpwind(1.)`` explicitly selects the original
        sidewise value ``abs(beta_h . n)``. NumPy and CuPy
        accept scalars, callables, :class:`DGField` objects, same-space
        coefficient arrays, per-face constants, or face-quadrature values.
        Callables may use ``tau(x, y)`` or the element/face-aware
        ``tau(x, y, K, e)`` signature. DG fields are evaluated by contracting
        their coefficients with reference tables from their own space, not as
        generic physical-point callables. The Numba fused backend accepts
        ``None``, scalars, or :class:`DGField` objects; project callable
        stabilizations before requesting ``assembly_backend="numba"``. The raw-CUDA backend
        supports ``None``, ``ScaledUpwind(factor)``, and ``"lax-friedrichs"``
        (the factor-two alias) in all local assembly modes. All backends accept
        ``ScaledUpwind`` and ``"conflict-averaged-upwind"`` (face-only double-outflow
        repair with unchanged volume coefficients); raw CUDA rejects other explicit stabilization
        inputs before device setup.
    cache_local_solvers
        If ``True``, retain dense local inverse and element-boundary blocks in
        the returned result. Numba and CuPy do not cache them unless this flag
        or ``return_`` asks explicitly; CuPy reconstruction instead rebuilds
        the local operators and performs a batched device solve.
    cache_operator
        Retain the frozen local/trace operator across ``set_source`` calls on
        :class:`AdvectionReactionHDGSolver`. NumPy and fused raw-CUDA are
        supported. Coefficient, space, or option changes invalidate the cache.
        This option requires the stateful solver, which owns its workspaces.
    verbose
        Verbosity level.  ``False`` disables logs, ``True``/``1`` prints one
        line per major solve phase, and ``2`` also prints assembly substeps.
    return_
        By default returns an :class:`AdvectionReactionResult`.  For legacy-like
        tuple output, request keys such as ``"trace"`` or ``"timings"``.
    """
    want = tuple(return_)
    effective_backend = normalize_assembly_backend(assembly_backend)
    if effective_backend not in {"numpy", "numba"}:
        require_affine(space.mesh, f"advection-reaction with assembly_backend={effective_backend!r}")
    trace_basis = normalize_trace_basis(trace_basis)
    if materialize_host_solution is None:
        wants_host_solution = effective_backend not in {"cupy", "raw-cuda"}
    else:
        wants_host_solution = bool(materialize_host_solution)
    wants_host_solution = wants_host_solution or any(key in want for key in ("trace", "trace_coeffs"))
    requires_host_system = (
        bool(materialize_host_system)
        or matrix_pattern_dir is not None
        or any(
            key in want
            for key in (
                "matrix_rows",
                "matrix_cols",
                "matrix_data",
                "local_solver",
                "element_boundary_mats",
            )
        )
    )
    requires_host_trace_system = (
        bool(materialize_host_system)
        or matrix_pattern_only
        or matrix_pattern_dir is not None
        or any(key in want for key in ("matrix_rows", "matrix_cols", "matrix_data"))
    )
    from hybridge.hdg.stabilization import (
            is_lax_friedrichs,
            ScaledUpwind,
            is_conflict_averaged_upwind,
        )
    source, beta, reaction, quadrature_coefficients = _quadrature_transport_inputs(
        source, beta, reaction, space, space.trace_space(trace_basis), device=effective_backend == "raw-cuda")
    advection_stabilization = hdg_stabilization.resolve_transport_stabilization(
        advection_stabilization, beta)
    if effective_backend == "raw-cuda":
        raw_local_assembly = _resolve_local_assembly(
            space,
            trace_basis,
            raw_local_assembly,
            workspace=_raw_tsle_workspace,
            bsr_output=(
                ("" if solver is None else str(solver).lower()) in {"amgx", "pyamgx"}
                and not requires_host_system
                and matrix_pattern_dir is None
                and not matrix_pattern_only
                and str(raw_matrix_format).lower() in {"auto", "bsr"}
            ),
            raw_lu_mode=raw_lu_mode,
            cache_operator=bool(cache_operator),
            tensor_inputs=not quadrature_coefficients and _tensor_inputs(space, source, beta, reaction),
        )
    operation = "assemble" if matrix_pattern_only else "solve"
    validate_advection_backend_configuration(
        operation=operation,
        assembly_backend=effective_backend,
        solver=solver,
        cupyx_solver=cupyx_solver,
        boundary_mode=boundary_mode,
        trace_basis=trace_basis,
        trace_ordering=trace_ordering,
        materialize_host_solution=wants_host_solution,
        raw_local_assembly=raw_local_assembly,
        raw_lu_mode=raw_lu_mode,
        raw_matrix_format=raw_matrix_format,
        requires_host_system=requires_host_system,
        advection_stabilization_is_default=advection_stabilization is None,
        advection_stabilization_is_lax_friedrichs=is_lax_friedrichs(advection_stabilization),
        advection_stabilization_is_scaled_upwind=isinstance(advection_stabilization, ScaledUpwind),
        advection_stabilization_is_conflict_averaged=is_conflict_averaged_upwind(advection_stabilization),
        quadrature_coefficients=quadrature_coefficients,
    )
    boundary_condition = hdg_assembly.normalize_boundary_condition(
        boundary_condition,
        require_none=boundary_mode == "zero-flux",
    )
    cache_operator = bool(cache_operator)
    if cache_operator:
        if effective_backend not in {"numpy", "raw-cuda"}:
            raise ValueError("cache_operator currently supports numpy and raw-cuda assembly")
        if trace_ordering != "none" or matrix_pattern_only or matrix_pattern_dir is not None:
            raise ValueError("cache_operator requires unordered solves without matrix-pattern diagnostics")
        if effective_backend == "raw-cuda" and raw_local_assembly != "fused":
            raise ValueError("raw-cuda cache_operator requires raw_local_assembly='fused'")
        if _operator_cache is None:
            raise ValueError("cache_operator requires an owning AdvectionReactionHDGSolver")
        if _raw_factor_workspace is None:
            _raw_factor_workspace = RawAdvectionFactorWorkspace()
    cached = _operator_cache.get("assembly") if cache_operator else None
    total_start = time.perf_counter()
    detail_timings: dict[str, float] = {}
    verbosity = _verbosity_level(verbose)
    if verbosity:
        print("\n----- DG FEM Advection-Reaction HDG Solve -----")
    if effective_backend == "raw-cuda" and raw_local_assembly not in {"split3", "tensor", "auto"}:
        raw_block_size = resolve_raw_cuda_block_size(
            raw_block_size,
            equation="advection-reaction",
            order=space.order,
        )
    if ilu_permc_spec is None:
        ilu_permc_spec = "NATURAL" if trace_ordering == "upwind-scc" else "COLAMD"
    trace_space_host = space.trace_space(trace_basis)
    solver_is_petsc = solver is not None and str(solver).lower() == "petsc"
    effective_scale_system = not solver_is_petsc if scale_system is None else bool(scale_system)
    effective_ilu_drop_tol = ilu_drop_tol
    if effective_ilu_drop_tol is None:
        effective_ilu_drop_tol = 1e-8 if boundary_mode in {"eliminate", "zero-flux"} else 1e-10
    effective_ilu_fill_factor = ilu_fill_factor
    if effective_ilu_fill_factor is None:
        effective_ilu_fill_factor = 20 if boundary_mode in {"eliminate", "zero-flux"} else 35

    normalized_solver = "" if solver is None else str(solver).lower().replace("-", "_")
    solver_is_cupyx = normalized_solver == "cupyx" or normalized_solver.startswith("cupyx_")
    if normalized_solver.startswith("cupyx_"):
        cupyx_solver = normalized_solver[6:]
    device_cupyx_preconditioner = not isinstance(preconditioner, str) or (
        preconditioner.lower().replace("-", "_") in {"cupyx_ilu1", "device_ilu1"}
        or (
            preconditioner.lower().replace("-", "_") == "ilu"
            and abs(float(effective_ilu_fill_factor) - 1.0) <= 1.0e-12
        )
    )
    cupy_device_trace_handoff = (
        effective_backend == "cupy"
        and solver_is_cupyx
        and device_cupyx_preconditioner
        and not requires_host_trace_system
    )

    def prepare_data():
        """Normalize coefficient inputs and prepare backend-specific assembly data."""
        if cached is not None:
            if effective_backend == "raw-cuda":
                source_rhs = _require_same_space_dg_field_for_backend(
                    _quadrature_source_field(source, space, device=True), space, label="source", backend="raw-cuda")
            elif isinstance(source, QuadratureScalar):
                source.check(space)
                source_rhs = np.ascontiguousarray(source.to_host().moments())
            else:
                source_rhs = hdg_assembly.source_moments(source, space)
            return cached["beta_h"], cached["beta_dot_normal"], cached["beta_callables"], source_rhs, cached["reaction_h"]
        if effective_backend in {"raw-cuda", "numba"}:
            device = effective_backend == "raw-cuda"
            source_field = _require_same_space_dg_field_for_backend(
                _quadrature_source_field(source, space, device=device), space, label="source",
                backend=effective_backend)
            if isinstance(reaction, QuadratureScalar):
                reaction.check(space)
                reaction_field = reaction.to_device() if device else reaction.to_host()
            else:
                reaction_field = _require_same_space_dg_field_for_backend(
                    reaction, space, label="reaction", backend=effective_backend)
            beta_field = _require_beta_field_for_backend(beta, space, backend=effective_backend)
            if isinstance(beta_field, QuadratureVectorField):
                beta_field.check(space, trace_space_host)
                beta_field = beta_field.to_device() if device else beta_field.to_host()
                normal_flux = None if device else np.ascontiguousarray(beta_field.normal_flux)
                return beta_field, normal_flux, None, source_field, reaction_field
            return beta_field, None, None, source_field, reaction_field

        if isinstance(beta, QuadratureVectorField):
            beta.check(space, trace_space_host)
            beta_field, beta_normal_flux, beta_callables = beta.to_host(), np.ascontiguousarray(
                beta.to_host().normal_flux), None
        else:
            beta_field, beta_normal_flux, beta_callables = _prepare_beta_data(
                beta,
                space,
                trace_space=trace_space_host,
            )
        if isinstance(source, QuadratureScalar):
            source.check(space)
            source_rhs = np.ascontiguousarray(source.to_host().moments())
        else:
            source_rhs = hdg_assembly.source_moments(source, space)
        reaction_data = reaction
        if isinstance(reaction, QuadratureScalar):
            reaction.check(space)
            reaction_data = np.ascontiguousarray(reaction.values(np))
        return beta_field, beta_normal_flux, beta_callables, source_rhs, reaction_data

    (beta_h, beta_dot_normal, beta_callables, source_data, reaction_h), preparation = _timed_call(
        "preparing coefficient data",
        verbosity,
        prepare_data,
    )
    detail_timings["prepare.coefficients"] = preparation

    trace_permutation = None
    plot_permutation = None
    ordering_result = None
    trace_ordering_time = 0.0
    preordered_trace_permutation = None
    numba_edge_order = None

    def trace_ordering_active_edges():
        """Return active global edges used to build the trace ordering."""
        if boundary_mode not in {"eliminate", "zero-flux"}:
            return None
        active_edge_mask = np.ones(space.mesh.num_edg, dtype=bool)
        active_edge_mask[space.mesh.bnd_edges_inds] = False
        return np.flatnonzero(active_edge_mask).astype(np.int64)

    def build_trace_ordering():
        """Build the upwind SCC ordering for the active trace system."""
        return upwind_scc_trace_ordering(
            space.mesh,
            beta_dot_normal,
            trace_space_host.edg_dof,
            active_edges=trace_ordering_active_edges(),
            flux_tolerance=trace_ordering_flux_tolerance,
        )

    def print_trace_ordering_diagnostics(ordering: GraphOrderingResult) -> None:
        """Print SCC and wavefront diagnostics for the trace ordering."""
        diagnostics = ordering.diagnostics
        timings = diagnostics.timings
        levels = diagnostics.level_widths
        print(
            "  upwind SCC graph: "
            f"nodes={diagnostics.num_nodes:,}, edges={diagnostics.num_directed_edges:,}, "
            f"components={diagnostics.num_components:,}, "
            f"largest={diagnostics.largest_component_size:,}, "
            f"cyclic_nodes={diagnostics.cyclic_nodes:,}",
            flush=True,
        )
        print(
            "  upwind SCC timings: "
            f"pairs={timings.graph_pairs:.5f}s, csr={timings.csr:.5f}s, "
            f"scc={timings.scc:.5f}s, dag={timings.dag:.5f}s, "
            f"topo={timings.topological_order:.5f}s, "
            f"dof_perm={timings.dof_permutation:.5f}s, total={timings.total:.5f}s",
            flush=True,
        )
        print(
            "  upwind level widths: "
            f"levels={levels.num_levels:,}, max={levels.max_width:,}, "
            f"median={levels.median_width:.1f}, mean={levels.mean_width:.1f}, "
            f"top10_fraction={levels.top10_width_fraction:.3f}",
            flush=True,
        )

    def save_trace_ordering_diagnostics(ordering: GraphOrderingResult) -> Path | None:
        """Persist trace-ordering diagnostics beside optional matrix patterns."""
        if matrix_pattern_dir is None:
            return None
        diagnostics = ordering.diagnostics
        timings = diagnostics.timings
        levels = diagnostics.level_widths
        output_dir = Path(matrix_pattern_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{matrix_pattern_prefix}_upwind_diagnostics.json"
        payload = {
            "num_nodes": diagnostics.num_nodes,
            "num_directed_edges": diagnostics.num_directed_edges,
            "num_components": diagnostics.num_components,
            "largest_component_size": diagnostics.largest_component_size,
            "cyclic_components": diagnostics.cyclic_components,
            "cyclic_nodes": diagnostics.cyclic_nodes,
            "level_widths": {
                "num_levels": levels.num_levels,
                "max_width": levels.max_width,
                "median_width": levels.median_width,
                "mean_width": levels.mean_width,
                "top10_width_fraction": levels.top10_width_fraction,
                "widths": list(levels.widths),
            },
            "timings": {
                "graph_pairs": timings.graph_pairs,
                "csr": timings.csr,
                "scc": timings.scc,
                "dag": timings.dag,
                "topological_order": timings.topological_order,
                "dof_permutation": timings.dof_permutation,
                "total": timings.total,
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    preorder_numba_trace = (
        effective_backend == "numba"
        and trace_ordering == "upwind-scc"
        and matrix_pattern_dir is None
    )
    if preorder_numba_trace:
        if beta_dot_normal is None:
            beta_dot_normal, beta_flux_time = _timed_call(
                "assembling normal flux for trace ordering",
                verbosity,
                lambda: hdg_coefficients.advective_boundary_normal(beta_h, space, trace_space=trace_space_host),
                level=2,
            )
            preparation += beta_flux_time

        ordering_result, trace_ordering_time = _timed_call(
            "computing upwind SCC trace ordering",
            verbosity,
            build_trace_ordering,
            multiline=_detailed_logging(verbosity),
        )
        preordered_trace_permutation = ordering_result.dof_permutation
        plot_permutation = ordering_result.dof_permutation
        numba_edge_order = ordering_result.edge_order
        if _detailed_logging(verbosity):
            print_trace_ordering_diagnostics(ordering_result)

    trace_reduced_cp = None
    assembly_inputs = TransportAssemblyInputs(
        space=space,
        trace_space=trace_space_host,
        source_data=source_data,
        beta_h=beta_h,
        beta_callables=beta_callables,
        beta_dot_normal=beta_dot_normal,
        reaction_h=reaction_h,
        boundary_condition=boundary_condition,
        boundary_mode=boundary_mode,
        boundary_penalty=boundary_penalty,
        advection_stabilization=advection_stabilization,
        verbosity=verbosity,
        detail_timings=detail_timings,
    )
    materialize_local_solver = (
        cache_local_solvers or "local_solver" in want or "element_boundary_mats" in want
    )
    if cached is not None:
        assembled = reuse_cached_transport_operator(
            assembly_inputs, cached, effective_backend=effective_backend,
            requires_host_system=requires_host_system, raw_factor_workspace=_raw_factor_workspace,
        )
    elif effective_backend == "numba":
        from hybridge.solvers.advection_host import assemble_transport_numba

        assembled = assemble_transport_numba(
            assembly_inputs, edge_order=numba_edge_order,
            materialize_local_solver=materialize_local_solver,
        )
    elif effective_backend == "raw-cuda":
        from hybridge.solvers.advection_raw_cuda import assemble_transport_raw_cuda

        assembled = assemble_transport_raw_cuda(
            assembly_inputs,
            solver=solver,
            raw_block_size=raw_block_size,
            raw_local_assembly=raw_local_assembly,
            raw_lu_mode=raw_lu_mode,
            raw_matrix_format=raw_matrix_format,
            requires_host_system=requires_host_system,
            matrix_pattern_dir=matrix_pattern_dir,
            matrix_pattern_only=matrix_pattern_only,
            trace_ordering=trace_ordering,
            cache_operator=cache_operator,
            response_workspace=_raw_response_workspace,
            tsle_workspace=_raw_tsle_workspace,
            factor_workspace=_raw_factor_workspace,
        )
    elif effective_backend == "cupy":
        from hybridge.solvers.advection_cupy import assemble_transport_cupy

        assembled = assemble_transport_cupy(
            assembly_inputs, transfer_local_solver=materialize_local_solver,
            device_trace_handoff=cupy_device_trace_handoff,
        )
    else:
        from hybridge.solvers.advection_host import assemble_transport_numpy

        assembled = assemble_transport_numpy(assembly_inputs)
    rows, cols, data, rhs = assembled.rows, assembled.cols, assembled.data, assembled.rhs
    boundary_trace, reduction = assembled.boundary_trace, assembled.reduction
    local_solver, element_boundary_mats = assembled.local_solver, assembled.element_boundary_mats
    beta_dot_normal = assembled.beta_dot_normal
    # Assembly may compute the normal flux; reconstruction must see that value.
    assembly_inputs = replace(assembly_inputs, beta_dot_normal=beta_dot_normal)
    local_assembly, local_inverse = assembled.local_assembly, assembled.local_inverse
    boundary_assembly, trace_assembly = assembled.boundary_assembly, assembled.trace_assembly
    boundary_elimination = assembled.boundary_elimination
    cuda_assembly, cuda_beta_coeffs = assembled.cuda_assembly, assembled.cuda_beta_coeffs
    raw_cuda_device_amgx = assembled.raw_cuda_device_amgx
    trace_lift, cupy_trace = assembled.trace_lift, assembled.cupy_trace
    wants_host_system = requires_host_system

    if raw_cuda_device_amgx:
        solve_rows = solve_cols = solve_data = solve_rhs = None
        diagnostic_rows = None
        solve_size = int(cuda_assembly.rhs.size)
    elif cupy_device_trace_handoff:
        solve_rows = solve_cols = solve_data = solve_rhs = None
        diagnostic_rows = (
            hdg_assembly.free_trace_dofs(space, trace_space=trace_space_host)
            if boundary_mode == "penalty"
            else None
        )
        solve_size = int(cupy_trace.rhs_device.size)
    else:
        solve_rows, solve_cols, solve_data, solve_rhs = rows, cols, data, rhs
        diagnostic_rows = hdg_assembly.free_trace_dofs(space, trace_space=trace_space_host)
        if boundary_mode in {"eliminate", "zero-flux"} and reduction is None:
            def eliminate_boundary_trace():
                """Eliminate prescribed boundary trace degrees of freedom."""
                known_mask = ~hdg_assembly.free_trace_dofs(space, trace_space=trace_space_host)
                known_values = boundary_trace.ravel()
                return eliminate_known_dofs(rows, cols, data, rhs, known_mask, known_values)

            reduction, boundary_elimination = _timed_call(
                "eliminating boundary trace dofs",
                verbosity,
                eliminate_boundary_trace,
            )
            solve_rows, solve_cols, solve_data, solve_rhs = (
                reduction.rows,
                reduction.cols,
                reduction.data,
                reduction.rhs,
            )
            diagnostic_rows = None
        elif boundary_mode in {"eliminate", "zero-flux"}:
            solve_rows, solve_cols, solve_data, solve_rhs = (
                reduction.rows,
                reduction.cols,
                reduction.data,
                reduction.rhs,
            )
            diagnostic_rows = None
        solve_size = int(solve_rhs.size)
    if preordered_trace_permutation is not None and preordered_trace_permutation.shape != (solve_size,):
        raise RuntimeError(
            "preordered trace assembly produced a permutation of shape "
            f"{preordered_trace_permutation.shape}, but the solve RHS has shape ({solve_size},)"
        )
    should_build_upwind_ordering = trace_ordering == "upwind-scc" or matrix_pattern_dir is not None

    if should_build_upwind_ordering and ordering_result is None:
        ordering_result, trace_ordering_time = _timed_call(
            "computing upwind SCC trace ordering",
            verbosity,
            build_trace_ordering,
            multiline=_detailed_logging(verbosity),
        )
        trace_permutation = ordering_result.dof_permutation
        if trace_permutation.shape != (solve_size,):
            raise RuntimeError(
                "trace ordering produced a permutation of shape "
                f"{trace_permutation.shape}, but the solve RHS has shape ({solve_size},)"
            )
        plot_permutation = ordering_result.dof_permutation
        if trace_ordering != "upwind-scc":
            trace_permutation = None
        if _detailed_logging(verbosity):
            print_trace_ordering_diagnostics(ordering_result)

    matrix_pattern_plots = None
    if matrix_pattern_dir is not None:
        if plot_permutation is None:
            raise RuntimeError("matrix pattern plotting requires an upwind SCC permutation")
        diagnostics_path = None
        if ordering_result is not None:
            diagnostics_path = save_trace_ordering_diagnostics(ordering_result)

        def save_matrix_patterns():
            """Save original and upwind-reordered sparse matrix patterns."""
            matrix = assemble_global_matrix(solve_rows, solve_cols, solve_data, solve_rhs.size)
            return save_upwind_reordered_matrix_patterns(
                matrix,
                plot_permutation,
                matrix_pattern_dir,
                prefix=matrix_pattern_prefix,
                max_plot_points=matrix_pattern_max_points,
                dpi=matrix_pattern_dpi,
            )

        matrix_pattern_plots, _ = _timed_call(
            "saving matrix sparsity pattern plots",
            verbosity,
            save_matrix_patterns,
        )
        if verbosity:
            print(f"  matrix pattern before: {matrix_pattern_plots.before_path}", flush=True)
            print(f"  matrix pattern after : {matrix_pattern_plots.after_path}", flush=True)
            if diagnostics_path is not None:
                print(f"  upwind diagnostics : {diagnostics_path}", flush=True)

    assembly = local_assembly + local_inverse + boundary_assembly + trace_assembly
    keep_local_solver = effective_backend == "numpy" or cache_local_solvers or "local_solver" in want

    if matrix_pattern_only:
        timings = AdvectionReactionTimings(
            preparation=preparation,
            assembly=assembly + boundary_elimination + trace_ordering_time,
            solve=0.0,
            reconstruction=0.0,
            total=time.perf_counter() - total_start,
            boundary_elimination=boundary_elimination,
            trace_ordering=trace_ordering_time,
            details=dict(detail_timings),
        )
        return AdvectionReactionResult(
            field=None,
            trace=None,
            timings=timings,
            matrix_rows=solve_rows,
            matrix_cols=solve_cols,
            matrix_data=solve_data,
            rhs=rhs,
            solve_matrix_rows=solve_rows,
            solve_matrix_cols=solve_cols,
            solve_matrix_data=solve_data,
            solve_rhs=solve_rhs,
            boundary_trace=boundary_trace,
            reduction=reduction,
            local_solver=local_solver if keep_local_solver else None,
            element_boundary_mats=element_boundary_mats,
            boundary_mode=boundary_mode,
            trace_ordering=trace_ordering,
            assembly_backend=effective_backend,
            ordering_result=ordering_result,
            matrix_pattern_plots=matrix_pattern_plots,
        )

    if cache_operator:
        detail_timings.setdefault("operator.reused", 0.0)
        detail_timings.setdefault("local.factors.reused", 0.0)
        _operator_cache["assembly"] = dict(
            rows=rows, cols=cols, data=data, local_solver=local_solver,
            element_boundary_mats=element_boundary_mats, trace_lift=trace_lift,
            cuda_assembly=cuda_assembly, cuda_beta_coeffs=cuda_beta_coeffs,
            raw_cuda_device_amgx=raw_cuda_device_amgx, reduction=reduction,
            beta_h=beta_h, beta_dot_normal=beta_dot_normal, beta_callables=beta_callables,
            reaction_h=reaction_h,
        )
        if not raw_cuda_device_amgx:
            if "matrix" not in _operator_cache:
                cache_start = time.perf_counter()
                matrix = assemble_global_matrix(solve_rows, solve_cols, solve_data, solve_size)
                _operator_cache["matrix"] = matrix
                if effective_scale_system and normalized_solver not in {"direct", ""}:
                    scaled, inverse = diagonal_scale_system(matrix, np.ones(solve_size, dtype=REAL_DTYPE))
                    _operator_cache.update(scaled=scaled, inverse=inverse)
                preparation += time.perf_counter()-cache_start
            preconditioner = _operator_cache.get("preconditioner", preconditioner)

    upwind_level_widths = None
    if ordering_result is not None and ordering_result.diagnostics.largest_component_size == 1:
        upwind_level_widths = ordering_result.diagnostics.level_widths

    solve_initial_guess = initial_guess
    if initial_guess is not None and not raw_cuda_device_amgx:
        full_size = int(space.mesh.num_edg * trace_space_host.edg_dof)
        if cupy_device_trace_handoff:
            from hybridge.runtime.optional import require_cupy

            cp = require_cupy()
            guess = cp.asarray(initial_guess, dtype=REAL_DTYPE)
            if guess.size == solve_size:
                solve_initial_guess = cp.ascontiguousarray(guess.reshape((solve_size,)))
            elif boundary_mode != "penalty" and guess.size == full_size:
                full = guess.reshape((space.mesh.num_edg, trace_space_host.edg_dof))
                solve_initial_guess = cp.ascontiguousarray(
                    full[cp.asarray(space.mesh.int_edges_inds)].ravel()
                )
            else:
                raise ValueError(
                    f"initial_guess must have solve size {solve_size} or full trace size {full_size}; got {guess.size}"
                )
        else:
            guess = np.asarray(initial_guess, dtype=REAL_DTYPE)
            if guess.size == solve_size:
                solve_initial_guess = np.ascontiguousarray(guess.reshape((solve_size,)))
            elif boundary_mode != "penalty" and guess.size == full_size:
                full = guess.reshape((space.mesh.num_edg, trace_space_host.edg_dof))
                solve_initial_guess = np.ascontiguousarray(full[space.mesh.int_edges_inds].ravel())
            else:
                raise ValueError(
                    f"initial_guess must have solve size {solve_size} or full trace size {full_size}; got {guess.size}"
                )

    # Penalty solves also report the free-trace residual diagnostics.
    penalty_diagnostics = (
        {"diagnostic_rows": diagnostic_rows, "diagnostic_label": "free trace"}
        if boundary_mode == "penalty"
        else {}
    )
    solve_lambda = lambda: solve_global_system(
        solve_rows,
        solve_cols,
        solve_data,
        solve_rhs,
        solve_size,
        solver=solver,
        preconditioner=preconditioner,
        initial_guess=solve_initial_guess,
        rtol=solver_rtol,
        atol=solver_atol,
        maxiter=maxiter,
        restart=restart,
        petsc_preset=petsc_preset,
        petsc_levels=petsc_levels,
        petsc_options=petsc_options,
        petsc_divtol=petsc_divtol,
        petsc_monitor=petsc_monitor,
        cupyx_solver=cupyx_solver,
        amgx_config=amgx_config,
        ilu_drop_tol=effective_ilu_drop_tol,
        ilu_fill_factor=effective_ilu_fill_factor,
        ilu_failure=ilu_failure,
        ilu_permc_spec=ilu_permc_spec,
        upwind_block_size=trace_space_host.edg_dof,
        upwind_level_widths=upwind_level_widths,
        upwind_diagonal_regularization=upwind_diagonal_regularization,
        scale_system=effective_scale_system,
        scale_matrix_in_place=effective_scale_system and not cache_operator,
        assembled_matrix=_operator_cache.get("matrix") if cache_operator else None,
        prepared_scaled_matrix=_operator_cache.get("scaled") if cache_operator else None,
        prepared_inverse_diagonal=_operator_cache.get("inverse") if cache_operator else None,
        permutation=trace_permutation,
        raise_on_nonconvergence=True,
        materialize_host_solution=wants_host_solution,
        verbose=verbosity,
        **penalty_diagnostics,
    )

    if raw_cuda_device_amgx:
        from hybridge.solvers.advection_raw_cuda import solve_transport_raw_cuda_device

        global_solve_result, trace_reduced_cp, solve_time = solve_transport_raw_cuda_device(
            cuda_assembly, space,
            amgx_config=amgx_config,
            retry_attempts=amgx_retry_attempts,
            retry_solver_cache=_raw_amgx_retry_solver_cache,
            cache_operator=cache_operator,
            solver_rtol=solver_rtol,
            solver_atol=solver_atol,
            maxiter=maxiter,
            initial_guess=initial_guess,
            scale_system=effective_scale_system,
            wants_host_solution=wants_host_solution,
            verbosity=verbosity,
        )
        if wants_host_system:
            materialize_start = time.perf_counter()
            reduction = cuda_assembly.to_host_reduction()
            detail_timings["raw.host_system_materialization"] = time.perf_counter() - materialize_start
            rows = reduction.rows
            cols = reduction.cols
            data = reduction.data
            rhs = reduction.rhs
            solve_rows, solve_cols, solve_data, solve_rhs = rows, cols, data, rhs
            boundary_trace = reduction.known_values.reshape(space.layout.trace_shape)
        else:
            reduction = None
            rows = cols = data = rhs = solve_rows = solve_cols = solve_data = solve_rhs = None
            boundary_trace = None
    elif cupy_device_trace_handoff:
        from hybridge.linalg.gpu.cupyx_device import solve_cupyx_device_coo

        global_solve_result, solve_time = _timed_call(
            "solving global system (cupyx device COO)",
            verbosity,
            lambda: solve_cupyx_device_coo(
                cupy_trace.rows_device,
                cupy_trace.cols_device,
                cupy_trace.data_device,
                cupy_trace.rhs_device,
                solve_size,
                cupyx_solver=cupyx_solver,
                preconditioner=preconditioner,
                initial_guess=solve_initial_guess,
                rtol=solver_rtol,
                atol=solver_atol,
                maxiter=maxiter,
                restart=restart,
                scale_system=effective_scale_system,
                ilu_drop_tol=effective_ilu_drop_tol,
                ilu_fill_factor=effective_ilu_fill_factor,
                ilu_failure=ilu_failure,
                ilu_permc_spec=ilu_permc_spec,
                permutation=trace_permutation,
                diagnostic_rows=diagnostic_rows,
                diagnostic_label="free trace" if diagnostic_rows is not None else None,
                materialize_host_solution=wants_host_solution,
                raise_on_nonconvergence=True,
            ),
            multiline=verbosity >= 1,
        )
        trace_reduced_cp = global_solve_result.x_device
    else:
        global_solve_result, solve_time = _timed_call(
            "solving global system",
            verbosity,
            solve_lambda,
            multiline=verbosity >= 1,
        )
    if cache_operator and not raw_cuda_device_amgx and global_solve_result.preconditioner is not None:
        _operator_cache["preconditioner"] = global_solve_result.preconditioner
    if preordered_trace_permutation is not None:
        if global_solve_result.x is None:
            raise RuntimeError("trace permutation requires a host-materialized solve vector")
        unpermuted = np.empty_like(global_solve_result.x)
        unpermuted[preordered_trace_permutation] = global_solve_result.x
        global_solve_result.x = unpermuted
        global_solve_result.permutation_elapsed_seconds = 0.0
        global_solve_result.permutation_size = int(preordered_trace_permutation.size)
    if effective_backend == "raw-cuda" and not wants_host_solution:
        trace = None
    elif global_solve_result.x is None:
        trace = None
    elif reduction is None:
        trace = np.asarray(global_solve_result.x, dtype=REAL_DTYPE)
    else:
        trace = expand_known_dofs(global_solve_result.x, reduction)

    field_device = None
    trace_device = None

    if effective_backend == "raw-cuda":
        from hybridge.solvers.advection_raw_cuda import reconstruct_transport_raw_cuda

        reconstructed = reconstruct_transport_raw_cuda(
            assembly_inputs, cuda_assembly, cuda_beta_coeffs, global_solve_result, trace_reduced_cp,
            wants_host_solution=wants_host_solution,
        )
    elif effective_backend == "cupy":
        from hybridge.solvers.advection_cupy import reconstruct_transport_cupy

        reconstructed = reconstruct_transport_cupy(
            assembly_inputs, cupy_trace, global_solve_result, reduction,
            device_trace_handoff=cupy_device_trace_handoff, wants_host_solution=wants_host_solution,
        )
    else:
        from hybridge.solvers.advection_host import reconstruct_transport_host

        reconstructed = reconstruct_transport_host(
            assembly_inputs, trace, local_solver, element_boundary_mats, backend=effective_backend,
        )
        local_solver = reconstructed.local_solver
        element_boundary_mats = reconstructed.element_boundary_mats
    field, trace, reconstruction = reconstructed.field, reconstructed.trace, reconstructed.reconstruction
    if effective_backend in {"raw-cuda", "cupy"}:
        field_device, trace_device = reconstructed.field_device, reconstructed.trace_device
        trace_reduced_cp = reconstructed.trace_reduced_device

    if global_solve_result is not None:
        for detail_key, attr in (
            ("solve.scale", "scale_elapsed_seconds"),
            ("solve.preconditioner_or_setup", "preconditioner_elapsed_seconds"),
            ("solve.iteration", "solve_elapsed_seconds"),
            ("solve.amgx.csr", "amgx_csr_elapsed_seconds"),
            ("solve.amgx.bsr_scalarized", "amgx_bsr_scalarized"),
            ("solve.amgx.preconditioner_reused", "amgx_preconditioner_reused"),
            ("solve.amgx.matrix_unscale", "amgx_matrix_unscale_elapsed_seconds"),
            ("solve.amgx.setup", "amgx_setup_elapsed_seconds"),
            ("solve.amgx.matrix_upload", "amgx_matrix_upload_elapsed_seconds"),
            ("solve.amgx.solver_setup", "amgx_solver_setup_elapsed_seconds"),
            ("solve.amgx.solve", "amgx_solve_elapsed_seconds"),
            ("solve.amgx.total", "amgx_call_elapsed_seconds"),
            ("solve.amgx.overhead", "amgx_overhead_elapsed_seconds"),
            ("solve.validation.finite", "solve_finite_check_elapsed_seconds"),
            ("solve.validation.solver_residual", "solve_solver_residual_elapsed_seconds"),
            ("solve.validation.physical_residual", "solve_physical_residual_elapsed_seconds"),
            ("solve.validation.total", "solve_validation_elapsed_seconds"),
            ("solve.global.overhead", "solve_global_overhead_elapsed_seconds"),
            ("solve.unaccounted", "solve_unaccounted_elapsed_seconds"),
            ("solve.retry.matrix_backup_to_host", "amgx_retry_matrix_backup_elapsed_seconds"),
            ("solve.retry.matrix_restore_to_device", "amgx_retry_matrix_restore_elapsed_seconds"),
            ("solve.retry.matrix_restore_count", "amgx_retry_matrix_restore_count"),
            ("solve.retry.matrix_backup_bytes", "amgx_retry_matrix_backup_bytes"),
            ("solve.retry.wrapper", "amgx_retry_wrapper_elapsed_seconds"),
            ("solve.retry.outer_overhead", "amgx_retry_outer_overhead_elapsed_seconds"),
        ):
            value = getattr(global_solve_result, attr, None)
            if value is not None:
                detail_timings[detail_key] = float(value)

    timings = AdvectionReactionTimings(
        preparation=preparation,
        assembly=assembly + boundary_elimination + trace_ordering_time,
        solve=solve_time,
        reconstruction=reconstruction,
        total=time.perf_counter() - total_start,
        boundary_elimination=boundary_elimination,
        trace_ordering=trace_ordering_time,
        details=dict(detail_timings),
    )
    result = AdvectionReactionResult(
        field=field,
        trace=trace,
        timings=timings,
        field_device=field_device,
        trace_device=trace_device,
        trace_reduced_device=trace_reduced_cp,
        local_response_device=(
            cuda_assembly.raw.local_response
            if effective_backend == "raw-cuda"
            and cuda_assembly.raw is not None
            else None
        ),
        matrix_rows=rows,
        matrix_cols=cols,
        matrix_data=data,
        rhs=rhs,
        solve_matrix_rows=solve_rows,
        solve_matrix_cols=solve_cols,
        solve_matrix_data=solve_data,
        solve_rhs=solve_rhs,
        boundary_trace=boundary_trace,
        reduction=reduction,
        local_solver=local_solver if keep_local_solver else None,
        element_boundary_mats=element_boundary_mats,
        boundary_mode=boundary_mode,
        trace_ordering=trace_ordering,
        assembly_backend=effective_backend,
        ordering_result=ordering_result,
        global_solve_result=global_solve_result,
        matrix_pattern_plots=matrix_pattern_plots,
    )

    if want == ("result",):
        return result
    output = []
    for key in want:
        if key == "result":
            output.append(result)
        elif key in {"trace", "trace_coeffs"}:
            output.append(trace)
        elif key == "matrix_rows":
            output.append(rows)
        elif key == "matrix_cols":
            output.append(cols)
        elif key == "matrix_data":
            output.append(data)
        elif key == "local_solver":
            output.append(local_solver)
        elif key == "element_boundary_mats":
            output.append(element_boundary_mats)
        elif key == "ordering_result":
            output.append(ordering_result)
        elif key == "global_solve_result":
            output.append(global_solve_result)
        elif key == "timings":
            output.append(timings)
        else:
            raise ValueError(f"unknown return key {key!r}")
    return tuple(output)


adv_rea_hdg_solv = solve_advection_reaction_hdg


__all__ = [
    "AdvectionReactionHDGOptions",
    "AdvectionReactionHDGSolver",
    "AdvectionReactionResult",
    "AdvectionReactionTimings",
    "adv_rea_hdg_solv",
    "solve_advection_reaction_hdg",
]
