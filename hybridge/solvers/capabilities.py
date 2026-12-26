"""Authoritative early-alpha backend and residency capabilities.

The capability table in this module is intentionally narrower than the set of
research paths that may exist in backend modules.  A row means that the public
solver API accepts the combination and that its host/device residency contract
is covered by a parameterized contract test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from hybridge.runtime.errors import UnsupportedBackendConfigurationError
from hybridge.transport.raw_cuda import resolve_raw_lu_mode


Equation = Literal["advection-reaction", "advection-diffusion-reaction", "diffusion-reaction"]
Operation = Literal["assemble", "solve"]
AssemblyBackend = Literal["numpy", "numba", "cupy", "raw-cuda"]
SolverBackend = Literal["scipy", "pypardiso", "petsc", "cupyx", "amgx", "fb-hp-mg-pcg"]

_ASSEMBLY_BACKENDS = ("numpy", "numba", "cupy", "raw-cuda")
_SCIPY_ITERATIVE_SOLVERS = {
    "BICG",
    "BICGSTAB",
    "CG",
    "CGS",
    "GMRES",
    "LGMRES",
    "MINRES",
}
_CUPYX_SOLVERS = {"bicgstab", "bicg_stab", "bcgs", "cg", "cgs", "gmres"}
_PRODUCTION_TRACE_BASES = ("legacy-lagrange", "legendre-modal")
_ALL_DIFFUSION_NUMPY_TRACE_BASES = _PRODUCTION_TRACE_BASES + ("bernstein",)
# Assembly paths that accept meshes with curved elements (DGMesh.geometry).
_CURVED_ELEMENT_ASSEMBLY = frozenset(
    (equation, backend)
    for equation in ("advection-reaction", "advection-diffusion-reaction", "diffusion-reaction")
    for backend in ("numpy", "numba")
)
_CAPABILITY_DOC = "docs/reference/backend_capabilities.md"


@dataclass(frozen=True)
class BackendCapability:
    """One supported assembly/solve/reconstruction residency combination."""

    equation: Equation
    operation: Operation
    assembly_backend: AssemblyBackend
    solver_backend: SolverBackend | None
    assembly_residency: str
    solve_residency: str
    reconstruction_residency: str
    boundary_modes: tuple[str, ...]
    trace_bases: tuple[str, ...]
    notes: str = ""

    @property
    def key(self) -> tuple[str, str, str, str | None]:
        """Return the canonical lookup key for this capability row."""
        return self.equation, self.operation, self.assembly_backend, self.solver_backend

    @property
    def curved_elements(self) -> bool:
        """Return whether this row accepts meshes with curved elements."""
        return (self.equation, self.assembly_backend) in _CURVED_ELEMENT_ASSEMBLY


def _assembly_capability(
    equation: Equation,
    backend: AssemblyBackend,
    assembly_residency: str,
    boundary_modes: tuple[str, ...],
    trace_bases: tuple[str, ...],
    notes: str = "",
) -> BackendCapability:
    """Build an assembly capability entry."""
    return BackendCapability(
        equation=equation,
        operation="assemble",
        assembly_backend=backend,
        solver_backend=None,
        assembly_residency=assembly_residency,
        solve_residency="none",
        reconstruction_residency="none",
        boundary_modes=boundary_modes,
        trace_bases=trace_bases,
        notes=notes,
    )


def _solve_capabilities(
    equation: Equation,
    backend: AssemblyBackend,
    assembly_residency: str,
    solver_residencies: dict[SolverBackend, str],
    reconstruction_residency: str,
    boundary_modes: tuple[str, ...],
    trace_bases: tuple[str, ...],
    notes: str = "",
) -> tuple[BackendCapability, ...]:
    """Build solve capabilities for supported solver combinations."""
    return tuple(
        BackendCapability(
            equation=equation,
            operation="solve",
            assembly_backend=backend,
            solver_backend=solver_backend,
            assembly_residency=assembly_residency,
            solve_residency=solve_residency,
            reconstruction_residency=reconstruction_residency,
            boundary_modes=boundary_modes,
            trace_bases=trace_bases,
            notes=notes,
        )
        for solver_backend, solve_residency in solver_residencies.items()
    )


BACKEND_CAPABILITIES: tuple[BackendCapability, ...] = (
    _assembly_capability(
        "advection-reaction",
        "numpy",
        "host",
        ("penalty", "eliminate"),
        _PRODUCTION_TRACE_BASES,
        "Accepts quadrature-point advection, reaction and source (QuadratureVectorField, QuadratureScalar).",
    ),
    _assembly_capability(
        "advection-reaction",
        "numba",
        "host",
        ("penalty", "eliminate", "zero-flux"),
        _PRODUCTION_TRACE_BASES,
        "Accepts quadrature-point advection, reaction and source; they force the per-point volume operator.",
    ),
    _assembly_capability(
        "advection-reaction",
        "cupy",
        "device (optional host copy)",
        ("penalty", "eliminate"),
        _PRODUCTION_TRACE_BASES,
        "COO values and RHS remain on-device unless host assembly diagnostics are requested.",
    ),
    _assembly_capability(
        "advection-reaction",
        "raw-cuda",
        "device -> host",
        ("eliminate", "zero-flux"),
        _PRODUCTION_TRACE_BASES,
        "Assembly-only diagnostics materialize the reduced system on the host. Quadrature-point advection, "
        "reaction and source need fused or split3 local assembly and the quadrature volume operator.",
    ),
    *_solve_capabilities(
        "advection-reaction",
        "numpy",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("penalty", "eliminate"),
        _PRODUCTION_TRACE_BASES,
    ),
    *_solve_capabilities(
        "advection-reaction",
        "numba",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("penalty", "eliminate", "zero-flux"),
        _PRODUCTION_TRACE_BASES,
    ),
    *_solve_capabilities(
        "advection-reaction",
        "cupy",
        "device (optional host copy)",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "device (optional host copy)",
            "amgx": "host -> device -> host",
        },
        "device (optional host copy)",
        ("penalty", "eliminate"),
        _PRODUCTION_TRACE_BASES,
        "Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system.",
    ),
    *_solve_capabilities(
        "advection-reaction",
        "raw-cuda",
        "device -> host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
        },
        "device (optional host copy)",
        ("eliminate", "zero-flux"),
        _PRODUCTION_TRACE_BASES,
        "The reduced matrix is downloaded before non-AMGX solves.",
    ),
    BackendCapability(
        equation="advection-reaction",
        operation="solve",
        assembly_backend="raw-cuda",
        solver_backend="amgx",
        assembly_residency="device",
        solve_residency="device",
        reconstruction_residency="device (optional host copy)",
        boundary_modes=("eliminate", "zero-flux"),
        trace_bases=_PRODUCTION_TRACE_BASES,
        notes="Direct device AMGX and compatible CuPy-to-Cupyx solves are fully device-resident.",
    ),
    *_solve_capabilities(
        "advection-diffusion-reaction",
        "numpy",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
        "Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy.",
    ),
    *_solve_capabilities(
        "advection-diffusion-reaction",
        "numba",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
        "Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy.",
    ),
    BackendCapability(
        equation="advection-diffusion-reaction",
        operation="solve",
        assembly_backend="raw-cuda",
        solver_backend="amgx",
        assembly_residency="device",
        solve_residency="device",
        reconstruction_residency="device (optional host materialization)",
        boundary_modes=("eliminate",),
        trace_bases=_PRODUCTION_TRACE_BASES,
        notes="Elliptic tensor diffusion with cooperative p=0--9 assembly/reconstruction, direct COO/CSR/face BSR and device AMGX; p=8 native BSR needs an explicit compatible preconditioner (current AMGX DILU lacks 9x9 blocks). Variable scalar/tensor primal and both total-flux recoveries use Numba or CuPy, qualified separately through p=6. CuPy primal assembly is fused CUDA; materialize_host_solution controls result downloads.",
    ),
    _assembly_capability(
        "diffusion-reaction",
        "numpy",
        "host",
        ("eliminate",),
        _ALL_DIFFUSION_NUMPY_TRACE_BASES,
    ),
    _assembly_capability(
        "diffusion-reaction",
        "numba",
        "host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
    ),
    _assembly_capability(
        "diffusion-reaction",
        "cupy",
        "device -> host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
        "Identity diffusion and scalar stabilization only. Accepts a QuadratureScalar source.",
    ),
    _assembly_capability(
        "diffusion-reaction",
        "raw-cuda",
        "device -> host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
        "Pure Poisson (identity diffusion, zero reaction), scalar stabilization, p=0..9; direct COO/CSR/face BSR. "
        "Accepts a QuadratureScalar source.",
    ),
    *_solve_capabilities(
        "diffusion-reaction",
        "numpy",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("penalty", "eliminate"),
        _ALL_DIFFUSION_NUMPY_TRACE_BASES,
        "Bernstein is supported without HDG postprocessing.",
    ),
    *_solve_capabilities(
        "diffusion-reaction",
        "numba",
        "host",
        {
            "scipy": "host",
            "pypardiso": "host",
            "petsc": "host",
            "cupyx": "host -> device -> host",
            "amgx": "host -> device -> host",
        },
        "host",
        ("eliminate",),
        _PRODUCTION_TRACE_BASES,
    ),
    BackendCapability(
        equation="diffusion-reaction",
        operation="solve",
        assembly_backend="cupy",
        solver_backend="amgx",
        assembly_residency="device",
        solve_residency="device",
        reconstruction_residency="device (optional host copy)",
        boundary_modes=("eliminate",),
        trace_bases=_PRODUCTION_TRACE_BASES,
        notes="Identity diffusion and scalar stabilization; HDG postprocessing may materialize reconstruction data on host.",
    ),
    BackendCapability(
        equation="diffusion-reaction",
        operation="solve",
        assembly_backend="raw-cuda",
        solver_backend="amgx",
        assembly_residency="device",
        solve_residency="device",
        reconstruction_residency="device (flux postprocessing materializes only on request)",
        boundary_modes=("eliminate",),
        trace_bases=_PRODUCTION_TRACE_BASES,
        notes=("Pure Poisson p=0..9 with CSR or face BSR, identity diffusion, zero reaction, and scalar stabilization; "
               "RT_p flux postprocessing is explicit and may materialize reconstruction data; "
               "the p+1 primal postprocess runs on the device (batched CuPy local solves)."),
    ),
    BackendCapability(
        equation="diffusion-reaction",
        operation="solve",
        assembly_backend="raw-cuda",
        solver_backend="fb-hp-mg-pcg",
        assembly_residency="device",
        solve_residency="device",
        reconstruction_residency="device (flux postprocessing materializes only on request)",
        boundary_modes=("eliminate",),
        trace_bases=("legendre-modal",),
        notes=("Native face-BSR PCG with direct p-to-zero modal multigrid for p=1..9 (kernels compiled for face "
               "block sizes 2..10; performance evidence recorded for p=4..6) and one reusable scalar-AMGX "
               "coarse hierarchy; the p+1 primal postprocess runs on the device."),
    ),
)

_CAPABILITIES_BY_KEY = {capability.key: capability for capability in BACKEND_CAPABILITIES}
if len(_CAPABILITIES_BY_KEY) != len(BACKEND_CAPABILITIES):  # pragma: no cover - import-time invariant.
    raise RuntimeError("duplicate backend capability key")


def normalize_assembly_backend(assembly_backend: str) -> AssemblyBackend:
    """Normalize ``auto`` and validate a public assembly backend name."""
    normalized = str(assembly_backend).lower()
    if normalized == "auto":
        return "numpy"
    if normalized not in _ASSEMBLY_BACKENDS:
        expected = ", ".join(repr(value) for value in (*_ASSEMBLY_BACKENDS, "auto"))
        raise ValueError(f"assembly_backend must be one of {expected}; got {assembly_backend!r}")
    return normalized  # type: ignore[return-value]


def normalize_trace_basis(trace_basis: str) -> str:
    """Normalize and validate a trace basis name."""
    normalized = str(trace_basis).replace("_", "-").lower()
    if normalized not in {"legacy-lagrange", "legendre-modal", "bernstein"}:
        raise ValueError(
            "trace_basis must be 'legacy-lagrange', 'legendre-modal', or 'bernstein'; "
            f"got {trace_basis!r}"
        )
    return normalized


def normalize_solver_backend(solver: str | None, *, cupyx_solver: str = "bicgstab") -> SolverBackend:
    """Map a public solver name to its sparse-solver backend family."""
    if solver is None or solver == "direct":
        return "scipy"
    normalized = str(solver).lower()
    if normalized.replace("_", "-") in {
        "pypardiso",
        "pardiso",
        "pypardiso-spd",
        "pardiso-spd",
    }:
        return "pypardiso"
    if normalized == "petsc":
        return "petsc"
    if normalized in {"amgx", "pyamgx"}:
        return "amgx"
    if normalized.replace("_", "-") == "fb-hp-mg-pcg":
        return "fb-hp-mg-pcg"
    if normalized == "cupyx" or normalized.startswith(("cupyx_", "cupyx-")):
        method = cupyx_solver if normalized == "cupyx" else str(solver)[6:]
        method = str(method).lower().replace("-", "_")
        if method not in _CUPYX_SOLVERS:
            raise ValueError("cupyx solver must be one of 'cg', 'bicgstab', 'cgs', or 'gmres'")
        return "cupyx"
    if str(solver).upper() in _SCIPY_ITERATIVE_SOLVERS:
        return "scipy"
    valid = ", ".join(sorted(_SCIPY_ITERATIVE_SOLVERS))
    raise ValueError(
        f"unknown global solver {solver!r}; use 'direct', PyPardiso, PETSc, Cupyx, AMGX, FB-HP-MG-PCG, "
        f"or one of the SciPy Krylov methods: {valid}"
    )


def get_backend_capability(
    equation: Equation,
    operation: Operation,
    assembly_backend: str,
    solver_backend: SolverBackend | None = None,
) -> BackendCapability:
    """Return a supported capability row or raise the stable unsupported error."""
    backend = normalize_assembly_backend(assembly_backend)
    key = (equation, operation, backend, solver_backend if operation == "solve" else None)
    capability = _CAPABILITIES_BY_KEY.get(key)
    if capability is None:
        _unsupported(
            equation,
            operation,
            backend,
            solver_backend,
            "this assembly/solve combination is not in the early-alpha support matrix",
        )
    return capability


def _unsupported(
    equation: str,
    operation: str,
    assembly_backend: str,
    solver_backend: str | None,
    reason: str,
) -> None:
    """Raise the stable unsupported-backend error with actionable context."""
    solver_part = "none" if solver_backend is None else solver_backend
    raise UnsupportedBackendConfigurationError(
        "unsupported backend configuration: "
        f"equation={equation!r}, operation={operation!r}, "
        f"assembly_backend={assembly_backend!r}, solver_backend={solver_part!r}: "
        f"{reason}. See {_CAPABILITY_DOC}."
    )


# Historical static recommendations retained for callers that request a
# recommendation without device inputs. Public solver auto assembly now
# defers to transport.pipeline_tuning; these rules do not choose its winner.
# Lowest order at which the historical policy selected TSLE-BSR (split3).
# On an RTX PRO 5000 Blackwell (117k-triangle star mesh, zero-flux transport,
# bit-identical matrices) split3 was 24% faster than fused at p=8 and 44% at
# p=9, and within 4% of it for p=4--7. Machine-specific: this is an
# FP64-limited GPU, and in FP32 fused beats split3 at every order, so recheck
# on FP64-capable GPUs against
# docs/research/solver_studies/advection_assembly_baseline_2026_10_03.md.
RAW_SPLIT3_MIN_ORDER = 8
# From this order "auto" also picks split3 when its workspace fits in
# RAW_SPLIT3_WORKSPACE_FRACTION of the available device memory. With the
# quadrature volume operator split3 assembles 8-10% faster than fused at p=6
# and p=7 on the RTX PRO 5000 (157k/80k triangles, 2026-10-14), at the cost of
# an E*(NEL^2 + NEL*NCOLS + 6*NQF) workspace (about 1.8 GB at p=6, 157k).
RAW_SPLIT3_MEMORY_AWARE_MIN_ORDER = 6
RAW_SPLIT3_WORKSPACE_FRACTION = 0.25
# From this order, on the compute capabilities below, "auto" picks the FP64
# tensorized TSLE (raw_local_assembly="tensor": cuTENSOR contractions + the
# fused batched solve on sm_90, hybridge.transport.tsle_tensor) when its inputs
# allow it and its workspace fits in RAW_TENSOR_WORKSPACE_FRACTION of the
# available memory, or needs no more than the split3 workspace that "auto"
# would otherwise take without a memory check (p >= RAW_SPLIT3_MIN_ORDER; the
# tensor stage buffers are chunked, so this holds on large meshes). On an H200
# NVL (sm_90, 2026-10-28, 117k-triangle star mesh, conflict-averaged zero-flux
# transport) it assembled in 6.6/5.9/8.7/16.7/22.4 ms at p=5/6/7/8/9 against
# 7.4/14.5/26.5/47.6/93.1 ms for the best split3 or fused launch, because its
# contractions run on the FP64 tensor cores. Other architectures keep the
# split3/fused rule until measured (on the FP64-limited RTX PRO 5000 tensor
# won only at p=8-9).
RAW_TENSOR_MIN_ORDER = 5
RAW_TENSOR_COMPUTE_CAPABILITIES = frozenset({"90"})
RAW_TENSOR_WORKSPACE_FRACTION = 0.25


def resolve_raw_local_assembly(
        raw_local_assembly: str,
        *,
        order: int,
        bsr_output: bool,
        raw_lu_mode: str | None = None,
        cache_operator: bool = False,
        split3_workspace_bytes: int | None = None,
        available_device_bytes: int | None = None,
        tensor_workspace_bytes: int | None = None,
) -> str:
    """Return the historical static recommendation without timing device inputs.

    This compatibility helper retains the recorded degree/memory policy.
    Normal solver ``"auto"`` calls defer to ``transport.pipeline_tuning``
    after preparing actual coefficients; they do not use this helper.

    ``"auto"`` selects ``"tensor"`` when the split3 requirements below hold,
    the caller supplied ``tensor_workspace_bytes`` (it does so only on a
    device in :data:`RAW_TENSOR_COMPUTE_CAPABILITIES` with tensor-compatible
    inputs, see :func:`tensor_memory_check_needed`), the order is at least
    :data:`RAW_TENSOR_MIN_ORDER`, and the workspace fits in
    :data:`RAW_TENSOR_WORKSPACE_FRACTION` of ``available_device_bytes`` or,
    from :data:`RAW_SPLIT3_MIN_ORDER`, is no larger than ``split3_workspace_bytes``.
    Otherwise it selects ``"split3"`` when its requirements hold (face-BSR
    output, cooperative LU, no operator cache) and either the order is at
    least :data:`RAW_SPLIT3_MIN_ORDER`, or it is at least
    :data:`RAW_SPLIT3_MEMORY_AWARE_MIN_ORDER` and the split3 workspace fits in
    :data:`RAW_SPLIT3_WORKSPACE_FRACTION` of ``available_device_bytes``
    (both sizes supplied by the caller, see
    ``transport.tsle_bsr.split3_memory_sizes``); ``"fused"`` otherwise.
    Explicit values pass through.
    """
    if raw_local_assembly != "auto":
        return raw_local_assembly
    if not (bsr_output and raw_lu_mode in {None, "coop"} and not cache_operator):
        return "fused"
    if int(order) >= RAW_TENSOR_MIN_ORDER and tensor_workspace_bytes is not None and (
            (available_device_bytes is not None
             and tensor_workspace_bytes <= RAW_TENSOR_WORKSPACE_FRACTION * available_device_bytes)
            or (int(order) >= RAW_SPLIT3_MIN_ORDER and split3_workspace_bytes is not None
                and tensor_workspace_bytes <= split3_workspace_bytes)):
        return "tensor"
    if int(order) >= RAW_SPLIT3_MIN_ORDER:
        return "split3"
    if (int(order) >= RAW_SPLIT3_MEMORY_AWARE_MIN_ORDER and split3_workspace_bytes is not None
            and available_device_bytes is not None
            and split3_workspace_bytes <= RAW_SPLIT3_WORKSPACE_FRACTION * available_device_bytes):
        return "split3"
    return "fused"


def split3_memory_check_needed(raw_local_assembly: str, *, order: int, bsr_output: bool,
                               raw_lu_mode: str | None = None, cache_operator: bool = False) -> bool:
    """Whether the historical static recommendation needs split3 memory sizes."""
    return (raw_local_assembly == "auto" and bsr_output and raw_lu_mode in {None, "coop"}
            and not cache_operator
            and RAW_SPLIT3_MEMORY_AWARE_MIN_ORDER <= int(order) < RAW_SPLIT3_MIN_ORDER)


def tensor_memory_check_needed(raw_local_assembly: str, *, order: int, bsr_output: bool,
                               raw_lu_mode: str | None = None, cache_operator: bool = False,
                               tensor_inputs: bool = False, compute_capability: str | None = None) -> bool:
    """Whether the historical static recommendation needs tensor memory sizes.

    ``tensor_inputs`` states that the coefficients are DG fields (no
    quadrature-point data) with the advection field in the solution basis;
    ``compute_capability`` is the device's, e.g. ``"90"``.
    """
    return (raw_local_assembly == "auto" and bsr_output and raw_lu_mode in {None, "coop"}
            and not cache_operator and tensor_inputs
            and compute_capability in RAW_TENSOR_COMPUTE_CAPABILITIES
            and int(order) >= RAW_TENSOR_MIN_ORDER)


def validate_advection_backend_configuration(
    *,
    operation: Operation,
    assembly_backend: str,
    solver: str | None,
    cupyx_solver: str,
    boundary_mode: str,
    trace_basis: str,
    trace_ordering: str,
    materialize_host_solution: bool,
    raw_local_assembly: str,
    raw_lu_mode: str | None,
    raw_matrix_format: str,
    requires_host_system: bool,
    advection_stabilization_is_default: bool,
    advection_stabilization_is_lax_friedrichs: bool = False,
    advection_stabilization_is_scaled_upwind: bool = False,
    advection_stabilization_is_conflict_averaged: bool = False,
    quadrature_coefficients: bool = False,
) -> BackendCapability:
    """Validate advection backend support before coefficient or device setup.

    ``quadrature_coefficients`` marks a advection, reaction or source given at the quadrature points
    (:mod:`hybridge.core.quadrature_coefficients`): NumPy, Numba and raw-CUDA fused/split3 accept them.
    """
    backend = normalize_assembly_backend(assembly_backend)
    basis = normalize_trace_basis(trace_basis)
    if boundary_mode not in {"penalty", "eliminate", "zero-flux"}:
        raise ValueError("boundary_mode must be 'penalty', 'eliminate', or 'zero-flux'")
    if trace_ordering not in {"none", "upwind-scc"}:
        raise ValueError("trace_ordering must be 'none' or 'upwind-scc'")
    solver_backend = None if operation == "assemble" else normalize_solver_backend(solver, cupyx_solver=cupyx_solver)
    capability = get_backend_capability("advection-reaction", operation, backend, solver_backend)
    if quadrature_coefficients and backend not in {"numpy", "numba", "raw-cuda"}:
        _unsupported(
            "advection-reaction",
            operation,
            backend,
            solver_backend,
            "quadrature-point coefficients need assembly_backend='numpy', 'numba' or 'raw-cuda'",
        )
    if boundary_mode not in capability.boundary_modes:
        _unsupported(
            "advection-reaction",
            operation,
            backend,
            solver_backend,
            f"boundary_mode={boundary_mode!r} is unsupported; choose one of {capability.boundary_modes!r}",
        )
    if basis not in capability.trace_bases:
        _unsupported(
            "advection-reaction",
            operation,
            backend,
            solver_backend,
            f"trace_basis={basis!r} is unsupported; choose one of {capability.trace_bases!r}",
        )
    if backend == "raw-cuda":
        if trace_ordering != "none":
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "raw-CUDA does not support trace_ordering; set trace_ordering='none'",
            )
        if raw_local_assembly not in {"precomputed", "fused", "split3", "tensor", "auto"}:
            raise ValueError(
                "raw_local_assembly must be 'precomputed', 'fused', 'split3', 'tensor', or 'auto'"
            )
        if quadrature_coefficients and raw_local_assembly == "precomputed":
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "quadrature-point coefficients need raw_local_assembly='fused' or 'split3'",
            )
        if quadrature_coefficients and raw_local_assembly == "tensor":
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "raw_local_assembly='tensor' supports DG coefficients only; "
                "quadrature-point coefficients need raw_local_assembly='fused' or 'split3'",
            )
        if raw_lu_mode not in {None, "safe", "coop"}:
            raise ValueError("raw_lu_mode must be None, 'safe', or 'coop'")
        raw_lu_mode = resolve_raw_lu_mode(raw_lu_mode, raw_local_assembly)
        if raw_lu_mode == "coop" and raw_local_assembly not in {"fused", "split3", "tensor", "auto"}:
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "raw_lu_mode='coop' requires raw_local_assembly='fused' or 'split3'",
            )
        if raw_local_assembly in {"split3", "tensor"} and raw_lu_mode != "coop":
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                f"raw_local_assembly={raw_local_assembly!r} requires raw_lu_mode='coop'",
            )
        if raw_matrix_format not in {"auto", "coo", "csr", "bsr"}:
            raise ValueError("raw_matrix_format must be 'auto', 'coo', 'csr', or 'bsr'")
        if boundary_mode == "zero-flux" and raw_local_assembly not in {"fused", "split3", "tensor", "auto"}:
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "zero-flux raw-CUDA assembly requires raw_local_assembly='fused' or 'split3'",
            )
        if not advection_stabilization_is_default and not (
            advection_stabilization_is_lax_friedrichs or advection_stabilization_is_scaled_upwind
            or advection_stabilization_is_conflict_averaged
        ):
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "raw-CUDA supports default upwind, ScaledUpwind, 'lax-friedrichs', or 'conflict-averaged-upwind' stabilization",
            )
        if raw_local_assembly in {"split3", "tensor"} and raw_matrix_format in {"coo", "csr"}:
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                "TSLE-BSR supports only raw_matrix_format='auto' or 'bsr'",
            )
        if raw_matrix_format in {"csr", "bsr"} and not (
            operation == "solve"
            and raw_local_assembly in {"fused", "split3", "tensor", "auto"}
            and solver_backend == "amgx"
            and not requires_host_system
        ):
            _unsupported(
                "advection-reaction",
                operation,
                backend,
                solver_backend,
                f"raw_matrix_format={raw_matrix_format!r} requires eliminated-local device AMGX "
                "and no host-system diagnostics; "
                "use raw_matrix_format='auto' or 'coo'",
            )
    return capability


def validate_advection_diffusion_backend_configuration(
    *,
    operation: Operation,
    assembly_backend: str,
    solver: str | None,
    cupyx_solver: str,
    boundary_mode: str,
    trace_basis: str,
    postprocess_mode: str,
    scalar_diffusion: bool,
) -> BackendCapability:
    """Validate stationary ADR backend support before optional-runtime setup."""
    if operation != "solve":
        _unsupported(
            "advection-diffusion-reaction", operation, assembly_backend, None,
            "the first public ADR release exposes complete solves only",
        )
    backend = normalize_assembly_backend(assembly_backend)
    basis = normalize_trace_basis(trace_basis)
    if boundary_mode != "eliminate":
        raise ValueError("stationary ADR currently requires boundary_mode='eliminate'")
    if postprocess_mode not in {"none", "primal", "flux", "both"}:
        raise ValueError("hdg_postprocess must be 'none', 'primal', 'flux', or 'both'")
    solver_backend = normalize_solver_backend(solver, cupyx_solver=cupyx_solver)
    capability = get_backend_capability(
        "advection-diffusion-reaction", operation, backend, solver_backend
    )
    if basis not in capability.trace_bases:
        _unsupported(
            "advection-diffusion-reaction", operation, backend, solver_backend,
            f"trace_basis={basis!r} is unsupported; choose one of {capability.trace_bases!r}",
        )
    return capability


def validate_diffusion_backend_configuration(
    *,
    operation: Operation,
    assembly_backend: str,
    solver: str | None,
    cupyx_solver: str,
    boundary_mode: str,
    trace_basis: str,
    local_solver_backend: str,
    raw_matrix_format: str,
    postprocess_mode: str,
    identity_diffusion: bool,
    scalar_stabilization: bool,
    allow_raw_device_solve: bool = True,
) -> BackendCapability:
    """Validate diffusion backend support before coefficient or device setup."""
    backend = normalize_assembly_backend(assembly_backend)
    basis = normalize_trace_basis(trace_basis)
    if boundary_mode not in {"penalty", "eliminate"}:
        raise ValueError("boundary_mode must be 'penalty' or 'eliminate'")
    if local_solver_backend not in {"numpy", "numba"}:
        raise ValueError("local_solver_backend must be 'numpy' or 'numba'")
    if raw_matrix_format not in {"auto", "coo", "csr", "bsr"}:
        raise ValueError("raw_matrix_format must be 'auto', 'coo', 'csr', or 'bsr'")
    if postprocess_mode not in {"none", "primal", "flux", "both"}:
        raise ValueError("hdg_postprocess must be 'none', 'primal', 'flux', or 'both'")
    solver_backend = None if operation == "assemble" else normalize_solver_backend(solver, cupyx_solver=cupyx_solver)
    if operation == "solve" and backend == "raw-cuda" and not allow_raw_device_solve:
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            "raw-CUDA solves are exposed by DiffusionReactionHDGSolver; use the reusable solver class",
        )
    capability = get_backend_capability("diffusion-reaction", operation, backend, solver_backend)
    if boundary_mode not in capability.boundary_modes:
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            f"boundary_mode={boundary_mode!r} is unsupported; choose one of {capability.boundary_modes!r}",
        )
    if basis not in capability.trace_bases:
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            f"trace_basis={basis!r} is unsupported; choose one of {capability.trace_bases!r}",
        )
    if basis == "bernstein" and postprocess_mode != "none":
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            "Bernstein trace support is qualified only with hdg_postprocess='none'",
        )
    if backend in {"cupy", "raw-cuda"} and not identity_diffusion:
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            "device assembly supports identity diffusion only",
        )
    if backend in {"cupy", "raw-cuda"} and not scalar_stabilization:
        _unsupported(
            "diffusion-reaction",
            operation,
            backend,
            solver_backend,
            "device assembly supports scalar stabilization only",
        )
    if operation == "solve" and backend == "raw-cuda":
        if raw_matrix_format not in {"auto", "csr", "bsr"}:
            _unsupported(
                "diffusion-reaction",
                operation,
                backend,
                solver_backend,
                "raw-CUDA diffusion solves require raw_matrix_format='csr' or 'bsr'",
            )
        if postprocess_mode not in {"none", "flux", "primal"}:
            _unsupported(
                "diffusion-reaction",
                operation,
                backend,
                solver_backend,
                "raw-CUDA diffusion solves support hdg_postprocess='none', 'flux' or 'primal'",
            )
    return capability


def render_backend_capability_table() -> str:
    """Render the checked-in Markdown table from the authoritative records."""
    lines = [
        "| Equation | Operation | Assembly | Sparse solve | Assembly residency | Solve residency | Reconstruction | Boundary modes | Trace bases | Curved elements | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for capability in BACKEND_CAPABILITIES:
        lines.append(
            "| "
            + " | ".join(
                (
                    capability.equation,
                    capability.operation,
                    capability.assembly_backend,
                    capability.solver_backend or "none",
                    capability.assembly_residency,
                    capability.solve_residency,
                    capability.reconstruction_residency,
                    ", ".join(capability.boundary_modes),
                    ", ".join(capability.trace_bases),
                    "yes" if capability.curved_elements else "no",
                    capability.notes or "-",
                )
            )
            + " |"
        )
    return "\n".join(lines)


__all__ = [
    "BACKEND_CAPABILITIES",
    "BackendCapability",
    "get_backend_capability",
    "normalize_assembly_backend",
    "normalize_solver_backend",
    "normalize_trace_basis",
    "render_backend_capability_table",
    "validate_advection_backend_configuration",
    "validate_advection_diffusion_backend_configuration",
    "validate_diffusion_backend_configuration",
]
