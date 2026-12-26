# Backend And Residency Capabilities

User-facing coefficient and stabilization forms are listed in
[`coefficient_stabilization_matrix.md`](coefficient_stabilization_matrix.md);
the tables below describe stage and residency combinations.

This is the authoritative early-alpha support matrix for the public
advection-reaction, advection-diffusion-reaction, and diffusion-reaction solver APIs. A listed row is a
supported assembly/solve/reconstruction combination. Backend experiments not
listed here remain research interfaces and carry no alpha compatibility
guarantee.

`host -> device -> host` means the public API assembles or owns host data,
uploads it for the sparse solve, and returns a host solution. `device -> host`
means device assembly is followed by an intentional host materialization.
`device (optional host copy)` means device data remain authoritative and are
downloaded only for an explicitly host-dependent operation. Only
rows whose active phases say `device`, or say `device (optional host copy)`
with host materialization disabled, are fully device resident.

The Python source of truth is
`hybridge.solvers.capabilities.BACKEND_CAPABILITIES`. The generated block below
is checked by `tests/test_backend_capabilities.py`.

<!-- BEGIN GENERATED CAPABILITY MATRIX -->
| Equation | Operation | Assembly | Sparse solve | Assembly residency | Solve residency | Reconstruction | Boundary modes | Trace bases | Curved elements | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| advection-reaction | assemble | numpy | none | host | none | none | penalty, eliminate | legacy-lagrange, legendre-modal | yes | Accepts quadrature-point advection, reaction and source (QuadratureVectorField, QuadratureScalar). |
| advection-reaction | assemble | numba | none | host | none | none | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | Accepts quadrature-point advection, reaction and source; they force the per-point volume operator. |
| advection-reaction | assemble | cupy | none | device (optional host copy) | none | none | penalty, eliminate | legacy-lagrange, legendre-modal | no | COO values and RHS remain on-device unless host assembly diagnostics are requested. |
| advection-reaction | assemble | raw-cuda | none | device -> host | none | none | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | Assembly-only diagnostics materialize the reduced system on the host. Quadrature-point advection, reaction and source need fused or split3 local assembly and the quadrature volume operator. |
| advection-reaction | solve | numpy | scipy | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numpy | pypardiso | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numpy | petsc | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numpy | cupyx | host | host -> device -> host | host | penalty, eliminate | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numpy | amgx | host | host -> device -> host | host | penalty, eliminate | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numba | scipy | host | host | host | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numba | pypardiso | host | host | host | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numba | petsc | host | host | host | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numba | cupyx | host | host -> device -> host | host | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | numba | amgx | host | host -> device -> host | host | penalty, eliminate, zero-flux | legacy-lagrange, legendre-modal | yes | - |
| advection-reaction | solve | cupy | scipy | device (optional host copy) | host | device (optional host copy) | penalty, eliminate | legacy-lagrange, legendre-modal | no | Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system. |
| advection-reaction | solve | cupy | pypardiso | device (optional host copy) | host | device (optional host copy) | penalty, eliminate | legacy-lagrange, legendre-modal | no | Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system. |
| advection-reaction | solve | cupy | petsc | device (optional host copy) | host | device (optional host copy) | penalty, eliminate | legacy-lagrange, legendre-modal | no | Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system. |
| advection-reaction | solve | cupy | cupyx | device (optional host copy) | device (optional host copy) | device (optional host copy) | penalty, eliminate | legacy-lagrange, legendre-modal | no | Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system. |
| advection-reaction | solve | cupy | amgx | device (optional host copy) | host -> device -> host | device (optional host copy) | penalty, eliminate | legacy-lagrange, legendre-modal | no | Cupyx stays device-native with no preconditioner, a device operator, or device ILU(1); host solvers and host ILU export materialize the trace system. |
| advection-reaction | solve | raw-cuda | scipy | device -> host | host | device (optional host copy) | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | The reduced matrix is downloaded before non-AMGX solves. |
| advection-reaction | solve | raw-cuda | pypardiso | device -> host | host | device (optional host copy) | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | The reduced matrix is downloaded before non-AMGX solves. |
| advection-reaction | solve | raw-cuda | petsc | device -> host | host | device (optional host copy) | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | The reduced matrix is downloaded before non-AMGX solves. |
| advection-reaction | solve | raw-cuda | cupyx | device -> host | host -> device -> host | device (optional host copy) | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | The reduced matrix is downloaded before non-AMGX solves. |
| advection-reaction | solve | raw-cuda | amgx | device | device | device (optional host copy) | eliminate, zero-flux | legacy-lagrange, legendre-modal | no | Direct device AMGX and compatible CuPy-to-Cupyx solves are fully device-resident. |
| advection-diffusion-reaction | solve | numpy | scipy | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numpy | pypardiso | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numpy | petsc | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numpy | cupyx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numpy | amgx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | Conservative stationary ADR; source, reaction, and beta may use different DG spaces on the same mesh; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numba | scipy | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numba | pypardiso | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numba | petsc | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numba | cupyx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | numba | amgx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | Fused prange assembly/reconstruction; variable scalar and elliptic tensor diffusion with exact structural specialization; sampled coefficient adapters permit different DG spaces; full-space/RT_p total-flux and coupled primal recovery use Numba or CuPy. |
| advection-diffusion-reaction | solve | raw-cuda | amgx | device | device | device (optional host materialization) | eliminate | legacy-lagrange, legendre-modal | no | Elliptic tensor diffusion with cooperative p=0--9 assembly/reconstruction, direct COO/CSR/face BSR and device AMGX; p=8 native BSR needs an explicit compatible preconditioner (current AMGX DILU lacks 9x9 blocks). Variable scalar/tensor primal and both total-flux recoveries use Numba or CuPy, qualified separately through p=6. CuPy primal assembly is fused CUDA; materialize_host_solution controls result downloads. |
| diffusion-reaction | assemble | numpy | none | host | none | none | eliminate | legacy-lagrange, legendre-modal, bernstein | yes | - |
| diffusion-reaction | assemble | numba | none | host | none | none | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | assemble | cupy | none | device -> host | none | none | eliminate | legacy-lagrange, legendre-modal | no | Identity diffusion and scalar stabilization only. Accepts a QuadratureScalar source. |
| diffusion-reaction | assemble | raw-cuda | none | device -> host | none | none | eliminate | legacy-lagrange, legendre-modal | no | Pure Poisson (identity diffusion, zero reaction), scalar stabilization, p=0..9; direct COO/CSR/face BSR. Accepts a QuadratureScalar source. |
| diffusion-reaction | solve | numpy | scipy | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal, bernstein | yes | Bernstein is supported without HDG postprocessing. |
| diffusion-reaction | solve | numpy | pypardiso | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal, bernstein | yes | Bernstein is supported without HDG postprocessing. |
| diffusion-reaction | solve | numpy | petsc | host | host | host | penalty, eliminate | legacy-lagrange, legendre-modal, bernstein | yes | Bernstein is supported without HDG postprocessing. |
| diffusion-reaction | solve | numpy | cupyx | host | host -> device -> host | host | penalty, eliminate | legacy-lagrange, legendre-modal, bernstein | yes | Bernstein is supported without HDG postprocessing. |
| diffusion-reaction | solve | numpy | amgx | host | host -> device -> host | host | penalty, eliminate | legacy-lagrange, legendre-modal, bernstein | yes | Bernstein is supported without HDG postprocessing. |
| diffusion-reaction | solve | numba | scipy | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | solve | numba | pypardiso | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | solve | numba | petsc | host | host | host | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | solve | numba | cupyx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | solve | numba | amgx | host | host -> device -> host | host | eliminate | legacy-lagrange, legendre-modal | yes | - |
| diffusion-reaction | solve | cupy | amgx | device | device | device (optional host copy) | eliminate | legacy-lagrange, legendre-modal | no | Identity diffusion and scalar stabilization; HDG postprocessing may materialize reconstruction data on host. |
| diffusion-reaction | solve | raw-cuda | amgx | device | device | device (flux postprocessing materializes only on request) | eliminate | legacy-lagrange, legendre-modal | no | Pure Poisson p=0..9 with CSR or face BSR, identity diffusion, zero reaction, and scalar stabilization; RT_p flux postprocessing is explicit and may materialize reconstruction data; the p+1 primal postprocess runs on the device (batched CuPy local solves). |
| diffusion-reaction | solve | raw-cuda | fb-hp-mg-pcg | device | device | device (flux postprocessing materializes only on request) | eliminate | legendre-modal | no | Native face-BSR PCG with direct p-to-zero modal multigrid for p=1..9 (kernels compiled for face block sizes 2..10; performance evidence recorded for p=4..6) and one reusable scalar-AMGX coarse hierarchy; the p+1 primal postprocess runs on the device. |
<!-- END GENERATED CAPABILITY MATRIX -->

## Curved Elements

A mesh has curved edges if it is built with `curved=True` or by
`follow_curves(mesh, curves)`:

- `gmsh_disc_mesh`, `gmsh_annulus_mesh` and `gmsh_vane_anode_mesh` follow
  their circular walls, interfaces and fillets exactly;
- `gmsh_smooth_star_mesh` and `gmsh_geo_mesh` (CAD boundaries) use polynomial
  edges of degree `curve_degree` (default 4), with geometric error
  `O(h^(curve_degree+1))`. Use `curve_degree >= p+1`: a lower degree limits the
  flux and closed-wall transport to the rate `curve_degree + 1/2`.

A mesh is rejected with an error when an element map is not invertible, for
example where the mesh is coarser than a sharp feature of the wall.

Such a mesh is accepted by the rows marked `yes`. Every other row raises
`NotImplementedError` and names the operation. Projection, norms, errors,
transfer between meshes, point evaluation, raster images and mesh overlays
support curved elements on the host. Continuous Galerkin Poisson, the HDG Gram
matrices, the positivity projection, the guiding-center diagnostics, adaptivity
and all device arrays do not yet, and raise. Three restrictions hold for the
supported solves:

- diffusion-reaction solves need `boundary_mode="eliminate"` and a production
  trace basis;
- flux recovery needs `flux_postprocess_space="RT_projection"`; the default
  `l2_closest` raises, because its distance would be measured on the straight
  parent triangles;
- the returned flux is stored on the parent triangles. `values()`,
  `values_at_ref()` and the error functions return physical values; code that
  needs Cartesian coefficient arrays raises.

## Enforcement

Unsupported rows raise
`hybridge.runtime.errors.UnsupportedBackendConfigurationError`, a stable subclass of
`NotImplementedError`. The message identifies the equation, operation,
assembly backend, sparse-solver family, reason, and this document. Invalid
option values and unknown solver names remain `ValueError`.

Preflight runs before coefficient sampling, local assembly, optional-backend
imports, raw-CUDA launch selection, and sparse-solver setup. Optional runtime
availability is checked later only for a supported row that actually needs that
runtime.

## Executable Contract Evidence

- Every published solve row is constructed through its reusable solver class in
  `tests/test_backend_capabilities.py`; this is configuration coverage, not
  optional-runtime numerical parity.
- NumPy and Numba reusable advection/diffusion solves exercise per-call initial
  guesses, true physical residuals, and documented cache invalidation/reuse.
- The GPU release lane asserts one host-matrix upload and one solution download
  for host-assembled Cupyx, and zero `cp.asnumpy` full-array downloads for
  raw-CUDA advection/diffusion CSR-to-AMGX and compatible CuPy-to-Cupyx
  advection solves without host materialization.

## Important Limits

- CuPy advection reconstructs directly from a device trace and returns
  `field_device`/`trace_device`; host `field`/`trace` copies are made only when
  `materialize_host_solution=True`. Local inverses and element-boundary blocks
  are recomputed for reconstruction and retained only when explicitly cached.
- CuPy hands device COO/RHS directly to Cupyx with no preconditioner, an
  existing device operator, or device ILU(1). Host solvers, host ILU export,
  matrix diagnostics, and `materialize_host_system=True` intentionally
  materialize the trace system.
- Raw-CUDA advection with non-AMGX sparse solvers downloads the reduced system;
  Cupyx then uploads it again. This is supported mixed residency, not a direct
  device pipeline.
- Raw-CUDA advection with `boundary_mode="zero-flux"` requires eliminated-local
  assembly: `"fused"`, `"split3"`, compatible `"tensor"`, or `"auto"`.
  Eligible automatic face-BSR calls calibrate equivalent pipelines with fixed
  numerical settings. Split3/tensor require cooperative LU semantics and face
  BSR; tensor currently requires same-space DG coefficients. The
  [architecture policy](../development/architecture_tuning.md) distinguishes
  current qualification from historical high-order experimental results.
- Raw-CUDA diffusion full solves are exposed through
  `DiffusionReactionHDGSolver` with direct device CSR/BSR solver handoff.
  Flux-only `RT_projection` and `l2_closest` recovery can keep local fields and
  traces resident; compatible recovery data survive scalar tau-only retries.
  See the [recovery cache contract](../backends/raw_cuda.md#flux-only-recovery-and-scalar-tau-retries).
- Diffusion flux postprocessing offers host-Numba
  `l2_closest` and `RT_projection` paths plus batched CuPy
  `RT_projection`. CuPy RT recovery currently materializes reconstructed
  element data on the host and uploads its moment batches. The dedicated
  raw-CUDA flux-only path uses resident data and cached reference lifts.
- Diffusion `assemble_global_matrix()` always returns host arrays, including
  when CuPy or raw-CUDA performed the assembly.
- Numba diffusion uses eliminated boundary trace degrees of freedom. Request
  `boundary_mode="eliminate"` explicitly.
- The two production trace bases are `legacy-lagrange` and `legendre-modal`.
  NumPy diffusion additionally has a bounded Bernstein solve/assembly contract
  without HDG postprocessing.
  Bernstein is not a beta production requirement, so no Numba or raw-CUDA
  expansion is planned for beta; the existing bounded NumPy contract remains
  supported and broader work can be reconsidered from user demand.

The low-level tensor ADR operator additionally exposes assembly-only COO/direct
CSR/direct BSR and full-trace reconstruction, with graph metadata and phase
timings. Complete raw-CUDA tensor solves support all four postprocessing modes;
`raw_matrix_format="bsr"` keeps face blocks through the native AMGX solve.
See [raw CUDA tensor ADR](../backends/raw_cuda.md#tensor-adr-assembly-and-reconstruction).
