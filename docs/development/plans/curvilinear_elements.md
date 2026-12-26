# Curvilinear Elements With Exact Circular Boundaries

Date: 2026-12-26. Requested by the user. Status and remaining work are tracked in `TODO.md`,
"Mesh Geometry And Curvilinear Elements".

## Goal

HYBRIDGE solves HDG problems on affine triangles only. A curved wall is therefore a polygon, and
the gap between polygon and wall (`h²/8R` on a circle of radius `R`) limits the error to `O(h²)`
for every degree `p`. No curve information survives meshing: the Gmsh builders request
first-order elements and keep nodes and triangles only.

This plan adds triangles that follow curved boundaries. Meshes of the disk, the annulus and the
magnetron walls become exact; other curves are followed to a chosen order. The target rates are
`p+1` for `u` and `q`, and `p+2` after postprocessing. Results on straight-sided meshes do not
change.

The host backends (vectorized NumPy and multithreaded Numba) come first, then CuPy and CUDA.

## Geometry

A curved mesh is the present straight-sided `DGMesh` plus an optional `CurvedGeometry`, which
gives each curved edge a boundary curve and its parameter interval. Only the elements that own a
curved edge are non-affine.

**Curves.** Circle and ellipse arcs are exact and parametrized uniformly in angle, so the length
element of a circular edge is a constant multiple of the chord's. Other curves use a polynomial of
degree `q` per edge, interpolated at `q+1` Gauss-Lobatto points, with geometric error
`O(h^(q+1))`.

**Element map.** Edge `f` runs from vertex `a` to vertex `b` in the direction of `mesh.edges`,
with `t` in `[-1, 1]`. With barycentric coordinates `λ` and curve `c_f(t)`:

```text
F_K(ξ) = Σ_i λ_i x_i  +  Σ_{curved f} λ_a λ_b E_f(λ_b − λ_a)
E_f(t) = 4 [ c_f(t) − ((1−t)/2 x_a + (1+t)/2 x_b) ] / (1 − t²)
```

On edge `f`, `λ_a λ_b = (1−t²)/4`, so `F_K = c_f(t)` exactly. On the other edges the added term
vanishes, so the neighbours stay affine. Two or three curved edges add their terms.

For a circular arc of half angle `α`, with `a = (1+t)/2`, `b = (1−t)/2` and `sinc x = sin x / x`,
`E_f` needs no division by `1 − t²`:

```text
radial part      2 R α² sinc(α a) sinc(α b)
tangential part  2 R α [ sinc(α a) cos(α b) − cos(α a) sinc(α b) ]
```

An ellipse is the image of the unit circle by a linear map, which acts on `E_f` directly. For a
polynomial edge `E_f` is a polynomial of degree `q − 2`.

The `k`-th reference derivatives of `F_K` are then `O(h^k)`, the condition under which mapped
polynomials keep the optimal interpolation order (Ciarlet and Raviart 1972; Bernardi 1989).

## Spaces and bases

| Unknown | Space on a curved element `K = F_K(K^)` | Basis |
|---|---|---|
| `u`, postprocessed `u*` | `w^ ∘ F_K⁻¹`, `w^` in `P_p(K^)` (`P_(p+1)` for `u*`) | present `DGSpace` bases |
| flux `q` | `(1/J) DF_K v^ ∘ F_K⁻¹`, `v^` in `[P_p(K^)]²` (contravariant Piola map) | same, two components |
| trace | `P_p` in the edge parameter `t` | `legendre-modal`, `legacy-lagrange` |
| geometry | exact arcs, otherwise degree `q` per edge | closed form, Lobatto-Lagrange |

On affine elements these are the present spaces.

- **Polynomials on the reference triangle, not in `x, y`.** Cartesian polynomials (the choice of
  Sevilla and Huerta, HDG-NEFEM) need basis tables of their own on every curved element, and their
  restriction to a curved face is not in the trace space. The mapped space keeps every reference
  table.
- **Piola map for the flux.** `q·n ds` is then a polynomial of degree `p` on every face, so the
  numerical flux stays in the trace space, and the divergence and gradient blocks do not change.
- **Exact arcs.** The elements cover the disk, wall points lie on the circle to rounding, and a
  tangential velocity has zero normal flux at every wall quadrature point.

## Coefficients in the parent triangle

A curved element is algebraically its straight parent triangle with modified coefficients. Let `G`
be the Jacobian matrix of the map from the parent triangle to the curved element, `g = det G`, and
`s` the ratio of the curved to the straight length element on a face.

| Quantity | Value passed to the kernels, on curved elements only |
|---|---|
| inverse diffusion `κ⁻¹` | `(1/g) Gᵀ κ⁻¹ G` |
| reaction `r`, source `f` | `g r`, `g f` |
| velocity `β`: volume, face | `g G⁻¹ β`, `s β·n` with the true normal `n` |
| stabilization `τ` | `s τ` (constant along a circular edge if `τ` is) |
| Dirichlet data | sampled on the curve |

The ADR kernels (NumPy, Numba, raw CUDA) and the transport kernels (NumPy, Numba, raw CUDA
`fused` and `split3`) already take these values at quadrature points, and the ADR kernels choose
the diffusion algebra per element. Their derivative tables, trace couplings, numbering and
sparsity do not change. The Poisson kernels need a face-constant `τ` and a projected `κ⁻¹`
(Numba), or `κ = 1` (CuPy, raw CUDA); on the host, curved Poisson problems use the ADR element
routine at `β = 0`.

Users give and receive physical quantities. The flux of a curved solve is stored in the parent
frame and marked as such; the evaluation helpers return `(1/g) G q~`.

**No silent affine results.** Every public entry that has not been converted calls
`require_affine(mesh, what)`, which raises on a curved mesh.

## Points that need care

- `(K, nq)` arrays are read as coefficients when `nq = nel` (`p = 1, 2`), so the metric is applied
  to prepared tables, never through public array inputs.
- `MKrf_inv` cancels a constant Jacobian in `DGSpace.project_callable`, `core/projection.py` and
  `core/transfer.py`. Curved elements need their own mass factor.
- Straight edge points are rebuilt from vertices in `DGTraceSpace.boundary_coefficients`,
  `core/field_ops.py`, `hdg/condensation.py`, `mixed/cupy.py` and `diagnostics/errors.py`.
- The postprocessing space has its own quadrature rule, so metric tables are evaluated on demand at
  any reference points.
- `mixed/postprocess/flux_recovery.py` takes `normal_measure` from the first element only.
- `transport/tuning_sample.py` rebuilds a `DGMesh` and would drop the geometry.
- A constant `κ` becomes a table for the whole mesh once one element is curved. Compact tables
  follow if the timings of stages C and E show that this matters.

## Stages

Each stage is finished and reported before the next starts.

1. **Stage A: curves and element maps.** Checks:
   - wall points lie on the circle, and the area and perimeter of the disk are exact to rounding;
   - the Jacobian is positive, and a mesh that violates this is rejected with a clear error;
   - `∮ n ds = 0` on every element and `g G⁻ᵀ n^ = s n` on every face;
   - both sides of a shared curved edge see bitwise equal points;
   - reference derivatives of order `k` scale as `h^k`;
   - an edge declared curved with a straight curve gives the affine map.
2. **Stage B: meshes, spaces and norms.** Optional geometry in `DGMesh`, the disk and annulus
   builders and the mesh cache; curved points, masses, norms, integrals, gradients, projection and
   error norms. Checks: integrals of smooth functions converge spectrally in the quadrature rule,
   the projection of a constant is exact, existing results are unchanged without geometry.
3. **Stage C: mixed HDG through the ADR path**, Poisson being `β = 0`. Checks on the disk with
   `u = cos(π r²/2)` and the wall value 0, and on the annulus with `ln(r/a)/ln(b/a)`: rates of
   `p+1` for `u` and `q`, `p = 1..6`, while the affine mesh stays at 2 for `p >= 2`; NumPy and
   Numba agree; zero curvature reproduces the affine blocks.
4. **Stage D: the public Poisson solver and postprocessing.** Checks: the condensed matrix is
   symmetric and definite, `u*` converges at rate `p+2`, and the time against the affine kernel is
   recorded.
5. **Stage E: transport and the explicit residual.** Checks: a rigid rotation has zero normal flux
   on the wall of the disk, a steady closed-wall problem converges at rate `p+1`, and its discrete
   mass balance holds to rounding.
6. **Stage F: general curves, plots and point location.** Polynomial edges, curves read from Gmsh
   CAD, the smooth star, the magnetron walls and fillets; curved boundary and mesh lines in plots;
   point location on curved elements. Check: geometric error `O(h^(q+1))`.
7. **Stage G: devices.** CuPy mirrors, ADR raw CUDA, transport `fused` and `split3`, and the raw
   CUDA Poisson solver with replaced blocks on the curved elements. Started after a review of the
   host results. Checks: agreement with Numba, unchanged throughput on affine elements.
8. **Stage H: continuous Galerkin Poisson.** Checks: rate `k+1` on the disk, agreement with HDG.
9. **Stage I: adaptivity and reference documentation.** Projection of points onto the curves, and
   curve identifiers kept by remeshing.

Stages D and E touch sibling packages and can proceed in parallel after stage C.

## Verification

Errors are measured against exact solutions in `L2(Ω)` over the exact domain, with `2p+2` points
per direction. Wall data are constants or functions defined on the true wall, so that the affine
mesh shows its `O(h²)` limit. A manufactured solution sampled on the chords has no geometric error
and cannot show it.

Open points settled by measurement: the rate `p+2` of `u*` on curved elements, the default volume
rule on curved meshes (degree `2p` or `2p+2`), and the cost of the pointwise coefficient paths.

## Results of the host stages

Stages A to F were finished on 2026-12-26. Stages G to I start after the review of these results.

**Rates.** Poisson on the unit disk, `u = cos(π r²/2)`, wall value 0, public solver with
`assembly_backend="numba"`; errors in `L2(Ω)` with at least `2p+2` points per direction. Columns:
errors on the finest curved mesh, last rates on curved and on straight-sided meshes.

| `p` | elements | `u` | `q` | `u*` | rates curved `u`, `q`, `u*` | rates straight `u`, `q`, `u*` |
|---|---|---|---|---|---|---|
| 1 | 3456 | 9.30e-4 | 1.64e-3 | 1.10e-5 | 1.97, 2.00, 3.07 | 1.99, 1.99, 2.01 |
| 2 | 3456 | 2.33e-5 | 4.02e-5 | 1.67e-7 | 3.01, 3.00, 4.01 | 2.00, 1.50, 2.00 |
| 3 | 3456 | 2.84e-7 | 4.73e-7 | 1.66e-9 | 4.05, 4.02, 5.02 | 2.01, 1.50, 2.01 |
| 4 | 1536 | 1.58e-8 | 2.94e-8 | 1.28e-10 | 4.95, 4.96, 5.97 | 2.01, 1.49, 2.01 |
| 5 | 1536 | 4.17e-10 | 7.61e-10 | 2.84e-12 | 6.01, 6.01, 7.00 | 2.01, 1.49, 2.01 |
| 6 | 864 | 5.28e-11 | 9.37e-11 | 4.42e-13 | 7.15, 7.10, 8.05 | 2.01, 1.49, 2.01 |

Steady transport by a rigid rotation with closed wall gives last rates 2.02, 3.10, 4.33, 5.43, 6.49
and 7.41 for `p = 1..6`; straight-sided meshes stay between 1.47 and 1.51. The flux through the
wall is below 1e-13 on curved meshes and above 1e-2 on the polygon.

**Time.** 21,600 elements, 360 of them curved, 16 threads, milliseconds as affine kernel / curved
path.

| Operation | `p = 2` | `p = 4` | `p = 6` |
|---|---|---|---|
| Poisson trace assembly | 24 / 11 | 67 / 99 | 172 / 335 |
| Poisson reconstruction | 4 / 17 | 23 / 97 | 114 / 307 |
| transport trace assembly | 31.5 / 22.3 | 78.2 / 83.0 | 134.8 / 156.6 |
| transport reconstruction | 4.7 / 14.7 | 23.8 / 35.3 | 94.3 / 96.9 |

The curved Poisson path also prepares its coefficients in 22 to 39 ms.

**Memory.** On 86,400 elements with 720 curved, the geometry takes 1.9 MB beside 34 MB of mesh
arrays. The pointwise diffusion tensor of the whole mesh takes 44 MB for `p = 4` and 91 MB for
`p = 6`.

**Differences from the plan.**

- The cache of straight-sided meshes keeps its version. Cache files of curved CAD meshes hold two
  extra arrays.
- `BACKEND_CAPABILITIES` got its column for curved elements in stage D.
- Flux recovery supports `RT_projection` only; `l2_closest` would measure distance on the parent
  triangles and raises.
- A corner between two wall edges that meet at a flat angle is split by exchanging an edge with the
  neighbour. Where this is impossible the mesh is rejected. The ITER wall has no such corner and was
  accepted at every size tried, `h = 0.05` to `0.8`.

**Open points, settled.** `u*` converges at rate `p+2`, and the default volume rule is sufficient for
all rates above. The pointwise tables cost up to a factor 4.3 in reconstruction, so compact tables
are listed in `TODO.md`.

## Verification of fluxes and normals

Done on 2026-12-26 for the host paths, after the results above, in `tests/test_curved_fluxes.py`.

**Method.** `tests/curved_reference.py` evaluates the HDG equations of a computed solution directly on
the curved elements: gradients `DF⁻ᵀ ∇φ`, flux `DF q / J`, `dx = J dξ`, and on every face the normal and
the length element from the tangent `DF t`. It uses no normals, length ratios, orientation flags or
parent-triangle formulas of the package, and pairs the two sides of an edge by their end vertices. The
meshes are the disk, an ellipse, a star with polynomial edges and an annulus. The last three contain a
curved interface. Their nodes and elements are renumbered, the vertices of each element are rotated,
and half of the elements are listed clockwise.

**Equations.** Largest residual divided by its largest term, over all solves. The limit set before the
runs was 1e-10.

| Path, NumPy and Numba | solves | element equations | transmission | balance per element | recoveries |
|---|---|---|---|---|---|
| transport | 520 | 1.1e-13 | 5.4e-14 | 6.3e-13 | |
| advection-diffusion-reaction | 128 | 1.7e-14 | 2.2e-14 | 1.9e-13 | 1.8e-14 |
| Poisson solver | 96 | 5.2e-14 | 1.9e-14 | 4.1e-13 | 1.4e-15 |
| explicit transport residual | 32 | 1.1e-15 | 9.8e-16 | 1.4e-15 | |

The cases combine every boundary mode, every stabilization, both trace bases, coefficients as DG fields
and at the quadrature points, and scalar, symmetric, full and variable diffusion. Some velocities jump
between elements, with outflow on both sides of an edge. The flux through the wall balances sources and
reaction on the whole domain to 4.1e-15.

The tests notice planted errors: no length ratio, the ratio applied twice or in reversed point order,
normals of the chord, no Jacobian. The reversed order shows only on the ellipse and the star, where the
ratio varies along an edge; the earlier tests used circles.

**Normals and lengths.** They agree with the element map to 1e-13, close every element
(`∮ x·n ds = 2|K|`) and point outward on the concave wall. Both sides of an interface give identical
values at points that are symmetric to the last bit. The Gauss-Lobatto points of the package are
symmetric to 3e-15 only, also on straight meshes. Every function that computes `β·n` gives the same
values, and stabilization laws receive the normal of the curve.

**Audit.** 56 files read mesh geometry. Every host use belongs to one of three classes.

| Class | Where |
|---|---|
| evaluates the curved geometry | `core/` (mesh, spaces, projection, masses, transfer, coefficients), `hdg/coefficients.py`, stiffness in `hdg/matrices.py`, `mixed/coefficients.py`, `mixed/stabilization.py`, `mixed/postprocess/`, `transport/residual.py`, `diagnostics/errors.py`, `io/raster.py` |
| parent triangle with converted coefficients | `mixed/adr_*.py`, `solvers/diffusion_curved.py`, `solvers/advection_host.py`, `transport/numba.py`, `transport/local_numpy.py`, masses and faces in `hdg/matrices.py` |
| raises | continuous Galerkin, Gram matrices, positivity, guiding-center and band diagnostics, adaptivity, the Poisson kernels of `mixed/numba.py`, and every device array through `core/device.py` |

The length ratio `s` enters each path once: in `mixed/adr_preparation.py`, `transport/curved.py`,
`solvers/advection_host.py`, `transport/residual.py` (after conflict averaging),
`mixed/postprocess/flux.py` and `total_flux.py`. The functions of `hdg/matrices.py` expect values that
contain it; the `*_from_normal_flux` functions of `transport/local_numpy.py` multiply by it.

**Defects found and fixed.** None of them changed a solution or a rate reported above: 120,576 arrays
of small transport, ADR and Poisson solves (matrices, right-hand sides, fields, fluxes; straight and
curved meshes) are bitwise equal to those of commit 141a23a, apart from the matrices of the first item.

- With conflict averaging, the local matrices returned by the Numba transport assembly used `τ − β·n`
  with the velocity before averaging, also on straight meshes. The entries differed by up to 23 %. The
  trace system and the reconstruction do not read them.
- A flow along a curved interface, given at the quadrature points, had `β·n` of the size of rounding
  instead of zero. The global solves were not affected, but the explicit residual took the faces for
  active ones of deficient rank and raised. `DGMesh.normal_component` now sets values below
  `16 ε |β|` on curved faces to zero, for every function that computes `β·n`.
- `stiffness_mats` and `scalar_volume_residual` used gradients of the parent triangle.
- The mixed local matrices with one stabilization value per face, and two parts of the device recovery,
  had no guard. They now raise on curved meshes.

**Constant state.** `u = 1` in a uniform flow is not reproduced to rounding on circular and elliptic
edges, because the metric of an arc is no polynomial. Largest error on meshes of 96, 384 and 1536
elements:

| Mesh | `p` | default rule | rate | `volume_degree=2p+2` |
|---|---|---|---|---|
| ellipse | 1 | 4.3e-4, 5.2e-5, 6.5e-6 | 3 | 5.6e-4, 6.8e-5, 8.8e-6 |
| ellipse | 2 | 5.0e-6, 3.4e-7, 2.1e-8 | 4 | 1.7e-8, 2.7e-10, 4.3e-12 |
| ellipse | 3 | 2.8e-8, 1.1e-9, 3.4e-11 | 5 | 6.2e-11, 5.9e-13, 1.8e-14 |
| ellipse | 4 | 5.7e-9, 9.0e-11, 1.4e-12 | 6 | 5.9e-13, 4.9e-14, 4.6e-14 |

The error is one order smaller than that of the scheme, so the default rule stays. Polynomial edges of
degree up to `p+2` keep the constant to rounding.

**Rates.** On the ellipse with a symmetric diffusion tensor, `u`, `q` and the total flux in `RT_p`
converge at rate `p+1` or better and `u*` at `p+2` or better, `p = 1..4`. Transport through a curved
interface where the reaction jumps reaches `p+1` with arcs and 2 with chords.

**Degree of polynomial edges.** With data on the true wall, edges of degree `q` limit the rates to `q+1/2`
for the flux and for transport along a closed wall, and to `q+3/2` for `u` and `u*` with a wall
value. The table shows the last rates for `p = 4`. Optimal rates of all quantities need `q ≥ p+1`; the
mesh builders use 4 unless told otherwise.

| `q` | closed-wall transport | `u` | flux | `u*` |
|---|---|---|---|---|
| 1 (straight) | 1.54 | 2.01 | 1.52 | 2.01 |
| 2 | 2.49 | 3.53 | 2.48 | 3.53 |
| 3 | 3.48 | 4.46 | 3.52 | 4.47 |
| 4 | 4.47 | 5.49 | 4.46 | 5.48 |
| 5 | 5.52 | 5.46 | 5.49 | 6.39 |

## References

- Gordon, Hall, *Transfinite element methods: blending-function interpolation over arbitrary
  curved element domains*, Numer. Math. 21 (1973).
- Ciarlet, Raviart, *Interpolation theory over curved elements, with applications to finite element
  methods*, Comput. Methods Appl. Mech. Engrg. 1 (1972).
- Bernardi, *Optimal finite-element interpolation on curved domains*, SIAM J. Numer. Anal. 26
  (1989), DOI 10.1137/0726068.
- Cockburn, Qiu, Shi, *Superconvergent HDG methods on isoparametric elements for second-order
  elliptic problems*, SIAM J. Numer. Anal. 50 (2012), DOI 10.1137/110840790.
- Sevilla, Huerta, *HDG-NEFEM with degree adaptivity for Stokes flows*, J. Sci. Comput. (2018),
  DOI 10.1007/s10915-018-0657-2.
