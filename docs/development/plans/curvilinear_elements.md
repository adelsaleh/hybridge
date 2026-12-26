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
