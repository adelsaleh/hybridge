"""Mixed HDG on curved elements (plan ``curvilinear_elements.md``, stages C and D)."""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import annulus_arrays, disk_arrays
from hybridge.core.curved_geometry import CurvedEdges
from hybridge.core.curves import CircleCurve, EllipseCurve, SegmentCurve
from hybridge.core.mesh import DGMesh, follow_curves, rectangle_mesh
from hybridge.core.projection import l2_from_values
from hybridge.core.space import DGSpace
from hybridge.diagnostics.errors import evaluate_scalar_error, evaluate_vector_error
from hybridge.hdg.metric import pull_back_inverse_diffusion, pull_back_velocity, volume_metric
from hybridge.mixed.coefficients import normal_diffusivity_on_faces
from hybridge.mixed.stabilization import mesh_domain_measures
from hybridge.solvers.advection_diffusion_reaction import solve_advection_diffusion_reaction_hdg
from hybridge.solvers.advection_reaction import AdvectionReactionHDGSolver
from hybridge.solvers.capabilities import BACKEND_CAPABILITIES
from hybridge.solvers.diffusion_reaction import DiffusionReactionHDGSolver, solve_diffusion_reaction_hdg

pytest.importorskip("numba")
UNIT = CircleCurve((0.0, 0.0), 1.0)
OPTIONS = dict(solver="pypardiso", solver_rtol=1.0e-11, hdg_postprocess="none", verbose=False,
               assembly_backend="numba")


def _disk(rings=3, *, curved=True):
    """Unit disk, with wall elements on the circle or on its chords."""
    mesh = DGMesh(*disk_arrays(rings))
    return follow_curves(mesh, [UNIT]) if curved else mesh


def _poisson(space, source, *, boundary=0.0, diffusion=1.0, **options):
    """Solve ``-div(diffusion grad u) = source`` with constant wall values."""
    still = space.vector_field([space.zeros(), space.zeros()])
    return solve_advection_diffusion_reaction_hdg(
        source, still, 0.0, boundary, space, diffusion=diffusion, **{**OPTIONS, **options})


def _disk_solution(x, y):
    """``cos(pi r^2 / 2)``, zero on the unit circle only."""
    return np.cos(0.5 * np.pi * (x**2 + y**2))


def _disk_flux(x, y):
    """``-grad`` of :func:`_disk_solution`."""
    scale = np.pi * np.sin(0.5 * np.pi * (x**2 + y**2))
    return scale * x, scale * y


def _disk_source(x, y):
    """``-laplace`` of :func:`_disk_solution`."""
    r2 = x**2 + y**2
    return 2.0 * np.pi * np.sin(0.5 * np.pi * r2) + np.pi**2 * r2 * np.cos(0.5 * np.pi * r2)


def _errors(result, solution, flux, order):
    """L2 errors of the solution and flux over the domain, with ``2p+2`` points per direction."""
    points = 2 * order + 2
    return (evaluate_scalar_error(result.field, solution, volume_quad_1d=points).metrics.l2,
            evaluate_vector_error(result.flux, flux, volume_quad_1d=points).metrics.l2)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
def test_poisson_on_the_disk_converges_at_optimal_rate(order):
    """Curved elements reach the rate ``p+1``; straight ones stop at 2 for ``u`` and 1.5 for ``q``."""
    refinements = (4, 8) if order > 3 else (6, 12)
    rates = {}
    for curved in (True, False):
        errors = [_errors(_poisson(DGSpace(_disk(rings, curved=curved), order, basis_type="dub_orth"), _disk_source),
                          _disk_solution, _disk_flux, order) for rings in refinements]
        rates[curved] = np.log2(np.divide(*errors))
    assert np.all(rates[True] > order + 0.6), rates
    if order >= 2:
        assert np.all(rates[False] < 2.1), rates


@pytest.mark.parametrize("order", [2, 4])
def test_two_materials_in_an_annulus(order):
    """Both walls and the interface between two diffusivities are circles."""
    inner, middle, outer = 0.5, 0.75, 1.0
    low, high = 1.0, 5.0
    total = np.log(middle / inner) / low + np.log(outer / middle) / high

    def diffusivity(x, y):
        """Piecewise constant diffusivity."""
        return np.where(np.hypot(x, y) < middle, low, high)

    def solution(x, y):
        """Radial potential with values 0 and 1 on the walls."""
        r = np.hypot(x, y)
        return np.where(r < middle, np.log(r / inner) / low, np.log(middle / inner) / low + np.log(r / middle) / high) / total

    def flux(x, y):
        """Radial flux, continuous across the interface."""
        return tuple(-component / (x**2 + y**2) / total for component in (x, y))

    def wall(x, y):
        """Wall value 0 inside and 1 outside."""
        return np.where(np.hypot(x, y) < middle, 0.0, 1.0)

    curves = [CircleCurve((0.0, 0.0), radius) for radius in (inner, middle, outer)]
    errors = []
    for level in (2, 4):
        mesh = follow_curves(DGMesh(*annulus_arrays(2 * level, 16 * level, inner=inner, outer=outer)),
                             curves, interior=True)
        assert np.any(np.isin(mesh.geometry.edge_ids, mesh.int_edges_inds))
        space = DGSpace(mesh, order, basis_type="dub_orth")
        # Element-side values are unambiguous at volume points; the constant tau avoids sampling on the interface.
        result = _poisson(space, space.zeros(), boundary=wall, diffusion=diffusivity, diffusion_stabilization=4.0)
        errors.append(_errors(result, solution, flux, order))
    assert np.all(np.log2(np.divide(*errors)) > order + 0.6), errors


@pytest.mark.parametrize("trace_basis", ["legacy-lagrange", "legendre-modal"])
@pytest.mark.parametrize("case", ["scalar", "symmetric", "full", "variable"])
def test_numpy_and_numba_agree(trace_basis, case):
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    diffusion = {"scalar": 0.7, "symmetric": np.array([[1.0, 0.3], [0.3, 2.0]]),
                 "full": np.array([[1.0, 0.5], [-0.2, 2.0]]),
                 "variable": (lambda x, y: 1.0 + x**2, lambda x, y: 0.2 * y, lambda x, y: 1.5 + 0.1 * x)}[case]
    beta = space.vector_field([space.project_callable(lambda x, y: -y + 0.3), space.project_callable(lambda x, y: x)])
    results = [solve_advection_diffusion_reaction_hdg(
        lambda x, y: np.exp(x) + y, beta, lambda x, y: 1.0 + x**2, lambda x, y: np.sin(x) + y, space,
        **{**OPTIONS, "assembly_backend": backend}, diffusion=diffusion, trace_basis=trace_basis)
        for backend in ("numpy", "numba")]
    for name in ("field", "flux", "total_flux"):
        left, right = (getattr(result, name).values() for result in results)
        np.testing.assert_allclose(left, right, atol=1.0e-11, err_msg=name)


def test_zero_curvature_reproduces_the_affine_solution():
    affine = rectangle_mesh(3, 2, xlim=(0.0, 1.5), ylim=(-0.5, 0.5))
    corners = [(0.0, -0.5), (1.5, -0.5), (1.5, 0.5), (0.0, 0.5)]
    sides = [SegmentCurve(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    curved = DGMesh(affine.node_coords, affine.triangles,
                    CurvedEdges.along(sides, affine.node_coords, affine.edges[affine.bnd_edges_inds]))
    results = []
    for mesh in (affine, curved):
        space = DGSpace(mesh, 3, basis_type="dub_orth")
        beta = space.vector_field([space.constant(1.0), space.project_callable(lambda x, y: x - y)])
        results.append(solve_advection_diffusion_reaction_hdg(
            lambda x, y: np.exp(x) + y, beta, 1.5, lambda x, y: np.sin(x) + y, space, diffusion=0.4, **OPTIONS))
    np.testing.assert_allclose(results[1].field.coeffs, results[0].field.coeffs, atol=1.0e-11)
    np.testing.assert_allclose(results[1].flux.values(), results[0].flux.values(), atol=1.0e-11)
    np.testing.assert_allclose(results[1].matrix_data, results[0].matrix_data, atol=1.0e-12)
    assert results[1].flux.piola and not results[0].flux.piola


def test_advection_diffusion_on_an_ellipse():
    """A tangential velocity, an anisotropic tensor and a reaction on curved elements of varying speed."""
    a, b = 1.0, 0.6
    ellipse = EllipseCurve((0.0, 0.0), (a, b), 0.0)

    def solution(x, y):
        """Zero on the ellipse only."""
        return (1.0 - (x / a)**2 - (y / b)**2) * np.exp(x)

    def flux(x, y):
        """``-kappa grad u`` with ``kappa = diag(2, 1)``."""
        w, e = 1.0 - (x / a)**2 - (y / b)**2, np.exp(x)
        return -2.0 * e * (w - 2.0 * x / a**2), 2.0 * e * y / b**2

    def source(x, y):
        """Source for ``beta = (-y/b^2, x/a^2)`` and ``r = 1``."""
        w, e = 1.0 - (x / a)**2 - (y / b)**2, np.exp(x)
        diffusion = -2.0 * e * (w - 4.0 * x / a**2 - 2.0 / a**2) + 2.0 * e / b**2
        return diffusion - y / b**2 * e * w + e * w

    errors = []
    for rings in (4, 8):
        nodes, triangles = disk_arrays(rings)
        space = DGSpace(follow_curves(DGMesh(nodes * [a, b], triangles), [ellipse]), 3, basis_type="dub_orth")
        beta = space.vector_field([space.project_callable(lambda x, y: -y / b**2),
                                   space.project_callable(lambda x, y: x / a**2)])
        result = solve_advection_diffusion_reaction_hdg(
            source, beta, 1.0, 0.0, space, diffusion=np.diag([2.0, 1.0]),
            **{**OPTIONS, "hdg_postprocess": "both"}, flux_postprocess_space="RT_projection")
        recovered = evaluate_scalar_error(result.postprocessed_field, solution, volume_quad_1d=10).metrics.l2
        errors.append((*_errors(result, solution, flux, 3), recovered))
    rates = np.log2(np.divide(*errors))
    assert np.all(rates > [3.6, 3.6, 4.6]), (rates, errors)


def test_flux_balance_and_normal_flux_of_the_piola_field():
    """The parent-frame flux has the physical normal component times the length ratio."""
    space = DGSpace(_disk(), 3, basis_type="dub_orth")
    result = _poisson(space, _disk_source)
    mesh, geometry = space.mesh, space.mesh.geometry
    trace = space.trace_space("legendre-modal")
    from hybridge.core.quadrature import _reference_edge_points_from_1d

    points = _reference_edge_points_from_1d(trace.quads)
    shape = (2, mesh.num_tri, trace.quads.size, 3)
    physical = result.flux.values_at_ref(points.reshape(-1, 2)).reshape(shape).transpose(1, 3, 2, 0)
    parent = np.stack([component.values_at_ref(points.reshape(-1, 2)) for component in result.flux.components]
                      ).reshape(shape).transpose(1, 3, 2, 0)
    normal = np.einsum("Kfqd,Kfqd->Kfq", physical, mesh.face_normals(trace.quads))
    scaled = np.einsum("Kfqd,Kfd->Kfq", parent, mesh.normals)
    normal[geometry.elements] *= geometry.face_scale(trace.quads)
    np.testing.assert_allclose(normal, scaled, atol=1.0e-12)

    # Testing the element equations with 1: the wall flux equals the integral of the source.
    tau = result.tau_diffusion[:, :, None]
    wall = ~mesh.interior_face_mask
    inside = result.field.values_at_ref(points.reshape(-1, 2)).reshape(shape[1:]).transpose(0, 2, 1)
    numerical = scaled + parent_scale(mesh, trace) * tau * inside
    outflow = np.sum(((numerical @ trace.weights) * mesh.jacs_el_fc)[wall])
    total = np.sum(space.mesh.aff_jacs * (space.parent_values(_disk_source(*np.moveaxis(space.mapped_quads(), -1, 0)))
                                          @ space.quad_data.Krf_w))
    np.testing.assert_allclose(outflow, total, rtol=1.0e-11)


def parent_scale(mesh, trace):
    """Length ratio of every face at the trace quadrature points."""
    scale = np.ones((mesh.num_tri, 3, trace.quads.size))
    scale[mesh.geometry.elements] = mesh.geometry.face_scale(trace.quads)
    return scale


def test_metric_identities():
    """The pulled-back coefficients reproduce the physical bilinear forms."""
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    metric = volume_metric(space)
    rng = np.random.default_rng(0)
    shape = metric.determinant.shape
    velocity, flux = rng.standard_normal((2,) + shape + (2,))
    pulled = pull_back_velocity(velocity, metric)
    np.testing.assert_allclose(np.einsum("kqij,kqj->kqi", metric.gradient, pulled) / metric.determinant[..., None],
                               velocity, atol=1.0e-13)
    tensor = rng.standard_normal(shape + (4,))
    physical = np.einsum("kqij,kqj->kqi", metric.gradient, flux) / metric.determinant[..., None]
    energy = np.einsum("kqi,kqij,kqj->kq", physical, tensor.reshape(shape + (2, 2)), physical)
    inverse = pull_back_inverse_diffusion(tensor, metric).reshape(shape + (2, 2))
    np.testing.assert_allclose(np.einsum("kqi,kqij,kqj->kq", flux, inverse, flux), energy * metric.determinant,
                               atol=1.0e-12)
    tensor[..., 2] = tensor[..., 1]
    symmetric = pull_back_inverse_diffusion(tensor, metric)
    np.testing.assert_array_equal(symmetric[..., 1], symmetric[..., 2])


def test_global_length_and_normal_diffusivity_use_the_circle():
    mesh = _disk()
    area, perimeter = mesh_domain_measures(mesh)
    np.testing.assert_allclose((area, perimeter), (np.pi, 2.0 * np.pi), rtol=1.0e-14)
    space = DGSpace(mesh, 2, basis_type="dub_orth")
    tensor = np.diag([1.0, 3.0])
    constant = normal_diffusivity_on_faces(tensor, space)
    sampled = normal_diffusivity_on_faces((lambda x, y: 1.0 + 0.0 * x, 0.0, lambda x, y: 3.0 + 0.0 * x), space)
    np.testing.assert_allclose(constant, sampled, atol=1.0e-13)
    quads = space.trace_space("legacy-lagrange").quads
    exact = np.max(1.0 + 2.0 * mesh.face_normals(quads)[..., 1]**2, axis=-1)
    np.testing.assert_allclose(constant, exact, atol=1.0e-13)


def test_flux_norms_are_physical_and_misuse_raises():
    space = DGSpace(_disk(6), 4, basis_type="dub_orth", volume_quad_1d=8)
    flux = _poisson(space, _disk_source).flux
    # int_0^1 (pi r sin(pi r^2/2))^2 2 pi r dr = pi^3/2 * (1/2 + 2/pi^2) after substituting s = r^2.
    exact = np.sqrt(np.pi**3 * (0.25 + 1.0 / np.pi**2))
    np.testing.assert_allclose(flux.l2_norm(), exact, rtol=1.0e-5)
    assert flux.l2_error(_disk_flux) < 1.0e-3
    np.testing.assert_allclose((2.0 * flux - flux).l2_norm(), flux.l2_norm(), rtol=1.0e-12)
    components = flux.values()
    np.testing.assert_allclose(np.hypot(*(l2_from_values(space, c) for c in components)), flux.l2_norm(), rtol=1.0e-12)
    with pytest.raises(NotImplementedError, match="Cartesian"):
        solve_advection_diffusion_reaction_hdg(space.zeros(), flux, 1.0, 0.0, space, **OPTIONS)
    with pytest.raises(ValueError, match="combine"):
        flux + space.vector_field([space.zeros(), space.zeros()])
    with pytest.raises(NotImplementedError, match="curved elements"):
        solve_advection_diffusion_reaction_hdg(
            space.zeros(), space.vector_field([space.zeros(), space.zeros()]), 1.0, 0.0, space,
            **{**OPTIONS, "assembly_backend": "raw-cuda", "solver": "amgx"})


POISSON = dict(assembly_backend="numba", boundary_mode="eliminate", solver="pypardiso", preconditioner=None,
               solver_rtol=1.0e-11, trace_basis="legendre-modal", hdg_postprocess="both",
               flux_postprocess_space="RT_projection", verbose=False)


def _poisson_solver(space, **options):
    """Public Poisson solver for the disk problem."""
    return DiffusionReactionHDGSolver(space, source=space.project_callable(_disk_source), reaction=space.zeros(),
                                      boundary_condition=0.0, **{**POISSON, **options})


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_postprocessed_solution_gains_one_order(order):
    """``u*`` converges at the rate ``p+2`` and the RT flux at ``p+1``."""
    errors = []
    for rings in ((4, 8) if order > 2 else (8, 16)):
        # The source keeps its own quadrature so that its projection does not limit u*.
        space = DGSpace(_disk(rings), order, basis_type="dub_orth")
        result = DiffusionReactionHDGSolver(space, source=_disk_source, reaction=0.0, boundary_condition=0.0,
                                            **POISSON).solve()
        points = 2 * order + 4
        errors.append((
            evaluate_scalar_error(result.postprocessed_field, _disk_solution, volume_quad_1d=points).metrics.l2,
            evaluate_vector_error(result.postprocessed_flux, _disk_flux, volume_quad_1d=points).metrics.l2))
    rates = np.log2(np.divide(*errors))
    assert rates[0] > order + 1.6 and rates[1] > order + 0.6, (rates, errors)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_poisson_solver_agrees_with_the_adr_solver(backend):
    """Function, class and ADR solver give one solution; the matrix is symmetric positive definite."""
    space = DGSpace(_disk(2), 3, basis_type="dub_orth")
    solver = _poisson_solver(space, assembly_backend=backend)
    result = solver.solve()
    one_shot = solve_diffusion_reaction_hdg(
        solver.source, solver.reaction, 0.0, space, **{**POISSON, "assembly_backend": backend})
    adr = _poisson(space, solver.source, trace_basis="legendre-modal", hdg_postprocess="both",
                   flux_postprocess_space="RT_projection")
    for name in ("field", "flux", "postprocessed_field", "postprocessed_flux"):
        values = getattr(result, name).values()
        # The ADR solver recovers u* from the RT flux, a different local problem.
        for other in (one_shot,) if name == "postprocessed_field" else (one_shot, adr):
            np.testing.assert_allclose(getattr(other, name).values(), values, atol=1.0e-10, err_msg=name)
    size = result.solve_rhs.size
    matrix = np.zeros((size, size))
    np.add.at(matrix, (result.solve_matrix_rows, result.solve_matrix_cols), result.solve_matrix_data)
    np.testing.assert_allclose(matrix, matrix.T, atol=1.0e-12)
    assert np.linalg.eigvalsh(matrix)[0] > 0.0

    solver.set_source(space.constant(1.0))
    parabola = solver.solve()
    x, y = np.moveaxis(space.mapped_quads(), -1, 0)
    np.testing.assert_allclose(parabola.postprocessed_field.integral(), np.pi / 8.0, rtol=1.0e-5)
    assembled = solver.assemble_global_matrix()
    np.testing.assert_allclose(assembled.rhs, parabola.solve_rhs, atol=1.0e-13)
    np.testing.assert_allclose(parabola.field.values(), 0.25 * (1.0 - x**2 - y**2), atol=2.0e-4)


def test_recoveries_keep_means_and_local_balance():
    """``u*`` keeps the element means of ``u_h``; the RT flux balances the source on every element."""
    from hybridge.core.quadrature import _reference_edge_points_from_1d

    space = DGSpace(_disk(3), 2, basis_type="dub_orth", volume_quad_1d=8)
    mesh = space.mesh
    beta = space.vector_field([space.project_callable(lambda x, y: x + 0.2), space.project_callable(lambda x, y: y * x)])
    advected = solve_advection_diffusion_reaction_hdg(
        _disk_source, beta, 0.5, 0.0, space, diffusion=np.array([[1.0, 0.2], [0.2, 1.5]]),
        **{**OPTIONS, "hdg_postprocess": "both"}, flux_postprocess_space="RT_projection")
    still = _poisson_solver(space).solve()
    points, weights = space.quad_data.Krf_quads, space.quad_data.Krf_w
    for result in (advected, still):
        means = [mesh.parent_values(field.values_at_ref(points), points) @ weights
                 for field in (result.field, result.postprocessed_field)]
        np.testing.assert_allclose(means[1], means[0], atol=1.0e-12)
    t, line_weights = np.polynomial.legendre.leggauss(6)
    faces = _reference_edge_points_from_1d(t).reshape(-1, 2)
    flux = still.postprocessed_flux.values_at_ref(faces).reshape(2, mesh.num_tri, t.size, 3).transpose(1, 3, 2, 0)
    scale = np.ones(flux.shape[:3])
    scale[mesh.geometry.elements] = mesh.geometry.face_scale(t)
    normal = np.einsum("Kfqd,Kfqd->Kfq", flux, mesh.face_normals(t)) * scale
    outflow = np.sum((normal @ line_weights) * mesh.jacs_el_fc, axis=1)
    source = mesh.aff_jacs * (mesh.parent_values(space.project_callable(_disk_source).values(), points) @ weights)
    np.testing.assert_allclose(outflow, source, atol=1.0e-11)


@pytest.mark.parametrize("options", [
    dict(flux_postprocess_space="l2_closest"), dict(boundary_mode="penalty", assembly_backend="numpy"),
    dict(assembly_backend="cupy", solver="amgx"), dict(cache_local_factors="schur-lu"),
    dict(trace_basis="bernstein", assembly_backend="numpy", hdg_postprocess="none")])
def test_unsupported_poisson_options_raise(options):
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    with pytest.raises(NotImplementedError, match="curved elements"):
        _poisson_solver(space, **options).solve()


@pytest.mark.parametrize("capability", [
    row for row in BACKEND_CAPABILITIES if row.operation == "solve" and (
        row.solver_backend == "pypardiso" or row.assembly_residency == "device")],
    ids=lambda row: "-".join(map(str, row.key)))
def test_every_backend_solves_or_raises_on_curved_meshes(capability):
    """No solver returns the result of the straight parent mesh."""
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    zero, one = space.zeros(), space.constant(1.0)
    still = space.vector_field([zero, zero])
    options = dict(assembly_backend=capability.assembly_backend, solver=capability.solver_backend,
                   boundary_mode="eliminate", trace_basis="legendre-modal", verbose=False)

    def solve():
        """Solve one problem whose solution is known on the disk."""
        if capability.equation == "advection-reaction":
            solver = AdvectionReactionHDGSolver(space, **options)
            return solver.set_problem(one, space.vector_field([one, zero]), one, 1.0).solve()
        if capability.equation == "diffusion-reaction":
            return DiffusionReactionHDGSolver(space, source=one, reaction=zero, boundary_condition=0.0,
                                              hdg_postprocess="none", **options).solve()
        del options["boundary_mode"]
        return solve_advection_diffusion_reaction_hdg(one, still, 0.0, 0.0, space, hdg_postprocess="none", **options)

    if not capability.curved_elements:
        with pytest.raises(NotImplementedError, match="curved elements"):
            solve()
        return
    x, y = np.moveaxis(space.mapped_quads(), -1, 0)
    exact = 1.0 if capability.equation == "advection-reaction" else 0.25 * (1.0 - x**2 - y**2)
    np.testing.assert_allclose(solve().field.values(), exact, atol=1.0e-3)
