"""Curved meshes, DG spaces and norms (plan ``curvilinear_elements.md``, stage B)."""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import annulus_arrays, disk_arrays
from hybridge.core.curved_geometry import CurvedEdges
from hybridge.core.curves import CircleCurve, SegmentCurve
from hybridge.core.element_coefficients import ElementCoefficient, element_beta_normal
from hybridge.core.mass import set_reaction_mass
from hybridge.core.mesh import DGMesh, follow_curves, gmsh_annulus_mesh, gmsh_disc_mesh, rectangle_mesh
from hybridge.core.projection import (
    dg_project, field_from_moments, l2_from_values, mass_from_values, project_quadrature_values,
    scalar_moments_from_values)
from hybridge.core.quadrature_coefficients import QuadratureScalar, QuadratureVectorField
from hybridge.core.space import DGSpace
from hybridge.core.transfer import project_same_mesh_field
from hybridge.diagnostics.errors import evaluate_scalar_error, evaluate_trace_error, evaluate_vector_error

UNIT = CircleCurve((0.0, 0.0), 1.0)


def _disk(rings=3):
    """Unit disk whose wall elements follow the circle."""
    return follow_curves(DGMesh(*disk_arrays(rings)), [UNIT])


def _straight_pair():
    """The same rectangle, once affine and once with its walls on segments."""
    mesh = rectangle_mesh(3, 2, xlim=(0.0, 1.5), ylim=(-0.5, 0.5))
    corners = [(0.0, -0.5), (1.5, -0.5), (1.5, 0.5), (0.0, 0.5)]
    sides = [SegmentCurve(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    edges = CurvedEdges.along(sides, mesh.node_coords, mesh.edges[mesh.bnd_edges_inds])
    return mesh, DGMesh(mesh.node_coords, mesh.triangles, edges)


def _smooth(x, y):
    """Smooth function without symmetry."""
    return np.exp(0.7 * x - 0.4 * y) + x * y**2


def _smooth_gradient(x, y):
    """Gradient of :func:`_smooth`."""
    return 0.7 * np.exp(0.7 * x - 0.4 * y) + y**2, -0.4 * np.exp(0.7 * x - 0.4 * y) + 2.0 * x * y


def test_integrals_over_the_disk_converge_spectrally():
    mesh = _disk(2)
    exact = 2.0 * np.pi * (1.0 - np.exp(-0.5))
    errors = []
    for points in (2, 4, 6, 8, 10):
        space = DGSpace(mesh, 1, volume_quad_1d=points)
        x, y = np.moveaxis(space.mapped_quads(), -1, 0)
        errors.append(abs(mass_from_values(space, np.exp(-0.5 * (x**2 + y**2))) - exact))
    assert errors[-1] < 1.0e-13
    assert all(later < 0.1 * earlier or later < 1.0e-13 for earlier, later in zip(errors, errors[1:]))


@pytest.mark.parametrize("basis", ["dub_orth", "bernstein"])
def test_projection_reproduces_the_space(basis):
    """Constants and every other function of the mapped space are reproduced."""
    space = DGSpace(_disk(), 3, basis_type=basis)
    np.testing.assert_allclose(space.project_callable(lambda x, y: 2.5 + 0.0 * x).values(), 2.5, atol=1.0e-12)
    rng = np.random.default_rng(1)
    field = space.field(rng.standard_normal(space.shape))
    values = field.values()
    np.testing.assert_allclose(project_quadrature_values(space, values, name="v").coeffs, field.coeffs, atol=1.0e-10)
    moments = scalar_moments_from_values(space, values)
    np.testing.assert_allclose(field_from_moments(space, moments, name="v").coeffs, field.coeffs, atol=1.0e-10)
    np.testing.assert_allclose(np.einsum("kij,kj->ki", space.mass(), field.coeffs), moments, atol=1.0e-12)
    np.testing.assert_allclose(QuadratureScalar(space, values).project().coeffs, field.coeffs, atol=1.0e-10)


def test_mass_matrices_agree_between_constant_field_and_quadrature_forms():
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    ones = np.ones((space.mesh.num_tri, space.quad_data.Krf_w.size))
    reference = np.empty((space.mesh.num_tri, space.el_dof, space.el_dof))
    set_reaction_mass(reference, 1.7 * ones, space)
    projected = space.project_callable(lambda x, y: 1.7 + 0.0 * x)
    for reaction in (1.7, space.constant(1.7), projected):
        out = np.empty_like(reference)
        set_reaction_mass(out, reaction, space)
        np.testing.assert_allclose(out, reference, atol=1.0e-13)


def test_norms_and_integrals_use_the_exact_domain():
    space = DGSpace(_disk(), 4, basis_type="dub_orth", volume_quad_1d=10)
    one = space.project_callable(lambda x, y: 1.0 + 0.0 * x)
    np.testing.assert_allclose(one.integral(), np.pi, rtol=1.0e-13)
    np.testing.assert_allclose(one.l2_norm(), np.sqrt(np.pi), rtol=1.0e-13)
    np.testing.assert_allclose(l2_from_values(space, one.values()), np.sqrt(np.pi), rtol=1.0e-13)
    np.testing.assert_allclose(space.l2_diff(one, lambda x, y: 0.0 * x), np.sqrt(np.pi), rtol=1.0e-13)
    vector = space.vector_field([space.constant(3.0), space.constant(4.0)])
    np.testing.assert_allclose(vector.l2_norm(), 5.0 * np.sqrt(np.pi), rtol=1.0e-13)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_projection_and_its_gradient_converge_at_optimal_rate(order):
    errors = []
    for rings in (3, 6, 12):
        space = DGSpace(_disk(rings), order, basis_type="dub_orth", volume_quad_1d=2 * order + 2)
        field = space.project_callable(_smooth)
        value = evaluate_scalar_error(field, _smooth, volume_quad_1d=2 * order + 2).metrics.l2
        x, y = np.moveaxis(space.mapped_quads(), -1, 0)
        difference = [a - b for a, b in zip(field.grad_values(), _smooth_gradient(x, y))]
        errors.append((value, np.hypot(*(l2_from_values(space, component) for component in difference))))
    rates = np.log2(np.array(errors)[:-1] / np.array(errors)[1:])
    assert rates[-1, 0] > order + 0.8, rates
    assert rates[-1, 1] > order - 0.2, rates


def test_projection_with_a_richer_rule_and_between_degrees():
    mesh = _disk()
    coarse, fine = DGSpace(mesh, 2, basis_type="dub_orth"), DGSpace(mesh, 4, basis_type="dub_orth")
    low = coarse.field(np.random.default_rng(2).standard_normal(coarse.shape))
    raised = project_same_mesh_field(low, fine)
    points = coarse.quad_data.Krf_quads
    np.testing.assert_allclose(raised.values_at_ref(points), low.values(), atol=1.0e-12)
    np.testing.assert_allclose(project_same_mesh_field(raised, coarse).coeffs, low.coeffs, atol=1.0e-12)
    constant = dg_project(lambda x, y: 3.0 + 0.0 * x, coarse, quadrature_integration=fine, verbose=False)
    np.testing.assert_allclose(coarse.field(constant).values(), 3.0, atol=1.0e-12)


def test_product_projection_matches_quadrature():
    space = DGSpace(_disk(2), 2, basis_type="dub_orth", volume_quad_1d=8)
    left, right = space.project_callable(_smooth), space.project_callable(lambda x, y: x - 0.3 * y)
    expected = project_quadrature_values(space, left.values() * right.values(), name="p")
    np.testing.assert_allclose(left.project_product(right).coeffs, expected.coeffs, atol=1.0e-12)


@pytest.mark.parametrize("kind", ["legacy-lagrange", "legendre-modal"])
def test_boundary_data_are_sampled_on_the_wall(kind):
    space = DGSpace(_disk(), 3, basis_type="dub_orth")
    trace = space.trace_space(kind)
    seen = []

    def data(x, y):
        """Record the sample points and return the angular mode 2."""
        seen.append(np.hypot(x, y))
        return x**2 - y**2

    coefficients = trace.boundary_coefficients(data)
    np.testing.assert_allclose(np.concatenate([radius.ravel() for radius in seen]), 1.0, rtol=1.0e-15)
    assert np.count_nonzero(np.any(coefficients != 0.0, axis=1)) == space.mesh.bnd_edges_inds.size


def test_normal_flux_of_a_rotation_vanishes_on_the_wall():
    space = DGSpace(_disk(), 3, basis_type="dub_orth")
    trace = space.trace_space("legendre-modal")

    def rotation(x, y):
        """Rigid rotation about the center."""
        return -y, x

    single = QuadratureVectorField.from_callable(rotation, space, trace_space=trace)
    wall = ~space.mesh.interior_face_mask
    assert np.max(np.abs(single.normal_flux[wall])) < 1.0e-15
    assert single.antisymmetry_defect() == 0.0

    def on_elements(points, *, xp, t=None):
        """The rotation at reference points of every element."""
        x, y = np.moveaxis(space.mesh.map_reference_points(points), -1, 0)
        return np.stack((-y, x), axis=-1)

    coefficient = ElementCoefficient(on_elements, space.mesh, 2, "rotation")
    np.testing.assert_allclose(element_beta_normal(coefficient, space, trace), single.normal_flux, atol=1.0e-14)
    straight = DGSpace(DGMesh(space.mesh.node_coords, space.mesh.triangles), 3, basis_type="dub_orth")
    chords = QuadratureVectorField.from_callable(
        rotation, straight, trace_space=straight.trace_space("legendre-modal"))
    assert np.max(np.abs(chords.normal_flux[wall])) > 0.05


def test_trace_and_vector_errors_use_the_curved_geometry():
    space = DGSpace(_disk(6), 3, basis_type="dub_orth", volume_quad_1d=8)
    from hybridge.core.field_ops import project_callable_to_trace

    trace = project_callable_to_trace(space, _smooth, trace_basis="legendre-modal", reduced=False)
    one = evaluate_trace_error(space, np.zeros_like(trace), lambda x, y: 1.0 + 0.0 * x,
                               trace_basis="legendre-modal", edges="all")
    metrics = evaluate_trace_error(space, trace, _smooth, trace_basis="legendre-modal", edges="all")
    assert metrics.l2 < 1.0e-4 * metrics.exact_l2
    lengths = 2.0 * space.mesh.edge_jacs
    arcs = np.where(space.mesh.geometry.edge_slot >= 0, np.pi / 18.0, lengths)
    np.testing.assert_allclose(one.exact_l2, np.sqrt(np.sum(lengths * arcs)), rtol=1.0e-12)
    vector = space.vector_field([space.project_callable(_smooth), space.zeros()])
    error = evaluate_vector_error(vector, lambda x, y: (_smooth(x, y), 0.0 * x), volume_quad_1d=8).metrics.l2
    scalar = evaluate_scalar_error(vector.components[0], _smooth, volume_quad_1d=8).metrics.l2
    np.testing.assert_allclose(error, scalar, rtol=1.0e-12)


def test_zero_curvature_reproduces_the_affine_space():
    affine, curved = _straight_pair()
    assert curved.is_curved and not affine.is_curved
    left, right = (DGSpace(mesh, 3, basis_type="dub_orth") for mesh in (affine, curved))
    a, b = left.project_callable(_smooth), right.project_callable(_smooth)
    np.testing.assert_allclose(b.coeffs, a.coeffs, atol=1.0e-13)
    np.testing.assert_allclose(b.grad_values(), a.grad_values(), atol=1.0e-12)
    np.testing.assert_allclose(right.mass(), left.mass(), atol=1.0e-15)
    np.testing.assert_allclose(b.l2_norm(), a.l2_norm(), rtol=1.0e-14)
    data = left.trace_space("legendre-modal").boundary_coefficients(_smooth)
    np.testing.assert_allclose(right.trace_space("legendre-modal").boundary_coefficients(_smooth), data, atol=1.0e-15)


def test_flat_corners_are_split():
    """A triangle with two wall edges exchanges its third edge with its neighbour."""
    angles = np.array([0.0, 0.5, 1.0, 1.9, 3.0, 4.2, 5.3])
    nodes = np.concatenate((UNIT.point(angles), [[0.0, 0.0]]))
    triangles = [[0, 1, 2], [0, 2, 7]] + [[i, (i + 1) % 7, 7] for i in range(2, 7)]
    mesh = follow_curves(DGMesh(nodes, triangles), [UNIT])
    assert mesh.num_tri == 7 and mesh.geometry.edge_ids.size == 7
    assert np.max(np.count_nonzero(mesh.geometry.face_edges >= 0, axis=1)) == 1
    space = DGSpace(mesh, 1, volume_quad_1d=16)
    np.testing.assert_allclose(space.project_callable(lambda x, y: 1.0 + 0.0 * x).integral(), np.pi, rtol=1.0e-12)


def test_unsupported_operations_raise_on_curved_meshes():
    from hybridge.core.conforming import ContinuousLagrangeSpace
    from hybridge.core.adaptivity import SmoothStarGeometry, remesh_smooth_star_from_indicator
    from hybridge.hdg.gram import assemble_hdg_gram
    from hybridge.mixed.numba import assemble_projected_diffusion_trace_system_eliminated_numba
    from hybridge.solvers.cg_poisson import CGPoissonSolver
    from hybridge.transport.positivity import DensityPositivityProjector
    from hybridge.transport.residual import HDGTraceWorkspace
    from hybridge.transport.tuning_sample import sample_space

    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    calls = [
        lambda: ContinuousLagrangeSpace(space.mesh, 2),
        lambda: assemble_hdg_gram(space),
        lambda: CGPoissonSolver(space),
        lambda: HDGTraceWorkspace(space, backend="device"),
        lambda: DensityPositivityProjector(space),
        lambda: sample_space(space),
        lambda: remesh_smooth_star_from_indicator(
            space, space.zeros(), geometry=SmoothStarGeometry(), hmin=0.1, hmax=0.2),
        lambda: assemble_projected_diffusion_trace_system_eliminated_numba(
            space.zeros(), space.zeros(), 0.0, 1.0, space, trace_space=space.trace_space("legendre-modal")),
    ]
    for call in calls:
        with pytest.raises(NotImplementedError, match="curved elements"):
            call()


def test_annulus_arrays_have_two_exact_walls():
    walls = [CircleCurve((0.0, 0.0), 0.5), UNIT]
    mesh = follow_curves(DGMesh(*annulus_arrays(3, 24, inner=0.5, outer=1.0)), walls)
    space = DGSpace(mesh, 2, volume_quad_1d=10)
    np.testing.assert_allclose(space.project_callable(lambda x, y: 1.0 + 0.0 * x).integral(), 0.75 * np.pi, rtol=1e-13)


def test_gmsh_builders_follow_their_circles(tmp_path):
    pytest.importorskip("gmsh")
    options = {"cache_dir": tmp_path, "log_cache": False}
    affine = gmsh_disc_mesh(0.3, center=(0.2, 0.1), radius=1.3, **options)
    stored = {path: path.read_bytes() for path in tmp_path.iterdir()}
    for mesh, area in (
            (gmsh_disc_mesh(0.3, center=(0.2, 0.1), radius=1.3, curved=True, **options), np.pi * 1.69),
            (gmsh_disc_mesh(0.2, radius=1.0, radius_y=0.6, curved=True, **options), np.pi * 0.6),
            (gmsh_annulus_mesh(0.2, inner_radius=0.4, interface_radii=(0.7,), curved=True, **options), np.pi * 0.84)):
        space = DGSpace(mesh, 1, volume_quad_1d=12)
        np.testing.assert_allclose(space.project_callable(lambda x, y: 1.0 + 0.0 * x).integral(), area, rtol=1.0e-12)
        assert np.all(np.isin(mesh.bnd_edges_inds, mesh.geometry.edge_ids))
    assert all(path.read_bytes() == content for path, content in stored.items())
    assert not affine.is_curved and affine.geometry is None
