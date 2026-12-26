"""Numerical fluxes and normals on curved elements, against the equations in physical coordinates.

The reference is ``curved_reference.py``: it shares only the element map, the reference basis tables and the
quadrature rules with the package. Meshes are small, renumbered, and contain reversed edges.
"""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import annulus_arrays, curved_arrays, curved_mesh, disk_arrays, scrambled
from curved_reference import (
    PhysicalElements, coupled_primal_recovery, flux_recovery_residuals, mixed_residuals, primal_recovery_residuals,
    sidewise, transport_residuals)
from hybridge.core.curves import CircleCurve, PolarCurve, SegmentCurve
from hybridge.core.element_coefficients import ElementCoefficient, element_beta_normal
from hybridge.core.field_ops import project_field_to_trace
from hybridge.core.mesh import DGMesh, follow_curves, rectangle_mesh
from hybridge.core.quadrature_coefficients import QuadratureScalar, QuadratureVectorField
from hybridge.core.space import DGSpace
from hybridge.diagnostics.errors import evaluate_scalar_error, evaluate_vector_error
from hybridge.hdg.coefficients import _callable_beta_normal_flux, advective_boundary_normal
from hybridge.hdg.condensation import trace_from_field_faces
from hybridge.hdg.matrices import scalar_volume_residual, stiffness_mats
from hybridge.hdg.stabilization import ScaledUpwind
from hybridge.mixed.coefficients import normal_diffusivity_on_faces
from hybridge.solvers.advection_diffusion_reaction import solve_advection_diffusion_reaction_hdg
from hybridge.solvers.advection_reaction import solve_advection_reaction_hdg
from hybridge.solvers.diffusion_reaction import solve_diffusion_reaction_hdg
from hybridge.transport.residual import UpwindHDGTransportResidual

pytest.importorskip("numba")
CASES = ["disk", "ellipse", "star", "annulus"]
SOLVE = dict(solver="pypardiso", solver_rtol=1.0e-12, verbose=False)
RECOVER = dict(hdg_postprocess="both", flux_postprocess_space="RT_projection")


def _source(x, y):
    """Source without symmetry."""
    return np.exp(0.7 * x) * np.cos(1.1 * y)


def _reaction(x, y):
    """Positive reaction."""
    return 1.0 + 0.2 * x * y


def _strong_reaction(x, y):
    """Reaction that keeps the equation well posed when a flow meets a closed wall."""
    return 30.0 * _reaction(x, y)


def _wall(x, y):
    """Wall data."""
    return 0.3 * np.sin(x) + y


def _velocity(x, y):
    """Velocity through the walls."""
    return 1.0 - 0.5 * y, 0.4 + 0.5 * x


def _rotation(x, y):
    """Rigid rotation about the origin."""
    return -y, x


def _uniform(x, y):
    """Uniform velocity."""
    return 0.8 + 0.0 * x, 0.6 + 0.0 * x


def _jumping_velocity(space, seed=0):
    """DG velocity that jumps between elements, with outflow on both sides of some edges."""
    rng = np.random.default_rng(seed)
    decay = 0.3 / (1.0 + np.arange(space.el_dof))
    return space.vector_field([
        space.field(space.project_callable(lambda x, y, i=i: _velocity(x, y)[i]).coeffs + decay * rng.normal(size=space.shape))
        for i in (0, 1)])


def _assert_small(residuals, tolerance=1.0e-10, label=""):
    """All residuals are below the tolerance."""
    assert max(residuals.values()) < tolerance, (label, residuals)


# --- Geometry ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_normals_and_length_elements_follow_the_element_map(name):
    """Normals and lengths come from the map, agree on both sides and close every element."""
    mesh = curved_mesh(name, seed=3)
    space = DGSpace(mesh, 3, basis_type="dub_orth")
    trace = space.trace_space("legendre-modal")
    elements = PhysicalElements.of(space, trace)
    normals, scale = mesh.face_normals(trace.quads), np.ones((mesh.num_tri, 3, trace.quads.size))
    scale[mesh.geometry.elements] = mesh.geometry.face_scale(trace.quads)
    np.testing.assert_allclose(normals, elements.by_face(elements.normal), atol=1.0e-13)
    np.testing.assert_allclose(scale * mesh.jacs_el_fc[..., None], elements.by_face(elements.ds), rtol=1.0e-13)
    inside = elements.interior_points()
    np.testing.assert_allclose(elements.opposite(elements.face_x)[inside], elements.face_x[inside], atol=1.0e-14)
    np.testing.assert_allclose(elements.opposite(elements.normal)[inside], -elements.normal[inside], atol=1.0e-13)
    # Points that are symmetric to the last bit, unlike the Lobatto points, give identical values on both sides.
    points = np.linspace(-1.0, 1.0, 9)
    sides = PhysicalElements(mesh, (space.quad_data.Krf_quads, space.quad_data.Krf_w), (points, np.ones(9)))
    slots = mesh.geometry.edge_slot[mesh.loc2glob_edge]
    shared = sides.interior_points() & np.repeat(slots >= 0, points.size, axis=1)
    normals, scale = np.zeros((mesh.num_tri, 3, 9, 2)), np.zeros((mesh.num_tri, 3, 9))
    normals[mesh.geometry.elements] = mesh.geometry.face_normals(points)
    scale[mesh.geometry.elements] = mesh.geometry.face_scale(points)
    normals, scale = normals.reshape(mesh.num_tri, -1, 2), scale.reshape(mesh.num_tri, -1)
    np.testing.assert_array_equal(sides.opposite(normals)[shared], -normals[shared])
    np.testing.assert_array_equal(sides.opposite(scale)[shared], scale[shared])
    if name == "annulus":
        radius = np.linalg.norm(elements.face_x, axis=-1)
        outward = np.einsum("Kqd,Kqd->Kq", elements.normal, elements.face_x) / radius
        np.testing.assert_allclose(outward[~inside], np.where(radius[~inside] < 0.5, -1.0, 1.0), atol=1.0e-13)
    fine = DGSpace(mesh, 1, volume_quad_1d=14)
    rule = np.polynomial.legendre.leggauss(14)
    dense = PhysicalElements(mesh, (fine.quad_data.Krf_quads, fine.quad_data.Krf_w), rule)
    around = np.sum(np.einsum("Kqd,Kqd->Kq", dense.normal, dense.face_x) * dense.face_weight, axis=1)
    np.testing.assert_allclose(around, 2.0 * np.sum(dense.dx, axis=1), rtol=1.0e-12)


@pytest.mark.parametrize("name", CASES)
def test_every_producer_gives_the_same_normal_velocity(name):
    mesh = curved_mesh(name, seed=4)
    space = DGSpace(mesh, 3, basis_type="dub_orth")
    trace = space.trace_space("legendre-modal")
    elements = PhysicalElements.of(space, trace)

    def normal(velocity):
        """Reference ``b.n`` with shape ``(K, 3, nq)``."""
        return elements.by_face(np.einsum("Kqd,Kqd->Kq", elements.vector(velocity)[1], elements.normal))

    laws = tuple(lambda x, y, i=i: _velocity(x, y)[i] for i in (0, 1))
    local = ElementCoefficient(lambda points, xp, t: np.stack(_velocity(*np.moveaxis(mesh.map_reference_points(points), -1, 0)),
                                                              axis=-1), mesh, components=2)
    exact = QuadratureVectorField.from_callable(_velocity, space, trace_space=trace)
    for values in (exact.normal_flux, _callable_beta_normal_flux(laws, space, trace_space=trace),
                   element_beta_normal(local, space, trace)):
        np.testing.assert_allclose(values, normal(_velocity), atol=1.0e-13)
    inside = elements.interior_points()
    flat = exact.normal_flux.reshape(mesh.num_tri, -1)
    np.testing.assert_array_equal(elements.opposite(flat)[inside], -flat[inside])

    jumping = _jumping_velocity(space)
    residual = UpwindHDGTransportResidual(space, trace_basis="legendre-modal", advection_stabilization="upwind")
    for values in (QuadratureVectorField.from_vector_field(jumping, space, trace_space=trace).normal_flux,
                   advective_boundary_normal(jumping, space, trace_space=trace)):
        np.testing.assert_allclose(values, normal(jumping), atol=1.0e-13)
    residual.evaluate(space.zeros(), exact)
    expected = np.where(inside, normal(_velocity).reshape(mesh.num_tri, -1) * elements.ds, 0.0)
    measured = residual.normal_flux * mesh.jacs_el_fc[..., None]
    np.testing.assert_allclose(measured.reshape(mesh.num_tri, -1), expected, atol=1.0e-13)


def test_diffusion_stabilization_sees_the_curved_normal():
    """Face laws receive the normal of the curve and the normal diffusivity uses it."""
    mesh = curved_mesh("ellipse", seed=5)
    space = DGSpace(mesh, 2, basis_type="dub_orth")
    trace = space.trace_space("legendre-modal")
    elements = PhysicalElements.of(space, trace)

    def law(x, y, *, element, local_face, normal):
        """Stabilization that depends on the position, the face and the normal."""
        return 3.0 + normal[..., 0] + 0.5 * x * normal[..., 1] + 0.1 * local_face

    result = solve_advection_diffusion_reaction_hdg(
        _source, space.vector_field([space.zeros(), space.zeros()]), 1.0, _wall, space, assembly_backend="numba",
        diffusion_stabilization=law, trace_basis="legendre-modal", hdg_postprocess="none", **SOLVE)
    expected = law(elements.face_x[..., 0], elements.face_x[..., 1], element=None, normal=elements.normal,
                   local_face=np.repeat(np.arange(3), trace.quads.size)[None])
    np.testing.assert_allclose(result.tau_diffusion.reshape(expected.shape), expected, atol=1.0e-13)
    tensor = np.array([[1.0, 0.4], [-0.1, 3.0]])
    along = np.einsum("Kqi,ij,Kqj->Kq", elements.normal, tensor, elements.normal)
    np.testing.assert_allclose(normal_diffusivity_on_faces(tensor, space, trace_space=trace),
                               elements.by_face(along).max(axis=-1), atol=1.0e-13)


# --- Equations --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("trace_basis", ["legendre-modal", "legacy-lagrange"])
@pytest.mark.parametrize("name", CASES)
def test_transport_equations(name, trace_basis):
    """Every back end, boundary mode, stabilization and coefficient form solves the physical equations."""
    space = DGSpace(curved_mesh(name, seed=1), 3, basis_type="dub_orth")
    trace = space.trace_space(trace_basis)
    tau = space.project_callable(lambda x, y: 2.0 + 0.3 * x)
    stabilizations = [(ScaledUpwind(1.7), 1.7), ("lax-friedrichs", 2.0), (2.0, ("given", 2.0)), (tau, ("given", tau)),
                      ("conflict-averaged-upwind", "conflict-averaged"), (None, "conflict-averaged")]
    jumping = _jumping_velocity(space)
    elements = PhysicalElements.of(space, trace)
    outward = np.einsum("Kqd,Kqd->Kq", elements.vector(jumping)[1], elements.normal)
    assert np.any(elements.interior_points() & (outward > 0.0) & (elements.opposite(outward) > 0.0))
    for quadrature in (True, False):
        for backend, mode in (("numpy", "eliminate"), ("numpy", "penalty"), ("numba", "eliminate"), ("numba", "penalty"),
                              ("numba", "zero-flux")):
            reaction, wall = (_strong_reaction, None) if mode == "zero-flux" else (_reaction, _wall)
            if quadrature:
                velocity, source = _velocity, _source
                data = (QuadratureScalar.from_callable(source, space),
                        QuadratureVectorField.from_callable(velocity, space, trace_space=trace),
                        QuadratureScalar.from_callable(reaction, space))
            else:
                velocity, source, reaction = jumping, space.project_callable(_source), space.project_callable(reaction)
                data = (source, velocity, reaction)
            for stabilization, reference in ([("upwind", 1.0)] if quadrature else []) + stabilizations:
                result = solve_advection_reaction_hdg(
                    *data, wall, space, assembly_backend=backend, boundary_mode=mode, trace_basis=trace_basis,
                    advection_stabilization=stabilization, **SOLVE)
                _assert_small(transport_residuals(
                    space, trace, result.field, result.trace, velocity=velocity, reaction=reaction, source=source,
                    stabilization=reference, boundary=wall), label=(quadrature, backend, mode, reference))


def _inverse(matrix):
    """Constant entries ``(00, 01, 10, 11)`` of the inverse tensor."""
    return tuple(float(entry) for entry in np.linalg.inv(matrix).ravel())


VARIABLE = (lambda x, y: 1.0 + 0.3 * x**2, lambda x, y: 0.2 * y, lambda x, y: 1.5 + 0.1 * x)


def _inverse_entry(position):
    """Entry of the inverse of the variable symmetric tensor."""
    def entry(x, y):
        """Evaluate one entry."""
        first, mixed, last = (law(x, y) for law in VARIABLE)
        return (last, -mixed, -mixed, first)[position] / (first * last - mixed**2)
    return entry


SYMMETRIC, FULL = np.array([[1.0, 0.3], [0.3, 2.0]]), np.array([[1.0, 0.5], [-0.2, 2.0]])
DIFFUSIONS = {"scalar": (0.7, _inverse(0.7 * np.eye(2))), "symmetric": (SYMMETRIC, _inverse(SYMMETRIC)),
              "full": (FULL, _inverse(FULL)), "variable": (VARIABLE, tuple(_inverse_entry(i) for i in range(4)))}


def _tau_law(x, y):
    """Diffusion stabilization that varies along the faces."""
    return 2.0 + x * y


@pytest.mark.parametrize("diffusion", DIFFUSIONS)
@pytest.mark.parametrize("name", CASES)
def test_mixed_equations_and_recoveries(name, diffusion):
    """Advection-diffusion-reaction, its total flux in ``RT_p`` and the coupled recovery of ``u*``."""
    value, inverse = DIFFUSIONS[diffusion]
    space = DGSpace(curved_mesh(name, seed=2), 2, basis_type="dub_orth")
    velocity = _jumping_velocity(space)
    choices = [("legendre-modal", "global_length", None, 1.0), ("legacy-lagrange", 3.0, ScaledUpwind(1.7), 1.7),
               ("legendre-modal", _tau_law, "conflict-averaged-upwind", "conflict-averaged"),
               ("legacy-lagrange", "inverse-h", None, 1.0)]
    for trace_basis, diffusive, stabilization, reference in choices:
        trace = space.trace_space(trace_basis)
        for backend in ("numpy", "numba"):
            result = solve_advection_diffusion_reaction_hdg(
                _source, velocity, _reaction, _wall, space, diffusion=value, diffusion_stabilization=diffusive,
                advection_stabilization=stabilization, trace_basis=trace_basis, assembly_backend=backend, **RECOVER, **SOLVE)

            def tau(elements):
                """Diffusion stabilization at the face points."""
                return elements.scalar(_tau_law)[1] if diffusive is _tau_law else sidewise(elements, result.tau_diffusion)

            residuals = mixed_residuals(
                space, trace, result.field, result.flux, result.trace, inverse_diffusion=inverse, reaction=_reaction,
                source=_source, tau=tau(PhysicalElements.of(space, trace)), boundary=_wall, velocity=velocity,
                stabilization=reference)
            post = result.postprocessed_field.space
            residuals.update(flux_recovery_residuals(
                space, post, trace, result.postprocessed_flux, result.field, result.flux, result.trace, tau=tau,
                velocity=velocity, stabilization=reference))
            recovered = coupled_primal_recovery(space, post, result.postprocessed_flux, result.field, tau=tau,
                                                inverse_diffusion=inverse, velocity=velocity, stabilization=reference)
            residuals["recovery"] = np.max(np.abs(recovered - result.postprocessed_field.coeffs)) / np.max(np.abs(recovered))
            _assert_small(residuals, label=(trace_basis, backend, reference))


@pytest.mark.parametrize("diffusion", DIFFUSIONS)
@pytest.mark.parametrize("name", CASES)
def test_poisson_solver_equations_and_recoveries(name, diffusion):
    """The public diffusion-reaction solver with constants per element and per face as stabilization."""
    value, inverse = DIFFUSIONS[diffusion]
    space = DGSpace(curved_mesh(name, seed=6), 3, basis_type="dub_orth")
    per_face = 1.0 + np.random.default_rng(3).random((space.mesh.num_tri, 3))
    for trace_basis, reaction, stabilization in (
            ("legendre-modal", 0.0, 3.0), ("legacy-lagrange", _reaction, per_face), ("legendre-modal", _reaction, per_face[:, 0])):
        trace = space.trace_space(trace_basis)
        per_side = stabilization[:, None] if np.ndim(stabilization) == 1 else stabilization
        for backend in ("numpy", "numba"):
            result = solve_diffusion_reaction_hdg(
                _source, reaction, _wall, space, diffusion=value, stabilization=stabilization, trace_basis=trace_basis,
                assembly_backend=backend, boundary_mode="eliminate", preconditioner=None, **RECOVER, **SOLVE)
            residuals = mixed_residuals(
                space, trace, result.field, result.flux, result.trace, inverse_diffusion=inverse, reaction=reaction,
                source=_source, tau=sidewise(PhysicalElements.of(space, trace), per_side), boundary=_wall)
            post = result.postprocessed_field.space
            residuals.update(flux_recovery_residuals(
                space, post, trace, result.postprocessed_flux, result.field, result.flux, result.trace,
                tau=lambda elements: sidewise(elements, per_side)))
            residuals.update(primal_recovery_residuals(
                space, post, result.postprocessed_field, result.field, result.flux, inverse_diffusion=inverse))
            _assert_small(residuals, label=(trace_basis, backend))


@pytest.mark.parametrize("name", CASES)
def test_explicit_transport_residual(name):
    """The rate ``F`` of an arbitrary density satisfies ``(F, phi) = (u, b.grad phi) - <flux, phi>``."""
    space = DGSpace(curved_mesh(name, seed=7), 3, basis_type="dub_orth")
    density = space.field(np.random.default_rng(1).normal(size=space.shape))
    jumping = _jumping_velocity(space)
    for trace_basis in ("legendre-modal", "legacy-lagrange"):
        trace = space.trace_space(trace_basis)
        exact = QuadratureVectorField.from_callable(_velocity, space, trace_space=trace)
        for mode, wall in (("eliminate", _wall), ("zero-flux", None)):
            for beta, velocity in ((exact, _velocity), (jumping, jumping)):
                evaluator = UpwindHDGTransportResidual(space, trace_basis=trace_basis, boundary_mode=mode)
                rate, _ = evaluator.evaluate(density, beta, wall)
                _assert_small(transport_residuals(
                    space, trace, density, evaluator.full_trace, velocity=velocity, reaction=0.0, boundary=wall,
                    source=space.field(-rate.coeffs), stabilization="conflict-averaged"), label=(trace_basis, mode))


# --- Properties -------------------------------------------------------------------------------------------------


def _constant_state_error(space):
    """Largest error of ``u = 1`` in a uniform flow with inflow data 1 and a balanced source."""
    beta = QuadratureVectorField.from_callable(_uniform, space, trace_space=space.trace_space("legendre-modal"))
    result = solve_advection_reaction_hdg(
        space.constant(1.0), beta, space.constant(1.0), 1.0, space, assembly_backend="numba", boundary_mode="eliminate",
        trace_basis="legendre-modal", **SOLVE)
    return np.max(np.abs(result.field.values() - 1.0))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_constant_state_on_circular_arcs(order):
    """Quadrature of the arc's metric leaves an error of order ``p + 2``; a richer volume rule removes it."""
    errors = [_constant_state_error(DGSpace(curved_mesh("ellipse", rings), order, basis_type="dub_orth")) for rings in (4, 8)]
    assert np.log2(errors[0] / errors[1]) > order + 1.5, errors
    if order == 3:
        rich = _constant_state_error(DGSpace(curved_mesh("ellipse", 4), order, basis_type="dub_orth", volume_degree=10))
        assert rich < 1.0e-12 < errors[1], (rich, errors)


@pytest.mark.parametrize("order, degree", [(2, 2), (2, 4), (3, 5), (4, 6)])
def test_constant_state_is_exact_on_polynomial_edges(order, degree):
    """The default rules integrate the metric of edges of degree up to ``p + 2``."""
    assert _constant_state_error(DGSpace(curved_mesh("star", 3, degree=degree), order, basis_type="dub_orth")) < 1.0e-12


def _solve_all(space):
    """Fields of one transport, one advection-diffusion-reaction and one Poisson solve with recoveries."""
    trace_basis = "legendre-modal"
    beta = QuadratureVectorField.from_callable(_velocity, space, trace_space=space.trace_space(trace_basis))
    transport = solve_advection_reaction_hdg(
        QuadratureScalar.from_callable(_source, space), beta, QuadratureScalar.from_callable(_reaction, space), _wall, space,
        assembly_backend="numba", boundary_mode="eliminate", trace_basis=trace_basis, **SOLVE)
    mixed = solve_advection_diffusion_reaction_hdg(
        _source, _jumpless(space), _reaction, _wall, space, diffusion=SYMMETRIC, assembly_backend="numba",
        trace_basis=trace_basis, **RECOVER, **SOLVE)
    poisson = solve_diffusion_reaction_hdg(
        space.project_callable(_source), space.zeros(), _wall, space, assembly_backend="numba", boundary_mode="eliminate",
        trace_basis=trace_basis, preconditioner=None, **RECOVER, **SOLVE)
    fields = [transport.field, mixed.field, mixed.postprocessed_field, poisson.field, poisson.postprocessed_field]
    return fields, [mixed.flux, mixed.postprocessed_flux, poisson.flux, poisson.postprocessed_flux]


def _jumpless(space):
    """Velocity projected to the DG space."""
    return space.vector_field([space.project_callable(lambda x, y, i=i: _velocity(x, y)[i]) for i in (0, 1)])


@pytest.mark.parametrize("name", CASES)
def test_numbering_and_edge_directions_do_not_matter(name):
    """The solution at given points does not depend on the order of nodes, elements and vertices."""
    nodes, triangles, curves = curved_arrays(name)
    near_vertices = np.array([[-0.6, -0.6], [0.2, -0.6], [-0.6, 0.2]])
    reference = None
    for seed in (None, 11, 12):
        moved, listed, new = (nodes, triangles, np.arange(len(nodes))) if seed is None else scrambled(nodes, triangles, seed)
        mesh = follow_curves(DGMesh(moved, listed), curves, interior=name != "disk")
        old = np.argsort(new)[mesh.triangles]
        # Sort the vertices of every element, then the elements, by the original numbers.
        within = np.argsort(old, axis=1)
        order = np.lexsort(np.take_along_axis(old, within, axis=1).T[::-1])
        fields, fluxes = _solve_all(DGSpace(mesh, 3, basis_type="dub_orth", volume_quadrature="symmetric"))
        values = [np.take_along_axis(field.values_at_ref(near_vertices), within, axis=1)[order] for field in fields]
        values += [np.take_along_axis(component, within, axis=1)[order]
                   for flux in fluxes for component in flux.values_at_ref(near_vertices)]
        if reference is None:
            reference = values
        for index, (left, right) in enumerate(zip(values, reference)):
            np.testing.assert_allclose(left, right, atol=1.0e-11 * np.max(np.abs(right)), err_msg=str(index))


def test_zero_curvature_gives_the_affine_solution_everywhere():
    """Straight segments as curves of walls and interior edges change nothing, for every option."""
    base = rectangle_mesh(3, 3)
    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    lines = [SegmentCurve(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    lines += [SegmentCurve((1.0 / 3.0, 0.0), (1.0 / 3.0, 1.0)), SegmentCurve((0.0, 2.0 / 3.0), (1.0, 2.0 / 3.0))]
    curved = follow_curves(base, lines, interior=True)
    assert np.any(np.isin(curved.geometry.edge_ids, curved.int_edges_inds))
    spaces = [DGSpace(mesh, 2, basis_type="dub_orth") for mesh in (base, curved)]
    for left, right in zip(*(sum(_solve_all(space), []) for space in spaces)):
        np.testing.assert_allclose(right.values(), left.values(), atol=1.0e-11)
    coefficients = np.random.default_rng(2).normal(size=(3,) + spaces[0].shape)
    for stabilization in ("upwind", ScaledUpwind(1.5), 3.0, "conflict-averaged-upwind"):
        for backend, mode in (("numpy", "penalty"), ("numba", "eliminate"), ("numba", "zero-flux")):
            fields = [solve_advection_reaction_hdg(
                space.constant(1.0), _jumpless(space), space.constant(30.0), None if mode == "zero-flux" else _wall, space,
                assembly_backend=backend, boundary_mode=mode, advection_stabilization=stabilization,
                trace_basis="legendre-modal", **SOLVE).field for space in spaces]
            np.testing.assert_allclose(fields[1].coeffs, fields[0].coeffs, atol=1.0e-12)
    rates = [UpwindHDGTransportResidual(space).evaluate(space.field(coefficients[0]), space.vector_field(
        [space.field(coefficients[1]), space.field(coefficients[2])]))[0].coeffs for space in spaces]
    np.testing.assert_allclose(rates[1], rates[0], atol=1.0e-11)


@pytest.mark.parametrize("order", [1, 3, 5])
def test_flow_along_a_curved_interface(order):
    """No normal flux through circles in a rotation, so their traces are inactive on every path."""
    circles = [CircleCurve((0.0, 0.0), radius) for radius in (0.4, 0.55, 0.7, 0.85, 1.0)]
    mesh = follow_curves(DGMesh(*annulus_arrays(4, 24, inner=0.4, outer=1.0)), circles, interior=True)
    space = DGSpace(mesh, order, basis_type="dub_orth")
    trace = space.trace_space("legendre-modal")
    beta = QuadratureVectorField.from_callable(_rotation, space, trace_space=trace)
    along = mesh.geometry.edge_slot[mesh.loc2glob_edge] >= 0
    assert np.all(beta.normal_flux[along] == 0.0) and np.all(np.any(beta.normal_flux[~along] != 0.0, axis=-1))
    evaluator = UpwindHDGTransportResidual(space, trace_basis="legendre-modal")
    density = space.project_callable(_source)
    rate, _ = evaluator.evaluate(density, beta)
    assert np.all(evaluator.full_trace[mesh.geometry.edge_ids] == 0.0)
    _assert_small(transport_residuals(space, trace, density, evaluator.full_trace, velocity=_rotation, reaction=0.0,
                                      source=space.field(-rate.coeffs)))
    source, reaction = QuadratureScalar.from_callable(_source, space), space.constant(1.0)
    for backend, mode in (("numpy", "eliminate"), ("numba", "eliminate"), ("numba", "zero-flux")):
        result = solve_advection_reaction_hdg(
            source, beta, reaction, None if mode == "zero-flux" else _wall, space, assembly_backend=backend, boundary_mode=mode,
            trace_basis="legendre-modal", **SOLVE)
        inactive = np.intersect1d(mesh.geometry.edge_ids, mesh.int_edges_inds)
        assert np.all(result.trace.reshape(mesh.num_edg, -1)[inactive] == 0.0)
        _assert_small(transport_residuals(space, trace, result.field, result.trace, velocity=_rotation, reaction=1.0,
                                          source=_source, boundary=None if mode == "zero-flux" else _wall))


# --- Helpers outside the solvers ----------------------------------------------------------------------------------


@pytest.mark.parametrize("straight", [True, False])
def test_cached_local_matrices_use_the_averaged_velocity(straight):
    """Both back ends keep the same local matrices when outflow meets outflow."""
    space = DGSpace(curved_mesh("ellipse", seed=8, straight=straight), 2, basis_type="dub_orth")
    data = (space.project_callable(_source), _jumping_velocity(space), space.constant(30.0), _wall, space)
    left, right = (solve_advection_reaction_hdg(
        *data, assembly_backend=backend, boundary_mode="eliminate", trace_basis="legendre-modal", cache_local_solvers=True,
        advection_stabilization="conflict-averaged-upwind", **SOLVE) for backend in ("numpy", "numba"))
    np.testing.assert_allclose(right.local_solver, left.local_solver, atol=1.0e-13 * np.max(np.abs(left.local_solver)))
    np.testing.assert_allclose(right.element_boundary_mats, left.element_boundary_mats, atol=1.0e-13)


@pytest.mark.parametrize("name", CASES)
def test_stiffness_matrices_and_trace_averages(name):
    space = DGSpace(curved_mesh(name, seed=9), 3, basis_type="dub_orth")
    trace = space.trace_space("legacy-lagrange")
    elements = PhysicalElements.of(space, trace)
    field = space.field(np.random.default_rng(4).normal(size=space.shape))
    gradients = elements.gradients(space)
    expected = np.einsum("Kqid,Kqjd,Kq->Kij", gradients, gradients, elements.dx, optimize=True)
    np.testing.assert_allclose(stiffness_mats(space), expected, atol=1.0e-12 * np.max(np.abs(expected)))
    source = _source(*np.moveaxis(elements.x, -1, 0))
    residual = elements.gradient_moments(np.einsum("Ki,Kqid->Kqd", field.coeffs, gradients), space)
    residual -= elements.volume_moments(source, space)
    np.testing.assert_allclose(scalar_volume_residual(field, source), residual, atol=1.0e-12 * np.max(np.abs(residual)))
    sides, inside = elements.scalar(field)[1], elements.interior_points()
    average = 0.5 * (sides + elements.opposite(sides))
    for values in (trace_from_field_faces(field), project_field_to_trace(field, reduced=False, backend="host")):
        np.testing.assert_allclose(elements.trace(values, trace)[inside], average[inside], atol=1.0e-12)


def test_helpers_without_a_length_ratio_raise():
    """Tables with one stabilization value per face accept only zero on a curved mesh."""
    from hybridge.mixed.local_numpy import (
        diffusion_element_boundary_mats, diffusion_trace_lift, interior_stabilization_mass_blocks, local_solvers_numba,
        local_solvers_numpy)
    from hybridge.mixed.numba import build_diffusion_schur_cache_numba
    from hybridge.mixed.postprocess.adr_recovery import TensorPrimalAssembly

    space = DGSpace(curved_mesh("disk"), 2, basis_type="dub_orth")
    for build in (lambda tau: diffusion_trace_lift(tau, space), lambda tau: diffusion_element_boundary_mats(tau, space),
                  lambda tau: interior_stabilization_mass_blocks(tau, space),
                  lambda tau: local_solvers_numpy(1.0, tau, space), lambda tau: local_solvers_numba(1.0, tau, space)):
        assert np.all(np.isfinite(build(0.0)))
        with pytest.raises(NotImplementedError, match="curved elements"):
            build(2.0)
    np.testing.assert_allclose(local_solvers_numba(1.0, 0.0, space), local_solvers_numpy(1.0, 0.0, space), atol=1.0e-12)
    for build in (lambda: build_diffusion_schur_cache_numba(space.constant(1.0), 2.0, space), lambda: TensorPrimalAssembly(space, None)):
        with pytest.raises(NotImplementedError, match="curved elements"):
            build()


# --- Convergence ------------------------------------------------------------------------------------------------


def _solution(x, y):
    """Smooth solution without symmetry."""
    return np.exp(0.7 * x) * np.cos(1.1 * y) + 0.3 * x * y


def _gradient(x, y):
    """Gradient of the solution."""
    wave = np.exp(0.7 * x)
    return 0.7 * wave * np.cos(1.1 * y) + 0.3 * y, -1.1 * wave * np.sin(1.1 * y) + 0.3 * x


def _advected(x, y):
    """``b.grad u + u`` for the solenoidal velocity."""
    (bx, by), (ux, uy) = _velocity(x, y), _gradient(x, y)
    return bx * ux + by * uy + _solution(x, y)


def _diffusive_flux(tensor):
    """``-K grad u``."""
    return lambda x, y: tuple(-np.einsum("ij,j...->i...", tensor, np.stack(_gradient(x, y))))


def _full_source(tensor):
    """``div(b u - K grad u) + u``."""
    def source(x, y):
        """Evaluate the source."""
        wave = np.exp(0.7 * x)
        along, across, mixed = 0.49 * wave * np.cos(1.1 * y), -1.21 * wave * np.cos(1.1 * y), -0.77 * wave * np.sin(1.1 * y) + 0.3
        return _advected(x, y) - tensor[0, 0] * along - tensor[1, 1] * across - (tensor[0, 1] + tensor[1, 0]) * mixed
    return source


def star_errors(order, degree, rings):
    """Errors of transport, and of the field and flux of advection-diffusion-reaction, on the star."""
    space, points = DGSpace(curved_mesh("star", rings, degree=degree), order, basis_type="dub_orth"), 2 * order + 2
    beta = QuadratureVectorField.from_callable(_velocity, space, trace_space=space.trace_space("legendre-modal"))
    transport = solve_advection_reaction_hdg(
        QuadratureScalar.from_callable(_advected, space), beta, space.constant(1.0), _solution, space,
        assembly_backend="numba", boundary_mode="eliminate", trace_basis="legendre-modal", **SOLVE)
    mixed = solve_advection_diffusion_reaction_hdg(
        _full_source(np.eye(2)), _jumpless(space), 1.0, _solution, space, assembly_backend="numba", trace_basis="legendre-modal",
        hdg_postprocess="none", **SOLVE)
    return [evaluate_scalar_error(result.field, _solution, volume_quad_1d=points).metrics.l2 for result in (transport, mixed)] + [
        evaluate_vector_error(mixed.flux, _diffusive_flux(np.eye(2)), volume_quad_1d=points).metrics.l2]


@pytest.mark.parametrize("order, degree", [(1, 2), (2, 2), (3, 2), (3, 4)])
def test_star_with_polynomial_edges_converges(order, degree):
    """Transport and advection-diffusion-reaction reach ``p + 1`` with edges of degree 2 or more."""
    errors = [star_errors(order, degree, rings) for rings in (4, 8)]
    rates = np.log2(np.divide(*errors))
    assert np.all(rates > order + 0.6), (rates, errors)


def ellipse_errors(order, rings):
    """Errors of ``u``, ``q``, the total flux in ``RT_p`` and ``u*`` with a symmetric tensor on the ellipse."""
    space, points = DGSpace(curved_mesh("ellipse", rings), order, basis_type="dub_orth"), 2 * order + 4
    velocity = _jumpless(space)
    result = solve_advection_diffusion_reaction_hdg(
        _full_source(SYMMETRIC), velocity, 1.0, _solution, space, diffusion=SYMMETRIC, assembly_backend="numba",
        trace_basis="legendre-modal", **RECOVER, **SOLVE)

    def total(x, y):
        """``b u - K grad u``."""
        return tuple(b * _solution(x, y) + q for b, q in zip(_velocity(x, y), _diffusive_flux(SYMMETRIC)(x, y)))

    return [evaluate_scalar_error(result.field, _solution, volume_quad_1d=points).metrics.l2,
            evaluate_vector_error(result.flux, _diffusive_flux(SYMMETRIC), volume_quad_1d=points).metrics.l2,
            evaluate_vector_error(result.postprocessed_flux, total, volume_quad_1d=points).metrics.l2,
            evaluate_scalar_error(result.postprocessed_field, _solution, volume_quad_1d=points).metrics.l2]


@pytest.mark.parametrize("order", [1, 2, 3])
def test_recoveries_converge_on_the_ellipse(order):
    """``p + 1`` for the field and both fluxes and ``p + 2`` for ``u*`` where the length ratio varies."""
    errors = [ellipse_errors(order, rings) for rings in (4, 8)]
    rates = np.log2(np.divide(*errors))
    assert np.all(rates > order + np.array([0.6, 0.6, 0.6, 1.6])), (rates, errors)


def _level(x, y):
    """Smooth function whose zero line is a star."""
    return 1.0 - x**2 - y**2 - 0.2 * (x**3 - 3.0 * x * y**2)


def _level_slope(x, y):
    """Gradient of the level function; its Laplacian is -4."""
    return -2.0 * x - 0.6 * (x**2 - y**2), -2.0 * y + 1.2 * x * y


def _level_radius(angle):
    """Radius of the star, by Newton steps."""
    wave, radius = 0.2 * np.cos(3.0 * angle), np.ones_like(angle)
    for _ in range(8):
        radius = radius - (radius**2 + wave * radius**3 - 1.0) / (2.0 * radius + 3.0 * wave * radius**2)
    return radius


def _along_levels(x, y):
    """Solenoidal velocity along the level lines."""
    slope = _level_slope(x, y)
    return slope[1], -slope[0]


def level_errors(order, degree, rings):
    """Errors with data on the true star: closed-wall transport, then ``u``, ``q`` and ``u*`` with wall value 0."""
    nodes, triangles = disk_arrays(rings)
    nodes = nodes * _level_radius(np.arctan2(nodes[:, 1], nodes[:, 0]))[:, None]
    mesh = follow_curves(DGMesh(nodes, triangles), [PolarCurve((0.0, 0.0), _level_radius, degree)])
    space, points = DGSpace(mesh, order, basis_type="dub_orth"), 2 * order + 2

    def carried(x, y):
        """Transport solution."""
        return np.exp(0.5 * x)

    def walled(x, y):
        """Solution that vanishes on the true wall."""
        return _level(x, y) * np.exp(0.5 * x)

    def flux(x, y):
        """``-grad u``."""
        slope = _level_slope(x, y)
        return -np.exp(0.5 * x) * (slope[0] + 0.5 * _level(x, y)), -np.exp(0.5 * x) * slope[1]

    def source(x, y):
        """``b.grad u + u - lap u``."""
        level, slope = _level(x, y), _level_slope(x, y)
        return np.exp(0.5 * x) * (0.5 * level * slope[1] + 0.75 * level + 4.0 - slope[0])

    beta = QuadratureVectorField.from_callable(_along_levels, space, trace_space=space.trace_space("legendre-modal"))
    transport = solve_advection_reaction_hdg(
        QuadratureScalar.from_callable(lambda x, y: carried(x, y) * (1.0 + 0.5 * _level_slope(x, y)[1]), space), beta,
        space.constant(1.0), None, space, assembly_backend="numba", boundary_mode="zero-flux", trace_basis="legendre-modal",
        **SOLVE)
    velocity = space.vector_field([space.project_callable(lambda x, y, i=i: _along_levels(x, y)[i]) for i in (0, 1)])
    mixed = solve_advection_diffusion_reaction_hdg(
        source, velocity, 1.0, 0.0, space, assembly_backend="numba", trace_basis="legendre-modal", **RECOVER, **SOLVE)
    return [evaluate_scalar_error(transport.field, carried, volume_quad_1d=points).metrics.l2,
            evaluate_scalar_error(mixed.field, walled, volume_quad_1d=points).metrics.l2,
            evaluate_vector_error(mixed.flux, flux, volume_quad_1d=points).metrics.l2,
            evaluate_scalar_error(mixed.postprocessed_field, walled, volume_quad_1d=points).metrics.l2]


@pytest.mark.parametrize("order, degree", [(4, 2), (4, 3), (2, 3)])
def test_edges_of_degree_q_limit_the_rates(order, degree):
    """With data on the true wall, edges of degree ``q`` add ``h^(q+1/2)``, and ``h^(q+3/2)`` to ``u`` and ``u*``."""
    rates = np.log2(np.divide(level_errors(order, degree, 4), level_errors(order, degree, 8)))
    expected = np.minimum([order + 1.0, order + 1.0, order + 1.0, order + 2.0], degree + np.array([0.5, 1.5, 0.5, 1.5]))
    assert np.all(rates > expected - 0.4), (rates, expected)
    if order == 4:
        assert np.all(rates < expected + 0.4), (rates, expected)


@pytest.mark.parametrize("order", [2, 4])
def test_flow_across_a_curved_interface_converges(order):
    """Radial flow through a circle where the reaction jumps: ``p + 1`` with arcs, at most 2 with chords."""
    inner, middle, outer, low, high = 0.4, 0.7, 1.0, 1.0, 6.0

    def radial(x, y):
        """Solenoidal radial velocity."""
        return x / (x**2 + y**2), y / (x**2 + y**2)

    def solution(x, y):
        """Continuous solution with a kink at the interface."""
        square = x**2 + y**2
        within = np.exp(-0.5 * low * (np.minimum(square, middle**2) - inner**2))
        return within * np.exp(-0.5 * high * (np.maximum(square, middle**2) - middle**2))

    def reaction(x, y):
        """Piecewise constant reaction."""
        return np.where(np.hypot(x, y) < middle, low, high)

    rates = {}
    for straight in (False, True):
        errors = []
        for rings in (2, 4):
            nodes, triangles = annulus_arrays(2 * rings, 12 * rings, inner=inner, outer=outer)
            mesh = DGMesh(nodes, triangles)
            if not straight:
                mesh = follow_curves(mesh, [CircleCurve((0.0, 0.0), r) for r in (inner, middle, outer)], interior=True)
            space = DGSpace(mesh, order, basis_type="dub_orth")
            beta = QuadratureVectorField.from_callable(radial, space, trace_space=space.trace_space("legendre-modal"))
            result = solve_advection_reaction_hdg(
                space.zeros(), beta, QuadratureScalar.from_callable(reaction, space), solution, space, assembly_backend="numba",
                boundary_mode="eliminate", trace_basis="legendre-modal", **SOLVE)
            errors.append(evaluate_scalar_error(result.field, solution, volume_quad_1d=2 * order + 2).metrics.l2)
        rates[straight] = np.log2(errors[0] / errors[1])
    assert rates[False] > order + 0.6 and rates[True] < 2.6, rates


def test_polar_curve_mesh_has_varying_length_ratio():
    """The meshes above test the point order of the length ratio on reversed edges."""
    mesh = follow_curves(DGMesh(*curved_arrays("star")[:2]), [PolarCurve((0.0, 0.0), lambda a: 1.0 + 0.15 * np.cos(3.0 * a), 4)])
    scale = mesh.geometry.edge_scale(np.linspace(-1.0, 1.0, 9))
    assert np.max(np.abs(scale - scale[:, ::-1])) > 0.05
    for name in ("ellipse", "star"):
        shared = curved_mesh(name, seed=1)
        interface = np.isin(shared.geometry.edge_ids, shared.int_edges_inds)
        scale = shared.geometry.edge_scale(np.linspace(-1.0, 1.0, 9))[interface]
        assert interface.any() and np.max(np.abs(scale - scale[:, ::-1])) > 0.02
