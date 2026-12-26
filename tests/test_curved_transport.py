"""Advection-reaction on curved elements (plan ``curvilinear_elements.md``, stage E)."""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import disk_arrays
from hybridge.core.curved_geometry import CurvedEdges
from hybridge.core.curves import CircleCurve, SegmentCurve
from hybridge.core.mesh import DGMesh, follow_curves, rectangle_mesh
from hybridge.core.quadrature_coefficients import QuadratureScalar, QuadratureVectorField
from hybridge.core.space import DGSpace
from hybridge.diagnostics.errors import evaluate_scalar_error
from hybridge.hdg.stabilization import ScaledUpwind
from hybridge.solvers.advection_reaction import AdvectionReactionHDGSolver, solve_advection_reaction_hdg
from hybridge.transport.residual import UpwindHDGTransportResidual

pytest.importorskip("numba")
UNIT = CircleCurve((0.0, 0.0), 1.0)
OPTIONS = dict(solver="pypardiso", solver_rtol=1.0e-11, trace_basis="legendre-modal", verbose=False)


def _disk(rings=3, *, curved=True):
    """Unit disk, with wall elements on the circle or on its chords."""
    mesh = DGMesh(*disk_arrays(rings))
    return follow_curves(mesh, [UNIT]) if curved else mesh


def _solution(x, y):
    """Smooth solution without symmetry."""
    return np.exp(0.7 * x) * np.cos(1.1 * y) + 0.3 * x * y


def _gradient(x, y):
    """Gradient of :func:`_solution`."""
    wave = np.exp(0.7 * x)
    return 0.7 * wave * np.cos(1.1 * y) + 0.3 * y, -1.1 * wave * np.sin(1.1 * y) + 0.3 * x


def _rotation(x, y):
    """Rigid rotation, tangent to every centred circle."""
    return -y, x


def _through(x, y):
    """Solenoidal velocity that crosses the wall."""
    return 1.0 + 0.3 * y, 0.4 - 0.2 * x


def _source(velocity, reaction=1.0):
    """Return ``div(b u) + r u`` for a solenoidal velocity."""
    def law(x, y):
        """Evaluate the source."""
        (bx, by), (ux, uy) = velocity(x, y), _gradient(x, y)
        return bx * ux + by * uy + reaction * _solution(x, y)
    return law


def _solve(space, velocity, *, boundary_mode="zero-flux", backend="numba", **options):
    """Solve with velocity and source given at the quadrature points and unit reaction."""
    trace = space.trace_space("legendre-modal")
    return solve_advection_reaction_hdg(
        QuadratureScalar.from_callable(_source(velocity), space),
        QuadratureVectorField.from_callable(velocity, space, trace_space=trace),
        space.constant(1.0), None if boundary_mode == "zero-flux" else _solution, space,
        assembly_backend=backend, boundary_mode=boundary_mode, **{**OPTIONS, **options})


def _l2(result, order):
    """L2 error over the domain, with ``2p+2`` points per direction."""
    return evaluate_scalar_error(result.field, _solution, volume_quad_1d=2 * order + 2).metrics.l2


def test_rotation_has_no_normal_flux_through_the_exact_wall():
    fluxes = {}
    for curved in (True, False):
        space = DGSpace(_disk(6, curved=curved), 2, basis_type="dub_orth")
        beta = QuadratureVectorField.from_callable(_rotation, space, trace_space=space.trace_space("legendre-modal"))
        fluxes[curved] = np.max(np.abs(beta.normal_flux[~space.mesh.interior_face_mask]))
    assert fluxes[True] < 1.0e-13 < 1.0e-2 < fluxes[False]


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_closed_wall_problem_converges_and_conserves(order):
    """Rotation inside a closed wall: rate ``p+1`` and an exact integral balance."""
    errors = []
    for rings in ((4, 8) if order > 3 else (6, 12)):
        space = DGSpace(_disk(rings), order, basis_type="dub_orth")
        result = _solve(space, _rotation)
        errors.append(_l2(result, order))
        source = QuadratureScalar.from_callable(_source(_rotation), space)
        np.testing.assert_allclose(result.field.integral(), source.project().integral(), rtol=1.0e-11)
    assert np.log2(errors[0] / errors[1]) > order + 0.6, errors


@pytest.mark.parametrize("boundary_mode", ["eliminate", "penalty"])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_inflow_through_the_wall_converges(order, boundary_mode):
    errors = [_l2(_solve(DGSpace(_disk(rings), order, basis_type="dub_orth"), _through, boundary_mode=boundary_mode),
                  order) for rings in ((4, 8) if order > 3 else (6, 12))]
    assert np.log2(errors[0] / errors[1]) > order + 0.6, errors


def _tau_field(space):
    """Positive stabilization above the normal velocity."""
    return space.project_callable(lambda x, y: 2.0 + 0.3 * x)


@pytest.mark.parametrize("stabilization", [None, ScaledUpwind(1.7), 2.0, _tau_field, "conflict-averaged-upwind"])
@pytest.mark.parametrize("quadrature", [True, False])
def test_numpy_and_numba_agree(stabilization, quadrature):
    """All coefficient forms and stabilizations give one solution on both backends."""
    space = DGSpace(_disk(3), 3, basis_type="dub_orth")
    if stabilization is _tau_field:
        stabilization = _tau_field(space)
    if quadrature:
        beta = QuadratureVectorField.from_callable(_through, space, trace_space=space.trace_space("legendre-modal"))
        source = QuadratureScalar.from_callable(_source(_through), space)
        reaction = QuadratureScalar.from_callable(lambda x, y: 1.0 + 0.2 * x * y, space)
    else:
        beta = space.vector_field([space.project_callable(lambda x, y, i=i: _through(x, y)[i]) for i in (0, 1)])
        source = space.project_callable(_source(_through))
        reaction = space.project_callable(lambda x, y: 1.0 + 0.2 * x * y)
    results = [solve_advection_reaction_hdg(
        source, beta, reaction, _solution, space, assembly_backend=backend, boundary_mode="eliminate",
        advection_stabilization=stabilization, cache_local_solvers=True, **OPTIONS)
        for backend in ("numpy", "numba")]
    np.testing.assert_allclose(results[1].field.values(), results[0].field.values(), atol=1.0e-10)
    np.testing.assert_allclose(results[1].trace, results[0].trace, atol=1.0e-10)
    np.testing.assert_allclose(results[1].local_solver, results[0].local_solver, atol=1.0e-9)


def test_zero_curvature_gives_the_affine_solution():
    base = rectangle_mesh(3, 3)
    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    sides = [SegmentCurve(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    curved = DGMesh(base.node_coords, base.triangles,
                    CurvedEdges.along(sides, base.node_coords, base.edges[base.bnd_edges_inds]))
    assert curved.is_curved
    values = [_solve(DGSpace(mesh, 3, basis_type="dub_orth"), _through, boundary_mode="eliminate").field.values()
              for mesh in (base, curved)]
    np.testing.assert_allclose(values[1], values[0], atol=1.0e-11)


@pytest.mark.parametrize("boundary_mode,velocity", [("zero-flux", _rotation), ("eliminate", _through)])
def test_explicit_residual_matches_the_steady_equation(boundary_mode, velocity):
    """The steady solution satisfies ``F(u_h) = r u_h - f`` with the residual ``F`` of ``-div(b u)``."""
    space = DGSpace(_disk(3), 3, basis_type="dub_orth")
    result = _solve(space, velocity, boundary_mode=boundary_mode)
    beta = QuadratureVectorField.from_callable(velocity, space, trace_space=space.trace_space("legendre-modal"))
    residual = UpwindHDGTransportResidual(space, trace_basis="legendre-modal", boundary_mode=boundary_mode)
    rate, _ = residual.evaluate(result.field, beta, None if boundary_mode == "zero-flux" else _solution)
    source = QuadratureScalar.from_callable(_source(velocity), space).project()
    np.testing.assert_allclose(rate.values(), result.field.values() - source.values(), atol=1.0e-8)
    if boundary_mode == "zero-flux":
        assert abs(rate.integral()) < 1.0e-12


@pytest.mark.parametrize("backend", ["cupy", "raw-cuda"])
def test_device_backends_raise(backend):
    space = DGSpace(_disk(2), 2, basis_type="dub_orth")
    solver = AdvectionReactionHDGSolver(space, assembly_backend=backend, boundary_mode="eliminate", solver="amgx")
    solver.set_problem(space.constant(1.0), space.vector_field([space.constant(1.0), space.zeros()]),
                       space.zeros(), 0.0)
    with pytest.raises(NotImplementedError, match="curved elements"):
        solver.solve()
