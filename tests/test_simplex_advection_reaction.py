"""Vectorized advection-reaction HDG on simplices, NumPy and CuPy (``transport.simplex``, ``solvers.simplex_advection_reaction``).

References: the oracle of the tetrahedral plan (``simplex_hdg_transport``) in 2D and 3D, the
triangle solver with Numba assembly in 2D, polynomial and smooth exact solutions, and
PyPardiso for the AMGX solve.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import simplex_hdg_mesh as oracle
from hybridge.core.simplex.mesh import kuhn_box_mesh, simplex_mesh
from hybridge.core.simplex.space import SimplexDGSpace
from hybridge.hdg.stabilization import ScaledUpwind
from hybridge.solvers.simplex_advection_reaction import solve_advection_reaction_simplex
from hybridge.transport.simplex import SimplexAdvectionReaction, advection_face_weights, inactive_face_gauge
from simplex_hdg_helpers import random_polynomial
from simplex_hdg_transport import mesh_transport_blocks, polynomial_gradient, smooth_transport_source, solve_transport
from simplex_vectorized import BETA, MODULES, cuda_only, host, max_difference, module, on_points

ALPHA = 1.7
STABILIZATIONS = (None, "lax-friedrichs", 2.3)
needs_pardiso = pytest.mark.skipif(importlib.util.find_spec("pypardiso") is None, reason="needs pypardiso")
needs_amgx = pytest.mark.skipif(importlib.util.find_spec("pyamgx") is None, reason="needs pyamgx")


def _space(name: str, dim: int, order: int, **bases) -> tuple[oracle.SimplexMesh, SimplexDGSpace]:
    """The named oracle mesh and the package space on the same vertices and cells."""
    base = oracle.named_mesh(name, dim)
    return base, SimplexDGSpace(simplex_mesh(base.vertices, base.cells), order, **bases)


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("stabilization", STABILIZATIONS)
@pytest.mark.parametrize("basis, trace", (("orthonormal", "orthonormal"), ("bernstein", "lagrange_warp_blend")))
def test_blocks_equal_the_oracle(name, dim, stabilization, basis, trace):
    """``A``, ``B``, ``C`` and ``D`` equal the oracle's for coefficients that differ from cell to cell."""
    xp, order = module(name), 2
    base, space = _space("perturbed box", dim, order, basis_type=basis, trace_basis=trace)
    rng = np.random.default_rng(2)
    beta = BETA[dim] + 0.05 * rng.standard_normal((base.num_cells, dim))
    alpha = 1.0 + rng.random(base.num_cells)
    # The oracle has no check for faces left by beta on both sides; a tau that keeps gamma > 0 avoids them.
    stabilization = 2.0 if stabilization is None else stabilization
    problem = SimplexAdvectionReaction(space, beta=beta, reaction=alpha, stabilization=stabilization, xp=xp)
    reference = oracle.reference_element(dim, order, basis)
    a, b, c, d = mesh_transport_blocks(base, reference, trace, beta=beta, alpha=alpha, stabilization=stabilization)
    blocks = problem(0, base.num_cells)
    assert max_difference(blocks.a, a) <= 1e-13
    assert max_difference(blocks.b_t, b.transpose(0, 2, 1)) <= 1e-13
    assert max_difference(blocks.c, c) <= 1e-13
    n_t = space.n_t
    for f in range(dim + 1):
        rows = slice(f * n_t, (f + 1) * n_t)
        assert max_difference(blocks.d[:, f], d[:, rows, rows]) <= 1e-13


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("mesh_name", oracle.MESH_NAMES)
@pytest.mark.parametrize("stabilization", STABILIZATIONS)
def test_solution_equals_the_oracle(name, dim, mesh_name, stabilization):
    """``u_h`` and ``uhat`` equal the oracle's for a smooth problem, with the same quadrature rules."""
    order = 2
    base, space = _space(mesh_name, dim, order)
    source = smooth_transport_source(BETA[dim], ALPHA)
    degree = 2 * order + 4
    expected = solve_transport(base, oracle.reference_element(dim, order, "orthonormal"), "orthonormal", beta=BETA[dim],
                               alpha=ALPHA, source=source, boundary=oracle.smooth_solution, stabilization=stabilization,
                               rule=oracle.volume_rule(dim, degree), face_rule=oracle.face_rule(dim, degree))
    for matrix_format in ("coo", "csr"):
        result = solve_advection_reaction_simplex(
            space, beta=BETA[dim], reaction=ALPHA, source=on_points(source), boundary=on_points(oracle.smooth_solution),
            stabilization=stabilization, backend=name, solver="direct", matrix_format=matrix_format,
            source_degree=degree, boundary_degree=degree)
        assert result.solution.xp is module(name)
        assert max_difference(result.solution.coefficients, expected.u) <= 1e-11
        assert max_difference(result.trace, expected.uhat) <= 1e-11


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim, order", ((2, 1), (2, 5), (3, 0), (3, 1), (3, 4)))
def test_polynomials_are_reproduced(name, dim, order):
    """A solution of degree p is reproduced to rounding, with and without the kept local solutions."""
    _, space = _space("perturbed box", dim, order)
    exact, gradient = random_polynomial(dim, order, seed=11), polynomial_gradient(dim, order, seed=11)

    def source(points):
        """``beta . grad u + alpha u`` of the polynomial."""
        return gradient(points) @ BETA[dim] + ALPHA * exact(points)

    for keep in (True, False):
        result = solve_advection_reaction_simplex(space, beta=BETA[dim], reaction=ALPHA, source=on_points(source),
                                                  boundary=on_points(exact), backend=name, solver="direct",
                                                  keep_local_solutions=keep)
        assert result.solution.l2_error(on_points(exact)) <= 1e-10


@pytest.mark.parametrize("name", MODULES)
def test_high_degree_on_several_chunks(name):
    """Degree 7 on 48 tetrahedra in chunks of 6 cells reproduces a polynomial of degree 7."""
    space = SimplexDGSpace(kuhn_box_mesh(2, dim=3), 7)
    exact, gradient = random_polynomial(3, 7, seed=2), polynomial_gradient(3, 7, seed=2)
    result = solve_advection_reaction_simplex(space, beta=BETA[3], reaction=ALPHA, backend=name, solver="direct", chunk_cells=6,
                                              source=on_points(lambda x: gradient(x) @ BETA[3] + ALPHA * exact(x)),
                                              boundary=on_points(exact))
    assert result.solution.l2_error(on_points(exact)) <= 1e-9


@pytest.mark.parametrize("order", (1, 3))
@pytest.mark.parametrize("basis", ("bernstein", "dub_orth"))
@pytest.mark.parametrize("kind, trace", (("legacy-lagrange", "lagrange_warp_blend"), ("legendre-modal", "dub_orth")))
def test_triangles_equal_the_numba_solver(order, basis, kind, trace):
    """In 2D the cell unknowns equal those of ``solve_advection_reaction_hdg`` with Numba assembly on two meshes."""
    pytest.importorskip("numba")
    from hybridge.core.space import DGSpace, VectorDGField
    from hybridge.solvers.advection_reaction import solve_advection_reaction_hdg

    boundary = random_polynomial(2, order, seed=41)
    for dg_mesh in oracle.two_dimensional_meshes().values():
        triangles = DGSpace(dg_mesh, order, basis_type=basis)
        source = triangles.project_callable(on_points(smooth_transport_source(BETA[2], ALPHA)))
        beta = VectorDGField(tuple(triangles.constant(value) for value in BETA[2]))
        expected = solve_advection_reaction_hdg(source, beta, triangles.constant(ALPHA), on_points(boundary), triangles,
                                                assembly_backend="numba", solver="direct", boundary_mode="eliminate",
                                                trace_basis=kind, verbose=False)
        space = SimplexDGSpace(simplex_mesh(dg_mesh.node_coords, dg_mesh.triangles), order, basis_type=basis, trace_basis=trace)
        result = solve_advection_reaction_simplex(space, beta=BETA[2], reaction=ALPHA, source=np.asarray(source.coeffs),
                                                  boundary=on_points(boundary), solver="direct")
        assert max_difference(result.solution.coefficients, np.asarray(expected.field.coeffs)) <= 1e-10


@needs_pardiso
@pytest.mark.parametrize("dim, order, divisions", ((2, 1, (8, 16)), (2, 2, (8, 16)), (3, 1, (4, 8)), (3, 2, (4, 8)), (3, 3, (3, 6))))
def test_convergence_rate(dim, order, divisions):
    """The L2 error against the smooth exact solution decreases at a rate near p + 1 (rule with 2p + 2 points per direction)."""
    source = on_points(smooth_transport_source(BETA[dim], ALPHA))
    exact = on_points(oracle.smooth_solution)
    errors = []
    for n in divisions:
        space = SimplexDGSpace(kuhn_box_mesh(n, dim=dim), order)
        result = solve_advection_reaction_simplex(space, beta=BETA[dim], reaction=ALPHA, source=source, boundary=exact,
                                                  source_degree=2 * order + 6, boundary_degree=2 * order + 6)
        assert result.info.relative_residual <= 1e-10
        errors.append(result.solution.l2_error(exact))
    rate = np.log(errors[0] / errors[1]) / np.log(divisions[1] / divisions[0])
    assert order + 0.75 <= rate <= order + 1.4, (rate, errors)


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim", (2, 3))
def test_field_parallel_to_faces(name, dim):
    """With ``beta`` along an axis many faces are parallel to it; their trace is set to zero and polynomials are reproduced."""
    space = SimplexDGSpace(kuhn_box_mesh(3, dim=dim), 2)
    beta = np.eye(dim)[0]
    exact, gradient = random_polynomial(dim, 2, seed=4), polynomial_gradient(dim, 2, seed=4)
    problem = SimplexAdvectionReaction(space, beta=beta, xp=module(name))
    assert int((problem.gauge > 0).sum()) > 0
    result = solve_advection_reaction_simplex(space, beta=beta, reaction=ALPHA, backend=name, solver="direct",
                                              source=on_points(lambda x: gradient(x) @ beta + ALPHA * exact(x)),
                                              boundary=on_points(exact))
    assert result.solution.l2_error(on_points(exact)) <= 1e-10


@pytest.mark.parametrize("name", MODULES)
def test_zero_advection_is_the_projection(name):
    """For ``beta = 0`` every trace is inactive and ``u_h`` is the L2 projection of ``source / reaction``."""
    space = SimplexDGSpace(kuhn_box_mesh(2, dim=3), 2)
    data = on_points(oracle.smooth_solution)
    result = solve_advection_reaction_simplex(space, beta=(0.0, 0.0, 0.0), reaction=2.0, source=data, backend=name, solver="direct")
    expected = 0.5 * space.project(data).coefficients
    assert max_difference(result.solution.coefficients, expected) <= 1e-12


def test_face_weights_and_conflicts():
    """Scaled upwind factors, absolute values, and the error for a field that leaves both cells through a face."""
    space = SimplexDGSpace(oracle_mesh := kuhn_box_mesh(2, dim=3), 1)
    beta = np.broadcast_to(BETA[3], (oracle_mesh.num_cells, 3)).copy()
    flux = np.einsum("kfd,kd->kf", oracle_mesh.normals, beta)
    for stabilization, expected in ((None, np.abs(flux)), (ScaledUpwind(3.0), 3.0 * np.abs(flux)),
                                    ("lax-friedrichs", 2.0 * np.abs(flux)), (0.7, np.full_like(flux, 0.7))):
        tau, gamma = advection_face_weights(beta, oracle_mesh.normals, stabilization)
        assert max_difference(tau, expected) <= 1e-14 and max_difference(gamma, expected - flux) <= 1e-14
    face = oracle_mesh.interior_faces[0]
    first, second = oracle_mesh.face_cells[face]
    normal = oracle_mesh.normals[first, oracle_mesh.face_sides[face, 0]]
    beta[first], beta[second] = normal, -normal
    with pytest.raises(ValueError, match="leaves both cells"):
        SimplexAdvectionReaction(space, beta=beta)
    tau, gamma = advection_face_weights(beta, oracle_mesh.normals, "lax-friedrichs")
    assert np.all(inactive_face_gauge(tau, gamma, oracle_mesh.face_cells, oracle_mesh.face_sides) >= 0.0)
    with pytest.raises(TypeError, match="constant on each cell"):
        SimplexAdvectionReaction(space, beta=(lambda x, y, z: x,) * 3, reaction=lambda x, y, z: x)


def test_one_cell_has_no_global_system():
    """On one cell every trace is prescribed: the result comes from the local solve."""
    space = SimplexDGSpace(simplex_mesh(np.vstack((np.zeros(3), np.eye(3))), [[0, 1, 2, 3]]), 2)
    exact, gradient = random_polynomial(3, 2, seed=8), polynomial_gradient(3, 2, seed=8)
    result = solve_advection_reaction_simplex(
        space, beta=BETA[3], reaction=ALPHA, boundary=on_points(exact),
        source=on_points(lambda x: gradient(x) @ BETA[3] + ALPHA * exact(x)))
    assert result.system is None and result.info is None
    assert result.solution.l2_error(on_points(exact)) <= 1e-12


@cuda_only
@needs_amgx
@needs_pardiso
@pytest.mark.parametrize("order", (1, 2, 3, 4))
@pytest.mark.parametrize("matrix_format", ("coo", "csr"))
def test_amgx_equals_pardiso(order, matrix_format):
    """Assembly and AMGX solve on the GPU give the solution of the host path with PyPardiso."""
    space = SimplexDGSpace(kuhn_box_mesh(4, dim=3), order)
    data = dict(beta=BETA[3], reaction=ALPHA, source=on_points(smooth_transport_source(BETA[3], ALPHA)),
                boundary=on_points(oracle.smooth_solution), matrix_format=matrix_format)
    expected = solve_advection_reaction_simplex(space, **data)
    result = solve_advection_reaction_simplex(space, backend="cupy", **data)
    assert result.info.solver == "amgx" and result.info.iterations > 0
    assert result.info.relative_residual <= 1e-11
    assert max_difference(result.solution.coefficients, expected.solution.coefficients) <= 1e-9


@cuda_only
def test_high_degree_on_the_gpu():
    """Degree 10 on the cube (286 unknowns per cell, above the batched limit of ``cupy.linalg.solve``) equals the host."""
    space = SimplexDGSpace(kuhn_box_mesh(1, dim=3), 10)
    data = dict(beta=BETA[3], reaction=ALPHA, source=on_points(smooth_transport_source(BETA[3], ALPHA)),
                boundary=on_points(oracle.smooth_solution), solver="direct")
    expected = solve_advection_reaction_simplex(space, **data)
    result = solve_advection_reaction_simplex(space, backend="cupy", **data)
    assert space.n_u == 286
    assert max_difference(result.solution.coefficients, host(expected.solution.coefficients)) <= 1e-10
