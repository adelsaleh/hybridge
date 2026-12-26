"""Simplicial meshes and spaces of the vectorized HDG path (``hybridge.core.simplex.mesh``, ``chunks``, ``space``)."""

from __future__ import annotations

import numpy as np
import pytest

import simplex_hdg_mesh as oracle
from hybridge.core.simplex.chunks import cell_ranges, run_cell_chunks
from hybridge.core.simplex.mesh import kuhn_box_mesh, simplex_mesh
from hybridge.core.simplex.space import SimplexDGField, SimplexDGSpace
from hybridge.runtime import blas_threads
from simplex_hdg_helpers import random_polynomial
from simplex_vectorized import MODULES, cuda_only, host, max_difference, module, on_points

SAME_NAME = ("cells", "faces", "cell_faces", "orientations", "face_cells", "face_sides", "affine_matrices",
             "affine_shifts", "jacobians", "face_ratios", "normals", "vertices")


@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("name", oracle.MESH_NAMES)
def test_mesh_equals_the_oracle(dim, name):
    """Faces, orientations, affine maps, face ratios and normals equal those of the test oracle."""
    expected = oracle.named_mesh(name, dim)
    mesh = simplex_mesh(expected.vertices, expected.cells)
    for field in SAME_NAME:
        assert max_difference(getattr(mesh, field), getattr(expected, field)) <= 1e-13, field
    np.testing.assert_array_equal(mesh.is_boundary_face, expected.boundary_faces)
    np.testing.assert_array_equal(np.sort(np.concatenate((mesh.interior_faces, mesh.boundary_faces))), np.arange(mesh.num_faces))
    identity = np.matmul(mesh.inverse_matrices, mesh.affine_matrices)
    assert max_difference(identity, np.broadcast_to(np.eye(dim), identity.shape)) <= 1e-13
    assert mesh.h == pytest.approx(expected.h, rel=1e-14)


@pytest.mark.parametrize("dim", (2, 3))
def test_kuhn_box_equals_the_oracle(dim):
    """The box mesh numbers vertices and cells as the oracle does."""
    mesh, expected = kuhn_box_mesh(3, dim=dim), oracle.kuhn_box_mesh(dim, 3)
    np.testing.assert_array_equal(mesh.cells, expected.cells)
    np.testing.assert_allclose(mesh.vertices, expected.vertices, atol=1e-15)


def test_box_with_different_divisions_and_sides():
    """Volume, boundary area and closed surfaces on a box with unequal sides and divisions."""
    mesh = kuhn_box_mesh((2, 3, 4), (0.0, -1.0, 2.0), (1.0, 1.0, 5.0))
    assert mesh.num_cells == 2 * 3 * 4 * 6
    assert float(mesh.jacobians.sum()) * 4.0 / 3.0 == pytest.approx(1.0 * 2.0 * 3.0, rel=1e-13)
    areas = 2.0 * mesh.face_ratios  # |F^| = 2
    on_boundary = mesh.is_boundary_face[mesh.cell_faces]
    assert float(areas[on_boundary].sum()) == pytest.approx(2.0 * (2.0 + 3.0 + 6.0), rel=1e-13)
    assert np.abs(np.einsum("kf,kfd->kd", areas, mesh.normals)).max() <= 1e-13


@pytest.mark.parametrize("dim", (2, 3))
def test_two_sides_of_a_face_agree(dim):
    """On an interior face the normals are opposite, the ratios equal, and both cells map the face to the same points."""
    base = oracle.named_mesh("perturbed box", dim)
    mesh = simplex_mesh(base.vertices, base.cells)
    faces = mesh.interior_faces
    first = mesh.face_cells[faces, 0], mesh.face_sides[faces, 0]
    second = mesh.face_cells[faces, 1], mesh.face_sides[faces, 1]
    assert np.abs(mesh.normals[first] + mesh.normals[second]).max() <= 1e-12
    assert np.abs(mesh.face_ratios[first] - mesh.face_ratios[second]).max() <= 1e-13
    assert len(np.unique(mesh.orientations)) == (2 if dim == 2 else 6)


def test_invalid_meshes_are_rejected():
    """Flat cells, a face with three cells, and vertex numbers out of range raise ``ValueError``."""
    square = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="zero volume"):
        simplex_mesh(square, [[0, 1, 2]])
    with pytest.raises(ValueError, match="more than two cells"):
        simplex_mesh(square, [[0, 1, 3], [0, 1, 4], [0, 1, 5]])
    with pytest.raises(ValueError, match="outside"):
        simplex_mesh(square, [[0, 1, 6]])


@pytest.mark.parametrize("scale", (1e-6, 1e6))
def test_small_and_large_cells_are_accepted(scale):
    """The flatness test is relative to the size of the cell."""
    assert kuhn_box_mesh(1, 0.0, scale, dim=3).num_cells == 6


@cuda_only
def test_device_mesh_holds_the_same_arrays():
    """``on_device`` uploads every array once; ``on_host`` brings them back."""
    import cupy as cp

    mesh = kuhn_box_mesh(2, dim=3)
    device = mesh.on_device()
    assert device.xp is cp and device is mesh.on_device() and device.on_device() is device
    for field in SAME_NAME + ("inverse_matrices", "interior_faces", "boundary_faces"):
        np.testing.assert_array_equal(host(getattr(device, field)), getattr(mesh, field))
        np.testing.assert_array_equal(getattr(device.on_host(), field), getattr(mesh, field))


@pytest.mark.parametrize("count, chunk", ((1, None), (10, 3), (10, 100), (5000, None)))
def test_cell_ranges_cover_the_cells_once(count, chunk):
    """The ranges are contiguous, nonempty, bounded by ``chunk_cells`` and cover every cell."""
    ranges = cell_ranges(count, bytes_per_cell=100_000, chunk_cells=chunk)
    assert ranges[0][0] == 0 and ranges[-1][1] == count
    assert all(a < b for a, b in ranges) and all(x[1] == y[0] for x, y in zip(ranges[:-1], ranges[1:]))
    assert chunk is None or max(b - a for a, b in ranges) <= chunk


@pytest.mark.skipif(blas_threads.blas_threads() is None, reason="NumPy does not use OpenBLAS")
@pytest.mark.parametrize("chunk_cells", (100, 1), ids=("one chunk", "many chunks"))
def test_host_chunks_run_with_one_blas_thread(chunk_cells):
    """Every chunk sees one OpenBLAS thread, and the former count returns afterwards, also after an error."""
    setter = blas_threads._thread_functions()[1]
    former = blas_threads.blas_threads()
    seen = []
    try:
        setter(3)
        run_cell_chunks(lambda start, stop: seen.append(blas_threads.blas_threads()), 40, bytes_per_cell=8, chunk_cells=chunk_cells)
        assert seen == [1] * len(cell_ranges(40, bytes_per_cell=8, chunk_cells=chunk_cells))
        assert blas_threads.blas_threads() == 3
        with pytest.raises(ZeroDivisionError):
            run_cell_chunks(lambda start, stop: 1 // 0, 40, bytes_per_cell=8, chunk_cells=chunk_cells)
        assert blas_threads.blas_threads() == 3
        with blas_threads.single_blas_thread():
            with blas_threads.single_blas_thread():
                pass
            assert blas_threads.blas_threads() == 1  # the inner block does not end the outer one
        assert blas_threads.blas_threads() == 3
    finally:
        setter(former)


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("basis", ("orthonormal", "bernstein"))
def test_projection_and_moments(name, dim, basis):
    """Moments equal the oracle, polynomials of degree p are reproduced, and the error norm sees a known difference."""
    xp, order = module(name), 3
    base = oracle.named_mesh("perturbed box", dim)
    space = SimplexDGSpace(simplex_mesh(base.vertices, base.cells), order, basis_type=basis)
    polynomial = random_polynomial(dim, order, seed=3)
    reference = oracle.reference_element(dim, order, basis)
    expected = oracle.cell_load(base, reference, oracle.smooth_solution, oracle.volume_rule(dim, 9))
    moments = space.all_cell_moments(on_points(oracle.smooth_solution), degree=9, xp=xp, chunk_cells=7)
    assert max_difference(moments, expected) <= 1e-13

    field = space.project(on_points(polynomial), xp=xp)
    assert field.xp is xp
    assert field.l2_error(on_points(polynomial)) <= 1e-12
    volume = 2.0**dim
    assert SimplexDGField(space, 0.0 * field.coefficients).l2_error(2.0) == pytest.approx(2.0 * volume**0.5, rel=1e-12)
    constant = space.project(1.5, xp=xp)
    assert constant.l2_error(1.5) <= 1e-12
    # Coefficients of a field as data are integrated exactly.
    assert max_difference(space.cell_moments(constant.coefficients, xp=xp), space.all_cell_moments(1.5, xp=xp)) <= 1e-13


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim", (2, 3))
def test_trace_projection_equals_the_oracle(name, dim):
    """The face projection equals the oracle on all faces and on a selection."""
    xp, order = module(name), 3
    base = oracle.named_mesh("perturbed box", dim)
    space = SimplexDGSpace(simplex_mesh(base.vertices, base.cells), order)
    reference = oracle.reference_element(dim, order, "orthonormal")
    expected = oracle.face_trace_projection(base, reference, "orthonormal", oracle.smooth_solution, oracle.face_rule(dim, 8))
    data = on_points(oracle.smooth_solution)
    assert max_difference(space.project_trace(data, xp=xp), expected) <= 1e-13
    boundary = space.mesh_for(xp).boundary_faces
    assert max_difference(space.project_trace(data, boundary, xp=xp), expected[host(boundary)]) <= 1e-13
    constant = space.project_trace(lambda *x: 0.0 * x[0] + 2.5, xp=xp)
    assert max_difference(space.project_trace(2.5, xp=xp), constant) <= 1e-13
