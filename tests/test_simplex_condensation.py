"""Static condensation and trace assembly on simplices with batched array operations (``hybridge.hdg.simplex_condensation``).

The blocks here are random, so that nothing relies on the structure of one equation; the
reference is the oracle ``simplex_hdg_mesh.solve_condensed``.
"""

from __future__ import annotations

import numpy as np
import pytest

import simplex_hdg_mesh as oracle
from hybridge.core.simplex.mesh import simplex_mesh
from hybridge.core.simplex.space import SimplexDGSpace
from hybridge.hdg.simplex_condensation import (
    LocalBlocks,
    assemble_trace_system,
    condense_cells,
    expand_trace,
    reconstruct_cells,
    solve_cells,
    trace_layout,
)
from simplex_vectorized import MODULES, cuda_only, host, max_difference, module


def _random_problem(dim: int, name: str, order: int, seed: int = 5):
    """A space and random, well-conditioned local blocks ``(a, b, c, d, f, g)`` and boundary trace on a named mesh."""
    base = oracle.named_mesh(name, dim)
    space = SimplexDGSpace(simplex_mesh(base.vertices, base.cells), order)
    rng = np.random.default_rng(seed)
    count, faces, n_u, n_t = base.num_cells, dim + 1, space.n_u, space.n_t
    m = faces * n_t
    a = 0.3 * rng.standard_normal((count, n_u, n_u)) + 4.0 * np.sqrt(n_u) * np.eye(n_u)
    b, c = rng.standard_normal((count, n_u, m)), rng.standard_normal((count, m, n_u))
    d = rng.standard_normal((count, faces, n_t, n_t)) + 6.0 * m * np.eye(n_t)
    f, g = rng.standard_normal((count, n_u)), rng.standard_normal((count, m))
    known = np.where(base.boundary_faces[:, None], rng.standard_normal((base.num_faces, n_t)), 0.0)
    return base, space, (a, b, c, d, f, g), known


def _block_function(blocks, xp):
    """The function ``(start, stop) -> LocalBlocks`` of the stacked arrays, with fresh copies because solves may overwrite."""
    a, b, c, d, f, g = blocks

    def local_blocks(start, stop):
        """Blocks of the cells ``start:stop``."""
        s = slice(start, stop)
        return LocalBlocks(a=xp.array(a[s]), b_t=xp.array(np.ascontiguousarray(b[s].transpose(0, 2, 1))), c=xp.array(c[s]),
                           d=xp.array(d[s]), f=xp.array(f[s]), g=xp.array(g[s]))

    return local_blocks


def _dense_d(d):
    """The full matrices ``D`` ``(n_K, m, m)`` from their diagonal blocks."""
    count, faces, n_t, _ = d.shape
    full = np.zeros((count, faces, n_t, faces, n_t))
    for face in range(faces):
        full[:, face, :, face, :] = d[:, face]
    return full.reshape(count, faces * n_t, faces * n_t)


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("dim, mesh_name, order", ((2, "cube", 3), (2, "perturbed box", 2), (3, "two cells", 2),
                                                   (3, "cube", 1), (3, "perturbed box", 2)))
def test_assembly_solve_and_reconstruction_equal_the_oracle(name, dim, mesh_name, order):
    """COO and CSR give the oracle's interior system; both reconstructions give its cell unknowns."""
    xp = module(name)
    base, space, blocks, known = _random_problem(dim, mesh_name, order)
    a, b, c, d, f, g = blocks
    expected = oracle.solve_condensed(base, (a, b, c, _dense_d(d)), (f, g), known)
    free = np.flatnonzero(np.repeat(~base.boundary_faces, space.n_t))
    held = np.flatnonzero(np.repeat(base.boundary_faces, space.n_t))
    matrix = expected.matrix[free][:, free].toarray()
    rhs = expected.rhs[free] - expected.matrix[free][:, held] @ known.reshape(-1)[held]
    provider = _block_function(blocks, xp)
    for matrix_format in ("coo", "csr"):
        system, solutions = assemble_trace_system(space, provider, xp.asarray(known), matrix_format=matrix_format)
        assert max_difference(system.csr_matrix().toarray(), matrix) <= 1e-12
        assert max_difference(system.rhs, rhs) <= 1e-12
        trace = expand_trace(space, xp.linalg.solve(xp.asarray(system.csr_matrix().toarray()), system.rhs), xp.asarray(known))
        assert max_difference(trace, expected.uhat) <= 1e-11
        assert max_difference(reconstruct_cells(space, trace, solutions=solutions), expected.u) <= 1e-11
        assert max_difference(reconstruct_cells(space, trace, local_blocks=provider), expected.u) <= 1e-11


@pytest.mark.parametrize("dim", (2, 3))
def test_csr_layout_is_canonical(dim):
    """Columns increase strictly in every row, the diagonal is stored, and every value has one address."""
    space = _random_problem(dim, "perturbed box", 2)[1]
    layout = trace_layout(space.mesh, space.n_t, "csr")
    n_t, rows = space.n_t, layout.num_rows
    assert layout.indptr.dtype == layout.indices.dtype == np.int32
    assert layout.indptr[0] == 0 and layout.indptr[-1] == layout.size == layout.indices.size
    for row in range(rows):
        columns = layout.indices[layout.indptr[row]:layout.indptr[row + 1]]
        assert np.all(np.diff(columns) > 0) and row in columns
    local = np.arange(n_t)
    address = (layout.block_start[..., None, None] + local[:, None] * layout.row_stride[:, :, None, None, None] + local)
    stored = address[layout.block_start < layout.size]
    np.testing.assert_array_equal(np.sort(stored.reshape(-1)), np.arange(layout.size))
    assert address.max() < layout.size + layout.padding


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize("matrix_format", ("coo", "csr"))
def test_result_does_not_depend_on_the_chunks(name, matrix_format):
    """One chunk, chunks of 5 cells and chunks of 1 cell give the same system to rounding of the local solves."""
    xp = module(name)
    _, space, blocks, known = _random_problem(3, "perturbed box", 2)
    provider = _block_function(blocks, xp)
    results = [assemble_trace_system(space, provider, xp.asarray(known), matrix_format=matrix_format, chunk_cells=chunk)
               for chunk in (1000, 5, 1)]
    for system, solutions in results[1:]:
        assert max_difference(system.data, results[0][0].data) <= 1e-13
        assert max_difference(system.rhs, results[0][0].rhs) <= 1e-13
        assert max_difference(solutions.response, results[0][1].response) <= 1e-13


@pytest.mark.parametrize("name", MODULES)
def test_layout_is_reusable_and_local_solutions_are_optional(name):
    """A second assembly on a given layout gives the same values; without ``keep_local_solutions`` nothing is kept."""
    xp = module(name)
    _, space, blocks, known = _random_problem(3, "cube", 2)
    provider = _block_function(blocks, xp)
    layout = trace_layout(space.mesh_for(xp), space.n_t)
    first, _ = assemble_trace_system(space, provider, xp.asarray(known))
    second, solutions = assemble_trace_system(space, provider, xp.asarray(known), layout=layout, keep_local_solutions=False)
    assert solutions is None and second.layout is layout
    np.testing.assert_array_equal(host(first.data), host(second.data))


@cuda_only
def test_local_systems_larger_than_256():
    """The batched solve on the GPU equals LAPACK for 300 unknowns, where ``cupy.linalg.solve`` leaves the batched path."""
    import cupy as cp

    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 300, 300)) + 40.0 * np.eye(300)
    rhs = rng.standard_normal((3, 7, 300))
    assert max_difference(solve_cells(cp.array(a), cp.array(rhs)), solve_cells(a, rhs)) <= 1e-12


@pytest.mark.parametrize("name", MODULES)
def test_singular_local_matrix_raises(name):
    """A singular cell matrix is reported, not propagated as NaN."""
    xp = module(name)
    a = xp.array(np.stack((np.eye(4), np.zeros((4, 4)))))
    with pytest.raises((np.linalg.LinAlgError, RuntimeError, ArithmeticError)):
        solve_cells(a, xp.ones((2, 1, 4)))


def test_condensation_without_g():
    """``g = None`` means a zero transmission right-hand side."""
    _, _, blocks, _ = _random_problem(3, "cube", 1)
    full = _block_function(blocks[:5] + (0.0 * blocks[5],), np)(0, 6)
    without = _block_function(blocks, np)(0, 6)
    without = LocalBlocks(a=without.a, b_t=without.b_t, c=without.c, d=without.d, f=without.f)
    np.testing.assert_array_equal(condense_cells(full).r, condense_cells(without).r)
