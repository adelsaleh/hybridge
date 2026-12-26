r"""Static condensation and trace systems of HDG methods on simplicial meshes, with batched array operations.

An HDG discretization gives on every cell ``K`` the local blocks of

.. math::

    A u - B \hat u = F, \qquad D \hat u - C u = G,

with ``n_u`` cell unknowns and ``m = (d + 1) n_t`` trace unknowns, face after face in the
global vertex order of each face. Eliminating ``u`` gives ``S = D - C A^{-1} B`` and
``r = G + C A^{-1} F``; summed over the cells, with the trace prescribed on the boundary
faces, they form the linear system for ``uhat`` on the interior faces.

This module does not know the equation. It receives a function
``local_blocks(start, stop) -> LocalBlocks`` and runs these stages on chunks of cells, on
NumPy or CuPy arrays:

1. :func:`condense_cells`: one batched LU factorization and one batched product;
2. the prescribed trace moves to the right-hand side;
3. one scatter into the matrix and one into the right-hand side, at the addresses of a
   :class:`TraceLayout`;
4. after the solve, :func:`reconstruct_cells`.

**No two cells write the same address.** On a simplicial mesh two different faces belong
to at most one common cell, so an off-diagonal block of the matrix comes from one cell.
Only the diagonal block and the right-hand side of a face receive two contributions; the
second one goes to an array of its own and is added at the end. Chunks can therefore run
in parallel without locks or atomic operations, and the result does not depend on them.

Every stage has plain arrays as input and output, so a Numba or CUDA kernel can replace
one stage without changing the others.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from hybridge.core.simplex.chunks import run_cell_chunks
from hybridge.core.simplex.mesh import SimplexMesh
from hybridge.core.simplex.space import SimplexDGSpace
from hybridge.runtime.optional import array_module
from hybridge.runtime.precision import REAL_DTYPE

MATRIX_FORMATS = ("coo", "csr")


# ---------------------------------------------------------------------------
# Local blocks and their condensation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LocalBlocks:
    """Local blocks of ``A u - B uhat = F``, ``D uhat - C u = G`` for ``c`` cells.

    ``a`` ``(c, n_u, n_u)``; ``b_t`` ``(c, m, n_u)``, the transpose of ``B``; ``c``
    ``(c, m, n_u)``; ``d`` ``(c, d + 1, n_t, n_t)``, the diagonal blocks of ``D`` (the trace
    of one face never couples to that of another in ``D``); ``f`` ``(c, n_u)``; ``g``
    ``(c, m)`` or ``None`` for zero. ``B`` is stored transposed because its rows are then
    right-hand sides in the layout of the batched solvers. :func:`condense_cells` may
    overwrite ``a``.
    """

    a: Any
    b_t: Any
    c: Any
    d: Any
    f: Any
    g: Any = None


@dataclass(frozen=True, eq=False)
class CondensedCells:
    """``S = D - C A^{-1} B`` ``(c, m, m)``, ``r = G + C A^{-1} F`` ``(c, m)`` and the local solutions of ``c`` cells.

    ``response`` ``(c, m, n_u)`` is the transpose of ``A^{-1} B`` and ``source``
    ``(c, n_u)`` is ``A^{-1} F``, so that ``u_i = source_i + sum_b uhat_b response_{b i}``.
    """

    s: Any
    r: Any
    response: Any
    source: Any


def solve_cells(a, rhs_rows):
    """Solve ``A x = y`` on every cell for the rows ``y`` of ``rhs_rows`` ``(c, k, n)``; return ``x`` in the same layout.

    ``a`` ``(c, n, n)`` is stored by rows. This is the only place where local systems are
    factorized: LAPACK ``gesv`` per matrix on the host, cuBLAS ``getrfBatched`` and
    ``getrsBatched`` on a GPU, for any ``n`` (``cupy.linalg.solve`` treats matrices larger
    than 256 one by one). On a GPU both inputs are overwritten. A singular matrix raises.
    """
    if array_module(a) is np:
        return np.linalg.solve(a, rhs_rows.transpose(0, 2, 1)).transpose(0, 2, 1)
    from hybridge.linalg.gpu.cublas_batched import lu_solve_batched_cublas

    # Rows of rhs_rows are the columns of a column-major right-hand side; trans=True reads A by rows.
    lu_solve_batched_cublas(a, rhs_rows, trans=True, label="local HDG matrices")
    return rhs_rows


def condense_cells(blocks: LocalBlocks) -> CondensedCells:
    """Eliminate the cell unknowns of a chunk of cells: one batched solve with ``m + 1`` right-hand sides, one product."""
    xp = array_module(blocks.a)
    count, m, _ = blocks.b_t.shape
    faces, n_t = blocks.d.shape[1], blocks.d.shape[2]
    solutions = solve_cells(blocks.a, xp.concatenate((blocks.b_t, blocks.f[:, None, :]), axis=1))
    product = xp.matmul(blocks.c, solutions.transpose(0, 2, 1))  # C A^{-1} [B, F]
    s, r = -product[:, :, :m], product[:, :, m]
    by_face = s.reshape(count, faces, n_t, faces, n_t)
    for f in range(faces):
        by_face[:, f, :, f, :] += blocks.d[:, f]
    if blocks.g is not None:
        r = r + blocks.g
    return CondensedCells(s=by_face.reshape(count, m, m), r=r, response=solutions[:, :m], source=solutions[:, m])


# ---------------------------------------------------------------------------
# Addresses of the condensed blocks in the global matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TraceLayout:
    """Where every condensed cell block is stored in the matrix of the interior trace unknowns.

    The unknowns are numbered ``row n_t + a`` with ``row`` the position of the face among
    the interior faces (``mesh.interior_faces``). Entry ``(a, b)`` of the block of cell
    ``K`` that couples its local faces ``f`` (row) and ``g`` (column) is stored at

        ``block_start[K, f, g] + a * row_stride[K, f] + b``.

    A block that is not stored in the matrix (a boundary face, or in the CSR format the
    second contribution to a diagonal block) has ``block_start = size``: the value array
    has ``padding`` extra entries behind its ``size`` values, whose content is never read.
    This keeps the scatter free of masks.

    - ``rows_of_sides`` ``(2, n_K, d + 1)``: for side 0 and side 1 of every face, the row
      number where cell ``K`` is that side of its face ``f``, and ``num_block_rows``
      (an extra row, never read) elsewhere.
    - CSR: ``indptr`` and ``indices`` (columns increasing in every row, diagonal stored),
      ``diagonal_start`` and ``diagonal_stride`` ``(num_block_rows,)``.
    - COO: ``rows`` and ``cols``; the two contributions to a diagonal block are separate
      entries.
    """

    matrix_format: str
    n_t: int
    num_block_rows: int
    size: int
    padding: int
    block_start: Any
    row_stride: Any
    rows_of_sides: Any
    indptr: Any = None
    indices: Any = None
    diagonal_start: Any = None
    diagonal_stride: Any = None
    rows: Any = None
    cols: Any = None

    @property
    def num_rows(self) -> int:
        """Number of unknowns ``num_block_rows * n_t``."""
        return self.num_block_rows * self.n_t


def _index_dtype(largest: int):
    """``int32`` when ``largest`` fits, as sparse libraries prefer and AMGX requires; ``int64`` otherwise."""
    return np.int32 if largest < np.iinfo(np.int32).max else np.int64


def trace_layout(mesh: SimplexMesh, n_t: int, matrix_format: str = "csr") -> TraceLayout:
    """Compute the :class:`TraceLayout` for ``n_t`` trace functions per face, on the arrays' own device.

    It depends on the mesh, on ``n_t`` and on the format only, so one layout serves every
    assembly on the same mesh and degree. The CSR pattern comes from one sort of the
    ``(row face, column face)`` pairs of all cells.
    """
    if matrix_format not in MATRIX_FORMATS:
        raise ValueError(f"matrix_format must be one of {MATRIX_FORMATS}; got {matrix_format!r}")
    xp = mesh.xp
    n_t = int(n_t)
    faces = mesh.dim + 1
    interior = mesh.interior_faces
    n_rows = int(interior.size)
    row_of_face = xp.full(mesh.num_faces, -1, dtype=np.int64)
    row_of_face[interior] = xp.arange(n_rows, dtype=np.int64)
    face_row = row_of_face[mesh.cell_faces]  # (n_K, d+1), -1 on the boundary
    is_second = mesh.face_cells[mesh.cell_faces, 0] != xp.arange(mesh.num_cells)[:, None]
    inside = face_row >= 0
    rows_of_sides = xp.stack((xp.where(inside & ~is_second, face_row, n_rows), xp.where(inside & is_second, face_row, n_rows)))
    row = xp.broadcast_to(face_row[:, :, None], (mesh.num_cells, faces, faces))
    col = xp.broadcast_to(face_row[:, None, :], (mesh.num_cells, faces, faces))
    stored = (row >= 0) & (col >= 0)
    common = {"matrix_format": matrix_format, "n_t": n_t, "num_block_rows": n_rows, "rows_of_sides": rows_of_sides}

    if matrix_format == "coo":
        block_row, block_col = row[stored], col[stored]
        count = int(block_row.size)
        size = count * n_t * n_t
        rank = xp.cumsum(stored.ravel()).reshape(stored.shape) - 1
        local = xp.arange(n_t, dtype=np.int64)
        dtype = _index_dtype(n_rows * n_t)
        shape = (count, n_t, n_t)
        rows = xp.broadcast_to((block_row[:, None] * n_t + local).astype(dtype)[:, :, None], shape).reshape(-1)
        cols = xp.broadcast_to((block_col[:, None] * n_t + local).astype(dtype)[:, None, :], shape).reshape(-1)
        return TraceLayout(size=size, padding=n_t * n_t, block_start=xp.where(stored, rank * n_t * n_t, size),
                           row_stride=xp.full((mesh.num_cells, faces), n_t, dtype=np.int64), rows=rows, cols=cols, **common)

    second_diagonal = is_second[:, :, None] & xp.eye(faces, dtype=bool)[None]
    stored = stored & ~second_diagonal
    keys = row[stored] * n_rows + col[stored]
    count = int(keys.size)
    order = xp.argsort(keys)
    ordered = keys[order]
    position = xp.empty(count, dtype=np.int64)
    position[order] = xp.arange(count, dtype=np.int64)
    block_row, block_col = ordered // max(n_rows, 1), ordered % max(n_rows, 1)
    lengths = xp.bincount(block_row, minlength=n_rows).astype(np.int64)
    pointer = xp.concatenate((xp.zeros(1, dtype=np.int64), xp.cumsum(lengths)))[: n_rows + 1]
    size = count * n_t * n_t

    def start_of(block_rows, positions):
        """Address of entry (0, 0) of the block at ``positions`` in the sorted list, in row ``block_rows``."""
        return n_t * n_t * pointer[block_rows] + n_t * (positions - pointer[block_rows])

    block_start = xp.full(stored.shape, size, dtype=np.int64)
    block_start[stored] = start_of(row[stored], position)
    row_stride = xp.where(inside, n_t * lengths[xp.maximum(face_row, 0)] if n_rows else n_t, n_t)
    dtype = _index_dtype(max(size, n_rows * n_t))
    local = xp.arange(n_t, dtype=np.int64)
    indptr = xp.empty(n_rows * n_t + 1, dtype=dtype)
    indptr[:-1] = (n_t * n_t * pointer[:-1, None] + local * (n_t * lengths)[:, None]).reshape(-1)
    indptr[-1] = size
    indices = xp.empty(size, dtype=dtype)
    starts, strides = start_of(block_row, xp.arange(count)), n_t * lengths[block_row]

    def fill(first, last):
        """Column numbers of the blocks ``first:last``."""
        address = _entry_addresses(starts[first:last], strides[first:last], n_t, xp)
        indices[address] = xp.broadcast_to((block_col[first:last, None] * n_t + local)[:, None, :], address.shape)

    run_cell_chunks(fill, count, bytes_per_cell=3 * 8 * n_t * n_t, xp=xp)
    on_diagonal = xp.flatnonzero(block_row == block_col)
    return TraceLayout(size=size, padding=(2 * faces - 1) * n_t * n_t, block_start=block_start, row_stride=row_stride,
                       indptr=indptr, indices=indices, diagonal_start=starts[on_diagonal],
                       diagonal_stride=strides[on_diagonal], **common)


def _entry_addresses(starts, strides, n_t: int, xp):
    """Addresses ``starts + a * strides + b`` of the entries of square blocks, shape ``starts.shape + (n_t, n_t)``."""
    local = xp.arange(n_t, dtype=np.int64)
    return starts[..., None, None] + local[:, None] * strides[..., None, None] + local


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TraceSystem:
    """The linear system for the trace on the interior faces: a :class:`TraceLayout`, the matrix values and the right-hand side."""

    layout: TraceLayout
    data: Any
    rhs: Any

    def csr_matrix(self):
        """The matrix as a SciPy or CuPy CSR matrix. In the CSR format it shares the arrays; COO entries are summed."""
        layout = self.layout
        if array_module(self.data) is np:
            import scipy.sparse as sparse
        else:
            from hybridge.runtime.optional import require_cupyx_sparse

            sparse = require_cupyx_sparse()
        shape = (layout.num_rows, layout.num_rows)
        if layout.matrix_format == "csr":
            return sparse.csr_matrix((self.data, layout.indices, layout.indptr), shape=shape, copy=False)
        matrix = sparse.coo_matrix((self.data, (layout.rows, layout.cols)), shape=shape).tocsr()
        matrix.sum_duplicates()
        return matrix


@dataclass(frozen=True, eq=False)
class LocalSolutions:
    """``A^{-1} B`` (transposed, ``(n_K, m, n_u)``) and ``A^{-1} F`` ``(n_K, n_u)`` of every cell, kept for the reconstruction."""

    response: Any
    source: Any


LocalBlockFunction = Callable[[int, int], LocalBlocks]


def _cell_bytes(space: SimplexDGSpace) -> int:
    """Bytes of the temporaries of one cell in :func:`assemble_trace_system`."""
    n_u, m = space.n_u, (space.dim + 1) * space.n_t
    return 8 * (2 * n_u * n_u + 5 * m * n_u + 4 * m * m)


def assemble_trace_system(space: SimplexDGSpace, local_blocks: LocalBlockFunction, known_trace, *,
                          layout: TraceLayout | None = None, matrix_format: str = "csr",
                          keep_local_solutions: bool = True, chunk_cells: int | None = None):
    """Condense every cell and assemble the system for the trace on the interior faces.

    ``known_trace`` ``(n_F, n_t)`` holds the prescribed trace on the boundary faces and
    zeros on the interior faces; its array module (NumPy or CuPy) selects where the
    assembly runs, and ``local_blocks`` must return arrays of the same module. Returns
    ``(system, solutions)``: a :class:`TraceSystem` and, with ``keep_local_solutions``, the
    :class:`LocalSolutions` (``8 (m + 1) n_u`` bytes per cell), otherwise ``None``.
    """
    xp = array_module(known_trace)
    mesh = space.mesh_for(xp)
    if tuple(known_trace.shape) != (mesh.num_faces, space.n_t):
        raise ValueError(f"known_trace must have shape {(mesh.num_faces, space.n_t)}; got {tuple(known_trace.shape)}")
    layout = trace_layout(mesh, space.n_t, matrix_format) if layout is None else layout
    n_t, faces, n_rows = space.n_t, space.dim + 1, layout.num_block_rows
    m = faces * n_t
    csr = layout.matrix_format == "csr"
    data = xp.empty(layout.size + layout.padding, dtype=REAL_DTYPE)
    rhs_sides = [xp.zeros((n_rows + 1, n_t), dtype=REAL_DTYPE) for _ in range(2)]
    second_diagonal = xp.zeros((n_rows + 1, n_t, n_t), dtype=REAL_DTYPE) if csr else None
    solutions = None
    if keep_local_solutions:
        solutions = LocalSolutions(response=xp.empty((mesh.num_cells, m, space.n_u), dtype=REAL_DTYPE),
                                   source=xp.empty((mesh.num_cells, space.n_u), dtype=REAL_DTYPE))
    local = xp.arange(n_t, dtype=np.int64)

    def assemble(start, stop):
        """Condense the cells ``start:stop`` and store their contributions."""
        cells = slice(start, stop)
        count = stop - start
        condensed = condense_cells(local_blocks(start, stop))
        known = known_trace[mesh.cell_faces[cells]].reshape(count, m, 1)
        r = (condensed.r - xp.matmul(condensed.s, known)[:, :, 0]).reshape(count, faces, n_t)
        by_face = condensed.s.reshape(count, faces, n_t, faces, n_t)
        address = (layout.block_start[cells][:, :, None, :, None]
                   + layout.row_stride[cells][:, :, None, None, None] * local[:, None, None] + local)
        data[address] = by_face
        for side, target in enumerate(rhs_sides):
            target[layout.rows_of_sides[side, cells]] = r
        if csr:
            for f in range(faces):
                second_diagonal[layout.rows_of_sides[1, cells, f]] = by_face[:, f, :, f, :]
        if solutions is not None:
            solutions.response[cells] = condensed.response
            solutions.source[cells] = condensed.source

    run_cell_chunks(assemble, mesh.num_cells, bytes_per_cell=_cell_bytes(space), xp=xp, chunk_cells=chunk_cells)
    if csr:

        def add_second_side(first, last):
            """Add the second cell's contribution to the diagonal blocks of the rows ``first:last``."""
            address = _entry_addresses(layout.diagonal_start[first:last], layout.diagonal_stride[first:last], n_t, xp)
            data[address] += second_diagonal[first:last]

        run_cell_chunks(add_second_side, n_rows, bytes_per_cell=3 * 8 * n_t * n_t, xp=xp)
    rhs = (rhs_sides[0][:n_rows] + rhs_sides[1][:n_rows]).reshape(-1)
    return TraceSystem(layout=layout, data=data[: layout.size], rhs=rhs), solutions


# ---------------------------------------------------------------------------
# Trace of all faces and reconstruction
# ---------------------------------------------------------------------------


def expand_trace(space: SimplexDGSpace, interior_values, known_trace):
    """Trace coefficients ``(n_F, n_t)`` of all faces from the solution ``(n_I n_t,)`` and the prescribed boundary values."""
    xp = array_module(known_trace)
    trace = known_trace.copy()
    trace[space.mesh_for(xp).interior_faces] = xp.asarray(interior_values).reshape(-1, space.n_t)
    return trace


def reconstruct_cells(space: SimplexDGSpace, trace, *, solutions: LocalSolutions | None = None,
                      local_blocks: LocalBlockFunction | None = None, chunk_cells: int | None = None):
    """Cell coefficients ``u = A^{-1} F + A^{-1} B uhat`` from the trace ``(n_F, n_t)`` of all faces, shape ``(n_K, n_u)``.

    With ``solutions`` this is one batched product. Without them, ``local_blocks`` is
    called again and ``A u = F + B uhat`` is solved on every cell, which needs no memory
    beyond one chunk.
    """
    if solutions is None and local_blocks is None:
        raise ValueError("give the kept local solutions or the function that computes the local blocks")
    xp = array_module(trace)
    mesh = space.mesh_for(xp)
    out = xp.empty((mesh.num_cells, space.n_u), dtype=REAL_DTYPE)

    def reconstruct(start, stop):
        """Recover the cells ``start:stop``."""
        uhat = trace[mesh.cell_faces[start:stop]].reshape(stop - start, 1, -1)
        if solutions is not None:
            out[start:stop] = solutions.source[start:stop] + xp.matmul(uhat, solutions.response[start:stop])[:, 0, :]
            return
        blocks = local_blocks(start, stop)
        out[start:stop] = solve_cells(blocks.a, blocks.f[:, None, :] + xp.matmul(uhat, blocks.b_t))[:, 0, :]

    run_cell_chunks(reconstruct, mesh.num_cells, bytes_per_cell=_cell_bytes(space), xp=xp, chunk_cells=chunk_cells)
    return out


__all__ = [
    "CondensedCells",
    "LocalBlocks",
    "LocalSolutions",
    "TraceLayout",
    "TraceSystem",
    "assemble_trace_system",
    "condense_cells",
    "expand_trace",
    "reconstruct_cells",
    "solve_cells",
    "trace_layout",
]
