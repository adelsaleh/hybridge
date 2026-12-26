"""Simplices in one, two and three dimensions: reference elements, meshes and DG spaces.

``reference``, ``polynomials`` and ``nodes`` are the lowest level of :mod:`hybridge.core`
for reference-element data. They do not import :mod:`hybridge.core.quadrature` or
:mod:`hybridge.core.space`; those modules build
:class:`~hybridge.core.quadrature.ReferenceElementData` and the triangle spaces on top
of them.

``mesh`` (:class:`~hybridge.core.simplex.mesh.SimplexMesh`), ``chunks`` and ``space``
(:class:`~hybridge.core.simplex.space.SimplexDGSpace`) are the meshes and spaces of the
vectorized NumPy/CuPy HDG solvers in two and three dimensions. ``space`` imports
:mod:`hybridge.core.quadrature`, so this file imports nothing.
"""
