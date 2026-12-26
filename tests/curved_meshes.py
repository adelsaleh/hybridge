"""Disk and annulus meshes built from arrays, for the tests of curved elements."""

from __future__ import annotations

import numpy as np


def disk_arrays(rings: int, *, radius: float = 1.0, center=(0.0, 0.0)):
    """Return nodes and triangles of a disk made of ``rings`` rings of triangles.

    Ring ``i`` has ``6 i`` equally spaced nodes on the circle of radius
    ``radius * i / rings``. Every wall edge belongs to a triangle of its own.
    """
    nodes = [np.zeros((1, 2))]
    offsets = [0, 1]
    for ring in range(1, rings + 1):
        angles = 2.0 * np.pi * np.arange(6 * ring) / (6 * ring)
        nodes.append(ring / rings * np.stack((np.cos(angles), np.sin(angles)), axis=1))
        offsets.append(offsets[-1] + 6 * ring)
    triangles = []
    for ring in range(1, rings + 1):
        def outer(sector, j):
            """Node ``j`` of a sector on the outer side of the ring."""
            return offsets[ring] + (sector * ring + j) % (6 * ring)

        def inner(sector, j):
            """Node ``j`` of a sector on the inner side of the ring."""
            return offsets[ring - 1] + ((sector * (ring - 1) + j) % (6 * (ring - 1)) if ring > 1 else 0)

        for sector in range(6):
            triangles += [(outer(sector, j), outer(sector, j + 1), inner(sector, j)) for j in range(ring)]
            triangles += [(inner(sector, j - 1), outer(sector, j), inner(sector, j)) for j in range(1, ring)]
    return radius * np.concatenate(nodes) + np.asarray(center), np.array(triangles)


def annulus_arrays(layers: int, sectors: int, *, inner: float, outer: float):
    """Return nodes and triangles of an annulus split into ``layers`` by ``sectors`` cells."""
    radii = np.linspace(inner, outer, layers + 1)
    angles = 2.0 * np.pi * np.arange(sectors) / sectors
    nodes = (radii[:, None, None] * np.stack((np.cos(angles), np.sin(angles)), axis=1)).reshape(-1, 2)
    triangles = []
    for layer in range(layers):
        for sector in range(sectors):
            following = (sector + 1) % sectors
            a, b = layer * sectors + sector, layer * sectors + following
            c, d = a + sectors, b + sectors
            triangles += [(a, c, d), (a, d, b)]
    return nodes, np.array(triangles)
