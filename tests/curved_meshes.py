"""Meshes built from arrays, for the tests of curved elements."""

from __future__ import annotations

import numpy as np

from hybridge.core.curves import CircleCurve, EllipseCurve, PolarCurve
from hybridge.core.mesh import DGMesh, follow_curves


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


def scrambled(nodes, triangles, seed: int):
    """Renumber nodes and elements, rotate the vertices of every element and list half of them clockwise.

    The renumbering changes the direction of the edges, which follow the first element of each edge.
    Returns the nodes, the triangles and the new number of every node.
    """
    rng = np.random.default_rng(seed)
    new = rng.permutation(len(nodes))
    moved = np.empty_like(nodes)
    moved[new] = nodes
    triangles = new[triangles][rng.permutation(len(triangles))]
    shift = rng.integers(3, size=(len(triangles), 1))
    triangles = np.take_along_axis(triangles, (np.arange(3) + shift) % 3, axis=1)
    clockwise = rng.random(len(triangles)) < 0.5
    triangles[clockwise] = triangles[clockwise, ::-1]
    return moved, triangles, new


def star_radius(angle):
    """Radius of a smooth star."""
    return 1.0 + 0.15 * np.cos(3.0 * angle)


def curved_arrays(name: str, rings: int = 2, *, degree: int = 4):
    """Return nodes, triangles and curves of one domain with a curved wall and a curved interface.

    ``disk`` has only the wall. The length ratio is constant on the edges of ``disk`` and ``annulus`` and
    varies on those of ``ellipse`` and ``star``, whose edges are polynomials of the given degree.
    """
    if name == "annulus":
        nodes, triangles = annulus_arrays(rings, 5 * rings, inner=0.4, outer=1.0)
        return nodes, triangles, [CircleCurve((0.0, 0.0), radius) for radius in (0.4, 0.7, 1.0)]
    nodes, triangles = disk_arrays(rings)
    middle = (rings // 2) / rings
    if name == "disk":
        return nodes, triangles, [CircleCurve((0.0, 0.0), 1.0)]
    if name == "ellipse":
        center = np.array([0.3, -0.2])
        curves = [EllipseCurve(center, (1.4 * scale, 0.8 * scale), 0.4) for scale in (1.0, middle)]
        return center + nodes @ curves[0].axes.T, triangles, curves
    if name == "star":
        nodes = nodes * star_radius(np.arctan2(nodes[:, 1], nodes[:, 0]))[:, None]
        return nodes, triangles, [PolarCurve((0.0, 0.0), star_radius, degree),
                                  PolarCurve((0.0, 0.0), lambda angle: middle * star_radius(angle), degree)]
    raise ValueError(f"unknown domain {name!r}")


def curved_mesh(name: str, rings: int = 2, *, seed: int | None = None, degree: int = 4, straight: bool = False):
    """Mesh of :func:`curved_arrays` that follows its curves; ``straight`` keeps the chords."""
    nodes, triangles, curves = curved_arrays(name, rings, degree=degree)
    if seed is not None:
        nodes, triangles, _ = scrambled(nodes, triangles, seed)
    mesh = DGMesh(nodes, triangles)
    return mesh if straight else follow_curves(mesh, curves, interior=name != "disk")
