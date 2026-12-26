"""Curves and maps of curved elements (plan ``curvilinear_elements.md``, stage A)."""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import annulus_arrays, disk_arrays
from hybridge.core.curved_geometry import CurvedEdges, CurvedGeometry
from hybridge.core.curved_kernels import arc_blend
from hybridge.core.curves import CircleCurve, EllipseCurve, SegmentCurve
from hybridge.core.mesh import DGMesh, rectangle_mesh
from hybridge.core.quadrature import _reference_edge_points_from_1d

CENTER = (0.3, -0.2)
RADIUS = 1.7


def _triangle_rule(points_per_direction: int):
    """Collapsed Gauss rule on the reference triangle."""
    x, w = np.polynomial.legendre.leggauss(points_per_direction)
    a, b = np.meshgrid(x, x, indexing="ij")
    points = np.stack((0.5 * (1.0 + a) * (1.0 - b) - 1.0, b), axis=-1).reshape(-1, 2)
    return points, (np.outer(w, w) * 0.5 * (1.0 - b)).ravel()


def _curved(nodes, triangles, curves, *, boundary_only=True):
    """Return the mesh and the geometry of its edges along ``curves``."""
    mesh = DGMesh(nodes, triangles)
    edges = mesh.edges[mesh.bnd_edges_inds] if boundary_only else mesh.edges
    return mesh, CurvedGeometry(mesh, CurvedEdges.along(curves, mesh.node_coords, edges))


def _disk(rings=3):
    """Disk whose wall edges follow the circle."""
    nodes, triangles = disk_arrays(rings, radius=RADIUS, center=CENTER)
    return _curved(nodes, triangles, [CircleCurve(CENTER, RADIUS)])


def _ellipse(rings=3):
    """Rotated ellipse, the image of the disk mesh by a linear map."""
    curve = EllipseCurve(CENTER, (1.4, 0.8), 0.4)
    nodes, triangles = disk_arrays(rings)
    nodes = np.asarray(CENTER) + nodes @ curve.axes.T
    wall = np.arange(nodes.shape[0] - 6 * rings, nodes.shape[0])
    nodes[wall] = curve.point(curve.parameter(nodes[wall]))
    return _curved(nodes, triangles, [curve])


def _annulus():
    """Annulus with a convex and a concave wall."""
    nodes, triangles = annulus_arrays(2, 12, inner=0.5, outer=1.0)
    return _curved(nodes, triangles, [CircleCurve((0.0, 0.0), 0.5), CircleCurve((0.0, 0.0), 1.0)])


def _disk_with_interface():
    """Disk of two rings whose wall and inner ring both follow circles."""
    nodes, triangles = disk_arrays(2)
    curves = [CircleCurve((0.0, 0.0), 0.5), CircleCurve((0.0, 0.0), 1.0)]
    return _curved(nodes, triangles, curves, boundary_only=False)


CASES = {"disk": _disk, "ellipse": _ellipse, "annulus": _annulus, "interface": _disk_with_interface}


def _area(mesh, geometry):
    """Area covered by the affine and the curved elements."""
    points, weights = _triangle_rule(16)
    affine = 2.0 * np.sum(mesh.aff_jacs[geometry.element_slot < 0])
    curved = geometry.jacobian_ratio(points) @ weights @ mesh.aff_jacs[geometry.elements]
    return affine + curved


@pytest.mark.parametrize("alpha", [-1.2, -0.3, 1.0e-9, 1.0e-3, 0.4, 1.5])
def test_arc_blend_reproduces_the_arc_and_its_derivative(alpha):
    t = np.linspace(-1.0, 1.0, 13)
    values = np.array([arc_blend(alpha, value) for value in t])
    chord = np.stack((np.full_like(t, np.cos(alpha)), t * np.sin(alpha)), axis=1)
    arc = np.stack((np.cos(alpha * t), np.sin(alpha * t)), axis=1)
    weight = 0.25 * (1.0 - t**2)[:, None]
    np.testing.assert_allclose(chord + weight * values[:, :2], arc, atol=4.0e-16)
    tangent = np.stack((np.zeros_like(t), np.full_like(t, np.sin(alpha))), axis=1)
    tangent += weight * values[:, 2:] - 0.5 * t[:, None] * values[:, :2]
    exact = alpha * np.stack((-np.sin(alpha * t), np.cos(alpha * t)), axis=1)
    np.testing.assert_allclose(tangent, exact, atol=2.0e-15)
    step = 1.0e-5
    inner = t[1:-1]
    slope = np.array([(np.subtract(arc_blend(alpha, v + step)[:2], arc_blend(alpha, v - step)[:2])) / (2 * step)
                      for v in inner])
    np.testing.assert_allclose(values[1:-1, 2:], slope, atol=1.0e-9)


def test_wall_points_lie_on_the_circle():
    _, geometry = _disk()
    points, tangents = geometry.evaluate_edges(np.linspace(-1.0, 1.0, 9))
    radial = points - np.asarray(CENTER)
    np.testing.assert_allclose(np.linalg.norm(radial, axis=-1), RADIUS, rtol=4.0e-16 * 4)
    assert np.max(np.abs(np.sum(radial * tangents, axis=-1))) < 1.0e-15 * 4
    scale = geometry.edge_scale(np.linspace(-1.0, 1.0, 9))
    half = np.pi / 18.0
    np.testing.assert_allclose(scale, half / np.sin(half), rtol=1.0e-14)


@pytest.mark.parametrize("name, area", [
    ("disk", np.pi * RADIUS**2), ("ellipse", np.pi * 1.4 * 0.8),
    ("annulus", 0.75 * np.pi), ("interface", np.pi)])
def test_area_is_exact(name, area):
    mesh, geometry = CASES[name]()
    np.testing.assert_allclose(_area(mesh, geometry), area, rtol=1.0e-13)
    assert abs(2.0 * np.sum(mesh.aff_jacs) - area) > 1.0e-3 * area


def test_perimeter_is_exact():
    mesh, geometry = _disk()
    t, w = np.polynomial.legendre.leggauss(4)
    lengths = geometry.edge_scale(t) @ w * mesh.edge_jacs[geometry.edge_ids]
    np.testing.assert_allclose(np.sum(lengths), 2.0 * np.pi * RADIUS, rtol=1.0e-14)


@pytest.mark.parametrize("name", CASES)
def test_only_elements_with_a_curved_edge_are_curved(name):
    mesh, geometry = CASES[name]()
    owns = np.any(np.isin(mesh.loc2glob_edge, geometry.edge_ids), axis=1)
    np.testing.assert_array_equal(np.flatnonzero(owns), geometry.elements)
    assert 0 < geometry.elements.size <= mesh.num_tri
    assert np.all(geometry.jacobian_ratio(_triangle_rule(6)[0]) > 0.0)


@pytest.mark.parametrize("name", CASES)
def test_element_map_follows_the_faces(name):
    _, geometry = CASES[name]()
    t = np.linspace(-1.0, 1.0, 7)
    faces = geometry.face_points(t)
    reference = _reference_edge_points_from_1d(t)
    for face in range(3):
        np.testing.assert_allclose(geometry.map_points(reference[:, face]), faces[:, face], atol=2.0e-15)


@pytest.mark.parametrize("name", CASES)
def test_jacobian_is_the_derivative_of_the_map(name):
    _, geometry = CASES[name]()
    points = np.array([[-0.5, -0.4], [0.2, -0.7], [-0.8, 0.5], [-0.98, -0.97]])
    _, jacobians = geometry.evaluate(points)
    step = 1.0e-5
    for j in range(2):
        shift = step * np.eye(2)[j]
        slope = (geometry.map_points(points + shift) - geometry.map_points(points - shift)) / (2.0 * step)
        np.testing.assert_allclose(jacobians[..., j], slope, atol=1.0e-10)


@pytest.mark.parametrize("name", CASES)
def test_piola_normal_identity_and_closed_elements(name):
    """``g G^-T n^ = s n`` on every face and ``oint n ds = 0`` on every element."""
    mesh, geometry = CASES[name]()
    t, w = np.polynomial.legendre.leggauss(12)
    reference = _reference_edge_points_from_1d(t)
    normals, scale = geometry.face_normals(t), geometry.face_scale(t)
    parent = mesh.normals[geometry.elements]
    for face in range(3):
        gradient, ratio = geometry.parent_jacobians(reference[:, face])
        cofactor = ratio[..., None, None] * np.linalg.inv(gradient).swapaxes(-1, -2)
        np.testing.assert_allclose(np.einsum("kqij,kj->kqi", cofactor, parent[:, face]),
                                   scale[:, face, :, None] * normals[:, face], atol=1.0e-13)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0, rtol=1.0e-14)
    total = np.einsum("kfqi,kfq,q,kf->ki", normals, scale, w, mesh.jacs_el_fc[geometry.elements])
    np.testing.assert_allclose(total, 0.0, atol=1.0e-14)


def test_both_sides_of_a_curved_interface_agree_bitwise():
    mesh, geometry = _disk_with_interface()
    t = np.polynomial.legendre.leggauss(7)[0]
    points, normals, scale = geometry.face_points(t), geometry.face_normals(t), geometry.face_scale(t)
    shared = [edge for edge in geometry.edge_ids if edge in set(mesh.int_edges_inds.tolist())]
    assert len(shared) == 6
    for edge in shared:
        (k0, f0), (k1, f1) = (divmod(int(side), 3) for side in mesh.edge_side_indices[edge])
        s0, s1 = geometry.element_slot[[k0, k1]]
        np.testing.assert_array_equal(points[s0, f0], points[s1, f1][::-1])
        np.testing.assert_array_equal(normals[s0, f0], -normals[s1, f1][::-1])
        np.testing.assert_array_equal(scale[s0, f0], scale[s1, f1][::-1])


def test_reference_derivatives_scale_with_the_element_size():
    """Differences of order ``k`` of the map decrease as ``h^k``, ``k = 2, 3, 4``."""
    half_angles = np.array([0.2, 0.1, 0.05, 0.025])
    line = np.linspace(0.0, 1.0, 9)[:, None]
    paths = [np.array([-0.9, -0.9]) + line * np.array(direction)
             for direction in ((1.6, 0.0), (0.0, 1.6), (0.8, 0.8))]
    sizes = np.empty((half_angles.size, 3))
    for row, alpha in enumerate(half_angles):
        nodes = np.array([[np.cos(alpha), -np.sin(alpha)], [np.cos(alpha), np.sin(alpha)],
                          [np.cos(alpha) - 1.7 * alpha, 0.1 * alpha]])
        _, geometry = _curved(nodes, [[0, 1, 2]], [CircleCurve((0.0, 0.0), 1.0)])
        assert geometry.edge_ids.size == 1
        maps = [geometry.map_points(path)[0] for path in paths]
        sizes[row] = [max(np.max(np.abs(np.diff(values, n=k, axis=0))) for values in maps) for k in (2, 3, 4)]
    rates = np.log2(sizes[:-1] / sizes[1:])
    assert np.all(rates[-1] > np.array([2.0, 3.0, 4.0]) - 0.05), rates


def test_edges_on_straight_segments_give_the_affine_mesh():
    mesh = rectangle_mesh(3, 2, xlim=(0.0, 1.5), ylim=(-0.5, 0.5))
    corners = [(0.0, -0.5), (1.5, -0.5), (1.5, 0.5), (0.0, 0.5)]
    sides = [SegmentCurve(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    geometry = CurvedGeometry(
        mesh, CurvedEdges.along(sides, mesh.node_coords, mesh.edges[mesh.bnd_edges_inds]))
    np.testing.assert_array_equal(np.sort(geometry.edge_ids), mesh.bnd_edges_inds)
    points = _triangle_rule(4)[0]
    np.testing.assert_array_equal(geometry.map_points(points), mesh.map_reference_points(points)[geometry.elements])
    gradient, ratio = geometry.parent_jacobians(points)
    np.testing.assert_allclose(gradient, np.broadcast_to(np.eye(2), gradient.shape), atol=1.0e-15)
    np.testing.assert_allclose(ratio, 1.0, atol=1.0e-15)
    t = np.linspace(-1.0, 1.0, 5)
    np.testing.assert_allclose(geometry.face_scale(t), 1.0, atol=1.0e-15)
    np.testing.assert_allclose(
        geometry.face_normals(t), np.repeat(mesh.normals[geometry.elements][:, :, None], 5, axis=2), atol=1.0e-15)


def test_edge_order_and_direction_of_the_input_do_not_matter():
    mesh, geometry = _disk()
    given = geometry.curved_edges
    flipped = CurvedEdges(given.curves, given.vertices[::-1, ::-1], given.curve_ids[::-1], given.parameters[::-1, ::-1])
    other = CurvedGeometry(mesh, flipped)
    points = _triangle_rule(3)[0]
    np.testing.assert_array_equal(other.elements, geometry.elements)
    np.testing.assert_array_equal(other.map_points(points), geometry.map_points(points))


def test_invalid_curved_edges_are_rejected():
    circle = CircleCurve((0.0, 0.0), 1.0)
    angles = np.array([0.0, 0.3, 0.6])
    mesh = DGMesh(circle.point(angles), [[0, 1, 2]])
    both = CurvedEdges([circle], [[0, 1], [1, 2]], [0, 0], [[0.0, 0.3], [0.3, 0.6]])
    with pytest.raises(ValueError, match="flat angle"):
        CurvedGeometry(mesh, both)
    with pytest.raises(ValueError, match="away from"):
        CurvedGeometry(mesh, CurvedEdges([circle], [[0, 1]], [0], [[0.0, 0.31]]))
    with pytest.raises(ValueError, match="listed twice"):
        CurvedGeometry(mesh, CurvedEdges([circle], [[0, 1], [1, 0]], [0, 0], [[0.0, 0.3], [0.3, 0.0]]))
    with pytest.raises(ValueError, match="not joined"):
        disk = DGMesh(*disk_arrays(2))
        CurvedGeometry(disk, CurvedEdges([circle], [[7, 9]], [0], [[0.0, np.pi / 3.0]]))
    with pytest.raises(ValueError, match="crosses another edge"):
        thin = np.array([[np.cos(0.5), -np.sin(0.5)], [np.cos(0.5), np.sin(0.5)], [0.95, 0.0]])
        CurvedGeometry(DGMesh(thin, [[0, 1, 2]]), CurvedEdges([circle], [[0, 1]], [0], [[-0.5, 0.5]]))
    with pytest.raises(ValueError, match="less than half"):
        circle.edge_blend([[0.0, np.pi]])


def test_curve_parameters_are_inverted():
    s = np.linspace(-3.0, 3.0, 11)
    for curve in (CircleCurve(CENTER, RADIUS), EllipseCurve(CENTER, (1.4, 0.8), 0.4)):
        np.testing.assert_allclose(curve.parameter(curve.point(s)), s, atol=1.0e-14)
    segment = SegmentCurve((0.0, 1.0), (2.0, -1.0))
    np.testing.assert_allclose(segment.parameter(segment.point(s)), s, atol=1.0e-14)
    wrapped = CircleCurve(CENTER, RADIUS).edge_parameters(3.0, -3.0)
    np.testing.assert_allclose(wrapped, [3.0, 2.0 * np.pi - 3.0], atol=1.0e-14)
