"""Polynomial edges, CAD walls, point location and plots (plan ``curvilinear_elements.md``, stage F)."""

from __future__ import annotations

import numpy as np
import pytest

from curved_meshes import annulus_arrays, disk_arrays
from hybridge.core.curves import CircleCurve, PolarCurve, PolynomialCurve
from hybridge.core.geometry import iter_geometry_path, polygon_from_geo
from hybridge.core.mesh import (
    DGMesh, follow_curves, gmsh_geo_mesh, gmsh_smooth_star_mesh, gmsh_vane_anode_mesh, vane_tip_fillets)
from hybridge.core.space import DGSpace
from hybridge.core.transfer import project_field
from hybridge.io.raster import RasterGeometry

UNIT = CircleCurve((0.0, 0.0), 1.0)


def _area(mesh):
    """Area by quadrature of the element maps."""
    return DGSpace(mesh, 1, volume_quad_1d=14).constant(1.0).integral()


def _star_radius(angle):
    """Radius of a smooth star."""
    return 1.0 + 0.15 * np.cos(3.0 * angle)


def _star(rings, degree):
    """Star made from the disk mesh by moving its vertices along rays."""
    nodes, triangles = disk_arrays(rings)
    nodes = nodes * _star_radius(np.arctan2(nodes[:, 1], nodes[:, 0]))[:, None]
    return follow_curves(DGMesh(nodes, triangles), [PolarCurve((0.0, 0.0), _star_radius, degree)])


def _annulus():
    """Annulus with two curved walls and a curved interface."""
    circles = [CircleCurve((0.0, 0.0), radius) for radius in (0.4, 0.7, 1.0)]
    return follow_curves(DGMesh(*annulus_arrays(4, 20, inner=0.4, outer=1.0)), circles, interior=True)


@pytest.mark.parametrize("degree", [2, 3, 4, 6])
def test_polynomial_edges_approach_the_curve(degree):
    """The distance between edge and curve is ``O(h^(q+1))``."""
    distances = []
    for rings in (4, 8):
        x, y = np.moveaxis(_star(rings, degree).geometry.evaluate_edges(np.linspace(-1, 1, 41))[0], -1, 0)
        distances.append(np.max(np.abs(np.hypot(x, y) - _star_radius(np.arctan2(y, x)))))
    assert np.log2(distances[0] / distances[1]) > degree + 0.6, distances


def test_polynomial_curve_reproduces_its_points_in_both_directions():
    rng = np.random.default_rng(3)
    curve = PolynomialCurve(rng.normal(size=(3, 5, 2)))
    nodes = np.array([-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0])
    samples = curve.point(curve.parameters[:, :1] + 0.5 * (1.0 + nodes))
    np.testing.assert_allclose(samples, curve.points, atol=1.0e-13)
    forward = curve.edge_polynomials(curve.parameters)
    backward = curve.edge_polynomials(curve.parameters[:, ::-1])
    t = 0.37 ** np.arange(3)
    np.testing.assert_allclose(backward @ t, forward @ ((-1.0) ** np.arange(3) * t), atol=1.0e-13)
    with pytest.raises(ValueError, match="whole edge"):
        curve.edge_polynomials([[0.0, 0.5]])
    with pytest.raises(ValueError, match="degree"):
        PolynomialCurve(np.zeros((2, 2, 2)))


def test_cad_curves_become_polynomial_edges(tmp_path):
    """A .geo circle with an elliptic hole: area error of high order, and a lossless cache."""
    pytest.importorskip("gmsh")
    source = tmp_path / "ring.geo"
    source.write_text("""SetFactory("OpenCASCADE");
Circle(1) = {0.1, 0, 0, 1}; Ellipse(2) = {0.1, 0, 0, 0.5, 0.3};
Curve Loop(1) = {1}; Curve Loop(2) = {2}; Plane Surface(1) = {1, 2};
""", encoding="utf-8")
    exact = np.pi * (1.0 - 0.15)
    options = dict(path=source, cache_dir=tmp_path / "cache", log_cache=False)
    errors = {}
    for degree in (2, 5):
        errors[degree] = [abs(_area(gmsh_geo_mesh(size, curved=True, curve_degree=degree, **options)) - exact)
                          for size in (0.3, 0.15)]
    assert np.log2(errors[2][0] / errors[2][1]) > 2.6 and errors[5][1] < 1.0e-9, errors
    fresh = gmsh_geo_mesh(0.3, curved=True, curve_degree=5, **{**options, "cache": False})
    stored = gmsh_geo_mesh(0.3, curved=True, curve_degree=5, **options)
    t = np.linspace(-1.0, 1.0, 7)
    np.testing.assert_array_equal(stored.triangles, fresh.triangles)
    np.testing.assert_allclose(stored.geometry.evaluate_edges(t)[0], fresh.geometry.evaluate_edges(t)[0], atol=1.0e-14)
    assert np.all(np.isin(stored.bnd_edges_inds, stored.geometry.edge_ids))
    assert not gmsh_geo_mesh(0.3, **options).is_curved


def test_iter_wall(tmp_path):
    """Published points on every component, the closed-form area, and meshes without stray nodes."""
    pytest.importorskip("gmsh")
    wall = polygon_from_geo(iter_geometry_path(), samples_per_curve=512)
    np.testing.assert_allclose(wall.bounds, [[4.1053, -4.5526], [8.3938, 4.7196]], atol=1.0e-9)
    published = [  # R, Z in metres, contour ITER_D_2N9J75 v1.7
        (4.2141, -2.5774), (4.5260, -3.0766), (4.4745, -3.2775),  # inner baffle, start of the inner target
        (4.1882, -3.8826), (4.4915, -3.9065), (4.6453, -3.7432),  # inner reflector plate and pumping slot
        (4.8139, -3.7064), (5.1332, -3.8209), (5.2526, -3.9824),  # dome
        (5.2723, -4.2608), (5.5566, -4.5450), (5.5642, -3.9235),  # outer reflector plate, outer target
        (5.7084, -3.4669), (6.1549, -3.2296), (6.2661, -3.0434),  # outer baffle, end of the outer wall
        (8.3938, 0.6354), (6.5524, 3.9256), (4.9354, 4.7196), (4.1053, 0.5402)]  # outer, top and inner wall
    assert np.max(wall.boundary_distance(published)) < 5.0e-4
    exact = 27.9826461245  # polygon of the 24 corners minus the circular segments of both baffles and the dome
    options = dict(path=iter_geometry_path(), cache_dir=tmp_path, log_cache=False)
    for size in (0.4, 0.2):
        curved, straight = (gmsh_geo_mesh(size, curved=flag, **options) for flag in (True, False))
        assert abs(_area(curved) / exact - 1.0) < 1.0e-9 < 1.0e-4 < _area(straight) / exact - 1.0
        assert len(np.unique(curved.triangles)) == len(curved.node_coords)


def test_iter_divertor_with_pumped_region(tmp_path):
    """Free-standing dome: same targets as the closed wall, exact area, one hole."""
    pytest.importorskip("gmsh")
    path = iter_geometry_path(pumped_region=True)
    with pytest.raises(ValueError, match="holes"):
        polygon_from_geo(path, samples_per_curve=8)
    mesh = gmsh_geo_mesh(0.3, path=path, curved=True, cache_dir=tmp_path, log_cache=False)
    assert abs(_area(mesh) / 28.2842673577 - 1.0) < 1.0e-9  # outer loop minus dome, integrated along the curves
    assert len(mesh.node_coords) - mesh.num_edg + mesh.num_tri == 0  # Euler number of a domain with one hole
    lines = mesh.edge_lines(mesh.bnd_edges_inds)
    start, step = lines[:, 0], lines[:, 1] - lines[:, 0]
    published = np.array([  # R, Z in metres, contour ITER_D_2N9J75 v1.7
        (4.4745, -3.2775), (4.1882, -3.8826), (4.4915, -3.9065),  # inner target and reflector plate
        (4.6453, -3.7432), (4.8139, -3.7064), (5.0628, -3.7702), (5.2526, -3.9824),  # top of the dome
        (5.2723, -4.2608), (5.5566, -4.5450), (5.5642, -3.9235), (5.7084, -3.4669)])  # outer plate, target, baffle
    along = np.clip(np.einsum("pnk,nk->pn", published[:, None] - start, step) / np.sum(step**2, axis=1), 0.0, 1.0)
    distance = np.linalg.norm(published[:, None] - start - along[..., None] * step, axis=2).min(axis=1)
    assert np.max(distance) < 6.0e-4, distance


def test_magnetron_walls_are_exact(tmp_path):
    """Areas of the interaction space with sharp and with rounded vane tips."""
    pytest.importorskip("gmsh")
    options = dict(vanes=8, curved=True, cache_dir=tmp_path, log_cache=False)
    radial = [gmsh_vane_anode_mesh(size, **options) for size in (0.25, 0.12)]
    exact = np.pi * (1.35**2 - 0.25) - 0.5 * np.pi * (1.35**2 - 1.0)
    np.testing.assert_allclose([_area(mesh) for mesh in radial], exact, rtol=1.0e-12)
    rounded = gmsh_vane_anode_mesh(0.2, vane_width=0.3, tip_radius=0.04, corner_mesh_size=0.03, **options)
    points = rounded.geometry.evaluate_edges(np.linspace(-1.0, 1.0, 9))[0]
    centres = vane_tip_fillets(anode_radius=1.0, vanes=8, vane_width=0.3, tip_radius=0.04)
    gaps = [np.abs(np.hypot(points[..., 0], points[..., 1]) - radius) for radius in (0.5, 1.0, 1.35)]
    fillets = [np.abs(np.linalg.norm(points - centre, axis=-1) - 0.04) for centre in centres]
    on_wall = np.array([np.max(gap, axis=1) < 1.0e-12 for gap in gaps + fillets])
    np.testing.assert_array_equal(np.count_nonzero(on_wall, axis=0), 1)
    assert np.all(np.any(on_wall, axis=1))
    straight = rounded.edges[np.setdiff1d(rounded.bnd_edges_inds, rounded.geometry.edge_ids)]
    first, second = rounded.node_coords[straight[:, 0]], rounded.node_coords[straight[:, 1]]
    angle = np.round(np.arctan2(*(0.5 * (first + second)).T[::-1]) / (np.pi / 4)) * np.pi / 4
    across = [np.abs(-np.sin(angle) * p[:, 0] + np.cos(angle) * p[:, 1]) for p in (first, second)]
    np.testing.assert_allclose(across, 0.15, atol=1.0e-10)  # only the vane sides are straight


def test_smooth_star_builder(tmp_path):
    pytest.importorskip("gmsh")
    exact = np.pi * (1.5**2 + 0.5 * 0.32**2 - 0.3**2)
    options = dict(hole_radius=0.3, cache_dir=tmp_path, log_cache=False)
    errors = [[abs(_area(gmsh_smooth_star_mesh(size, boundary_points=count, curved=curved, **options)) - exact)
               for count, size in ((40, 0.3), (80, 0.15))] for curved in (True, False)]
    assert errors[0][1] < 1.0e-9 < 1.0e-3 < errors[1][1], errors


@pytest.mark.parametrize("mesh", [_annulus(), _star(4, 4)], ids=["annulus", "star"])
def test_point_location_inverts_the_element_maps(mesh):
    rng = np.random.default_rng(5)
    reference = rng.dirichlet((1.0, 1.0, 1.0), size=12)[:, 1:] * 2.0 - 1.0
    points = mesh.map_reference_points(reference).reshape(-1, 2)
    elements = np.repeat(np.arange(mesh.num_tri), reference.shape[0])
    np.testing.assert_allclose(
        mesh.physical_to_reference(points, elements), np.tile(reference, (mesh.num_tri, 1)), atol=1.0e-11)
    space = DGSpace(mesh, 3, basis_type="dub_orth")
    field = space.field(rng.normal(size=space.shape))
    np.testing.assert_allclose(field.values_at_xy(points), field.values_at_ref(reference).ravel(), atol=1.0e-9)


def test_points_near_curved_walls_have_the_right_owner():
    """Points between a wall and its chord belong to the domain only on the outer wall."""
    mesh = _annulus()
    angle = np.pi / 20.0 + 2.0 * np.pi * np.arange(20) / 20.0
    ray = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    values = DGSpace(mesh, 1).constant(1.0).values_at_xy(
        np.concatenate([radius * ray for radius in (0.399, 0.401, 0.999, 1.001)]))
    np.testing.assert_array_equal(np.isfinite(values).reshape(4, 20).all(axis=1), [False, True, True, False])
    assert not np.any(np.isfinite(values[:20])) and not np.any(np.isfinite(values[60:]))
    with pytest.raises(ValueError, match="too far"):
        curved = mesh.geometry.elements[:1]
        mesh.physical_to_reference(np.array([[50.0, 80.0]]), curved)


def test_transfer_between_curved_meshes():
    source, target = (DGSpace(follow_curves(DGMesh(*disk_arrays(rings)), [UNIT]), 3, basis_type="dub_orth")
                      for rings in (6, 5))
    ones, _ = project_field(source.project_callable(lambda x, y: 1.0 + 0.0 * x), target, verbose=False)
    np.testing.assert_allclose(ones.values(), 1.0, atol=1.0e-11)
    smooth = lambda x, y: np.exp(x) * np.cos(y)  # noqa: E731
    moved, _ = project_field(source.project_callable(smooth), target, verbose=False)
    np.testing.assert_allclose(moved.values(), target.project_callable(smooth).values(), atol=2.0e-4)


def test_raster_covers_the_disk_and_not_its_polygon():
    mesh = follow_curves(DGMesh(*disk_arrays(2)), [UNIT])
    raster = RasterGeometry.from_mesh(mesh, 160, 160)
    x, y = raster.pixel_centres()
    np.testing.assert_array_equal(raster.element_ids.reshape(160, 160) >= 0, np.hypot(x, y) < 1.0)
    space = DGSpace(mesh, 4, basis_type="dub_orth")
    image = raster.evaluate(space, space.project_callable(lambda x, y: x - 0.5 * y).coeffs)
    inside = np.isfinite(image)
    np.testing.assert_allclose(image[inside], (x - 0.5 * y)[inside], atol=2.0e-3)
    lines = raster.mesh_lines(mesh)
    assert lines.shape[0] == 2 * (mesh.num_edg - 12 + 12 * 16)


def test_plots_draw_the_arcs():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    from hybridge.io.figures import add_matplotlib_mesh
    from hybridge.io.matplotlib import MatplotlibRasterPanels

    mesh = follow_curves(DGMesh(*disk_arrays(2)), [UNIT])
    wall = mesh.edge_lines(mesh.bnd_edges_inds)
    assert wall.shape == (12 * 16, 2, 2)
    np.testing.assert_allclose(np.linalg.norm(wall, axis=-1), 1.0, atol=1.0e-14)
    figure, ax = plt.subplots()
    (artist,) = add_matplotlib_mesh(ax, mesh)
    assert len(artist.get_segments()) == mesh.num_edg - 12 + 12 * 16
    (cropped,) = add_matplotlib_mesh(ax, mesh, bounds=(0.9, 1.1, -0.2, 0.2))
    assert 0 < len(cropped.get_segments()) < len(artist.get_segments())
    plt.close(figure)
    with MatplotlibRasterPanels([("u", np.zeros((8, 8)))], (-1, 1, -1, 1), size=(300, 200), boundary_mesh=mesh) as panels:
        assert len(panels.images[0].axes.collections[0].get_segments()) == 12 * 16


def test_wireframe_uses_the_curved_edges():
    pytest.importorskip("pyvista")
    from hybridge.io.plot import coarse_mesh_polydata

    mesh = follow_curves(DGMesh(*disk_arrays(2)), [UNIT])
    lines = coarse_mesh_polydata(mesh)
    assert lines.n_lines == mesh.num_edg - 12 + 12 * 16
    assert np.max(np.linalg.norm(lines.points[:, :2], axis=1)) == pytest.approx(1.0, abs=1.0e-6)
