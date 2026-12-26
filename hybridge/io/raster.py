"""Fixed-view, discontinuous DG sampling for device image renderers.

Only mesh geometry and basis tables are used on the host. The cached sparse
sampling operator evaluates changing coefficients with cuSPARSE on the device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybridge.runtime.logging import timed_call
from hybridge.runtime.precision import REAL_DTYPE
from hybridge.io.live import expanding_color_limits


def _mesh_box(mesh):
    """Lower and upper corner of the bounding box of a mesh, curved edges included."""
    nodes = np.asarray(mesh.node_coords)
    geometry = getattr(mesh, "geometry", None)
    if geometry is not None:
        nodes = np.concatenate((nodes, mesh.edge_lines(geometry.edge_ids).reshape(-1, 2)))
    return nodes.min(axis=0), nodes.max(axis=0)


def _raster_box(mesh, width: int, height: int):
    """Centre and span of a mesh's raster box: its bounding box enlarged by 4% to the raster aspect ratio."""
    lo, hi = _mesh_box(mesh)
    center = (lo + hi) / 2
    span = (hi - lo) * 1.04
    if np.any(span <= 0):
        raise ValueError("plotting requires a nondegenerate two-dimensional mesh")
    span[0] = max(span[0], span[1] * width / height)
    span[1] = max(span[1], span[0] * height / width)
    return center, span


def raster_bounds(mesh, width: int, height: int) -> tuple[float, float, float, float]:
    """Bounds ``(x0, x1, y0, y1)`` of :meth:`RasterGeometry.from_mesh` for a ``width`` x ``height`` raster."""
    center, span = _raster_box(mesh, width, height)
    lo, hi = center - span / 2, center + span / 2
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


@dataclass(frozen=True)
class RasterGeometry:
    """Pixel ownership on the actual mesh, including holes and DG boundaries."""

    width: int
    height: int
    bounds: tuple[float, float, float, float]
    element_ids: np.ndarray
    reference_points: np.ndarray
    points: np.ndarray | None = None

    @classmethod
    def from_mesh(cls, mesh, width: int, height: int, *, verbose=0):
        """Locate pixel centers in the mesh while preserving its aspect ratio."""
        if width < 2 or height < 2:
            raise ValueError("plot width and height must be at least 2")
        center, span = _raster_box(mesh, width, height)
        lo, hi = center - span / 2, center + span / 2
        x = lo[0] + (np.arange(width) + 0.5) * span[0] / width
        y = hi[1] - (np.arange(height) + 0.5) * span[1] / height
        xx, yy = np.meshgrid(x, y)
        return cls.from_points(mesh, np.column_stack((xx.ravel(), yy.ravel())),
                               width=width, height=height,
                               bounds=(lo[0], hi[0], lo[1], hi[1]), verbose=verbose)

    @classmethod
    def from_points(cls, mesh, points, *, width, height, bounds=None, verbose=0):
        """Cache ownership of a mapped grid, e.g. a polar diagnostic grid.

        Connectivity, basis evaluation and host/device sampling are shared
        with Cartesian rendering. No interpolation across DG faces is used.
        """
        def point_locator():
            """Return Matplotlib's triangle finder for the mesh, which maps points to the index of the triangle that holds them (-1 outside)."""
            from matplotlib.tri import Triangulation

            return Triangulation(nodes[:, 0], nodes[:, 1], mesh.triangles).get_trifinder()

        points = np.asarray(points, dtype=REAL_DTYPE)
        if width < 1 or height < 1 or points.shape != (width*height, 2):
            raise ValueError("points must have shape (width*height, 2)")
        if not np.isfinite(points).all():
            raise ValueError("sampling points must be finite")
        nodes = np.asarray(mesh.node_coords)
        finder, _ = timed_call(f"[raster] building the point locator ({mesh.num_tri:,} triangles, host)", verbose,
                               point_locator)
        owners, _ = timed_call(
            f"[raster] locating {points.shape[0]:,} pixels in the mesh (host)", verbose,
            lambda: np.asarray(finder(points[:, 0], points[:, 1]), dtype=np.int32))
        curved = getattr(mesh, "geometry", None) is not None
        if curved:
            owners = mesh.geometry.locate(points, owners)
        valid = owners >= 0
        ids = owners[valid]
        reference = mesh.physical_to_reference(points[valid], ids) if curved else np.einsum(
            "nij,nj->ni", mesh.inv_aff_mats[ids], points[valid]-mesh.aff_vecs[ids])
        if not np.any(valid):
            raise ValueError("no mesh elements cover this sampling grid")
        if bounds is None:
            lo, hi = _mesh_box(mesh)
            bounds = (lo[0], hi[0], lo[1], hi[1])
        return cls(width, height, bounds, owners, reference, points)

    @property
    def valid_pixels(self):
        """Return flattened indices of pixels inside actual mesh triangles."""
        return np.flatnonzero(self.element_ids >= 0).astype(np.int32)

    @property
    def valid_points(self):
        """Return physical pixel-center coordinates inside actual mesh triangles."""
        if self.points is None:
            raise ValueError("this raster geometry does not retain its pixel coordinates")
        return self.points[self.valid_pixels]

    def sampling_matrix(self, space, *, max_bytes: int = 512 * 1024**2):
        """Build a bounded CSR map from element coefficients to image pixels."""
        from scipy.sparse import csr_matrix

        valid = self.valid_pixels
        ndof = space.el_dof
        nnz = int(valid.size) * ndof
        ncoeff = int(np.prod(space.shape))
        required = nnz * (np.dtype(REAL_DTYPE).itemsize + 4) + (self.element_ids.size + 1) * 4
        if max(nnz, ncoeff) > np.iinfo(np.int32).max or required > max_bytes:
            raise ValueError(
                f"Holoviz sampling map needs {required / 1024**2:.0f} MiB; "
                f"limit is {max_bytes / 1024**2:.0f} MiB. Reduce --plot-width/--plot-height."
            )
        data = np.empty((valid.size, ndof), dtype=REAL_DTYPE)
        # Bound temporary basis work and avoid retaining pixel tables in the
        # DGSpace identity cache. ReferenceElementData owns the basis convention.
        for start in range(0, valid.size, 8192):
            stop = min(start + 8192, valid.size)
            data[start:stop] = space.reference.basis_at(self.reference_points[start:stop])
        columns = (
            self.element_ids[valid, None] * ndof + np.arange(ndof, dtype=np.int32)
        ).astype(np.int32, copy=False)
        offsets = np.empty(self.element_ids.size + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum((self.element_ids >= 0).astype(np.int32) * ndof, out=offsets[1:])
        return csr_matrix((data.ravel(), columns.ravel(), offsets), shape=(self.element_ids.size, ncoeff))

    def evaluate(self, space, coefficients, *, fill: float = np.nan, chunk: int = 1 << 18) -> np.ndarray:
        """Image ``(height, width)`` of DG coefficients ``(K, n)`` of ``space`` at the pixel centres.

        Host evaluation in chunks of pixels, with no sampling matrix, so the memory does not grow
        with pixels x basis size (large meshes at high resolution); ``fill`` outside the mesh.
        """
        coefficients = np.asarray(coefficients).reshape(-1, space.el_dof)
        values = np.full(self.element_ids.size, fill, dtype=np.result_type(coefficients.dtype, REAL_DTYPE))
        valid = self.valid_pixels
        for start in range(0, valid.size, int(chunk)):
            stop = min(start + int(chunk), valid.size)
            basis = space.reference.basis_at(self.reference_points[start:stop])
            values[valid[start:stop]] = np.einsum("cj,cj->c", basis, coefficients[self.element_ids[valid[start:stop]]])
        return values.reshape(self.height, self.width)

    def pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre coordinates ``(x, y)``, each ``(height, width)``, row 0 at the top."""
        x0, x1, y0, y1 = self.bounds
        x = x0 + (np.arange(self.width) + 0.5) * (x1 - x0) / self.width
        y = y1 - (np.arange(self.height) + 0.5) * (y1 - y0) / self.height
        return np.meshgrid(x, y)

    def mesh_lines(self, mesh):
        """Static line coordinates in Holoviz's normalized top-left view."""
        if getattr(mesh, "geometry", None) is not None:
            points = mesh.edge_lines().reshape(-1, 2)
        else:
            triangles = np.asarray(mesh.triangles)
            edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            points = np.asarray(mesh.node_coords)[edges.ravel()].copy()
        xmin, xmax, ymin, ymax = self.bounds
        points[:, 0] = (points[:, 0] - xmin) / (xmax - xmin)
        points[:, 1] = (ymax - points[:, 1]) / (ymax - ymin)
        return points.astype(np.float32)


class DeviceRasterSampler:
    """Keep changing field coefficients, reductions, and pixels on the GPU."""

    def __init__(self, space, geometry: RasterGeometry, *, device_id: int):
        """Upload a fixed sampling map and cache the matching device space."""
        from hybridge.core.device import as_cupy_space
        from hybridge.runtime.optional import require_cupy
        from cupyx.scipy.sparse import csr_matrix

        self.cp = require_cupy()
        self.space = space
        self.geometry = geometry
        self.device_id = device_id
        with self.cp.cuda.Device(device_id):
            self.cspace = as_cupy_space(space, device=device_id)
            matrix = geometry.sampling_matrix(space)
            self.matrix = csr_matrix(
                tuple(self.cp.asarray(a) for a in (matrix.data, matrix.indices, matrix.indptr)),
                shape=matrix.shape,
            )
            # The host builder supplies sorted, unique columns. Avoid any
            # device validation/reduction that might fetch an index to host.
            self.matrix.has_sorted_indices = True
            self.matrix.has_canonical_format = True
            self.valid = self.cp.asarray(geometry.valid_pixels)

    def sample(self, field):
        """Evaluate the field at owned pixels without materializing host coefficients."""
        from hybridge.core.device import as_cupy_coefficients

        if field.space is not self.space:
            raise ValueError("Holoviz's fixed sampling map requires the original DGSpace")
        if (field.device_coefficients_materialized()
                and not field.device_coefficients_materialized(self.device_id)):
            raise ValueError(
                "Holoviz and device fields must use the same CUDA device; "
                "plotting will not stage coefficients through host memory"
            )
        coefficients = as_cupy_coefficients(field, self.cspace, copy=False)
        return self.matrix @ coefficients.reshape(-1)

    def sample_callable(self, function, *, device: bool = False):
        """Evaluate a vectorized callable at the owned pixel centers.

        Pixels outside the mesh are zero, matching :meth:`sample`. By default
        this is a host evaluation and upload, intended for static reference
        panels. ``device=True`` calls ``function`` with CuPy coordinates of the
        cached device pixel centers, for time-dependent analytic panels.
        """
        if device:
            with self.cp.cuda.Device(self.device_id):
                if getattr(self, "_device_points", None) is None:
                    self._device_points = self.cp.asarray(self.geometry.valid_points, dtype=REAL_DTYPE)
                points = self._device_points
                values = self.cp.asarray(function(points[:, 0], points[:, 1]), dtype=REAL_DTYPE)
                full = self.cp.zeros(self.geometry.element_ids.size, dtype=REAL_DTYPE)
                full[self.valid] = self.cp.broadcast_to(values, (points.shape[0],))
            return full
        points = self.geometry.valid_points
        values = np.asarray(function(points[:, 0], points[:, 1]), dtype=REAL_DTYPE)
        values = np.broadcast_to(values, (points.shape[0],))
        with self.cp.cuda.Device(self.device_id):
            full = self.cp.zeros(self.geometry.element_ids.size, dtype=REAL_DTYPE)
            full[self.valid] = self.cp.asarray(values)
        return full

    def image(self, field, *, symmetric: bool = False, limits=None, expand_limits=False):
        """Return R32 indices into a 256-entry LUT and device scalar limits."""
        return self.values_image(self.sample(field), symmetric=symmetric, limits=limits,
                                 expand_limits=expand_limits)

    def values_image(self, values, *, symmetric: bool = False, limits=None, expand_limits=False):
        """Map sampled pixel values to R32 LUT indices and device scalar limits."""
        cp = self.cp
        if expand_limits:
            inside = values[self.valid]
            limits = expanding_color_limits(cp.min(inside), cp.max(inside), limits=limits,
                                            symmetric=symmetric, xp=cp)
        elif limits is None:
            inside = values[self.valid]
            if symmetric:
                extent = cp.maximum(cp.max(cp.abs(inside)), 1.e-30)
                limits = (-extent, extent)
            else:
                minimum, maximum = cp.min(inside), cp.max(inside)
                limits = (minimum, maximum)
        lo, hi = limits
        pixels = values.reshape(self.geometry.height, self.geometry.width)
        normalized = cp.clip((pixels - lo) / cp.maximum(hi - lo, 1.e-30), 0., 1.)
        # Holoviz uses unnormalized LUT coordinates, including for float
        # textures: supply 0..255, not 0..1. Its Vulkan shader applies the
        # colour table with nearest sampling. Only display indices use FP32.
        indices = normalized * 255.
        return indices.astype(cp.float32).reshape(self.geometry.height, self.geometry.width, 1), limits


def subpixel_geometries(mesh, bounds, width: int, height: int, *, supersample: int = 1):
    """Yield one :class:`RasterGeometry` per sub-pixel offset: the samples of an area-averaged raster.

    The raster has ``width`` x ``height`` pixels over ``bounds = (x0, x1, y0, y1)``, row 0 at the top
    (the pixel centres of :meth:`RasterGeometry.from_mesh` for the same bounds). Every pixel is sampled
    at the centres of a regular ``supersample`` x ``supersample`` sub-grid, one geometry per sub-grid
    position; ``supersample=1`` gives the pixel centres. Each geometry is built when requested, so a
    caller can release it before the next one.
    """
    if int(supersample) != supersample or supersample < 1:
        raise ValueError("supersample must be a positive integer")
    x0, x1, y0, y1 = bounds
    dx, dy = (x1 - x0) / width, (y1 - y0) / height
    xs, ys = x0 + (np.arange(width) + .5) * dx, y1 - (np.arange(height) + .5) * dy
    offsets = (np.arange(int(supersample)) + .5) / int(supersample) - .5
    for oy in offsets:
        for ox in offsets:
            xx, yy = np.meshgrid(xs + ox * dx, ys + oy * dy)
            yield RasterGeometry.from_points(mesh, np.column_stack((xx.ravel(), yy.ravel())),
                                             width=width, height=height, bounds=bounds)


def area_sampling_matrix(space, bounds, width: int, height: int, *, supersample: int = 1,
                         max_bytes: int = 2 * 1024**3):
    """Sparse map from DG coefficients of ``space`` to an area-averaged raster, and its empty pixels.

    ``matrix @ coefficients.ravel()`` is the raster (``height * width`` values, row-major, row 0 at the
    top) whose pixels are the mean of the samples of :func:`subpixel_geometries` that lie in the mesh;
    ``mask`` ``(height, width)`` marks the pixels without any (value 0). The map is linear, so it suits
    a field such as a density, applied to every saved state at the cost of one sparse product; a
    nonlinear quantity such as ``|q|^2`` must be formed per sample before averaging. The sum of the
    ``supersample**2`` sampling matrices is held: up to ``supersample**2`` times the memory of
    :meth:`RasterGeometry.sampling_matrix` where the samples of a pixel lie in different elements,
    and about the same where they share one. ``max_bytes`` bounds each sampling matrix.
    """
    from scipy.sparse import diags

    total, counts = None, np.zeros(int(width) * int(height))
    for geometry in subpixel_geometries(space.mesh, bounds, width, height, supersample=supersample):
        matrix = geometry.sampling_matrix(space, max_bytes=max_bytes)
        total = matrix if total is None else total + matrix
        counts += geometry.element_ids >= 0
        del geometry, matrix
    total = (diags(1.0 / np.maximum(counts, 1.0)) @ total).tocsr()
    return total, (counts == 0).reshape(int(height), int(width))


def remove_azimuthal_mean(values, x, y, *, bins: int, mask=None) -> np.ndarray:
    """``values`` minus their azimuthal mean about the origin, the mean interpolated in r.

    The mean is taken over ``bins`` radial bins of the unmasked pixels and interpolated linearly
    in r between the bin centroids: a piecewise-constant mean would leave the radial gradient
    times the bin width (a moire pattern). Masked pixels are returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    radius = np.hypot(x, y)
    valid = np.isfinite(values) if mask is None else (~np.asarray(mask, dtype=bool) & np.isfinite(values))
    edges = np.linspace(0.0, float(radius.max()), int(bins) + 1)
    index = np.minimum(np.digitize(radius, edges) - 1, int(bins) - 1)
    counts = np.bincount(index[valid], minlength=bins)
    sums = np.bincount(index[valid], weights=values[valid], minlength=bins)
    radii = np.bincount(index[valid], weights=radius[valid], minlength=bins)
    filled = counts > 0
    mean = np.interp(radius, radii[filled] / counts[filled], sums[filled] / counts[filled])
    return np.where(valid, values - mean, values)
