r"""HDG equations in physical coordinates, for checking solutions on curved elements.

The package integrates a curved element on its straight parent triangle with converted coefficients.
Here the same equations are evaluated on the curved element itself, for a computed solution. All
geometry follows from the element map ``F`` and its derivative: gradients ``DF^{-T} grad``, the area
element ``det DF``, and along each face the tangent ``DF t``, which gives the outward normal and the
length element. Mesh normals, length ratios and orientation flags are not used. Shared with the
package are ``F``, the reference basis tables and the quadrature rules.

Every function returns residuals divided by the largest term of their equation.
"""

from __future__ import annotations

import numpy as np

from hybridge.core.space import DGField
from hybridge.mixed.postprocess.flux import _trace_basis_at

FACE_DIRECTIONS = np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]])


class PhysicalElements:
    """All elements of a small mesh, at one volume rule and one symmetric face rule.

    ``x`` and ``face_x`` are the physical points, ``normal`` the outward unit normal and ``ds`` the
    length element per unit of the face coordinate, all from the derivative of the element map.
    """

    def __init__(self, mesh, volume_rule, face_rule):
        self.mesh = mesh
        self.points, self.weights = volume_rule
        self.t, self.line_weights = face_rule
        np.testing.assert_allclose(self.t, -self.t[::-1], atol=1.0e-15)
        corners = mesh.node_coords[mesh.triangles]
        self.parent = 0.5 * np.stack((corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1)
        t, one = self.t, np.ones_like(self.t)
        faces = ((t, -one), (-t, t), (-one, -t))
        self.face_points = np.stack([np.stack(pair, axis=-1) for pair in faces]).reshape(-1, 2)
        self.x, self.derivative = self._map(self.points)
        self.dx = np.linalg.det(self.derivative) * self.weights
        self.face_x, self.face_derivative = self._map(self.face_points)
        directions = np.repeat(FACE_DIRECTIONS, t.size, axis=0)
        tangent = np.einsum("Kqij,qj->Kqi", self.face_derivative, directions)
        self.ds = np.linalg.norm(tangent, axis=-1)
        self.normal = np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1) / self.ds[..., None]
        self.face_weight = self.ds * np.tile(self.line_weights, 3)
        self._connect()

    @classmethod
    def of(cls, space, trace_space=None):
        """Use the quadrature rules of a space and of one of its trace spaces."""
        table = space.quad_data
        face_rule = ((table.quads_JGL, table.weights_JGL) if trace_space is None
                     else (trace_space.quads, trace_space.weights))
        return cls(space.mesh, (table.Krf_quads, table.Krf_w), face_rule)

    def _map(self, points):
        """Physical points ``(K, n, 2)`` and ``DF`` ``(K, n, 2, 2)`` of all elements."""
        mesh = self.mesh
        derivative = np.repeat(self.parent[:, None], len(points), axis=1)
        x = mesh.node_coords[mesh.triangles[:, 0]][:, None] + np.einsum("Kqij,qj->Kqi", derivative, points + 1.0)
        if mesh.is_curved:
            x[mesh.geometry.elements], derivative[mesh.geometry.elements] = mesh.geometry.evaluate(points)
        return x, derivative

    def _connect(self):
        """Pair the faces through the global edges and their end vertices."""
        mesh = self.mesh
        start = mesh.triangles
        ends = np.stack((start, np.roll(start, -1, axis=1)), axis=-1)
        edges = mesh.edges[mesh.loc2glob_edge]
        self.forward = np.all(ends == edges, axis=-1)
        assert np.all(self.forward | np.all(ends == edges[..., ::-1], axis=-1))
        slots = mesh.loc2glob_edge.ravel()
        index = np.arange(slots.size)
        first, last = np.full(mesh.num_edg, slots.size), np.full(mesh.num_edg, -1)
        np.minimum.at(first, slots, index)
        np.maximum.at(last, slots, index)
        self.interior_edges = first < last
        self.interior = self.interior_edges[mesh.loc2glob_edge]
        self.other = np.where(index == first[slots], last[slots], first[slots])

    def by_face(self, values):
        """Split the face axis: ``(K, 3 n, ...)`` to ``(K, 3, n, ...)``."""
        return values.reshape((values.shape[0], 3, self.t.size) + values.shape[2:])

    def opposite(self, values):
        """Values ``(K, 3 n, ...)`` seen from the neighbour, which runs along the face backwards."""
        split = self.by_face(values).reshape((-1, self.t.size) + values.shape[2:])
        return split[self.other][:, ::-1].reshape(values.shape)

    def interior_points(self):
        """Mask ``(K, 3 n)`` of the points on interior faces."""
        return np.repeat(self.interior, self.t.size, axis=1)

    def scalar(self, field):
        """Values of a DG field or a function ``f(x, y)`` at the volume and face points."""
        if isinstance(field, DGField):
            return (field.coeffs @ field.space.basis_at(self.points).T,
                    field.coeffs @ field.space.basis_at(self.face_points).T)
        if not callable(field):
            return np.full(self.x.shape[:2], float(field)), np.full(self.ds.shape, float(field))
        return tuple(np.broadcast_to(field(x[..., 0], x[..., 1]), x.shape[:2]).astype(float)
                     for x in (self.x, self.face_x))

    def vector(self, field):
        """Values ``(K, n, 2)`` of a vector field or function; parent-frame fluxes become physical ones."""
        if callable(field):
            parts = [self.scalar(lambda x, y, i=i: field(x, y)[i]) for i in (0, 1)]
        else:
            parts = [self.scalar(component) for component in field.components]
        values = [np.stack(pair, axis=-1) for pair in zip(*parts)]
        if getattr(field, "piola", False):
            values = [self._piola(value, derivative)
                      for value, derivative in zip(values, (self.derivative, self.face_derivative))]
        return values

    def _piola(self, values, derivative):
        """``DF A^{-1} det(A) / det(DF)`` times a flux given on the parent triangle ``A``."""
        factor = np.linalg.det(self.parent)[:, None] / np.linalg.det(derivative)
        reference = np.einsum("Kij,Kqj->Kqi", np.linalg.inv(self.parent), values)
        return factor[..., None] * np.einsum("Kqij,Kqj->Kqi", derivative, reference)

    def gradients(self, space):
        """Physical gradients ``(K, n, i, 2)`` of the basis at the volume points."""
        return np.einsum("Kqji,qbj->Kqbi", np.linalg.inv(self.derivative), space.gradient_basis_at(self.points))

    def trace(self, coefficients, trace_space):
        """Values ``(K, 3 n)`` of a trace, given along the global edges."""
        local = np.asarray(coefficients).reshape(self.mesh.num_edg, -1)[self.mesh.loc2glob_edge]
        forward = local @ _trace_basis_at(trace_space, self.t)
        return np.where(self.forward[..., None], forward, forward[..., ::-1]).reshape(self.ds.shape)

    def volume_moments(self, values, space):
        """``(values, phi_i)_K``."""
        return (values * self.dx) @ space.basis_at(self.points)

    def gradient_moments(self, vectors, space):
        """``(vectors, grad phi_i)_K``."""
        return np.einsum("Kqd,Kq,Kqid->Ki", vectors, self.dx, self.gradients(space), optimize=True)

    def face_moments(self, values, space):
        """``<values, phi_i>_{dK}``."""
        return (values * self.face_weight) @ space.basis_at(self.face_points)

    def edge_moments(self, values, trace_space):
        """``<values, mu_i>`` summed over the sides of every edge."""
        basis = _trace_basis_at(trace_space, self.t).T
        weighted = self.by_face(values * self.face_weight)
        weighted = np.where(self.forward[..., None], weighted, weighted[..., ::-1]) @ basis
        total = np.zeros((self.mesh.num_edg, basis.shape[1]))
        np.add.at(total, self.mesh.loc2glob_edge.ravel(), weighted.reshape(-1, basis.shape[1]))
        return total

    def side_moments(self, values, trace_space):
        """``<values, mu_i>`` on every face ``(K, 3, i)`` in the direction of its own element."""
        return self.by_face(values * self.face_weight) @ _trace_basis_at(trace_space, self.t).T


def relative(*terms):
    """Largest entry of the sum over the largest entry of any term."""
    return np.max(np.abs(sum(terms))) / max(np.max(np.abs(term)) for term in terms)


def balance_residuals(elements, flux, production):
    """Flux through the faces against production, on every element and, through the wall only, on the domain."""
    through = np.sum(flux * elements.face_weight, axis=1)
    produced = np.sum(production * elements.dx, axis=1)
    wall = np.sum(np.where(elements.interior_points(), 0.0, flux) * elements.face_weight)
    exchanged = np.sum(np.abs(flux) * elements.face_weight)
    return {"element balance": relative(through, -produced), "global balance": abs(wall - np.sum(produced)) / exchanged}


def advection_weights(elements, normal_velocity, stabilization):
    """Return the numerical normal velocity and ``tau`` of an advection stabilization.

    ``stabilization`` is a factor of upwinding, ``"conflict-averaged"``, or a pair ``("given", tau)``.
    """
    if isinstance(stabilization, tuple):
        return normal_velocity, elements.scalar(stabilization[1])[1]
    if stabilization == "conflict-averaged":
        other = elements.opposite(normal_velocity)
        conflict = elements.interior_points() & (normal_velocity > 0.0) & (other > 0.0)
        normal_velocity = np.where(conflict, 0.5 * (normal_velocity - other), normal_velocity)
        return normal_velocity, np.abs(normal_velocity)
    return normal_velocity, stabilization * np.abs(normal_velocity)


def boundary_residual(elements, trace, data, trace_space):
    """Trace minus wall data on the boundary edges: point values, or edgewise projections."""
    mesh, edges = elements.mesh, ~elements.interior_edges
    if trace_space.nodal:
        nodes = PhysicalElements(mesh, (elements.points, elements.weights),
                                 (trace_space.interpolation_nodes, np.ones_like(trace_space.interpolation_nodes)))
        difference = nodes.trace(trace, trace_space) - nodes.scalar(data)[1]
        return np.max(np.abs(difference[~nodes.interior_points()])) / np.max(np.abs(trace))
    wall = np.where(elements.interior_points(), 0.0, elements.trace(trace, trace_space) - elements.scalar(data)[1])
    moments = elements.edge_moments(wall / elements.ds, trace_space)
    return np.max(np.abs(moments[edges])) / np.max(np.abs(trace))


def transport_residuals(space, trace_space, field, trace, *, velocity, reaction, source, stabilization=1.0,
                        boundary=None):
    """Residuals of ``div(b u) + r u = f``; ``boundary=None`` means zero numerical flux through the wall."""
    elements = PhysicalElements.of(space, trace_space)
    u, u_face = elements.scalar(field)
    b, b_face = elements.vector(velocity)
    hat = elements.trace(trace, trace_space)
    normal_velocity = np.einsum("Kqd,Kqd->Kq", b_face, elements.normal)
    normal_velocity, tau = advection_weights(elements, normal_velocity, stabilization)
    flux = normal_velocity * hat + tau * (u_face - hat)
    if boundary is None:
        flux = np.where(elements.interior_points(), flux, 0.0)
    production = elements.scalar(source)[0] - elements.scalar(reaction)[0] * u
    residuals = {"conservation": relative(-elements.volume_moments(production, space),
                                          -elements.gradient_moments(b * u[..., None], space),
                                          elements.face_moments(flux, space)),
                 **balance_residuals(elements, flux, production)}
    residuals["transmission"] = _transmission(elements, flux, normal_velocity * hat, trace_space)
    if boundary is not None:
        residuals["boundary"] = boundary_residual(elements, trace, boundary, trace_space)
    return residuals


def _transmission(elements, flux, scale, trace_space):
    """Jump of the numerical flux on interior edges over the largest one-sided moment."""
    interior = elements.interior_edges
    total = elements.edge_moments(flux, trace_space)[interior]
    largest = max(np.max(np.abs(elements.side_moments(values, trace_space))) for values in (flux, scale))
    return np.max(np.abs(total)) / largest


def mixed_residuals(space, trace_space, field, flux, trace, *, inverse_diffusion, reaction, source, tau, boundary,
                    velocity=None, stabilization=1.0):
    """Residuals of ``div(q + b u) + r u = f``, ``q = -kappa grad u``.

    The flux equation is tested with the physical vectors ``DF A^{-1} e_d phi det(A)/det(DF)`` after
    an integration by parts: ``(K q + grad u, v) + <uhat - u, v.n> = 0``. ``inverse_diffusion`` gives
    ``K`` as ``(00, 01, 10, 11)``; ``tau`` is the diffusion stabilization at the face points.
    """
    elements = PhysicalElements.of(space, trace_space)
    u, u_face = elements.scalar(field)
    q, q_face = elements.vector(flux)
    hat = elements.trace(trace, trace_space)
    gradient = np.einsum("Ki,Kqid->Kqd", field.coeffs, elements.gradients(space))
    inverse = np.stack([elements.scalar(entry)[0] for entry in inverse_diffusion], axis=-1).reshape(q.shape + (2,))
    drive = np.einsum("Kqij,Kqj->Kqi", inverse, q)
    basis, face_basis = space.basis_at(elements.points), space.basis_at(elements.face_points)
    equations = [[], [], [], []]
    for axis in (0, 1):
        unit = np.eye(2)[axis]
        test, face_test = (elements._piola(np.broadcast_to(unit, d.shape[:3]), d)
                           for d in (elements.derivative, elements.face_derivative))
        normal_test = np.einsum("Kqd,Kqd->Kq", face_test, elements.normal) * elements.face_weight
        for part, values in enumerate((drive, gradient)):
            equations[part].append((np.einsum("Kqd,Kqd->Kq", values, test) * elements.dx) @ basis)
        for part, values in enumerate((hat, -u_face), start=2):
            equations[part].append((values * normal_test) @ face_basis)
    residuals = {"flux": relative(*(np.stack(part) for part in equations))}

    if velocity is None:
        b, normal_velocity, tau_advection = np.zeros_like(q), np.zeros_like(hat), 0.0
    else:
        b, b_face = elements.vector(velocity)
        normal_velocity = np.einsum("Kqd,Kqd->Kq", b_face, elements.normal)
        tau_advection = advection_weights(elements, normal_velocity, stabilization)[1]
    diffusive = np.einsum("Kqd,Kqd->Kq", q_face, elements.normal)
    numerical = diffusive + normal_velocity * hat + (tau + tau_advection) * (u_face - hat)
    production = elements.scalar(source)[0] - elements.scalar(reaction)[0] * u
    residuals["conservation"] = relative(-elements.volume_moments(production, space),
                                         -elements.gradient_moments(q + b * u[..., None], space),
                                         elements.face_moments(numerical, space))
    residuals.update(balance_residuals(elements, numerical, production))
    residuals["transmission"] = _transmission(elements, numerical, diffusive, trace_space)
    residuals["boundary"] = boundary_residual(elements, trace, boundary, trace_space)
    return residuals


def sidewise(elements, values):
    """Spread one value per face ``(K, 3)`` over the face points."""
    return np.repeat(np.broadcast_to(values, (elements.mesh.num_tri, 3)), elements.t.size, axis=1)


def _covariant_tests(elements, space):
    """Vectors ``DF^{-T} A^T e_d psi_i`` as ``(d, K, n, i, 2)``, the tests of interior flux moments."""
    maps = np.einsum("Kqji,Kdj->Kqdi", np.linalg.inv(elements.derivative), elements.parent)
    return np.einsum("Kqdi,qb->dKqbi", maps, space.basis_at(elements.points))


def flux_recovery_residuals(space, post_space, trace_space, recovered, field, flux, trace, *, tau, velocity=None,
                            stabilization=1.0):
    """Defining equations of the recovered flux ``q*`` in ``RT_p``.

    Its normal component has the moments of the numerical flux on every face, and its interior moments
    of degree ``p - 1`` are those of ``q + b u``. ``tau`` maps the elements to the diffusion stabilization.
    """
    elements = PhysicalElements.of(post_space)
    u, u_face = elements.scalar(field)
    q, q_face = elements.vector(flux)
    star, star_face = elements.vector(recovered)
    hat = elements.trace(trace, trace_space)
    numerical = np.einsum("Kqd,Kqd->Kq", q_face, elements.normal) + tau(elements) * (u_face - hat)
    if velocity is not None:
        b, b_face = elements.vector(velocity)
        normal_velocity = np.einsum("Kqd,Kqd->Kq", b_face, elements.normal)
        numerical += normal_velocity * hat
        numerical += advection_weights(elements, normal_velocity, stabilization)[1] * (u_face - hat)
        q = q + b * u[..., None]
    normal = np.einsum("Kqd,Kqd->Kq", star_face, elements.normal)
    residuals = {"normal": relative(elements.side_moments(normal, trace_space),
                                    -elements.side_moments(numerical, trace_space))}
    low = type(space)(space.mesh, space.order - 1, basis_type=space.reference.basis_type)
    tests = _covariant_tests(elements, low)
    residuals["interior"] = relative(*(np.einsum("Kqi,Kq,dKqbi->dKb", values, elements.dx, tests, optimize=True)
                                       for values in (star, -q)))
    return residuals


def primal_recovery_residuals(space, post_space, recovered, field, flux, *, inverse_diffusion):
    """Equations of ``u*``: ``(grad u* + K q, grad w) = 0`` for all ``w`` of degree ``p + 1``, and the mean of ``u_h``."""
    elements = PhysicalElements.of(post_space)
    gradient = np.einsum("Ki,Kqid->Kqd", recovered.coeffs, elements.gradients(post_space))
    q = elements.vector(flux)[0]
    inverse = np.stack([elements.scalar(entry)[0] for entry in inverse_diffusion], axis=-1).reshape(q.shape + (2,))
    drive = np.einsum("Kqij,Kqj->Kqi", inverse, q)
    means = [np.sum(elements.scalar(value)[0] * elements.dx, axis=1) for value in (recovered, field)]
    return {"gradient": relative(elements.gradient_moments(gradient, post_space),
                                 elements.gradient_moments(drive, post_space)),
            "mean": relative(means[0], -means[1])}


def coupled_primal_recovery(space, post_space, total_flux, field, *, inverse_diffusion, tau, velocity, stabilization=1.0):
    """Solve the local problem of the ADR recovery on the curved elements and return ``u*``.

    Unknowns are ``(q*, u*, uhat*, eta)`` of degree ``p + 1``: the flux equation, conservation with the
    volume and normal moments of the recovered total flux, its normal moments on every face, and the
    mean of ``u_h``.
    """
    elements = PhysicalElements.of(post_space)
    trace_space = post_space.trace_space("legendre-modal")
    count, size = elements.mesh.num_tri, post_space.el_dof
    basis, face_basis = post_space.basis_at(elements.points), post_space.basis_at(elements.face_points)
    gradients = elements.gradients(post_space)
    hats = _trace_basis_at(trace_space, elements.t)
    modes = np.zeros((3, elements.t.size, 3, len(hats)))
    for face in range(3):
        modes[face, :, face] = hats.T
    modes = modes.reshape(3 * elements.t.size, -1)
    total, total_face = elements.vector(total_flux)
    b, b_face = elements.vector(velocity)
    normal_velocity = np.einsum("Kqd,Kqd->Kq", b_face, elements.normal)
    weight = tau(elements) + advection_weights(elements, normal_velocity, stabilization)[1]
    inverse = np.stack([elements.scalar(entry)[0] for entry in inverse_diffusion], axis=-1).reshape(b.shape + (2,))
    vectors, face_vectors = [], []
    for unit in np.eye(2):
        for table, out, derivative in ((basis, vectors, elements.derivative),
                                       (face_basis, face_vectors, elements.face_derivative)):
            out.append(np.einsum("Kqd,qi->Kqid", elements._piola(np.broadcast_to(unit, derivative.shape[:3]), derivative),
                                 table))
    vectors, face_vectors = np.concatenate(vectors, axis=2), np.concatenate(face_vectors, axis=2)
    normals = np.einsum("Kqid,Kqd->Kqi", face_vectors, elements.normal)
    dx, ds = elements.dx, elements.face_weight
    offsets = np.cumsum([0, 2 * size, size, modes.shape[1], 1])
    q_part, u_part, hat_part, last = (slice(a, z) for a, z in zip(offsets[:-1], offsets[1:]))
    matrix, rhs = np.zeros((count, offsets[-1], offsets[-1])), np.zeros((count, offsets[-1], 1))
    contract = lambda *arguments: np.einsum(*arguments, optimize=True)
    matrix[:, q_part, q_part] = contract("Kqia,Kqad,Kqjd,Kq->Kij", vectors, inverse, vectors, dx)
    matrix[:, q_part, u_part] = (contract("Kqid,Kqjd,Kq->Kij", vectors, gradients, dx)
                                 - contract("Kqi,qj,Kq->Kij", normals, face_basis, ds))
    matrix[:, q_part, hat_part] = contract("Kqi,qj,Kq->Kij", normals, modes, ds)
    for rows, test in ((u_part, face_basis), (hat_part, modes)):
        matrix[:, rows, q_part] = contract("qi,Kqj,Kq->Kij", test, normals, ds)
        matrix[:, rows, u_part] = contract("qi,qj,Kq,Kq->Kij", test, face_basis, weight, ds)
        matrix[:, rows, hat_part] = contract("qi,qj,Kq,Kq->Kij", test, modes, normal_velocity - weight, ds)
        rhs[:, rows, 0] = contract("Kqd,Kqd,qi,Kq->Ki", total_face, elements.normal, test, ds)
    matrix[:, u_part, q_part] -= contract("Kqid,Kqjd,Kq->Kij", gradients, vectors, dx)
    matrix[:, u_part, u_part] -= contract("Kqid,Kqd,qj,Kq->Kij", gradients, b, basis, dx)
    rhs[:, u_part, 0] -= elements.gradient_moments(total, post_space)
    matrix[:, u_part, -1] = matrix[:, -1, u_part] = dx @ basis
    rhs[:, -1, 0] = np.sum(elements.scalar(field)[0] * dx, axis=1)
    return np.linalg.solve(matrix, rhs)[:, u_part, 0]
