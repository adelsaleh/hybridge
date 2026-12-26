r"""Degree ``p+1`` primal recovery on curved elements.

The host kernels of :mod:`hybridge.mixed.postprocess.numba_kernels` assemble
the local Neumann problem

.. math::

    (\nabla u_h^*, \nabla w)_K = -(\kappa^{-1} q_h, \nabla w)_K, \qquad
    (u_h^*, 1)_K = (u_h, 1)_K

from reference stiffness matrices and constant metrics. This module solves the
same problem by quadrature on the few elements whose metric varies.
"""

from __future__ import annotations

import numpy as np

from hybridge.core.space import DGSpace


def curved_primal_coefficients(local_unknowns: np.ndarray, inverse_diffusion, space: DGSpace,
                               post_space: DGSpace) -> np.ndarray:
    """Return the coefficients ``(num_curved, post_el_dof)`` of ``u_h^*`` on the curved elements.

    ``local_unknowns`` holds ``[u_h, q_x, q_y]`` of all elements, with the flux
    on the parent triangles. ``inverse_diffusion`` are the four components of
    the inverse diffusion tensor at the volume quadrature points of ``post_space``.
    """
    geometry = space.mesh.geometry
    elements, table = geometry.elements, post_space.quad_data
    points, weights = table.Krf_quads, table.Krf_w
    base = space.basis_at(points)
    blocks = np.asarray(local_unknowns)[elements].reshape(elements.size, 3, space.el_dof)
    solution, flux_x, flux_y = np.moveaxis(blocks @ base.T, 1, 0)

    gradient, determinant = geometry.parent_jacobians(points)
    flux = np.einsum("kqij,jkq->kqi", gradient, np.stack((flux_x, flux_y))) / determinant[..., None]
    inverse = np.stack([component[elements] for component in inverse_diffusion], axis=-1)
    drive = np.einsum("kqij,kqj->kqi", inverse.reshape(determinant.shape + (2, 2)), flux)

    jacobian = geometry.evaluate(points)[1]
    measure = weights * np.linalg.det(jacobian)
    # Physical gradients (dF/dxi)^{-T} grad_ref of the recovery basis.
    basis_gradient = np.einsum("kqji,qbj->kqbi", np.linalg.inv(jacobian), table.gphi, optimize=True)
    size = post_space.el_dof
    matrix = np.zeros((elements.size, size + 1, size + 1))
    rhs = np.zeros((elements.size, size + 1))
    weighted = basis_gradient * measure[..., None, None]
    matrix[:, :size, :size] = np.einsum("kqai,kqbi->kab", weighted, basis_gradient, optimize=True)
    matrix[:, size, :size] = matrix[:, :size, size] = measure @ table.phi
    rhs[:, :size] = -np.einsum("kqai,kqi->ka", weighted, drive, optimize=True)
    rhs[:, size] = np.sum(measure * solution, axis=1)
    return np.linalg.solve(matrix, rhs[..., None])[:, :size, 0]


def curved_mean_tables(space: DGSpace, post_space: DGSpace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the element slots and the integrals of both bases over the curved elements.

    The integrals are divided by ``aff_jacs`` of the element, like their affine
    counterparts ``mean_base`` and ``mean_post``. An affine mesh gives slots -1
    and empty tables.
    """
    geometry, table = space.mesh.geometry, post_space.quad_data
    if geometry is None:
        return (np.full(space.mesh.num_tri, -1, dtype=np.int64), np.empty((0, space.el_dof)),
                np.empty((0, post_space.el_dof)))
    measure = table.Krf_w * geometry.jacobian_ratio(table.Krf_quads)
    return (geometry.element_slot, np.ascontiguousarray(measure @ space.basis_at(table.Krf_quads)),
            np.ascontiguousarray(measure @ table.phi))


__all__ = ["curved_mean_tables", "curved_primal_coefficients"]
