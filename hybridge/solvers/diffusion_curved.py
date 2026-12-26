"""Diffusion-reaction trace systems on meshes with curved elements.

The affine diffusion kernels use a constant metric and one stabilization value
per face. Curved elements need a tensor and a stabilization that vary along the
element, which the element routine of the advection-diffusion-reaction (ADR)
family accepts. This module calls that routine with zero advection for the
whole mesh; affine elements keep its scalar path.
"""

from __future__ import annotations

import numpy as np

from hybridge.core.mesh import require_affine
from hybridge.core.space import DGSpace, DGTraceSpace
from hybridge.hdg import condensation as hdg_assembly
from hybridge.mixed.adr_numpy import assemble_numpy
from hybridge.mixed.adr_preparation import prepare_adr_data
from hybridge.mixed.coefficients import prepare_diffusion


class CurvedDiffusionSystem:
    """One diffusion-reaction problem on a mesh with curved elements.

    Parameters
    ----------
    source, reaction, diffusion, stabilization
        Problem data as for ``solve_diffusion_reaction_hdg``.
    space, trace_space
        Element and trace spaces.
    backend
        ``"numba"`` for the fused element kernel or ``"numpy"`` for the dense
        reference assembly.
    """

    def __init__(self, source, reaction, space: DGSpace, *, diffusion, stabilization,
                 trace_space: DGTraceSpace, backend: str) -> None:
        """Sample the coefficients and convert them to the parent triangles."""
        self.space, self.trace_space = space, trace_space
        self.diffusion, self.backend = diffusion, backend
        still = space.vector_field([space.zeros(), space.zeros()])
        self.prepared = prepare_adr_data(
            source, reaction, still, space, diffusion=diffusion, diffusion_stabilization=stabilization,
            trace_space=trace_space, dense_local_matrices=backend == "numpy")
        self.diffusion_data = prepare_diffusion(diffusion, space) if backend == "numba" else None
        self.local_solver = None

    def assemble(self, boundary_condition):
        """Return the assembled system, with ``trace_system`` and ``reduction``, without wall unknowns."""
        if self.backend == "numba":
            from hybridge.mixed.adr_numba import assemble_projected_adr_trace_system_eliminated_numba

            return assemble_projected_adr_trace_system_eliminated_numba(
                self.prepared, boundary_condition, self.space, trace_space=self.trace_space,
                diffusion=self.diffusion, diffusion_data=self.diffusion_data)
        assembled = assemble_numpy(
            self.prepared, boundary_condition, self.space, diffusion=self.diffusion, trace_space=self.trace_space)
        self.local_solver = assembled.local_solver
        return assembled

    def reconstruct(self, trace: np.ndarray) -> np.ndarray:
        """Return the element unknowns ``[u, q_x, q_y]`` of a trace, the flux on the parent triangles."""
        if self.backend == "numba":
            from hybridge.mixed.adr_numba import reconstruct_projected_adr_local_unknowns_numba

            return reconstruct_projected_adr_local_unknowns_numba(
                trace, self.prepared, self.space, trace_space=self.trace_space,
                diffusion=self.diffusion, diffusion_data=self.diffusion_data)
        source = np.zeros((self.space.mesh.num_tri, 3 * self.space.el_dof))
        source[:, :self.space.el_dof] = self.prepared.source_rhs
        return hdg_assembly.reconstruct_local_unknowns(
            trace, source, self.local_solver, self.prepared.element_boundary, self.space,
            trace_space=self.trace_space)


def require_curved_support(space: DGSpace, *, backend: str, boundary_mode: str, trace_basis: str,
                           cache_local_factors: str, postprocess_mode: str, flux_space: str,
                           postprocessing_backend: str) -> None:
    """Raise ``NotImplementedError`` for solver options without curved support; affine meshes pass."""
    if not space.mesh.is_curved:
        return
    if backend not in {"numpy", "numba"}:
        require_affine(space.mesh, f"diffusion-reaction with assembly_backend={backend!r}")
    if boundary_mode != "eliminate":
        raise NotImplementedError("curved elements need boundary_mode='eliminate' in diffusion-reaction solves")
    if trace_basis == "bernstein":
        require_affine(space.mesh, "trace_basis='bernstein'")
    if cache_local_factors != "none":
        require_affine(space.mesh, f"cache_local_factors={cache_local_factors!r}")
    require_curved_recovery(space, postprocess_mode in {"flux", "both"}, flux_space, postprocessing_backend)


def require_curved_recovery(space: DGSpace, wants_flux: bool, flux_space: str, postprocessing_backend: str) -> None:
    """Raise ``NotImplementedError`` for recoveries without curved support; affine meshes pass."""
    if not space.mesh.is_curved:
        return
    if wants_flux and flux_space == "l2_closest":
        raise NotImplementedError(
            "flux_postprocess_space='l2_closest' does not support curved elements, because its distance would be "
            "measured on the straight parent triangles; use flux_postprocess_space='RT_projection'")
    if postprocessing_backend not in {"none", "numba"}:
        require_affine(space.mesh, f"postprocessing_backend={postprocessing_backend!r}")


__all__ = ["CurvedDiffusionSystem", "require_curved_recovery", "require_curved_support"]
