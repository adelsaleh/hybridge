"""Advection-reaction coefficients on meshes with curved elements.

The fused transport kernels accept the advection velocity and the reaction by
their values at quadrature points. On a mesh with curved elements every
coefficient takes that form, with the values of the straight parent triangles
(:mod:`hybridge.hdg.metric`), so the kernels themselves do not change.
"""

from __future__ import annotations

import numpy as np

from hybridge.core.quadrature_coefficients import QuadratureScalar, QuadratureVectorField
from hybridge.core.space import DGField, DGSpace, DGTraceSpace
from hybridge.hdg.coefficients import reaction_values_on_volume
from hybridge.hdg.condensation import source_moments
from hybridge.hdg.metric import parent_face_values, parent_velocity


def parent_transport_coefficients(source, beta, reaction, space: DGSpace, trace_space: DGTraceSpace):
    """Return ``(source, beta, reaction, normal_flux)`` for the fused kernels on a curved mesh.

    The first three are given on the parent triangles: the source as the DG
    field whose moments there equal the physical moments, the velocity and the
    reaction by quadrature-point values. A zero reaction stays a DG field.
    ``normal_flux`` is the physical ``beta . n``.
    """
    moments = source_moments(source, space) / space.mesh.aff_jacs[:, None]
    parent_source = space.field(moments @ space.quad_data.MKrf_inv.T, name="source_h")
    if isinstance(beta, QuadratureVectorField):
        beta.check(space, trace_space)
        beta = beta.to_host()
    else:
        beta = QuadratureVectorField.from_vector_field(beta, space, trace_space=trace_space)
    parent_beta = QuadratureVectorField(
        space, trace_space, parent_velocity(beta.volume, space),
        parent_face_values(beta.normal_flux, space, trace_space), single_valued=beta.single_valued, name=beta.name)
    if isinstance(reaction, QuadratureScalar):
        reaction.check(space)
        values = reaction.values(np)
    elif isinstance(reaction, DGField) and reaction.is_zero:
        return parent_source, parent_beta, reaction, beta.normal_flux
    else:
        values = reaction_values_on_volume(reaction, space)
    return parent_source, parent_beta, QuadratureScalar(space, space.parent_values(values)), beta.normal_flux


__all__ = ["parent_transport_coefficients"]
