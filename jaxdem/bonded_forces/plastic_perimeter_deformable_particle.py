# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Implementation of the plastic perimeter deformable particle model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast

from . import BondedForceModel
from .deformable_particle import (
    DeformableParticleModel,
    _cat_optional,
    _broadcast_tau_s,
    _relax_reference,
    _merge_metric_field,
)
from ..utils.linalg import norm

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@BondedForceModel.register("PlasticPerimeterDeformableParticleModel")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class PlasticPerimeterDeformableParticleModel(DeformableParticleModel):
    r"""Deformable particle model with perimeter-level plasticity.

    Elastic forces match :class:`DeformableParticleModel <jaxdem.bonded_forces.deformable_particle.DeformableParticleModel>`. The model keeps
    the edge-spring, measure, content, bending, and surface-tension terms.
    See the :class:`DeformableParticleModel <jaxdem.bonded_forces.deformable_particle.DeformableParticleModel>` docstring for the full energy
    definition and shape conventions. The only difference is the plastic
    update rule.

    Instead of relaxing each edge rest length independently (as in
    :class:`PlasticDeformableParticleModel <jaxdem.bonded_forces.plastic_deformable_particle.PlasticDeformableParticleModel>`), the **total reference perimeter**
    of each body relaxes toward the current total perimeter. Uniform
    rescaling then distributes the change back to the individual edges:

    The update runs once per physical time step, after the integrator drift
    and before force evaluation.

    .. math::

        P_{K,0}^{\text{new}} &= P_K + (P_{K,0}-P_K)e^{-dt/\tau_{s,K}} \\
        L_{e,0}^{\text{new}} &= L_{e,0}\;\frac{P_{K,0}^{\text{new}}}{P_{K,0}}
        \qquad \forall\, e \in K

    where :math:`P_K = \sum_{e \in K} L_e` is the current perimeter,
    :math:`P_{K,0} = \sum_{e \in K} L_{e,0}` the reference perimeter,
    :math:`\tau_{s,K}` the per-body relaxation time, and :math:`dt` the time
    step. Uniform rescaling preserves relative edge proportions within each body.

    This model requires an ``edges_id`` mapping (shape ``(E,)``) that assigns
    each edge to its body, analogous to ``elements_id`` for elements. For a
    single body without ``edges_id``, all edges belong to body 0.

    Shapes (see :class:`DeformableParticleModel <jaxdem.bonded_forces.deformable_particle.DeformableParticleModel>` for definitions of K, M, E, A):

    - ``edges_id``: ``(E,)``
    - ``tau_s``: ``(K,)``
    """

    edges_id: jax.Array | None = None
    """
    Array of body IDs for each edge. Shape: (E,).
    ``edges_id[e] == k`` means edge ``e`` belongs to body ``k``.
    Required for perimeter-level plasticity.
    """

    tau_s: jax.Array | None = None
    """
    Plastic relaxation time for each body. Shape: (K,).
    Controls how fast the total reference perimeter of each body relaxes toward
    the current perimeter.
    """

    @classmethod
    def Create(
        cls,
        *,
        vertices: ArrayLike | None = None,
        # topology
        elements: ArrayLike | None = None,
        edges: ArrayLike | None = None,
        element_adjacency: ArrayLike | None = None,
        element_adjacency_edges: ArrayLike | None = None,
        # ID mappings
        elements_id: ArrayLike | None = None,
        edges_id: ArrayLike | None = None,
        # reference configuration
        initial_body_contents: ArrayLike | None = None,
        initial_element_measures: ArrayLike | None = None,
        initial_edge_lengths: ArrayLike | None = None,
        initial_bendings: ArrayLike | None = None,
        # coefficients
        em: ArrayLike | None = None,
        ec: ArrayLike | None = None,
        eb: ArrayLike | None = None,
        el: ArrayLike | None = None,
        gamma: ArrayLike | None = None,
        tau_s: ArrayLike | None = None,
        w_b: ArrayLike | None = None,  # compatibility with checkpointer.
        vertex_count: int | None = None,
    ) -> Self:
        # Explicit two-arg super: dataclass(slots=True) recreates the class, so
        # zero-arg super()'s __class__ cell points at the discarded original
        # and raises TypeError on Python < 3.14.
        base = super(PlasticPerimeterDeformableParticleModel, cls).Create(
            vertices=vertices,
            elements=elements,
            edges=edges,
            element_adjacency=element_adjacency,
            element_adjacency_edges=element_adjacency_edges,
            elements_id=elements_id,
            initial_body_contents=initial_body_contents,
            initial_element_measures=initial_element_measures,
            initial_edge_lengths=initial_edge_lengths,
            initial_bendings=initial_bendings,
            em=em,
            ec=ec,
            eb=eb,
            el=el,
            gamma=gamma,
            w_b=w_b,
            vertex_count=vertex_count,
        )

        edges_id_arr = None
        tau_s_arr = None
        if base.el is not None and tau_s is not None:
            assert base.edges is not None

            if edges_id is not None:
                # NumPy makes the labels 0 to K-1 and counts them: inside
                # jax.jit a jax.numpy result is traced.
                host_id = np.asarray(edges_id, dtype=int)
                host_id = np.unique(host_id, return_inverse=True)[1]
                edges_id_arr = jnp.asarray(host_id, dtype=int)
            else:
                edges_id_arr = jnp.zeros(base.edges.shape[0], dtype=int)

            if edges_id_arr.shape != base.edges.shape[:-1]:
                raise ValueError(
                    f"edges_id.shape={edges_id_arr.shape} does not match edges.shape[:-1]={base.edges.shape[:-1]}. edges.shape={base.edges.shape}."
                )

            if not edges_id_arr.size:
                num_bodies = 0
            elif edges_id is None:
                # One body. No value is read, so that jax.jit can build it.
                num_bodies = 1
            else:
                num_bodies = int(host_id.max()) + 1
            tau_s_arr = _broadcast_tau_s(tau_s, (num_bodies,))

        return dataclasses.replace(base, edges_id=edges_id_arr, tau_s=tau_s_arr)

    @classmethod
    def _merge_extra_fields(
        cls,
        current: DeformableParticleModel,
        nxt: DeformableParticleModel,
    ) -> dict[str, Any]:
        current = cast(PlasticPerimeterDeformableParticleModel, current)
        nxt = cast(PlasticPerimeterDeformableParticleModel, nxt)

        n_edge_cur = 0 if current.edges is None else int(current.edges.shape[0])
        n_edge_new = 0 if nxt.edges is None else int(nxt.edges.shape[0])
        n_bodies_cur = _num_edge_bodies(current)
        n_bodies_new = _num_edge_bodies(nxt)

        cur_eid = current.edges_id
        new_eid = nxt.edges_id

        # If any side uses perimeter plasticity, we need edge-body IDs for all edges.
        need_edge_ids = current.tau_s is not None or nxt.tau_s is not None
        if need_edge_ids:
            if cur_eid is None and n_edge_cur > 0:
                cur_eid = jnp.zeros((n_edge_cur,), dtype=int)
                n_bodies_cur = max(n_bodies_cur, 1)
            if new_eid is None and n_edge_new > 0:
                new_eid = jnp.zeros((n_edge_new,), dtype=int)
                n_bodies_new = max(n_bodies_new, 1)

        if new_eid is not None and n_bodies_cur > 0:
            new_eid = new_eid + n_bodies_cur

        # Use inf as fill so that 1/tau_s = 0 (no plasticity) for padded bodies.
        merged_tau_s = _merge_metric_field(
            current.tau_s,
            nxt.tau_s,
            n_bodies_cur,
            n_bodies_new,
            float("inf"),
        )

        return {
            "edges_id": _cat_optional(cur_eid, new_eid),
            "tau_s": merged_tau_s,
        }

    def update_reference_state(
        self,
        pos: jax.Array,
        state: State,
        system: System,
    ) -> DeformableParticleModel:
        """Relax each body's reference perimeter toward its current perimeter."""
        if (
            self.edges is None
            or self.initial_edge_lengths is None
            or self.tau_s is None
            or self.edges_id is None
        ):
            return self

        v1 = pos[self.edges[:, 0]]
        v2 = pos[self.edges[:, 1]]
        L_e = norm(v2 - v1)

        L_e_0 = self.initial_edge_lengths
        dt = system.dt
        num_bodies = self.tau_s.shape[0]

        perimeters = jax.ops.segment_sum(
            jnp.stack((L_e, L_e_0), axis=-1),
            self.edges_id,
            num_segments=num_bodies,
        )
        P_K = perimeters[..., 0]
        P_K_0 = perimeters[..., 1]

        P_K_0_new = _relax_reference(P_K_0, P_K, dt, self.tau_s)

        scale = P_K_0_new / jnp.where(P_K_0 == 0.0, 1.0, P_K_0)
        new_initial_edge_lengths = L_e_0 * scale[self.edges_id]
        return dataclasses.replace(self, initial_edge_lengths=new_initial_edge_lengths)


def _num_edge_bodies(model: PlasticPerimeterDeformableParticleModel) -> int:
    if model.tau_s is not None:
        return int(model.tau_s.shape[0])
    if model.edges_id is not None and model.edges_id.size > 0:
        return int(jnp.max(model.edges_id)) + 1
    return 0
