# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Implementation of the deformable particle model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast
from collections.abc import Sequence
from functools import partial

from . import BondedForceModel
from ..utils.linalg import cross, dot, norm, unit, unit_and_norm

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System
    from ..forces.force_manager import ForceFunction
    from ..forces.force_manager import EnergyFunction


@BondedForceModel.register("DeformableParticleModel")
@jax.tree_util.register_dataclass
@dataclass(slots=True)
class DeformableParticleModel(BondedForceModel):
    r"""Model for 2D and 3D deformable bodies built from surface meshes.

    The mesh is triangular for 3D bodies and made of line segments for 2D
    bodies. The mesh does not need to be closed, but content-based forces
    fail on an open mesh. Order the vertices consistently (e.g., CCW) to
    define positive normals and bending angles.

    The container stores the mesh connectivity (`elements`, `edges`, etc.)
    and the reference properties (initial measures, contents, lengths,
    angles) that the force computation needs. Bending strain is the shortest
    signed angular difference, so crossing the signed-angle branch cut does
    not introduce a full-turn strain.

    The general form of the deformable particle potential energy per particle is:

    .. math::

        E_K &= E_{K,measure} + E_{K,content} + E_{K,bending} + E_{K,edge} + E_{K,surface} \\
        E_{K,measure} &= \sum_{m} \frac{em_m}{2{\mathcal{M}_{m,0}}} \left(\mathcal{M}_m - \mathcal{M}_{m,0}\right)^2 \\
        E_{K,surface} &= \sum_{m} \gamma_m \mathcal{M}_m \\
        E_{K,content} &= \frac{e_c}{2{\mathcal{C}_{K,0}}} \left(\mathcal{C}_K - \mathcal{C}_{K,0}\right)^2 \\
        E_{K,bending} &= \frac{1}{2} \sum_{a} eb_a wb_{a} \operatorname{wrap}\!\left(\theta_a -\theta_{a,0}\right)^2 \\
        E_{K,edge} &= \frac{1}{2} \sum_{e} el_e \left(L_e - L_{e,0}\right)^2

    **Definitions per Dimension:**

    * **3D:** Measure ($\mathcal{M}$) is Face Area. Content ($\mathcal{C}$) is
      Volume. Elements are Triangles.
    * **2D:** Measure ($\mathcal{M}$) is Segment Length. Content ($\mathcal{C}$)
      is Enclosed Area. Elements are Segments.

    The constructor precomputes the bending normalization from the reference
    configuration:

    * **3D:** :math:`w_b = l_0 / h_0`, where :math:`l_0` is the initial shared-edge
      (hinge) length and :math:`h_0` is the initial distance between adjacent face
      centroids.
    * **2D:** :math:`w_b = 1/h_0`, with
      :math:`h_0 = 0.5 (L_{\text{left},0}+L_{\text{right},0})`, where
      :math:`L_{\text{left},0}` and :math:`L_{\text{right},0}` are initial lengths
      of adjacent segments.

    Shapes:

    - K: Number of deformable bodies. Vertices and connectivity (elements,
      edges, etc.) define each body.
    - M: Number of boundary elements (:math:`\sum_K m_K`)
    - E: Number of unique edges (:math:`\sum_K e_K`)
    - A: Number of element adjacencies (:math:`\sum_K a_K`)

    The model concatenates the mesh properties of all bodies along axis=0.
    Only the content term needs the body ID of each element: it sums the
    content contributions per body. `elements_id` maps each element to its
    body.

    Coefficient broadcasting:

    - ``Create`` broadcasts scalar coefficients to the matching geometric
      entities. `em` and `gamma` become shape `(M,)`, `eb` becomes `(A,)`,
      and `el` becomes `(E,)`.
    - `ec` is special: its shape is `(K,)`, one value per body. `K` is the
      number of unique IDs in `elements_id`. `elements_id[m]` gives the body
      index that reads `ec` for element `m`.
    """

    # --- Topology ---
    elements: jax.Array | None
    """
    Array of vertex indices forming the boundary elements.
    Shape: (M, 3) for 3D (Triangles) or (M, 2) for 2D (Segments).
    Indices refer to the particle index. Vertices correspond to `State.pos`.
    """

    edges: jax.Array | None
    """
    Array of vertex indices forming the edges. Shape: (E, 2).
    Each row contains the indices of the two vertices forming the edge.
    Note: In 2D, the set of edges often overlaps with the set of elements (segments).
    """

    element_adjacency: jax.Array | None
    """
    Array of element adjacency pairs (for bending/dihedral angles). Shape: (A, 2).
    Each row contains the indices of the two elements sharing a connection.
    """

    element_adjacency_edges: jax.Array | None
    """
    Array of vertex IDs forming the shared edge for each adjacency. Shape: (A, 2).
    This can be independent from `edges` because we could have extra edge springs
    that do not correspond to the mesh connectivity.
    """

    # --- ID Mappings ---
    elements_id: jax.Array | None
    """
    Array of body IDs for each boundary element. Shape: (M,).
    `elements_id[i] == k` means element `i` belongs to body `k`.
    ``Create`` renumbers the IDs to 0 to K-1. IDs traced by ``jax.jit`` are
    not renumbered: they must be 0 to K-1 already.
    """

    # --- Reference Configuration ---
    initial_body_contents: jax.Array | None
    """
    Array of reference (stress-free) bulk content for each body. Shape: (K,).
    Represents Volume in 3D or Area in 2D.
    """

    initial_element_measures: jax.Array | None
    """
    Array of reference (stress-free) measures for each element. Shape: (M,).
    Represents Area in 3D or Length in 2D.
    """

    initial_edge_lengths: jax.Array | None
    """
    Array of reference (stress-free) lengths for each unique edge. Shape: (E,).
    """

    initial_bendings: jax.Array | None
    """
    Array of reference (stress-free) bending angles for each adjacency. Shape: (A,).
    Represents Dihedral Angle in 3D or Vertex Angle in 2D.
    """

    w_b: jax.Array | None
    """
    Precomputed bending normalization coefficient per adjacency. Shape: (A,).
    3D: hinge_length0 / dual_length0 with dual_length0 between face centers.
    2D: 1 / dual_length0 with dual_length0 = 0.5 * (L_left0 + L_right0).
    """

    # --- Coefficients ---
    em: jax.Array | None
    """
    Measure elasticity coefficient for each element. Shape: (M,).
    (Controls area stiffness in 3D and length stiffness in 2D).
    """

    ec: jax.Array | None
    """
    Content elasticity coefficient for each body. Shape: (K,).
    (Controls volume stiffness in 3D and area stiffness in 2D).
    """

    eb: jax.Array | None
    """
    Bending elasticity coefficient for each hinge. Shape: (A,).
    """

    el: jax.Array | None
    """
    Edge length elasticity coefficient for each edge. Shape: (E,).
    """

    gamma: jax.Array | None
    """
    Surface/Line tension coefficient for each element. Shape: (M,).
    """

    vertex_count: int = jax.tree.static(default=0)
    """Number of vertices, including vertices unused by active energy terms."""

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
        w_b: ArrayLike | None = None,  # compatibility with checkpointer.
        vertex_count: int | None = None,
    ) -> Self:
        vertices = jnp.asarray(vertices, dtype=float) if vertices is not None else None
        elements = jnp.asarray(elements, dtype=int) if elements is not None else None
        edges = jnp.asarray(edges, dtype=int) if edges is not None else None
        element_adjacency = (
            jnp.asarray(element_adjacency, dtype=int)
            if element_adjacency is not None
            else None
        )
        element_adjacency_edges = (
            jnp.asarray(element_adjacency_edges, dtype=int)
            if element_adjacency_edges is not None
            else None
        )
        if elements_id is not None:
            if not isinstance(elements_id, jax.core.Tracer):
                # NumPy makes the labels 0 to K-1: inside jax.jit a jax.numpy
                # result is traced. Traced labels are used as they are.
                host_id = np.asarray(elements_id, dtype=int)
                elements_id = np.unique(host_id, return_inverse=True)[1]
            elements_id = jnp.asarray(elements_id, dtype=int)
        initial_body_contents = (
            jnp.asarray(initial_body_contents, dtype=float)
            if initial_body_contents is not None
            else None
        )
        initial_element_measures = (
            jnp.asarray(initial_element_measures, dtype=float)
            if initial_element_measures is not None
            else None
        )
        initial_edge_lengths = (
            jnp.asarray(initial_edge_lengths, dtype=float)
            if initial_edge_lengths is not None
            else None
        )
        initial_bendings = (
            jnp.asarray(initial_bendings, dtype=float)
            if initial_bendings is not None
            else None
        )
        w_b = jnp.asarray(w_b, dtype=float) if w_b is not None else None
        em = jnp.asarray(em, dtype=float) if em is not None else None
        ec = jnp.asarray(ec, dtype=float) if ec is not None else None
        eb = jnp.asarray(eb, dtype=float) if eb is not None else None
        el = jnp.asarray(el, dtype=float) if el is not None else None
        gamma = jnp.asarray(gamma, dtype=float) if gamma is not None else None
        em = jnp.atleast_1d(em) if em is not None else None
        ec = jnp.atleast_1d(ec) if ec is not None else None
        eb = jnp.atleast_1d(eb) if eb is not None else None
        el = jnp.atleast_1d(el) if el is not None else None
        gamma = jnp.atleast_1d(gamma) if gamma is not None else None

        # Check if we need to compute mesh properties.
        # Note: the bending term needs element properties both when the
        # reference bendings are missing and when the bending normalization
        # w_b is missing (the 2D w_b path uses the computed element measures).
        if (
            (em is not None and initial_element_measures is None)
            or (ec is not None and initial_body_contents is None)
            or (eb is not None and (initial_bendings is None or w_b is None))
        ):
            if vertices is None or elements is None:
                raise ValueError(
                    "Vertices and elements must be provided to compute initial measures, contents, or bending."
                )
            if vertices.shape[-1] not in (2, 3):
                raise ValueError(
                    f"vertices.shape[-1]={vertices.shape[-1]}, but should be 2 or 3."
                )
            if elements.shape[-1] not in (2, 3):
                raise ValueError(
                    f"elements.shape[-1]={elements.shape[-1]}, but should be 2 or 3."
                )
            if vertices.shape[-1] != elements.shape[-1]:
                raise ValueError(
                    f"vertices.shape[-1]={vertices.shape[-1]} does not match elements.shape[-1]={elements.shape[-1]}."
                )
            compute_fn = (
                compute_element_properties_3D
                if vertices.shape[-1] == 3
                else compute_element_properties_2D
            )
            element_verts = vertices[elements]
            if ec is not None and initial_body_contents is None:
                if elements_id is None:
                    if ec.shape != (1,):
                        raise ValueError(
                            f"Content elasticity coefficient (ec) has shape {ec.shape}, but should have shape (..., 1) if elements_id is not provided."
                        )
                    elements_id = jnp.zeros(elements.shape[0], dtype=int)
                elements_id_arr = elements_id
                if elements_id_arr.shape != elements.shape[:-1]:
                    raise ValueError(
                        f"elements_id.shape={elements_id_arr.shape} does not match elements.shape[:-1]={elements.shape[:-1]}. elements.shape={elements.shape}."
                    )
                if (
                    not isinstance(elements_id_arr, jax.core.Tracer)
                    and np.max(np.asarray(elements_id_arr)) + 1 != ec.shape[-1]
                ):
                    raise ValueError(
                        "Number of unique body IDs in elements_id does not match "
                        "number of content elasticity coefficients (ec). "
                        f"ec.shape={ec.shape}."
                    )
                element_verts = _centered_elements(
                    vertices, elements, elements_id_arr, ec.shape[-1]
                )
            (
                initial_element_normals,
                computed_initial_element_measures,
                partial_body_contents,
            ) = compute_fn(element_verts)

            if em is not None and initial_element_measures is None:
                initial_element_measures = computed_initial_element_measures

            if ec is not None and initial_body_contents is None:
                initial_body_contents = jax.ops.segment_sum(
                    partial_body_contents,
                    cast(jax.Array, elements_id),
                    num_segments=ec.shape[-1],
                )

        # Contents
        if ec is not None and initial_body_contents is not None:
            if elements is None:
                raise ValueError(
                    "Content elasticity coefficient (ec) provided but elements is None."
                )
            if elements_id is None:
                raise ValueError(
                    "Content elasticity coefficient (ec) provided but elements_id is None."
                )
            if elements.shape[-1] not in (2, 3):
                raise ValueError(
                    f"elements.shape={elements.shape}, but should have shape=(..., M, 2 or 3)."
                )
            if (
                not isinstance(elements_id, jax.core.Tracer)
                and np.max(np.asarray(elements_id)) + 1 != ec.shape[-1]
            ):
                raise ValueError(
                    f"Number of unique body IDs in elements_id does not match number of content elasticity coefficients (ec). ec.shape={ec.shape}."
                )
            if initial_body_contents.shape[-1] != ec.shape[-1]:
                raise ValueError(
                    f"initial_body_contents.shape[-1]={initial_body_contents.shape[-1]} does not match ec.shape[-1]={ec.shape[-1]}."
                )

        # Measure
        if em is not None:
            if elements is None:
                raise ValueError(
                    "Measure elasticity coefficient (em) provided but elements is None."
                )
            if elements.shape[-1] not in (2, 3):
                raise ValueError(
                    f"elements.shape={elements.shape}, but should have shape=(..., M, 2 or 3)."
                )
            if em.ndim == 0 or em.shape == (1,):
                em = jnp.full(elements.shape[:-1], em, dtype=float)
            if em.shape != elements.shape[:-1]:
                raise ValueError(
                    f"em.shape={em.shape} does not match expected element.shape[:-1]={elements.shape[:-1]}. elements.shape={elements.shape}."
                )

        # Bending
        if eb is not None:
            if element_adjacency is None:
                raise ValueError(
                    "Bending elasticity coefficient (eb) provided but element_adjacency is None."
                )
            if elements is None:
                raise ValueError(
                    "Bending elasticity coefficient (eb) provided but elements is None."
                )
            if element_adjacency.shape[-1] != 2:
                raise ValueError(
                    f"element_adjacency.shape={element_adjacency.shape}, but should have shape=(..., A, 2)."
                )
            if eb.ndim == 0 or jnp.asarray(eb).shape == (1,):
                eb = jnp.full(element_adjacency.shape[:-1], eb, dtype=float)
            if elements.shape[-1] == 3 and element_adjacency_edges is None:
                if vertices is None:
                    raise ValueError(
                        "Bending elasticity coefficient (eb) provided but vertices is None."
                    )
                f1 = elements[element_adjacency[:, 0]]
                matches = (
                    f1[:, :, None] == elements[element_adjacency[:, 1]][:, None, :]
                )
                missing_idx = jnp.argmin(jnp.any(matches, axis=2).astype(int), axis=1)
                v_start = jnp.take_along_axis(
                    f1, ((missing_idx + 1) % 3)[:, None], axis=1
                )
                v_end = jnp.take_along_axis(
                    f1, ((missing_idx + 2) % 3)[:, None], axis=1
                )
                element_adjacency_edges = jnp.concatenate([v_start, v_end], axis=1)
                assert (
                    element_adjacency_edges.shape == element_adjacency.shape
                ), f"element_adjacency_edges.shape={element_adjacency_edges.shape} does not match expected element_adjacency.shape={element_adjacency.shape}."
            if initial_bendings is None:
                # Compute SIGNED reference bending angles with the exact same
                # sign convention used at runtime in
                # compute_potential_energy_w_aux, so that concave (valley)
                # hinges are stress-free in the reference configuration.
                if vertices is None:
                    raise ValueError(
                        "Bending elasticity coefficient (eb) provided but vertices is None."
                    )
                if elements.shape[-1] == 3:
                    assert (
                        element_adjacency_edges is not None
                    ), "3D bending requires element_adjacency_edges."
                    hinge_vertices = vertices[element_adjacency_edges]
                else:
                    hinge_vertices = None
                initial_bendings = signed_bending_angles(
                    initial_element_normals,
                    element_adjacency,
                    hinge_vertices,
                    int(vertices.shape[-1]),
                )

            # Precompute reference bending normalization w_b if not provided
            if w_b is None:
                if vertices is None:
                    raise ValueError(
                        "Bending elasticity coefficient (eb) provided but vertices is None."
                    )
                if elements.shape[-1] == 3:
                    assert (
                        element_adjacency_edges is not None
                    ), "3D bending requires element_adjacency_edges."
                    adj_elem_1 = elements[element_adjacency[:, 0]]
                    adj_elem_2 = elements[element_adjacency[:, 1]]
                    c1_0 = jnp.mean(vertices[adj_elem_1], axis=-2)
                    c2_0 = jnp.mean(vertices[adj_elem_2], axis=-2)
                    dual_length0 = norm(c2_0 - c1_0)

                    h_verts0 = vertices[element_adjacency_edges]
                    hinge_vec0 = h_verts0[:, 1, :] - h_verts0[:, 0, :]
                    hinge_length0 = norm(hinge_vec0)
                    w_b = hinge_length0 / jnp.where(
                        dual_length0 == 0, 1.0, dual_length0
                    )
                else:
                    left_len0 = computed_initial_element_measures[
                        element_adjacency[:, 0]
                    ]
                    right_len0 = computed_initial_element_measures[
                        element_adjacency[:, 1]
                    ]
                    dual_length0 = 0.5 * (left_len0 + right_len0)
                    w_b = 1.0 / jnp.where(dual_length0 == 0, 1.0, dual_length0)

            if initial_bendings.shape != element_adjacency.shape[:-1]:
                raise ValueError(
                    f"initial_bendings.shape={initial_bendings.shape}, but should have element_adjacency.shape[:-1]={element_adjacency.shape[:-1]}. element_adjacency.shape={element_adjacency.shape}."
                )
            if jnp.asarray(eb).shape != element_adjacency.shape[:-1]:
                raise ValueError(
                    f"eb.shape={jnp.shape(eb)} does not match expected element_adjacency.shape[:-1]={element_adjacency.shape[:-1]}. element_adjacency.shape={element_adjacency.shape}."
                )
            if jnp.asarray(w_b).shape != element_adjacency.shape[:-1]:
                raise ValueError(
                    f"w_b.shape={jnp.shape(w_b)} does not match expected element_adjacency.shape[:-1]={element_adjacency.shape[:-1]}."
                )

        # Surface tension
        if gamma is not None:
            if elements is None:
                raise ValueError(
                    "Surface tension coefficient (gamma) provided but elements is None."
                )
            if elements.shape[-1] not in (2, 3):
                raise ValueError(
                    f"elements.shape={elements.shape}, but should have shape=(..., M, 2 or 3)."
                )
            if gamma.ndim == 0 or gamma.shape == (1,):
                gamma = jnp.full(elements.shape[:-1], gamma, dtype=float)
            if gamma.shape != elements.shape[:-1]:
                raise ValueError(
                    f"gamma.shape={gamma.shape} does not match expected element.shape[:-1]={elements.shape[:-1]}. elements.shape={elements.shape}."
                )

        # Edges
        if el is not None:
            if edges is None:
                raise ValueError(
                    "Edge elasticity coefficient (el) provided but edges is None."
                )
            if edges.shape[-1] != 2:
                raise ValueError(
                    f"edges.shape={edges.shape}, but should have shape=(..., E, 2)."
                )
            if el.ndim == 0 or jnp.asarray(el).shape == (1,):
                el = jnp.full(edges.shape[:-1], el, dtype=float)
            if initial_edge_lengths is None:
                if vertices is None:
                    raise ValueError(
                        "Vertices must be provided to compute initial edge lengths."
                    )
                v1 = vertices[edges[:, 0]]
                v2 = vertices[edges[:, 1]]
                v12 = v2 - v1
                initial_edge_lengths = norm(v12)
            if jnp.asarray(initial_edge_lengths).shape != edges.shape[:-1]:
                raise ValueError(
                    f"initial_edge_lengths.shape={jnp.shape(initial_edge_lengths)}, but should have edges.shape[:-1]={edges.shape[:-1]}. edges.shape={edges.shape}."
                )
            if jnp.asarray(el).shape != edges.shape[:-1]:
                raise ValueError(
                    f"el.shape={jnp.shape(el)} does not match expected edges.shape[:-1]={edges.shape[:-1]}. edges.shape={edges.shape}."
                )

        # Validate positivity of reference measures used as energy normalizations.
        # Negative reference contents typically indicate clockwise (CW) vertex
        # winding; the energy divides by these quantities, so a negative value
        # silently produces a negative-stiffness potential.
        _require_positive_reference(
            "initial_element_measures",
            initial_element_measures if em is not None else None,
        )
        _require_positive_reference(
            "initial_body_contents", initial_body_contents if ec is not None else None
        )
        _require_positive_reference(
            "initial_edge_lengths", initial_edge_lengths if el is not None else None
        )

        # Retain the complete vertex count before inactive topology is removed.
        topology = (elements, edges, element_adjacency_edges)
        if vertex_count is None:
            vertex_count = (
                vertices.shape[0]
                if vertices is not None
                else max(
                    (
                        int(np.max(np.asarray(a))) + 1
                        for a in topology
                        if a is not None and a.size
                    ),
                    default=0,
                )
            )
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 0
        ):
            raise ValueError("vertex_count must be a nonnegative integer.")
        if vertices is not None and vertex_count != vertices.shape[0]:
            raise ValueError("vertex_count must match the supplied vertices.")
        # NumPy reads the values: inside jax.jit a jax.numpy test is traced.
        # A traced topology has no value check.
        for indices in topology:
            if indices is None or isinstance(indices, jax.core.Tracer):
                continue
            host = np.asarray(indices)
            if host.size and not np.all((host >= 0) & (host < vertex_count)):
                raise ValueError("Topology indices must lie within vertex_count.")

        # Keep only data required by active terms, even if the user provided extra fields.
        need_elements = any(x is not None for x in (em, ec, eb, gamma))
        need_edges = el is not None
        need_adjacency = eb is not None
        need_elements_id = ec is not None
        need_initial_body_contents = ec is not None
        need_initial_element_measures = em is not None

        if not need_elements:
            elements = None
        if not need_edges:
            edges = None
            initial_edge_lengths = None
        if not need_adjacency:
            element_adjacency = None
            element_adjacency_edges = None
            initial_bendings = None
            w_b = None
        if not need_elements_id:
            elements_id = None
        if not need_initial_body_contents:
            initial_body_contents = None
        if not need_initial_element_measures:
            initial_element_measures = None

        return cls(
            elements=elements,
            edges=edges,
            element_adjacency=element_adjacency,
            element_adjacency_edges=element_adjacency_edges,
            elements_id=(
                jnp.asarray(elements_id, dtype=int) if elements_id is not None else None
            ),
            initial_body_contents=initial_body_contents,
            initial_element_measures=initial_element_measures,
            initial_edge_lengths=(
                jnp.asarray(initial_edge_lengths)
                if initial_edge_lengths is not None
                else None
            ),
            initial_bendings=initial_bendings,
            w_b=jnp.asarray(w_b) if w_b is not None else None,
            em=em,
            ec=ec,
            eb=eb,
            el=el,
            gamma=gamma,
            vertex_count=vertex_count,
        )

    @staticmethod
    @partial(jax.named_call, name="DeformableParticleModel.merge")
    def merge(
        model1: BondedForceModel,
        model2: BondedForceModel | Sequence[BondedForceModel],
    ) -> BondedForceModel:
        if not isinstance(model1, DeformableParticleModel):
            raise TypeError(
                f"DeformableParticleModel.merge expects model1 to be DeformableParticleModel, got {type(model1).__name__}."
            )

        model_cls = type(model1)

        if isinstance(model2, BondedForceModel):
            models_to_merge: list[DeformableParticleModel] = [
                cast(DeformableParticleModel, model2)
            ]
        else:
            models_to_merge = [cast(DeformableParticleModel, m) for m in model2]

        if any(type(m) is not model_cls for m in models_to_merge):
            raise TypeError(
                f"{model_cls.__name__}.merge only supports merging {model_cls.__name__} instances."
            )

        current = model1

        for nxt in models_to_merge:
            vertex_offset = current.vertex_count or (_max_vertex_id(current) + 1)
            element_offset = (
                0 if current.elements is None else int(current.elements.shape[0])
            )

            n_current = _num_bodies(current)
            n_new = _num_bodies(nxt)

            # If any side uses content terms, we need body IDs for all elements.
            need_body_ids = (
                current.ec is not None
                or nxt.ec is not None
                or current.initial_body_contents is not None
                or nxt.initial_body_contents is not None
            )
            cur_elements_id = current.elements_id
            new_elements_id = nxt.elements_id
            if need_body_ids:
                if cur_elements_id is None and current.elements is not None:
                    cur_elements_id = jnp.zeros((current.elements.shape[0],), dtype=int)
                    n_current = max(n_current, 1)
                if new_elements_id is None and nxt.elements is not None:
                    new_elements_id = jnp.zeros((nxt.elements.shape[0],), dtype=int)
                    n_new = max(n_new, 1)

            body_offset = n_current
            if new_elements_id is not None and body_offset > 0:
                new_elements_id = new_elements_id + body_offset

            next_elements = (
                nxt.elements + vertex_offset
                if nxt.elements is not None and vertex_offset > 0
                else nxt.elements
            )
            next_edges = (
                nxt.edges + vertex_offset
                if nxt.edges is not None and vertex_offset > 0
                else nxt.edges
            )
            next_adjacency = (
                nxt.element_adjacency + element_offset
                if nxt.element_adjacency is not None and element_offset > 0
                else nxt.element_adjacency
            )
            next_adj_edges = (
                nxt.element_adjacency_edges + vertex_offset
                if nxt.element_adjacency_edges is not None and vertex_offset > 0
                else nxt.element_adjacency_edges
            )

            # Per-element/edge/adjacency fields: pad missing terms.
            n_elem_cur = (
                0 if current.elements is None else int(current.elements.shape[0])
            )
            n_elem_new = 0 if nxt.elements is None else int(nxt.elements.shape[0])
            n_edge_cur = 0 if current.edges is None else int(current.edges.shape[0])
            n_edge_new = 0 if nxt.edges is None else int(nxt.edges.shape[0])
            n_adj_cur = (
                0
                if current.element_adjacency is None
                else int(current.element_adjacency.shape[0])
            )
            n_adj_new = (
                0
                if nxt.element_adjacency is None
                else int(nxt.element_adjacency.shape[0])
            )

            merged_em = _merge_metric_field(
                current.em, nxt.em, n_elem_cur, n_elem_new, 0.0
            )
            merged_gamma = _merge_metric_field(
                current.gamma, nxt.gamma, n_elem_cur, n_elem_new, 0.0
            )
            merged_initial_element_measures = _merge_metric_field(
                current.initial_element_measures,
                nxt.initial_element_measures,
                n_elem_cur,
                n_elem_new,
                1.0,
            )
            merged_el = _merge_metric_field(
                current.el, nxt.el, n_edge_cur, n_edge_new, 0.0
            )
            merged_initial_edge_lengths = _merge_metric_field(
                current.initial_edge_lengths,
                nxt.initial_edge_lengths,
                n_edge_cur,
                n_edge_new,
                1.0,
            )
            merged_eb = _merge_metric_field(
                current.eb, nxt.eb, n_adj_cur, n_adj_new, 0.0
            )
            merged_initial_bendings = _merge_metric_field(
                current.initial_bendings,
                nxt.initial_bendings,
                n_adj_cur,
                n_adj_new,
                1.0,
            )
            merged_w_b = _merge_metric_field(
                current.w_b,
                nxt.w_b,
                n_adj_cur,
                n_adj_new,
                1.0,
            )

            # Per-body fields (ec/content): pad missing with zero/one.
            merged_ec = _merge_metric_field(current.ec, nxt.ec, n_current, n_new, 0.0)
            merged_initial_body_contents = _merge_metric_field(
                current.initial_body_contents,
                nxt.initial_body_contents,
                n_current,
                n_new,
                1.0,
            )

            merged_kwargs: dict[str, Any] = dict(
                elements=_cat_optional(current.elements, next_elements),
                edges=_cat_optional(current.edges, next_edges),
                element_adjacency=_cat_optional(
                    current.element_adjacency, next_adjacency
                ),
                element_adjacency_edges=_cat_optional(
                    current.element_adjacency_edges, next_adj_edges
                ),
                elements_id=_cat_optional(cur_elements_id, new_elements_id),
                initial_body_contents=merged_initial_body_contents,
                initial_element_measures=merged_initial_element_measures,
                initial_edge_lengths=merged_initial_edge_lengths,
                initial_bendings=merged_initial_bendings,
                w_b=merged_w_b,
                em=merged_em,
                ec=merged_ec,
                eb=merged_eb,
                el=merged_el,
                gamma=merged_gamma,
                vertex_count=vertex_offset
                + (nxt.vertex_count or (_max_vertex_id(nxt) + 1)),
            )
            # Subclasses (plastic variants) merge their extra fields through
            # this single hook so the merge logic cannot diverge between them.
            merged_kwargs.update(model_cls._merge_extra_fields(current, nxt))
            current = model_cls(**merged_kwargs)

        return current

    @classmethod
    def _merge_extra_fields(
        cls,
        current: DeformableParticleModel,
        nxt: DeformableParticleModel,
    ) -> dict[str, Any]:
        """Merge subclass-specific fields for one merge step.

        Subclasses override this to merge their extra dataclass fields (e.g.
        plastic relaxation times). The base model has no extra fields.
        """
        return {}

    @staticmethod
    @partial(jax.named_call, name="DeformableParticleModel.add")
    def add(
        model: BondedForceModel,
        **kwargs: Any,
    ) -> BondedForceModel:
        if not isinstance(model, DeformableParticleModel):
            raise TypeError(
                f"DeformableParticleModel.add expects model to be DeformableParticleModel, got {type(model).__name__}."
            )

        model_cls = type(model)
        new_model = model_cls.Create(**kwargs)
        return model_cls.merge(model, new_model)

    @staticmethod
    @partial(
        jax.named_call, name="DeformableParticleModel.compute_potential_energy_w_aux"
    )
    def compute_potential_energy_w_aux(
        pos: jax.Array,
        state: State,
        system: System,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        dp_model = cast(DeformableParticleModel, system.bonded_force_model)
        vertices = pos
        dim = state.dim
        if dim == 3:
            compute_element_properties = compute_element_properties_3D
        elif dim == 2:
            # Mapping segments avoids an extra float64 GPU gradient buffer.
            compute_element_properties = jax.vmap(compute_element_properties_2D)
        else:
            raise ValueError(
                f"DeformableParticleModel only supports 2D or 3D, got dim={dim}."
            )
        e_element = jnp.array(0.0, dtype=float)
        e_content = jnp.array(0.0, dtype=float)
        e_gamma = jnp.array(0.0, dtype=float)
        e_bending = jnp.array(0.0, dtype=float)
        e_edge = jnp.array(0.0, dtype=float)

        if dp_model.elements is not None:
            current_element_indices = dp_model.elements
            if dp_model.ec is not None and dp_model.elements_id is not None:
                element_vertices = _centered_elements(
                    vertices,
                    current_element_indices,
                    dp_model.elements_id,
                    dp_model.ec.shape[-1],
                )
            else:
                element_vertices = vertices[current_element_indices]
            element_normal, element_measure, partial_content = (
                compute_element_properties(element_vertices)
            )

        # Content
        if (
            dp_model.elements is not None
            and dp_model.elements_id is not None
            and dp_model.ec is not None
            and dp_model.initial_body_contents is not None
        ):
            # 1/2 * sum_K ec_K * C_{K,0} * (C_K/C_{K,0} - 1)^2
            body_content = jax.ops.segment_sum(
                partial_content,
                dp_model.elements_id,
                num_segments=dp_model.ec.shape[-1],
            )
            norm_content_energy = (
                dp_model.ec
                * jnp.square(body_content - dp_model.initial_body_contents)
                / dp_model.initial_body_contents
            )
            e_content = jnp.sum(norm_content_energy) / 2

        # Measure
        if (
            dp_model.elements is not None
            and dp_model.em is not None
            and dp_model.initial_element_measures is not None
        ):
            # 1/2 * sum_m em_m * (M_m - M_{m,0})^2 / M_{m,0}
            norm_measure_energy = (
                dp_model.em
                * jnp.square(element_measure - dp_model.initial_element_measures)
                / dp_model.initial_element_measures
            )
            e_element = jnp.sum(norm_measure_energy) / 2

        # Surface tension
        if dp_model.elements is not None and dp_model.gamma is not None:
            # sum_m gamma_m * M_m
            e_gamma = jnp.sum(dp_model.gamma * element_measure)

        # Bending
        has_bending_reqs = (
            dp_model.elements is not None
            and dp_model.element_adjacency is not None
            and dp_model.eb is not None
            and dp_model.initial_bendings is not None
            and dp_model.w_b is not None
        )
        if dim == 3 and has_bending_reqs:
            has_bending_reqs = dp_model.element_adjacency_edges is not None

        if has_bending_reqs:
            # Narrow types for mypy
            element_adjacency = cast(jax.Array, dp_model.element_adjacency)
            eb = cast(jax.Array, dp_model.eb)
            initial_bendings = cast(jax.Array, dp_model.initial_bendings)
            w_b = cast(jax.Array, dp_model.w_b)

            # 1/2 * sum_a eb_a * w_b,a * (theta_a - theta_{a,0})^2
            if dim == 3:
                # We checked this is not None in has_bending_reqs
                adjacency_edges = cast(jax.Array, dp_model.element_adjacency_edges)
                hinge_vertices = vertices[adjacency_edges]  # (A, 2, 3)
            else:
                hinge_vertices = None

            bending = signed_bending_angles(
                element_normal, element_adjacency, hinge_vertices, dim
            )

            norm_bending_energy = (
                eb * w_b * jnp.square(_angle_difference(bending, initial_bendings))
            )
            e_bending = jnp.sum(norm_bending_energy) / 2

        # Edges
        if (
            dp_model.edges is not None
            and dp_model.el is not None
            and dp_model.initial_edge_lengths is not None
        ):
            # 1/2 * sum_e el_e * (L_e - L_{e,0})^2
            edge_length = norm(
                vertices[dp_model.edges[:, 1]] - vertices[dp_model.edges[:, 0]]
            )
            norm_edge_strain_energy = dp_model.el * jnp.square(
                edge_length - dp_model.initial_edge_lengths
            )
            e_edge = jnp.sum(norm_edge_strain_energy) / 2

        aux = {
            "E_content": e_content,
            "E_element": e_element,
            "E_gamma": e_gamma,
            "E_bending": e_bending,
            "E_edge": e_edge,
        }

        return e_content + e_element + e_gamma + e_bending + e_edge, aux

    @staticmethod
    @jax.jit(inline=True)
    @partial(jax.named_call, name="DeformableParticleModel.compute_potential_energy")
    def compute_potential_energy(
        pos: jax.Array,
        state: State,
        system: System,
    ) -> jax.Array:
        pe_energy, _ = DeformableParticleModel.compute_potential_energy_w_aux(
            pos, state, system
        )
        return pe_energy

    @staticmethod
    @partial(jax.named_call, name="DeformableParticleModel.compute_forces")
    @jax.jit(inline=True)
    def compute_forces(
        pos: jax.Array,
        state: State,
        system: System,
    ) -> tuple[jax.Array, jax.Array]:
        force = -jax.grad(DeformableParticleModel.compute_potential_energy)(
            pos, state, system
        )
        return force, jnp.zeros_like(state.torque)

    @property
    @partial(jax.named_call, name="DeformableParticleModel.force_and_energy_fns")
    def force_and_energy_fns(self) -> tuple[ForceFunction, EnergyFunction, bool]:
        return (
            DeformableParticleModel.compute_forces,
            DeformableParticleModel.compute_potential_energy,
            False,
        )


def _broadcast_tau_s(value: ArrayLike, shape: tuple[int, ...]) -> jax.Array:
    """Broadcast relaxation times; concrete values must be positive or +inf."""
    tau = jnp.broadcast_to(jnp.asarray(value, dtype=float), shape)
    if not isinstance(tau, jax.core.Tracer) and not np.all(np.asarray(tau) > 0):
        raise ValueError("tau_s must contain only positive values or +inf.")
    return tau


def _relax_reference(
    reference: jax.Array, current: jax.Array, dt: jax.Array, tau: jax.Array
) -> jax.Array:
    """Integrate held-geometry relaxation accurately near either endpoint."""
    exponent = -dt / tau
    fraction = -jnp.expm1(exponent)
    return jnp.where(
        fraction <= 0.5,
        reference + fraction * (current - reference),
        current + jnp.exp(exponent) * (reference - current),
    )


def _angle_difference(angle: jax.Array, reference: jax.Array) -> jax.Array:
    """Return the shortest signed angular displacement, in [-pi, pi]."""
    period = 2.0 * jnp.pi
    delta = jnp.fmod(angle - reference, period)
    return jnp.where(
        delta > jnp.pi,
        delta - period,
        jnp.where(delta < -jnp.pi, delta + period, delta),
    )


@partial(jax.named_call, name="DeformableParticleModel.angle_between_normals")
def angle_between_normals(n1: jax.Array, n2: jax.Array) -> jax.Array:
    """Unsigned angle between normals.

    .. warning::
        This loses the sign of the bending angle in 2D and 3D. For reference
        bendings consistent with the runtime energy, use
        :func:`signed_bending_angles` instead.
    """
    return jnp.atan2(norm(cross(n1, n2)), dot(n1, n2))


@partial(jax.named_call, name="DeformableParticleModel.signed_bending_angles")
def signed_bending_angles(
    element_normals: jax.Array,
    element_adjacency: jax.Array,
    hinge_vertices: jax.Array | None,
    dim: int,
) -> jax.Array:
    """Signed bending angle per element adjacency.

    This function is the single source of truth for the bending-angle sign
    convention. The energy, the reference-bending computation at ``Create``
    time, and the plastic bending update all use it.

    Parameters
    ----------
    element_normals : jax.Array
        Unit normals per element. Shape ``(M, dim)``.
    element_adjacency : jax.Array
        Adjacent element pairs. Shape ``(A, 2)``.
    hinge_vertices : jax.Array or None
        Positions of the two shared-edge (hinge) vertices per adjacency,
        ordered as in ``element_adjacency_edges``. Shape ``(A, 2, 3)``.
        Required in 3D. Ignored in 2D.
    dim : int
        Spatial dimension (2 or 3).
    """
    n1 = element_normals[element_adjacency[:, 0]]
    n2 = element_normals[element_adjacency[:, 1]]
    cos = dot(n1, n2)

    if dim == 3:
        assert hinge_vertices is not None, "3D bending requires hinge vertices."
        tangent_vec = hinge_vertices[:, 1, :] - hinge_vertices[:, 0, :]
        tangent = unit(tangent_vec)
        cross_prod = cross(n1, n2)
        sin = dot(cross_prod, tangent)
    else:
        # 2D cross returns shape (A, 1); drop the trailing axis only so that
        # single-adjacency meshes keep shape (A,).
        sin = jnp.squeeze(cross(n1, n2), axis=-1)

    return jnp.atan2(sin, cos)


@partial(jax.named_call, name="DeformableParticleModel.current_bending_angles")
def current_bending_angles(
    model: DeformableParticleModel,
    pos: jax.Array,
    state: State,
) -> jax.Array | None:
    """Signed bending angles of the current configuration.

    Runs the same element-normal and bending-angle pipeline as the energy
    (single source of truth: :func:`signed_bending_angles`). Returns ``None``
    when the model lacks the required bending topology.
    """
    dim = state.dim
    has_reqs = model.elements is not None and model.element_adjacency is not None
    if dim == 3:
        has_reqs = has_reqs and model.element_adjacency_edges is not None
    if not has_reqs:
        return None

    compute_fn = (
        compute_element_properties_3D if dim == 3 else compute_element_properties_2D
    )
    elements = cast(jax.Array, model.elements)
    element_normal, _, _ = compute_fn(pos[elements])

    if dim == 3:
        adjacency_edges = cast(jax.Array, model.element_adjacency_edges)
        hinge_vertices = pos[adjacency_edges]
    else:
        hinge_vertices = None

    return signed_bending_angles(
        element_normal,
        cast(jax.Array, model.element_adjacency),
        hinge_vertices,
        dim,
    )


def _require_positive_reference(name: str, arr: ArrayLike | None) -> None:
    """Raise ValueError when a reference measure is not strictly positive.

    A traced reference has no value and no check.
    """
    if arr is None:
        return
    arr = jnp.asarray(arr)
    if isinstance(arr, jax.core.Tracer):
        return
    host = np.asarray(arr)
    if not np.all(host > 0):
        raise ValueError(
            f"{name} must be strictly positive, got min={float(np.min(host))}. "
            "Negative reference measures/contents usually indicate clockwise "
            "(CW) vertex winding; reorder element vertices counter-clockwise "
            "(CCW) so normals point outward."
        )


def _centered_elements(
    vertices: jax.Array, elements: jax.Array, elements_id: jax.Array, n_bodies: int
) -> jax.Array:
    """Use one nearby origin per body to avoid cancelling absolute-coordinate products."""
    origins = (
        elements[:1, 0]
        if n_bodies == 1
        else jax.ops.segment_min(elements[:, 0], elements_id, num_segments=n_bodies)
    )
    return vertices[elements] - vertices[origins[elements_id], None, :]


@partial(jax.named_call, name="DeformableParticleModel.compute_element_properties_3D")
def compute_element_properties_3D(
    simplex: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return normal, area, and signed volume contribution for ``(..., 3, 3)`` triangles."""
    r1 = simplex[..., 0, :]
    r2 = simplex[..., 1, :] - r1
    r3 = simplex[..., 2, :] - r1
    face_normal = cross(r2, r3) / 2
    partial_vol = dot(face_normal, r1) / 3
    unit_normal, area_face = unit_and_norm(face_normal)
    return (
        unit_normal,
        area_face,
        partial_vol,
    )


@partial(jax.named_call, name="DeformableParticleModel.compute_element_properties_2D")
def compute_element_properties_2D(
    simplex: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return normal, length, and signed area contribution for ``(..., 2, 2)`` segments."""
    r1 = simplex[..., 0, :]
    r2 = simplex[..., 1, :]
    edge = r2 - r1
    tangent, length = unit_and_norm(edge)
    normal = jnp.stack([tangent[..., 1], -tangent[..., 0]], axis=-1)
    partial_area = 0.5 * (r1[..., 0] * r2[..., 1] - r1[..., 1] * r2[..., 0])
    return normal, length, partial_area


@partial(jax.named_call, name="DeformableParticleModel._cat_optional")
def _cat_optional(a: jax.Array | None, b: jax.Array | None) -> jax.Array | None:
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return jnp.concatenate((a, b), axis=0)


@partial(jax.named_call, name="DeformableParticleModel._merge_metric_field")
def _merge_metric_field(
    a: jax.Array | None,
    b: jax.Array | None,
    n_a: int,
    n_b: int,
    fill: float,
) -> jax.Array | None:
    if a is None and b is None:
        return None
    left = a if a is not None else jnp.full((n_a,), fill, dtype=float)
    right = b if b is not None else jnp.full((n_b,), fill, dtype=float)
    return jnp.concatenate((left, right), axis=0)


@partial(jax.named_call, name="DeformableParticleModel._num_bodies")
def _num_bodies(model: DeformableParticleModel) -> int:
    candidates: list[int] = []
    if model.ec is not None:
        candidates.append(int(model.ec.shape[0]))
    if model.initial_body_contents is not None:
        candidates.append(int(model.initial_body_contents.shape[0]))
    if model.elements_id is not None and model.elements_id.size > 0:
        candidates.append(int(jnp.max(model.elements_id)) + 1)
    return max(candidates) if candidates else 0


def _max_vertex_id(model: DeformableParticleModel) -> int:
    candidates: list[int] = []
    for arr in (model.elements, model.edges, model.element_adjacency_edges):
        if arr is not None and arr.size > 0:
            candidates.append(int(jnp.max(arr)))
    return max(candidates) if candidates else -1
