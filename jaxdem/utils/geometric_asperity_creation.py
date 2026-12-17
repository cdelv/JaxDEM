# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Legacy utility functions for creating Geometric Asperity particle states in 2D and 3D.

.. deprecated::
    This module is a legacy duplicate of :mod:`jaxdem.utils.particle_creation`
    with an older, incompatible body-type vocabulary (``"solid"`` here roughly
    corresponds to ``"phantom"`` there). Prefer
    :func:`jaxdem.utils.particle_creation.create_ga_state` for new code.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import warnings
from typing import Any, Literal, cast
from collections.abc import Sequence

import numpy as np

from .quaternion import Quaternion
from .random_sphere_configuration import random_sphere_configuration
from .randomize_orientations import randomize_orientations
from .linalg import cross, norm2, unit
from ..state import State
from ..bonded_forces.deformable_particle import (
    DeformableParticleModel,
    angle_between_normals,
)
from ..bonded_forces.plastic_bending_deformable_particle import (
    PlasticBendingDeformableParticleModel,
)
from ..bonded_forces.plastic_deformable_particle import PlasticDeformableParticleModel
from ..bonded_forces.plastic_perimeter_deformable_particle import (
    PlasticPerimeterDeformableParticleModel,
)

# Shared helpers now live in particle_creation (the maintained module); they are
# re-exported here for backward compatibility. This import direction (legacy ->
# maintained) replaces the old bidirectional lazy-import cycle.
from .particle_creation import (  # noqa: F401  (re-exported legacy names)
    _body_bond_adjacency,
    _ensure_per_body_params,
    _initial_bending_2d,
    _initial_bending_3d,
    _order_boundary_2d,
)

warnings.warn(
    "jaxdem.utils.geometric_asperity_creation is deprecated; use "
    "jaxdem.utils.particle_creation (create_ga_state) instead.",
    DeprecationWarning,
    stacklevel=2,
)


def duplicate_clump_template(template: State, com_positions: jnp.ndarray) -> State:
    """template: a single clump with Ns spheres (template.pos_c same for all spheres, template.clump_id same for all spheres)
    com_positions: (M, dim) desired clump COM positions
    returns: State with M clumps, total N = M*Ns spheres.
    """
    com_positions = jnp.asarray(com_positions, dtype=float)
    M, dim = com_positions.shape
    Ns = template.N
    if dim != template.dim:
        raise ValueError(
            f"com_positions has {dim} coordinates for each position, and the "
            f"template has dimension {template.dim}."
        )

    # repeat template leaf shaped (Ns, ...) -> (M*Ns, ...)
    def tile0(x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        return jnp.broadcast_to(x, (M, *x.shape)).reshape(
            (M * x.shape[0], *x.shape[1:])
        )

    # copy index of each duplicated sphere (0..M-1, each repeated Ns times)
    copy = jnp.repeat(jnp.arange(M, dtype=int), repeats=Ns)  # (M*Ns,)

    # clump COM per sphere
    pos_c = jnp.repeat(com_positions, repeats=Ns, axis=0)  # (M*Ns, dim)

    q = Quaternion(tile0(template.q.w), tile0(template.q.xyz))

    # bond_id / facet_vertices store *array indices*: offset each copy by its
    # node-offset (copy * Ns); -1 padding is preserved.
    uid_offset = copy * Ns
    bond_id = tile0(template.bond_id)
    bond_id = jnp.where(bond_id != -1, bond_id + uid_offset[:, None], -1)

    facet_vertices = tile0(template.facet_vertices)
    facet_vertices = jnp.where(
        facet_vertices != -1, facet_vertices + uid_offset[:, None], -1
    )
    facet_vertices_extra = tile0(template.facet_vertices_extra)
    facet_vertices_extra = jnp.where(
        facet_vertices_extra != -1,
        facet_vertices_extra + uid_offset[:, None, None],
        -1,
    )

    # facet_id values must stay unique across copies.
    n_facets_template = int(template._next_facet_id())
    facet_id = tile0(template.facet_id)
    facet_id = jnp.where(facet_id != -1, facet_id + copy * n_facets_template, -1)
    facet_ids_extra = tile0(template.facet_ids_extra)
    facet_ids_extra = jnp.where(
        facet_ids_extra != -1,
        facet_ids_extra + copy[:, None] * n_facets_template,
        -1,
    )

    return State(
        pos_c=pos_c,
        pos_p=tile0(template.pos_p),
        vel=tile0(template.vel),
        force=tile0(template.force),
        q=q,
        ang_vel=tile0(template.ang_vel),
        torque=tile0(template.torque),
        rad=tile0(template.rad),
        _rad=tile0(template._rad),
        volume=tile0(template.volume),
        mass=tile0(template.mass),
        inertia=tile0(template.inertia),
        clump_id=copy,
        bond_id=bond_id,
        facet_id=facet_id,
        facet_vertices=facet_vertices,
        facet_ids_extra=facet_ids_extra,
        facet_vertices_extra=facet_vertices_extra,
        mat_id=tile0(template.mat_id),
        species_id=tile0(template.species_id),
        fixed=tile0(template.fixed),
    )


def _ensure_single_body_coeff(
    x: float | jax.Array | None, name: str
) -> jnp.ndarray | None:
    """DeformableParticleModel.Create expects coefficient arrays of shape (num_bodies,).
    For the single-body builders, accept scalars and coerce to shape (1,).
    """
    if x is None:
        return None
    arr = jnp.asarray(x, dtype=float)
    if arr.ndim == 0:
        return arr[None]
    if arr.ndim == 1 and arr.shape == (1,):
        return arr
    raise ValueError(f"{name} must be a scalar or shape (1,), got {arr.shape}")


def _rotate_points_2d(
    pts: jnp.ndarray, theta: jnp.ndarray, center: jnp.ndarray
) -> jnp.ndarray:
    """Rotate 2D points around center by angle theta (radians)."""
    c = jnp.cos(theta)
    s = jnp.sin(theta)
    r = pts - center
    x = c * r[:, 0] - s * r[:, 1]
    y = s * r[:, 0] + c * r[:, 1]
    return jnp.stack([x, y], axis=1) + center


def _rotate_points_3d_quat(
    pts: jnp.ndarray, q4: jnp.ndarray, center: jnp.ndarray
) -> jnp.ndarray:
    """Rotate 3D points around center by quaternion q4 = [w, x, y, z].
    Uses the same formula as `Quaternion.rotate` (vectorized for points).
    """
    r = pts - center
    w = q4[0]
    xyz = q4[1:4]
    # T = xyz x v
    T = cross(jnp.broadcast_to(xyz, r.shape), r)
    # B = xyz x T
    B = cross(jnp.broadcast_to(xyz, r.shape), T)
    r_rot = r + 2.0 * (w * T + B)
    return r_rot + center


def _randomize_orientation(pts: jnp.ndarray, *, key: jax.Array) -> jnp.ndarray:
    """Randomly rotate a single deformable body's node positions about its centroid."""
    dim = pts.shape[-1]
    center = jnp.mean(pts, axis=0)
    if dim == 2:
        theta = jax.random.uniform(key, (), minval=0.0, maxval=2.0 * jnp.pi)
        return _rotate_points_2d(pts, theta, center)
    if dim == 3:
        q4 = jax.random.normal(key, (4,))
        q4 = unit(q4)
        return _rotate_points_3d_quat(pts, q4, center)
    return pts


def _polygon_elements_from_order(order: jnp.ndarray) -> jnp.ndarray:
    """Build (M,2) segments from ordered vertex indices."""
    return jnp.stack([order, jnp.roll(order, -1)], axis=1)


def _bending_adjacency_for_ring(n_elements: int) -> jnp.ndarray:
    """Consecutive element pairs (m, (m+1)%M). Shape (M,2)."""
    m = jnp.arange(n_elements, dtype=int)
    return jnp.stack([m, (m + 1) % n_elements], axis=1)


def generate_asperities_2d(
    asperity_radius: float,
    particle_radius: float,
    num_vertices: int,
    aspect_ratio: float = 1.0,
    add_core: bool | None = False,
    use_uniform_mesh: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """asperity_radius: float - radius of the asperities
    particle_radius: float - outer-most radius of the particle (major axis if an ellipse)
    num_vertices: int - number of asperities
    aspect_ratio: float - optional aspect ratio of the ellipse
    add_core: bool - optional.  Adds a central core particle ("true" physical core) if True,
    otherwise does nothing.
    use_uniform_mesh: bool - whether to use uniformly spaced vertices, only relevant for ellipses
    ____
    returns:
    asperity_positions: jnp.ndarray - (num_vertices + add_core, 2) array of positions of the asperities
    asperity_radii: jnp.ndarray - (num_vertices + add_core,) array of radii of the asperities
    ____
    notes:
    creates a particle composed of a set of surface asperities
    places asperities along either a circle or an ellipse in 2d
    makes sure that the outer-most length of the particle is equal to 2 * particle_radius
    adds a core which is useful for covering up large gaps between adjacent asperities.
    """
    from shapely.geometry import Point  # type: ignore[import-untyped]
    from shapely import affinity  # type: ignore[import-untyped]

    core_radius = particle_radius - asperity_radius
    if asperity_radius > particle_radius:
        print(
            f"Warning: asperity radius exceeds particle radius.  {asperity_radius} > {particle_radius}"
        )
    if aspect_ratio < 1:
        aspect_ratio = 1 / aspect_ratio
    a = core_radius
    b = core_radius / aspect_ratio
    circle = Point(0.0, 0.0).buffer(1.0, quad_segs=1000 * int(num_vertices))
    if use_uniform_mesh and aspect_ratio != 1.0:
        # when making an ellipse, select the points evenly along the outer perimeter
        # this avoids asperities bunching up at the major axis
        ellipse = affinity.scale(circle, xfact=a, yfact=b)
        # distances = jnp.sort(jnp.random.uniform(0, ellipse.length, num_vertices))  # for random case
        distances = jnp.arange(int(num_vertices)) * ellipse.length / num_vertices
        points = [ellipse.boundary.interpolate(d) for d in distances]
        asperity_positions = jnp.array([[p.x, p.y] for p in points])
    else:
        distances = jnp.arange(int(num_vertices)) * circle.length / num_vertices
        points = [circle.boundary.interpolate(d) for d in distances]
        asperity_positions = jnp.array([[p.x * a, p.y * b] for p in points])
    asperity_radii = jnp.ones(int(num_vertices)) * asperity_radius

    if add_core:
        if aspect_ratio == 1.0:
            asperity_positions = jnp.concatenate(
                (asperity_positions, jnp.zeros((1, 2))), axis=0
            )
            asperity_radii = jnp.concatenate(
                (asperity_radii, jnp.array([core_radius])), axis=0
            )
        else:
            print("Warning: ellipse core not yet supported")
    return asperity_positions, asperity_radii


def compute_polygon_properties(
    shape: Any, mass: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Green's theorem: COM, polar inertia, and principal-axis quaternion for a 2D solid."""
    from shapely.geometry.polygon import orient  # type: ignore[import-untyped]
    import numpy as np

    shape_ccw = orient(shape, sign=1.0)
    coords = np.array(shape_ccw.exterior.coords[:-1])
    x, y = coords[:, 0], coords[:, 1]

    x1, y1 = x, y
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x1 * y2 - x2 * y1

    area = 0.5 * np.sum(cross)
    cx = np.sum((x1 + x2) * cross) / (6.0 * area)
    cy = np.sum((y1 + y2) * cross) / (6.0 * area)

    ixx_o = np.sum(cross * (y1**2 + y1 * y2 + y2**2)) / 12.0
    iyy_o = np.sum(cross * (x1**2 + x1 * x2 + x2**2)) / 12.0
    ixy_o = np.sum(cross * (x1 * y2 + 2 * x1 * y1 + 2 * x2 * y2 + x2 * y1)) / 24.0

    A = abs(area)
    ixx = ixx_o - area * cy**2
    iyy = iyy_o - area * cx**2
    ixy = ixy_o - area * cx * cy

    density = mass / A
    i_polar = (ixx + iyy) * density

    C = np.array([[iyy, ixy], [ixy, ixx]])
    _, eigvecs = np.linalg.eigh(C)
    theta = np.arctan2(eigvecs[1, 0], eigvecs[0, 0])

    half = theta / 2.0
    q = jnp.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    pos_c = jnp.array([cx, cy])

    return pos_c, q, jnp.asarray(i_polar, dtype=float), jnp.asarray(A, dtype=float)


def compute_mesh_properties(
    mesh: Any, mass: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact mesh-based: COM, principal inertia (3-vector), and quaternion for a 3D solid."""
    import numpy as np
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    density = mass / mesh.volume
    com = jnp.array(mesh.center_mass)

    # mesh.moment_inertia: 3x3 inertia tensor at unit density about COM
    i_tensor = np.array(mesh.moment_inertia) * density
    i_tensor = 0.5 * (i_tensor + i_tensor.T)

    eigvals, eigvecs = np.linalg.eigh(i_tensor)

    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, -1] *= -1

    rot = Rotation.from_matrix(eigvecs)
    q_xyzw = rot.as_quat()  # scipy: [x, y, z, w]
    q = jnp.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])  # JaxDEM: [w, x, y, z]

    return com, q, jnp.array(eigvals), jnp.asarray(mesh.volume, dtype=float)


def make_single_particle_2d(
    asperity_radius: float,
    particle_radius: float,
    num_vertices: int,
    aspect_ratio: float = 1.0,
    body_type: str | None = "solid",
    use_uniform_mesh: bool = False,
    particle_center: Sequence[float] = (0.0, 0.0),
    mass: float = 1.0,
    quad_segs: int = 10_000,
) -> State:
    """asperity_radius: float - radius of the asperities
    particle_radius: float - outer-most radius of the particle (major axis if an ellipse)
    num_vertices: int - number of asperities
    aspect_ratio: float - optional aspect ratio of the ellipse
    body_type: str - optional. 'true-solid' (physical core), 'solid' (core used for area and inertia), 'point' (point masses)
    use_uniform_mesh: bool - whether to use uniformly spaced vertices, only relevant for ellipses
    particle_center: Sequence[float] - optional particle center location
    mass: float - optional mass of the entire particle
    quad_segs: int - optional number of segments used to approximate each asperity circle
    when computing the body's area and inertia via shapely
    ____
    returns:
    single_clump_state: State - jaxdem state object containing the single clump particle in 2d.
    """
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union  # type: ignore[import-untyped]

    if body_type not in ["true-solid", "solid", "point"]:
        raise ValueError(f"body_type {body_type} not understood")

    if aspect_ratio < 1.0:
        raise ValueError("aspect_ratio cannot be less than 1.0")

    add_core = body_type in ["true-solid", "solid"]

    asperity_positions, asperity_radii = generate_asperities_2d(
        asperity_radius=asperity_radius,
        particle_radius=particle_radius,
        num_vertices=num_vertices,
        aspect_ratio=aspect_ratio,
        add_core=add_core,
        use_uniform_mesh=use_uniform_mesh,
    )

    if body_type == "point":
        n = asperity_positions.shape[0]
        m_i = mass / n
        pos_c = jnp.mean(asperity_positions, axis=0)
        r_sq = norm2(asperity_positions - pos_c)
        i_polar = jnp.sum(m_i * r_sq)
        r_prime = asperity_positions - pos_c
        cov = jnp.einsum("ni,nj->ij", r_prime, r_prime) * m_i
        _, eigvecs = jnp.linalg.eigh(cov)
        theta = jnp.arctan2(eigvecs[1, 0], eigvecs[0, 0])
        half = theta / 2.0
        q = jnp.array([jnp.cos(half), 0.0, 0.0, jnp.sin(half)])
        vol = jnp.sum(jnp.pi * asperity_radii**2)
    else:
        shapes = []
        if body_type == "true-solid":
            if aspect_ratio > 1.0:
                raise ValueError("true-solid particle not implemented for 2D ellipses")
            shapes = [
                Point(p).buffer(r, quad_segs=quad_segs)
                for p, r in zip(asperity_positions, asperity_radii, strict=False)
            ]
        if body_type == "solid":
            if aspect_ratio == 1.0:
                shapes = [
                    Point(p).buffer(r, quad_segs=quad_segs)
                    for p, r in zip(asperity_positions, asperity_radii, strict=False)
                ]
                asperity_positions = asperity_positions[:-1]
                asperity_radii = asperity_radii[:-1]
            else:
                shapes = [
                    Point(p).buffer(r, quad_segs=quad_segs)
                    for p, r in zip(asperity_positions, asperity_radii, strict=False)
                ] + [Polygon(asperity_positions)]
        shape = unary_union(shapes)
        if shape.geom_type == "MultiPolygon":
            raise ValueError(
                "Shape is not simply connected — asperities may not overlap. "
                "Try increasing asperity_radius or decreasing num_vertices."
            )

        pos_c, q, i_polar, A = compute_polygon_properties(shape, mass)
        vol = A

    n = asperity_positions.shape[0]
    q_state = Quaternion.create(
        w=jnp.full((n, 1), q[0]),
        xyz=jnp.tile(q[1:], (n, 1)),
    )
    particle_center_arr = jnp.asarray(particle_center, dtype=float)
    sphere_pos = asperity_positions + particle_center_arr
    pos_c_tiled = jnp.tile(pos_c + particle_center_arr, (n, 1))

    state = State.create(
        pos=pos_c_tiled,
        pos_p=Quaternion.rotate_back(q_state, sphere_pos - pos_c_tiled),
        rad=asperity_radii,
        clump_id=jnp.zeros(n),
        volume=jnp.ones(n) * vol,
        mass=jnp.ones(n) * mass,
        inertia=jnp.full((n, 1), i_polar),
        q=q_state,
    )

    return state


def make_single_deformable_ga_particle_2d(
    asperity_radius: float,
    particle_radius: float,
    num_vertices: int,
    *,
    aspect_ratio: float = 1.0,
    use_uniform_mesh: bool = False,
    particle_center: Sequence[float] = (0.0, 0.0),
    mass: float = 1.0,
    # Energy coefficients (per body; scalars accepted)
    em: float | jnp.ndarray | None = None,
    ec: float | jnp.ndarray | None = None,
    eb: float | jnp.ndarray | None = None,
    el: float | jnp.ndarray | None = None,
    gamma: float | jnp.ndarray | None = None,
    random_orientation: bool = True,
    seed: int | None = None,
) -> tuple[State, DeformableParticleModel]:
    """Build a single 2D GA particle as a deformable particle.

    Nodes are asperity centers. Boundary elements form a closed polygon
    through the boundary nodes.
    """
    # 1) Generate GA nodes
    pts, rads = generate_asperities_2d(
        asperity_radius=asperity_radius,
        particle_radius=particle_radius,
        num_vertices=num_vertices,
        aspect_ratio=aspect_ratio,
        add_core=False,
        use_uniform_mesh=use_uniform_mesh,
    )
    pts = jnp.asarray(pts, dtype=float) + jnp.asarray(particle_center, dtype=float)
    rads = jnp.asarray(rads, dtype=float)

    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    shape = unary_union(
        [Point(p).buffer(r, quad_segs=1e4) for p, r in zip(pts, rads, strict=False)]
        + [Polygon(pts)]
    )

    if random_orientation:
        import numpy as np

        if seed is None:
            seed = int(np.random.randint(0, 1_000_000_000))
        pts = _randomize_orientation(pts, key=jax.random.PRNGKey(seed))

    # 2) Build boundary ordering (exclude core if present)
    n_nodes = pts.shape[0]

    boundary_idx = jnp.arange(n_nodes, dtype=int)

    boundary_order = _order_boundary_2d(pts, boundary_idx)
    elements = _polygon_elements_from_order(boundary_order)  # (M,2)
    elements_id = jnp.zeros((elements.shape[0],), dtype=int)

    # 3) Optional edges / bending topology
    edges = elements if el is not None else None

    element_adjacency = None
    initial_bending = None
    if eb is not None:
        element_adjacency = _bending_adjacency_for_ring(elements.shape[0])
        initial_bending = _initial_bending_2d(pts, elements, element_adjacency)

    # 4) State (single deformable body => fully-connected intra-body bond
    # adjacency; State.create expects an adjacency list, not body labels)
    state = State.create(
        pos=pts,
        rad=rads,
        mass=(mass / n_nodes)
        * jnp.ones((n_nodes,), dtype=float),  # total mass constant for all particles
        # mass=(mass) * jnp.ones((n_nodes,), dtype=float),
        bond_id=_body_bond_adjacency(1, n_nodes),
        volume=jnp.ones(pts.shape[0])
        * (shape.area / n_nodes),  # dp vertices share the volume evenly
    )

    # 5) Container (single body => coefficient arrays length 1)
    em = _ensure_single_body_coeff(em, "em")
    ec = _ensure_single_body_coeff(ec, "ec")
    eb = _ensure_single_body_coeff(eb, "eb")
    el = _ensure_single_body_coeff(el, "el")
    gamma = _ensure_single_body_coeff(gamma, "gamma")
    container = DeformableParticleModel.Create(
        vertices=state.pos,
        elements=elements,
        elements_id=elements_id,
        element_adjacency=element_adjacency,
        initial_bendings=initial_bending,
        edges=edges,
        em=em,
        ec=ec,
        eb=eb,
        el=el,
        gamma=gamma,
    )

    return state, container


def make_single_deformable_ga_particle_3d(
    asperity_radius: float,
    particle_radius: float,
    target_num_vertices: int,
    *,
    aspect_ratio: Sequence[float] = (1.0, 1.0, 1.0),
    use_uniform_mesh: bool = False,
    mesh_type: str = "ico",
    particle_center: Sequence[float] = (0.0, 0.0, 0.0),
    mass: float = 1.0,
    # Energy coefficients (per body; scalars accepted)
    em: float | jnp.ndarray | None = None,
    ec: float | jnp.ndarray | None = None,
    eb: float | jnp.ndarray | None = None,
    el: float | jnp.ndarray | None = None,
    gamma: float | jnp.ndarray | None = None,
    random_orientation: bool = True,
    seed: int | None = None,
) -> tuple[State, DeformableParticleModel]:
    """Build a single 3D GA particle as a deformable particle.

    Nodes are asperity centers. Boundary elements are the convex hull
    triangles through the boundary nodes.
    """
    import numpy as np

    # 1) Generate GA nodes
    pts, rads, mesh = cast(
        tuple[jnp.ndarray, jnp.ndarray, Any],
        generate_asperities_3d(
            asperity_radius=asperity_radius,
            particle_radius=particle_radius,
            target_num_vertices=target_num_vertices,
            aspect_ratio=aspect_ratio,
            add_core=False,
            use_uniform_mesh=use_uniform_mesh,
            mesh_type=mesh_type,
            return_mesh=True,
        ),
    )
    pts = jnp.asarray(pts, dtype=float) + jnp.asarray(particle_center, dtype=float)
    rads = jnp.asarray(rads, dtype=float)

    # Compute the actual union volume from the boolean union of sphere meshes
    union_mesh = generate_mesh(
        asperity_positions=pts,
        asperity_radii=rads,
        subdivisions=4,
    )

    if random_orientation:
        if seed is None:
            seed = int(np.random.randint(0, 1_000_000_000))
        pts = _randomize_orientation(pts, key=jax.random.PRNGKey(seed))

    # 2) Determine boundary nodes (exclude core if present)
    n_nodes = pts.shape[0]

    faces = np.asarray(mesh.faces, dtype=int)
    edges = np.asarray(mesh.edges_unique, dtype=int)
    adjacency = np.asarray(mesh.face_adjacency, dtype=int)

    v0, v1, v2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    initial_bending = angle_between_normals(
        jnp.asarray(n[adjacency[:, 0]]), jnp.asarray(n[adjacency[:, 1]])
    )

    # 5) State (single deformable body => fully-connected intra-body bond
    # adjacency; State.create expects an adjacency list, not body labels)
    state = State.create(
        pos=pts,
        rad=rads,
        mass=(mass / n_nodes) * jnp.ones((n_nodes,), dtype=float),
        bond_id=_body_bond_adjacency(1, n_nodes),
        volume=jnp.ones(pts.shape[0]) * (union_mesh.volume / n_nodes),
    )

    # 6) Container (single body => coefficient arrays length 1)
    em = _ensure_single_body_coeff(em, "em")
    ec = _ensure_single_body_coeff(ec, "ec")
    eb = _ensure_single_body_coeff(eb, "eb")
    el = _ensure_single_body_coeff(el, "el")
    gamma = _ensure_single_body_coeff(gamma, "gamma")
    container = DeformableParticleModel.Create(
        vertices=state.pos,
        elements=faces,
        element_adjacency=adjacency,
        initial_bendings=initial_bending,
        edges=edges,
        em=em,
        ec=ec,
        eb=eb,
        el=el,
        gamma=gamma,
    )

    return state, container


def generate_asperities_3d(
    asperity_radius: float,
    particle_radius: float,
    target_num_vertices: int,
    aspect_ratio: Sequence[float] = (1.0, 1.0, 1.0),
    add_core: bool | None = False,
    use_uniform_mesh: bool = False,
    mesh_type: str = "ico",
    return_mesh: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray] | tuple[jnp.ndarray, jnp.ndarray, Any]:
    """asperity_radius: float - radius of the asperities
    particle_radius: float - outer-most radius of the particle (major axis if an ellipsoid)
    target_num_vertices: int - target number of asperities - usually not met due to icosphere subdivision
    aspect_ratio: Sequence[float] - optional aspect ratios of the ellipsoid
    add_core: bool - optional.  Adds a central core particle if True, otherwise does nothing
    use_uniform_mesh: bool - whether to use uniformly spaced vertices, only relevant for ellipsoids
    mesh_type: str - one of 'ico', 'octa', or 'tetra' (icosphere, octasphere, tetrasphere).
    icosphere has the most, but smallest, defects. tetrasphere has the fewest, but largest,
    defects. octasphere is intermediate.  tetrasphere offers the finest granularity of
    achievable vertex counts (2n^2+2 vs 4n^2+2 for octa and 10n^2+2 for ico).
    ____
    returns:
    asperity_positions: jnp.ndarray - (num_vertices + add_core, 3) array of positions of the asperities
    asperity_radii: jnp.ndarray - (num_vertices + add_core,) array of radii of the asperities
    ____
    notes:
    creates a particle composed of a set of surface asperities
    places asperities along either a sphere or an ellipsoid in 3d
    makes sure that the outer-most length of the particle is equal to 2 * particle_radius
    adds a core which is useful for covering up large gaps between adjacent asperities
    the number of subdivisions for the icosphere mesh is suggested from target_num_vertices.
    """
    import trimesh  # type: ignore[import-not-found, import-untyped, unused-ignore]
    import meshzoo  # type: ignore[import-not-found]

    if len(aspect_ratio) != 3:
        raise ValueError(
            f"Error: aspect ratio must be a 3-length list-like.  Expected 3, got {len(aspect_ratio)}"
        )
    aspect_ratio_arr = jnp.asarray(aspect_ratio)
    aspect_ratio_arr /= jnp.min(aspect_ratio_arr)
    if asperity_radius > particle_radius:
        print(
            f"Warning: asperity radius exceeds particle radius.  {asperity_radius} > {particle_radius}"
        )
    core_radius = particle_radius - asperity_radius
    if mesh_type == "tetra":
        n_tetra = jnp.maximum(jnp.round(jnp.sqrt((target_num_vertices - 2) / 2)), 1)
        pts, tri = meshzoo.tetra_sphere(int(n_tetra))
    elif mesh_type == "octa":
        n_octa = jnp.maximum(jnp.round(jnp.sqrt((target_num_vertices - 2) / 4)), 1)
        pts, tri = meshzoo.octa_sphere(int(n_octa))
    elif mesh_type == "ico":
        n_ico = jnp.maximum(jnp.round(jnp.sqrt((target_num_vertices - 2) / 10)), 1)
        pts, tri = meshzoo.icosa_sphere(int(n_ico))
    else:
        raise ValueError(
            f'Error: mesh_type {mesh_type} not supported.  Must be one of "tetra", "octa", "ico"'
        )
    pts = jnp.asarray(pts, dtype=float) * core_radius
    tri = jnp.asarray(tri, dtype=int)
    m = trimesh.Trimesh(vertices=pts, faces=tri, process=False)
    m.apply_scale(  # type: ignore[no-untyped-call, unused-ignore]
        np.asarray(aspect_ratio_arr, dtype=float)
    )
    if use_uniform_mesh and jnp.sum(aspect_ratio_arr) > 3:
        # when using an ellipsoid, re-mesh to ensure the vertices are evenly spaced
        # this avoids asperities bunching up at the major axes
        raise ValueError("Using uniform mesh isn't supported yet")
    asperity_positions = jnp.asarray(np.asarray(m.vertices, dtype=float))
    asperity_radii = jnp.ones(m.vertices.shape[0]) * asperity_radius
    if add_core:
        if jnp.all(aspect_ratio_arr == 1.0):
            asperity_positions = jnp.concatenate(
                (asperity_positions, jnp.zeros((1, 3))), axis=0
            )
            asperity_radii = jnp.concatenate(
                (asperity_radii, jnp.array([core_radius])), axis=0
            )
        else:
            print("Warning: ellipsoid core not yet supported")
    if return_mesh:
        return asperity_positions, asperity_radii, m
    return asperity_positions, asperity_radii


def generate_mesh(
    asperity_positions: jnp.ndarray, asperity_radii: jnp.ndarray, subdivisions: int
) -> Any:

    import trimesh

    meshes = []
    for a, r in zip(asperity_positions, asperity_radii, strict=False):
        m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=float(r))
        m.apply_translation(a)
        meshes.append(m)
    engines: set[str | None] = getattr(trimesh.boolean, "engines_available", set())
    if "manifold" in engines:
        mesh = trimesh.boolean.union(meshes, engine="manifold")
    elif None in engines:
        mesh = trimesh.boolean.union(meshes, engine=None)
    else:
        raise RuntimeError(
            "No trimesh boolean backend is available; can't union sphere meshes. "
            "Install one (recommended: `pip install manifold3d`)."
        )

    assert mesh.is_volume
    return mesh


def make_single_particle_3d(
    asperity_radius: float,
    particle_radius: float,
    target_num_vertices: int,
    aspect_ratio: Sequence[float] = (1.0, 1.0, 1.0),
    body_type: str | None = "solid",
    use_uniform_mesh: bool = False,
    particle_center: Sequence[float] = (0.0, 0.0, 0.0),
    mass: float = 1.0,
    mesh_subdivisions: int = 4,
    mesh_type: str = "ico",
) -> State:
    """asperity_radius: float - radius of the asperities
    particle_radius: float - outer-most radius of the particle (major axis if an ellipsoid)
    target_num_vertices: int - target number of asperities - usually not met due to icosphere subdivision
    aspect_ratio: Sequence[float] - optional aspect ratios of the ellipsoid (length 3)
    body_type: str - 'true-solid' (physical core), 'solid' (core used for volume and inertia), 'point' (point masses)
    use_uniform_mesh: bool - whether to use uniformly spaced vertices, only relevant for ellipsoids
    particle_center: Sequence[float] - optional particle center location
    mass: float - optional mass of the entire particle
    mesh_subdivisions: int - number of subdivisions for the icosphere mesh used to define the volume
    mesh_type: str - one of 'ico', 'octa', or 'tetra'
    ____
    returns:
    state: State - jaxdem state object containing the single clump particle in 3d.
    """
    import numpy as np

    if body_type not in ["true-solid", "solid", "point"]:
        raise ValueError(f"body_type {body_type} not understood")

    add_core = body_type in ["true-solid", "solid"]

    asperity_positions, asperity_radii = cast(
        tuple[jnp.ndarray, jnp.ndarray],
        generate_asperities_3d(
            asperity_radius=asperity_radius,
            particle_radius=particle_radius,
            target_num_vertices=target_num_vertices,
            aspect_ratio=aspect_ratio,
            add_core=add_core,
            use_uniform_mesh=use_uniform_mesh,
            mesh_type=mesh_type,
            return_mesh=False,
        ),
    )
    if body_type == "point":
        n = asperity_positions.shape[0]
        m_i = mass / n
        pos_c = jnp.mean(asperity_positions, axis=0)
        r_prime = asperity_positions - pos_c
        r_sq = norm2(r_prime)

        # Point-mass inertia tensor: I_ij = Sigma m_k (|r_k|^2 delta_ij - r_ki r_kj)
        term1 = jnp.sum(m_i * r_sq[:, None, None] * jnp.eye(3)[None, :, :], axis=0)
        term2 = m_i * jnp.einsum("ni,nj->ij", r_prime, r_prime)
        i_tensor = term1 - term2
        i_tensor = 0.5 * (i_tensor + i_tensor.T)

        eigvals, eigvecs = jnp.linalg.eigh(i_tensor)

        eigvecs_np = np.array(eigvecs)
        if np.linalg.det(eigvecs_np) < 0:
            eigvecs_np[:, -1] *= -1

        from scipy.spatial.transform import Rotation

        rot = Rotation.from_matrix(eigvecs_np)
        q_xyzw = rot.as_quat()  # [x, y, z, w]
        q = jnp.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        inertia = eigvals  # (3,) principal moments
        vol = jnp.sum(4.0 / 3.0 * jnp.pi * asperity_radii**3)

    else:
        mesh = generate_mesh(
            asperity_positions=asperity_positions,
            asperity_radii=asperity_radii,
            subdivisions=mesh_subdivisions,
        )

        if body_type == "solid":
            # Remove core from physical spheres (it was only used for mesh volume/inertia).
            # generate_asperities_3d only adds a core for isotropic aspect ratios,
            # so only trim if one was actually appended.
            aspect_ratio_arr = jnp.asarray(aspect_ratio) / jnp.min(
                jnp.asarray(aspect_ratio)
            )
            if jnp.all(aspect_ratio_arr == 1.0):
                asperity_positions = asperity_positions[:-1]
                asperity_radii = asperity_radii[:-1]

        pos_c, q, inertia, vol = compute_mesh_properties(mesh, mass)

    # ---- Build State (common to all body types) ----
    n = asperity_positions.shape[0]
    q_state = Quaternion.create(
        w=jnp.full((n, 1), q[0]),
        xyz=jnp.tile(q[1:], (n, 1)),
    )
    particle_center_arr = jnp.asarray(particle_center, dtype=float)
    sphere_pos = asperity_positions + particle_center_arr
    pos_c_tiled = jnp.tile(pos_c + particle_center_arr, (n, 1))

    state = State.create(
        pos=pos_c_tiled,
        pos_p=Quaternion.rotate_back(q_state, sphere_pos - pos_c_tiled),
        rad=asperity_radii,
        clump_id=jnp.zeros(n),
        volume=jnp.ones(n) * vol,
        mass=jnp.ones(n) * mass,
        inertia=jnp.tile(inertia, (n, 1)),  # (n, 3) for 3D
        q=q_state,
    )

    return state


def generate_ga_clump_state(
    particle_radii: jnp.ndarray,
    vertex_counts: jnp.ndarray,
    phi: float,
    dim: int,
    asperity_radius: float,
    *,
    seed: int | None = None,
    body_type: str | None = "solid",
    use_uniform_mesh: bool = False,
    mass: float = 1.0,
    aspect_ratio: float | Sequence[float] | None = None,
    quad_segs: int = 10_000,
    mesh_subdivisions: int = 4,
    mesh_type: str = "ico",
    use_random_orientations: bool = True,
) -> tuple[State, jnp.ndarray]:
    """Build a `jaxdem.State` containing a system of Geometric Asperity model particles as clumps in either 2D or 3D."""
    if particle_radii.size != vertex_counts.size:
        raise ValueError(
            f"particle_radii and vertex_counts must be the same size!  sizes do not match: {particle_radii.size} and {vertex_counts.size}"
        )

    if aspect_ratio is None:
        aspect_ratio = 1.0 if dim == 2 else [1.0, 1.0, 1.0]

    import numpy as np
    from tqdm import tqdm  # type: ignore[import-untyped]

    # create initial positions
    if seed is None:
        seed = int(np.random.randint(0, int(1e9)))
    sphere_pos, box_size = random_sphere_configuration(
        np.asarray(particle_radii, dtype=float).tolist(), phi, dim, int(seed)
    )

    rad_nv = jnp.column_stack((particle_radii, vertex_counts))
    unique_rad_nv, ids = jnp.unique(rad_nv, axis=0, return_inverse=True)
    state = None

    # loop over unique particle types
    for idx, (rad, nv) in tqdm(
        enumerate(unique_rad_nv), desc="Generating Clumps", total=unique_rad_nv.shape[0]
    ):
        # create a template state for each particle type
        nv = int(nv)
        if dim == 2:
            if not isinstance(aspect_ratio, (int, float, np.floating)):
                raise TypeError(
                    f"For dim=2, expected aspect_ratio to be a float; got {type(aspect_ratio)}"
                )
            template_state = make_single_particle_2d(
                particle_radius=rad,
                num_vertices=nv,
                asperity_radius=asperity_radius,
                body_type=body_type,
                use_uniform_mesh=use_uniform_mesh,
                mass=mass,
                aspect_ratio=float(aspect_ratio),
                quad_segs=quad_segs,
            )
        elif dim == 3:
            if isinstance(aspect_ratio, (int, float)) and aspect_ratio == 1.0:
                aspect_ratio = [1.0, 1.0, 1.0]
            aspect_ratio_3d = jnp.asarray(aspect_ratio)
            if aspect_ratio_3d.shape != (3,):
                raise TypeError(
                    f"For dim=3, expected aspect_ratio to be a length-3 sequence; got shape {aspect_ratio_3d.shape}"
                )
            template_state = make_single_particle_3d(
                particle_radius=rad,
                target_num_vertices=nv,
                asperity_radius=asperity_radius,
                body_type=body_type,
                use_uniform_mesh=use_uniform_mesh,
                mass=mass,
                aspect_ratio=tuple(float(x) for x in np.asarray(aspect_ratio_3d)),
                mesh_subdivisions=mesh_subdivisions,
                mesh_type=mesh_type,
            )
        else:
            raise ValueError(f"dim: {dim} not supported")

        # duplicate the template state for each instance of the particle type
        # set the duplicated particle positions to be at the sphere positions
        duplicated_state = duplicate_clump_template(
            template_state, sphere_pos[ids == idx]
        )

        # merge with the prior duplicated states
        if state is None:
            state = duplicated_state
        else:
            state = State.merge(state, duplicated_state)

    # randomize orientations
    if use_random_orientations:
        key = jax.random.PRNGKey(seed)
        state = randomize_orientations(state, key)
    assert state is not None
    return state, box_size


def generate_ga_deformable_state(
    particle_radii: jnp.ndarray,
    vertex_counts: jnp.ndarray,
    phi: float,
    dim: int,
    asperity_radius: float,
    *,
    seed: int | None = None,
    use_uniform_mesh: bool = False,
    mass: float = 1.0,
    aspect_ratio: float | Sequence[float] | None = None,
    mesh_type: str = "ico",
    # Energy coefficients: scalar or per-body arrays of shape (num_bodies,)
    em: float | jnp.ndarray | None = None,
    ec: float | jnp.ndarray | None = None,
    eb: float | jnp.ndarray | None = None,
    el: float | jnp.ndarray | None = None,
    gamma: float | jnp.ndarray | None = None,
    tau_s: float | jnp.ndarray | None = None,
    random_orientations: bool = True,
    plasticity_type: Literal["edge", "perimeter", "bending"] | str | None = None,
) -> tuple[
    State,
    DeformableParticleModel
    | PlasticBendingDeformableParticleModel
    | PlasticDeformableParticleModel
    | PlasticPerimeterDeformableParticleModel,
    jnp.ndarray,
]:
    """Build a `jaxdem.State` and matching `DeformableParticleModel` containing a system of
    Geometric Asperity model particles as deformable particles in either 2D or 3D.

    Nodes are asperity centers (plus optional core). Topology is auto-generated to support any
    subset of {em, ec, eb, el, gamma}.

    Plasticity is opt-in via ``plasticity_type``:
    - ``None`` or ``"none"``: no plasticity (default)
    - ``"edge"``: relax edge rest lengths
    - ``"perimeter"``: relax body perimeter rest lengths
    - ``"bending"``: relax rest bending angles
    """
    if particle_radii.size != vertex_counts.size:
        raise ValueError(
            f"particle_radii and vertex_counts must be the same size! sizes do not match: {particle_radii.size} and {vertex_counts.size}"
        )

    if aspect_ratio is None:
        aspect_ratio = 1.0 if dim == 2 else [1.0, 1.0, 1.0]

    import numpy as np

    n_bodies = int(particle_radii.size)
    valid_plasticity_types = {"edge", "perimeter", "bending", "none", None}
    if plasticity_type not in valid_plasticity_types:
        raise ValueError(
            "plasticity_type must be one of None, 'none', 'edge', 'perimeter', or 'bending'; "
            f"got {plasticity_type!r}"
        )
    if plasticity_type == "none":
        plasticity_type = None

    # create initial positions for body centers
    if seed is None:
        seed = int(np.random.randint(0, int(1e9)))
    sphere_pos, box_size = random_sphere_configuration(
        np.asarray(particle_radii, dtype=float).tolist(), phi, dim, int(seed)
    )
    sphere_pos = jnp.asarray(sphere_pos, dtype=float)

    # Per-body parameter arrays
    em_b = _ensure_per_body_params(em, n_bodies, "em")
    ec_b = _ensure_per_body_params(ec, n_bodies, "ec")
    eb_b = _ensure_per_body_params(eb, n_bodies, "eb")
    el_b = _ensure_per_body_params(el, n_bodies, "el")
    gamma_b = _ensure_per_body_params(gamma, n_bodies, "gamma")
    tau_s_b = _ensure_per_body_params(tau_s, n_bodies, "tau_s")

    # Group by unique (radius, nv) for template reuse
    rad_nv = jnp.column_stack((particle_radii, vertex_counts))
    unique_rad_nv, ids = jnp.unique(rad_nv, axis=0, return_inverse=True)

    # Accumulators for global State
    pos_all = []
    rad_all = []
    mass_all = []
    volume_all = []
    deformable_id_all = []

    # Accumulators for global Container topology
    elements_all = []
    elements_id_all = []
    edges_all = []
    edges_id_all = []
    adjacency_all = []
    adjacency_id_all = []
    initial_bending_all = []

    # Track offsets
    node_offset = 0
    elem_offset = 0

    # Precompute templates per unique type. When ``random_orientations`` is
    # set, the template builders already draw a (seeded) random orientation;
    # each body instantiated from a template is then rotated again below so
    # bodies sharing a template do not share an orientation.
    templates: dict[
        int,
        tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            DeformableParticleModel,
        ],
    ] = {}
    # Deterministic per-template seeds derived from the master seed: the
    # template builders would otherwise draw their random orientation from
    # the *global* NumPy RNG, making seed=... non-reproducible.
    template_seeds = np.random.SeedSequence(int(seed)).generate_state(
        int(unique_rad_nv.shape[0])
    )
    for type_idx, (rad, nv) in enumerate(unique_rad_nv):
        rad_f = float(rad)
        nv_i = int(nv)
        # Build template with all topology possibly needed (coefficients set to 1.0 if requested)
        if dim == 2:
            if not isinstance(aspect_ratio, (int, float, np.floating)):
                raise TypeError(
                    f"For dim=2, expected aspect_ratio to be a float; got {type(aspect_ratio)}"
                )
            t_state, t_container = make_single_deformable_ga_particle_2d(
                asperity_radius=float(asperity_radius),
                particle_radius=rad_f,
                num_vertices=nv_i,
                aspect_ratio=float(aspect_ratio),
                use_uniform_mesh=use_uniform_mesh,
                particle_center=(0.0, 0.0),
                mass=mass,
                em=1.0 if em_b is not None else None,
                ec=1.0 if ec_b is not None else None,
                eb=1.0 if eb_b is not None else None,
                el=1.0 if el_b is not None else None,
                gamma=1.0 if gamma_b is not None else None,
                random_orientation=random_orientations,
                seed=int(template_seeds[type_idx]),
            )
        elif dim == 3:
            aspect_ratio_3d = jnp.asarray(aspect_ratio, dtype=float)
            if aspect_ratio_3d.shape != (3,):
                raise TypeError(
                    f"For dim=3, expected aspect_ratio to be a length-3 sequence; got shape {aspect_ratio_3d.shape}"
                )
            t_state, t_container = make_single_deformable_ga_particle_3d(
                asperity_radius=float(asperity_radius),
                particle_radius=rad_f,
                target_num_vertices=nv_i,
                aspect_ratio=tuple(float(x) for x in np.asarray(aspect_ratio_3d)),
                use_uniform_mesh=use_uniform_mesh,
                mesh_type=mesh_type,
                particle_center=(0.0, 0.0, 0.0),
                mass=mass,
                em=1.0 if em_b is not None else None,
                ec=1.0 if ec_b is not None else None,
                eb=1.0 if eb_b is not None else None,
                el=1.0 if el_b is not None else None,
                gamma=1.0 if gamma_b is not None else None,
                random_orientation=random_orientations,
                seed=int(template_seeds[type_idx]),
            )
        else:
            raise ValueError(f"dim: {dim} not supported")

        templates[type_idx] = (
            t_state.pos,
            t_state.rad,
            t_state.mass,
            t_state.volume,
            t_container,
        )

    # Instantiate each body from its template
    key = jax.random.PRNGKey(int(seed))
    body_keys = jax.random.split(key, n_bodies) if random_orientations else None
    for body_idx in range(n_bodies):
        type_idx = int(ids[body_idx])
        t_pos, t_rad, t_mass, t_volume, t_container = templates[type_idx]

        n_nodes = int(t_pos.shape[0])
        if random_orientations:
            assert body_keys is not None
            pos_local = _randomize_orientation(t_pos, key=body_keys[body_idx])
        else:
            pos_local = t_pos
        pos_i = pos_local + sphere_pos[body_idx]

        pos_all.append(pos_i)
        rad_all.append(t_rad)
        mass_all.append(t_mass)
        volume_all.append(t_volume)
        deformable_id_all.append(jnp.ones((n_nodes,), dtype=int) * body_idx)

        # Elements / IDs (required for em/ec/gamma/eb)
        if (
            (em_b is not None)
            or (ec_b is not None)
            or (gamma_b is not None)
            or (eb_b is not None)
        ):
            assert t_container.elements is not None
            assert t_container.elements_id is not None
            elems = t_container.elements + node_offset
            elements_all.append(elems)
            elements_id_all.append(jnp.ones((elems.shape[0],), dtype=int) * body_idx)

        # Edges / IDs (required for el)
        if el_b is not None:
            assert t_container.edges is not None
            e = t_container.edges + node_offset
            edges_all.append(e)
            edges_id_all.append(jnp.ones((e.shape[0],), dtype=int) * body_idx)

        # Adjacency / IDs / rest bending (required for eb)
        if eb_b is not None:
            assert t_container.element_adjacency is not None
            assert t_container.initial_bendings is not None
            adj = t_container.element_adjacency + elem_offset
            adjacency_all.append(adj)
            adjacency_id_all.append(jnp.ones((adj.shape[0],), dtype=int) * body_idx)
            initial_bending_all.append(t_container.initial_bendings)

        # Update offsets
        node_offset += n_nodes
        if (
            (em_b is not None)
            or (ec_b is not None)
            or (gamma_b is not None)
            or (eb_b is not None)
        ):
            elem_offset += (
                int(t_container.elements.shape[0])
                if t_container.elements is not None
                else 0
            )

    # Concatenate State arrays
    pos = jnp.concatenate(pos_all, axis=0)
    rad = jnp.concatenate(rad_all, axis=0)
    mass_arr = jnp.concatenate(mass_all, axis=0)
    volume = jnp.concatenate(volume_all, axis=0)

    # Build the intra-body bond *adjacency* (State.create expects per-node
    # lists of connected unique IDs, not per-node body labels): every node is
    # bonded to every other node of its body, so the bond graph's connected
    # components are the bodies and intra-body contacts are disabled.
    bond_adjacency: list[list[int]] = []
    body_offset = 0
    for body_ids in deformable_id_all:
        n_nodes_body = int(body_ids.shape[0])
        body_nodes = list(range(body_offset, body_offset + n_nodes_body))
        for i in body_nodes:
            bond_adjacency.append([j for j in body_nodes if j != i])
        body_offset += n_nodes_body

    state = State.create(
        pos=pos,
        rad=rad,
        mass=mass_arr,
        volume=volume,
        bond_id=bond_adjacency,
    )

    # Concatenate container arrays
    elements = jnp.concatenate(elements_all, axis=0) if elements_all else None
    elements_id = jnp.concatenate(elements_id_all, axis=0) if elements_id_all else None
    edges = jnp.concatenate(edges_all, axis=0) if edges_all else None
    edges_id = jnp.concatenate(edges_id_all, axis=0) if edges_id_all else None
    element_adjacency = (
        jnp.concatenate(adjacency_all, axis=0) if adjacency_all else None
    )
    adjacency_id = (
        jnp.concatenate(adjacency_id_all, axis=0) if adjacency_id_all else None
    )
    initial_bending = (
        jnp.concatenate(initial_bending_all, axis=0) if initial_bending_all else None
    )

    # Expand per-body coefficients to per-element / per-edge / per-adjacency.
    # ec is already per-body (Create expects that); the rest must be per-topology.
    em_per_elem = (
        em_b[elements_id] if (em_b is not None and elements_id is not None) else em_b
    )
    gamma_per_elem = (
        gamma_b[elements_id]
        if (gamma_b is not None and elements_id is not None)
        else gamma_b
    )
    eb_per_adj = (
        eb_b[adjacency_id] if (eb_b is not None and adjacency_id is not None) else eb_b
    )
    el_per_edge = (
        el_b[edges_id] if (el_b is not None and edges_id is not None) else el_b
    )

    container = DeformableParticleModel.Create(
        vertices=state.pos,
        elements=elements,
        elements_id=elements_id,
        edges=edges,
        element_adjacency=element_adjacency,
        initial_bendings=initial_bending,
        em=em_per_elem,
        ec=ec_b,
        eb=eb_per_adj,
        el=el_per_edge,
        gamma=gamma_per_elem,
    )

    if plasticity_type is not None:
        if tau_s_b is None:
            raise ValueError(
                f"plasticity_type={plasticity_type!r} requires tau_s to be provided"
            )
        plastic_dp_kwargs: dict[str, Any] = dict(
            vertices=state.pos,
            elements=container.elements,
            edges=container.edges,
            element_adjacency=container.element_adjacency,
            element_adjacency_edges=container.element_adjacency_edges,
            elements_id=container.elements_id,
            initial_body_contents=container.initial_body_contents,
            initial_element_measures=container.initial_element_measures,
            initial_edge_lengths=container.initial_edge_lengths,
            initial_bendings=container.initial_bendings,
            w_b=container.w_b,
            em=container.em,
            ec=container.ec,
            eb=container.eb,
            el=container.el,
            gamma=container.gamma,
        )
        if plasticity_type == "perimeter":
            if container.edges is None or container.el is None:
                raise ValueError(
                    "perimeter plasticity requires edge elasticity el to be provided"
                )
            plastic_dp_kwargs["tau_s"] = tau_s_b
            plastic_dp_kwargs["edges_id"] = edges_id
            container = PlasticPerimeterDeformableParticleModel.Create(
                **plastic_dp_kwargs
            )
        elif plasticity_type == "edge":
            if container.edges is None or container.el is None or edges_id is None:
                raise ValueError(
                    "edge plasticity requires edge elasticity el to be provided"
                )
            plastic_dp_kwargs["tau_s"] = tau_s_b[edges_id]
            container = PlasticDeformableParticleModel.Create(**plastic_dp_kwargs)
        else:
            if (
                container.element_adjacency is None
                or container.initial_bendings is None
                or container.eb is None
                or adjacency_id is None
            ):
                raise ValueError(
                    "bending plasticity requires bending elasticity eb to be provided"
                )
            plastic_dp_kwargs["tau_s"] = tau_s_b[adjacency_id]
            container = PlasticBendingDeformableParticleModel.Create(
                **plastic_dp_kwargs
            )
    elif tau_s is not None:
        raise ValueError(
            "tau_s was provided but plasticity_type is None; set plasticity_type to "
            "'edge', 'perimeter', or 'bending' to enable plasticity"
        )

    return state, container, box_size
