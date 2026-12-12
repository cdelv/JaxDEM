# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""One hundred soft shells in a box. A lid moves down on them and holds them.

Each shell is a deformable particle: a closed triangle mesh with an energy for
its area, its volume, its edge lengths and its bending. The lid is a sheet of
fixed spheres with a prescribed velocity.
"""

import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import FLOOR, PALETTE, SLATE, Scene, load, one_shot, record, rgb, save, steady
from jaxdem.utils.particle_creation import create_dp_container, create_ga_state

SIDE, LAYERS, NODES = 5, 4, 162
R, NODE_R, DT = 1.0, 0.2, 2.5e-4
SETTLE, PRESS, HOLD, STROKE = 3.0, 1.5, 1.5, 5.4
PITCH = 2 * R + 0.15
BOX = SIDE * PITCH + 0.3

bodies = SIDE * SIDE * LAYERS
state = create_ga_state(
    N=bodies, nv=NODES, dim=3, particle_radius=R, asperity_radius=NODE_R, particle_type="dp",
    core_type="hollow", mesh_type="icosphere", particle_mass=1.0, n_samples=200_000, seed=0,
)
rng = np.random.default_rng(0)
sites = np.array([(i, j, k) for k in range(LAYERS) for j in range(SIDE) for i in range(SIDE)], float)
centers = (sites + 0.5) * PITCH + [0.15, 0.15, 0.2] + rng.uniform(-0.05, 0.05, sites.shape)
state = replace(state, pos_c=state.pos_c + jnp.asarray(np.repeat(centers, NODES, axis=0), state.pos_c.dtype))
shells = create_dp_container(state, em=25.0, ec=120.0, eb=0.5, el=80.0)
triangles = np.asarray(shells.elements)
n = state.N

lid_z = LAYERS * PITCH + 1.2
grid = np.arange(0.3, BOX, 0.42)
lid = np.array([(x, y, lid_z) for x in grid for y in grid])
state = jdem.State.merge(
    state,
    jdem.State.create(
        pos=jnp.asarray(lid, jnp.float32), rad=jnp.full(len(lid), 0.3), mass=jnp.ones(len(lid)), fixed=jnp.ones(len(lid), bool)
    ),
)
state = replace(state, only_spheres=True)  # no clumps and no facets: JaxDEM skips the rigid-body work
is_lid = jnp.arange(state.N) >= n


def drive_lid(state, system):
    """Give the lid its velocity. Fixed spheres keep the velocity that you set."""
    t = system.time - SETTLE
    w = jnp.pi / PRESS
    vz = jnp.where((t > 0) & (t < PRESS), -0.5 * STROKE * w * jnp.sin(w * t), 0.0)  # down, then no motion
    return replace(state, vel=jnp.where(is_lid[:, None], jnp.array([0.0, 0.0, 1.0]) * vz, state.vel)), system


def drag(pos, state, system):
    return -1.5 * state.mass[:, None] * state.vel * ~state.fixed[:, None], jnp.zeros_like(state.torque)


mat = jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=2000.0, poisson=0.3, density=1.0)])
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model_type="spring",
    bonded_force_model=shells,
    rotation_integrator_type=None,
    domain_type="reflect",
    domain_kw={"box_size": jnp.array([BOX, BOX, lid_z + 3.0]), "restitution_coefficient": 0.5},
    collider_type="neighbor_list",
    collider_kw={"cutoff": 0.6, "skin": 0.1, "max_neighbors": 3, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -10.0]), "force_functions": (drag,)},
    user_pre_step_actions=drive_lid,
)
state, system = jdem.System.initialize(state, system)
print(f"{bodies} shells x {NODES} nodes = {n:,} nodes, {len(triangles):,} triangles", flush=True)

# Settle, then record the press and the hold. The first frame is the settled bed.
stride = round((PRESS + HOLD) / DT / 80)
strides = [0] + [stride] * 80
t0 = time.time()
state, system = jdem.System.step_dynamic(state, system, n=round(SETTLE / DT))
state, system, times = record("shells", state, system, strides)
system.check_overflow()
steps, wall = round(SETTLE / DT) + 80 * stride, time.time() - t0
print(f"{steps:,} steps in {wall:.0f} s (with compilation), {steady(state.N, strides, times):.0f} million particle-steps/s after compilation", flush=True)
pos = load("shells")
nodes, height = pos[:, :n], pos[:, n, 2]


def surface(p):
    """Move each node out by the node radius, so that the mesh is the contact surface."""
    q = p.reshape(bodies, NODES, 3)
    out = q - q.mean(1, keepdims=True)
    return (q + NODE_R * out / np.linalg.norm(out, axis=-1, keepdims=True)).reshape(-1, 3)


colors = np.repeat(PALETTE[[2, 0, 4, 3, 1]][np.random.default_rng(5).integers(0, 5, bodies)], NODES, axis=0)
scene = Scene((520, 520), ao_radius=0.6)
move = scene.mesh(surface(nodes[0]), triangles, colors, smooth=True)
slab = np.array([[x, y, z] for z in (0, 0.35) for x, y in ((0, 0), (BOX, 0), (BOX, BOX), (0, BOX))], float)
slab_faces = np.array(
    [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 5, 1], [0, 4, 5], [1, 6, 2], [1, 5, 6], [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4]]
)
press = scene.mesh(slab + [0, 0, height[0] - 0.3], slab_faces, rgb(SLATE))
scene.mesh(slab[:4] - [0, 0, 0.02], slab_faces[:2], rgb(FLOOR), flat=True)
center = BOX / 2
scene.camera((center + 2.31 * BOX, center - 4.2 * BOX, 4.75 + 1.15 * BOX), (center, center, 4.465), angle=16.5)
frames = []
for p, z in zip(nodes, height):
    move(surface(p))
    press(slab + [0, 0, z - 0.3])
    frames.append(scene.frame())
save("shells", *one_shot(frames, hold_start=600, hold_end=2000), max_mb=1.6)
