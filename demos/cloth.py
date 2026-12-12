# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A silk cloth falls on a ball.

The cloth is one open triangle mesh on the deformable particle model: edge
springs carry the stretch, hinges carry the bending. Each node is a sphere, so
the cloth collides with the ball and with itself. The ball is one rigid clump
of spheres of the same size as the cloth nodes.

The numbers are typical values of a light silk, 1.2 m wide, on a ball of
48 cm: 80 g/m2, a bending rigidity of 1.5e-6 N m, a shear rigidity of 17 N/m
(0.3 gf/cm/degree) and a friction of 0.3. ``common.shell`` turns them into
the stiffness of the mesh. With gravity, the weight and the bending rigidity
give the bending length of the fabric test, 1.2 cm. That is 2.6 lattice
spacings, and it sets the size of the folds. Cotton sheeting (150 g/m2,
1e-5 N m, 56 N/m) has a bending length of 1.9 cm and makes four large folds.

Where the model is not the real cloth:

- A weave shears more than 100 times more easily than it stretches. The mesh
  is isotropic, so the edge springs get the shear rigidity. The cloth then
  stretches about 1 % under its weight, where a weave stretches 0.02 %.
- The node spheres make the cloth 4.7 mm thick in contact.
- The air is a drag in proportion to the speed. The cloth falls at 1.1 m/s.
"""

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import STEEL, Scene, load, one_shot, record, rgb, save, sheet, shell, steady
from jaxdem.bonded_forces.deformable_particle import DeformableParticleModel

SIDE, WEIGHT, BEND, SHEAR, MU = 1.2, 0.08, 1.5e-6, 17.0, 0.3  # the cloth, in SI units
NX = 256  # nodes across the cloth
BALL = 51.0  # ball radius, in node spacings
R, G, DT = 0.5, 10.0, 5e-4
ROW = np.sqrt(3) / 2

# Simulation units: the lattice spacing, the node mass, and the time that makes gravity equal to G.
spacing = SIDE / NX
second = np.sqrt(G * spacing / 9.81)
stiffness = WEIGHT * ROW * spacing**2 / second**2  # one stiffness unit, in N/m
# Springs alone give a Poisson ratio of 1/3, where the stretch modulus is 8/3 of the shear modulus.
el, _, eb = shell(8 * SHEAR / 3, 1 / 3, BEND)
EL, EB = el / stiffness, eb / (stiffness * spacing**2)

ny = round(NX / ROW)
xy, triangles, edges, hinges, neighbors = sheet(NX, ny)
n = len(xy)
start = np.column_stack([xy - xy.mean(0), np.full(n, 2 * BALL + 10.5)])
cloth = DeformableParticleModel.Create(
    vertices=start, elements=triangles, edges=edges, element_adjacency=hinges, el=EL, eb=EB
)
# bond_id lists the neighbors of each node. Bonded nodes do not collide with each other.
state = jdem.State.create(
    pos=jnp.asarray(start, jnp.float32), rad=jnp.full(n, R), mass=jnp.ones(n), bond_id=neighbors
)

# The ball: spheres on a Fibonacci spiral, all in one fixed clump.
n_ball = int(4 * np.pi * BALL**2 / (0.85**2 * ROW))
k = np.arange(n_ball) + 0.5
z, turn = 1 - 2 * k / n_ball, np.pi * (1 + 5**0.5) * k
ball = BALL * np.column_stack([np.sqrt(1 - z**2) * np.cos(turn), np.sqrt(1 - z**2) * np.sin(turn), z + 1])
state = jdem.State.add_clump(
    state, jnp.asarray(ball, jnp.float32), rad=jnp.full(n_ball, R), fixed=jnp.ones(n_ball, bool)
)


def air_drag(pos, state, system):
    return -0.6 * state.mass[:, None] * state.vel * ~state.fixed[:, None], jnp.zeros_like(state.torque)


mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=2e4, poisson=0.3, density=1.0, mu=MU, e=0.2, mu_r=0.0)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
half = 0.75 * NX + 20
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model_type="cundallstrack",
    bonded_force_model=cloth,
    domain_type="reflect",
    domain_kw={
        "box_size": jnp.array([2 * half, 2 * half, 2 * BALL + 30]),
        "anchor": jnp.array([-half, -half, 0.0]),
        "restitution_coefficient": 0.1,
    },
    collider_type="neighbor_list",
    collider_kw={"cutoff": 2 * R, "skin": 0.25, "max_neighbors": 2, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": (air_drag,)},
)
state, system = jdem.System.initialize(state, system)
print(
    f"cloth: {NX} x {ny} = {n:,} nodes, {len(triangles):,} triangles, {len(hinges):,} hinges; "
    f"ball: {n_ball:,} spheres",
    flush=True,
)

strides = jnp.asarray([0] + [200] * 120 + [400] * 15)
state, system, times = record("cloth", state, system, strides)
system.check_overflow()
steps = int(strides.sum())
print(
    f"{steps:,} steps in {times[-1]:.0f} s (with compilation), {steady(state.N, strides, times):.0f} million particle-steps/s after compilation; el = {EL:.3g}, eb = {EB:.0f}; "
    f"{steps * DT * second:.2f} s of fall; bending length {(BEND / (WEIGHT * 9.81)) ** (1 / 3) / spacing:.1f} spacings",
    flush=True,
)
pos = load("cloth")[:, :n]

# Gingham: two sets of stripes in the rest frame of the cloth.
level = (np.floor(xy[:, 0] / 12) % 2 + np.floor(xy[:, 1] / 12) % 2).astype(int)
cream, red = rgb("#f1faee").astype(float), rgb("#e76f51").astype(float)
gingham = np.stack([cream, (cream + red) / 2, red]).astype(np.uint8)[level]

scene = Scene((1280, 600), ao_radius=0.08 * BALL)
scene.floor(0.0)
scene.spheres(ball, np.full(n_ball, R), rgb(STEEL))
move = scene.mesh(pos[0], triangles, gingham, smooth=True)
target = np.array([0.0, 0.0, 0.78 * BALL])
azimuth, elevation = np.deg2rad(40), np.deg2rad(20)
eye = 9.5 * BALL * np.array(
    [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)]
)
scene.camera(target + eye, target, angle=26)
frames = []
for p in pos:
    move(p)
    frames.append(scene.frame())
save("cloth", *one_shot(frames, hold_start=600, hold_end=2000), max_mb=4.5, corner=10)
