# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A sheet of office paper is crumpled into a ball, and the ball keeps its creases.

The sheet is the mesh of the cloth scene with the numbers of paper: 80 g/m2,
0.1 mm thick, a Young's modulus of 3 GPa, a Poisson ratio of 0.3, 21 cm wide,
and a friction of 0.5 of paper on paper. ``common.shell`` turns these numbers
into the edge, area and hinge stiffness of the mesh. The quantity that
controls how a sheet crumples is the Foppl-von Karman number (stretch
stiffness x width^2 / bending stiffness). It is 5e7 here, as for the real sheet.

A pull toward the center of the sheet grows, holds, and then stops. The hinges
are plastic: the rest angle of each hinge creeps to its current angle while the
pull is on, and stays there after the release. Each node is a sphere, so the
sheet collides with itself.

Where the model is not the real sheet:

- The node spheres make the sheet 0.8 mm thick in contact, 8 times the paper.
- Paper is stiffer along the machine direction. The mesh is isotropic.
- The hinges creep at all angles (one relaxation time). Paper keeps a crease
  only where the curvature is above a yield value.
- The pull takes milliseconds, not the second of a hand. That is still 35 times
  slower than sound across the sheet, and drag removes the kinetic energy.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import FRAMES, Scene, load, one_shot, rgb, rollout, save, sheet, shell, steady
from jaxdem.bonded_forces import PlasticBendingDeformableParticleModel

SIDE, THICK, YOUNG, POISSON, WEIGHT, MU = 0.21, 1e-4, 3e9, 0.3, 0.08, 0.5  # the paper, in SI units
NX = 256  # nodes across the sheet
CURL = 100.0  # radius of the curl of the sheet at the start, in lattice spacings
R, DT = 0.5, 5e-4
EL = 5e4  # the edge spring in simulation units: the lattice spacing, the node mass, and this value
PULL, DRAG = 0.02, 0.5  # the largest pull for each unit of distance, and the drag rate
RAMP, HOLD, FREE, TAU = 40.0, 15.0, 25.0, 10.0  # times of the pull, the release and the creep

spacing = SIDE / NX
el, em, eb = shell(YOUNG * THICK, POISSON, YOUNG * THICK**3 / (12 * (1 - POISSON**2)))
stiffness = el / EL  # one stiffness unit of the simulation, in N/m
EM, EB = em / stiffness, eb / (stiffness * spacing**2)
newton = stiffness * spacing
second = np.sqrt(WEIGHT * np.sqrt(3) / 2 * spacing**2 / stiffness)

ny = round(NX / (np.sqrt(3) / 2))
xy, triangles, edges, hinges, neighbors = sheet(NX, ny)
n = len(xy)
flat = np.column_stack([xy - xy.mean(0), np.zeros(n)])
# The sheet starts curled, as a sheet does in a hand. A flat start gives a flat wad, not a ball.
# Shallow waves decide which way each part buckles.
rng = np.random.default_rng(0)
waves = sum(
    np.sin(flat[:, :2] @ rng.normal(0, 0.035, 2) + rng.uniform(0, 2 * np.pi)) for _ in range(6)
)
turn = flat[:, 0] / CURL
start = np.column_stack([CURL * np.sin(turn), flat[:, 1], CURL * (1 - np.cos(turn)) + waves])
half = np.linalg.norm(start, axis=1).max() + 12.0

paper = PlasticBendingDeformableParticleModel.Create(
    vertices=flat, elements=triangles, edges=edges, element_adjacency=hinges, el=EL, em=EM, eb=EB, tau_s=TAU
)
state = jdem.State.create(
    pos=jnp.asarray(start, jnp.float32), rad=jnp.full(n, R), mass=jnp.ones(n), bond_id=neighbors, only_spheres=True
)


def hand(pos, state, system):
    """A pull toward the center of the sheet: it grows, holds, and stops. Drag all the time."""
    pull = PULL * jnp.where(system.time < RAMP + HOLD, jnp.minimum(system.time / RAMP, 1.0), 0.0)
    force = -pull * (pos - pos.mean(0)) - DRAG * state.vel
    return force * state.mass[:, None], jnp.zeros_like(state.torque)


mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=2e4, poisson=0.3, density=1.0, mu=MU, e=0.2, mu_r=0.0)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model_type="cundallstrack",
    bonded_force_model=paper,
    domain_type="reflect",
    domain_kw={"box_size": jnp.full(3, 2 * half), "anchor": jnp.full(3, -half)},
    collider_type="neighbor_list",
    collider_kw={"cutoff": 2 * R, "skin": 0.25, "max_neighbors": 1, "secondary_collider_type": "cell_list"},
    force_manager_kw={"force_functions": (hand,)},
)
state, system = jdem.System.initialize(state, system)
print(f"{NX} x {ny} = {n:,} nodes, {len(triangles):,} triangles, {len(hinges):,} hinges", flush=True)


def strides(*parts):
    """Frame strides for (seconds, frames) parts."""
    return np.concatenate([np.full(f, round(t / DT / f)) for t, f in parts])


squeeze, release = strides((0, 1), (RAMP, 60), (HOLD, 12)), strides((FREE, 40))
with jdem.VTKWriter(directory=FRAMES / "crumple", writers=["spheres"], clean=True) as writer:
    state, system, first = rollout(writer, state, system, squeeze)
    # The creases are now the rest shape. Stop the creep, then let the ball go.
    model = system.bonded_force_model
    system = replace(system, bonded_force_model=replace(model, tau_s=jnp.full_like(model.tau_s, jnp.inf)))
    state, system, last = rollout(writer, state, system, release)
system.check_overflow()
steps = int(squeeze.sum() + release.sum())
pos = load("crumple")
size = np.linalg.norm(pos - pos.mean(1, keepdims=True), axis=-1).max(1)
held = len(squeeze) - 1
print(
    f"{steps:,} steps in {first[-1] + last[-1]:.0f} s (with compilation), {steady(state.N, squeeze, first):.0f} million particle-steps/s after compilation; el = {EL:g}, em = {EM:.0f}, eb = {EB:.1f}; "
    f"pull {(RAMP + HOLD) * second * 1e3:.1f} ms; "
    f"radius {size[0] * spacing * 100:.1f} cm at the start, {size[held] * spacing * 100:.1f} cm in the hand, "
    f"{size[-1] * spacing * 100:.1f} cm at the end; "
    f"largest pull {PULL * np.linalg.norm(pos[held] - pos[held].mean(0), axis=1).sum() * newton:.0f} N in total",
    flush=True,
)

# Graph paper on one side, plain color on the other side.
i, j = np.arange(n) % NX, np.arange(n) // NX
line = ((i % 16 == 0) | (j % 18 == 0))[:, None]
ink = np.where(line, 0.6 * rgb("#f1faee") + 0.4 * rgb("#2a9d8f"), rgb("#f1faee")).astype(np.uint8)
scene = Scene((640, 640), ao_radius=2.0)
scene.renderer.SetSSAOBias(0.3)  # the flat faces of the ball get stripes with the default bias
move = scene.mesh(pos[0], triangles[:, ::-1], ink, smooth=True, back=rgb("#e9c46a"))  # the grid side is up
# The camera does not move while the sheet shrinks, so the sheet gets smaller on the screen.
eye = np.array([0.5, -0.75, 0.43])
scene.camera(6.6 * 150.0 * eye, np.zeros(3), angle=20)
frames = []
for p in pos:
    move(p - p.mean(0))
    frames.append(scene.frame())
frames += [frames[-1]] * 10
# Then a cut to a close view that goes around the ball one time.
reach = size[-1]
for turn in np.linspace(0, 2 * np.pi, 72, endpoint=False):
    c, t = np.cos(turn), np.sin(turn)
    scene.camera(7.0 * reach * (eye @ np.array([[c, t, 0], [-t, c, 0], [0, 0, 1]])), np.zeros(3), angle=20)
    frames.append(scene.frame())
save("crumple", *one_shot(frames, hold_start=500, hold_end=300), max_mb=3.0)
