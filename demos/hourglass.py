# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Sand runs through an hourglass, and then the hourglass turns over.

The glass is a triangle mesh: one fixed body. A prescribed angular velocity
turns it over, so the animation is a loop of one flow and one turn. Grains
touch each other through Cundall-Strack friction and touch the mesh through a
sphere-facet contact.
"""

import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import FRAMES, Scene, hcp, load, rgb, rollout, save, steady, steady_loop

NECK, BULB, H = 5.0, 26.0, 62.0  # neck radius, bulb radius, half height
EDGE, M = 1.9, 64  # triangle size along the profile, triangles around the axis
G, DT = 10.0, 1e-3
TURN, FLOW = 14_000, 81_600  # steps for half a turn, steps for one flow
FLOW_FRAMES, TURN_FRAMES, FADE = 120, 40, 8


def profile(z):
    """Radius of the glass at height z: a flare from the neck, then a dome."""
    s = (np.sqrt(z**2 + 9.0) - 3.0) / (np.sqrt(H**2 + 9.0) - 3.0)
    flare = NECK + (BULB - NECK) * np.sin(np.pi * np.minimum(s, 0.62) / 1.24)
    dome = BULB * np.sqrt(np.clip(1 - ((s - 0.62) / 0.38) ** 2, 0, 1))
    return np.where(s < 0.62, flare, dome)


# The glass: rings at equal distance along the profile, and one vertex at each pole.
z = np.linspace(-H, H, 20001)
arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(z), np.diff(profile(z))))])
z = np.interp(np.linspace(0, arc[-1], int(arc[-1] / EDGE) + 1), arc, z)[1:-1]
angle = np.linspace(0, 2 * np.pi, M, endpoint=False)
rings = [
    np.column_stack([r * np.cos(angle + k * np.pi / M), r * np.sin(angle + k * np.pi / M), np.full(M, h)])
    for k, (h, r) in enumerate(zip(z, profile(z)))
]
vertices = np.concatenate([[[0, 0, -H]], *rings, [[0, 0, H]]])
i, top = np.arange(M), len(vertices) - 1
faces = [np.stack([np.zeros(M, int), 1 + (i + 1) % M, 1 + i], 1), np.stack([np.full(M, top), top - M + i, top - M + (i + 1) % M], 1)]
for k in range(len(z) - 1):
    p, q = 1 + k * M + i, 1 + k * M + (i + 1) % M
    faces += [np.stack([p, q, p + M], 1), np.stack([q, q + M, p + M], 1)]
faces = np.concatenate(faces)

# The sand starts in the lower bulb. The first turn, which the animation does not show, lifts it.
rng = np.random.default_rng(0)
sites = 1.08 * hcp(int(2 * BULB / 1.08) + 2, int(2 * BULB / 0.93) + 2, int(H / 0.88))
sites -= [*sites[:, :2].mean(0), H - 1.0]
pos = sites[(np.hypot(sites[:, 0], sites[:, 1]) < profile(sites[:, 2]) - 0.9) & (sites[:, 2] < -0.48 * H)]
n = len(pos)
rad = rng.uniform(0.42, 0.54, n)

mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=1.5e4, poisson=0.3, density=1.0, mu=0.5, e=0.3, mu_r=0.1)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
state = jdem.State.create(pos=jnp.asarray(pos, jnp.float32), rad=jnp.asarray(rad, jnp.float32), mat_table=mat)
state = jdem.State.add_mesh(
    state, vertices, faces, thickness=0.2, mass=1e3, rigid=True, filled=False, fixed=True, species_id=1
)
contact = jdem.ForceRouter.from_dict(
    S=2,
    mapping={
        (0, 0): jdem.ForceModel.create("cundallstrack"),
        (0, 1): jdem.ForceModel.create("sphere_facet_spring"),
    },
)
pad = H + 4.0
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model=contact,
    domain_type="reflect",
    domain_kw={"box_size": jnp.full(3, 2 * pad), "anchor": jnp.full(3, -pad), "restitution_coefficient": 0.5},
    collider_type="neighbor_list",
    collider_kw={"cutoff": 1.08, "skin": 0.4, "max_neighbors": 10, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G])},
)
state, system = jdem.System.initialize(state, system)
print(f"{n:,} grains, {len(faces):,} triangles", flush=True)
glass = jnp.arange(state.N) >= n


def spin(state, rate):
    """Set the angular velocity of the glass, about the y axis."""
    return replace(state, ang_vel=jnp.where(glass[:, None], jnp.array([0.0, rate, 0.0]), state.ang_vel))


half_turn = np.pi / (TURN * DT)
t0 = time.time()
state, system = jdem.System.step_dynamic(state, system, n=3_000)
state, system = jdem.System.step_dynamic(spin(state, half_turn), system, n=TURN)
flow = [FLOW // FLOW_FRAMES] * FLOW_FRAMES
with jdem.VTKWriter(directory=FRAMES / "hourglass", writers=["spheres", "facet_spheres"], clean=True) as writer:
    state, system, times = rollout(writer, spin(state, 0.0), system, flow)
    state, system, _ = rollout(writer, spin(state, half_turn), system, [TURN // TURN_FRAMES] * TURN_FRAMES)
    state, system, _ = rollout(writer, spin(state, 0.0), system, flow[:FADE])
    wall = time.time() - t0
system.check_overflow()
grains, mesh = load("hourglass"), load("hourglass", "facet_spheres")
steps = 3_000 + 2 * TURN + sum(flow) + sum(flow[:FADE])
above = (grains[:FLOW_FRAMES, :, 2] > 0).sum(1)
print(
    f"{steps:,} steps in {wall:.0f} s (with compilation), {steady(state.N, flow, times):.0f} million particle-steps/s after compilation; "
    f"the upper bulb is empty at frame {int(np.argmax(above == 0))} of {FLOW_FRAMES}",
    flush=True,
)

# The state holds three vertices for each triangle. Go back to the shared vertices for smooth shading.
shared = np.empty((len(mesh), len(vertices), 3), np.float32)
shared[:, faces.ravel()] = mesh
sand = np.stack([rgb(c) for c in ("#e9c46a", "#f4a261", "#e9c46a", "#edd08a")])[rng.integers(0, 4, n)]
scene = Scene((640, 480), ao_radius=1.5)
move = scene.spheres(grains[0], rad, sand)
back = scene.mesh(shared[0], faces, rgb("#6e7681"), smooth=True, inside=True)
front = scene.mesh(shared[0], faces, rgb("#c9d1d9"), smooth=True, opacity=0.1)
scene.camera((0, -8.6 * H, 0), (0, 0, 0), angle=15.5)
frames = []
for g, v in zip(grains, shared):
    move(g)
    back(v)
    front(v)
    frames.append(scene.frame())
save("hourglass", *steady_loop(frames, period=FLOW_FRAMES + TURN_FRAMES, fade=FADE), max_mb=3.0)
