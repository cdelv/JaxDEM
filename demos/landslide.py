# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A block of 1.2 million frictional grains slides down a slope through pillars.

The floor and the pillars are fixed spheres. Gravity is tilted, so the slope is
the floor of the box. The run needs a GPU with about 12 GB of memory, and
about 20 GB of disk for the frames.
"""

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import FLOOR, PALETTE, STEEL, Scene, hcp, load, one_shot, record, rgb, save, steady

BOX = np.array([400.0, 126.0, 125.0])
TILT = np.radians(16.0)
DT, STRIDE = 8e-4, 150
ROW = np.sqrt(3) / 2

rng = np.random.default_rng(0)
rows = int((BOX[1] - 1.2) / ROW)
block = hcp(60, rows, int(110 / np.sqrt(2 / 3))) + [0.55, 0.55, 1.5]
block += rng.uniform(-0.03, 0.03, block.shape)
n = len(block)
rad = rng.uniform(0.40, 0.5, n)
floor = hcp(int(BOX[0] - 1), rows, 1) + [0.55, 0.55, 0.5]

# Pillars: cylinders tiled with spheres, in four staggered rows.
radius, height = 6.0, 34.0
angle = np.linspace(0, 2 * np.pi, int(2 * np.pi * radius / 0.9), endpoint=False)
level, angle = np.meshgrid(np.arange(1.4, height, 0.85), angle, indexing="ij")
angle = angle + 0.5 * (np.arange(len(level)) % 2)[:, None] * (angle[0, 1] - angle[0, 0])
pillar = np.stack([radius * np.cos(angle), radius * np.sin(angle), level], -1).reshape(-1, 3)
centers = [
    (x, (i + (0.5 if r % 2 == 0 else 1.0)) * BOX[1] / 4, 0.0)
    for r, x in enumerate((104.0, 136.0, 168.0, 200.0))
    for i in range(4 if r % 2 == 0 else 3)
]
pillars = np.concatenate([pillar + c for c in centers])
fixed = np.concatenate([floor, pillars])

mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=4e4, poisson=0.3, density=1.0, mu=0.5, e=0.3, mu_r=0.05)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([block, fixed]), jnp.float32),
    rad=jnp.asarray(np.concatenate([rad, np.full(len(fixed), 0.5)]), jnp.float32),
    fixed=jnp.arange(n + len(fixed)) >= n,
    mat_table=mat,
    only_spheres=True,  # no clumps and no facets: JaxDEM skips the rigid-body work
)
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model_type="cundallstrack",
    domain_type="reflect",
    domain_kw={"box_size": jnp.asarray(BOX), "restitution_coefficient": 0.3},
    collider_type="neighbor_list",
    collider_kw={"cutoff": 1.0, "skin": 0.2, "max_neighbors": 12, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": 10.0 * jnp.array([np.sin(TILT), 0.0, -np.cos(TILT)])},
)
state, system = jdem.System.initialize(state, system)
print(f"{n:,} grains + {len(fixed):,} fixed spheres ({len(centers)} pillars)", flush=True)

# Even steps while the block falls, then longer steps. One frame for each call, to save GPU memory.
strides = np.array([0] + [2 * STRIDE] * 75 + [3 * STRIDE] * 24)
state, system, times = record("landslide", state, system, strides)
system.check_overflow()
steps = int(strides.sum())
print(
    f"{steps:,} steps of {state.N:,} spheres in {times[-1]:.0f} s; "
    f"{steady(state.N, strides, times):.0f} million particle-steps/s after compilation; "
    f"{int(system.collider.n_build_times):,} neighbor-list builds",
    flush=True,
)
pos = load("landslide")[:, :n]

# Ten stripes along the slope, so that the mixing shows.
colors = PALETTE[(block[:, 0] // (block[:, 0].max() / 10 + 1e-6)).astype(int) % len(PALETTE)]
scene = Scene((1280, 500), ao_radius=2.0)
move = scene.spheres(block, rad, colors)
scene.spheres(floor, np.full(len(floor), 0.5), rgb(FLOOR), specular=0.03)
scene.spheres(pillars, np.full(len(pillars), 0.5), rgb(STEEL), specular=0.1)
scene.floor(0.2)
target = BOX * [0.5, 0.5, 0.19]
azimuth, elevation = np.radians(10), np.radians(26)
eye = 2.6 * BOX[0] * np.array(
    [np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)]
)
scene.camera(target + eye, target, angle=11.5)
frames = []
for p in pos:
    move(p)
    frames.append(scene.frame())
save("landslide", *one_shot(frames, ms=55, hold_start=900, hold_end=1800), max_mb=4.3, corner=10)
