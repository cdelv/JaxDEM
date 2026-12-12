# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Sixteen rotating drums at sixteen speeds, in one ``jax.vmap``.

Each drum is a short cylinder of fixed spheres (one clump with a prescribed
angular velocity) that holds a bed of frictional grains. The drum is periodic
along its axis. The speed goes from 14% to 200% of the critical speed, at
which the centrifugal force at the wall is equal to the weight. The bed rolls,
then cataracts, then centrifuges.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import FRAMES, STEEL, Scene, font_path, load, rgb, save, snapshot, steady_loop

RD, DEPTH, G, DT = 20.0, 7.84, 10.0, 1e-3
ROWS, COLS = 2, 8
WARM, PERIOD, FADE, STRIDE = 40_000, 96, 8, 125

speed = jnp.logspace(np.log10(0.14), np.log10(2.0), ROWS * COLS)  # fraction of the critical speed
omega = speed * np.sqrt(G / RD)
rng = np.random.default_rng(0)
bed = np.array(
    [(x, y, z) for x in np.arange(-RD, RD, 1.12) for y in np.arange(0.56, DEPTH, 1.12) for z in np.arange(-RD, -0.02 * RD, 1.12)]
)
bed = bed[np.hypot(bed[:, 0], bed[:, 2]) < RD - 1.7]
n = len(bed)
rad = np.where(rng.random(n) < 0.5, 0.42, 0.54)
around, along = int(2 * np.pi * RD / 0.8), 10
angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
wall = np.concatenate(
    [
        np.column_stack([RD * np.cos(angle + k * np.pi / around), np.full(around, (k + 0.5) * DEPTH / along), RD * np.sin(angle + k * np.pi / around)])
        for k in range(along)
    ]
)
m = len(wall)
center = np.array([0.0, DEPTH / 2, 0.0])
box = np.array([2 * RD + 6.0, DEPTH, 2 * RD + 6.0])
mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=2e4, poisson=0.3, density=1.0, mu=0.5, e=0.3, mu_r=0.05)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)


def drum(omega):
    """Build one drum. ``jax.vmap`` turns this into a function that builds all of them."""
    state = jdem.State.create(pos=jnp.asarray(bed, jnp.float32), rad=jnp.asarray(rad, jnp.float32), mat_table=mat)
    state = jdem.State.add_clump(
        state, pos=jnp.tile(center, (m, 1)), pos_p=jnp.asarray(wall - center), rad=jnp.full(m, 0.5),
        ang_vel=jnp.array([0.0, -1.0, 0.0]) * omega, mass=jnp.asarray(1e3), inertia=jnp.full(3, 1e5),
        fixed=jnp.ones(m, bool),
    )
    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=mat,
        force_model_type="cundallstrack",
        domain_type="periodic",
        domain_kw={"box_size": jnp.asarray(box), "anchor": jnp.asarray([-box[0] / 2, 0.0, -box[2] / 2])},
        collider_type="neighbor_list",
        collider_kw={"cutoff": 1.1, "skin": 0.5, "max_neighbors": 12, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G])},
    )
    return jdem.System.initialize(state, system)


def run(omega, name):
    """Advance one drum for each speed in ``omega``, write the frames, and return the wall time."""
    t0 = time.time()
    states, systems = jax.vmap(drum)(omega)
    states, systems = jdem.System.step_dynamic(states, systems, n=WARM)
    jax.block_until_ready(states.pos)
    t1 = time.time()  # the compilation is complete
    with jdem.VTKWriter(directory=FRAMES / name, writers=["spheres"], clean=True) as writer:
        for _ in range(PERIOD + FADE):
            states, systems = jdem.System.step_dynamic(states, systems, n=STRIDE)
            writer.save(*snapshot(states, systems))  # one folder for each drum
        jax.block_until_ready(states.pos)
    assert not bool(jnp.any(systems.collider.overflow)), "the neighbor list is too small"
    return time.time() - t0, time.time() - t1


wall_time, film = run(omega, "sweep")
pos = np.stack([load("sweep", batch=d) for d in range(ROWS * COLS)])
assert np.hypot(pos[:, :, :n, 0], pos[:, :, :n, 2]).max() < RD, "a grain left its drum"
steps = WARM + (PERIOD + FADE) * STRIDE
print(
    f"{ROWS * COLS} drums x {n:,} grains ({m:,} wall spheres each), {steps:,} steps in {wall_time:.0f} s "
    f"(with compilation), {ROWS * COLS * (n + m) * (PERIOD + FADE) * STRIDE / film / 1e6:.0f} million particle-steps/s after compilation",
    flush=True,
)
# The same program for one drum, to show what the batch saves. A second call does not compile again.
alone, _ = run(omega[7:8], "sweep_one")
again, _ = run(omega[8:9], "sweep_one")
print(
    f"one drum alone: {alone:.0f} s with compilation, {again:.0f} s without. "
    f"16 drums one after the other: {alone + 15 * again:.0f} s, {(alone + 15 * again) / wall_time:.1f} times the batch",
    flush=True,
)

# Lay the drums on a grid and look at them from the front and a little from above.
# The two colors mark the left and right halves of the first bed.
pitch_x, pitch_z, tilt = 2 * RD + 5.0, 2 * RD + 12.0, np.deg2rad(16)
offset = np.array([((d % COLS) * pitch_x, 0.0, -(d // COLS) * pitch_z) for d in range(ROWS * COLS)])
colors = np.concatenate([np.where(bed[:, :1] < 0, rgb("#e9c46a"), rgb("#2a9d8f")), np.tile(rgb("#484f58"), (m, 1))])
radii = np.concatenate([rad, np.full(m, 0.5)])
size = (1280, 440)
span = COLS * pitch_x
height = span * size[1] / size[0]
middle = np.array([(COLS - 1) * pitch_x / 2, DEPTH / 2, -(ROWS - 1) * pitch_z / 2 - 2.5])
up = np.array([0.0, np.sin(tilt), np.cos(tilt)])
scene = Scene(size, ao_radius=1.2)
move = scene.spheres((pos[:, 0] + offset[:, None]).reshape(-1, 3), np.tile(radii, len(offset)), np.tile(colors, (len(offset), 1)))
circle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
plate = np.concatenate([[[0, 0, 0]], np.column_stack([(RD + 0.5) * np.cos(circle), np.zeros(96), (RD + 0.5) * np.sin(circle)])])
plate[:, 1] = DEPTH + 0.6
for shift in offset:
    scene.mesh(plate + shift, [(0, 1 + k, 1 + (k + 1) % 96) for k in range(96)], rgb("#161b22"), flat=True)
scene.camera(middle + 500 * np.array([0.0, -np.cos(tilt), np.sin(tilt)]), middle, up=up, height=height)
font = ImageFont.truetype(font_path(), 15)
frames = []
for f in range(PERIOD + FADE):
    move((pos[:, f] + offset[:, None]).reshape(-1, 3))
    image = Image.fromarray(scene.frame())
    for d, shift in enumerate(offset):
        x = (shift[0] - middle[0]) / span * size[0] + size[0] / 2
        y = size[1] / 2 - ((shift + [0, 0, -RD - 3.6] - middle) @ up) / height * size[1]
        ImageDraw.Draw(image).text((x, y), f"{100 * float(speed[d]):.0f}%", fill=STEEL, font=font, anchor="mm")
    frames.append(np.asarray(image))
save("sweep", *steady_loop(frames, period=PERIOD, fade=FADE), max_mb=4.0, corner=10)
