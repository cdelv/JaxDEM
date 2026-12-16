# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Four Vicsek flocks in one batch, with more noise from flock to flock.

Every disk moves at the same speed and turns toward the average direction of its
neighbors. Weak noise gives a flock, and strong noise gives disorder.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import BG, Scene, font_path, save, steady_loop
from vicsek import heading_colors, images, polarization

SIDE = 64  # disks along the side of one flock
PACKING, DT, WARM, STRIDE, PERIOD, FADE = 0.7, 0.025, 100_000, 20, 44, 10

etas = np.array([0.0, 0.3, 0.45, 0.6])
spacing = 0.5 * np.sqrt(2 * np.pi / (np.sqrt(3) * PACKING))  # a lattice without contacts
i, j = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
lattice = spacing * np.stack([i + 0.5 * (j % 2), j * np.sqrt(3) / 2], -1).reshape(-1, 2)
box = spacing * SIDE * np.array([1.0, np.sqrt(3) / 2])
n = len(lattice)
mat = jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=20.0, poisson=0.5, density=1.0)])


def flock(eta, key):
    """One flock with noise ``eta``."""
    start, run = jax.random.split(key)
    angle = jax.random.uniform(start, (n,), maxval=2 * jnp.pi)
    state = jdem.State.create(
        pos=jnp.asarray(lattice), vel=jnp.stack([jnp.cos(angle), jnp.sin(angle)], -1), rad=jnp.full(n, 0.5)
    )
    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=mat,
        linear_integrator_type="vicsek_intrinsic",
        linear_integrator_kw={"neighbor_radius": 1.5, "eta": eta},
        rotation_integrator_type=None,
        domain_type="periodic",
        domain_kw={"box_size": jnp.asarray(box)},
        collider_type="cell_list",
        collider_kw={"state": state, "cell_size": 1.5},
        key=run,
    )
    return jdem.System.initialize(state, system)


t0 = time.time()
states, systems = jax.vmap(flock)(jnp.asarray(etas), jax.random.split(jax.random.key(4), len(etas)))
states, systems = jdem.System.step(states, systems, n=WARM)
states, systems, (pos, heading) = jdem.System.trajectory_rollout(
    states, systems, n=PERIOD + FADE, stride=STRIDE, save_fn=lambda st, sy: (st.pos_c, sy.linear_integrator.heading)
)
pos, heading = np.asarray(pos), np.asarray(heading)
wall_time = time.time() - t0
assert not np.any(np.asarray(systems.search_overflow))
# The same steps again, without the compilation.
t0 = time.time()
jax.block_until_ready(jdem.System.step(states, systems, n=WARM)[0].pos_c)
rate = len(etas) * n * WARM / (time.time() - t0)
steps = WARM + (PERIOD + FADE) * STRIDE
order = polarization(heading).mean(0)
print(
    f"{len(etas)} flocks x {n} disks, {steps:,} steps in {wall_time:.0f} s with compilation, "
    f"{rate / 1e6:.0f} million particle-steps/s after it, order {np.round(order, 2)}"
)

tile = np.array([306, round(306 * box[1] / box[0])])
gap, label = 11, 26
size = (len(etas) * (tile[0] + gap) + gap, tile[1] + label + gap)
scene = Scene(tuple(int(x) for x in tile), ao_radius=0.6)
move = scene.spheres(images(lattice, box), np.full(9 * n, 0.49), np.zeros((9 * n, 3)))
scene.camera((*box / 2, 100.0), (*box / 2, 0.0), up=(0, 1, 0), height=box[1])
font = ImageFont.truetype(font_path(), 15)
frames = []
for f in range(PERIOD + FADE):
    # The noise turns the heading every step, so the color follows the travel over some frames.
    a, b = max(f - 2, 0), min(f + 2, PERIOD + FADE - 1)
    colors = heading_colors(pos[b] - pos[a])
    canvas = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(canvas)
    for k, eta in enumerate(etas):
        x = gap + k * (tile[0] + gap)
        move(images(pos[f, k], box), np.tile(colors[k], (9, 1)))
        canvas.paste(Image.fromarray(scene.frame()), (int(x), label))
        draw.text((x + tile[0] / 2, label / 2), f"noise {eta:.2f}", fill="#8b949e", font=font, anchor="mm")
    frames.append(np.asarray(canvas))
save("flocks", *steady_loop(frames, period=PERIOD, fade=FADE, ms=60), max_mb=5.0, corner=10)
