# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""The title animation: the word JaxDEM, built from frictional grains, falls.

The grains start on a close-packed lattice inside the letters. They fall into a
narrow cell (two walls, a few grains apart) that has a floor of fixed spheres.
"""


import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import PALETTE, Scene, font_path, hcp, load, one_shot, record, rgb, save, steady

HEIGHT, DEPTH = 70, 8  # letter height in grain diameters, cell depth in grain layers


def letters(text: str) -> np.ndarray:
    """Black-and-white picture of the text. Row 0 is the bottom."""
    font = ImageFont.truetype(font_path(), 400)
    try:
        font.set_variation_by_name("Black")
    except Exception:  # the fallback font has no weight axis
        pass
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left + 40, bottom - top + 40), 0)
    ImageDraw.Draw(image).text((20 - left, 20 - top), text, fill=255, font=font)
    ink = np.asarray(image) > 127
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    return ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1][::-1]


rng = np.random.default_rng(0)
mask = letters("JaxDEM")
scale = HEIGHT / mask.shape[0]
width = mask.shape[1] * scale
grains = hcp(int(width) + 2, DEPTH, int(HEIGHT / np.sqrt(2 / 3)) + 1)
col = np.clip((grains[:, 0] / scale).astype(int), 0, mask.shape[1] - 1)
row = np.clip((grains[:, 2] / scale).astype(int), 0, mask.shape[0] - 1)
grains = grains[mask[row, col] & (grains[:, 0] < width)]
n = len(grains)
rad = rng.uniform(0.36, 0.5, n)
margin = 0.22 * HEIGHT
box = np.array([width + 2 * margin, (DEPTH - 1) * np.sqrt(3) / 2 + 4 / 3, 1.35 * HEIGHT + 4])
grains += [margin, 0.5, 1.5 + 0.18 * HEIGHT]
floor = hcp(int(np.ceil(box[0] - 1)), int((box[1] - 0.95) / (np.sqrt(3) / 2)) + 1, 1) + 0.5
floor = floor[floor[:, 0] < box[0] - 0.5]

mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=4e4, poisson=0.3, density=1.0, mu=0.6, e=0.3, mu_r=0.15)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([grains, floor]), jnp.float32),
    rad=jnp.asarray(np.concatenate([rad, np.full(len(floor), 0.5)]), jnp.float32),
    fixed=jnp.arange(n + len(floor)) >= n,
    mat_table=mat,
    only_spheres=True,  # no clumps and no facets: JaxDEM skips the rigid-body work
)
system = jdem.System.create(
    state=state,
    dt=1e-3,
    mat_table=mat,
    force_model_type="cundallstrack",
    domain_type="reflect",
    domain_kw={"box_size": jnp.asarray(box), "restitution_coefficient": 0.3},
    collider_type="neighbor_list",
    collider_kw={"cutoff": 1.0, "skin": 0.15, "max_neighbors": 9, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -10.0])},
)
state, system = jdem.System.initialize(state, system)
print(f"{n:,} grains + {len(floor):,} floor spheres", flush=True)

# Even steps while the letters fall, then longer steps while the pile comes to rest.
strides = jnp.asarray([0] + [50] * 99 + [100] * 15 + [100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000])
state, system, times = record("hero", state, system, strides)
system.check_overflow()
print(
    f"{int(strides.sum()):,} steps in {times[-1]:.0f} s (with compilation), {steady(state.N, strides, times):.0f} million particle-steps/s after compilation",
    flush=True,
)
pos = load("hero")[:, :n]

# Nine height bands in the letters, so that the final pile shows where each grain started.
z0 = grains[:, 2] - grains[:, 2].min()
colors = PALETTE[(z0 // (z0.max() / 9)).astype(int) % len(PALETTE)]
size = (1280, 336)
scene = Scene(size, ao_radius=1.5)
move = scene.spheres(pos[0], rad, colors)
scene.spheres(floor, np.full(len(floor), 0.5), rgb("#30363d"), specular=0.05)
view = box[0] * size[1] / size[0]
scene.camera((box[0] / 2, -400, view / 2 - 1.2), (box[0] / 2, 0, view / 2 - 1.2), height=view)
frames = []
for p in pos:
    move(p)
    frames.append(scene.frame())
save("hero", *one_shot(frames, hold_start=1400, hold_end=2000), max_mb=5.0, corner=10)
