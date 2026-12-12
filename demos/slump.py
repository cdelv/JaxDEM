# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A slump test for three particle shapes: spheres, jacks and stars.

A jack and a star are rigid clumps of spheres. Each shape rains into a smooth
tube without friction, and friction is on before the tubes go up. The spheres
spread out, the jacks make a steeper pile, and the stars stay in a column,
because their long arms lock into each other.

The tubes are a custom force function: a radial wall for each sphere above the
lower rim of the tube. JaxDEM computes the mass, the center of mass and the
inertia tensor of each clump.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from PIL import Image, ImageDraw, ImageFont

from common import BG, FLOOR, STEEL, Scene, font_path, hcp, load, one_shot, record, rgb, save, steady
from jaxdem.utils.randomize_orientations import randomize_orientations

R, TUBE, GAP, G, DT = 0.5, 16.0, 96.0, 10.0, 1e-3  # sphere radius, tube radius, distance between tubes
BALLS, JACKS, STARS = 43_000, 5_000, 1_100
FILL, SETTLE, LIFT, REST, FRAMES = 55_000, 3_000, 30_000, 8_000, 95
RISE = 3.0  # speed of the tubes

axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
jack = np.concatenate([[[0, 0, 0]], 0.9 * axes])  # 7 spheres
star = np.concatenate([[[0, 0, 0]]] + [0.8 * k * axes for k in (1, 2, 3)])  # 19 spheres
rng = np.random.default_rng(0)


def column(count, pitch, reach, x, lattice=None):
    """Centers of a loose column at x. Each layer has random sites that do not overlap."""
    limit, layers, z = TUBE - reach - 0.4, [], reach + 1.5
    while sum(map(len, layers)) < count:
        sites = np.empty((0, 2)) if lattice is None else lattice
        for p in rng.uniform(-limit, limit, (0 if lattice is not None else 300, 2)):
            if np.hypot(*p) < limit and (len(sites) == 0 or np.linalg.norm(sites - p, axis=1).min() > pitch):
                sites = np.vstack([sites, p])
        layers.append(np.column_stack([sites, np.full(len(sites), z)]))
        z += 0.93 * pitch
    return np.concatenate(layers)[:count] + [x, 0, 0]


grid = 1.08 * hcp(40, 40, 1)[:, :2]
grid -= grid.mean(0)
balls = column(BALLS, 1.08, R, -GAP, lattice=grid[np.hypot(*grid.T) < TUBE - R - 0.4])
bodies = [(jack, column(JACKS, 3.0, 1.4, 0.0)), (star, column(STARS, 6.0, 2.9, GAP))]
pos = np.concatenate([(centers[:, None] + shape).reshape(-1, 3) for shape, centers in bodies])
members = np.concatenate([np.full(len(shape) * len(centers), len(shape)) for shape, centers in bodies])
clump = np.repeat(np.arange(JACKS + STARS), np.concatenate([np.full(len(c), len(s)) for s, c in bodies]))
n_clump, n = len(pos), len(pos) + BALLS
size = np.array([2 * GAP + 120.0, 120.0])
floor = hcp(int(size[0]), int(size[1] / 0.866), 1) - [size[0] / 2, size[1] / 2, 0]
floor[:, 2] = 0.0


def table(mu):
    return jdem.MaterialTable.from_materials(
        [jdem.Material.create("elasticfrict", young=2e4, poisson=0.3, density=1.0, mu=mu, e=0.15, mu_r=0.1 * (mu > 0))],
        matcher=jdem.MaterialMatchmaker.create("harmonic"),
    )


mat = table(0.6)
state = jdem.State.create(
    pos=jnp.asarray(pos, jnp.float32), rad=jnp.full(n_clump, R), clump_id=jnp.asarray(clump), mat_table=mat
)
state = jdem.utils.compute_clump_properties(state, mat, n_samples=4096)
state = randomize_orientations(state, jax.random.key(0))
for part, fixed in ((balls, False), (floor, True)):
    state = jdem.State.merge(
        state,
        jdem.State.create(
            pos=jnp.asarray(part, jnp.float32), rad=jnp.full(len(part), R), fixed=jnp.full(len(part), fixed), mat_table=mat
        ),
    )
# Each member of a clump carries the mass of the clump, so a body force goes to the members in equal parts.
share = jnp.asarray(1.0 / np.concatenate([members, np.ones(state.N - n_clump)]))[:, None]


def tube(pos, state, rim):
    """A smooth wall around each column, for the spheres above the lower rim."""
    off = pos[:, :2] - jnp.stack([GAP * jnp.round(pos[:, 0] / GAP), jnp.zeros(state.N)], -1)
    r = jnp.linalg.norm(off, axis=-1, keepdims=True)
    push = jnp.maximum(r - (TUBE - R), 0.0) * (pos[:, 2:3] > rim) * ~state.fixed[:, None]
    return jnp.concatenate([-5e3 * push * off / jnp.maximum(r, 1e-6), jnp.zeros((state.N, 1))], -1)


def fill(pos, state, system):
    """Closed tubes and air drag."""
    drag = -0.8 * state.vel * state.mass[:, None] * share * ~state.fixed[:, None]
    return tube(pos, state, -1.0) + drag, jnp.zeros_like(state.torque)


def lift(pos, state, system):
    """Tubes that go up after the settle time."""
    return tube(pos, state, RISE * jnp.maximum(system.time - SETTLE * DT, 0.0)), jnp.zeros_like(state.torque)


def build(mu, function):
    return jdem.System.create(
        state=state,
        dt=DT,
        mat_table=table(mu),
        force_model_type="cundallstrack",
        domain_type="reflect",
        domain_kw={
            "box_size": jnp.array([*size, float(pos[:, 2].max()) + 80.0]),
            "anchor": jnp.array([*(-size / 2), -2.0]),
            "restitution_coefficient": 0.3,
        },
        collider_type="neighbor_list",
        collider_kw={"cutoff": 2 * R, "skin": 0.3, "max_neighbors": 8, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": (function,)},
    )


print(
    f"{BALLS:,} spheres, {JACKS:,} jacks and {STARS:,} stars: {n:,} spheres in motion, {len(floor):,} floor spheres",
    flush=True,
)
t0 = time.time()
# Fill without friction, so that each column packs down. Then turn the friction on.
state, system = jdem.System.initialize(state, build(0.0, fill))
state, system = jdem.System.step_dynamic(state, system, n=FILL)
system.check_overflow()
state, system = jdem.System.initialize(state, build(0.6, lift))
state, system = jdem.System.step_dynamic(state, system, n=SETTLE)
jax.block_until_ready(state.pos)
stride = (LIFT + REST) // FRAMES
filled = time.time() - t0
strides = [0] + [stride] * FRAMES
state, system, times = record("slump", state, system, strides)
system.check_overflow()
steps = FILL + SETTLE + FRAMES * stride
path = load("slump")[:, :n]
kind = np.concatenate([members, np.ones(BALLS, int)])  # spheres in the body of each sphere
top = [path[k][kind == count, 2].max() for k in (0, -1) for count in (1, 7, 19)]
print(
    f"{steps:,} steps in {filled + times[-1]:.0f} s (with compilation), {steady(state.N, strides, times):.0f} million particle-steps/s after compilation; height of spheres, jacks, stars: "
    f"{top[0]:.0f}, {top[1]:.0f}, {top[2]:.0f} before and {top[3]:.0f}, {top[4]:.0f}, {top[5]:.0f} after",
    flush=True,
)

colors = np.concatenate(
    [np.where((members == 7)[:, None], rgb("#2a9d8f"), rgb("#e76f51")), np.tile(rgb("#e9c46a"), (BALLS, 1))]
)
scene = Scene((640, 480), ao_radius=1.2)
move = scene.spheres(path[0], np.full(n, R), colors)
scene.spheres(floor, np.full(len(floor), R), rgb(FLOOR), specular=0.03)
scene.floor(0.3)
# Draw each tube as glass: the far wall, and a faint near wall.
angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
ring = (TUBE + 0.4) * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(64)])
glass = np.concatenate([ring + [x, 0, z] for x in (-GAP, 0, GAP) for z in (0.0, 70.0)])
k = np.arange(64)
faces = np.concatenate(
    [np.stack([b + k, b + (k + 1) % 64, b + 64 + k], 1) for b in (0, 128, 256)]
    + [np.stack([b + (k + 1) % 64, b + 64 + (k + 1) % 64, b + 64 + k], 1) for b in (0, 128, 256)]
)
far = scene.mesh(glass, faces, rgb("#6e7681"), smooth=True, inside=True)
near = scene.mesh(glass, faces, rgb("#c9d1d9"), smooth=True, opacity=0.1)
scene.camera((-17, -500, 265), (-17, 0, 4), angle=23.5)

# One grain of each shape below its pile. The three grains have the same scale.
grains = ((np.zeros((1, 3)), "#e9c46a", "sphere"), (jack, "#2a9d8f", "jack: 7 spheres"), (star, "#e76f51", "star: 19 spheres"))
columns, band, span = (152, 357, 560), 132, 7.0  # pixel column of each pile, band height, length that the band shows
view = np.array([0.55, -0.75, 0.36]) / np.linalg.norm([0.55, -0.75, 0.36])
right = np.cross(-view, [0, 0, 1.0]) / np.linalg.norm(np.cross(-view, [0, 0, 1.0]))
close = Scene((640, band), ao_radius=0.8)
for (shape, color, _), column in zip(grains, columns):
    close.spheres(shape + right * (column - 320) * span / band, np.full(len(shape), R), rgb(color))
close.camera(60 * view, (0, 0, 0), height=span)
closeup = close.frame()
drawn = np.abs(closeup.astype(int) - rgb(BG)).sum(-1) > 12
font = ImageFont.truetype(font_path(), 14)

frames = []
for f, p in enumerate(path):
    move(p)
    for wall in (far, near):
        wall(glass + [0, 0, RISE * f * stride * DT])
    frame = scene.frame()
    frame[322 : 322 + band][drawn] = closeup[drawn]
    image = Image.fromarray(frame)
    for (_, _, name), column in zip(grains, columns):
        ImageDraw.Draw(image).text((column, 466), name, fill=STEEL, font=font, anchor="mm")
    frames.append(np.asarray(image))
save("slump", *one_shot(frames, ms=60, hold_start=900, hold_end=2500), max_mb=3.5)
