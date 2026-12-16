# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A liquid of disks slows down as it becomes denser and nears the glass transition.

Half of the disks have diameter 1 and half have 1.4. They repel like springs of
stiffness 1 and have mass 1, at a temperature of 1e-4. Eight copies of the liquid
are compressed together, step by step. Each density starts from the equilibrated
one below it and is recorded at constant energy. The color of a disk is the
distance it has moved, and the time runs on a logarithmic scale.
"""

import sys
import time
from dataclasses import replace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import BG, FRAMES, Scene, font_path, one_shot, rgb, save
from jaxdem.analysis import correlate, isf, log_steps
from jaxdem.integrators import VelocityVerlet
from jaxdem.utils.thermal import scale_to_temperature, set_temperature
from vicsek import images

SIDE, COPIES, TEMPERATURE, DT = 16, 8, 1e-4, 1e-2
PACKINGS = [0.60, 0.66, 0.70, 0.73, 0.75, 0.77, 0.78, 0.79]
SHORTEST, K = 200, 2 * np.pi / 1.2  # the first lag in steps, and the wavenumber of the mean diameter
DATA = FRAMES / "glass"

n = SIDE**2
diameter = np.where(np.random.default_rng(0).permutation(n) < n // 2, 1.0, 1.4)
area = np.pi / 4 * np.sum(diameter**2)


def liquid(key):
    """A dilute liquid that starts from a lattice."""
    side = np.sqrt(area / PACKINGS[0])
    i, j = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
    pos = np.stack([i + 0.5 * (j % 2), j], -1).reshape(-1, 2) * side / SIDE
    state = jdem.State.create(pos=jnp.asarray(pos), rad=jnp.asarray(diameter / 2), mass=jnp.ones(n))
    state = set_temperature(state, TEMPERATURE, can_rotate=False, subtract_drift=True, seed=key)
    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)]),
        linear_integrator_type="verlet_rescaling",
        linear_integrator_kw={"temperature": TEMPERATURE, "rescale_every": 100, "subtract_drift": True},
        rotation_integrator_type=None,
        domain_type="periodic",
        domain_kw={"box_size": jnp.full(2, side)},
        collider_type="naive",  # the fastest choice for copies this small
    )
    return jdem.System.initialize(state, system)


shrink = jax.jit(jax.vmap(lambda st, sy, box: sy.domain.resize(st, sy, box), in_axes=(0, 0, None)))


def positions(state, system):
    return state.pos_c


def record(states, systems, steps):
    """Positions at ``steps`` of a run without a thermostat."""
    states = scale_to_temperature(states, TEMPERATURE, can_rotate=False, subtract_drift=True)
    free = replace(systems, linear_integrator=VelocityVerlet())
    strides = jnp.asarray(np.diff(steps, prepend=0))
    states, free, pos = jdem.System.trajectory_rollout(states, free, strides=strides, save_fn=positions, unroll=1)
    return states, replace(systems, step_count=free.step_count), pos


def relaxation_time(pos, steps):
    """First lag at which the scattering function is below 1/e, in steps."""
    decay = correlate(isf, pos, steps, k=K, max_starts=50)
    below = np.flatnonzero(np.asarray(decay.mean.mean(1)) < np.exp(-1))
    return int(decay.lags[below[0]]) if len(below) else np.inf


def simulate():
    """Equilibrate for 10 relaxation times and record 20 of them at each density."""
    DATA.mkdir(parents=True, exist_ok=True)
    states, systems = jax.vmap(liquid)(jax.random.split(jax.random.key(0), COPIES))
    last, guess, total, t0 = PACKINGS[0], 20_000, 0, time.time()
    for packing in PACKINGS:
        for phi in np.linspace(last, packing, 21)[1:]:
            states, systems = shrink(states, systems, jnp.full(2, np.sqrt(area / phi)))
            states, systems = jdem.System.step(states, systems, n=2_000)
            total += 2_000
        last = packing
        while True:
            states, systems = jdem.System.step(states, systems, n=10 * guess)
            steps = log_steps(20 * guess, period=guess // 5, shortest=SHORTEST)
            states, systems, pos = record(states, systems, steps)
            total += 30 * guess
            tau = relaxation_time(pos, steps)
            print(f"packing {packing:.2f}: relaxation time {tau * DT:.0f}", flush=True)
            if tau <= guess:
                break
            guess = int(min(2 * tau, 4 * guess))
        np.savez(DATA / f"{packing:.2f}.npz", positions=pos, steps=steps)
        guess = max(guess, 2 * tau)
    print(f"{COPIES} copies x {n} disks, {total:,} steps in {time.time() - t0:.0f} s with compilation")


if "--render" not in sys.argv:
    simulate()

# Three densities over the same stretch of time, next to their scattering functions.
shown, copy, count = (0.70, 0.77, 0.79), 0, 110
heat = np.array([rgb(c) for c in ("#30363d", "#2a9d8f", "#e9c46a", "#e76f51")])


def mobility_colors(distance):
    """Gray for a disk that stayed in place, red for one that moved a diameter."""
    level = np.clip(distance, 0, 1) * (len(heat) - 1)
    low = np.minimum(level.astype(int), len(heat) - 2)
    part = (level - low)[:, None]
    return heat[low] * (1 - part) + heat[low + 1] * part


clock = np.geomspace(SHORTEST * DT, 20_000, count)
panel, top, gap = 300, 34, 16
size = (4 * panel + 5 * gap, panel + top + gap)
curves, movies = {}, []
for path in sorted(DATA.glob("*.npz")):
    data = np.load(path)
    decay = correlate(isf, data["positions"], data["steps"], k=K, max_starts=100)
    curves[float(path.stem)] = decay.lags * DT, np.asarray(decay.mean.mean(1))
for packing in shown:
    data = np.load(DATA / f"{packing:.2f}.npz")
    pos, times = data["positions"][:, copy], data["steps"] * DT
    box = np.full(2, np.sqrt(area / packing))
    scene = Scene((panel, panel), ao_radius=0.6)
    move = scene.spheres(images(pos[0], box), np.tile(diameter / 2 * 0.98, 9), np.zeros((9 * n, 3)))
    scene.camera((*box / 2, 100.0), (*box / 2, 0.0), up=(0, 1, 0), height=box[1])
    movie = []
    for t in clock:
        now = pos[min(np.searchsorted(times, t), len(times) - 1)]
        far = np.linalg.norm(now - pos[0], axis=1)
        move(images(now, box), np.tile(mobility_colors(far), (9, 1)))
        movie.append(scene.frame())
    movies.append(movie)

fig = plt.figure(figsize=(panel / 100, panel / 100), dpi=200, facecolor=BG)
ax = fig.add_axes((0.15, 0.15, 0.83, 0.82), facecolor=BG)
for (packing, (lag, decay)), shade in zip(curves.items(), np.linspace(0.0, 1.0, len(curves))):
    strong = packing in shown
    ax.semilogx(lag, decay, color=tuple(mobility_colors(np.array([1 - 0.7 * shade]))[0] / 255), lw=2.0 if strong else 0.8, alpha=1.0 if strong else 0.5)
ax.set(xlim=(clock[0], clock[-1]), ylim=(-0.03, 1.03), yticks=[0, 1])
ax.set_xlabel("time", color="#8b949e", fontsize=8, labelpad=1)
ax.set_ylabel("memory of position", color="#8b949e", fontsize=8, labelpad=-4)
ax.tick_params(colors="#8b949e", labelsize=7)
for edge in ax.spines.values():
    edge.set_color("#30363d")
cursor = ax.axvline(clock[0], color="#f1faee", lw=1.0)
font = ImageFont.truetype(font_path(), 15)
frames = []
for f, t in enumerate(clock):
    canvas = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(canvas)
    for b, packing in enumerate(shown):
        x = gap + b * (panel + gap)
        canvas.paste(Image.fromarray(movies[b][f]), (x, top))
        draw.text((x + panel / 2, top / 2 + 2), f"packing {packing:.2f}", fill="#8b949e", font=font, anchor="mm")
    cursor.set_xdata([t, t])
    fig.canvas.draw()
    plot = np.asarray(fig.canvas.buffer_rgba())[..., :3].reshape(panel, 2, panel, 2, 3).mean((1, 3))
    canvas.paste(Image.fromarray(plot.astype(np.uint8)), (gap + 3 * (panel + gap), top))
    draw.text((gap + 3.5 * panel + 3 * gap, top / 2 + 2), f"time {t:,.0f}", fill="#8b949e", font=font, anchor="mm")
    frames.append(np.asarray(canvas))
save("glass", *one_shot(frames, ms=60), max_mb=4.0, corner=10)
