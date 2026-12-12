# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""An optimizer sets the mass of each disk of a crystal, so that a pulse ends on one point.

A compression pulse crosses a hexagonal crystal of 14,720 disks that press on
each other. With equal masses the pulse stays flat. The loss is the kinetic
energy of the target disks after the last time step. ``jax.grad`` differentiates
it through the 900 time steps with respect to the mass of each disk, and Adam
changes the masses. The crystal that comes out guides the pulse to the target.

The animation has three parts: the pulse in the crystal with equal masses, the
crystal at the last time step for each gradient step, and the pulse in the
crystal that the optimizer made. The color of a disk is its mass. The height
and the glow of a disk show its kinetic energy (the crystal is flat).
"""

import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.special import erf
from vtkmodules.util.numpy_support import numpy_to_vtk

import jaxdem as jdem
from common import STEEL, Scene, font_path, load, one_shot, record, rgb, save

NX, NY, OVERLAP, DT = 160, 92, 0.05, 4e-3
FRAMES, STRIDE, ITERATIONS = 60, 15, 200
RANGE = 2.0  # the optimizer sets the mass of a disk between 1 / RANGE and RANGE
FRONT, WIDTH, PUSH = 12, 3.0, 0.025  # the pulse: start column, width in columns, displacement

# Hexagonal crystal with vertical columns, compressed by OVERLAP in each direction.
a = 1.0 - OVERLAP
dx = a * np.sqrt(3) / 2
i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
site = np.stack([i * dx, (j + 0.5 * (i % 2)) * a], -1).reshape(-1, 2)
col = i.ravel()
n = len(site)
wall = (col < 2) | (col >= NX - 2)
box = np.array([NX * dx + 10.0, NY * a])  # periodic along y, with a gap along x
mat = jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=1e3, poisson=0.3, density=1.0)])


def crystal(pos, vel):
    state = jdem.State.create(
        pos=jnp.asarray(pos, jnp.float32), vel=jnp.asarray(vel, jnp.float32),
        rad=jnp.full(n, 0.5), mass=jnp.ones(n), fixed=jnp.asarray(wall),
        only_spheres=True,  # no clumps and no facets: JaxDEM skips the rigid-body work
    )
    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=mat,
        force_model_type="spring",
        domain_type="periodic",
        domain_kw={"box_size": jnp.asarray(box, jnp.float32), "anchor": jnp.array([-5.0, 0.0])},
        # The neighbor list with a naive build has no while loop, so reverse mode works.
        collider_type="neighbor_list",
        collider_kw={"cutoff": 1.0, "skin": 0.3, "max_neighbors": 6, "secondary_collider_type": "naive"},
        rotation_integrator_type=None,
    )
    return state, system


def kinetic(state, system=None):
    """Kinetic energy of each disk."""
    return 0.5 * state.mass * jnp.sum(state.vel**2, -1)


# Measure the wave speed: a bump of velocity in the middle sends one pulse each way.
bump = np.exp(-0.5 * ((col - NX // 2) / WIDTH) ** 2)
probe = jax.jit(lambda state, system: jdem.System.trajectory_rollout(state, system, n=30, stride=10, save_fn=kinetic)[2])
kick = jdem.System.initialize(*crystal(site, np.column_stack([0.05 * bump, 0 * bump])))
right = np.asarray(probe(*kick)).reshape(30, NX, NY).sum(-1)[:, NX // 2 + 4 :]
center = (right * np.arange(right.shape[1])).sum(1) / right.sum(1)  # the column of the pulse that goes right
speed = (center[20] - center[5]) * dx / (150 * DT)

# A pulse that only goes right: the disks behind the front move by PUSH, and v = -c du/dx.
behind = 0.5 * (1 - erf((col - FRONT) / (WIDTH * np.sqrt(2))))
front = np.exp(-0.5 * ((col - FRONT) / WIDTH) ** 2) / (WIDTH * dx * np.sqrt(2 * np.pi))
state0, system0 = crystal(
    site + np.column_stack([PUSH * behind, 0 * behind]), np.column_stack([speed * PUSH * front * ~wall, 0 * front])
)

target = np.array([0.78 * NX * dx, NY * a / 2])
near = np.linalg.norm(site - target, axis=1) < 2.0
design = jnp.asarray((col > FRONT + 12) & ~wall & ~near)  # the disks that the optimizer can change


def masses(theta):
    return jnp.where(design, RANGE ** jnp.tanh(theta), 1.0)


@jax.checkpoint
def advance(carry, _):
    """The steps of one frame. Reverse mode keeps the state of each frame and computes the steps again."""
    return jdem.System.step(*carry, n=STRIDE), None


def loss(theta):
    start = jdem.System.initialize(replace(state0, mass=masses(theta)), system0)
    (state, _), _ = jax.lax.scan(advance, start, None, length=FRAMES)
    energy = kinetic(state)
    return -jnp.sum(energy[near]), energy  # the kinetic energy of the target after the last step


optimizer = optax.adam(optax.cosine_decay_schedule(0.15, ITERATIONS))


@jax.jit
def update(theta, opt_state):
    (_, energy), grad = jax.value_and_grad(loss, has_aux=True)(theta)
    updates, opt_state = optimizer.update(grad, opt_state)
    return optax.apply_updates(theta, updates), opt_state, energy


theta = jnp.zeros(n)  # equal masses
opt_state = optimizer.init(theta)
t0 = time.time()
mass_at, last_at = [], []  # the masses and the kinetic energy after the last step, for each gradient step
for _ in range(ITERATIONS):
    mass_at.append(np.asarray(masses(theta)))
    theta, opt_state, energy = update(theta, opt_state)
    last_at.append(np.asarray(energy))
    if len(last_at) == 1:
        t1 = time.time()  # the first gradient step has the compilation
wall_time = time.time() - t0
memory = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9


def run(name, mass):
    """Run one crystal and save its frames. Read the positions and the kinetic energy of each disk from the files."""
    state, system = jdem.System.initialize(replace(state0, mass=jnp.asarray(mass)), system0)
    _, after, _ = record(name, state, system, [STRIDE] * FRAMES)
    assert int(after.collider.n_build_times) == int(system.collider.n_build_times), "the neighbor list changed"
    pos, vel, m = load(name, also=("vel", "mass"))
    return pos, 0.5 * m * (vel**2).sum(-1)


_, plain = run("lens_plain", np.ones(n))
pos, tuned = run("lens_tuned", masses(theta))
mass_at.append(np.asarray(masses(theta)))
last_at.append(tuned[-1])
# The reference: the kinetic energy of the target when the flat pulse passes, from each time step.
watch = jax.jit(
    lambda state, system: jdem.System.trajectory_rollout(
        state, system, n=FRAMES * STRIDE, save_fn=lambda s, _: jnp.sum(kinetic(s)[near])
    )[2]
)
flat = float(watch(*jdem.System.initialize(state0, system0)).max())
# The overlap of each contact in the designed crystal: each disk with three of its six neighbors.
ids = np.arange(n).reshape(NX, NY)
skew = np.where(np.arange(NX - 1)[:, None] % 2 == 1, np.roll(ids[1:], -1, 1), np.roll(ids[1:], 1, 1))
pairs = np.concatenate([np.stack(p, -1).reshape(-1, 2) for p in ((ids, np.roll(ids, -1, 1)), (ids[:-1], ids[1:]), (ids[:-1], skew))])


def distance(xy):
    """Distance between the two disks of each contact. ``xy`` has the shape (..., n, 2)."""
    gap = xy[..., pairs[:, 0], :] - xy[..., pairs[:, 1], :]
    gap[..., 1] -= box[1] * np.round(gap[..., 1] / box[1])
    return np.linalg.norm(gap, axis=-1)


assert np.allclose(distance(site), a), "these pairs are not the contacts of the lattice"
overlap = 1.0 - distance(pos[..., :2])
steps = FRAMES * STRIDE
print(
    f"{n:,} disks, {steps} time steps, {ITERATIONS} gradient steps in {wall_time:.0f} s (with compilation), "
    f"{n * steps * (ITERATIONS - 1) / (t0 + wall_time - t1) / 1e6:.0f} million differentiated particle-steps/s after compilation, {memory:.2f} GB on the GPU; "
    f"wave speed {speed:.1f}; kinetic energy of the {near.sum()} target disks after the last step: "
    f"{tuned[-1, near].sum() / flat:.1f} times the flat pulse (flat pulse after the last step: {plain[-1, near].sum() / flat:.4f}), "
    f"{100 * tuned[-1, near].sum() / plain[0].sum():.0f}% of the kinetic energy of the pulse; "
    f"largest kinetic energy of one disk: {tuned.max() / plain.max():.1f} times the flat pulse; "
    f"designed masses {mass_at[-1].min():.2f} to {mass_at[-1].max():.2f}; "
    f"overlap of a contact in the run: {overlap.min():.3f} to {overlap.max():.3f} ({OVERLAP} in the lattice)",
    flush=True,
)

# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

SIZE, LIFT, QUIET = (1280, 540), 4.2, 0.2  # image size, height of the flat pulse, and the level that stays flat
MASS = ((-1.0, "#1c222b"), (0.0, "#525c69"), (0.45, "#1f8a80"), (1.0, "#5ee0cc"))  # against log(mass) / log(RANGE)
HOT = ((0.0, "#e76f51"), (0.4, "#e76f51"), (0.7, "#f4a261"), (1.2, "#ffd166"), (2.6, "#fff6dd"))


def ramp(stops, t):
    """Piecewise linear color ramp. ``stops`` holds (position, color) pairs."""
    return np.stack([np.interp(t, [s for s, _ in stops], [rgb(c)[k] for _, c in stops]) for k in range(3)], -1)


def smooth(energy):
    """Kinetic energy, averaged over the nearest disks. It gives the height, so that a peak is a cone."""
    return gaussian_filter(energy.reshape(NX, NY), 1.6, mode=("nearest", "wrap")).ravel()


crest, crest_smooth = plain.max(), max(smooth(e).max() for e in plain)
scene = Scene(SIZE, ao_radius=1.6)
move = scene.spheres(site, np.full(n, 0.5), rgb(STEEL), specular=0.25)
beads = scene.renderer.GetActors().GetLastActor().GetMapper().GetInput()
scene.floor(-0.5)
# The target: a flat ring above the disks.
turn = np.linspace(0, 2 * np.pi, 96, endpoint=False)
circle = np.column_stack([np.cos(turn), np.sin(turn), 0 * turn])
k = np.arange(96)
scene.mesh(
    np.concatenate([2.7 * circle, 3.15 * circle]) + [*target, 0.62],
    np.concatenate([np.stack([k, (k + 1) % 96, 96 + k], 1), np.stack([(k + 1) % 96, 96 + (k + 1) % 96, 96 + k], 1)]),
    rgb("#f1faee"),
    flat=True,
)
scene.camera((87.9, -141.3, 121.6), (62.2, 41.2, -2.7), angle=18)
camera = scene.renderer.GetActiveCamera()


def pixels(xyz):
    """Image coordinates of points in the scene."""
    m = camera.GetCompositeProjectionTransformMatrix(SIZE[0] / SIZE[1], -1, 1)
    h = np.column_stack([xyz, np.ones(len(xyz))]) @ np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)]).T
    return (h[:, 0] / h[:, 3] + 1) / 2 * SIZE[0], (1 - h[:, 1] / h[:, 3]) / 2 * SIZE[1]


# The glow lights only the crystal. The WebP encoder keeps a pixel that changes by a small amount, so a glow
# that fades on the empty background leaves a trail.
(x0, y0), (x1, y1) = site.min(0) - 1.5, site.max(0) + 1.5
outline = Image.new("L", SIZE, 0)
ImageDraw.Draw(outline).polygon(list(zip(*pixels(np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])))), fill=255)
lit = gaussian_filter(np.asarray(outline) / 255.0, 3)[..., None]
title, small, large = (ImageFont.truetype(font_path(), size) for size in (19, 15, 30))


def shot(text, mass, energy, step):
    """One image. The color of a disk is its mass, and its height and glow show its kinetic energy."""
    level = np.sqrt(energy / crest)  # 1 on the crest of the flat pulse
    base = ramp(MASS, np.log(mass) / np.log(RANGE))
    base[wall] = rgb(STEEL)
    share = np.clip((level - QUIET) / 0.35, 0, 1)[:, None]
    xyz = np.column_stack([site, LIFT * np.maximum(np.sqrt(smooth(energy) / crest_smooth) - QUIET, 0) / (1 - QUIET)])
    move(xyz)
    colors = numpy_to_vtk((base * (1 - share) + ramp(HOT, level) * share).astype(np.uint8), deep=True)
    colors.SetName("color")
    beads.GetPointData().SetScalars(colors)
    image = scene.frame() / 255.0
    # Glow: add a blurred dot of light for each hot disk.
    hot = level > QUIET + 0.05
    x, y = pixels(xyz[hot])
    inside = (x >= 0) & (x < SIZE[0]) & (y >= 0) & (y < SIZE[1])
    light = np.zeros((SIZE[1], SIZE[0], 3))
    dots = (np.minimum(level[hot], 2.5) ** 1.5)[:, None] * ramp(HOT, level[hot]) / 255
    np.add.at(light, (y[inside].astype(int), x[inside].astype(int)), dots[inside])
    light = lit * (8 * gaussian_filter(light, (7, 7, 0)) + 16 * gaussian_filter(light, (24, 24, 0)))
    image = Image.fromarray(((1 - (1 - image) * (1 - np.clip(light, 0, 1))) * 255).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    pen.text((28, 20), text, fill="#e6edf3", font=title)
    pen.text((28, 46), f"time step {step} of {steps}", fill=STEEL, font=small)
    pen.text((SIZE[0] - 28, 18), f"{energy[near].sum() / flat:.1f}×", fill="#e9c46a", font=large, anchor="ra")
    pen.text((SIZE[0] - 28, 54), "kinetic energy at the target", fill=STEEL, font=small, anchor="ra")
    pen.text((28, SIZE[1] - 34), "mass", fill=STEEL, font=small)
    for slot, (value, color) in enumerate(zip((1 / RANGE, 1.0, RANGE), (MASS[0][1], MASS[1][1], MASS[3][1]))):
        pen.ellipse((78 + 58 * slot, SIZE[1] - 32, 92 + 58 * slot, SIZE[1] - 18), fill=color, outline="#484f58")
        pen.text((98 + 58 * slot, SIZE[1] - 34), f"{value:g}", fill=STEEL, font=small)
    return np.asarray(image)


# Part 1: the pulse in the crystal with equal masses, at twice the speed.
frames = [shot("Equal masses", mass_at[0], plain[f], STRIDE * (f + 1)) for f in range(1, FRAMES, 2)]
# Part 2: the crystal after the last time step, for each gradient step. The first steps get more frames.
for g in np.unique(np.round(ITERATIONS * np.linspace(0, 1, 50) ** 2.2).astype(int)):
    frames.append(shot(f"jax.grad: gradient step {g} of {ITERATIONS}", mass_at[g], last_at[g], steps))
# Part 3: the pulse in the crystal that the optimizer made.
replay = [shot("Masses from jax.grad", mass_at[-1], tuned[f], STRIDE * (f + 1)) for f in range(FRAMES)]
frames += [(frames[-1] * (1 - t) + replay[0] * t).astype(np.uint8) for t in (0.25, 0.5, 0.75)] + replay
save("lens", *one_shot(frames, ms=50, hold_start=500, hold_end=2000), max_mb=4.0, corner=10)
