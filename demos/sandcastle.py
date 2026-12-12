# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Four sandcastles from one mold: three species and two materials in one box.

The four castles start as the same grains at the same places. Only the
material of the grains and the law between them change:

- dry quartz sand: friction,
- steel shot in water: friction and liquid bridges,
- quartz sand in soapy water: friction and weaker bridges,
- quartz sand in water: friction and liquid bridges.

A liquid bridge pulls two grains that touch with the force 2 pi gamma R, where
gamma is the surface tension and R is the harmonic mean of the two radii. The
ratio of this force to the weight of a grain decides what the castle does. It
is 19 for sand in water, 8 for sand in soapy water, 7 for steel shot in water
and 0 for dry sand.

JaxDEM has no cohesion law, so ``Bridge`` below is a custom law. A
``LawCombiner`` adds it to the friction law, and a ``ForceRouter`` gives each
pair of species its law. The units are SI: grains of 0.84 mm to 1 mm, the
densities of quartz and steel, and the surface tensions of water and of soapy
water. The Young's moduli are 500,000 times lower than the real ones, so that
the time step can be 20 microseconds. A grain at the base of a castle then
overlaps its neighbors by 0.6% of its diameter on average.

Simplifications. A grain is a sphere, and rolling resistance stands in for the
shape of a sand grain. A bridge has no memory: it acts at each gap below its
reach, also before the first contact. It has no viscous force. A grain keeps
its species, so no liquid moves from a wet grain to a dry one.
"""

import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import FLOOR, STEEL, Scene, font_path, hcp, load, one_shot, record, rgb, save, steady

D, G, DT = 1e-3, 9.81, 2e-5  # largest grain diameter (m), gravity (m/s^2), time step (s)
HALF, TOP = 29, 41.5  # half width and height of the mold, in grain diameters
PACK, REST, STRIDE, FRAMES = 22_500, 5_000, 480, 125
rng = np.random.default_rng(0)


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Bridge(jdem.ForceModel):
    """A liquid bridge between two grains (Willett et al., Langmuir 16, 9396, 2000).

    At contact the pull is 2 pi tension R, where R is the harmonic mean of the
    two radii. The pull decreases with the gap, and the bridge breaks at the
    gap ``reach``, the cube root of its volume. The contact angle is zero.
    """

    tension: float = 0.072  # surface tension of the liquid (N/m)
    reach: float = 1e-4  # gap at which the bridge breaks (m): the cube root of its volume
    supports_sorted_order = True

    def search_radii(self, state, system):
        return state.rad + self.reach / 2

    @staticmethod
    @jax.jit(inline=True)
    def force(i, j, pos, state, system, history, *, advance_history=True, quasistatic=False):
        law = system.force_model
        rij = system.domain.displacement(pos[i], pos[j], system)
        r = jnp.linalg.norm(rij, axis=-1)
        ri, rj = state.rad[i], state.rad[j]
        R, gap = 2 * ri * rj / (ri + rj), jnp.maximum(r - ri - rj, 0.0)
        s = gap * jnp.sqrt(R / law.reach**3)
        pull = 2 * jnp.pi * law.tension * R / (1 + 1.05 * s + 2.5 * s**2) * (gap < law.reach) * (i != j)
        return -(pull / jnp.where(r > 0, r, 1.0))[..., None] * rij, jnp.zeros(jnp.shape(j) + state.torque[i].shape), history


def teeth(s, period=6.0):
    return (s % period) < period / 2


def castle(p):
    """True for each point in the castle: a wall with a gate, four towers and a keep. Lengths in grain diameters."""
    x, y, z = p.T
    ax, ay = np.abs(x), np.abs(y)
    side, along = np.maximum(ax, ay), np.where(ax > ay, y, x)
    wall = (np.abs(side - 20) < 3) & (z < 15 + 3 * teeth(along + 1.5))
    gate = (ax < 4) & (y < 0) & (ay > ax) & ((z < 7) | (np.hypot(x, z - 7) < 4))
    r, angle = np.hypot(ax - 20, ay - 20), np.arctan2(ay - 20, ax - 20)
    tower = (r < 7.5) & (z < 27 + 3.5 * ((r > 4.5) & teeth(angle, np.pi / 4)))
    keep = (side < 8.5) & (z < 38 + 3.5 * ((side > 6) & teeth(along + 4.5)))
    return (wall & ~gate) | tower | keep


def build(state, table, force_model, low, size, functions=()):
    return jdem.System.create(
        state=state,
        dt=DT,
        mat_table=table,
        force_model=force_model,
        domain_type="reflect",
        domain_kw={"box_size": jnp.asarray(size) * D, "anchor": jnp.asarray(low) * D, "restitution_coefficient": 0.3},
        collider_type="neighbor_list",
        collider_kw={"cutoff": 1.1 * D, "skin": 0.3 * D, "max_neighbors": 13, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": functions},
    )


def air(pos, state, system):
    """Drag that takes the energy out of the packing step."""
    return -25.0 * state.vel * state.mass[:, None] * ~state.fixed[:, None], jnp.zeros_like(state.torque)


# Two materials. Each Young's modulus is the real one divided by 500,000.
quartz = jdem.Material.create("elasticfrict", density=2650.0, young=1.4e5, poisson=0.17, mu=0.5, mu_r=0.2, e=0.5)
steel = jdem.Material.create("elasticfrict", density=7850.0, young=4.0e5, poisson=0.29, mu=0.3, mu_r=0.05, e=0.6)
table = jdem.MaterialTable.from_materials([quartz, steel])
friction = jdem.ForceModel.create("cundallstrack")

# The mold: a loose lattice of quartz grains settles in a box without friction. Then friction is on.
side = int(2 * HALF / 1.1)
layers = int((TOP + 3.5) * 0.64 / 0.411 * (2 * HALF / side) ** 2) + 1
k, j, i = np.meshgrid(np.arange(layers), np.arange(side), np.arange(side), indexing="ij")
block = np.stack([i, j, k], -1).reshape(-1, 3) * 1.1 + [0.55 - HALF, 0.55 - HALF, 1.1]
block += rng.uniform(-0.04, 0.04, block.shape)
rad = rng.uniform(0.42, 0.5, len(block))
patch = hcp(2 * HALF, int(2 * HALF / 0.866 / 2) * 2, 1) - [HALF - 0.25, HALF - 0.25, 0]
patch[:, 2] = 0.0
smooth = jdem.MaterialTable.from_materials([replace(quartz, mu=0.0, mu_r=0.0)])
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([block, patch]) * D, jnp.float32),
    rad=jnp.asarray(np.concatenate([rad, np.full(len(patch), 0.5)]) * D, jnp.float32),
    fixed=jnp.arange(len(block) + len(patch)) >= len(block),
    mat_table=smooth,
    only_spheres=True,  # no clumps and no facets: JaxDEM skips the rigid-body work
)
t0 = time.time()
for mat, functions, steps in ((smooth, (air,), PACK), (table, (), REST)):
    system = build(state, mat, friction, [-HALF, -HALF, -1], [2 * HALF, 2 * HALF, 1.1 * layers + 5], functions)
    state, system = jdem.System.initialize(state, system)
    state, system = jdem.System.step_dynamic(state, system, n=steps)
    system.check_overflow()
block = np.asarray(state.pos[: len(block)]) / D
packed = time.time() - t0
core = (np.abs(block[:, :2]).max(1) < 20) & (block[:, 2] > 5) & (block[:, 2] < 35)
print(
    f"mold: {len(block):,} grains, {PACK + REST:,} steps in {packed:.0f} s (with compilation), "
    f"packing fraction {np.sum(4 / 3 * np.pi * rad[core] ** 3) / (40 * 40 * 30):.3f}",
    flush=True,
)

# Four copies of the castle. The material says what a grain is made of. The species says what is between the grains.
QUARTZ, SHOT = 0, 1
DRY, SOAP, WET = 0, 1, 2
castles = (
    ("dry sand", QUARTZ, DRY, "#e9c46a", 0.0),
    ("steel shot in water", SHOT, WET, STEEL, 108.0),
    ("sand in soapy water", QUARTZ, SOAP, "#f4a261", 212.0),
    ("sand in water", QUARTZ, WET, "#e76f51", 306.0),
)
inside = castle(block - [0, 0, 0.5])
grains, n1 = block[inside], int(inside.sum())
n = len(castles) * n1
pos = np.concatenate([grains + [x, 0, 0] for *_, x in castles])
radius = np.tile(rad[inside], len(castles))
material = np.repeat([c[1] for c in castles], n1)
species = np.repeat([c[2] for c in castles], n1)
low, size = np.array([-62.0, -66.0, -2.0]), np.array([402.0, 132.0, TOP + 20])
floor = hcp(int(size[0]), int(size[1] / 0.866 / 2) * 2, 1)
floor[:, 2] = 0.0
# Whole lattice periods from the patch of the mold, so each castle keeps the floor it was packed on.
floor -= [HALF - 0.25 + round(-low[0] - HALF), HALF - 0.25 + np.sqrt(3) * round((-low[1] - HALF) / np.sqrt(3)), 0]

soapy = jdem.LawCombiner(laws=(friction, Bridge(tension=0.030)))
water = jdem.LawCombiner(laws=(friction, Bridge(tension=0.072)))
router = jdem.ForceRouter.from_dict(
    S=3,
    mapping={
        (DRY, DRY): friction,
        (SOAP, SOAP): soapy,
        (WET, WET): water,
        (DRY, SOAP): friction,
        (DRY, WET): friction,
        (SOAP, WET): soapy,
    },
)
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([pos, floor]) * D, jnp.float32),
    rad=jnp.asarray(np.concatenate([radius, np.full(len(floor), 0.5)]) * D, jnp.float32),
    fixed=jnp.arange(n + len(floor)) >= n,
    mat_id=jnp.asarray(np.concatenate([material, np.full(len(floor), QUARTZ)])),
    species_id=jnp.asarray(np.concatenate([species, np.full(len(floor), DRY)])),
    mat_table=table,
    only_spheres=True,
)
state, system = jdem.System.initialize(state, build(state, table, router, low, size))

# The bridge force on a grain of mean radius, over the mean weight of a grain.
weight = np.array([quartz.density, steel.density]) * G * 4 / 3 * np.pi * np.mean((rad[inside] * D) ** 3)
pull = 2 * np.pi * np.array([0.0, 0.030, 0.072]) * rad[inside].mean() * D
bond = [pull[s] / weight[m] for _, m, s, *_ in castles]
print(
    f"{n1:,} grains in a castle, {n:,} in all, {len(floor):,} floor spheres; bridge force / weight: "
    + ", ".join(f"{b:.1f}" for b in bond),
    flush=True,
)
strides = [0] + [STRIDE] * FRAMES
state, system, times = record("sandcastle", state, system, strides)
system.check_overflow()
steps = STRIDE * FRAMES
work = state.N * steps + (len(block) + len(patch)) * (PACK + REST)
print(
    f"{steps:,} steps of {state.N:,} spheres in {times[-1]:.0f} s (with compilation): "
    f"{steady(state.N, strides, times):.0f} million particle-steps/s after compilation; "
    f"{int(system.collider.n_build_times):,} neighbor-list builds; "
    f"with the mold: {packed + times[-1]:.0f} s",
    flush=True,
)
path = load("sandcastle")[:, :n] / D
for c, (name, *_) in enumerate(castles):
    z = np.sort(path[:: FRAMES // 5, c * n1 : (c + 1) * n1, 2])[:, -20]
    print(f"{name}: height in grain diameters at six times: " + " ".join(f"{h:.0f}" for h in z), flush=True)

# Each grain has its own shade, so that the eye can follow the motion.
shade = rng.uniform(0.86, 1.04, (n1, 1))
colors = np.concatenate([np.clip(rgb(color) * shade, 0, 255) for _, _, _, color, _ in castles]).astype(np.uint8)
scene = Scene((1280, 365), ao_radius=1.2)
move = scene.spheres(path[0], radius, colors)
scene.spheres(floor, np.full(len(floor), 0.5), rgb(FLOOR), specular=0.03)
scene.floor(0.3)
middle = low[0] + size[0] / 2
scene.camera((middle, -695.0, 284.0), (middle, 0.0, 2.5), angle=9.35)
scene.frame()
font, small = ImageFont.truetype(font_path(), 16), ImageFont.truetype(font_path(), 13)
labels = []
for (name, _, s, _, x), ratio in zip(castles, bond):
    scene.renderer.SetWorldPoint(x, 0.0, 0.0, 1.0)
    scene.renderer.WorldToDisplay()
    column = scene.renderer.GetDisplayPoint()[0] / scene.oversample
    labels.append((column, name, "friction" if s == DRY else f"friction + liquid bridges ({ratio:.0f} × weight)"))

frames = []
for p in path:
    move(p)
    image = Image.fromarray(scene.frame())
    draw = ImageDraw.Draw(image)
    for column, name, law in labels:
        draw.text((column, 319), name, fill="#c9d1d9", font=font, anchor="mm")
        draw.text((column, 342), law, fill=STEEL, font=small, anchor="mm")
    frames.append(np.asarray(image))
save("sandcastle", *one_shot(frames, ms=55, hold_start=900, hold_end=2500), max_mb=4.0)
