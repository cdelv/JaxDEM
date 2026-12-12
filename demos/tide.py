# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Rising water takes a castle of wet sand: two species and two materials in one system.

A castle of wet quartz sand stands on a beach that slopes 7 degrees down to
the water. It is 6 cm wide and 3.5 cm tall. Basalt pebbles decorate it. The
water rises, and the castle fails from its base.

Wet sand holds because a liquid bridge pulls each two grains that touch. The
pull is 2 pi gamma R, where gamma is the surface tension of water and R is the
harmonic mean of the two radii. For these grains it is 78 times the weight of
a grain. Below the water surface the pores are full, so there are no bridges.

JaxDEM has no cohesion law, so ``Bridge`` below is a custom law. A
``ForceRouter`` gives the bridge to each pair of wet grains and no force to
the other pairs. A ``LawCombiner`` adds the friction law, which acts on each
pair. A step hook sets the species of each grain from its height: a grain
below the water surface is soaked. A force function adds the buoyancy. The
material says what a grain is made of: quartz sand or a basalt pebble.

The router is inside the combiner, not around it. Each entry of a router keeps
its own friction history. With the router inside, the friction history of a
contact stays when a grain changes its species.

The units are SI: grains of 0.42 mm to 0.5 mm, pebbles of 1.5 mm, the
densities of quartz and basalt, and the surface tension of water. The Young's
moduli are 500,000 times lower than the real ones, so that the time step can
be 10 microseconds. The pull of a bridge then makes an overlap of 0.65% of a
grain diameter.

The steps. Grains settle in a periodic tile of 41 by 41.6 grain diameters.
The beach and the castle are cut from copies of this tile. The castle rests
for 0.1 s with drag, because a body this soft rings after the cut. At the time
zero the drag is off and the water starts to rise.

Simplifications. The water is not simulated. It is a level surface that rises
10 mm per second, about 100 times faster than a real tide. It gives buoyancy.
It has no drag, no flow and no waves, and it does not rise in the pores above
its surface. The beach is a fixed layer of grains, so it does not erode. The
packing repeats with the period of the tile. A grain is a sphere, and rolling
resistance stands in for the shape of a sand grain. A bridge has no memory: it
acts at each gap below its reach, also before the first contact. It has no
viscous force.

The drawing. A grain is drawn where it was when it last moved by 0.1 grain
diameters, and the tint of a grain under water comes from its depth below the
last water level. Both keep the animated file small. The motion is from the
simulation.
"""

import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import BG, Scene, hcp, load, one_shot, record, rgb, save
from vtkmodules.util.numpy_support import numpy_to_vtk

D, G, DT = 5e-4, 9.81, 1e-5  # largest grain diameter (m), gravity (m/s^2), time step (s)
NX, NY, TOP = 41, 48, 90.0  # the mold is a periodic tile of NX by NY sqrt(3)/2 grain diameters, TOP high
PACK, SETTLE, REST, STRIDE, FRAMES = 45_000, 10_000, 10_000, 1_250, 116
SLOPE, FRONT, CRUST = np.tan(np.radians(7.0)), 2.5, 1.25  # slope of the beach, its height at the front, its thickness
START, RATE, RISE = 6.6, 20.0, 1.09  # first water level, speed of the water (grain diameters/s), time of the rise (s)
STONE = 1.5  # radius of a pebble, in grain diameters
TILE = np.array([NX, NY * np.sqrt(3) / 2])
LOW, HIGH = np.array([-115.0, -120.0]), np.array([115.0, 90.0])  # corners of the beach, the castle is at the origin
rng = np.random.default_rng(0)


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class Bridge(jdem.ForceModel):
    """A liquid bridge between two grains: a pull of 2 pi tension R at contact.

    R is the harmonic mean of the two radii. The pull falls in a straight line
    to zero at the gap ``reach``, where the bridge breaks.
    """

    tension: float = 0.072  # surface tension of the liquid (N/m)
    reach: float = 5e-5  # gap at which the bridge breaks (m): the cube root of its volume
    supports_sorted_order = True

    def search_radii(self, state, system):
        return state.rad + self.reach / 2

    @staticmethod
    def pull(i, j, pos, state, system):
        law = system.force_model
        rij = system.domain.displacement(pos[i], pos[j], system)
        r = jnp.linalg.norm(rij, axis=-1)
        ri, rj = state.rad[i], state.rad[j]
        gap = jnp.maximum(r - ri - rj, 0.0)
        force = 4 * jnp.pi * law.tension * ri * rj / (ri + rj) * jnp.maximum(1 - gap / law.reach, 0.0)
        return force * (i != j), gap, rij / jnp.where(r > 0, r, 1.0)[..., None]

    @staticmethod
    @jax.jit(inline=True)
    def force(i, j, pos, state, system, history, *, advance_history=True, quasistatic=False):
        force, _, normal = Bridge.pull(i, j, pos, state, system)
        return -force[..., None] * normal, jnp.zeros(jnp.shape(j) + state.torque[i].shape), history

    @staticmethod
    @jax.jit(inline=True)
    def energy(i, j, pos, state, system, history):
        force, gap, _ = Bridge.pull(i, j, pos, state, system)
        return -0.5 * force * (system.force_model.reach - gap)


def teeth(s, period):
    return (s % period) < period / 2


def castle(p):
    """True for each point in the castle: a wall with a gate, six towers and a keep.

    Lengths in grain diameters. The height z is above the beach at the center of the castle.
    """
    x, y, z = p.T
    ax, ay = np.abs(x), np.abs(y)
    side, along = np.maximum(ax, ay), np.where(ax > ay, y, x)
    wall = (np.abs(side - 48) < 3.5) & (z < 18 + 4 * teeth(along + 2, 8))
    gate = (ax < 7) & (y < 0) & (ay > ax) & ((z < 4) | (np.hypot(x, z - 4) < 7))
    r, angle = np.hypot(ax - 48, ay - 48), np.arctan2(ay - 48, ax - 48)
    tower = (r < 12) & (z < np.where(y > 0, 48, 42) + 4.5 * ((r > 8) & teeth(angle, np.pi / 5)))
    r2, angle2 = np.hypot(ax - 16, y + 48), np.arctan2(y + 48, ax - 16)
    turret = (r2 < 7) & (z < 28 + 3.5 * ((r2 > 4) & teeth(angle2, np.pi / 3)))
    keep = (side < 16) & (z < 52 + 4.5 * ((side > 12) & teeth(along + 2, 8)))
    top = (side < 9) & (z < 66 + 3.5 * ((side > 6) & teeth(along + 1.5, 6)))
    return (wall & ~gate) | tower | turret | keep | top


def ground(y):
    """Height of the beach."""
    return FRONT + SLOPE * (y - LOW[1])


# Two materials. Each Young's modulus is the real one divided by 500,000. A pebble is smoother and rounder than a grain.
quartz = jdem.Material.create("elasticfrict", density=2650.0, young=1.4e5, poisson=0.17, mu=0.5, mu_r=0.2, e=0.5)
basalt = jdem.Material.create("elasticfrict", density=2900.0, young=1.6e5, poisson=0.25, mu=0.4, mu_r=0.1, e=0.5)
table = jdem.MaterialTable.from_materials([quartz, basalt])
QUARTZ, BASALT = 0, 1  # the material: what a grain is made of

# Two species. Friction acts on each pair. A bridge acts only between two wet grains.
WET, SOAKED = 0, 1  # the species: what is between the grains
friction = jdem.ForceModel.create("cundallstrack")
bridges = jdem.ForceRouter.from_dict(S=2, mapping={(WET, WET): Bridge(tension=0.072, reach=0.1 * D)})
law = jdem.LawCombiner(laws=(friction, bridges))  # the sum of the two


def level(t):
    """Height of the water surface at the time t, in grain diameters."""
    return START + RATE * jnp.clip(t, 0.0, RISE)


def tide(state, system):
    """Each grain below the water surface is soaked. This line changes the law that it obeys."""
    state.species_id = jnp.where(state.pos[:, 2] < level(system.time) * D, SOAKED, WET)
    return state, system


def buoyancy(pos, state, system):
    """The weight of the water that the part of a grain below the surface displaces."""
    depth = jnp.clip(level(system.time) * D - pos[:, 2] + state.rad, 0.0, 2 * state.rad)
    lift = 1000.0 * G * jnp.pi * depth**2 * (3 * state.rad - depth) / 3 * ~state.fixed
    return jnp.stack([0 * lift, 0 * lift, lift], -1), jnp.zeros_like(state.torque)


def drag(rate):
    """Drag at each negative time. It takes the energy out of the packing step, and out of the castle after the cut."""

    def force(pos, state, system):
        on = ~state.fixed[:, None] & (system.time < 0)
        return -rate * state.vel * state.mass[:, None] * on, jnp.zeros_like(state.torque)

    return force


def build(state, table, law, domain, low, size, cutoff=1.1, functions=(), **options):
    walls = {"restitution_coefficient": 0.3} if domain == "reflect" else {}
    return jdem.System.create(
        state=state,
        dt=DT,
        mat_table=table,
        force_model=law,
        domain_type=domain,
        domain_kw={"box_size": jnp.asarray(size) * D, "anchor": jnp.asarray(low) * D, **walls},
        collider_type="neighbor_list",
        collider_kw={"cutoff": cutoff * D, "skin": 0.3 * D, "max_neighbors": 20, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": functions},
        **options,
    )


# The mold: a loose lattice of quartz grains settles in a periodic tile without friction. Then friction is on.
columns = np.round(TILE / 1.1).astype(int)
pitch = TILE / columns
layers = int(TOP * 0.64 / 0.411 * pitch.prod()) + 1
k, j, i = np.meshgrid(np.arange(layers), np.arange(columns[1]), np.arange(columns[0]), indexing="ij")
block = np.stack([i, j, k], -1).reshape(-1, 3) * [*pitch, 1.1] + [0.55, 0.55, 1.1]
block += rng.uniform(-0.04, 0.04, block.shape)
rad = rng.uniform(0.42, 0.5, len(block))
patch = hcp(NX, NY, 1)
patch[:, 2] = 0.0
smooth = jdem.MaterialTable.from_materials([replace(quartz, mu=0.0, mu_r=0.0)])
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([block, patch]) * D, jnp.float32),
    rad=jnp.asarray(np.concatenate([rad, np.full(len(patch), 0.5)]) * D, jnp.float32),
    fixed=jnp.arange(len(block) + len(patch)) >= len(block),
    mat_table=smooth,
)
t0 = time.time()
for mat, functions, steps in ((smooth, (drag(25.0),), PACK), (jdem.MaterialTable.from_materials([quartz]), (), SETTLE)):
    system = build(
        state, mat, friction, "periodic", [0, 0, -1], [*TILE, 1.1 * layers + 6], functions=functions, time=-steps * DT
    )
    state, system = jdem.System.initialize(state, system)
    state, system = jdem.System.step(state, system, n=steps)
    system.check_overflow()
block = np.asarray(state.pos[: len(block)]) / D
block[:, :2] %= TILE
packed = time.time() - t0
core = (block[:, 2] > 5) & (block[:, 2] < TOP - 10)
print(
    f"mold: {len(block):,} grains, {PACK + SETTLE:,} steps in {packed:.0f} s (with compilation), "
    f"height {np.sort(block[:, 2])[-50]:.1f}, packing fraction "
    f"{np.sum(4 / 3 * np.pi * rad[core] ** 3) / (TILE.prod() * (TOP - 15)):.3f}",
    flush=True,
)

# The beach and the castle are cut from copies of the tile. A grain keeps the neighbors that it was packed on.
first, last = np.floor(LOW / TILE).astype(int), np.ceil(HIGH / TILE).astype(int)
shift = np.array([[a, b, 0] for a in range(first[0], last[0]) for b in range(first[1], last[1])]) * [*TILE, 0]
grains = (block + shift[:, None]).reshape(-1, 3)
radius = np.tile(rad, len(shift))
height = grains[:, 2] - ground(grains[:, 1])
crust = (height <= 0) & (height > -CRUST) & np.all((grains[:, :2] >= LOW) & (grains[:, :2] < HIGH), axis=1)
sand = (height > 0) & castle(grains - [0, 0, ground(0.0)])

# Pebbles: in the gaps of the battlements, around the corner towers, over the gate, and along the path to the gate.
signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
gaps = np.arange(-28.0, 29.0, 8.0)
stones = [(s, 48.0, 18.5 + STONE) for s in gaps] + [(s, -48.0, 18.5 + STONE) for s in (-28.0, 28.0)]
stones += [(a * 48.0, s, 18.5 + STONE) for s in gaps for a in (1, -1)]
stones += [(a * 4.0, b * 14.0, 52.5 + STONE) for a, b in signs] + [(a * 14.0, b * 4.0, 52.5 + STONE) for a, b in signs]
ring = np.radians(45 + np.arange(-90, 91, 36))
stones += [(a * (48 + 11.5 * np.cos(t)), b * (48 + 11.5 * np.sin(t)), 31.0) for t in ring for a, b in signs]
stones += [(9.5 * np.sin(t), -51.2, 4 + 9.5 * np.cos(t)) for t in (-0.42, 0.0, 0.42)]
stones = np.array(stones) + [0, 0, ground(0.0)]


def rest(x, y):
    """A pebble that rests on the beach at (x, y): it touches the highest grain below it."""
    near = crust & (np.hypot(grains[:, 0] - x, grains[:, 1] - y) < STONE)
    gap = (STONE + radius[near]) ** 2 - (grains[near, 0] - x) ** 2 - (grains[near, 1] - y) ** 2
    return x, y, np.max(grains[near, 2] + np.sqrt(gap))


stones = np.concatenate([stones, [rest(a * 8.0, y) for y in np.arange(-60.0, -85.0, -6.0) for a in (1, -1)]])
for stone in stones:
    sand &= np.linalg.norm(grains - stone, axis=1) > STONE + radius

n_sand, n_stones, n_crust = int(sand.sum()), len(stones), int(crust.sum())
n = n_sand + n_stones
pos = np.concatenate([grains[sand], stones, grains[crust]])
radius = np.concatenate([radius[sand], np.full(n_stones, STONE), radius[crust]])
material = np.where((np.arange(len(pos)) >= n_sand) & (np.arange(len(pos)) < n), BASALT, QUARTZ)
state = jdem.State.create(
    pos=jnp.asarray(pos * D, jnp.float32),
    rad=jnp.asarray(radius * D, jnp.float32),
    fixed=jnp.arange(len(pos)) >= n,
    mat_id=jnp.asarray(material),
    species_id=jnp.full(len(pos), WET),
    mat_table=table,
)
system = build(
    state, table, law, "reflect", [*LOW, 0.0], [*(HIGH - LOW), TOP + 20], cutoff=2 * STONE + 0.1,
    functions=(buoyancy, drag(100.0)), time=-REST * DT, user_pre_step_actions=tide,
)
state, system = jdem.System.initialize(state, system)

# The numbers that a reader checks: the bridge force over the weight, the contact time, the overlap.
mean = rad.mean() * D
weight = quartz.density * G * 4 / 3 * np.pi * np.mean((rad * D) ** 3)
stiffness = quartz.young * mean
contact = np.pi * np.sqrt(weight / G / 2 / stiffness)
hold = 4 * np.pi * 0.072 * mean * STONE * D / (mean + STONE * D) / (basalt.density * G * 4 / 3 * np.pi * (STONE * D) ** 3)
print(
    f"{n_sand:,} grains, {n_stones} pebbles, {n_crust:,} beach spheres; "
    f"bridge force / weight: {2 * np.pi * 0.072 * mean / weight:.0f} (grain), {hold:.1f} (pebble on one grain); "
    f"contact time / time step: {contact / DT:.1f}; overlap from one bridge: {2 * np.pi * 0.072 / quartz.young / D:.2%} of D",
    flush=True,
)
# The castle rests with drag until the time zero. Then the water rises.
t0 = time.time()
state, system = jdem.System.step(state, system, n=REST)
jax.block_until_ready(state.pos)
rested = time.time() - t0
state, system, times = record("tide", state, system, [0] + [STRIDE] * FRAMES)
system.check_overflow()
steps = STRIDE * FRAMES
print(
    f"{steps:,} steps of {state.N:,} spheres in {times[-1]:.0f} s (with compilation): "
    f"{state.N * steps / times[-1] / 1e6:.0f} million particle-steps/s; "
    f"{int(system.collider.n_build_times):,} neighbor-list builds; "
    f"with the mold and the rest: {packed + rested + times[-1]:.0f} s for {PACK + SETTLE + REST + steps:,} steps",
    flush=True,
)
path = load("tide")[:, :n] / D
clock = np.arange(FRAMES + 1) * STRIDE * DT
water = np.asarray(level(clock))
# The height of three parts of the castle above the beach below them, at six times.
x, y = np.abs(pos[:n_sand, 0]), pos[:n_sand, 1]
parts = {"front towers": np.hypot(x - 48, y + 48) < 12, "keep": np.maximum(x, np.abs(y)) < 16, "rear towers": np.hypot(x - 48, y - 48) < 12}
moments = range(0, FRAMES + 1, FRAMES // 5)
print("time (s): " + " ".join(f"{clock[f]:.2f}" for f in moments), flush=True)
print("water above the front of the castle: " + " ".join(f"{water[f] - ground(-51.5):.0f}" for f in moments), flush=True)
for name, mask in parts.items():
    tops = [np.sort(path[f, :n_sand][mask, 2] - ground(path[f, :n_sand][mask, 1]))[-50] for f in moments]
    print(f"height of the {name}: " + " ".join(f"{top:.0f}" for top in tops), flush=True)
print(f"{int((path[-1, :, 2] < water[-1]).sum()):,} of {n:,} grains and pebbles are soaked at the end", flush=True)

# Draw. Each grain has its own shade, so that the eye can follow the motion.
SAND, PEBBLE, SEA, DEEP = rgb("#e9c46a"), rgb("#f1faee"), rgb("#2a9d8f"), rgb("#0b3b46")
colors = np.concatenate([SAND * rng.uniform(0.86, 1.04, (n_sand, 1)), np.tile(PEBBLE, (n_stones, 1))])
dim = 0.62 * SAND * rng.uniform(0.86, 1.04, (n_crust, 1))


def painter(scene, start):
    """Add spheres. Return ``paint(colors)`` to set their colors, and ``move(pos)``."""
    move = scene.spheres(start, radius[: len(start)] if len(start) == n else radius[n:], np.zeros((len(start), 3), np.uint8))
    data = scene.renderer.GetActors().GetLastActor().GetMapper().GetInput()

    def paint(colors):
        array = numpy_to_vtk(np.ascontiguousarray(np.clip(colors, 0, 255), np.uint8), deep=True)
        data.GetPointData().SetScalars(array)

    return paint, move


def sunk(colors, z, surface):
    """The colors of grains at the height z when the water is at ``surface``. Deep water takes more light.

    The tint of a grain under water comes from its depth below the last water level, not below the surface
    of the frame. So a grain at rest keeps its color, and the file is small.
    """
    fog = (0.85 * (1 - np.exp(-np.maximum(water[-1] - z, 0.0) / 6.0)) * (z < surface))[:, None]
    return colors * (1 - fog) + DEEP * fog


def body(surface):
    """Corners of the water: a prism between the surface, the beach and the sides of the box."""
    shore = min(y0 + (surface - FRONT) / SLOPE, y1)
    edge = [(y0, FRONT), (y0, surface), (shore, surface), (shore, min(surface, ground(shore)))]
    return np.array([[x, y, z] for x in (x0, x1) for y, z in edge])


scene = Scene((1280, 540), ao_radius=1.5)
paint, move = painter(scene, path[0])
paint_beach, _ = painter(scene, pos[n:])
(x0, y0), (x1, y1) = LOW, HIGH
under = np.array([[x, y, ground(y) - CRUST - 0.5] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
scene.mesh(under, [[0, 1, 2], [0, 2, 3]], rgb(BG), flat=True)
faces = [[1, 5, 6], [1, 6, 2], [0, 4, 5], [0, 5, 1], [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [3, 2, 6], [3, 6, 7]]
sea = scene.mesh(body(water[0]), faces, SEA, opacity=0.3)
target = np.array([6.0, -24.0, ground(0.0) + 17.0])
azimuth, elevation = np.radians(-22.0), np.radians(16.0)
eye = 620.0 * np.array([np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])
scene.camera(target + eye, target, angle=12.5)
# A grain is drawn where it was when it last moved by 0.1 grain diameters (0.4 pixels). Then the grains at rest
# give the same pixels in each frame, and the file is small.
frames, shown = [], path[0].copy()
for p, surface in zip(path, water):
    moved = np.linalg.norm(p - shown, axis=1) > 0.1
    shown[moved] = p[moved]
    move(shown)
    paint(sunk(colors, shown[:, 2], surface))
    paint_beach(sunk(dim, pos[n:, 2], surface))
    sea(body(surface))
    frames.append(scene.frame())
save("tide", *one_shot(frames, ms=55, hold_start=900, hold_end=2500), max_mb=4.2, corner=10)
