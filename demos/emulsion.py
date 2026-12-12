# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Oil, water and soap in four jars: dissipative particle dynamics (DPD).

A bead is a small volume of liquid. Two beads closer than r_c push each other
with three forces along their line of centers, with the weight w = 1 - r / r_c:

- conservative: a w, a soft repulsion,
- dissipative: -gamma w^2 (e . v_ij), a drag on the speed of approach,
- random: sigma w theta / sqrt(dt), a kick with a new number theta for each
  pair at each step.

The drag and the kicks are the thermostat: sigma^2 = 2 gamma kT. They act on
pairs, so the liquid keeps its momentum and it flows. In JaxDEM each force is
a force law, and a ``LawCombiner`` adds the three. The repulsion a depends on
the two species, and a ``ForceRouter`` holds that table.

All the numbers of the model are from Rekvig et al. (Langmuir 19, 8195, 2003),
who use the weights and the parameters of Groot and Warren (J. Chem. Phys.
107, 4423, 1997). The units: r_c = 1 (the diameter of a bead), kT = 1, and the
mass of a water bead is 1. The number density is 3, gamma = 4.5, sigma = 3 and
the time step is 0.03. The repulsions (their Table 1): 25 for two beads of
water or two of oil, 80 for oil with water, 15 for a soap head with water, 80
for a head with oil, and 35 for two heads. A soap molecule is their smallest
surfactant: a head bonded to one oil bead, its tail, with a spring of
stiffness 100 and length 0.7. In that paper a bead stands for two or three
water molecules.

The four jars start from the same mix: the same beads at the same places. In
each jar, a part of the water beads is soap: 0, 5, 10 or 20% of all beads.
``jax.vmap`` runs the four jars as one batch.

What is not from the paper:

- Gravity, and it is not to scale. An oil bead has 0.75 of the mass of a
  water bead, and gravity is 0.01 kT / r_c for each unit of mass. The
  capillary length, sqrt(tension / (difference of mass density x gravity)),
  is sqrt(3.45 / (0.75 x 0.01)) = 21 bead diameters. For oil and water on
  Earth it is about 4.5 mm (0.05 N/m, 250 kg/m3). So a jar, 32 diameters
  wide, has the balance of gravity and surface tension of a jar 7 mm wide,
  but its beads are molecules. With this gravity, the density of the liquid
  changes by 3% from the lid of a jar to its floor.
- The walls. A jar is periodic in its width and its depth, and it has a floor
  and a lid. Each of the two pushes a bead as a half space of beads that do
  not move: the floor as water, the lid as beads of the species of the bead
  itself, so the lid prefers no liquid. The two have no friction.
- The integrator is the velocity Verlet of JaxDEM. kT is 2 to 3% above 1 at
  this time step.
- The random numbers are uniform, with mean 0 and variance 1. They come from
  an integer hash of the two bead indices and the step number, so the two
  beads of a pair get the same number.

Checks of the pair law in a periodic box without gravity, against the same
paper: water at density 3 has kT = 1.020 and the pressure 23.71 (paper:
23.64). A flat interface of oil and water has the tension 3.61 +- 0.05
(paper: 3.45 +- 0.03, at constant pressure).
"""

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import jaxdem as jdem
from common import FRAMES, SLATE, STEEL, Scene, font_path, load, one_shot, rgb, save, snapshot

W, D, H = 32.0, 16.0, 48.0  # inside of a jar: width, depth and height
RHO, DT, G = 3.0, 0.03, 0.01  # number density, time step, gravity
OIL_PART, SOAP_PART = 0.20, (0.0, 0.05, 0.10, 0.20)  # of all beads: oil, and soap in each jar
SPRING, LENGTH = 100.0, 0.7  # bond of a soap molecule
COUNT, FIRST, LAST = 160, 50, 1200  # frames, steps of the first and of the last stride
rng = np.random.default_rng(0)


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class DPD(jdem.ForceModel):
    """One of the three pair forces of DPD. Its weight is w = 1 - r / r_c, and r_c is the bead diameter."""

    size: float = 25.0  # a, gamma or sigma
    kind: str = jax.tree.static(default="repel")
    supports_sorted_order, has_pair_torque = True, False

    def search_radii(self, state, system):
        return state.rad

    @staticmethod
    def force(i, j, pos, state, system, history, **_):
        law = system.force_model
        rij = system.domain.displacement(pos[i], pos[j], system)
        r = jnp.linalg.norm(rij, axis=-1)
        e = rij / jnp.where(r > 0, r, 1.0)[..., None]
        w = jnp.maximum(1 - r / (state.rad[i] + state.rad[j]), 0.0) * (i != j)  # conservative force: a w
        if law.kind == "drag":  # dissipative force: -gamma w^2 (e . v_ij)
            w = -w * w * jnp.sum(e * (state.vel[i] - state.vel[j]), -1)
        if law.kind == "noise":  # random force: sigma w theta / sqrt(dt). theta is uniform with variance 1,
            x = jnp.uint32(system.step_count) * jnp.uint32(0x9E3779B9)  # from a hash of the pair and the step
            for k in (jnp.minimum(i, j), jnp.maximum(i, j), 0):
                x = x + jnp.uint32(k)
                x = (x ^ (x >> 16)) * jnp.uint32(0x7FEB352D)
                x = (x ^ (x >> 15)) * jnp.uint32(0x846CA68B)
                x = x ^ (x >> 16)
            w = w * (x / 2.0**32 - 0.5) * jnp.sqrt(12 / system.dt)
        return (law.size * w)[..., None] * e, jnp.zeros_like(e), history


# Two materials set the mass of a bead of diameter 1: water 1, oil 0.75 (dodecane: 0.75 g/cm3).
water = jdem.Material(density=6 / jnp.pi)
oil = jdem.Material(density=0.75 * 6 / jnp.pi)
materials = jdem.MaterialTable.from_materials([water, oil])

# Three species. The router holds the repulsion of each pair (Rekvig et al. 2003, Table 1).
WATER, OIL, HEAD = 0, 1, 2
A = {(WATER, WATER): 25.0, (OIL, OIL): 25.0, (HEAD, HEAD): 35.0, (WATER, OIL): 80.0, (WATER, HEAD): 15.0, (OIL, HEAD): 80.0}
repel = jdem.ForceRouter.from_dict(S=3, mapping={pair: DPD(kind="repel", size=a) for pair, a in A.items()})
# F = F_C + F_D + F_R. gamma = 4.5 and sigma = 3, so kT = sigma^2 / (2 gamma) = 1.
dpd = jdem.LawCombiner(laws=(repel, DPD(kind="drag", size=4.5), DPD(kind="noise", size=3.0)))
TABLE = np.zeros((3, 3))  # the same repulsions as a matrix, for the walls
for (p, q), a in A.items():
    TABLE[p, q] = TABLE[q, p] = a

# The mix: the same places in each jar. The oil beads come first, then the water, then the soap molecules (head, tail).
box = np.array([W, D, H + 1.0])  # periodic. The floor and the lid keep the centers between 0.5 and H - 0.5, so no pair acts across the top.
n = int(RHO * W * D * (H - 1))
n_oil, pairs = int(OIL_PART * n), int(max(SOAP_PART) * n / 2)
loose = n - 2 * pairs
low, high = np.array([0.0, 0.0, 0.5]), np.array([W, D, H - 0.5])
heads = rng.uniform(low, high, (pairs, 3))
arm = rng.normal(size=(pairs, 3))
tails = heads + LENGTH * arm / np.linalg.norm(arm, axis=1, keepdims=True)
tails[:, 2] = np.clip(tails[:, 2], low[2], high[2])
start = np.concatenate([rng.uniform(low, high, (loose, 3)), np.stack([heads, tails], 1).reshape(-1, 3)])
HEADS = loose + 2 * np.arange(pairs)
species = np.full((len(SOAP_PART), n), WATER)
species[:, :n_oil] = OIL
for k, part in enumerate(SOAP_PART):  # a jar with less soap has water beads at the places of the other molecules
    species[k, HEADS[: int(part * n / 2)]] = HEAD
    species[k, HEADS[: int(part * n / 2)] + 1] = OIL


def bonds(pos, state, system):
    """The spring between the head and the tail of each soap molecule."""
    d = system.domain.displacement(pos[HEADS], pos[HEADS + 1], system)
    r = jnp.linalg.norm(d, axis=-1, keepdims=True)
    pull = -SPRING * (r - LENGTH) * d / r * (state.species_id[HEADS] == HEAD)[:, None]
    return jnp.zeros_like(pos).at[HEADS].add(pull).at[HEADS + 1].add(-pull), jnp.zeros_like(state.torque)


def walls(pos, state, system):
    """The floor and the lid. Each one pushes a bead as a half space of fixed beads of density RHO does:
    a RHO pi (u^3 / 3 - u^4 / 4), where u = 1 - (distance to the plane of the first fixed beads). The floor is
    water. The lid is made of the species of the bead itself, so it prefers no liquid. A stiff spring stops a
    bead that goes past a plane."""
    own, wet = jnp.asarray(np.diagonal(TABLE))[state.species_id], jnp.asarray(TABLE[WATER])[state.species_id]

    def push(distance):
        u = jnp.clip(1 - distance, 0.0, 1.0)
        return RHO * jnp.pi * (u**3 / 3 - u**4 / 4) + 8 * jnp.maximum(-distance, 0.0)

    up = wet * push(pos[:, 2] - 0.5) - own * push(H - 0.5 - pos[:, 2])
    return jnp.zeros_like(pos).at[:, 2].set(up), jnp.zeros_like(state.torque)


def jar(species):
    """Build one jar. ``jax.vmap`` turns this into a function that builds all of them."""
    state = jdem.State.create(
        pos=jnp.asarray(start, jnp.float32),
        rad=jnp.full(n, 0.5),
        mat_id=(species == OIL).astype(int),
        species_id=species,
        mat_table=materials,
        only_spheres=True,  # no clumps and no facets: JaxDEM skips the rigid-body work
    )
    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=materials,
        force_model=dpd,
        domain_type="periodic",
        domain_kw={"box_size": jnp.asarray(box)},
        collider_type="cell_list",
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": (bonds, walls)},
    )
    return jdem.System.initialize(state, system)


# The film speeds up: the strides grow from FIRST to LAST steps, because the oil and the water part fast and the drops rise slowly.
strides = np.concatenate([[0], np.round(np.geomspace(FIRST, LAST, COUNT - 1)).astype(int)])
t0 = time.time()
states, systems = jax.vmap(jar)(jnp.asarray(species))
with jdem.VTKWriter(directory=FRAMES / "emulsion", writers=["spheres"], clean=True) as writer:
    for k, stride in enumerate(strides):
        if stride:
            states, systems = jdem.System.step_dynamic(states, systems, n=int(stride))
        writer.save(*snapshot(states, systems))  # one folder for each jar
        if k == 1:  # the first frame with time steps has the compilation
            jax.block_until_ready(states.pos)
            t1 = time.time()
    jax.block_until_ready(states.pos)
wall = time.time() - t0
assert not bool(jnp.any(systems.search_overflow | systems.collider.overflow)), "a search of the cell list was not complete"
steps, jars = int(strides.sum()), len(SOAP_PART)
print(
    f"{jars} jars x {n:,} beads, {steps:,} steps in {wall:.0f} s (with compilation): "
    f"{jars * n * int(strides[2:].sum()) / (t0 + wall - t1) / 1e6:.0f} million particle-steps/s after compilation",
    flush=True,
)


def drops(points):
    """Number of oil drops of 30 beads or more, and their mean radius, weighted by volume."""
    near = cKDTree(np.mod(points.astype(float), box), boxsize=box).query_pairs(0.8, output_type="ndarray")
    graph = coo_matrix((np.ones(len(near)), near.T), shape=(len(points), len(points)))
    size = np.bincount(connected_components(graph, directed=False)[1])
    size = size[size >= 30]
    return len(size), np.sum(size * (size / (4 / 3 * np.pi * RHO)) ** (1 / 3)) / max(size.sum(), 1)


# Checks on the frames: the temperature of each species, the density away from the walls, and the drops.
moments, shown = np.cumsum(strides) * DT, (COUNT // 8, COUNT // 2, COUNT - 1)
path = []
for k, part in enumerate(SOAP_PART):
    pos, vel = load("emulsion", batch=k, also=("vel",))
    pos = np.mod(pos, box.astype(np.float32))  # the periodic sides
    path.append(pos)
    mass = np.where(species[k] == OIL, 0.75, 1.0)
    late = slice(COUNT // 4, None)
    kT = [np.mean(mass[species[k] == s, None] * vel[late][:, species[k] == s] ** 2) for s in (WATER, OIL, HEAD) if np.any(species[k] == s)]
    inner = (pos[late, :, 2] > 4) & (pos[late, :, 2] < H - 4)
    bottom, top = (pos[late, :, 2] < H / 4).mean(), (pos[late, :, 2] > 3 * H / 4).mean()
    count = [drops(pos[f][:n_oil]) for f in shown]
    print(
        f"soap {part:.0%}: kT of water, oil" + (", heads " if part else " ") + " ".join(f"{t:.3f}" for t in kT)
        + f"; density {inner.sum(1).mean() / (W * D * (H - 8)):.3f}, lowest quarter over highest quarter {bottom / top:.3f}; "
        + "; ".join(f"t = {moments[f]:.0f}: {c} drops, radius {r:.1f}" for f, (c, r) in zip(shown, count))
        + f"; mean height of the oil {pos[-1][:n_oil, 2].mean() / H:.2f}",
        flush=True,
    )

# Draw the four jars from the front. The water is not drawn: planes of its color make the far beads dim.
WIDE, TALL, TOP, PX, GAP = 1280, 504, 16, 9.0, 3.1  # image, pixels above the jars, pixels for each bead diameter, space between jars
BLUE, YELLOW, WHITE = "#17375a", "#e9c46a", "#f1faee"  # water, oil (the tail of a soap molecule is an oil bead), head of a soap molecule
FOG, EACH, MS = 0.15, 4, 130  # opacity of one plane; the film shows one frame of each EACH, for MS milliseconds
left = (WIDE / PX - jars * W - (jars - 1) * GAP) / 2 + (W + GAP) * np.arange(jars)  # the left side of each jar
wall = np.array([[0.0, 0, 0], [W, 0, 0], [W, 0, H], [0.0, 0, H]])
scene = Scene((WIDE, TALL), ao_radius=1.5)
moves, seen = [], []
for k, x in enumerate(left):
    seen.append(np.flatnonzero(species[k] != WATER))
    colors = np.where((species[k][seen[k]] == HEAD)[:, None], rgb(WHITE), rgb(YELLOW))
    moves.append(scene.spheres(path[k][0][seen[k]] + [x, 0, 0], np.full(len(seen[k]), 0.5), colors, specular=0.1))
    scene.mesh(wall + [x, D, 0], [[0, 1, 2], [0, 2, 3]], rgb(BLUE), flat=True)
    for depth in np.arange(1.0, D, 2.0):
        scene.mesh(wall + [x, depth, 0], [[0, 1, 2], [0, 2, 3]], rgb(BLUE), flat=True, opacity=FOG)
middle = np.array([WIDE / 2 / PX, 0.0, H + TOP / PX - TALL / 2 / PX])
scene.camera(middle - [0, 300, 0], middle, height=TALL / PX)
font, small = ImageFont.truetype(font_path(), 20), ImageFont.truetype(font_path(), 15)
frames = []
for f in sorted({*range(0, COUNT, EACH), COUNT - 1}):
    for k, x in enumerate(left):
        moves[k](path[k][f][seen[k]] + [x, 0, 0])
    image = Image.fromarray(scene.frame())
    draw = ImageDraw.Draw(image)
    for k, (x, part) in enumerate(zip(left, SOAP_PART)):
        count = drops(path[k][f][:n_oil])[0]
        draw.rounded_rectangle((x * PX - 2, TOP - 2, (x + W) * PX + 1, TOP + H * PX + 1), 4, outline=SLATE, width=2)
        draw.text(((x + W / 2) * PX, TOP + H * PX + 19), f"{part:.0%} soap" if part else "no soap", fill="#c9d1d9", font=font, anchor="mm")
        draw.text(((x + W / 2) * PX, TOP + H * PX + 42), f"{count} oil drop{'s' * (count != 1)}" if count else "mixed", fill=STEEL, font=small, anchor="mm")
    frames.append(np.asarray(image))
save("emulsion", *one_shot(frames, ms=MS, hold_start=900, hold_end=2500, fade=4), max_mb=4.0)
