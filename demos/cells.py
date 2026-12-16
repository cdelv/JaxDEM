# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A crowded sheet of crawling cells.

Each cell is one deformable particle: a ring of nodes that resists changes of
its area, its perimeter and its curvature. The Vicsek rule gives each cell a
direction, and its neighbors push back.
"""

import time

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, PolyCollection

import jaxdem as jdem
from common import BG, save, steady_loop
from vicsek import heading_colors

NX, NY, NODES, RIM, SIZE = 16, 12, 30, 0.13, (640, 480)
PACKING, V0, DT, WARM, STRIDE, PERIOD, FADE = 0.95, 0.25, 0.01, 30_000, 100, 120, 16

cells = NX * NY
rng = np.random.default_rng(0)
angle = 2 * np.pi * np.arange(NODES) / NODES
circle = np.stack([np.cos(angle), np.sin(angle)], -1)
size = rng.uniform(0.85, 1.15, cells)
pitch = 2.1 * (1.15 + RIM)  # the sheet starts dilute, without contacts
corner = np.stack(np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij"), -1).reshape(-1, 2)
nodes = ((corner[:, None] + 0.5) * pitch + size[:, None, None] * circle).reshape(-1, 2)
first = NODES * np.arange(cells)[:, None]
here, ahead, behind = ((first + (np.arange(NODES) + k) % NODES).ravel() for k in (0, 1, -1))
label = jnp.repeat(jnp.arange(cells), NODES)
bonds = jdem.BondedForceModel.create(
    "deformableparticlemodel",
    vertices=nodes,
    elements=np.stack([here, ahead], -1),
    elements_id=np.asarray(label),
    element_adjacency=np.stack([behind, here], -1),
    element_adjacency_edges=np.stack([here, here], -1),
    # A perimeter 8% longer than a circle needs lets the cells press into polygons.
    initial_element_measures=1.08 * np.linalg.norm(nodes[ahead] - nodes[here], axis=1),
    em=2.0,
    ec=np.full(cells, 20.0),
    eb=0.02,
)
course = rng.uniform(0, 2 * np.pi, cells)

t0 = time.time()
state = jdem.State.create(
    pos=jnp.asarray(nodes + rng.normal(0, 1e-3, nodes.shape)),
    vel=jnp.asarray(V0 * np.repeat(np.stack([np.cos(course), np.sin(course)], -1), NODES, 0)),
    rad=jnp.full(len(nodes), RIM),
    bond_id=jnp.asarray(np.stack([behind, ahead], -1)),
)
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=40.0, poisson=0.5, density=1.0)]),
    bonded_force_model=bonds,
    linear_integrator_type="vicsek_intrinsic",
    linear_integrator_kw={
        "neighbor_radius": 0.6, "v0": V0, "eta": 0.4, "group_id": label, "additive": True, "update_every": 50,
    },
    rotation_integrator_type=None,
    minimizer=jdem.fire,
    minimizer_kw={"dt": 0.01},
    domain_type="periodic",
    domain_kw={"box_size": pitch * jnp.array([NX, NY], float)},
    collider_type="cell_list",
    collider_kw={"state": state, "cell_size": 0.6},
)


def covered(state, system):
    """Part of the box that the cells and the rim of their nodes cover."""
    pos = np.asarray(state.pos)
    edge = pos[ahead] - pos[here]
    inner = 0.5 * np.sum(pos[here, 0] * pos[ahead, 1] - pos[here, 1] * pos[ahead, 0])
    return (inner + RIM * np.linalg.norm(edge, axis=1).sum()) / float(jnp.prod(system.domain.box_size))


@jax.jit
def squeeze(state, system, scale):
    state, system = system.domain.resize(state, system, system.domain.box_size * scale, label)
    result = jdem.System.minimize(state, system, max_steps=10_000, force_tol=1e-3)
    return result.state, result.system


while (now := covered(state, system)) < PACKING - 1e-3:
    state, system = squeeze(state, system, float(np.sqrt(now / min(now + 0.005, PACKING))))
pressed = time.time() - t0
state, system = jdem.System.initialize(state, system)
state, system = jdem.System.step(state, system, n=WARM)
state, system, pos = jdem.System.trajectory_rollout(
    state, system, n=PERIOD + FADE, stride=STRIDE, save_fn=lambda st, sy: st.pos
)
ring = np.asarray(pos).reshape(PERIOD + FADE, cells, NODES, 2)
wall_time = time.time() - t0
assert not bool(system.search_overflow)
# The same steps again, without the compilation.
t0 = time.time()
jax.block_until_ready(jdem.System.step(state, system, n=WARM)[0].pos_c)
rate = len(nodes) * WARM / (time.time() - t0)
print(
    f"{cells} cells of {NODES} nodes, packing {now:.3f}, {WARM + (PERIOD + FADE) * STRIDE:,} steps in "
    f"{wall_time - pressed:.0f} s after {pressed:.0f} s of compression, with compilation, "
    f"{rate / 1e6:.0f} million particle-steps/s after it"
)

box = np.asarray(system.domain.box_size)
center = ring.mean(2)
out = ring - center[:, :, None]
outline = ring + RIM * out / np.linalg.norm(out, axis=-1, keepdims=True)  # add the rim of the nodes
shift = np.array([(i, j) for i in (0, -1, 1) for j in (0, -1, 1)]) * box
fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=200, facecolor=BG)
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, box[0]), ylim=(0, box[1]))
ax.axis("off")
frames = []
for f in range(PERIOD + FADE):
    for artist in list(ax.collections):
        artist.remove()
    a, b = max(f - 3, 0), min(f + 3, PERIOD + FADE - 1)
    fill = heading_colors(center[b] - center[a]) / 255  # the direction of travel
    home = box * np.floor(center[f] / box)
    shapes = (outline[f] - home[:, None] + shift[:, None, None]).reshape(-1, NODES, 2)
    middle = (center[f] - home + shift[:, None]).reshape(-1, 2)
    many = np.tile(fill, (9, 1))
    ax.add_collection(PolyCollection(shapes, facecolors=0.82 * many, edgecolors=many, linewidths=1.6, joinstyle="round"))
    dot = np.full(len(middle), 0.62)
    ax.add_collection(
        EllipseCollection(dot, dot, 0, units="xy", offsets=middle, transOffset=ax.transData, facecolors=0.45 * many, linewidths=0)
    )
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    frames.append(pixels.reshape(SIZE[1], 2, SIZE[0], 2, 3).mean((1, 3)).astype(np.uint8))
save("cells", *steady_loop(frames, period=PERIOD, fade=FADE), max_mb=3.5)
