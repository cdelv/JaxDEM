# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Jam 512 frictionless disks, then show the force network and the softest mode.

The packing is compressed to the jamming point by bisection. The rattlers are
removed, and the Hessian of the contact energy gives the vibrational modes.
The animation moves the disks along the mode with the lowest nonzero frequency.
"""

import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap

import jaxdem as jdem
from common import BG, FRAMES, load, save
from jaxdem.utils import get_contacts, get_sphere_rattler_ids, remove_rattlers
from jaxdem.utils.dynamical_matrix import non_bonded_hessian, zero_mode_mask
from jaxdem.utils.jamming import bisection_jam

N, SIZE, AMPLITUDE = 512, 520, 0.35

rad = jnp.array([0.5] * (N // 2) + [0.7] * (N // 2))
area = jnp.pi * rad**2
box = jnp.sqrt(area.sum() / 0.70)
state = jdem.State.create(
    pos=jax.random.uniform(jax.random.key(0), (N, 2)) * box, rad=rad, mass=jnp.ones(N), volume=area
)
mat = jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=1.0, poisson=0.5, density=1.0)])
system = jdem.System.create(
    state=state,
    dt=0.05,
    mat_table=mat,
    rotation_integrator_type=None,
    minimizer=jdem.fire,
    minimizer_kw={"dt": 0.05},
    domain_type="periodic",
    domain_kw={"box_size": jnp.full(2, box)},
    collider_type="naive",
)
t0 = time.time()
jam = bisection_jam(
    state, system, pe_tol=1e-8, pe_band_factor=4.0, n_jamming_steps=120,
    packing_fraction_increment=0.02, packing_fraction_tolerance=1e-5,
    minimizer_kwargs={"max_steps": 200_000, "force_tol": 1e-8, "torque_tol": 1e-8}, verbose=False,
)
assert bool(jam.converged), (jam.reason, jam.minimizer_reason)
state, system = jam.jammed_state, jam.jammed_system
state, system, rattlers, _ = get_sphere_rattler_ids(state, system)
loose_pos, loose_rad = np.asarray(state.pos[rattlers]), np.asarray(state.rad[rattlers])
state, system = remove_rattlers(state, system, state.clump_id[rattlers])
state, system, contacts = get_contacts(state, system)
state, system, hessian = non_bonded_hessian(state, system)
hessian = np.asarray(hessian)
# The masses are 1, so the Hessian is the dynamical matrix.
values, vectors = np.linalg.eigh((hessian + hessian.T) / 2)
n_zero = int(np.asarray(zero_mode_mask(values)).sum())
seconds = time.time() - t0
pairs = np.asarray(contacts.pair_ids)
once = pairs[:, 0] < pairs[:, 1]
pairs = pairs[once]
force = np.linalg.norm(np.asarray(contacts.forces), axis=-1)[once]
reach = np.asarray(contacts.displacements)[once]
print(
    f"phi_J = {float(jam.packing_fraction):.4f}, {len(rattlers)} rattlers, {len(pairs)} contacts "
    f"(isostatic: {2 * (state.N - 1) + 1}), {n_zero} zero modes, lowest omega^2 = {values[n_zero]:.2e}; "
    f"jam, contacts and modes in {seconds:.0f} s (with compilation)"
)

# Save the packing with the VTK writer, and draw it from the file.
with jdem.VTKWriter(directory=FRAMES / "jamming", writers=["spheres"], clean=True) as writer:
    writer.save(state, system)
pos, rad = load("jamming", also=("rad",))
pos, rad, box = pos[0, :, :2], rad[0], float(system.domain.box_size[0])
mode = vectors[:, n_zero].reshape(-1, 2)
mode *= AMPLITUDE / np.abs(mode).max()
share = np.linalg.norm(mode, axis=1) / AMPLITUDE  # how much each disk moves in the mode
images = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) * box  # periodic copies
heat = LinearSegmentedColormap.from_list("mode", ["#21262d", "#2a9d8f", "#e9c46a", "#f1faee"])
fig = plt.figure(figsize=(SIZE / 100, SIZE / 100), dpi=200, facecolor=BG)
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, box), ylim=(0, box), aspect="equal")
ax.axis("off")


def disks(centers, radii, **style):
    centers = (centers[None] + images[:, None]).reshape(-1, 2)
    size = np.tile(2 * radii, len(images))
    return EllipseCollection(size, size, 0, units="xy", offsets=centers, transOffset=ax.transData, **style)


def draw(phase: float) -> np.ndarray:
    for artist in list(ax.collections):
        artist.remove()
    swing = mode * np.sin(phase)
    ax.add_collection(disks(loose_pos, loose_rad, facecolors="#161b22", edgecolors="#30363d", linewidths=0.6))
    ax.add_collection(
        disks(pos + swing, rad, facecolors=heat(np.tile(share, len(images)) ** 0.7), edgecolors=BG, linewidths=0.6)
    )
    a = pos[pairs[:, 0]] + swing[pairs[:, 0]]
    b = pos[pairs[:, 0]] - reach + swing[pairs[:, 1]]  # nearest periodic copy of the partner
    bonds = np.concatenate([np.stack([a + s, b + s], 1) for s in images])
    width = np.tile(0.9 * force / force.mean(), len(images))
    ax.add_collection(LineCollection(bonds, colors="#e76f51", linewidths=width, capstyle="round", alpha=0.95))
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    return pixels.reshape(SIZE, 2, SIZE, 2, 3).mean((1, 3)).astype(np.uint8)


frames = [draw(2 * np.pi * i / 40) for i in range(40)]
save("jamming", frames, [60] * 40, max_mb=1.6)
