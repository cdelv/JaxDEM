# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Check ``common.shell`` against the deformable particle model.

The script strains and bends a flat sheet() lattice, reads the energy of the model,
and compares the moduli of the lattice with the moduli that went into ``shell``.
Run it on the CPU: ``JAX_PLATFORMS=cpu python demos/check_shell.py``.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jaxdem as jdem  # noqa: E402
from common import sheet, shell  # noqa: E402
from jaxdem.bonded_forces import DeformableParticleModel  # noqa: E402

NX = 80
xy, triangles, edges, hinges, _ = sheet(NX, round(NX / (np.sqrt(3) / 2)))
xy = xy - xy.mean(0)
flat = np.column_stack([xy, np.zeros(len(xy))])
area = len(triangles) * np.sqrt(3) / 4
hinge_area = len(hinges) / (2 * np.sqrt(3))  # the part of the area that has hinges


def energy(pos, **stiffness):
    model = DeformableParticleModel.Create(
        vertices=flat, elements=triangles, edges=edges, element_adjacency=hinges, **stiffness
    )
    state = jdem.State.create(pos=jnp.asarray(pos), rad=jnp.full(len(pos), 0.5), mass=jnp.ones(len(pos)))
    system = jdem.System.create(state.shape, bonded_force_model=model)
    return {k: float(v) for k, v in model.compute_potential_energy_w_aux(state.pos, state, system)[1].items()}


stretch, poisson, bend = 5.0, 0.3, 0.4
el, em, eb = shell(stretch, poisson, bend)

# In the plane, the energy for each unit of area is mu eps:eps + lam / 2 (tr eps)^2.
e = 1e-4
density = lambda eps: sum(energy(flat + np.column_stack([xy @ np.asarray(eps).T, 0 * xy[:, 0]]), el=el, em=em).values()) / area  # noqa: E731
mu = density([[0, e], [e, 0]]) / (2 * e**2)
lam = 2 * (density([[e, 0], [0, 0]]) / e**2 - mu)
got_stretch, got_poisson = 4 * mu * (lam + mu) / (lam + 2 * mu), lam / (lam + 2 * mu)

# Out of the plane, with curvature 1/rho: kappa / 2 on a cylinder, 2 kappa + kappa_G on a sphere.
rho = 2000.0
x, y = xy.T
shapes = {
    "cylinder": np.column_stack([rho * np.sin(x / rho), y, rho * (1 - np.cos(x / rho))]),
    "sphere": np.column_stack([x, y, rho - np.sqrt(rho**2 - x**2 - y**2)]),
}
bending = {k: energy(p, eb=eb)["E_bending"] / hinge_area * rho**2 for k, p in shapes.items()}
got_bend = 2 * bending["cylinder"]
gauss = (bending["sphere"] - 2 * got_bend) / got_bend

print(f"el = {el:.4f}, em = {em:.4f}, eb = {eb:.4f}")
print(f"stretch modulus {got_stretch:.4f} (target {stretch}), Poisson ratio {got_poisson:.4f} (target {poisson})")
print(f"bending rigidity {got_bend:.4f} (target {bend}), Gaussian rigidity {gauss:.3f} of it (a plate: {poisson - 1:.1f})")
assert abs(got_stretch / stretch - 1) < 0.02 and abs(got_poisson - poisson) < 0.01, "in-plane moduli"
assert abs(got_bend / bend - 1) < 0.01 and abs(gauss + 4 / 3) < 0.01, "bending moduli"
print("ok")
