# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A core of granite breaks in a press: the bonded-particle model with four minerals.

The rock is a dense packing of spheres, and cement holds each pair of spheres
that touch. This is the bonded-particle model of Potyondy and Cundall (Int. J.
Rock Mech. Min. Sci. 41, 1329, 2004). A contact has two laws that add up. The
first is friction between the two spheres (``cundallstrack``). The second is
the cement: the parallel bond ``Bond`` below, a short elastic cylinder that
carries a force and a moment and that breaks when its largest tensile stress or
its largest shear stress reaches its strength. A broken bond is a crack.
JaxDEM has no parallel bond, so ``Bond`` is a custom law. It keeps its state
in the history that the collider has for each contact.

The species of a sphere is its mineral: quartz, K-feldspar, plagioclase or
biotite, as in the grain-based models of granite. The mineral grains are the
cells of a Voronoi tessellation. The ``ForceRouter`` holds one bond strength
for each pair of minerals, the table ``STRENGTH``. Cement inside quartz is the
strongest, biotite is weak, and a boundary between two minerals is weaker than
the two minerals.

Values from the literature. The density, the Young's modulus and the Poisson
ratio of each mineral are those of Table 1 of Farahmand and Diederichs
(GeoQuebec 2015), who take them from Bass (1995) and Mavko et al. (2003). The
mineral fractions (40% K-feldspar, 30% quartz, 20% plagioclase, 10% biotite)
are those of Lac du Bonnet granite (Lan, Martin and Hu, J. Geophys. Res. 115,
B01202, 2010). Its grains are 3 to 4 mm wide; the seeds of the cells here are
4 mm apart.

Our choices. The ratios between the strengths in ``STRENGTH``, the friction
(0.5), the sizes of the spheres (0.75 to 1.245 mm), the radius of the cement
(that of the smaller sphere) and the local damping (0.7). The order of the
strengths is that of the calibrated interfaces of Farahmand and Diederichs
(Table 3: two grains of one mineral 35 to 37 MPa, two minerals 28 to 32 MPa,
a boundary of biotite 11 to 25 MPa), but their grains do not break.

Calibration. As in each bonded-particle model, two numbers are fitted to the
laboratory test: ``STIFF``, one factor on the Young's modulus of the four
minerals, and ``STRONG``, one factor on the table ``STRENGTH``. The targets
are the Young's modulus (69 GPa) and the compressive strength (200 to 216 MPa)
of Lac du Bonnet granite (Table 4 of Farahmand and Diederichs, from Martin
1993; Table 1 of Wang and Tonon, Int. J. Rock Mech. Min. Sci. 46, 1124, 2009).
Nothing else is fitted.

The test. The spheres settle in a mold, and the script cuts the core out of
the block: 40 mm wide and 80 mm long. The spheres in the 1.5 mm at each end
move with the platens, as if glue held the ends. The platens close at 0.36 m/s:
the strain rate is 4.7 /s, and the test lasts milliseconds, so gravity does
nothing. A real test is hundreds of thousands of times slower.

Speed and precision. In double precision, half of the speed decreases the
strength of a smaller core (34 mm by 56 mm) by 1.6%, and the modulus does not
change. This script runs in single precision, which is at its limit for a
solid this stiff. The bond adds up the shear from the velocities, and a
position in single precision does not follow a small velocity. At half of this
strain rate the strength in single precision is about 12% too low, and it
falls more at lower rates. Do not make the press slower without
``jax_enable_x64``. At this speed the same core in double precision fails at
212 MPa (209 MPa here), and its first cracks come at 54% of the strength (41%
here).

Simplifications. Two grains of the same mineral that touch are one grain. All
the bonds of one pair of minerals have the same strength. The spheres are
1 mm wide: a mineral grain has about 100 of them.

``python granite.py --draw`` draws the animation again from the saved frames.
"""

import dataclasses
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

import jaxdem as jdem
from common import FRAMES, SLATE, STEEL, Scene, font_path, hcp, load, one_shot, rgb, save, snapshot

D, G = 1e-3, 9.81  # mean diameter of a sphere (m), gravity for the mold (m/s^2)
DMIN, DMAX = 0.75, 1.245  # smallest and largest diameter, in units of D
RADIUS, HEIGHT = 20.0, 80.0  # the core, in units of D
GRAIN = 4.0  # distance between the seeds of the mineral grains, in units of D
GRIP = 1.5  # thickness of the layer at each end that moves with the platen, in units of D
SPEED, DT, DAMPING = 0.18, 3e-8, 0.7  # speed of each platen (m/s), time step (s), local damping
CHUNK, FRAME, COUNT = 300, 2, 125  # time steps between two samples, samples between two frames, frames
LOG = FRAMES / "granite" / "log.npz"
rng = np.random.default_rng(0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(slots=True)
class Bond(jdem.ForceModel):
    """Parallel bond of Potyondy and Cundall (2004), in 3D. Two spheres that touch at the first step get one. None forms later."""
    strength: float = 200e6  # tensile strength and shear strength of the cement (Pa)
    supports_sorted_order = True
    history_shape = lambda self, dim: (8,)  # status, gap at the first step, shear displacement (3), relative rotation (3)
    search_radii = lambda self, state, system: 1.001 * state.rad  # two spheres touch if the gap is below 0.1% of the two radii
    @staticmethod
    def force(i, j, pos, state, system, history, *, advance_history=True, quasistatic=False):
        law, mat, dt, first = system.force_model, system.mat_table, system.dt * advance_history, system.step_count <= 1
        dot, norm = (lambda a, b: jnp.sum(a * b, -1, keepdims=True)), (lambda a: jnp.linalg.norm(a, axis=-1, keepdims=True))
        ri, rj, mi, mj, wi, wj = state.rad[i][..., None], state.rad[j][..., None], state.mat_id[i], state.mat_id[j], state.ang_vel[i], state.ang_vel[j]
        rij, dv, same = pos[i] - pos[j], state.vel[i] - state.vel[j], (i == j)[..., None]
        r = norm(rij) + same
        n, gap, R = rij / r, r - ri - rj, jnp.minimum(ri, rj)  # the cement is a cylinder of radius R in the gap
        slide = dv - jnp.cross((ri + gap / 2) * wi + (rj + gap / 2) * wj, n)  # at the middle of the gap
        turn = jnp.cross(n, dv) / r + 0.5 * dot(wi + wj, n) * n  # rotation rate of the pair
        status = jnp.where(first, 1.0 * ((gap < 0.001 * (ri + rj)) & ~same), history[..., 0:1])  # 1: bonded
        rest = jnp.where(first, gap, history[..., 1:2])
        u, angle = (h + (jnp.cross(turn, h) + rate) * dt for h, rate in ((history[..., 2:5], slide), (history[..., 5:8], wi - wj)))
        u, twist = u - dot(u, n) * n, dot(angle, n)
        kn, ks = (1 / (ri / m[mi][..., None] + rj / m[mj][..., None]) for m in (mat.young, mat.young / (2 + 2 * mat.poisson)))  # stiffness for each area
        pulled = kn * (gap - rest + R * norm(angle - twist * n)) >= law.strength  # largest tensile stress in the cement
        sheared = ks * (norm(u) + R * jnp.abs(twist)) >= law.strength  # largest shear stress
        status = jnp.where(status > 0, 1.0 - 2.0 * pulled - 3.0 * (sheared & ~pulled), status)  # -1: broke in tension, -2: in shear
        force = -jnp.pi * R**2 * (kn * (gap - rest) * n + ks * u) * (status > 0)
        moment = -jnp.pi * R**4 / 4 * (2 * ks * twist * n + kn * (angle - twist * n)) * (status > 0)
        return force, moment - (ri + gap / 2) * jnp.cross(n, force), jnp.concatenate([status, rest, u, angle], -1)


# Four minerals: density (kg/m^3), Young's modulus (Pa), Poisson ratio (Farahmand and Diederichs 2015), volume fraction (Lan et al. 2010).
QUARTZ, FELDSPAR, PLAGIOCLASE, BIOTITE = range(4)
NAMES = ("quartz", "K-feldspar", "plagioclase", "biotite")
MINERALS = ((2650.0, 94.5e9, 0.08, 0.3), (2560.0, 69.8e9, 0.28, 0.4), (2630.0, 88.1e9, 0.26, 0.2), (3050.0, 33.8e9, 0.36, 0.1))
# The strength of the cement for each pair of minerals (MPa): rows and columns are quartz, K-feldspar, plagioclase, biotite.
STRENGTH = [[300, 120, 120, 60], [120, 240, 120, 60], [120, 120, 240, 60], [60, 60, 60, 120]]
STIFF, STRONG = 1.29, 1.08  # the calibration: one factor on the four moduli and one on the table of strengths
table = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", density=rho, young=STIFF * young, poisson=nu, mu=0.5, e=1.0) for rho, young, nu, _ in MINERALS]
)
contact = jdem.ForceModel.create("cundallstrack")
router = jdem.ForceRouter.from_dict(
    S=4,
    mapping={(a, b): jdem.LawCombiner(laws=(contact, Bond(strength=STRONG * 1e6 * STRENGTH[a][b]))) for a in range(4) for b in range(a, 4)},
)
WIDTH = 14  # numbers in the history of one pair of minerals: 6 of the contact law, then 8 of the bond
ROW = 40  # more than the neighbors of one sphere

MOLD = {}


def mold(pos, state, system):
    """The walls and the floor of the mold push back in proportion to the overlap. Drag takes the energy out."""
    rad = state.rad[:, None]
    push = jnp.maximum(MOLD["low"] + rad - pos, 0.0) - jnp.maximum(pos + rad - MOLD["high"], 0.0)
    return MOLD["stiff"] * rad * push - 25.0 * state.vel * state.mass[:, None], jnp.zeros_like(state.torque)


def pack(sx, sy, sz):
    """Settle a block of spheres in a mold. Return the centers and the radii in units of D, with the floor at z = 0.

    Soft spheres without friction settle under gravity. The overlap at the base is about 1% of a
    diameter. Then gravity falls slowly to 1/300, and the overlaps fall with it.
    """
    space = 1.26  # no two spheres of the lattice overlap
    lattice = space * hcp(int(sx / space), int(sy / (space * 0.866)), int(sz / 0.59) + 1)
    lattice += [0.63 + 0.5 * (sx - space * int(sx / space)), 0.63, 0.63]
    lattice = lattice[(lattice[:, 0] < sx - 0.63) & (lattice[:, 1] < sy - 0.63)]
    lattice += rng.uniform(-0.005, 0.005, lattice.shape)
    rad = rng.uniform(DMIN / 2, DMAX / 2, len(lattice))
    origin = np.array([sx / 2, sy / 2, lattice[:, 2].max() / 2])  # the middle of the lattice, for the best precision
    young = 80 * 0.63 * 2650.0 * G * sz * D
    soft = jdem.MaterialTable.from_materials([jdem.Material.create("elasticfrict", density=2650.0, young=young, poisson=0.25, mu=0.0, e=0.3)])
    dt = np.pi * np.sqrt(0.5 * 2650.0 * 4 / 3 * np.pi * (DMIN / 2 * D) ** 3 / (young * DMIN / 2 * D)) / 20
    MOLD.update(low=jnp.asarray(-origin * D, jnp.float32), high=jnp.asarray([sx / 2 * D, sy / 2 * D, 1.0], jnp.float32), stiff=2 * young)
    state = jdem.State.create(pos=jnp.asarray((lattice - origin) * D, jnp.float32), rad=jnp.asarray(rad * D, jnp.float32), mat_table=soft, only_spheres=True)
    system = jdem.System.create(
        state=state,
        dt=dt,
        mat_table=soft,
        force_model=contact,
        domain_type="free",
        collider_type="neighbor_list",
        collider_kw={"cutoff": DMAX * D, "skin": 0.12 * D, "max_neighbors": 13, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": (mold,)},
    )
    state, system = jdem.System.initialize(state, system)
    period = round(53 * sz)  # time steps of the slowest vibration of the block, about
    settle, ramp, hold = 7 * period, 6 * period, 2 * period
    for step in range(0, settle + ramp + hold, 500):
        g = G * 300.0 ** -min(max(step - settle, 0) / ramp, 1.0)
        system = dataclasses.replace(system, force_manager=dataclasses.replace(system.force_manager, gravity=jnp.array([0.0, 0.0, -g], jnp.float32)))
        state, system = jdem.System.step_dynamic(state, system, n=500)
        system.check_overflow()
    return np.asarray(state.pos) / D + origin, np.asarray(state.rad) / D, settle + ramp + hold


def simulate():
    """Make the core, run the test, and save the frames and the record of the test."""
    # The core: a cylinder cut out of the settled block, 3 D from the walls and from the floor.
    t0 = time.time()
    side = 2 * RADIUS + 6
    block, rad, mold_steps = pack(side, side, HEIGHT + 6)
    packed = time.time() - t0
    block = block - [side / 2, side / 2, 3 + HEIGHT / 2]
    pairs = cKDTree(block).query_pairs(DMAX, output_type="ndarray")
    overlap = rad[pairs[:, 0]] + rad[pairs[:, 1]] - np.linalg.norm(block[pairs[:, 0]] - block[pairs[:, 1]], axis=1)
    inner = (np.abs(block[:, :2]).max(1) < side / 2 - 3) & (np.abs(block[:, 2]) < HEIGHT / 2)
    print(
        f"mold: {len(block):,} spheres, {mold_steps:,} steps in {packed:.0f} s (with compilation), top of the block {np.sort(block[:, 2])[-20] - HEIGHT / 2:.1f} D above the core, "
        f"packing fraction {np.sum(4 / 3 * np.pi * rad[inner] ** 3) / ((side - 6) ** 2 * HEIGHT):.3f}, "
        f"{2 * np.sum(overlap > 0) / len(block):.2f} contacts for each sphere, overlap: median {np.median(overlap[overlap > 0]):.1e} D, largest {overlap.max():.1e} D",
        flush=True,
    )
    keep = (np.hypot(block[:, 0], block[:, 1]) < RADIUS) & (np.abs(block[:, 2]) < HEIGHT / 2)
    p, rad = block[keep], rad[keep]
    n = len(p)

    # The mineral grains: the cells of a Voronoi tessellation. Each seed has one mineral.
    seeds = rng.uniform(-1, 1, (round(8 * (RADIUS + GRAIN) ** 2 * (HEIGHT / 2 + GRAIN) / GRAIN**3), 3)) * [RADIUS + GRAIN, RADIUS + GRAIN, HEIGHT / 2 + GRAIN]
    mineral = rng.choice(4, len(seeds), p=[m[3] for m in MINERALS])[cKDTree(seeds).query(p)[1]]
    grip = np.abs(p[:, 2]) > HEIGHT / 2 - GRIP
    length, area = (HEIGHT - 2 * GRIP) * D, np.pi * (RADIUS * D) ** 2  # between the two grips; of the section
    way = -np.sign(p[:, 2])  # the platens close
    state = jdem.State.create(
        pos=jnp.asarray(p * D, jnp.float32),
        rad=jnp.asarray(rad * D, jnp.float32),
        vel=jnp.asarray(np.outer(way * grip * SPEED, [0, 0, 1]), jnp.float32),
        mat_id=jnp.asarray(mineral),
        species_id=jnp.asarray(mineral),
        fixed=jnp.asarray(grip),
        mat_table=table,
        only_spheres=True,
    )
    start, held, sign = jnp.asarray(p[:, 2] * D, jnp.float32), jnp.asarray(grip), jnp.asarray(way, jnp.float32)
    flat, belt = jnp.asarray(p[:, :2] * D, jnp.float32), jnp.asarray((np.abs(p[:, 2]) < HEIGHT / 6) & (np.hypot(p[:, 0], p[:, 1]) > RADIUS / 2))

    def platens(state, system):
        """The spheres at the two ends move with the platens. The step count gives their place, so rounding does not add up."""
        z = jnp.where(held, start + sign * SPEED * system.dt * (system.step_count - 1), state.pos_c[:, 2])
        return dataclasses.replace(state, pos_c=state.pos_c.at[:, 2].set(z)), system

    def damping(pos, state, system):
        """Local damping of Cundall: a force against the motion of each sphere, a fraction of the net force on it."""
        free = ~state.fixed[:, None]
        return -DAMPING * jnp.abs(state.force) * jnp.sign(state.vel) * free, -DAMPING * jnp.abs(state.torque) * jnp.sign(state.ang_vel) * free

    system = jdem.System.create(
        state=state,
        dt=DT,
        mat_table=table,
        force_model=router,
        domain_type="free",
        collider_type="neighbor_list",
        collider_kw={"cutoff": 1.001 * DMAX * D, "skin": 0.12 * D, "max_neighbors": 13, "secondary_collider_type": "cell_list"},
        force_manager_kw={"force_functions": (damping,)},
        user_pre_step_actions=platens,
    )
    state, system = jdem.System.initialize(state, system)

    @jax.jit
    def slots(state, system):
        """The two spheres and the status of the bond of each slot of the neighbor list. 0: no bond."""
        col = system.collider
        j = col.neighbor_list
        i = jnp.clip(jnp.searchsorted(col.row_offsets, jnp.arange(j.size), side="right") - 1, 0, state.N - 1)
        a, b = state.species_id[i], state.species_id[jnp.maximum(j, 0)]
        a, b = jnp.minimum(a, b), jnp.maximum(a, b)
        entry = a * (2 * 4 - 1 - a) // 2 + b  # the place of the pair of species in the history of the router
        status = jnp.take_along_axis(col.history, (entry * WIDTH + 6)[:, None], 1)[:, 0]
        return i, j, jnp.where(j >= 0, status, 0.0).astype(jnp.int8)

    @jax.jit
    def bond_status(state, system, i, j):
        """The status of the bond of each pair (i, j). 0: the pair left the neighbor list."""
        col = system.collider
        slot = col.row_offsets[i][:, None] + jnp.arange(ROW)
        hit = (slot < col.row_offsets[i + 1][:, None]) & (col.neighbor_list[jnp.minimum(slot, col.neighbor_list.size - 1)] == j[:, None])
        return jnp.where(hit.any(1), slots(state, system)[2][jnp.sum(hit * slot, 1)], 0)

    @jax.jit
    def probe(state, system):
        """Force on the two platens, kinetic energy, lateral strain of the middle third, pairs in the neighbor list, longest row."""
        fz, free = state.force[:, 2], ~state.fixed
        lateral = jnp.sum(belt * jnp.sum((state.pos[:, :2] - flat) * flat, 1)) / jnp.sum(belt * jnp.sum(flat**2, 1))
        col = system.collider
        return jnp.stack([
            jnp.sum(fz * held * (sign < 0)), -jnp.sum(fz * held * (sign > 0)), 0.5 * jnp.sum(free * state.mass * jnp.sum(state.vel**2, 1)),
            lateral, jnp.sum(col.neighbor_list >= 0) / col.neighbor_list.size, jnp.max(jnp.diff(col.row_offsets)) * 1.0,
        ])

    # The first step makes the bonds. Then the list of the bonds is fixed.
    t0 = time.time()
    state, system = jdem.System.step_dynamic(state, system, n=1)
    i, j, status = (np.asarray(x) for x in slots(state, system))
    born = (status == 1) & (i < j)
    bi, bj = i[born], j[born]
    per_sphere = np.bincount(np.concatenate([bi, bj]), minlength=n)
    m_min = min(m[0] for m in MINERALS) * 4 / 3 * np.pi * (DMIN / 2 * D) ** 3
    k_max = (1 + np.pi / 2) * STIFF * max(m[1] for m in MINERALS) * DMIN / 2 * D  # contact and cement of the smallest pair of quartz
    print(
        f"core: {n:,} spheres, {len(bi):,} bonds, {2 * len(bi) / n:.2f} for each sphere, {np.mean(per_sphere < 3) * 100:.1f}% of the spheres have fewer than 3; "
        f"minerals {' '.join(f'{NAMES[m]} {np.mean(mineral == m) * 100:.0f}%' for m in range(4))}; {int(grip.sum()):,} spheres on the platens; "
        f"dt = {DT:.1e} s, {DT / np.sqrt(m_min / k_max):.2f} of sqrt(m/k) of the smallest sphere; strain rate {2 * SPEED / length:.1f} /s",
        flush=True,
    )
    ib, jb = jnp.asarray(bi), jnp.asarray(bj)
    broke_at, mode = np.full(len(bi), -1), np.zeros(len(bi), np.int8)  # the sample at which a bond broke, and how
    record, overflow, clock = [np.asarray(probe(state, system))], False, []
    with jdem.VTKWriter(directory=FRAMES / "granite", writers=["spheres"], clean=True) as writer:
        writer.save(*snapshot(state, system))
        for sample in range(1, FRAME * COUNT + 1):
            state, system = jdem.System.step_dynamic(state, system, n=CHUNK)
            record.append(np.asarray(probe(state, system)))
            status = np.asarray(bond_status(state, system, ib, jb))
            new = (status != 1) & (broke_at < 0)
            broke_at[new] = sample
            mode = np.where((mode == 0) & (status < 0), status, mode)
            overflow |= bool(system.collider.overflow) | bool(system.search_overflow)  # the system keeps the flag of each step
            if sample % FRAME == 0:
                writer.save(*snapshot(state, system))
            clock.append(time.time())
            if sample <= 4:  # the first sample has the compilation
                print(f"sample {sample}: {clock[-1] - ([t0] + clock)[-2]:.2f} s", flush=True)
    wall, steps = time.time() - t0, CHUNK * FRAME * COUNT
    steady = n * CHUNK * (len(clock) - 1) / (clock[-1] - clock[0])  # particle-steps for each second after the first sample
    record = np.array(record)
    strain = 2 * SPEED * DT * (1 + CHUNK * np.arange(len(record))) / length
    top, bottom, lateral = record[:, 0] / area, record[:, 1] / area, record[:, 3]
    stress = (top + bottom) / 2
    np.savez(LOG, p=p, rad=rad, mineral=mineral, bi=bi, bj=bj, broke_at=broke_at, mode=mode, strain=strain, stress=stress, lateral=lateral, n=n, steps=steps, wall=wall, steady=steady)
    print(
        f"{steps:,} steps of {n:,} spheres in {wall:.0f} s (with compilation): {n * steps / wall / 1e6:.1f} million particle-steps/s, {steady / 1e6:.1f} after the first sample; "
        f"{int(system.collider.n_build_times):,} neighbor-list builds; overflow at any step: {overflow}; "
        f"the neighbor list was at most {record[:, 4].max() * 100:.0f}% full, and the longest row had {record[:, 5].max():.0f} neighbors; "
        f"the two platens differ by at most {np.abs(top - bottom)[: stress.argmax() + 1].max() / 1e6:.2f} MPa before the peak; "
        f"stress at the first step {stress[0] / 1e6:.2f} MPa; largest kinetic energy {record[:, 2].max():.3f} J",
        flush=True,
    )
    report(p, mineral, bi, bj, broke_at, mode, strain, stress, lateral)


def report(p, mineral, bi, bj, broke_at, mode, strain, stress, lateral):
    """Print the numbers of the test that have a laboratory value."""
    peak = stress.argmax()
    half = max(np.argmax(stress >= 0.5 * stress[peak]), 2)  # the first sample at half of the strength
    young, poisson = (np.polyfit(strain[: half + 1], y[: half + 1], 1)[0] for y in (stress, lateral))
    broken = broke_at >= 0
    count = np.cumsum(np.bincount(broke_at[broken], minlength=len(stress)))  # broken bonds at each sample
    start = np.argmax(count >= 0.01 * count[peak])  # the cracks start: 1% of the cracks that exist at the peak
    damage = (strain - 2 * lateral)[: peak + 1].argmax()  # the volume stops to decrease
    print(
        f"strength {stress[peak] / 1e6:.1f} MPa at a strain of {strain[peak] * 100:.3f}%; up to half of the strength: Young's modulus {young / 1e9:.1f} GPa, "
        f"Poisson ratio {poisson:.3f}; first broken bond at {stress[np.argmax(count > 0)] / 1e6:.1f} MPa; cracks start (1% of the cracks at the peak) at "
        f"{stress[start] / 1e6:.1f} MPa, {stress[start] / stress[peak] * 100:.0f}% of the strength; the volume is smallest at {stress[damage] / 1e6:.1f} MPa, "
        f"{stress[damage] / stress[peak] * 100:.0f}% of the strength",
        flush=True,
    )
    # A crack along the load: the line between the two centers is more than 60 degrees from the axis. Half of random lines are.
    along = np.abs((p[bi] - p[bj])[:, 2]) < 0.5 * np.linalg.norm(p[bi] - p[bj], axis=1)
    for name, until in (("when the cracks start", start), ("at half of the strength", half), ("at the peak", peak), ("at the end", len(stress))):
        now = broken & (broke_at <= until)
        print(
            f"{name}: {now.mean() * 100:.2f}% of the bonds are broken; {np.mean(mode[now] == -1) * 100:.0f}% in tension, {np.mean(mode[now] == -2) * 100:.0f}% in shear, "
            f"{np.mean(mode[now] == 0) * 100:.1f}% not seen; {along[now].mean() * 100:.0f}% along the load ({along.mean() * 100:.0f}% of all the bonds are)",
            flush=True,
        )
    kind = np.minimum(mineral[bi], mineral[bj]) * 4 + np.maximum(mineral[bi], mineral[bj])
    print("broken bonds of each pair of minerals: when the cracks start / at half of the strength / at the peak / at the end (% of the bonds of the pair); share of the pair in all the bonds", flush=True)
    for a in range(4):
        for b in range(a, 4):
            of = kind == 4 * a + b
            print(f"  {NAMES[a]}-{NAMES[b]}: " + " / ".join(f"{np.mean(broken[of] & (broke_at[of] <= until)) * 100:.1f}" for until in (start, half, peak, len(stress))) + f"; {of.mean() * 100:.1f}%", flush=True)


if "--draw" not in sys.argv:
    simulate()

# Draw the back half of the core, so that the cut shows the inside. Lengths in units of D (1 mm). The press is horizontal in the picture.
log = np.load(LOG)
p0, rad, mineral, bi, bj, broke_at, strain, stress = (log[k] for k in ("p", "rad", "mineral", "bi", "bj", "broke_at", "strain", "stress"))
path = load("granite")[:, :, [2, 1, 0]] / D  # (frames, spheres, 3): the axis of the core, the depth, the height in the picture
show = p0[:, 1] > 0
COLORS = np.array([rgb(STEEL), rgb("#e76f51"), rgb("#f1faee"), rgb("#343a42")])  # quartz, K-feldspar, plagioclase, biotite
CRACK = "#e9c46a"
shade = rng.uniform(0.84, 1.04, (len(p0), 1))
colors = np.clip(COLORS[mineral] * shade, 0, 255).astype(np.uint8)
WIDE, TALL, SCALE = 1280, 500, 8.9  # the picture (pixels), and pixels for one D
TILT = np.radians(14)  # the camera looks down a little
LEFT = -17.8  # the middle of the core, to the left of the middle of the picture, in units of D
scene = Scene((WIDE, TALL), ao_radius=2.5)
move = scene.spheres(path[0][show], rad[show], colors[show])


def cylinder(x0, x1, radius, sides=96):
    """Vertices and faces of a cylinder along x."""
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([np.zeros(sides), radius * np.cos(turn), radius * np.sin(turn)], 1)
    vertices = np.concatenate([ring + [x0, 0, 0], ring + [x1, 0, 0], [[x0, 0, 0], [x1, 0, 0]]])
    k, nxt = np.arange(sides), (np.arange(sides) + 1) % sides
    faces = np.concatenate([
        np.stack([k, nxt, sides + k], 1), np.stack([nxt, sides + nxt, sides + k], 1),
        np.stack([np.full(sides, 2 * sides), nxt, k], 1), np.stack([np.full(sides, 2 * sides + 1), sides + k, sides + nxt], 1),
    ])
    return vertices, faces


plate, faces = cylinder(0.0, 9.6, RADIUS + 6)
moves = [scene.mesh(plate * [side, 1, 1] + [side * HEIGHT / 2, 0, 0], faces, rgb(STEEL)) for side in (-1, 1)]
eye = np.array([0.0, -np.cos(TILT), np.sin(TILT)])
scene.camera(np.array([-LEFT, 0, 0]) + 400 * eye, (-LEFT, 0.0, 0.0), height=TALL / SCALE)
right, up = np.array([1.0, 0, 0]), np.array([0.0, np.sin(TILT), np.cos(TILT)])  # the axes of the picture


def pixels(points):
    """Where the camera puts each point, in pixels."""
    return np.stack([WIDE / 2 + SCALE * (points @ right + LEFT), TALL / 2 - SCALE * (points @ up)], -1)


# The bonds near the cut: only their cracks show on the picture.
near = show[bi] & show[bj] & (np.minimum(p0[bi, 1], p0[bj, 1]) < 1.0)
ci, cj, when, size = bi[near], bj[near], broke_at[near], np.minimum(rad[bi[near]], rad[bj[near]])
font, small = ImageFont.truetype(font_path(), 19), ImageFont.truetype(font_path(), 16)
PLOT = (962, 70, 1236, 290)  # left, top, right, bottom of the plot
FULL = (1.1, 240.0)  # strain (%) and stress (MPa) at the ends of the axes
peak = stress.argmax()


def curve(x, y):
    return [(PLOT[0] + (PLOT[2] - PLOT[0]) * a / FULL[0], PLOT[3] - (PLOT[3] - PLOT[1]) * b / FULL[1]) for a, b in zip(x, y)]


frames = []
for f, q in enumerate(path):
    shift = SPEED * DT * CHUNK * FRAME * f / D
    move(q[show])
    for side, update in zip((-1, 1), moves):
        update(plate * [side, 1, 1] + [side * (HEIGHT / 2 - shift), 0, 0])
    image = Image.fromarray(scene.frame()).convert("RGB")
    over = Image.new("RGBA", (2 * WIDE, 2 * TALL), (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    # A crack is a disc across the bond. The picture shows its edge: a short line across the line of the two centers.
    sample = f * FRAME
    axis = q[ci] - q[cj]
    gap = np.linalg.norm(axis, axis=1)
    axis /= gap[:, None]
    seen = (when >= 0) & (when <= sample) & (gap < 1.25 * (rad[ci] + rad[cj])) & (np.abs(axis[:, 1]) < 0.6)
    middle = pixels(0.5 * (q[ci] + q[cj])[seen])
    across = np.stack([-(axis[seen] @ up), -(axis[seen] @ right)], 1)  # in the picture, at a right angle to the bond
    across *= (SCALE * size[seen] / np.maximum(np.linalg.norm(across, axis=1), 1e-9))[:, None]
    fresh = when[seen] > sample - 2 * FRAME
    for (x, y), (ax, ay), new in zip(2 * middle, 2 * across, fresh):
        draw.line((x - ax, y - ay, x + ax, y + ay), fill="#ffffff" if new else CRACK, width=6 if new else 4)
    image.paste(over.resize((WIDE, TALL), Image.LANCZOS), (0, 0), over.resize((WIDE, TALL), Image.LANCZOS))
    # The stress on the platens against the strain.
    draw = ImageDraw.Draw(image)
    draw.line((PLOT[0], PLOT[1] - 14, PLOT[0], PLOT[3], PLOT[2] + 8, PLOT[3]), fill=SLATE, width=2)
    for value in (100, 200):
        y = PLOT[3] - (PLOT[3] - PLOT[1]) * value / FULL[1]
        draw.line((PLOT[0] - 5, y, PLOT[0], y), fill=SLATE, width=2)
        draw.text((PLOT[0] - 10, y), f"{value}", fill=STEEL, font=small, anchor="rm")
    for value in (0.5, 1.0):
        x = PLOT[0] + (PLOT[2] - PLOT[0]) * value / FULL[0]
        draw.line((x, PLOT[3], x, PLOT[3] + 5), fill=SLATE, width=2)
        draw.text((x, PLOT[3] + 9), f"{value:g}", fill=STEEL, font=small, anchor="mt")
    draw.text((PLOT[0] - 30, PLOT[1] - 44), "stress on the platens (MPa)", fill="#c9d1d9", font=font, anchor="lm")
    draw.text((PLOT[2] + 8, PLOT[3] + 38), "strain (%)", fill=STEEL, font=small, anchor="rm")
    now = sample + 1
    if sample:
        draw.line(curve(strain[:now] * 100, stress[:now] / 1e6), fill="#c9d1d9", width=3, joint="curve")
    (x, y), = curve(strain[sample : sample + 1] * 100, stress[sample : sample + 1] / 1e6)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffffff")
    if sample > peak:
        (x, y), = curve(strain[peak : peak + 1] * 100, stress[peak : peak + 1] / 1e6)
        draw.text((x, y - 12), f"{stress[peak] / 1e6:.0f} MPa", fill="#c9d1d9", font=small, anchor="mb")
    # The minerals, and the share of the bonds that are broken.
    for k, name in enumerate(NAMES):
        x, y = PLOT[0] - 40 + 162 * (k % 2), 372 + 30 * (k // 2)
        draw.rounded_rectangle((x, y - 8, x + 16, y + 8), 3, fill=tuple(COLORS[k]))
        draw.text((x + 24, y), name, fill="#c9d1d9", font=small, anchor="lm")
    x, y = PLOT[0] - 40, 372 + 66
    draw.line((x, y, x + 16, y), fill=CRACK, width=4)
    draw.text((x + 24, y), f"broken bonds: {np.mean((broke_at >= 0) & (broke_at <= sample)) * 100:.0f}%", fill=CRACK, font=small, anchor="lm")
    frames.append(np.asarray(image))
if len(sys.argv) > 2:  # stills for a check: python granite.py --draw out_dir
    for f in (0, COUNT // 3, COUNT // 2, 2 * COUNT // 3, COUNT):
        Image.fromarray(frames[f]).save(f"{sys.argv[2]}/granite_{f:03d}.png")
save("granite", *one_shot(frames, ms=60, hold_start=700, hold_end=2200), max_mb=4.0)
