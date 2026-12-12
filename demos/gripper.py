# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A jamming gripper moves a glass marble from one tee to the next.

The gripper is a latex bag of ground coffee below a steel cup (Brown et al.,
PNAS 107, 18809, 2010). The cup presses the loose bag on the marble, and the
grains flow around it. A pump takes the air out of the bag. The grains jam:
the bag is now a solid with the shape of the marble, and it squeezes the
marble. Friction on the marble carries it. The holder sets the marble on the
second tee. When the air comes back, the grains flow again and the bag lets go.

The bag is one deformable particle. Its membrane has the stretch and bend
stiffness of 0.3 mm of latex, and each node is a sphere. The grains, the
table, the tees, the cup and the marble are spheres too. The marble is one
rigid clump, and only contact forces move it. The simulation has no air. The
pump is a pressure difference on each triangle of the membrane, so there is
no suction on the marble. The cup and the top of the bag have a given
velocity. Units are SI.
"""

import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

import jaxdem as jdem
from common import FLOOR, FRAMES, PALETTE, SLATE, STEEL, Scene, font_path, hcp, load, one_shot, rgb, rollout, save, shell
from jaxdem.bonded_forces.deformable_particle import DeformableParticleModel

G = 9.81
BAG, THICK = 0.043, 3e-4  # rest radius of the bag and thickness of its membrane (m)
FREQ = 36  # the membrane has 10 FREQ^2 + 2 nodes
FILL = 1.07  # spacing of the grains at the start, in grain diameters
CAP, CUP = np.radians(30), np.radians(80)  # polar angles: the clamp of the bag, and the rim of the cup
BALL, POST, SEAT = 0.0125, 0.004, 0.0095  # radius of the marble, radius of a tee, height of its top ring (m)
VACUUM = 2e4  # pressure that the pump takes out of the bag (Pa)
GAP, RIM, LIFT, CARRY, DROP = 0.006, 0.020, 0.030, 0.20, 0.006  # distances of the holder (m), see the timeline
SETTLE = 0.08  # time for the grains to settle in the bag before the first frame (s)
DT = 2e-6
rng = np.random.default_rng(0)

# Four materials. Latex has its real modulus. The three hard materials are softer than the real ones.
COFFEE, RUBBER, METAL, GLASS = 0, 1, 2, 3
coffee = jdem.Material.create("elasticfrict", density=700.0, young=1.0e7, poisson=0.30, mu=0.6, mu_r=0.1, e=0.3)
latex = jdem.Material.create("elasticfrict", density=920.0, young=1.5e6, poisson=0.49, mu=1.0, mu_r=1.0, e=0.3)
steel = jdem.Material.create("elasticfrict", density=7850.0, young=4.0e7, poisson=0.29, mu=0.3, mu_r=0.0, e=0.5)
glass = jdem.Material.create("elasticfrict", density=2500.0, young=1.4e7, poisson=0.22, mu=0.5, mu_r=0.0, e=0.5)
table = jdem.MaterialTable.from_materials([coffee, latex, steel, glass])

# Three species. The router gives each pair of species its law.
GRAIN, SKIN, RIGID = 0, 1, 2
hard = jdem.ForceModel.create("cundallstrack")  # friction: the lower coefficient of the two materials
# On the membrane, rubber sets the friction. The rolling friction stops the nodes from turning like ball bearings.
rubber = jdem.forces.maximum_friction
grip = jdem.ForceModel.create("cundallstrack", friction_mixing=rubber, rolling_friction_mixing=rubber)
router = jdem.ForceRouter.from_dict(
    S=3,
    mapping={
        (GRAIN, GRAIN): hard,
        (GRAIN, SKIN): grip,
        (SKIN, SKIN): grip,
        (SKIN, RIGID): grip,
        (RIGID, RIGID): hard,
    },
)  # The grains never touch the rigid parts, so that pair has no law.

# The membrane: an icosphere. Each node is a sphere, and the spheres of neighbor nodes touch.
unit = np.asarray(jdem.utils.meshes.generate_icosphere_mesh(10 * FREQ**2 + 2, 1, 3))
tri = ConvexHull(unit).simplices.astype(np.int64)
a, b, c = (unit[tri[:, k]] for k in range(3))
inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0
tri[inward] = tri[inward][:, ::-1]  # counterclockwise from outside, so the normals point out
sides = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
edges, edge_of = np.unique(sides, axis=0, return_inverse=True)
hinges = np.repeat(np.arange(len(tri)), 3)[np.argsort(edge_of.ravel(), kind="stable")].reshape(-1, 2)
nn = len(unit)
neighbors, filled = np.full((nn, 6), -1), np.zeros(nn, int)
for i, j in np.concatenate([edges, edges[:, ::-1]]):
    neighbors[i, filled[i]] = j
    filled[i] += 1
nodes = BAG * unit
RN = 0.5 * np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1).mean()  # radius of a node
area = 0.5 * np.linalg.norm(np.cross(nodes[tri[:, 1]] - nodes[tri[:, 0]], nodes[tri[:, 2]] - nodes[tri[:, 0]]), axis=1)
node_mass = float(latex.density) * THICK * np.bincount(tri.ravel(), np.repeat(area / 3, 3), nn)
stretch, nu = float(latex.young) * THICK, float(latex.poisson)
el, em, eb = shell(stretch, nu, stretch * THICK**2 / (12 * (1 - nu**2)))
cap = unit[:, 2] > np.cos(CAP)  # the holder clamps these nodes
top = int(np.argmax(unit[:, 2]))

# The grains: a loose lattice in the bag. They settle before the first frame.
D = 2.4 * RN  # largest grain diameter
side = int(2 * BAG / (FILL * D)) + 2
grains = FILL * D * hcp(side, int(side / 0.866) + 2, int(side / 0.816) + 2)
grains -= grains.mean(0)
grains = grains[np.linalg.norm(grains, axis=1) < BAG - RN - 0.5 * D]
grains += rng.uniform(-0.02, 0.02, grains.shape) * D
rad = rng.uniform(0.42, 0.5, len(grains)) * D
ng = len(grains)
free = nn + ng  # the nodes and the grains come first in the state


def ring(r, z):
    """Sphere centers on a circle of radius r at height z, about 0.9 RN apart."""
    turn = np.linspace(0, 2 * np.pi, max(1, round(2 * np.pi * r / (0.9 * RN))), endpoint=False) + 7.0 * z / RN
    return np.column_stack([r * np.cos(turn), r * np.sin(turn), np.full(len(turn), z)])


# The fixed parts: a table (one layer of spheres, top at z = 0), two tees, and the cup of the holder.
X, Y = 0.17, 0.07
plate = 2 * RN * hcp(int(X / RN), int(Y / (RN * 0.866)), 1)
plate -= plate.mean(0) + [0, 0, RN]
tee = np.concatenate([ring(POST - RN, z) for z in np.linspace(RN, SEAT, round((SEAT - RN) / (0.9 * RN)) + 1)])
cup = (BAG + 2 * RN) * unit[unit[:, 2] > np.cos(CUP)]  # its spheres touch the nodes of the bag from outside
start = np.array([-CARRY / 2, 0.0, 0.0])  # the first tee
fixed = np.concatenate([plate, tee + start, tee - start])
nf, ncup = len(fixed), len(cup)

# The marble: one rigid clump on the first tee. Its spheres are in rings, with centers RN below its surface.
marble = np.concatenate(
    [ring((BALL - RN) * np.sin(t), -(BALL - RN) * np.cos(t)) for t in np.linspace(0, np.pi, round(np.pi * (BALL - RN) / (0.9 * RN)) + 1)]
)
tiles = len(marble)
marble_mass = float(glass.density) * 4 / 3 * np.pi * BALL**3
seat = SEAT + np.sqrt((BALL + RN) ** 2 - (POST - RN) ** 2)  # height of its center on a tee
height = seat + BALL + GAP + RN + BAG  # of the center of the bag at the start

hang = start + [0, 0, height]
state = jdem.State.create(
    pos=jnp.asarray(np.concatenate([nodes + hang, grains + hang, fixed, cup + hang]), jnp.float32),
    rad=jnp.asarray(np.concatenate([np.full(nn, RN), rad, np.full(nf + ncup, RN)]), jnp.float32),
    mass=jnp.asarray(np.concatenate([node_mass, float(coffee.density) * 4 / 3 * np.pi * rad**3, np.ones(nf + ncup)]), jnp.float32),
    mat_id=jnp.asarray(np.concatenate([np.full(nn, RUBBER), np.full(ng, COFFEE), np.full(nf + ncup, METAL)])),
    species_id=jnp.asarray(np.concatenate([np.full(nn, SKIN), np.full(ng, GRAIN), np.full(nf + ncup, RIGID)])),
    fixed=jnp.asarray(np.concatenate([cap, np.zeros(ng, bool), np.ones(nf + ncup, bool)])),
    bond_id=np.concatenate([neighbors, np.full((ng + nf + ncup, 6), -1)]),
    mat_table=table,
)
state = jdem.State.add_clump(
    state,
    pos=jnp.asarray(start + [0, 0, seat + 1e-4]),
    pos_p=jnp.asarray(marble, jnp.float32),
    rad=jnp.full(tiles, RN),
    mass=jnp.asarray(marble_mass),
    inertia=jnp.full(3, 0.4 * marble_mass * BALL**2),
    mat_id=jnp.full(tiles, GLASS),
    species_id=jnp.full(tiles, RIGID),
)
GRAINS, CUPS, MARBLE = np.arange(nn, free), np.arange(free + nf, free + nf + ncup), np.arange(free + nf + ncup, state.N)
HOLDER = np.concatenate([np.flatnonzero(cap), CUPS])  # all that moves with the holder
bag = DeformableParticleModel.Create(vertices=nodes, elements=tri, edges=edges, element_adjacency=hinges, el=el, em=em, eb=eb)


def trip(distance, speed, acc):
    """Times and speeds of one move: speed up at ``acc``, hold ``speed``, slow down at ``acc``."""
    ramp = min(speed / acc, np.sqrt(abs(distance) / acc))
    peak = np.sign(distance) * acc * ramp
    flat = (abs(distance) - acc * ramp**2) / abs(peak)
    return np.array([0.0, ramp, ramp + flat, 2 * ramp + flat]), np.array([0.0, peak, peak, 0.0])


# The timeline. The holder goes down until the center of the bag is RIM above the table. The pump starts.
# The holder goes up by LIFT, goes to the second tee, and stops DROP above the first height. The air comes
# back, and the holder goes up to the height of the start.
press, lift, carry = trip(RIM - height, 0.4, 6.0), trip(LIFT, 0.25, 3.0), trip(CARRY, 0.4, 2.0)
lower, rise = trip(DROP - LIFT, 0.25, 3.0), trip(height - RIM - DROP, 0.4, 6.0)
PUMP, HOLD, VENT, REST, END = 0.05, 0.02, 0.02, 0.10, 0.06
names = ("pressed", "pumped", "held", "lifted", "carried", "lowered", "vented", "released", "up", "end")
marks = np.cumsum([0.0, press[0][-1], PUMP, HOLD, lift[0][-1], carry[0][-1], lower[0][-1], VENT, REST, rise[0][-1], END])
VZ = np.concatenate([press[0], marks[3] + lift[0], marks[5] + lower[0], marks[8] + rise[0]]), np.concatenate([press[1], lift[1], lower[1], rise[1]])
VX = marks[4] + carry[0], carry[1]
P_TIME, P_VALUE = marks[[1, 2, 6, 7]], np.array([0.0, VACUUM, VACUUM, 0.0])
TRI = jnp.asarray(tri)


def pump(pos, state, system):
    """The pressure difference across the membrane, and the damping of the rubber."""
    a, b, c = pos[TRI[:, 0]], pos[TRI[:, 1]], pos[TRI[:, 2]]
    # Pressure times the area of a triangle, against its normal. Each corner takes one third.
    pressure = jnp.interp(system.time - SETTLE, jnp.asarray(P_TIME, jnp.float32), jnp.asarray(P_VALUE, jnp.float32))
    force = jnp.zeros_like(pos).at[TRI].add((-pressure / 6 * jnp.cross(b - a, c - a))[:, None])
    # Damping of the motion in the frame of the holder: the membrane all the time, the grains while they settle.
    index = jnp.arange(state.N)
    rate = jnp.where(index < nn, 200.0, 60.0 * (system.time < SETTLE)) * (index < free)
    return force - (rate * state.mass)[:, None] * (state.vel - state.vel[top]), jnp.zeros_like(state.torque)


system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=table,
    force_model=router,
    bonded_force_model=bag,
    domain_type="reflect",
    domain_kw={"box_size": jnp.array([2 * X, 2 * Y, 0.3]), "anchor": jnp.array([-X, -Y, -0.02])},
    collider_type="neighbor_list",
    collider_kw={"cutoff": D, "skin": 0.1 * D, "max_neighbors": 10, "secondary_collider_type": "cell_list"},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": (pump,)},
)
state, system = jdem.System.initialize(state, system)

# The shortest contact times, for the time step. The stiffness of a pair is the harmonic mean of young * radius.
m_grain, k_grain = float(coffee.density) * 4 / 3 * np.pi * (0.42 * D) ** 3, float(coffee.young) * 0.42 * D
k_skin = 2 / (1 / k_grain + 1 / (float(latex.young) * RN))
print(
    f"{nn:,} nodes of radius {RN * 1e3:.2f} mm, {ng:,} grains of {0.84 * D * 1e3:.2f} to {D * 1e3:.2f} mm, "
    f"{nf + ncup:,} fixed spheres, {tiles:,} marble spheres; el = {el:.0f} N/m, em = {em:.0f} N/m, eb = {eb:.2e} N m; "
    f"marble {marble_mass * 1e3:.1f} g, grains {float(state.mass[nn:free].sum()) * 1e3:.1f} g, membrane {node_mass.sum() * 1e3:.1f} g; "
    f"contact times: grain-grain {np.pi * np.sqrt(0.5 * m_grain / k_grain) * 1e6:.0f} us, "
    f"node-grain {np.pi * np.sqrt(node_mass.min() * m_grain / (node_mass.min() + m_grain) / k_skin) * 1e6:.0f} us; "
    f"period of a membrane node {2 * np.pi * np.sqrt(node_mass.min() / (6 * el)) * 1e6:.0f} us; dt = {DT * 1e6:.1f} us",
    flush=True,
)


def probe(state, system, label):
    """Print the forces on the marble, and how the grains are packed."""
    state, system, contacts = jdem.utils.get_contacts(state, system)
    i, j = np.asarray(contacts.pair_ids).T
    force, way = np.asarray(contacts.forces), np.asarray(contacts.displacements)
    on = np.isin(i, MARBLE)
    skin = on & (j < nn)  # the bag on the marble
    normal = way[skin] / np.linalg.norm(way[skin], axis=1, keepdims=True)
    fn = np.einsum("ij,ij->i", force[skin], normal)
    friction = force[skin] - fn[:, None] * normal
    pairs = (i >= nn) & (i < free) & (j >= nn) & (j < free)  # grain on grain, each contact two times
    p = np.asarray(state.pos)
    a, b, c = (p[tri[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->", np.cross(b - a, c - a), a - p[0]) / 6
    print(
        f"[{label}] t = {float(system.time) - SETTLE:.3f} s: marble {(float(state.pos_c[-1, 2]) - seat) * 1e3:.1f} mm above its seat; "
        f"bag on marble: {int(skin.sum())} contacts, squeeze {fn.sum():.2f} N, normal z {(fn[:, None] * normal)[:, 2].sum():.2f} N, "
        f"friction z {friction[:, 2].sum():.2f} N; tee on marble z {force[on & ~skin][:, 2].sum():.2f} N; weight {marble_mass * G:.3f} N; "
        f"{pairs.sum() / ng:.2f} contacts for each grain; bag volume {volume * 1e6:.1f} cm3, "
        f"grains {np.sum(4 / 3 * np.pi * rad**3) / volume * 100:.1f}% of it; holder z {float(state.force[HOLDER, 2].sum()):.1f} N",
        flush=True,
    )
    return state, system


FRAME, PART = round(0.008 / DT), round(0.0002 / DT)  # time steps between two frames, and between two speeds of the holder
count = round(marks[-1] / (FRAME * DT))
checks = {round(m / (FRAME * DT)): name for m, name in zip(marks[1:], names)}
log = []
t0 = time.time()
state, system = jdem.System.step_dynamic(state, system, n=round(SETTLE / DT))
state, system = probe(state, system, "settled")
with jdem.VTKWriter(directory=FRAMES / "gripper", writers=["spheres"], clean=True) as writer:
    for frame in range(count + 1):
        for part in range(FRAME // PART if frame else 0):
            now = ((frame - 1) * FRAME + (part + 0.5) * PART) * DT
            speed = jnp.array([np.interp(now, *VX), 0.0, np.interp(now, *VZ)])
            state = replace(state, vel=state.vel.at[jnp.asarray(HOLDER)].set(speed))
            state, system = jdem.System.step_dynamic(state, system, n=PART)
        state, system, _ = rollout(writer, state, system, [0])
        if frame == 1:
            t1 = time.time()  # the first frame with time steps has the compilation
        log.append((float(state.pos_c[-1, 2]) - seat, float(state.force[HOLDER, 2].sum())))
        if frame in checks:
            state, system = probe(state, system, checks[frame])
system.check_overflow()
wall, steps = time.time() - t0, round(SETTLE / DT) + count * FRAME
print(
    f"{steps:,} steps of {state.N:,} spheres in {wall:.0f} s (with compilation): "
    f"{state.N * (count - 1) * FRAME / (t0 + wall - t1) / 1e6:.0f} million particle-steps/s after compilation; {int(system.collider.n_build_times):,} neighbor-list builds",
    flush=True,
)
print("marble above its seat (mm) and force on the holder (N), each 40 ms: " + "  ".join(f"{z * 1e3:.1f} {f:.1f}" for z, f in log[::5]), flush=True)

# Draw in millimeters. The pictures show the back half of the bag and of the cup, so that the grains show.
MM = 1e3
path = load("gripper") * MM
print(f"grains below the table at the end: {int((path[-1, GRAINS, 2] < 0).sum())}", flush=True)
show_n, show_g, show_c = nodes[:, 1] > 0, grains[:, 1] > 0, cup[:, 1] > 0
stripes = PALETTE[np.where(np.floor((grains[:, 2] + BAG) / (BAG / 5)) % 2 == 0, 0, 2)]
rod = np.column_stack([np.zeros(160), np.zeros(160), 6.5 + 1.5 * np.arange(160)])  # only drawn: the arm of the holder
scene = Scene((1280, 500), ao_radius=3 * D * MM)
move_g = scene.spheres(path[0, GRAINS][show_g], rad[show_g] * MM, stripes[show_g])
move_n = scene.spheres(path[0, :nn][show_n], np.full(show_n.sum(), RN * MM), PALETTE[3])
move_c = scene.spheres(path[0, CUPS][show_c], np.full(show_c.sum(), RN * MM), rgb(STEEL), specular=0.4)
move_r = scene.spheres(path[0, top] + rod, np.full(len(rod), 5.0), rgb(STEEL), specular=0.4)
move_m = scene.spheres(path[0, MARBLE], np.full(tiles, RN * MM), PALETTE[4], specular=0.6)
scene.spheres(plate * MM, np.full(len(plate), RN * MM), rgb(FLOOR), specular=0.03)
scene.spheres(fixed[len(plate) :] * MM, np.full(nf - len(plate), RN * MM), rgb(STEEL), specular=0.4)
scene.floor(-2 * RN * MM)
scene.camera((0.0, -900.0, 215.0), (0.0, 0.0, 56.0), angle=10.5)
font = ImageFont.truetype(font_path(), 19)
phases = ("press", "air out", "lift", "carry", "release")
frames = []
for n, p in enumerate(path):
    move_g(p[GRAINS][show_g])
    move_n(p[:nn][show_n])
    move_c(p[CUPS][show_c])
    move_r(p[top] + rod)
    move_m(p[MARBLE])
    image = Image.fromarray(scene.frame())
    draw = ImageDraw.Draw(image)
    now = n * FRAME * DT
    active = np.searchsorted(marks[[1, 3, 4, 6]], now)
    for k, name in enumerate(phases):
        draw.text((640 + 165 * (k - 2), 474), name, fill="#c9d1d9" if k == active else SLATE, font=font, anchor="mm")
    draw.text((1262, 26), f"pressure in the bag: {round(-np.interp(now, P_TIME, P_VALUE) / 1e3)} kPa", fill=STEEL, font=font, anchor="rm")
    frames.append(np.asarray(image))
save("gripper", *one_shot(frames, ms=60, hold_start=600, hold_end=1600), max_mb=4.0)
