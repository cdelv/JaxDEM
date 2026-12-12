# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""A six-wheel rover drives over ripples and rocks of one million frictional grains, in Mars gravity.

The rover has the mass of Curiosity and wheels of the same size: 900 kg on
six wheels of 50 cm. It is nine rigid clumps of spheres: the chassis, two
bogies that carry the middle and rear wheels, and six wheels with chevron
grousers. A force function joins them. Each wheel axle and each bogie pivot is
two spring-dampers on its axis, so the part turns about that axis and nothing
else. Each motor is a torque on its wheel, in proportion to the speed error
and with a limit, and the opposite torque on the body that holds the wheel.
Nothing sets the motion of the rover: the grains push it through
Cundall-Strack friction on the wheel spheres. The wheels sink by about 5 cm,
slip by 8% and leave two ruts. The rocks are free clumps, half in the bed.
The white body, the camera head and the power unit are drawn boxes that
follow the chassis. They have no contact, and their mass is in the chassis.

Units: one length unit is 2 cm, one time unit is 0.1 s and one mass unit is
24 g, so the gravity of Mars is 3.71 / 2. The grains are 1.6 to 2 cm, far
larger than sand: this is a bed of gravel, 34 cm deep, on a floor of fixed
spheres in a periodic box. The grains rain down with friction, so the bed is
loose, and then the ripples are cut out of it. The wheel rim moves at
0.36 m/s, about ten times the speed of Curiosity, to keep the run short. The
grains are softer than rock, as usual in DEM: the overlaps stay near 2% of a
grain.

The color of a grain is its first depth: a thin layer of pale dust on rust,
so the ruts show the soil that the wheels dig up. The run needs about 9 GB
of GPU memory, and 16 GB of disk for the frames.
"""

import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

import jaxdem as jdem
from common import FLOOR, PALETTE, SLATE, STEEL, Scene, hcp, load, one_shot, record, rgb, save, steady

CM = 2.0  # centimeters in one length unit
G, DT = 3.71 / CM, 1.25e-3
NX, NY, DEPTH = 320, 150, 17.0  # floor spheres along x and y, mean depth of the bed
BOX = np.array([NX, NY * np.sqrt(3) / 2, 110.0])
WAVES, HEIGHT = 5, 2.0  # ripples along the box, and their amplitude
R, WIDTH, GROUSERS, S = 12.5, 20.0, 12, 0.85  # wheel radius and width, sphere pitch of the rover
AXLE, TRACK, ARM = 55.0, 44.0, 9.0  # distance between axles, half track, half distance of the two points of a joint
M_BODY, M_BOGIE, M_WHEEL = 34_000.0, 500.0, 400.0  # 816 kg, 12 kg and 9.6 kg
OMEGA, REST, RAMP = 0.15, 4.0, 3.0  # wheel speed, time before the motors start, time of the start
KJ, CJ, KM, TMAX = 2e5, 6e3, 5e6, 1.5e5  # joint spring and damper, motor gain and torque limit
FILL, STRIDE, FRAMES = 12_000, 640, 125
# Rocks: x, y from the center line, and the three half axes. The first two are in the path of the wheels.
ROCKS = np.array(
    [(190, -44, 7, 6, 5), (240, 44, 6, 7, 4.5), (212, -6, 9, 7, 6), (276, 12, 6, 5, 4), (298, -22, 5, 6, 4), (150, 8, 5, 4, 3.5)], float
)

rng = np.random.default_rng(0)
floor = hcp(NX, NY, 1) + [0.25, 0.25, 0.5]
# Loose layers that do not overlap. They rain down and make a random bed.
nx, ny = int(NX / 1.29), 2 * int(NY / (2 * 1.29))
rain = hcp(nx, ny, 1) * [NX / nx, NY / ny, 1]
layers = int((DEPTH + HEIGHT + 0.5) * 1.45 * NX * BOX[1] / len(rain)) + 1
rain = np.concatenate([rain + [0.3, 0.3, 1.6 + 1.02 * k] for k in range(layers)])
rain[:, :2] += rng.uniform(-0.14, 0.14, (len(rain), 2))
rad = rng.uniform(0.40, 0.5, len(rain))


def surface(x, y):
    """Height of the terrain: ripples at an angle to the path of the rover."""
    return 1.0 + DEPTH + HEIGHT * np.sin(2 * np.pi * (WAVES * x / BOX[0] + y / BOX[1]))


def polar(r, angle, y):
    """Points at radius r and angle about the y axis."""
    r, angle, y = np.broadcast_arrays(r, angle, y)
    return np.stack([r * np.cos(angle), y, r * np.sin(angle)], -1).reshape(-1, 3)


def beam(a, b, wide=3):
    """A square beam of spheres from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [1.0, 0, 0] if abs(d[1]) > 0.9 else [0, 1.0, 0])
    u, off = u / np.linalg.norm(u), S * (np.arange(wide) - (wide - 1) / 2)
    line = a + np.linspace(0, 1, int(np.linalg.norm(b - a) / S) + 2)[:, None] * (b - a)
    return np.concatenate([line + i * u + j * np.cross(d, u) for i in off for j in off])


def rock(half):
    """Spheres that fill an ellipsoid."""
    p = S * hcp(*(2 * np.ceil(half / S / [1.0, 0.866, 0.816]).astype(int) + 2))
    return p[np.sum(((p - p.mean(0)) / (half - 0.5)) ** 2, 1) < 1] - p.mean(0)


# A joint is two points on its axis. The two bodies of a joint each have a sphere at each point.
joint = np.array([[0, -ARM, 0], [0, ARM, 0]])
# The wheel: its two joint points, a rim, chevron grousers and two side rings with a hole for the axle.
rows, ring = int(WIDTH / S) + 1, int(2 * np.pi * (R - 0.5) / S)
across = (np.arange(rows) - (rows - 1) / 2) * S
rim = polar(R - 0.5, np.linspace(0, 2 * np.pi, ring, endpoint=False) + np.arange(rows)[:, None] * np.pi / ring, across[:, None])
chevron = np.pi / GROUSERS * np.abs(across) / across.max()
grouser = polar(R + 0.35, 2 * np.pi * np.arange(GROUSERS)[:, None] / GROUSERS + chevron, across)
disc = S * hcp(int(2 * R / S) + 2, int(2.4 * R / S) + 2, 1)[:, :2]
disc -= disc.mean(0)
disc = disc[(np.hypot(*disc.T) < R - 1.2) & (np.hypot(*disc.T) > 2.5)]
wheel = np.concatenate([joint, rim, grouser, *[np.insert(disc, 1, s * across.max(), 1) for s in (-1, 1)]])
centers = np.array([(AXLE, TRACK, 0), (AXLE, -TRACK, 0), (0, TRACK, 0), (-AXLE, TRACK, 0), (0, -TRACK, 0), (-AXLE, -TRACK, 0)], float)

LEG, PIVOT = TRACK - WIDTH / 2 - 6.0, np.array([-AXLE / 2, 0.0, 6.0])  # side plane of the legs, and the bogie pivot
L, W, TOP = AXLE - 10.0, TRACK - WIDTH / 2 - 10.0, np.array([0.2 * AXLE, 0.0, 18.0])  # half size of the body, top of the legs


def side(s, shift=0.0):
    return np.array([0.0, s * (LEG + shift), 0.0])


def stub(s, x, shift):
    """The axle of one wheel, from the leg to the wheel."""
    return beam(np.array([x, 0.0, 0.0]) + side(s, shift), (x, s * (TRACK - ARM - 1.2), 0.0), 2)


# The chassis: the joint points of the front axles and of the bogie pivots, a cross tube, the front legs and a mast.
chassis = np.concatenate(
    [c + joint for c in (*centers[:2], PIVOT + side(1), PIVOT + side(-1))]
    + [beam(TOP + side(-1), TOP + side(1)), beam((L - 12.0, -W + 8.0, 32.0), (L - 12.0, -W + 8.0, 60.0))]
    + [beam(TOP + side(s, -1.4), end + side(s, -1.4)) for s in (1, -1) for end in ((AXLE, 0.0, 0.0), PIVOT)]
    + [stub(s, AXLE, -1.4) for s in (1, -1)]
)
# The body, the camera head and the power unit have no contact. The animation draws them as boxes on the chassis.
BOXES = (
    ("#f1faee", (-L, -W, 14.0), (L, W, 32.0)),
    ("#c9d1d9", (L - 15.0, -W + 2.0, 60.0), (L - 9.0, -W + 14.0, 65.0)),
    (SLATE, (-L - 16.0, -6.0, 22.0), (-L, 6.0, 32.0)),
)
# A bogie: the joint points of its pivot, of the middle axle and of the rear axle, and two legs from the pivot.
bogies = [
    np.concatenate(
        [PIVOT + side(s) + joint, centers[2 if s > 0 else 4] + joint, centers[3 if s > 0 else 5] + joint]
        + [beam(PIVOT + side(s, 1.4), np.array([x, 0.0, 0.0]) + side(s, 1.4)) for x in (0.0, -AXLE)]
        + [stub(s, x, 1.4) for x in (0.0, -AXLE)]
    )
    for s in (1, -1)
]
mc, mb, mw = len(chassis), len(bogies[0]), len(wheel)
nf, mr = len(floor), mc + 2 * mb + 6 * mw

mat = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=1e4, poisson=0.3, density=1.0, mu=0.5, e=0.2, mu_r=0.1)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)


def build(pos, rad):
    """Grains on the floor of fixed spheres."""
    return jdem.State.create(
        pos=jnp.asarray(np.concatenate([pos, floor]), jnp.float32),
        rad=jnp.asarray(np.concatenate([rad, np.full(nf, 0.5)]), jnp.float32),
        fixed=jnp.arange(len(pos) + nf) >= len(pos),
        mat_table=mat,
        only_spheres=True,  # true while the bed forms: State.add_clump clears the flag when the rocks and the rover join
    )


def start(state, functions=()):
    return jdem.System.initialize(
        state,
        jdem.System.create(
            state=state,
            dt=DT,
            mat_table=mat,
            force_model_type="cundallstrack",
            domain_type="periodic",
            domain_kw={"box_size": jnp.asarray(BOX)},
            collider_type="neighbor_list",
            collider_kw={"cutoff": 1.0, "skin": 0.25, "max_neighbors": 11, "secondary_collider_type": "cell_list"},
            force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": functions},
        ),
    )


def drive(pos, state, system):
    """The joints and the motors. ``A`` holds ``H``: a spring-damper pulls each pair of joint points together."""
    pull = KJ * (pos[A] - pos[H]) + CJ * (state.velocity_at(A, 0.0) - state.velocity_at(H, 0.0))
    axle = pos[MA + 1] - pos[MA]
    axle = axle / jnp.linalg.norm(axle, axis=-1, keepdims=True)
    spin = jnp.sum((state.ang_vel[MH] - state.ang_vel[MA]) * axle, -1)
    target = OMEGA * jnp.clip((system.time - REST) / RAMP, 0.0, 1.0)
    motor = jnp.clip(KM * (target - spin), -TMAX, TMAX)[:, None] * axle
    force = jnp.zeros_like(pos).at[H].add(pull).at[A].add(-pull)
    return force, jnp.zeros_like(state.torque).at[MH].add(motor).at[MA].add(-motor)


def body(state, center, points, mass, inertia):
    """Add one rigid body. The frame of the box is the principal frame of each body."""
    return jdem.State.add_clump(
        state, pos=jnp.asarray(center), pos_p=jnp.asarray(points, jnp.float32),
        rad=jnp.full(len(points), 0.5), mass=jnp.asarray(mass), inertia=jnp.asarray(inertia),
    )


t0 = time.time()
state, system = start(build(rain, rad))
state, system = jdem.System.step_dynamic(state, system, n=FILL)
system.check_overflow()
pos = np.asarray(state.pos)[: len(rain)]
del state, system
# Cut the ripples and a hole for each rock out of the settled bed.
assert np.percentile(pos[:, 2] + rad, 99.5) > 1.0 + DEPTH + HEIGHT, "the bed is too thin for the ripples"
stones = ROCKS[:, :3] + [0.0, BOX[1] / 2, 0.0]
stones[:, 2] = surface(stones[:, 0], stones[:, 1]) - 0.1 * ROCKS[:, 4]
keep = pos[:, 2] + rad < surface(pos[:, 0], pos[:, 1])
for center, half in zip(stones, ROCKS[:, 2:]):
    keep &= np.sum(((pos - center) / (half + 0.6)) ** 2, 1) > 1
pos, rad = pos[keep], rad[keep]
n = len(pos)
state = build(pos, rad)
for center, half in zip(stones, ROCKS[:, 2:]):
    mass = 4 / 3 * np.pi * half.prod()
    state = body(state, center, rock(half), mass, mass / 5 * (half[[1, 0, 0]] ** 2 + half[[2, 2, 1]] ** 2))
c = state.N  # the first sphere of the rover
print(f"{n:,} grains, {nf:,} fixed spheres, {c - n - nf:,} rock spheres, {mr:,} rover spheres; the bed is ready after {time.time() - t0:.0f} s", flush=True)

# Put the rover down on the highest point under its wheels.
origin = np.array([AXLE + 30.0, BOX[1] / 2, 0.0])
tips = (centers + origin)[:, None, :2] + np.stack(np.meshgrid(np.linspace(-R, R, 9), np.linspace(-10, 10, 5)), -1).reshape(-1, 2)
origin[2] = surface(tips[..., 0], tips[..., 1]).max() + R + 1.2
box = np.array([2 * L + 20.0, 2 * W + 16.0, 30.0])  # the mass of the chassis is spread over this box
parts = [([0.0, 0.0, 18.0], chassis, M_BODY, M_BODY / 12 * (box[[1, 0, 0]] ** 2 + box[[2, 2, 1]] ** 2))]
parts += [(PIVOT + side(s) - [0.0, 0.0, 3.0], bogie, M_BOGIE, M_BOGIE / 12 * np.array([40.0, AXLE, AXLE]) ** 2) for s, bogie in zip((1, -1), bogies)]
parts += [(center, wheel + center, M_WHEEL, M_WHEEL * R**2 * np.array([0.5, 0.8, 0.5])) for center in centers]
for center, points, mass, inertia in parts:
    state = body(state, origin + center, points - center, mass, inertia)
# The chassis holds the front wheels and the bogies. Each bogie holds a middle wheel and a rear wheel.
b, w = c + mc + mb * np.arange(2)[:, None], c + mc + 2 * mb + mw * np.arange(6)[:, None]
A = np.concatenate([c + np.arange(8), (b + np.arange(2, 6)).ravel()])
H = np.concatenate([(w[:2] + [0, 1]).ravel(), (b + [0, 1]).ravel(), (w[2:] + [0, 1]).ravel()])
MA, MH = np.concatenate([c + np.array([0, 2]), (b + [2, 4]).ravel()]), w[:, 0]  # the first point of each wheel joint
# The two spheres of a joint point are at the same place, so their contact is off.
bond = np.full((state.N, 1), -1)
bond[A, 0], bond[H, 0] = H, A
state, system = start(replace(state, bond_id=jnp.asarray(bond)), (drive,))
strides = [0] + [STRIDE] * FRAMES
state, system, times = record("rover", state, system, strides)
system.check_overflow()
wall = time.time() - t0
pos = load("rover")
hub = 0.5 * (pos[:, MH] + pos[:, MH + 1])  # the wheel centers
turn = -np.unwrap(np.arctan2(*np.moveaxis(pos[:, MH + 2] - hub, -1, 0)[[2, 0]]), axis=0)  # from one rim sphere of each wheel
travel, half = hub[-1, :, 0].mean() - hub[0, :, 0].mean(), FRAMES // 2
slip = 1 - (hub[-1, :, 0] - hub[half, :, 0]).mean() / (R * (turn[-1] - turn[half]).mean())
assert travel > 80.0, "the rover did not move forward by 1.6 m"
assert hub[..., 2].min() > 1.0 + DEPTH / 2 + R, "a wheel sank through half of the bed"
assert pos[:, :n, 2].min() > 0.5 and pos[:, c:, 0].max() < NX - 2.0, "a grain or the rover left the bed"
print(
    f"{n:,} grains, {nf:,} fixed spheres, {state.N - n - nf:,} rock and rover spheres, {FILL + FRAMES * STRIDE:,} steps in {wall:.0f} s (with compilation), "
    f"{steady(state.N, strides, times):.0f} million particle-steps/s after compilation; "
    f"the rover moved {travel * CM / 100:.2f} m with a slip of {100 * slip:.0f}%",
    flush=True,
)

# A thin layer of pale dust, then rust, then stripes.
depth = surface(pos[0, :n, 0], pos[0, :n, 1]) - pos[0, :n, 2]
stripe = np.array([3, 4, 1])[((depth - 3.0) // 2.5).astype(int) % 3]
colors = PALETTE[np.where(depth < 1.0, 0, np.where(depth < 3.0, 2, stripe))]
hidden = np.isin(np.arange(n + nf, state.N), np.concatenate([A, H]))  # the joint points
# Steel for the rover, and six spokes on the side rings of each wheel.
spoke = np.abs(np.sin(3 * np.arctan2(disc[:, 1], disc[:, 0]))) < 0.3
paint = np.tile(rgb(STEEL), (state.N - n - nf, 1))
paint[: c - n - nf] = rgb("#6e7681")
paint[-6 * mw :].reshape(6, mw, 3)[:, -2 * len(disc) :] = np.tile(np.where(spoke[:, None], rgb("#c9d1d9"), rgb(SLATE)), (2, 1))


def frame(p):
    """Origin and axes of the chassis, from its joint points."""
    left, right, back = p[c : c + 2].mean(0), p[c + 2 : c + 4].mean(0), p[c + 4 : c + 8].mean(0)
    ey = (left - right) / np.linalg.norm(left - right)
    ex = (left + right) / 2 - back
    ex -= (ex @ ey) * ey
    ex /= np.linalg.norm(ex)
    return back, np.stack([ex, ey, np.cross(ex, ey)])


scene = Scene((1280, 500), ao_radius=2.0)
move = scene.spheres(pos[0, :n], rad, colors)
scene.spheres(floor, np.full(nf, 0.5), rgb(FLOOR), specular=0.03)
roll = scene.spheres(pos[0, n + nf :], np.where(hidden, 0.01, 0.5), paint, specular=0.3)
scene.floor(0.2)
# The corners of each box in the frame of the chassis, from the first frame.
faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
base, axes = frame(pos[0])
boxes = []
for color, lo, hi in BOXES:
    corners = np.array([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    boxes.append(((corners + origin - base) @ axes.T, scene.mesh(corners + origin, faces, rgb(color))))
target = BOX * [0.5, 0.5, 0.0] + [0.0, 0.0, 1.5 * DEPTH + 6.0]
azimuth, elevation = np.radians(12), np.radians(22)
eye = 2.6 * BOX[0] * np.array(
    [np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)]
)
scene.camera(target + eye, target, angle=10.0)
frames, shown = [], pos[0, :n].copy()
for p in pos:
    # Draw a grain at its last place until it moves by 0.1. Then the bed at rest gives the same pixels, and the file is a quarter smaller.
    moved = np.abs(p[:n] - shown).max(1) > 0.1
    shown[moved] = p[:n][moved]
    move(shown)
    roll(p[n + nf :])
    base, axes = frame(p)
    for local, place in boxes:
        place(base + local @ axes)
    frames.append(scene.frame())
save("rover", *one_shot(frames, ms=60, hold_start=600, hold_end=1600), max_mb=4.5, corner=10)
