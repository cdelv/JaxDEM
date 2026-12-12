# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Sharp and rounded polyhedra rain into a tray.

Each body is one rigid triangle mesh: a Platonic solid with 4, 6, 8, 12 or 20
faces. The contact surface of a body is the surface at a fixed distance from
its mesh, which JaxDEM calls the thickness. A small thickness gives a sharp
polyhedron. A large thickness gives a rounded one (a spheropolyhedron). All
the bodies have the same volume and the same mass. The sharp bodies fall on
the left and the rounded bodies fall on the right.

The facet contact law is a normal spring: it has no friction and no damping.
A drag on the velocity and on the angular velocity of each body takes the
energy out. The tray is the reflecting box of the simulation.

The drawing shows the contact surface of each body: a flat face for each face,
a part of a cylinder for each edge and a part of a sphere for each corner.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import vtk
from scipy.spatial import ConvexHull
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

import jaxdem as jdem
from PIL import Image, ImageDraw, ImageFont

from common import FLOOR, PALETTE, STEEL, Scene, font_path, load, one_shot, record, rgb, save, steady
from jaxdem.utils.randomize_orientations import randomize_orientations

SHARP, ROUND = 0.05, 0.22  # edge radius of the two families. Each body has volume 1.
COUNT = 100  # bodies of each shape in each family
TRAY = np.array([26.0, 8.0])  # width and depth of the tray
BASE, COLUMN = 4.0, 44.0  # lowest body and height of the rain at the start
G, DRAG, YOUNG, DT = 10.0, 2.0, 5e4, 2e-4
STEPS, FRAMES = 66_000, 110

GOLD = (1 + 5**0.5) / 2
SIGN = (-1, 1)


def turns(p):
    """The three cyclic orders of a point."""
    return [p, (p[1], p[2], p[0]), (p[2], p[0], p[1])]


CORNERS = {
    4: [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
    6: [(x, y, z) for x in SIGN for y in SIGN for z in SIGN],
    8: [p for s in SIGN for p in turns((s, 0, 0))],
    12: [(x, y, z) for x in SIGN for y in SIGN for z in SIGN]
    + [p for a in SIGN for b in SIGN for p in turns((0, a / GOLD, b * GOLD))],
    20: [p for a in SIGN for b in SIGN for p in turns((0, a, b * GOLD))],
}


def polygons(points):
    """Faces of the convex hull: the corners of each face, counterclockwise from outside, and its normal."""
    normals = np.unique(np.round(ConvexHull(points).equations[:, :3], 6), axis=0)
    loops = []
    for n in normals:
        on = np.flatnonzero(np.isclose(points @ n, (points @ n).max(), atol=1e-6))
        d = points[on] - points[on].mean(0)
        u = np.cross(n, d[0])
        loops.append(on[np.argsort(np.arctan2(d @ np.cross(n, u), d @ u))])
    return loops, normals


def core(faces, radius):
    """Corners of the polyhedron that has volume 1 after its surface moves out by radius."""
    points = np.array(CORNERS[faces], float)
    loops, normals = polygons(points)
    side = {(a, b): f for f, loop in enumerate(loops) for a, b in zip(loop, np.roll(loop, -1))}
    # Steiner formula: volume + area r + curvature r^2 + 4 pi r^3 / 3, for a scale s of the corners.
    curvature = sum(
        0.5 * np.linalg.norm(points[a] - points[b]) * np.arccos(normals[f] @ normals[side[b, a]])
        for (a, b), f in side.items()
        if a < b
    )
    hull = ConvexHull(points)
    scale = np.roots([hull.volume, hull.area * radius, curvature * radius**2, 4 * np.pi / 3 * radius**3 - 1])
    return points * scale[np.isreal(scale) & (scale.real > 0)].real.max()


def arc(a, b, t):
    """Points on the great circle from a to b."""
    angle, t = np.arccos(np.clip(a @ b, -1, 1)), np.asarray(t)[:, None]
    return (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


def surface(points, radius, segments):
    """The surface at a distance radius from the convex hull of points: vertices, unit normals, triangles."""
    loops, normals = polygons(points)
    t = np.linspace(0, 1, segments + 1)
    grid = np.arange((segments + 1) ** 2).reshape(segments + 1, segments + 1)
    patch = np.concatenate(
        [
            np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:]], -1).reshape(-1, 3),
            np.stack([grid[:-1, :-1], grid[1:, 1:], grid[:-1, 1:]], -1).reshape(-1, 3),
        ]
    )
    strip = patch[(patch < 2 * (segments + 1)).all(1)]  # the first row of quads
    vertices, directions, triangles = [], [], []

    def add(base, direction, cells):
        triangles.append(cells + sum(map(len, vertices)))
        vertices.append(base + radius * direction)
        directions.append(direction)

    side = {}  # the face on the left of the edge from a to b
    for f, loop in enumerate(loops):
        fan = np.array([[0, i, i + 1] for i in range(1, len(loop) - 1)])
        add(points[loop], np.tile(normals[f], (len(loop), 1)), fan)
        side.update({(a, b): f for a, b in zip(loop, np.roll(loop, -1))})
    for (a, b), f in side.items():
        rim = arc(normals[f], normals[side[b, a]], t)
        if a < b:  # the edge: a part of a cylinder between the normals of its two faces
            add(np.repeat(points[[a, b]], segments + 1, 0), np.tile(rim, (2, 1)), strip)
        # The corner a: the part of a sphere between its axis and these two normals.
        axis = points[a] / np.linalg.norm(points[a])
        add(points[a], np.stack([arc(axis, p, t) for p in rim], 1).reshape(-1, 3), patch)
    vertices, directions, triangles = map(np.concatenate, (vertices, directions, triangles))
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), directions[triangles].sum(1)) < 0
    triangles[inward] = triangles[inward][:, ::-1]
    return vertices, directions, triangles


def moment(vertices, triangles):
    """Moment of inertia of a body of mass 1 with this surface. It is the same about each axis."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c))
    square = sum(np.einsum("ij,ij->i", p, q) for p, q in ((a, a), (b, b), (c, c), (a, b), (a, c), (b, c)))
    return (2 / 3) * (volume * square).sum() / (10 * volume.sum())


# One body of each shape and each radius. JaxDEM computes the inertia of the mesh, which is the core
# of the body. The contact surface is larger, so set the inertia of the solid inside that surface.
empty = jdem.State.create(pos=jnp.zeros((0, 3)))
shapes = []  # corners, hull triangles, radius, palette index, state
for radius in (SHARP, ROUND):
    for color, faces in enumerate(CORNERS):
        points = core(faces, radius)
        hull = ConvexHull(points).simplices
        a, b, c = (points[hull[:, k]] for k in range(3))
        inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0
        hull[inward] = hull[inward][:, ::-1]
        body = jdem.State.add_mesh(empty, points, hull, thickness=radius, mass=1.0, rigid=True, filled=True)
        body.inertia = jnp.full_like(body.inertia, moment(*surface(points, radius, 16)[::2]))
        shapes.append((points, hull, radius, color, body))

# Rain: random places in a tall column, where the spheres around two bodies do not overlap.
rng = np.random.default_rng(0)
kind = np.repeat(np.arange(len(shapes)), COUNT)
reach = np.array([np.linalg.norm(s[0], axis=1).max() + s[2] for s in shapes])[kind]
right = np.array([s[2] == ROUND for s in shapes])[kind]
centers, placed = np.zeros((len(kind), 3)), np.zeros(len(kind), bool)
for i in np.argsort(-reach):
    low = np.array([right[i] * TRAY[0] / 2 + reach[i], reach[i], BASE])
    high = np.array([(1 + right[i]) * TRAY[0] / 2 - reach[i], TRAY[1] - reach[i], BASE + COLUMN])
    while True:
        centers[i] = rng.uniform(low, high)
        if (np.linalg.norm(centers[placed] - centers[i], axis=1) > reach[placed] + reach[i]).all():
            break
    placed[i] = True
bodies = [replace(shapes[k][4], pos_c=shapes[k][4].pos_c + jnp.asarray(c, jnp.float32)) for k, c in zip(kind, centers)]
state = jdem.State.merge(bodies[0], bodies[1:])
state = randomize_orientations(state, jax.random.key(0))
state.vel = state.vel.at[:, 2].set(-G / DRAG)  # the speed at which the drag balances the weight
# Each node carries the mass and the inertia of its body, so each node takes an equal part of the drag.
share = 1.0 / jnp.bincount(state.clump_id)[state.clump_id][:, None]


def drag(pos, state, system):
    """A force and a torque against the velocity and the angular velocity of each body."""
    return -DRAG * share * state.mass[:, None] * state.vel, -DRAG * share * state.inertia * state.ang_vel


mat = jdem.MaterialTable.from_materials([jdem.Material.create("elastic", young=YOUNG, poisson=0.3, density=1.0)])
system = jdem.System.create(
    state=state,
    dt=DT,
    mat_table=mat,
    force_model_type="facet_facet_spring",
    domain_type="reflect",
    domain_kw={"box_size": jnp.array([*TRAY, BASE + COLUMN + 4.0])},
    collider_type="neighbor_list",
    # The list holds the three nodes of each triangle. The settled pile needs about 225 pairs for each node.
    collider_kw={"cutoff": 1.0, "skin": 0.12, "max_neighbors": 15},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G]), "force_functions": ((drag, True),)},
)
state, system = jdem.System.initialize(state, system)
triangles = sum(len(shapes[k][1]) for k in kind)
print(f"{len(kind):,} bodies, {triangles:,} triangles, {state.N:,} nodes", flush=True)

strides = [0] + [STEPS // FRAMES] * FRAMES
state, system, times = record("polyhedra", state, system, strides, writers=("facet_spheres",))
system.check_overflow()
speed = np.linalg.norm(np.asarray(state.vel), axis=1).max()
print(
    f"{STEPS:,} steps in {times[-1]:.0f} s (with compilation); {steady(state.N, strides, times):.1f} million node-steps/s after compilation; "
    f"{int(system.collider.n_build_times):,} neighbor-list builds; {int(system.collider.row_offsets[-1]):,} pairs in the list; "
    f"the fastest body moves at {speed:.3f} at the end",
    flush=True,
)
nodes = load("polyhedra", "facet_spheres")

# The place and the turn of each body come from the three nodes of its first triangle.
start = np.concatenate([[0], np.cumsum([3 * len(shapes[k][1]) for k in kind])])[:-1]
corner = np.stack([shapes[k][0][shapes[k][1][0]] for k in kind])  # the same three nodes before the rain


def axes(p):
    """A frame on three points: two edges and their normal, as columns."""
    u, v = p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :]
    return np.stack([u, v, np.cross(u, v)], -1)


to_body = np.linalg.inv(axes(corner))
drawn = [surface(points, radius, 2 if radius == SHARP else 6) for points, _, radius, _, _ in shapes]
owner = np.concatenate([np.full(len(drawn[k][0]), i) for i, k in enumerate(kind)])
local = np.concatenate([drawn[k][0] for k in kind])
normal = np.concatenate([drawn[k][1] for k in kind])
first = np.concatenate([[0], np.cumsum([len(drawn[k][0]) for k in kind])])[:-1]
cells = np.concatenate([drawn[k][2] + first[i] for i, k in enumerate(kind)])
colors = PALETTE[[shapes[k][3] for k in kind]][owner]


def place(frame):
    """Vertices and normals of all the bodies in one frame."""
    world = frame[start[:, None] + np.arange(3)]
    turn = axes(world) @ to_body
    shift = world[:, 0] - np.einsum("bij,bj->bi", turn, corner[:, 0])
    return np.einsum("vij,vj->vi", turn[owner], local) + shift[owner], np.einsum("vij,vj->vi", turn[owner], normal)


scene = Scene((1280, 560), ao_radius=0.9)
scene.renderer.SetSSAOBias(0.08)  # the bias of the spheres draws stripes on flat faces
# Scene.mesh computes the normals from the triangles. This surface has exact normals, so its actor takes them.
data = vtk.vtkPolyData()
data.SetPoints(vtk.vtkPoints())
polys = vtk.vtkCellArray()
polys.SetData(3, numpy_to_vtkIdTypeArray(cells.astype(np.int64).ravel(), deep=True))
data.SetPolys(polys)
data.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(colors), deep=True))
mapper = vtk.vtkPolyDataMapper()
mapper.SetInputData(data)
actor = vtk.vtkActor()
actor.SetMapper(mapper)
actor.GetProperty().SetAmbient(0.24)
actor.GetProperty().SetDiffuse(0.82)
actor.GetProperty().SetSpecular(0.15)
actor.GetProperty().SetSpecularPower(30)
scene.renderer.AddActor(actor)

# The tray: a floor and glass walls.
w, d, h = *TRAY, 10.5
box = np.array([[x, y, z] for z in (0, h) for x, y in ((0, 0), (w, 0), (w, d), (0, d))], float)
scene.mesh(box[:4] - [0, 0, 0.02], [[0, 1, 2], [0, 2, 3]], rgb(FLOOR), flat=True)
walls = [[i, (i + 1) % 4, 4 + i] for i in range(4)] + [[(i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
scene.mesh(box, walls, rgb("#c9d1d9"), opacity=0.07)
scene.camera((w / 2 + 5, -60, 29), (w / 2, d / 2, 4.05), angle=12.2)

font = ImageFont.truetype(font_path(), 14)
frames = []
for frame in nodes:
    vertices, turned = place(frame)
    data.GetPoints().SetData(numpy_to_vtk(vertices.astype(np.float32), deep=True))
    data.GetPointData().SetNormals(numpy_to_vtk(turned.astype(np.float32), deep=True))
    data.Modified()
    image = Image.fromarray(scene.frame())
    for column, name, radius in ((372, "sharp", SHARP), (892, "rounded", ROUND)):
        ImageDraw.Draw(image).text((column, 541), f"{name}: edge radius {radius}", fill=STEEL, font=font, anchor="mm")
    frames.append(np.asarray(image))
save("polyhedra", *one_shot(frames, ms=60, hold_start=600, hold_end=2200), max_mb=4.0)
