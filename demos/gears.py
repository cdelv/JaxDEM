# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Three gear robots build a tower. A policy trained with JaxDEM[rl] drives them.

Each gear is one rigid body of 120 spheres with one DC motor. One policy
drives each gear. It reads the velocity, the spin and the height of its gear,
the motor voltage, and two sets of 16 range readings: one for the free target
sites and one for the other gears and the walls. Its only output is the motor
voltage. A short-range attraction pulls two gears together, and the teeth
carry the load between them. The reward counts the target sites that have a
gear, and any gear can take any site.

This script does not train and does not run the policy. It replays test
episodes of the trained policy, which ``gears_episodes.npz`` holds: the
center, the angle and the motor voltage of each gear after each two commands.
The large panel is one episode. The small panels are the first six episodes
of the test set of 128. The script builds the JaxDEM state of each frame and
saves it with the VTK writer, as the other scenes do.

Units: the gear radius is 1, and one time unit is 0.0495 s for a gear of 24 mm.
"""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import jaxdem as jdem
from common import BG, FLOOR, FRAMES, PALETTE, STEEL, Scene, font_path, load, one_shot, rgb, save

SECOND = 0.049461936683  # one time unit in seconds
CAPTURE = 1.0  # a site has a gear if the center of the gear is closer than this
WALL, GROUND = 10.0, 1.0  # the box is 10 radii wide, and the floor is at y = 1
STRIDE = 2  # draw each second saved frame
data = np.load(Path(__file__).with_name("gears_episodes.npz"))
gear, sites, voltage, clock = data["gear"], data["sites"], data["voltage"][:, ::STRIDE], data["time"][::STRIDE] * SECOND
episodes, frames, n = data["centers"].shape[:3]
beads = len(gear)

# One JaxDEM state for each frame: three clumps in 2D. Save the frames with the VTK writer.
for k in range(episodes):
    states = []
    for center, angle in zip(data["centers"][k], data["angle"][k]):
        turn = jnp.stack((jnp.cos(angle / 2), 0 * angle, 0 * angle, jnp.sin(angle / 2)), -1)
        states.append(
            jdem.State.create(
                pos=jnp.repeat(jnp.asarray(center), beads, axis=0),
                pos_p=jnp.tile(gear[:, :2], (n, 1)),
                rad=jnp.tile(gear[:, 2], n),
                q=jnp.repeat(turn, beads, axis=0),
                clump_id=jnp.repeat(jnp.arange(n), beads),
            )
        )
    system = jdem.System.create(state_shape=states[0].shape, domain_type="reflect", domain_kw={"box_size": jnp.full(2, WALL)})
    trajectory = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    systems = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (frames, *jnp.shape(leaf))), system)
    # The writer names each file by the step count. The time step of the simulation was 5e-4.
    systems = replace(systems, time=jnp.asarray(data["time"]), step_count=jnp.asarray(np.rint(data["time"] / 5e-4), int))
    with jdem.VTKWriter(directory=FRAMES / "gears" / f"episode_{k}", writers=["spheres"], clean=True) as writer:
        writer.save(trajectory, systems, trajectory=True)

# Read the frames back. The center of a gear is the mean of its spheres, and its first sphere gives the angle.
pos = np.stack([load(f"gears/episode_{k}")[::STRIDE, :, :2] for k in range(episodes)]).reshape(episodes, -1, n, beads, 2)
centers = pos.mean(3)
angles = np.arctan2(*(pos[:, :, :, 0] - centers)[..., ::-1].transpose(3, 0, 1, 2)) - np.arctan2(gear[0, 1], gear[0, 0])
reach = np.linalg.norm(centers[:, :, :, None] - sites[:, None, None], axis=-1)  # gear to site
taken = (reach < CAPTURE).any(2)  # (episode, frame, site)
tower = taken.all(2) & ((reach < CAPTURE).sum(3) == 1).all(2)  # each site has a gear, and each gear has one site

COLORS = PALETTE[[0, 2, 3]]
ring = np.linspace(0, 2 * np.pi, 49)[:-1]
SPOKE, HUB, RIM = 0.05, 0.17, 0.955


def wheel() -> tuple[np.ndarray, np.ndarray]:
    """The picture of one gear body at the origin: a dark disk, three spokes and a hub."""
    disk = np.stack([RIM * np.cos(ring), RIM * np.sin(ring), np.full(48, -0.06)], 1)
    hub = np.stack([HUB * np.cos(ring), HUB * np.sin(ring), np.full(48, -0.02)], 1)
    fan = lambda first: [[first, first + 1 + i, first + 1 + (i + 1) % 48] for i in range(48)]
    vertices = [np.array([[0, 0, -0.06]]), disk, np.array([[0, 0, -0.02]]), hub]
    faces = fan(0) + fan(49)
    for a in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        along, across = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
        corners = [along * r + across * s + [0, 0, -0.03] for r in (0.0, RIM - 0.03) for s in (-SPOKE, SPOKE)]
        first = sum(len(v) for v in vertices)
        vertices.append(np.array(corners))
        faces += [[first, first + 1, first + 3], [first, first + 3, first + 2]]
    return np.concatenate(vertices), np.array(faces)


def panel(size, window, bright: float):
    """A scene with a floor, two walls, three gears and three site marks. Return ``draw(episode, frame)``."""
    (x0, x1), (y0, y1) = window
    scene = Scene(size, ao_radius=0.35)
    scene.renderer.RemoveAllLights()
    for direction, intensity in (((-0.5, 0.8, 1.0), 0.95), ((0.8, 0.2, 0.5), 0.30)):
        light = __import__("vtk").vtkLight()
        light.SetLightTypeToSceneLight()
        light.SetPositional(False)
        light.SetPosition(*direction)
        light.SetFocalPoint(0, 0, 0)
        light.SetIntensity(intensity)
        scene.renderer.AddLight(light)
    quad = lambda a, b, c, d, z: np.array([[a, c, z], [b, c, z], [b, d, z], [a, d, z]], float)
    square = [[0, 1, 2], [0, 2, 3]]
    scene.mesh(quad(-50, 60, -50, 60, -0.3), square, rgb(BG), flat=True)  # back plate: only its shadows show
    scene.mesh(quad(-50, 60, -50, GROUND, 0.0), square, rgb(FLOOR), flat=True)
    for x in (0.0, WALL):
        scene.mesh(quad(x - 0.03, x + 0.03, GROUND, 60, 0.0), square, rgb(FLOOR), flat=True)
    shape, faces = wheel()
    dark = [(bright * c + (1 - bright) * rgb(BG)).astype(np.uint8) for c in COLORS]
    part = np.concatenate([np.full(98, 0), np.full(len(shape) - 98, 1)])  # 0: disk, 1: hub and spokes
    bodies = [
        scene.mesh(shape, faces, np.where(part[:, None] == 0, dark[g], (0.55 * COLORS[g] + 0.45 * dark[g])).astype(np.uint8), flat=True)
        for g in range(n)
    ]
    spheres = scene.spheres(pos[0, 0].reshape(-1, 2), np.tile(gear[:, 2], n), np.repeat(COLORS, beads, axis=0))
    scene.camera(((x0 + x1) / 2, (y0 + y1) / 2, 80.0), ((x0 + x1) / 2, (y0 + y1) / 2, 0.0), up=(0, 1, 0), height=y1 - y0)
    scale = size[1] / (y1 - y0)

    def draw(k: int, f: int) -> Image.Image:
        spheres(pos[k, f].reshape(-1, 2))
        for g in range(n):
            c, s = np.cos(angles[k, f, g]), np.sin(angles[k, f, g])
            turned = shape @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            bodies[g](turned + [*centers[k, f, g], 0.0])
        image = Image.fromarray(scene.frame())
        pen = ImageDraw.Draw(image)
        for site, full in zip(sites[k], taken[k, f]):  # a cross for each target site
            x, y = (site[0] - x0) * scale, (y1 - site[1]) * scale
            arm, color = 0.11 * scale, "#f1faee" if full else STEEL
            pen.line([(x - arm, y), (x + arm, y)], fill=color, width=max(2, round(scale / 28)))
            pen.line([(x, y - arm), (x, y + arm)], fill=color, width=max(2, round(scale / 28)))
        return image

    return draw


W, H = 1280, 560
LARGE, SMALL = (720, 560), (256, 160)
large = panel(LARGE, ((-0.14, 10.14), (0.42, 8.42)), bright=0.30)
small = panel(SMALL, ((-0.1, 10.1), (0.82, 7.195)), bright=0.50)
title, text, tiny = (ImageFont.truetype(font_path(), size) for size in (22, 19, 16))
LEFT, TOP, GAP = 748, 46, 10  # the grid of small panels

images = []
for f in range(pos.shape[1]):
    image = Image.new("RGB", (W, H), BG)
    image.paste(large(0, f), (0, 0))
    pen = ImageDraw.Draw(image)
    pen.text((22, 16), f"{clock[f]:.2f} s", fill="#e6edf3", font=title)
    pen.text((22, 48), "motor voltage", fill=STEEL, font=text)
    for g in range(n):  # one bar for each gear, from -1 to +1
        y, mid, half = 80 + 16 * g, 82, 60
        pen.rectangle((22, y, 22 + 2 * half, y + 9), fill=FLOOR)
        end = mid + half * float(voltage[0, f, g])
        pen.rectangle((min(mid, end), y, max(mid, end), y + 9), fill=tuple(COLORS[g]))
        pen.line([(mid, y - 2), (mid, y + 11)], fill=STEEL, width=1)
    pen.text((LEFT, 13), "the first six test episodes of 128", fill=STEEL, font=text)
    for k in range(1, episodes):
        x, y = LEFT + ((k - 1) % 2) * (SMALL[0] + GAP), TOP + ((k - 1) // 2) * (SMALL[1] + GAP)
        image.paste(small(k, f), (x, y))
        pen.rectangle((x, y, x + SMALL[0] - 1, y + SMALL[1] - 1), outline=FLOOR)
        if tower[k, f]:
            pen.text((x + SMALL[0] - 8, y + 6), "tower", fill="#f1faee", font=tiny, anchor="ra")
    if tower[0, f]:
        pen.text((LARGE[0] - 24, 16), "tower", fill="#f1faee", font=title, anchor="ra")
    images.append(np.asarray(image))

print(f"tower in the large panel from {clock[np.argmax(tower[0])]:.2f} s; small panels at the end: {tower[1:, -1].tolist()}")
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:  # stills for a check: python gears.py out_dir
        for f in (0, 30, 60, 90, 120, len(images) - 1):
            Image.fromarray(images[f]).save(Path(sys.argv[1]) / f"gears_{f:03d}.png")
    else:
        save("gears", *one_shot(images, ms=50, hold_start=500, hold_end=1800), max_mb=3.0)
