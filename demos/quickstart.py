# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""The quick start of README.md, and the same box with the system of its second block.

This script runs the two Python blocks of the quick start as they are in the
README, so the animation shows what that code does.
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import vtk
from PIL import Image, ImageDraw, ImageFont

from common import FLOOR, FRAMES, PALETTE, STEEL, Scene, font_path, load, one_shot, rgb, save

readme = Path(__file__).resolve().parents[1] / "README.md"
first, second = re.findall(r"```python\n(.*?)```", readme.read_text(), flags=re.S)[:2]
# The second block is a different system for the same run.
grains, count = re.subn(r"system = jdem\.System\.create\(.*?\n\)\n", lambda _: second, first, flags=re.S)
assert count == 1 and "System.step" in first and "System.create" in second

SHOWN = 110  # frames in the animation: the bed of grains has formed after 5 s
runs = {}
for title, name, code in (("Quick start", "quickstart", first), ("With frictional grains", "quickstart_grains", grains)):
    (FRAMES / name).mkdir(parents=True, exist_ok=True)
    os.chdir(FRAMES / name)  # the block writes its VTK files to ./frames
    start = time.time()
    exec(compile(code, f"README.md, {title}", "exec"), {})
    print(f"{title}: {time.time() - start:.1f} s with compilation and output", flush=True)
    runs[title] = load(f"{name}/frames")[:SHOWN]

LOW, HIGH = -4.0, 16.0  # the box of the quick start
pos = next(iter(runs.values()))
layer = np.argsort(np.argsort(pos[0, :, 2])) * 10 // pos.shape[1]  # ten layers of the grid
scene = Scene((640, 480), ao_radius=1.5)
move = scene.spheres(pos[0], np.full(pos.shape[1], 0.5), PALETTE[layer % len(PALETTE)])
# The box: its far walls, and its edges.
corner = np.array([[x, y, z] for z in (LOW, HIGH) for y in (LOW, HIGH) for x in (LOW, HIGH)])
faces = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
         [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]  # fmt: skip
scene.mesh(corner, faces, rgb(FLOOR), inside=True)
edges = vtk.vtkOutlineSource()
edges.SetBounds(LOW, HIGH, LOW, HIGH, LOW, HIGH)
mapper = vtk.vtkPolyDataMapper()
mapper.SetInputConnection(edges.GetOutputPort())
actor = vtk.vtkActor()
actor.SetMapper(mapper)
actor.GetProperty().SetColor(*(rgb(STEEL) / 255.0))
actor.GetProperty().SetLineWidth(2)
actor.GetProperty().LightingOff()
scene.renderer.AddActor(actor)
target = np.array([6.0, 6.0, 5.0])
azimuth, elevation = np.radians(28), np.radians(16)
eye = 92.0 * np.array(
    [np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)]
)
scene.camera(target + eye, target, angle=17.5)

font = ImageFont.truetype(font_path(), 15)
panels = []
for title, pos in runs.items():
    panel = []
    for p in pos:
        move(p)
        image = Image.fromarray(scene.frame())
        ImageDraw.Draw(image).text((16, 20), title, fill=STEEL, font=font, anchor="lm")
        panel.append(np.asarray(image))
    panels.append(panel)
frames = [np.concatenate(pair, 1) for pair in zip(*panels)]
if os.environ.get("JAXDEM_README_PREVIEW"):  # a few frames, to check the camera
    Image.fromarray(np.concatenate(frames[:: len(frames) // 4][:4])).save(os.environ["JAXDEM_README_PREVIEW"])
else:
    save("quickstart", *one_shot(frames, ms=50, hold_start=600, hold_end=1500), max_mb=3.0, corner=10)
