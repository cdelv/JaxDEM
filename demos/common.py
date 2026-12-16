# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Shared drawing and encoding helpers for the README animations.

Each scene script in this folder runs one JaxDEM simulation and saves its
frames with ``jdem.VTKWriter``. Then it reads the frames back, draws them with
VTK (offscreen sphere impostors and ambient occlusion), and writes one looping
WebP to ``docs/source/_static/readme``. To rebuild one animation, run
its script, for example ``python demos/cloth.py``. The scripts need
``JaxDEM[io]``, Pillow, and a GPU with OpenGL.

``check_snippets.py`` runs the Python blocks of ``README.md``.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import vtk
from PIL import Image, ImageDraw

import jaxdem as jdem
from vtkmodules.util.numpy_support import (
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
    vtk_to_numpy,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "source" / "_static" / "readme"
# The VTK frames of each scene. A full rebuild writes about 30 GB here.
FRAMES = Path(os.environ.get("JAXDEM_README_FRAMES", Path(__file__).resolve().parent / "frames"))
BG = "#0d1117"  # GitHub dark canvas, so the frames have no visible edge in dark mode
SAND = ("#e9c46a", "#f4a261", "#e76f51", "#2a9d8f", "#f1faee")
SLATE, STEEL, FLOOR = "#484f58", "#8b949e", "#21262d"


def rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i : i + 2], 16) for i in (0, 2, 4)], np.uint8)


PALETTE = np.stack([rgb(c) for c in SAND])


def font_path(weight: str = "Bold") -> str:
    """Return the title font. Set JAXDEM_README_FONT to use a different one."""
    adwaita = "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf"
    if "JAXDEM_README_FONT" in os.environ:
        return os.environ["JAXDEM_README_FONT"]
    if Path(adwaita).is_file():
        return adwaita
    from matplotlib import font_manager

    return font_manager.findfont(f"DejaVu Sans:{weight.lower()}")


def hcp(nx: int, ny: int, nz: int) -> np.ndarray:
    """Centers of a hexagonal close packing of unit-diameter spheres."""
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    x = i + 0.5 * ((j + k) % 2)
    y = (j + (k % 2) / 3.0) * np.sqrt(3) / 2
    return np.stack([x, y, k * np.sqrt(2 / 3)], -1).reshape(-1, 3).astype(float)


# ---------------------------------------------------------------------------
# Simulation output: write the frames with jdem.VTKWriter, then read them back
# ---------------------------------------------------------------------------


def snapshot(state, system):
    """What a frame keeps. The writer does not need the neighbor list, and it is large."""
    return state, replace(system, collider=None)


def rollout(writer, state, system, strides):
    """Advance the simulation and give ``writer`` one frame after each stride.

    Return the new state, the new system, and the wall time in seconds after
    each frame. The writer saves in the background, so the simulation does not
    wait for the disk.
    """
    strides = [int(stride) for stride in np.asarray(strides)]
    start, times = time.time(), []
    for stride in strides:
        if stride:  # step_dynamic compiles one time for each system, for any number of steps
            state, system = jdem.System.step_dynamic(state, system, n=stride)
        writer.save(*snapshot(state, system))
        jax.block_until_ready(state.pos)
        times.append(time.time() - start)
    return state, system, np.array(times)


def steady(n: int, strides, times) -> float:
    """Millions of particle-steps for each second, without the compilation.

    The first frame that has time steps is left out, because its time has the compilation.
    """
    strides = np.asarray(strides)
    first = int(np.argmax(strides > 0))
    return n * strides[first + 1 :].sum() / (times[-1] - times[first]) / 1e6


def record(name: str, state, system, strides, *, writers=("spheres",)):
    """Run one simulation and save its frames with ``jdem.VTKWriter`` in ``FRAMES/name``.

    The files are complete when this function returns. See ``rollout``.
    """
    with jdem.VTKWriter(directory=FRAMES / name, writers=list(writers), clean=True) as writer:
        return rollout(writer, state, system, strides)


def load(name: str, writer: str = "spheres", *, also=(), batch: int = 0):
    """Read the frames of one scene. Return the positions, shape (frames, N, 3),
    and one array for each name in ``also`` (a field of the state, for example ``"vel"``)."""
    reader = vtk.vtkXMLPolyDataReader()
    columns = [[] for _ in ("pos", *also)]
    for path in sorted((FRAMES / name / f"batch_{batch:08d}").glob(f"{writer}_*.vtp")):
        reader.SetFileName(str(path))
        reader.UpdateInformation()
        reader.GetPointDataArraySelection().DisableAllArrays()
        for field in also:
            reader.GetPointDataArraySelection().EnableArray(field)
        reader.Update()
        data = reader.GetOutput()
        columns[0].append(vtk_to_numpy(data.GetPoints().GetData()).copy())
        for column, field in zip(columns[1:], also):
            column.append(vtk_to_numpy(data.GetPointData().GetArray(field)).copy())
    arrays = [np.stack(column) for column in columns]
    return arrays if also else arrays[0]


def sheet(nx: int, ny: int):
    """Triangular lattice: node positions, triangles, edges, hinges, node neighbors."""
    j, i = np.mgrid[:ny, :nx]
    xy = np.stack([i + 0.5 * (j % 2), j * np.sqrt(3) / 2], -1).reshape(-1, 2)
    i, j = i[:-1, :-1], j[:-1, :-1]
    p00, p10, p01, p11 = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
    odd = (j % 2 == 1)[..., None]
    lower = np.where(odd, np.stack([p00, p10, p11], -1), np.stack([p00, p10, p01], -1))
    upper = np.where(odd, np.stack([p00, p11, p01], -1), np.stack([p10, p11, p01], -1))
    triangles = np.concatenate([lower.reshape(-1, 3), upper.reshape(-1, 3)])
    # Each triangle has three sides. A side that two triangles share is a hinge.
    sides = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    edges, edge_of, count = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
    owner = np.repeat(np.arange(len(triangles)), 3)[np.argsort(edge_of.ravel(), kind="stable")]
    first = (np.cumsum(count) - count)[count == 2]
    hinges = np.stack([owner[first], owner[first + 1]], 1)
    neighbors = np.full((len(xy), 6), -1)
    filled = np.zeros(len(xy), int)
    for a, b in np.concatenate([edges, edges[:, ::-1]]):
        neighbors[a, filled[a]] = b
        filled[a] += 1
    return xy, triangles, edges, hinges, neighbors


def shell(stretch: float, poisson: float, bend: float):
    """Edge, area and hinge stiffness (el, em, eb) that give a sheet() lattice the moduli of a thin sheet.

    ``stretch`` is the Young's modulus times the thickness and ``bend`` is the bending
    rigidity. The results have the units of the inputs. Edge springs k alone give a shear
    modulus of sqrt(3) k / 4 and a Poisson ratio of 1/3. The area term moves the Poisson
    ratio, and it is negative below 1/3. Hinges eb give a bending rigidity of 1.5 eb. The
    Gaussian rigidity is always -4/3 of the bending rigidity (a plate has -(1 - poisson)),
    which changes only how a free edge curls. These numbers agree within 1 % with the
    moduli that the model has on a flat lattice.
    """
    shear = stretch / (2 * (1 + poisson))
    return 4 * shear / np.sqrt(3), stretch * poisson / (1 - poisson**2) - shear, 2 * bend / 3


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _points(xyz: np.ndarray) -> vtk.vtkDataArray:
    return numpy_to_vtk(np.ascontiguousarray(xyz, np.float32), deep=True)


def _colors(colors: np.ndarray) -> vtk.vtkDataArray:
    array = numpy_to_vtk(np.ascontiguousarray(colors, np.uint8), deep=True)
    array.SetName("color")
    return array


class Scene:
    """An offscreen VTK scene, drawn at twice the output size and averaged down."""

    def __init__(self, size: tuple[int, int], ao_radius: float, oversample: int = 2):
        self.size, self.oversample = size, oversample
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(*(rgb(BG) / 255.0))
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(0)
        self.window.AddRenderer(self.renderer)
        self.window.SetSize(size[0] * oversample, size[1] * oversample)
        self.renderer.UseSSAOOn()
        self.renderer.SetSSAORadius(ao_radius)
        self.renderer.SetSSAOBias(0.02)
        self.renderer.SetSSAOKernelSize(128)
        self.renderer.SSAOBlurOn()
        self.renderer.RemoveAllLights()
        self.renderer.AutomaticLightCreationOff()
        for direction, intensity in (
            ((-0.45, -0.75, 1.0), 0.95),
            ((0.9, -0.3, 0.35), 0.30),
            ((0.0, 0.8, 0.6), 0.18),
        ):
            light = vtk.vtkLight()
            light.SetLightTypeToSceneLight()
            light.SetPositional(False)
            light.SetPosition(*direction)
            light.SetFocalPoint(0, 0, 0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)

    def spheres(self, pos, rad, colors, specular: float = 0.18):
        """Add spheres. Return ``update(pos, colors=None)`` to move and recolor them."""
        pos = np.asarray(pos)
        if pos.shape[1] == 2:
            pos = np.concatenate([pos, np.zeros((len(pos), 1))], 1)
        points = vtk.vtkPoints()
        points.SetData(_points(pos))
        data = vtk.vtkPolyData()
        data.SetPoints(points)
        cells = vtk.vtkCellArray()
        cells.SetData(1, numpy_to_vtkIdTypeArray(np.arange(len(pos), dtype=np.int64), deep=True))
        data.SetVerts(cells)
        radius = numpy_to_vtk(np.ascontiguousarray(rad, np.float32), deep=True)
        radius.SetName("radius")
        data.GetPointData().AddArray(radius)
        colors = np.asarray(colors)
        if colors.ndim == 1:
            colors = np.tile(colors, (len(pos), 1))
        data.GetPointData().SetScalars(_colors(colors))
        mapper = vtk.vtkOpenGLSphereMapper()
        mapper.SetInputData(data)
        mapper.SetScaleArray("radius")
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetAmbient(0.22)
        prop.SetDiffuse(0.85)
        prop.SetSpecular(specular)
        prop.SetSpecularPower(24)
        self.renderer.AddActor(actor)

        def update(new_pos, new_colors=None) -> None:
            new_pos = np.asarray(new_pos)
            if new_pos.shape[1] == 2:
                new_pos = np.concatenate([new_pos, np.zeros((len(new_pos), 1))], 1)
            points.SetData(_points(new_pos))
            if new_colors is not None:
                data.GetPointData().SetScalars(_colors(new_colors))
            points.Modified()
            data.Modified()

        return update

    def mesh(self, vertices, faces, colors, *, smooth=False, flat=False, opacity=1.0, inside=False, back=None):
        """Add a triangle mesh. Return ``update(vertices)`` to move it.

        ``colors`` is one color for the mesh or one color for each vertex.
        ``flat`` draws the unlit color, used for the floor and back plates.
        ``inside`` hides the faces that point at the camera, so a closed
        vessel shows its far wall and its contents. ``back`` is the color of
        the second side of a sheet.
        """
        points = vtk.vtkPoints()
        points.SetData(_points(vertices))
        data = vtk.vtkPolyData()
        data.SetPoints(points)
        cells = vtk.vtkCellArray()
        ids = np.ascontiguousarray(faces, np.int64).ravel()
        cells.SetData(3, numpy_to_vtkIdTypeArray(ids, deep=True))
        data.SetPolys(cells)
        colors = np.asarray(colors)
        if colors.ndim == 2:
            data.GetPointData().SetScalars(_colors(colors))
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(data)
        if smooth:
            normals.SplittingOff()
            normals.ConsistencyOn()
            normals.AutoOrientNormalsOn()
        else:
            normals.SplittingOn()
            normals.SetFeatureAngle(30)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        if colors.ndim == 1:
            prop.SetColor(*(colors / 255.0))
        prop.SetAmbient(1.0 if flat else 0.24)
        prop.SetDiffuse(0.0 if flat else 0.82)
        prop.SetSpecular(0.25 if smooth else 0.0 if flat else 0.1)
        prop.SetSpecularPower(30)
        prop.SetOpacity(opacity)
        prop.SetFrontfaceCulling(inside)
        self.renderer.AddActor(actor)
        if back is not None:
            # The colors of the vertices go on the two sides of a face, so the second side is a second actor.
            prop.SetBackfaceCulling(True)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(normals.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().DeepCopy(prop)
            actor.GetProperty().SetColor(*(back / 255.0))
            actor.GetProperty().SetBackfaceCulling(False)
            actor.GetProperty().SetFrontfaceCulling(True)
            self.renderer.AddActor(actor)

        def update(new_vertices) -> None:
            points.SetData(_points(new_vertices))
            points.Modified()
            data.Modified()

        return update

    def floor(self, z: float, extent: float = 4000.0) -> None:
        """Add a ground plane in the background color. Only its occlusion shadows show."""
        corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * extent
        self.mesh(corners + [0, 0, z], [[0, 1, 2], [0, 2, 3]], rgb(BG), flat=True)

    def camera(self, position, target, *, up=(0, 0, 1), angle=None, height=None) -> None:
        """Aim the camera. ``angle`` is the vertical field of view of a
        perspective camera. ``height`` is the visible height of an orthographic one."""
        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(*position)
        cam.SetFocalPoint(*target)
        cam.SetViewUp(*up)
        if height is not None:
            cam.ParallelProjectionOn()
            cam.SetParallelScale(height / 2)
        else:
            cam.SetViewAngle(angle)

    def frame(self) -> np.ndarray:
        self.renderer.ResetCameraClippingRange()
        self.window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.SetInputBufferTypeToRGB()
        grab.ReadFrontBufferOff()
        grab.Update()
        image = grab.GetOutput()
        width, height, _ = image.GetDimensions()
        pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(height, width, 3)[::-1]
        s = self.oversample
        return pixels.reshape(height // s, s, width // s, s, 3).mean((1, 3)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    t = t * t * (3 - 2 * t)
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t).astype(np.uint8)


def one_shot(frames, ms=50, hold_start=50, hold_end=1600, fade=8):
    """Timeline for an event: play, hold the last frame, then fade to the first one."""
    sequence = list(frames)
    durations = [hold_start] + [ms] * (len(frames) - 2) + [hold_end]
    for k in range(1, fade + 1):
        sequence.append(_blend(frames[-1], frames[0], k / (fade + 1)))
        durations.append(ms)
    return sequence, durations


def steady_loop(frames, period: int, fade: int, ms=50):
    """Timeline for a steady flow. ``frames`` holds more than ``period`` frames.
    The first ``fade`` frames blend in from the frames one period later."""
    sequence = list(frames[:period])
    for i in range(fade):
        sequence[i] = _blend(frames[period + i], frames[i], (i + 1) / (fade + 1))
    return sequence, [ms] * period


def save(name: str, sequence, durations, max_mb: float, corner: int = 8) -> None:
    """Write ``OUT/name.webp`` with rounded corners, at the best quality under ``max_mb``."""
    OUT.mkdir(parents=True, exist_ok=True)
    height, width = sequence[0].shape[:2]
    mask = Image.new("L", (width * 4, height * 4), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width * 4 - 1, height * 4 - 1), corner * 4, fill=255)
    alpha = np.asarray(mask.resize((width, height), Image.LANCZOS))[..., None]
    images = [Image.fromarray(np.concatenate([f, alpha], -1)) for f in sequence]
    path = OUT / f"{name}.webp"
    for quality in (62, 54, 46, 40, 34, 28):
        images[0].save(
            path, save_all=True, append_images=images[1:], duration=list(durations),
            loop=0, quality=quality, method=4, minimize_size=True,
        )
        size = path.stat().st_size / 1e6
        if size <= max_mb:
            break
    seconds = sum(durations) / 1000
    print(f"{path.name}: {size:.2f} MB, quality {quality}, {len(images)} frames, {seconds:.1f} s")
