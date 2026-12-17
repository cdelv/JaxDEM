# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""VTK writer for facet geometry."""

from __future__ import annotations

import jax

from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any
from functools import partial

import numpy as np

from . import VTKBaseWriter

if TYPE_CHECKING:  # pragma: no cover
    from ..state import State
    from ..system import System


@VTKBaseWriter.register("facets")
@dataclass(slots=True)
class VTKFacetsWriter(VTKBaseWriter):
    """A :class:`VTKBaseWriter <jaxdem.writers.VTKBaseWriter>` that writes facets as thickened VTK cells.

    The writer gathers each unique facet incidence and unwraps its vertices in
    one domain displacement call using each facet's first vertex. In 2D it expands each
    2-vertex facet into a convex-hull polygon that covers the facet plus
    its thickness, or a quad when the hull is not available. In 3D it
    expands each 3-vertex facet into a convex-hull triangle mesh, or a
    flat prism when the hull is not available. It also attaches per-vertex
    :class:`State <jaxdem.state.State>` fields and quaternion components as ``PointData`` arrays.
    Each expanded point inherits the fields of its source vertex.
    The expansion radius is ``state.rad`` at each face's first vertex,
    matching the facet contact law.
    """

    @classmethod
    def is_active(cls, state: State, system: System) -> bool:
        return bool(
            np.any(np.asarray(state.facet_id) != -1)
            or np.any(np.asarray(state.facet_ids_extra) != -1)
        )

    @classmethod
    @partial(jax.named_call, name="VTKFacetsWriter.write")
    def write(
        cls,
        state: State,
        system: System,
        filename: Path,
        binary: bool,
    ) -> None:
        import vtk  # type: ignore[import-untyped]
        import vtk.util.numpy_support as vtk_np  # type: ignore[import-untyped]

        pos = np.asarray(state.pos)
        facet_ids = np.concatenate(
            (np.asarray(state.facet_id)[:, None], np.asarray(state.facet_ids_extra)),
            axis=-1,
        )
        facet_vertices = np.concatenate(
            (
                np.asarray(state.facet_vertices)[:, None, :],
                np.asarray(state.facet_vertices_extra),
            ),
            axis=-2,
        )
        valid = facet_ids >= 0
        if not np.any(valid):
            return  # No facets to write

        # Shared vertices carry several incidences; a face need not have any
        # occurrence in the legacy field. Gather complete explicit connectivity
        # once per ID and keep the physical source node for every virtual point.
        unique_ids, first_face = np.unique(facet_ids[valid], return_index=True)
        source_nodes = facet_vertices[valid][first_face].reshape(-1)
        f_pos = pos[source_nodes]
        f_facet = np.repeat(unique_ids, state.dim)
        thick_arr = np.asarray(state.rad)[source_nodes]

        # Group vertices and unwrap them relative to each facet's first vertex.
        unique_facets, first, inverse = np.unique(
            f_facet, return_index=True, return_inverse=True
        )
        reference = f_pos[first][inverse]
        f_pos = reference + np.asarray(
            system.domain.displacement(f_pos, reference, system)
        )

        # Fibonacci sphere for 3D Minkowski expansion
        samples = 42
        phi = np.pi * (3.0 - np.sqrt(5.0))
        y_sph = 1 - (np.arange(samples) / float(samples - 1)) * 2
        radius_sph = np.sqrt(1 - y_sph * y_sph)
        theta_sph = phi * np.arange(samples)
        x_sph = np.cos(theta_sph) * radius_sph
        z_sph = np.sin(theta_sph) * radius_sph
        sphere_pts = np.column_stack((x_sph, y_sph, z_sph))

        # Circle for 2D Minkowski expansion
        theta_circ = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        circle_pts = np.column_stack((np.cos(theta_circ), np.sin(theta_circ)))

        new_pos = []
        new_thick = []
        point_source_idx: Any = []
        cells = vtk.vtkCellArray()

        pt_idx = 0
        try:
            from scipy.spatial import ConvexHull  # type: ignore[import-untyped]
        except ImportError:
            ConvexHull = None

        for i in range(len(unique_facets)):
            idx = np.where(inverse == i)[0]

            if len(idx) == 2 and pos.shape[-1] == 2:
                # 2D line
                p0, p1 = f_pos[idx[0]], f_pos[idx[1]]
                t = thick_arr[idx[0]]

                if ConvexHull is not None and t > 0:
                    R = t
                    pts = np.vstack([p0 + circle_pts * R, p1 + circle_pts * R])
                    hull = ConvexHull(pts, qhull_options="QJ")
                    ordered_pts = pts[hull.vertices]
                    new_pos.extend(ordered_pts)
                    new_thick.extend([t] * len(ordered_pts))
                    point_source_idx.extend(
                        np.repeat(idx, len(circle_pts))[hull.vertices]
                    )

                    poly_cell = vtk.vtkPolygon()
                    poly_cell.GetPointIds().SetNumberOfIds(len(ordered_pts))
                    for j in range(len(ordered_pts)):
                        poly_cell.GetPointIds().SetId(j, pt_idx + j)
                    cells.InsertNextCell(poly_cell)
                    pt_idx += len(ordered_pts)
                else:
                    # Fallback to simple quad
                    dx = p1[0] - p0[0]
                    dy = p1[1] - p0[1]
                    L = np.hypot(dx, dy)
                    L = np.where(L > 0, L, 1.0)
                    nx, ny = -dy / L, dx / L
                    n = np.array([nx, ny])
                    new_pos.extend([p0 + n * t, p1 + n * t, p1 - n * t, p0 - n * t])
                    new_thick.extend([t] * 4)
                    point_source_idx.extend(idx[[0, 1, 1, 0]])
                    quad = vtk.vtkQuad()
                    quad.GetPointIds().SetId(0, pt_idx)
                    quad.GetPointIds().SetId(1, pt_idx + 1)
                    quad.GetPointIds().SetId(2, pt_idx + 2)
                    quad.GetPointIds().SetId(3, pt_idx + 3)
                    cells.InsertNextCell(quad)
                    pt_idx += 4

            elif len(idx) == 3 and pos.shape[-1] == 3:
                # 3D triangle
                p0, p1, p2 = f_pos[idx[0]], f_pos[idx[1]], f_pos[idx[2]]
                t = thick_arr[idx[0]]

                if ConvexHull is not None and t > 0:
                    R = t
                    pts = np.vstack(
                        [p0 + sphere_pts * R, p1 + sphere_pts * R, p2 + sphere_pts * R]
                    )
                    hull = ConvexHull(pts, qhull_options="QJ")
                    new_pos.extend(pts)
                    new_thick.extend([t] * len(pts))
                    point_source_idx.extend(np.repeat(idx, len(sphere_pts)))

                    for simplex in hull.simplices:
                        tri = vtk.vtkTriangle()
                        tri.GetPointIds().SetId(0, pt_idx + simplex[0])
                        tri.GetPointIds().SetId(1, pt_idx + simplex[1])
                        tri.GetPointIds().SetId(2, pt_idx + simplex[2])
                        cells.InsertNextCell(tri)
                    pt_idx += len(pts)
                else:
                    # Fallback to flat prism
                    v1 = p1 - p0
                    v2 = p2 - p0
                    n = np.cross(v1, v2)
                    length = np.linalg.norm(n)
                    n = n / np.where(length > 0, length, 1.0)
                    new_pos.extend(
                        [
                            p0 + n * t,
                            p1 + n * t,
                            p2 + n * t,
                            p0 - n * t,
                            p1 - n * t,
                            p2 - n * t,
                        ]
                    )
                    new_thick.extend([t] * 6)
                    point_source_idx.extend(np.tile(idx, 2))

                    tri1 = vtk.vtkTriangle()
                    tri1.GetPointIds().SetId(0, pt_idx)
                    tri1.GetPointIds().SetId(1, pt_idx + 1)
                    tri1.GetPointIds().SetId(2, pt_idx + 2)
                    cells.InsertNextCell(tri1)
                    tri2 = vtk.vtkTriangle()
                    tri2.GetPointIds().SetId(0, pt_idx + 5)
                    tri2.GetPointIds().SetId(1, pt_idx + 4)
                    tri2.GetPointIds().SetId(2, pt_idx + 3)
                    cells.InsertNextCell(tri2)

                    for s_idx in [(0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]:
                        q = vtk.vtkQuad()
                        q.GetPointIds().SetId(0, pt_idx + s_idx[0])
                        q.GetPointIds().SetId(1, pt_idx + s_idx[1])
                        q.GetPointIds().SetId(2, pt_idx + s_idx[2])
                        q.GetPointIds().SetId(3, pt_idx + s_idx[3])
                        cells.InsertNextCell(q)
                    pt_idx += 6

        poly = vtk.vtkPolyData()
        points = vtk.vtkPoints()
        if len(new_pos) > 0:
            new_pos_arr = np.array(new_pos, dtype=float)
            if new_pos_arr.shape[-1] == 2:
                new_pos_arr = np.pad(new_pos_arr, ((0, 0), (0, 1)), "constant")
            points.SetData(vtk_np.numpy_to_vtk(new_pos_arr, deep=False))
        poly.SetPoints(points)
        poly.SetPolys(cells)

        if len(new_thick) > 0:
            vtk_thick = vtk_np.numpy_to_vtk(
                np.array(new_thick, dtype=float), deep=False
            )
            vtk_thick.SetName("thickness")
            poly.GetPointData().AddArray(vtk_thick)

        # Add other state fields to the facets
        if len(point_source_idx) > 0:
            point_source_idx = np.array(point_source_idx, dtype=int)
            n_total = pos.shape[0]

            for fld in fields(state):
                name = fld.name
                if name in ("pos", "rad", "facet_id") or name.startswith("_"):
                    continue

                arr = getattr(state, name)
                if isinstance(arr, jax.Array):
                    # A direct call of ``write`` can pass a State of JAX arrays.
                    arr = np.asarray(arr)
                if (
                    isinstance(arr, np.ndarray)
                    and arr.ndim >= 1
                    and arr.shape[0] == n_total
                    and arr.size > 0
                ):
                    f_arr = arr[source_nodes]
                    if f_arr.ndim > 2:
                        f_arr = f_arr.reshape((len(source_nodes), -1))
                    if f_arr.dtype == np.bool_:
                        f_arr = f_arr.astype(np.int8)

                    # Pad 2D vectors to 3D as required by VTK; integer
                    # 2-wide arrays (e.g. bond/facet index lists) are not
                    # geometric vectors and must be left untouched.
                    if (
                        f_arr.ndim == 2
                        and f_arr.shape[1] == 2
                        and np.issubdtype(f_arr.dtype, np.floating)
                    ):
                        f_arr = np.pad(f_arr, ((0, 0), (0, 1)), "constant")

                    mapped_arr = f_arr[point_source_idx]
                    vtk_arr = vtk_np.numpy_to_vtk(mapped_arr, deep=False)
                    vtk_arr.SetName(name)
                    poly.GetPointData().AddArray(vtk_arr)

            # Handle quaternions
            if hasattr(state, "q"):
                for comp in ("xyz", "w"):
                    arr = getattr(state.q, comp)
                    if isinstance(arr, jax.Array):
                        arr = np.asarray(arr)
                    if isinstance(arr, np.ndarray) and arr.shape[0] == n_total:
                        f_arr = arr[source_nodes]
                        mapped_arr = f_arr[point_source_idx]
                        vtk_arr = vtk_np.numpy_to_vtk(mapped_arr, deep=False)
                        vtk_arr.SetName(f"q.{comp}")
                        poly.GetPointData().AddArray(vtk_arr)

        cls._write_polydata(poly, filename, binary, label="VTK facets writer")


__all__ = ["VTKFacetsWriter"]
