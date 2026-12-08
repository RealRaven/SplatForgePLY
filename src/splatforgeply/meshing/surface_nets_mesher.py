"""Interpolating Surface Nets mesher."""

from __future__ import annotations

import numpy as np

from splatforgeply.meshing.base import Mesher

# Corner order is x-fastest within each z-plane.
_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.float64,
)

_EDGES = np.array(
    [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int64,
)


def surface_nets(
    density: np.ndarray,
    level: float,
    spacing: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    *,
    interpolate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a triangle mesh from a scalar density field.

    Vertices are placed at the average of the linearly interpolated edge
    crossings for each active cell. Set ``interpolate=False`` only when the
    legacy cell-center behavior is explicitly needed.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 3:
        raise ValueError(f"density must be 3D, got shape {density.shape}")

    spacing = np.asarray(spacing, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if spacing.shape != (3,):
        raise ValueError(f"spacing must have 3 elements, got {spacing.shape}")
    if origin.shape != (3,):
        raise ValueError(f"origin must have 3 elements, got {origin.shape}")

    x_count, y_count, z_count = density.shape
    if x_count < 3 or y_count < 3 or z_count < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    inside = density > level
    reference = inside[:-1, :-1, :-1]
    active = np.zeros(
        (x_count - 1, y_count - 1, z_count - 1), dtype=bool
    )

    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                active |= (
                    inside[
                        dx : x_count - 1 + dx,
                        dy : y_count - 1 + dy,
                        dz : z_count - 1 + dz,
                    ]
                    != reference
                )

    cells = np.argwhere(active)
    vertex_count = len(cells)
    if vertex_count == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    vertex_map = np.full(
        (x_count - 1, y_count - 1, z_count - 1), -1, dtype=np.int64
    )
    vertex_map[active] = np.arange(vertex_count)

    if interpolate:
        vertices = _interpolated_cell_vertices(density, level, cells, spacing, origin)
    else:
        vertices = (cells.astype(np.float64) + 0.5) * spacing + origin

    quads = _collect_quads(inside, vertex_map)
    if len(quads) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    triangles = np.concatenate(
        [quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=0
    ).astype(np.int64)

    return vertices, triangles


def _interpolated_cell_vertices(
    density: np.ndarray,
    level: float,
    cells: np.ndarray,
    spacing: np.ndarray,
    origin: np.ndarray,
) -> np.ndarray:
    """Average linear isosurface crossings over the 12 edges of each cell."""
    corner_values = np.empty((len(cells), 8), dtype=np.float64)
    corner_inside = np.empty((len(cells), 8), dtype=bool)

    for corner_index, offset in enumerate(_CORNERS.astype(np.int64)):
        coords = cells + offset
        values = density[coords[:, 0], coords[:, 1], coords[:, 2]]
        corner_values[:, corner_index] = values
        corner_inside[:, corner_index] = values > level

    vertices = np.empty((len(cells), 3), dtype=np.float64)
    fallback = (cells.astype(np.float64) + 0.5) * spacing + origin

    for vertex_index in range(len(cells)):
        points = []
        cell_origin = cells[vertex_index].astype(np.float64) * spacing + origin

        for edge in _EDGES:
            a, b = int(edge[0]), int(edge[1])
            if corner_inside[vertex_index, a] == corner_inside[vertex_index, b]:
                continue

            value_a = corner_values[vertex_index, a]
            value_b = corner_values[vertex_index, b]
            denominator = value_b - value_a
            if abs(denominator) < 1e-12:
                t = 0.5
            else:
                t = np.clip((level - value_a) / denominator, 0.0, 1.0)

            local = _CORNERS[a] + t * (_CORNERS[b] - _CORNERS[a])
            points.append(cell_origin + local * spacing)

        if points:
            vertices[vertex_index] = np.mean(np.asarray(points), axis=0)
        else:
            vertices[vertex_index] = fallback[vertex_index]

    return vertices


def _collect_quads(inside: np.ndarray, vertex_map: np.ndarray) -> np.ndarray:
    x_count, y_count, z_count = inside.shape
    quads: list[np.ndarray] = []

    # X-directed edges.
    if x_count >= 2 and y_count >= 3 and z_count >= 3:
        crossing = inside[:-1, 1:-1, 1:-1] != inside[1:, 1:-1, 1:-1]
        xi, yj, zk = np.where(crossing)
        yj += 1
        zk += 1
        if len(xi):
            quads.append(
                _quad_with_winding(
                    vertex_map[xi, yj - 1, zk - 1],
                    vertex_map[xi, yj, zk - 1],
                    vertex_map[xi, yj, zk],
                    vertex_map[xi, yj - 1, zk],
                    flip=~inside[xi, yj, zk],
                )
            )

    # Y-directed edges.
    if x_count >= 3 and y_count >= 2 and z_count >= 3:
        crossing = inside[1:-1, :-1, 1:-1] != inside[1:-1, 1:, 1:-1]
        xi, yj, zk = np.where(crossing)
        xi += 1
        zk += 1
        if len(xi):
            quads.append(
                _quad_with_winding(
                    vertex_map[xi - 1, yj, zk - 1],
                    vertex_map[xi - 1, yj, zk],
                    vertex_map[xi, yj, zk],
                    vertex_map[xi, yj, zk - 1],
                    flip=~inside[xi, yj, zk],
                )
            )

    # Z-directed edges.
    if x_count >= 3 and y_count >= 3 and z_count >= 2:
        crossing = inside[1:-1, 1:-1, :-1] != inside[1:-1, 1:-1, 1:]
        xi, yj, zk = np.where(crossing)
        xi += 1
        yj += 1
        if len(xi):
            quads.append(
                _quad_with_winding(
                    vertex_map[xi - 1, yj - 1, zk],
                    vertex_map[xi, yj - 1, zk],
                    vertex_map[xi, yj, zk],
                    vertex_map[xi - 1, yj, zk],
                    flip=~inside[xi, yj, zk],
                )
            )

    if not quads:
        return np.zeros((0, 4), dtype=np.int64)
    return np.concatenate(quads, axis=0)


def _quad_with_winding(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    flip: np.ndarray,
) -> np.ndarray:
    a = np.where(flip, v3, v1)
    b = np.where(flip, v1, v3)
    return np.stack([v0, a, v2, b], axis=1)


class SurfaceNetsMesher(Mesher):
    """Class wrapper for the reconstruction pipeline."""

    def extract(
        self,
        density: np.ndarray,
        level: float,
        spacing: tuple[float, float, float],
        origin: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return surface_nets(density, level, spacing, origin)