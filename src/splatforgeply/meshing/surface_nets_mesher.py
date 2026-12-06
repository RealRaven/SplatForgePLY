"""Naive surface nets mesher.

Surface nets is a simpler alternative to marching cubes that produces one
vertex per active voxel (a voxel with a sign change among its 8 corners) and
connects the 4 voxels around each crossing edge into a quad. Vertices are
placed at voxel centers; a later optimization can move them to the average
of the crossing points (that's "dual contouring").

Winding convention: every face's outward normal (by the right-hand rule on
its vertex order) points from the dense side toward the empty side. In glTF
that makes the mesh render correctly under backface culling.
"""

from __future__ import annotations

import numpy as np

from splatforgeply.meshing.base import Mesher


def surface_nets(
    density: np.ndarray,
    level: float,
    spacing: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a triangle mesh from a scalar density field.

    Args:
        density: ``(X, Y, Z)`` float array of density values.
        level: Isovalue. Voxels with ``density > level`` are "inside".
        spacing: Voxel size along each axis.
        origin: World position of sample ``(0, 0, 0)``.

    Returns:
        ``vertices``: ``(V, 3)`` float64 world-space positions.
        ``faces``: ``(F, 3)`` int64 triangle indices with outward winding.

    Raises:
        ValueError: If ``density`` is not 3D.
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

    X, Y, Z = density.shape

    # A grid smaller than 3×3×3 has no cell surrounded by four other cells,
    # so surface nets can't produce any quads. Bail out early.
    if X < 3 or Y < 3 or Z < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    inside = density > level

    # --- Active cells: not all 8 corners agree ---
    ref = inside[:-1, :-1, :-1]
    active = np.zeros((X - 1, Y - 1, Z - 1), dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                active |= inside[dx:X - 1 + dx, dy:Y - 1 + dy, dz:Z - 1 + dz] != ref

    cell_coords = np.argwhere(active)
    n_verts = len(cell_coords)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    vert_map = np.full((X - 1, Y - 1, Z - 1), -1, dtype=np.int64)
    vert_map[active] = np.arange(n_verts)

    vertices = (cell_coords.astype(np.float64) + 0.5) * spacing + origin

    # --- Collect quads from every crossing edge ---
    quads = _collect_quads(inside, vert_map)
    if len(quads) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Triangulate each quad into two triangles with consistent winding.
    tris = np.concatenate(
        [quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]],
        axis=0,
    ).astype(np.int64)

    return vertices, tris


# ---------------------------------------------------------------------------
# Quad generation
# ---------------------------------------------------------------------------


def _collect_quads(
    inside: np.ndarray, vert_map: np.ndarray
) -> np.ndarray:
    """Return an ``(M, 4)`` array of cell-vertex indices forming quads."""
    X, Y, Z = inside.shape
    quads: list[np.ndarray] = []

    # --- X-edges: from (i,j,k) to (i+1,j,k) ---
    if X >= 2 and Y >= 3 and Z >= 3:
        cross = inside[:-1, 1:-1, 1:-1] != inside[1:, 1:-1, 1:-1]
        xi, yj, zk = np.where(cross)
        yj = yj + 1
        zk = zk + 1
        if len(xi):
            v0 = vert_map[xi, yj - 1, zk - 1]
            v1 = vert_map[xi, yj, zk - 1]
            v2 = vert_map[xi, yj, zk]
            v3 = vert_map[xi, yj - 1, zk]
            quads.append(_quad_with_winding(
                v0, v1, v2, v3,
                flip=~inside[xi, yj, zk],
            ))

    # --- Y-edges: from (i,j,k) to (i,j+1,k) ---
    if X >= 3 and Y >= 2 and Z >= 3:
        cross = inside[1:-1, :-1, 1:-1] != inside[1:-1, 1:, 1:-1]
        xi, yj, zk = np.where(cross)
        xi = xi + 1
        zk = zk + 1
        if len(xi):
            v0 = vert_map[xi - 1, yj, zk - 1]
            v1 = vert_map[xi - 1, yj, zk]
            v2 = vert_map[xi, yj, zk]
            v3 = vert_map[xi, yj, zk - 1]
            quads.append(_quad_with_winding(
                v0, v1, v2, v3,
                flip=~inside[xi, yj, zk],
            ))

    # --- Z-edges: from (i,j,k) to (i,j,k+1) ---
    if X >= 3 and Y >= 3 and Z >= 2:
        cross = inside[1:-1, 1:-1, :-1] != inside[1:-1, 1:-1, 1:]
        xi, yj, zk = np.where(cross)
        xi = xi + 1
        yj = yj + 1
        if len(xi):
            v0 = vert_map[xi - 1, yj - 1, zk]
            v1 = vert_map[xi, yj - 1, zk]
            v2 = vert_map[xi, yj, zk]
            v3 = vert_map[xi - 1, yj, zk]
            quads.append(_quad_with_winding(
                v0, v1, v2, v3,
                flip=~inside[xi, yj, zk],
            ))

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
    """Return an ``(M, 4)`` quad array, reversing winding where ``flip``."""
    # Default order gives an outward normal when the edge's first sample is
    # inside. When it's outside (``flip`` is True) we swap v1 and v3.
    a = np.where(flip, v3, v1)
    b = np.where(flip, v1, v3)
    return np.stack([v0, a, v2, b], axis=1)


class SurfaceNetsMesher(Mesher):
    """Class wrapper so surface nets can be swapped in a plugin pipeline."""

    def extract(
        self,
        density: np.ndarray,
        level: float,
        spacing: tuple[float, float, float],
        origin: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return surface_nets(density, level, spacing, origin)