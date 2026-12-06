"""Transfer splat colors onto mesh vertices via nearest-neighbor lookup."""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PipelineError
from splatforgeply.spatial.hash_grid import HashGrid


def transfer_colors(
    mesh_vertices: np.ndarray,
    splat_positions: np.ndarray,
    splat_colors: np.ndarray,
) -> np.ndarray:
    """Assign each mesh vertex the color of its nearest splat.

    Args:
        mesh_vertices: ``(V, 3)`` mesh vertex positions.
        splat_positions: ``(N, 3)`` splat centers.
        splat_colors: ``(N, 3)`` splat colors in ``[0, 1]``.

    Returns:
        ``(V, 3)`` float32 per-vertex colors in ``[0, 1]``.

    Raises:
        PipelineError: If input shapes are inconsistent.
    """
    mesh_vertices = np.asarray(mesh_vertices, dtype=np.float64)
    splat_positions = np.asarray(splat_positions, dtype=np.float64)
    splat_colors = np.asarray(splat_colors, dtype=np.float32)

    if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
        raise PipelineError(
            f"mesh_vertices must be (V, 3), got {mesh_vertices.shape}"
        )
    if splat_positions.shape != splat_colors.shape:
        raise PipelineError(
            f"positions {splat_positions.shape} and colors "
            f"{splat_colors.shape} must match"
        )
    if len(splat_positions) == 0:
        raise PipelineError("Cannot transfer colors from an empty splat cloud")

    if len(mesh_vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    grid = HashGrid(splat_positions)
    nearest = grid.query_nearest_batch(mesh_vertices)
    return np.asarray(splat_colors[nearest], dtype=np.float32)