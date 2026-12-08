"""Gaussian-weighted color transfer onto reconstructed mesh vertices."""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply.reader import GaussianSplat
from splatforgeply.spatial.hash_grid import HashGrid


def transfer_colors(
    mesh_vertices: np.ndarray,
    splat_positions: np.ndarray,
    splat_colors: np.ndarray,
    splat_scales: np.ndarray | None = None,
    splat_rotations: np.ndarray | None = None,
    splat_opacity: np.ndarray | None = None,
    *,
    support_sigma: float = 3.0,
    min_alpha: float = 1e-8,
) -> np.ndarray:
    """Transfer linear RGB colors to mesh vertices.

    Without scales/rotations/opacity this preserves the original
    nearest-neighbor behavior. With covariance attributes, nearby Gaussian
    contributions are blended using the same model as geometry rasterization.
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

    use_gaussian_weights = (
        splat_scales is not None
        and splat_rotations is not None
        and splat_opacity is not None
    )

    if not use_gaussian_weights:
        grid = HashGrid(splat_positions)
        nearest = grid.query_nearest_batch(mesh_vertices)
        return np.asarray(splat_colors[nearest], dtype=np.float32)

    scales = np.asarray(splat_scales, dtype=np.float64)
    rotations = np.asarray(splat_rotations, dtype=np.float64)
    opacity = np.asarray(splat_opacity, dtype=np.float64)

    if scales.shape != (len(splat_positions), 3):
        raise PipelineError(f"scales must be (N, 3), got {scales.shape}")
    if rotations.shape != (len(splat_positions), 4):
        raise PipelineError(f"rotations must be (N, 4), got {rotations.shape}")
    if opacity.shape != (len(splat_positions),):
        raise PipelineError(f"opacity must be (N,), got {opacity.shape}")

    return _transfer_gaussian_colors(
        mesh_vertices,
        splat_positions,
        splat_colors,
        scales,
        rotations,
        opacity,
        support_sigma=support_sigma,
        min_alpha=min_alpha,
    )


def transfer_gaussian_colors(
    mesh_vertices: np.ndarray,
    gaussians: GaussianSplat,
    *,
    support_sigma: float = 3.0,
    min_alpha: float = 1e-8,
) -> np.ndarray:
    """Convenience wrapper accepting a decoded GaussianSplat object."""
    return transfer_colors(
        mesh_vertices,
        gaussians.positions,
        gaussians.colors,
        gaussians.scales,
        gaussians.rotations,
        gaussians.opacity,
        support_sigma=support_sigma,
        min_alpha=min_alpha,
    )


def _transfer_gaussian_colors(
    mesh_vertices: np.ndarray,
    positions: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    opacity: np.ndarray,
    *,
    support_sigma: float,
    min_alpha: float,
) -> np.ndarray:
    vertex_count = len(mesh_vertices)
    weight_sum = np.zeros(vertex_count, dtype=np.float64)
    weighted_colors = np.zeros((vertex_count, 3), dtype=np.float64)

    # Uniform spatial buckets provide local candidate lookup without comparing
    # every Gaussian against every vertex.
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    side = max(float(np.max(maxs - mins)), 1e-12)
    grid_resolution = int(np.clip(round(vertex_count ** (1.0 / 3.0) * 2.0), 16, 256))
    cell_size = side / grid_resolution

    buckets: dict[int, list[int]] = {}
    vertex_cells = np.floor((mesh_vertices - mins) / cell_size).astype(np.int64)
    vertex_cells = np.clip(vertex_cells, 0, grid_resolution - 1)
    for vertex_index, cell in enumerate(vertex_cells):
        key = _cell_key(cell, grid_resolution)
        buckets.setdefault(key, []).append(vertex_index)

    rotation_matrices = np.stack(
        [_quaternion_to_matrix(q) for q in rotations], axis=0
    )
    axis_variance = np.einsum(
        "nij,nj,nij->ni", rotation_matrices, scales * scales, rotation_matrices
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))
    support_limit = support_sigma * support_sigma

    for gaussian_index in range(len(positions)):
        mu = positions[gaussian_index]
        local_opacity = opacity[gaussian_index]
        if local_opacity <= 0.0:
            continue

        low = np.floor((mu - axis_extent[gaussian_index] - mins) / cell_size)
        high = np.floor((mu + axis_extent[gaussian_index] - mins) / cell_size)
        low = np.clip(low.astype(np.int64), 0, grid_resolution - 1)
        high = np.clip(high.astype(np.int64), 0, grid_resolution - 1)

        candidate_lists: list[np.ndarray] = []
        for x in range(low[0], high[0] + 1):
            for y in range(low[1], high[1] + 1):
                for z in range(low[2], high[2] + 1):
                    candidates = buckets.get(_cell_key((x, y, z), grid_resolution))
                    if candidates:
                        candidate_lists.append(np.asarray(candidates, dtype=np.int64))

        if not candidate_lists:
            continue

        candidates = np.unique(np.concatenate(candidate_lists))
        delta = mesh_vertices[candidates] - mu
        matrix = rotation_matrices[gaussian_index]
        inverse_scale_sq = 1.0 / np.maximum(
            scales[gaussian_index] * scales[gaussian_index], 1e-16
        )
        inverse_sigma = matrix @ np.diag(inverse_scale_sq) @ matrix.T
        mahalanobis = np.einsum("ij,jk,ik->i", delta, inverse_sigma, delta)

        valid = mahalanobis <= support_limit
        if not np.any(valid):
            continue

        candidate_indices = candidates[valid]
        alpha = local_opacity * np.exp(
            -0.5 * mahalanobis[valid]
        )
        alpha_mask = alpha > min_alpha
        if not np.any(alpha_mask):
            continue

        final_indices = candidate_indices[alpha_mask]
        weights = alpha[alpha_mask]

        np.add.at(weight_sum, final_indices, weights)
        np.add.at(
            weighted_colors,
            final_indices,
            weights[:, None] * colors[gaussian_index][None, :],
        )

    result = np.empty((vertex_count, 3), dtype=np.float64)
    contributed = weight_sum > 0.0
    result[contributed] = (
        weighted_colors[contributed] / weight_sum[contributed, None]
    )

    # Safe nearest-neighbor fallback for vertices outside every support region.
    if np.any(~contributed):
        nearest_grid = HashGrid(positions)
        fallback_indices = np.flatnonzero(~contributed)
        nearest = nearest_grid.query_nearest_batch(mesh_vertices[fallback_indices])
        result[fallback_indices] = colors[nearest]

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def _cell_key(cell: np.ndarray | tuple[int, int, int], resolution: int) -> int:
    x, y, z = (int(cell[0]), int(cell[1]), int(cell[2]))
    return (x * resolution + y) * resolution + z


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )