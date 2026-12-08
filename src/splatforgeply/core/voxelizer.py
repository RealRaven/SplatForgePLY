"""Point and Gaussian covariance voxelization."""

from __future__ import annotations

import numpy as np

from splatforgeply.core.device import get_xp, to_cpu
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply.reader import GaussianSplat


def voxelize(
    positions: np.ndarray,
    resolution: int = 128,
    padding: float = 0.05,
    device: str = "auto",
):
    """Backward-compatible point-count voxelizer.

    This function is retained for ordinary position/color PLY files. Gaussian
    PLY files should use :func:`voxelize_gaussians`.
    """
    xp = get_xp(device)
    pos = xp.asarray(positions, dtype=xp.float32)

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise PipelineError(f"positions must have shape (N, 3), got {pos.shape}")
    if len(pos) == 0:
        raise PipelineError("Cannot voxelize an empty point cloud")
    if resolution < 3:
        raise PipelineError(f"resolution must be >= 3, got {resolution}")

    mins = pos.min(axis=0) - padding
    maxs = pos.max(axis=0) + padding
    side = float((maxs - mins).max())
    center = (mins + maxs) / 2.0
    origin = center - side / 2.0
    spacing_scalar = side / resolution

    indices = xp.floor((pos - origin) / spacing_scalar).astype(xp.int64)
    indices = xp.clip(indices, 0, resolution - 1)

    flat = (
        indices[:, 0] * resolution * resolution
        + indices[:, 1] * resolution
        + indices[:, 2]
    )
    counts = xp.bincount(flat, minlength=resolution**3)
    density = counts.reshape(resolution, resolution, resolution).astype(xp.float32)

    origin_np = np.asarray(to_cpu(origin), dtype=np.float64)
    spacing = np.full(3, spacing_scalar, dtype=np.float64)
    return to_cpu(density), origin_np, spacing


def voxelize_gaussians(
    gaussians: GaussianSplat,
    resolution: int = 384,
    *,
    support_sigma: float = 3.0,
    padding: float = 0.0,
    chunk_size: int = 4096,
    min_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize anisotropic Gaussian volumes into an occupancy field.

    For Gaussian center ``mu``, covariance ``Sigma``, and voxel center ``x``:

    ``alpha = opacity * exp(-0.5 * (x - mu)^T Sigma^-1 (x - mu))``

    Overlapping primitives are accumulated as:

    ``density = 1 - product(1 - alpha_i)``

    using a log-space field and ``log1p``/``expm1``.

    Args:
        gaussians: Decoded Gaussian set.
        resolution: Cubic grid resolution.
        support_sigma: Gaussian support radius in standard deviations.
        padding: Optional physical padding around the Gaussian-supported bbox.
        chunk_size: Number of spatially sorted Gaussians processed per batch.
        min_alpha: Optional negligible-alpha cutoff.

    Returns:
        ``(density, origin, spacing)`` where density is float32 in ``[0, 1]``.
    """
    if resolution < 3:
        raise PipelineError(f"resolution must be >= 3, got {resolution}")
    if support_sigma <= 0.0:
        raise PipelineError(f"support_sigma must be > 0, got {support_sigma}")
    if chunk_size <= 0:
        raise PipelineError(f"chunk_size must be > 0, got {chunk_size}")

    positions = np.asarray(gaussians.positions, dtype=np.float64)
    scales = np.asarray(gaussians.scales, dtype=np.float64)
    rotations = np.asarray(gaussians.rotations, dtype=np.float64)
    opacity = np.asarray(gaussians.opacity, dtype=np.float64)

    count = len(positions)
    if count == 0:
        raise PipelineError("Cannot voxelize an empty Gaussian set")
    if not (
        np.all(np.isfinite(positions))
        and np.all(np.isfinite(scales))
        and np.all(np.isfinite(rotations))
        and np.all(np.isfinite(opacity))
    ):
        raise PipelineError("Gaussian set contains non-finite values")

    scales = np.maximum(scales, 1e-8)
    rotation_matrices = np.stack(
        [_quaternion_to_matrix(q) for q in rotations], axis=0
    )

    # diag(R diag(s^2) R^T) gives conservative per-axis physical extents.
    squared_scales = scales * scales
    axis_variance = np.einsum(
        "nij,nj,nij->ni", rotation_matrices, squared_scales, rotation_matrices
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))

    mins = positions.min(axis=0) - axis_extent.min(axis=0) - padding
    maxs = positions.max(axis=0) + axis_extent.max(axis=0) + padding
    side = float(np.max(maxs - mins))
    if not np.isfinite(side) or side <= 0.0:
        raise PipelineError("Gaussian volume has no finite extent")

    center = (mins + maxs) / 2.0
    origin = center - side / 2.0
    spacing_value = side / resolution
    spacing = np.full(3, spacing_value, dtype=np.float64)

    # log(1-density) accumulated stably over all Gaussian contributions.
    log_field = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    flat_field = log_field.reshape(-1)
    max_support = support_sigma * support_sigma

    # Spatially coherent traversal improves cache locality without changing
    # the mathematical accumulation result.
    xyz = np.floor((positions - origin) / spacing_value).astype(np.int64)
    xyz = np.clip(xyz, 0, resolution - 1)
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))

    for chunk_start in range(0, count, chunk_size):
        chunk_indices = order[chunk_start : chunk_start + chunk_size]

        for idx in chunk_indices:
            _rasterize_gaussian(
                flat_field,
                positions[idx],
                scales[idx],
                rotation_matrices[idx],
                opacity[idx],
                origin,
                spacing,
                resolution,
                support_sigma,
                max_support,
                min_alpha,
            )

    with np.errstate(under="ignore"):
        density = np.clip(-np.expm1(log_field), 0.0, 1.0)

    return density.astype(np.float32, copy=False), origin, spacing


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert normalized ``[w, x, y, z]`` quaternion to a rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rasterize_gaussian(
    flat_field: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: float,
    origin: np.ndarray,
    spacing: np.ndarray,
    resolution: int,
    support_sigma: float,
    max_support: float,
    min_alpha: float,
) -> None:
    if opacity <= 0.0:
        return

    # Sigma^-1 = R diag(1/s^2) R^T, avoiding an explicit covariance inverse.
    inverse_scale_sq = 1.0 / np.maximum(scale * scale, 1e-16)
    inverse_sigma = rotation @ np.diag(inverse_scale_sq) @ rotation.T

    # Conservative global-voxel AABB from 3*sqrt(diag(Sigma)).
    axis_variance = np.einsum(
        "ij,j,ij->i", rotation, scale * scale, rotation
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))

    low_world = mu - axis_extent
    high_world = mu + axis_extent
    low = np.ceil((low_world - origin) / spacing - 0.5).astype(np.int64)
    high = np.floor((high_world - origin) / spacing - 0.5).astype(np.int64)
    low = np.clip(low, 0, resolution - 1)
    high = np.clip(high, 0, resolution - 1)

    if np.any(high < low):
        return

    x_coords = np.arange(low[0], high[0] + 1, dtype=np.float64)
    y_coords = np.arange(low[1], high[1] + 1, dtype=np.float64)
    z_coords = np.arange(low[2], high[2] + 1, dtype=np.float64)

    xx, yy = np.meshgrid(x_coords, y_coords, indexing="ij")
    xy_count = xx.size
    x_world = origin[0] + (xx.reshape(-1) + 0.5) * spacing[0]
    y_world = origin[1] + (yy.reshape(-1) + 0.5) * spacing[1]
    x_index = xx.reshape(-1).astype(np.int64)
    y_index = yy.reshape(-1).astype(np.int64)

    base_delta = np.empty((xy_count, 3), dtype=np.float64)
    base_delta[:, 0] = x_world - mu[0]
    base_delta[:, 1] = y_world - mu[1]

    plane_stride = resolution * resolution

    for z_index in z_coords.astype(np.int64):
        delta = base_delta.copy()
        delta[:, 2] = (
            origin[2] + (float(z_index) + 0.5) * spacing[2] - mu[2]
        )

        mahalanobis = np.einsum(
            "ij,jk,ik->i", delta, inverse_sigma, delta
        )
        supported = mahalanobis <= max_support
        if not np.any(supported):
            continue

        alpha = opacity * np.exp(-0.5 * mahalanobis[supported])
        if min_alpha > 0.0:
            alpha_mask = alpha > min_alpha
            if not np.any(alpha_mask):
                continue
            supported_indices = np.flatnonzero(supported)[alpha_mask]
            alpha = alpha[alpha_mask]
        else:
            supported_indices = np.flatnonzero(supported)

        local_x = x_index[supported_indices]
        local_y = y_index[supported_indices]
        flat_indices = (
            local_x * plane_stride
            + local_y * resolution
            + int(z_index)
        )

        # alpha is clipped just below one so log1p remains finite. At full
        # opacity this still produces a density of approximately 0.9999999.
        stable_alpha = np.clip(alpha, 0.0, 1.0 - 1e-7)
        np.add.at(flat_field, flat_indices, np.log1p(-stable_alpha))