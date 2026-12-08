"""Convert a point cloud into a uniform density volume.

Strategy:

1. Compute the axis-aligned bounding box of the points, padded by a small
   fraction so the surface never touches the volume boundary.
2. Expand the box to a cube (so voxels are isotropic), centered on the
   original bbox center.
3. Quantize each point into a voxel and accumulate counts per voxel.

The result feeds directly into :func:`splatforgeply.meshing.surface_nets`.
"""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PipelineError


def voxelize(
    positions: np.ndarray,
    resolution: int = 128,
    padding: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize points into a density volume.

    Args:
        positions: ``(N, 3)`` array of point positions.
        resolution: Number of voxels per axis.
        padding: Fractional padding applied to the bounding box on each side.

    Returns:
        A tuple ``(density, origin, spacing)`` where:

        - ``density`` is ``(res, res, res)`` float32 of point counts
        - ``origin`` is the world-space position of voxel ``(0, 0, 0)``
        - ``spacing`` is the voxel size (same on all axes)

    Raises:
        PipelineError: If ``positions`` is empty or malformed.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise PipelineError(
            f"positions must have shape (N, 3), got {positions.shape}"
        )
    if len(positions) == 0:
        raise PipelineError("Cannot voxelize an empty point cloud")
    if resolution < 3:
        raise PipelineError(f"resolution must be >= 3, got {resolution}")

    # 1. Padded bounding box
    mins = positions.min(axis=0) - padding
    maxs = positions.max(axis=0) + padding

    # 2. Cube expansion (preserve center, use largest side)
    side = float((maxs - mins).max())
    center = (mins + maxs) / 2.0
    origin = center - side / 2.0
    spacing_scalar = side / resolution

    # 3. Quantize
    indices = np.floor((positions - origin) / spacing_scalar).astype(np.int64)
    indices = np.clip(indices, 0, resolution - 1)

    # Fast accumulation via 1D bincount
    flat = (
        indices[:, 0] * resolution * resolution
        + indices[:, 1] * resolution
        + indices[:, 2]
    )
    counts = np.bincount(flat, minlength=resolution ** 3)
    density = counts.reshape(resolution, resolution, resolution).astype(np.float32)

    # --- Auto-cap the bottom ---
    # If the bottom 2 layers have very low density (scanner missed the bottom),
    # we artificially inject a tiny bit of density to force the mesher to close it.
    bottom_density = density[:, :, 0].max()
    if bottom_density < (density.max() * 0.05):
        density[:, :, 0] += 1.0
    # --------------------------------

    spacing = np.array([spacing_scalar] * 3, dtype=np.float64)
    return density, origin, spacing