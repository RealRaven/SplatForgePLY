"""Convert a point cloud into a uniform density volume."""
from __future__ import annotations
import numpy as np
from splatforgeply.exceptions import PipelineError
from splatforgeply.core.device import get_xp, to_cpu

def voxelize(positions: np.ndarray, resolution: int = 128, padding: float = 0.05, device: str = "auto"):
    xp = get_xp(device)
    
    # Move data to GPU if selected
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

    flat = indices[:, 0] * resolution * resolution + indices[:, 1] * resolution + indices[:, 2]
    counts = xp.bincount(flat, minlength=resolution ** 3)
    density = counts.reshape(resolution, resolution, resolution).astype(xp.float32)

    # Auto-cap the bottom
    bottom_density = density[:, :, 0].max()
    if bottom_density < (density.max() * 0.05):
        density[:, :, 0] += 1.0

    spacing = np.array([spacing_scalar] * 3, dtype=np.float64)
    
    # Move back to CPU for Surface Nets
    return to_cpu(density), origin.get() if hasattr(origin, 'get') else origin, spacing