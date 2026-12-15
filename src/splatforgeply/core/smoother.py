"""Separable Gaussian blur for 3D density volumes.

Pure numpy — no ``scipy.ndimage``. Applies a 1D Gaussian along each axis
in sequence, which is mathematically equivalent to a 3D Gaussian and
runs in O(res³ × kernel_size) instead of O(res³ × kernel_size³).

Outside the volume, density is treated as 0 (empty space), which is the
physically correct boundary condition for Gaussian Splatting scenes.
"""

from __future__ import annotations

import numpy as np


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Return a normalized 1D Gaussian kernel spanning ``±3σ``.

    Args:
        sigma: Standard deviation in voxel units. Must be > 0.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    radius = max(int(np.ceil(3.0 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def blur_density(
    density: np.ndarray,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply an isotropic 3D Gaussian blur via three 1D passes.

    Args:
        density: ``(X, Y, Z)`` float array.
        sigma: Standard deviation in voxel units. ``0`` returns the input
            untouched. Negative values raise ``ValueError``.

    Returns:
        A new float64 array of the same shape as ``density``.
    """
    if sigma == 0:
        return np.array(density, dtype=np.float64, copy=True)
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")

    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 3:
        raise ValueError(f"density must be 3D, got shape {density.shape}")

    kernel = gaussian_kernel_1d(sigma)
    radius = len(kernel) // 2
    out = density.copy()

    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="constant", constant_values=0.0)

        n = out.shape[axis]
        result = np.zeros_like(out)
        for i, weight in enumerate(kernel):
            sl = [slice(None)] * 3
            sl[axis] = slice(i, i + n)
            result += weight * padded[tuple(sl)]
        out = result

    return out