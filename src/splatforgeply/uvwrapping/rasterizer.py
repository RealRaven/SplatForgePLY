"""Rasterize triangle colors into a UV texture atlas.

Uses a standard barycentric point-in-triangle test. For each covered
pixel, the three vertex colors are interpolated and written into the
atlas. Pixels outside any triangle remain transparent (RGBA = 0,0,0,0).
"""

from __future__ import annotations

import numpy as np


def rasterize(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    texture_size: int,
) -> np.ndarray:
    """Bake per-vertex colors into a texture atlas.

    Args:
        uvs: ``(V, 2)`` UV coordinates in ``[0, 1]``.
        faces: ``(M, 3)`` indices into ``uvs`` and ``colors``.
        colors: ``(V, 3)`` float RGB in ``[0, 1]``.
        texture_size: Width/height of the square atlas in pixels.

    Returns:
        ``(texture_size, texture_size, 4)`` uint8 RGBA image.
    """
    atlas = np.zeros((texture_size, texture_size, 4), dtype=np.uint8)
    # Dark gray background makes the texture obviously visible in Blender
    atlas[..., 0] = 40
    atlas[..., 1] = 40
    atlas[..., 2] = 40
    atlas[..., 3] = 255

    for f in faces:
        # UVs -> pixel coordinates
        p0 = uvs[f[0]] * (texture_size - 1)
        p1 = uvs[f[1]] * (texture_size - 1)
        p2 = uvs[f[2]] * (texture_size - 1)

        c0 = colors[f[0]]
        c1 = colors[f[1]]
        c2 = colors[f[2]]

        # Bounding box of the triangle, clipped to the atlas
        min_x = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
        max_x = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), texture_size - 1)
        min_y = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
        max_y = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), texture_size - 1)

        if min_x > max_x or min_y > max_y:
            continue

        # Generate grid of pixel centers in the bounding box
        xs = np.arange(min_x, max_x + 1)
        ys = np.arange(min_y, max_y + 1)
        gx, gy = np.meshgrid(xs, ys)

        # Barycentric denominator
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-12:
            continue  # Degenerate triangle

        # Barycentric weights
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1

        # Tiny epsilon allows pixels on the edge to be included
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(mask):
            continue

        # Interpolate colors
        interp = w0[mask, None] * c0 + w1[mask, None] * c1 + w2[mask, None] * c2
        rgb = np.clip(interp * 255.0, 0, 255).astype(np.uint8)

        # Write to atlas (y, x)
        py = gy[mask].astype(int)
        px = gx[mask].astype(int)
        atlas[py, px, :3] = rgb

    return atlas