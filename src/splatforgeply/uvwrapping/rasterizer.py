"""Rasterize interpolated vertex colors into UV charts."""

from __future__ import annotations

import numpy as np


def _dilate_chart_edges(
    atlas: np.ndarray,
    covered: np.ndarray,
    padding: int = 4,
) -> np.ndarray:
    """Extend baked colors a limited distance into reserved chart padding."""
    if padding <= 0 or covered.all() or not covered.any():
        return atlas

    height, width = covered.shape
    known = covered.copy()
    filled = atlas[..., :3].astype(np.float32)

    for _ in range(padding):
        acc = np.zeros_like(filled)
        count = np.zeros(known.shape, dtype=np.uint8)

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue

                dst_y = slice(max(0, dy), min(height, height + dy))
                dst_x = slice(max(0, dx), min(width, width + dx))
                src_y = slice(max(0, -dy), min(height, height - dy))
                src_x = slice(max(0, -dx), min(width, width - dx))

                use = (~known[dst_y, dst_x]) & known[src_y, src_x]
                if not use.any():
                    continue
                acc_view = acc[dst_y, dst_x]
                count_view = count[dst_y, dst_x]
                source_view = filled[src_y, src_x]
                acc_view[use] += source_view[use]
                count_view[use] += 1

        newly = (~known) & (count > 0)
        if not newly.any():
            break
        filled[newly] = acc[newly] / count[newly, None]
        known[newly] = True

    result = atlas.copy()
    result[..., :3] = np.clip(filled, 0, 255).astype(np.uint8)
    return result


def rasterize(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    texture_size: int,
    padding: int = 4,
) -> np.ndarray:
    """Bake per-vertex colors into a UV atlas using barycentric interpolation.

    UVs use a bottom-left origin. The atlas is a PNG with top-left row origin,
    so V is flipped here; the GLB writer applies the corresponding UV flip.
    """
    uvs = np.asarray(uvs, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.float32)

    if texture_size <= 0:
        raise ValueError("texture_size must be positive")
    if padding < 0:
        raise ValueError("padding cannot be negative")
    if uvs.ndim != 2 or uvs.shape[1] != 2:
        raise ValueError("uvs must have shape (N, 2)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if colors.ndim != 2 or colors.shape[1] < 3:
        raise ValueError("colors must have shape (N, 3) or (N, 4)")
    if len(colors) != len(uvs):
        raise ValueError("colors and uvs must have the same vertex count")
    if faces.size and (faces.min() < 0 or faces.max() >= len(uvs)):
        raise ValueError("face index is outside the UV array")
    if not np.isfinite(uvs).all() or not np.isfinite(colors).all():
        raise ValueError("uvs and colors must contain only finite values")

    atlas = np.zeros((texture_size, texture_size, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    covered = np.zeros((texture_size, texture_size), dtype=bool)

    for face in faces:
        triangle_uvs = uvs[face].copy()
        triangle_uvs[:, 1] = 1.0 - triangle_uvs[:, 1]
        p0, p1, p2 = triangle_uvs * (texture_size - 1)
        c0, c1, c2 = colors[face, :3]

        min_x = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
        max_x = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), texture_size - 1)
        min_y = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
        max_y = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), texture_size - 1)
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1)
        ys = np.arange(min_y, max_y + 1)
        gx, gy = np.meshgrid(xs, ys)
        denom = (
            (p1[1] - p2[1]) * (p0[0] - p2[0])
            + (p2[0] - p1[0]) * (p0[1] - p2[1])
        )
        if abs(float(denom)) < 1e-12:
            continue

        w0 = (
            (p1[1] - p2[1]) * (gx - p2[0])
            + (p2[0] - p1[0]) * (gy - p2[1])
        ) / denom
        w1 = (
            (p2[1] - p0[1]) * (gx - p2[0])
            + (p0[0] - p2[0]) * (gy - p2[1])
        ) / denom
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not mask.any():
            continue

        interpolated = (
            w0[mask, None] * c0
            + w1[mask, None] * c1
            + w2[mask, None] * c2
        )
        atlas[gy[mask], gx[mask], :3] = np.clip(
            interpolated * 255.0, 0, 255
        ).astype(np.uint8)
        covered[gy[mask], gx[mask]] = True

    return _dilate_chart_edges(atlas, covered, padding=padding)
