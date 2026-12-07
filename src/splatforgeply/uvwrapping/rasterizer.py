"""Rasterize triangle colors into a UV texture atlas."""

from __future__ import annotations

import numpy as np

_BG = np.array([40, 40, 40], dtype=np.uint8)

def _fill_background(atlas: np.ndarray) -> np.ndarray:
    """Fill background texels with colors dilated from nearby baked texels."""
    bg = np.all(atlas[..., :3] == _BG, axis=-1)
    if not bg.any():
        return atlas
    known = ~bg
    filled = atlas[..., :3].astype(np.float32)
    for _ in range(1024):
        if known.all():
            break
        acc = np.zeros_like(filled)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                m = np.roll(known, (dy, dx), (0, 1)) & ~known
                if m.any():
                    acc += np.roll(filled, (dy, dx), (0, 1)) * m[..., None]
                    cnt += m
        newly = (~known) & (cnt > 0)
        filled[newly] = acc[newly] / cnt[newly, None]
        known |= newly
    out = atlas.copy()
    out[..., :3] = np.clip(filled, 0, 255).astype(np.uint8)
    return out

def rasterize(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    texture_size: int,
) -> np.ndarray:
    """Bake per-vertex colors into a texture atlas."""
    atlas = np.zeros((texture_size, texture_size, 4), dtype=np.uint8)
    atlas[..., 0] = _BG[0]
    atlas[..., 1] = _BG[1]
    atlas[..., 2] = _BG[2]
    atlas[..., 3] = 255

    for f in faces:
        p0 = uvs[f[0]] * (texture_size - 1)
        p1 = uvs[f[1]] * (texture_size - 1)
        p2 = uvs[f[2]] * (texture_size - 1)

        c0 = colors[f[0]]
        c1 = colors[f[1]]
        c2 = colors[f[2]]

        min_x = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
        max_x = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), texture_size - 1)
        min_y = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
        max_y = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), texture_size - 1)

        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1)
        ys = np.arange(min_y, max_y + 1)
        gx, gy = np.meshgrid(xs, ys)

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-12:
            continue

        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1

        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(mask):
            continue

        interp = w0[mask, None] * c0 + w1[mask, None] * c1 + w2[mask, None] * c2
        rgb = np.clip(interp * 255.0, 0, 255).astype(np.uint8)

        py = gy[mask].astype(int)
        px = gx[mask].astype(int)
        atlas[py, px, :3] = rgb

    return _fill_background(atlas)