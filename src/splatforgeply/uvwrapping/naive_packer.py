"""Naive per-triangle UV packing.

Every triangle is assigned its own square cell in a grid layout. This
wastes roughly 50% of the atlas (since a triangle only fills half of its
square), but the implementation is trivial and produces a valid, non-
overlapping UV layout.
"""

from __future__ import annotations

import numpy as np


def unwrap(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap a mesh by placing each triangle in its own atlas cell.

    Args:
        faces: ``(M, 3)`` array of triangle vertex indices.

    Returns:
        ``uvs``: ``(M * 3, 2)`` float32 UV coordinates in ``[0, 1]``.
        ``unweld_faces``: ``(M, 3)`` int64 index array into the newly
        unwelded vertex list (``np.arange(M * 3).reshape(-1, 3)``).
    """
    faces = np.asarray(faces, dtype=np.int64)
    n = len(faces)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    
    # Inset avoids bleeding between adjacent cells during rasterization
    inset = 0.5 / max(cols, rows)

    uvs = np.zeros((n * 3, 2), dtype=np.float32)
    unweld_faces = np.arange(n * 3, dtype=np.int64).reshape(-1, 3)

    for i in range(n):
        c, r = i % cols, i // cols
        
        # Cell bounds in [0, 1] space
        u0 = (c + inset) / cols
        u1 = (c + 1 - inset) / cols
        v0 = (r + inset) / rows
        v1 = (r + 1 - inset) / rows

        # Map 3 vertices to the bottom-left triangle of the cell
        uvs[3 * i + 0] = (u0, v0)
        uvs[3 * i + 1] = (u1, v0)
        uvs[3 * i + 2] = (u0, v1)

    return uvs, unweld_faces