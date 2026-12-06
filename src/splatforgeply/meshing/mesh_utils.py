"""Small mesh inspection helpers used by tests and the pipeline."""

from __future__ import annotations

import numpy as np


def mesh_bounds(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mins, maxs)`` for a vertex array (or zeros if empty)."""
    verts = np.asarray(verts, dtype=np.float64)
    if len(verts) == 0:
        z = np.zeros(3, dtype=np.float64)
        return z, z.copy()
    return verts.min(axis=0), verts.max(axis=0)


def face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return per-face normals (``M, 3``) via the right-hand rule.

    The magnitude is proportional to twice the triangle area, which is a
    convenient side-effect (useful for area-weighted vertex normals later).
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    tri = verts[faces]
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def is_watertight(faces: np.ndarray) -> bool:
    """Return True if every edge is shared by exactly two triangles."""
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return True
    counts: dict[tuple[int, int], int] = {}
    for f in faces:
        for i in range(3):
            a = int(f[i])
            b = int(f[(i + 1) % 3])
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
    return all(c == 2 for c in counts.values())