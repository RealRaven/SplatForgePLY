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
    """Return per-face normals (``M, 3``) via the right-hand rule."""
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


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth, area-weighted vertex normals."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    vertex_normals = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vertex_normals, faces[:, 0], face_normals)
    np.add.at(vertex_normals, faces[:, 1], face_normals)
    np.add.at(vertex_normals, faces[:, 2], face_normals)

    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    vertex_normals = vertex_normals / lengths
    return vertex_normals.astype(np.float32)


def remove_small_islands(
    vertices: np.ndarray, 
    faces: np.ndarray, 
    min_face_ratio: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """Remove disconnected mesh islands that are too small.
    
    Keeps the largest component AND any island above the size threshold.
    Thin parts (ears, tails) often disconnect during isosurface extraction;
    dropping them punches visible holes in the model.
    """
    if len(faces) == 0:
        return vertices, faces

    face_adj = {}
    for i, f in enumerate(faces):
        for edge in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
            edge = tuple(sorted(edge))
            face_adj.setdefault(edge, []).append(i)

    visited = set()
    components = []

    for i in range(len(faces)):
        if i in visited:
            continue
        comp = []
        queue = [i]
        visited.add(i)
        while queue:
            curr = queue.pop(0)
            comp.append(curr)
            f = faces[curr]
            for edge in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
                edge = tuple(sorted(edge))
                for neighbor in face_adj[edge]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        components.append(comp)

    if not components:
        return vertices, faces

    # Keep the largest component AND any island above the size threshold.
    threshold = max(1, int(len(faces) * min_face_ratio))
    keep_faces = [i for comp in components if len(comp) >= threshold for i in comp]
    new_faces = faces[keep_faces]

    used_verts = np.unique(new_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_verts] = np.arange(len(used_verts))
    
    new_vertices = vertices[used_verts]
    new_faces = remap[new_faces]
    return new_vertices, new_faces


def laplacian_smooth(
    vertices: np.ndarray, 
    faces: np.ndarray, 
    iterations: int = 10, 
    factor: float = 0.5
) -> np.ndarray:
    """Smooth a mesh by iteratively averaging vertex positions with neighbors."""
    if iterations <= 0 or len(faces) == 0:
        return vertices

    v = vertices.astype(np.float64).copy()
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    neighbor_sum = np.zeros_like(v)
    neighbor_count = np.zeros(len(v), dtype=np.float64)

    for _ in range(iterations):
        neighbor_sum.fill(0)
        neighbor_count.fill(0)

        np.add.at(neighbor_sum, edges[:, 0], v[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], v[edges[:, 0]])
        np.add.at(neighbor_count, edges[:, 0], 1)
        np.add.at(neighbor_count, edges[:, 1], 1)

        neighbor_count[neighbor_count == 0] = 1
        neighbor_avg = neighbor_sum / neighbor_count[:, None]
        v = v * (1.0 - factor) + neighbor_avg * factor

    return v.astype(np.float32)


def remove_outlier_triangles(
    vertices: np.ndarray, 
    faces: np.ndarray, 
    max_edge_ratio: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Remove giant stray triangles caused by distant noise points."""
    if len(faces) == 0:
        return vertices, faces

    # Find the maximum distance in the bounding box
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    max_dist = float(extent.max())
    if max_dist == 0:
        return vertices, faces

    # A triangle is an outlier if any of its edges is longer than 10% of the model
    max_allowed_edge = max_dist * max_edge_ratio

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    edge1 = np.linalg.norm(v1 - v0, axis=1)
    edge2 = np.linalg.norm(v2 - v1, axis=1)
    edge3 = np.linalg.norm(v0 - v2, axis=1)

    # Keep faces where ALL edges are small
    valid_mask = (edge1 < max_allowed_edge) & (edge2 < max_allowed_edge) & (edge3 < max_allowed_edge)
    
    new_faces = faces[valid_mask]
    
    # Clean up unused vertices
    used_verts = np.unique(new_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_verts] = np.arange(len(used_verts))
    
    return vertices[used_verts], remap[new_faces]