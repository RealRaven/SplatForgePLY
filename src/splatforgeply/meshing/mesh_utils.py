"""Mesh cleanup, inspection, and shape-preserving smoothing utilities."""

from __future__ import annotations

import numpy as np


def mesh_bounds(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(verts, dtype=np.float64)
    if len(verts) == 0:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()
    return verts.min(axis=0), verts.max(axis=0)


def face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    triangles = verts[faces]
    return np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )


def is_watertight(faces: np.ndarray) -> bool:
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return True

    counts: dict[tuple[int, int], int] = {}
    for face in faces:
        for i in range(3):
            a = int(face[i])
            b = int(face[(i + 1) % 3])
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
    return all(count == 2 for count in counts.values())


def compute_vertex_normals(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(vertices, dtype=np.float64)
    if len(faces) == 0:
        return normals.astype(np.float32)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    triangle_normals = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, faces[:, 0], triangle_normals)
    np.add.at(normals, faces[:, 1], triangle_normals)
    np.add.at(normals, faces[:, 2], triangle_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0.0] = 1.0
    return (normals / lengths).astype(np.float32)


def _face_components(faces: np.ndarray) -> list[list[int]]:
    adjacency: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(faces):
        for i in range(3):
            a = int(face[i])
            b = int(face[(i + 1) % 3])
            key = (a, b) if a < b else (b, a)
            adjacency.setdefault(key, []).append(face_index)

    visited: set[int] = set()
    components: list[list[int]] = []

    for start in range(len(faces)):
        if start in visited:
            continue
        queue = [start]
        visited.add(start)
        component: list[int] = []

        while queue:
            current = queue.pop()
            component.append(current)
            face = faces[current]
            for i in range(3):
                a = int(face[i])
                b = int(face[(i + 1) % 3])
                key = (a, b) if a < b else (b, a)
                for neighbor in adjacency.get(key, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

        components.append(component)

    return components


def remove_small_islands(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_face_ratio: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove only very small disconnected components.

    The largest component is always retained. The default ratio is low enough
    to preserve thin limbs, ears, handles, and other legitimate islands.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return vertices, faces

    components = _face_components(faces)
    largest_size = max(len(component) for component in components)
    threshold = max(1, int(round(len(faces) * min_face_ratio)))

    keep: list[int] = []
    for component in components:
        if len(component) == largest_size or len(component) >= threshold:
            keep.extend(component)

    if not keep:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
        )

    new_faces = faces[np.asarray(keep, dtype=np.int64)]
    used_vertices = np.unique(new_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices))
    return vertices[used_vertices], remap[new_faces]


def remove_outlier_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_edge_ratio: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove unusually large triangles, usually caused by stray samples."""
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0 or max_edge_ratio <= 0.0:
        return vertices, faces

    extent = np.asarray(vertices, dtype=np.float64).max(axis=0) - np.asarray(
        vertices, dtype=np.float64
    ).min(axis=0)
    max_distance = float(np.max(extent))
    if max_distance <= 0.0:
        return vertices, faces

    max_edge = max_distance * max_edge_ratio
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    edge_lengths = np.stack(
        [
            np.linalg.norm(v1 - v0, axis=1),
            np.linalg.norm(v2 - v1, axis=1),
            np.linalg.norm(v0 - v2, axis=1),
        ],
        axis=1,
    )
    keep = np.all(edge_lengths < max_edge, axis=1)
    if not np.any(keep):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
        )

    new_faces = faces[keep]
    used_vertices = np.unique(new_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices))
    return vertices[used_vertices], remap[new_faces]


def _edge_arrays(faces: np.ndarray) -> np.ndarray:
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    return np.unique(np.sort(edges, axis=1), axis=0)


def _neighbor_average(
    vertices: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros_like(vertices, dtype=np.float64)
    counts = np.zeros(len(vertices), dtype=np.float64)
    np.add.at(sums, edges[:, 0], vertices[edges[:, 1]])
    np.add.at(sums, edges[:, 1], vertices[edges[:, 0]])
    np.add.at(counts, edges[:, 0], 1.0)
    np.add.at(counts, edges[:, 1], 1.0)
    counts[counts == 0.0] = 1.0
    return sums / counts[:, None], counts


def laplacian_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 2,
    factor: float = 0.5,
) -> np.ndarray:
    """Legacy Laplacian smoothing; limited to mild shrinkage by default."""
    if iterations <= 0 or len(faces) == 0:
        return vertices

    factor = float(np.clip(factor, 0.0, 1.0))
    current = np.asarray(vertices, dtype=np.float64).copy()
    edges = _edge_arrays(np.asarray(faces, dtype=np.int64))

    for _ in range(iterations):
        average, _ = _neighbor_average(current, edges)
        current = current * (1.0 - factor) + average * factor

    return current.astype(np.float32)


def taubin_smooth(
    vertices: np.ndarray, 
    faces: np.ndarray, 
    iterations: int = 10
) -> np.ndarray:
    """Shape-preserving smoothing using Taubin's lambda/mu algorithm.
    
    Alternates a positive Laplacian step (shrinking) with a negative
    Laplacian step (expanding) to smooth the mesh without losing volume.
    """
    if iterations <= 0 or len(faces) == 0:
        return vertices

    v = vertices.astype(np.float64).copy()
    
    # 1. Build adjacency list
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)

    neighbor_sum = np.zeros_like(v)
    neighbor_count = np.zeros(len(v), dtype=np.float64)

    # Taubin parameters (standard values)
    lam = 0.5
    mu = -0.53

    # 2. Iterative smoothing
    for _ in range(iterations):
        # --- Step A: Lambda (Shrink) ---
        neighbor_sum.fill(0)
        neighbor_count.fill(0)
        np.add.at(neighbor_sum, edges[:, 0], v[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], v[edges[:, 0]])
        np.add.at(neighbor_count, edges[:, 0], 1)
        np.add.at(neighbor_count, edges[:, 1], 1)
        neighbor_count[neighbor_count == 0] = 1
        
        neighbor_avg = neighbor_sum / neighbor_count[:, None]
        v = v + lam * (neighbor_avg - v)

        # --- Step B: Mu (Expand) ---
        neighbor_sum.fill(0)
        neighbor_count.fill(0)
        np.add.at(neighbor_sum, edges[:, 0], v[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], v[edges[:, 0]])
        np.add.at(neighbor_count, edges[:, 0], 1)
        np.add.at(neighbor_count, edges[:, 1], 1)
        neighbor_count[neighbor_count == 0] = 1
        
        neighbor_avg = neighbor_sum / neighbor_count[:, None]
        v = v + mu * (neighbor_avg - v)

    return v.astype(np.float32)


def remove_degenerate_faces(
    vertices: np.ndarray, faces: np.ndarray, area_epsilon: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Remove zero-area faces and compact unused vertices."""
    if len(faces) == 0:
        return vertices, faces

    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    doubled_area = np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )
    keep = doubled_area > area_epsilon
    if not np.any(keep):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
        )

    new_faces = np.asarray(faces, dtype=np.int64)[keep]
    used_vertices = np.unique(new_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices))
    return vertices[used_vertices], remap[new_faces]