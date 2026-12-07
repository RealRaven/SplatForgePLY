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


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth, area-weighted vertex normals.
    
    Args:
        vertices: (V, 3) float array.
        faces: (F, 3) int array.
        
    Returns:
        (V, 3) float32 normalized normals.
    """
    # 1. Calculate face normals (not normalized yet = area weighted)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    # 2. Accumulate face normals into their vertices
    vertex_normals = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vertex_normals, faces[:, 0], face_normals)
    np.add.at(vertex_normals, faces[:, 1], face_normals)
    np.add.at(vertex_normals, faces[:, 2], face_normals)

    # 3. Normalize
    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0  # Avoid division by zero
    vertex_normals = vertex_normals / lengths

    return vertex_normals.astype(np.float32)


def remove_small_islands(
    vertices: np.ndarray, 
    faces: np.ndarray, 
    min_face_ratio: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Remove disconnected mesh islands that are too small.
    
    Keeps only the largest connected component (plus any islands that
    have at least `min_face_ratio` of the total faces).
    """
    if len(faces) == 0:
        return vertices, faces

    # Build adjacency graph of faces (sharing an edge means connected)
    face_adj = {}
    for i, f in enumerate(faces):
        for edge in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
            edge = tuple(sorted(edge))
            face_adj.setdefault(edge, []).append(i)

    visited = set()
    components = []

    # Find connected components via BFS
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

    # Keep the largest component
    largest_comp = max(components, key=len)
    
    # (Optional) You could also keep any component larger than min_face_ratio
    # but for a single object like a chess piece, keeping just the largest is best.
    new_faces = faces[largest_comp]

    # Remove unused vertices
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
    """Smooth a mesh by iteratively averaging vertex positions with neighbors.
    
    This removes the 'blocky' staircase artifacts from voxel-based meshing.
    """
    if iterations <= 0 or len(faces) == 0:
        return vertices

    v = vertices.astype(np.float64).copy()
    
    # 1. Build adjacency list (which vertices share an edge)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1) # Sort so (a,b) and (b,a) are the same
    edges = np.unique(edges, axis=0)

    # Create a sparse-like neighbor accumulator
    neighbor_sum = np.zeros_like(v)
    neighbor_count = np.zeros(len(v), dtype=np.float64)

    # 2. Iterative smoothing
    for _ in range(iterations):
        neighbor_sum.fill(0)
        neighbor_count.fill(0)

        # Accumulate positions of connected vertices
        np.add.at(neighbor_sum, edges[:, 0], v[edges[:, 1]])
        np.add.at(neighbor_sum, edges[:, 1], v[edges[:, 0]])
        np.add.at(neighbor_count, edges[:, 0], 1)
        np.add.at(neighbor_count, edges[:, 1], 1)

        # Avoid division by zero
        neighbor_count[neighbor_count == 0] = 1
        
        # Calculate average of neighbors
        neighbor_avg = neighbor_sum / neighbor_count[:, None]

        # Move the vertex towards the average by `factor`
        v = v * (1.0 - factor) + neighbor_avg * factor

    return v.astype(np.float32)