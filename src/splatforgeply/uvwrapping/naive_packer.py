"""Dependency-free UV chart generation and atlas packing.

Faces are grouped into connected, approximately planar charts using mesh
adjacency and face-normal similarity. Each chart is projected onto a local
2-D plane, then the chart bounding rectangles are packed into a square atlas.
This avoids assigning an isolated texture tile to every triangle and uses
NumPy only.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def _face_normals_and_areas(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = np.zeros_like(cross, dtype=np.float64)
    valid = lengths > 1e-12
    normals[valid] = cross[valid] / lengths[valid, None]
    return normals, lengths * 0.5


def _build_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    """Build edge-connected face adjacency for manifold edges."""
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, (a, b, c) in enumerate(faces):
        for x, y in ((a, b), (b, c), (c, a)):
            edge_faces[(int(min(x, y)), int(max(x, y)))].append(face_index)

    adjacency: list[list[int]] = [[] for _ in range(len(faces))]
    for linked_faces in edge_faces.values():
        # Only traverse manifold edges. Non-manifold edges are natural chart cuts.
        if len(linked_faces) == 2:
            left, right = linked_faces
            adjacency[left].append(right)
            adjacency[right].append(left)
    return adjacency


def _make_charts(
    face_normals: np.ndarray,
    adjacency: list[list[int]],
    max_normal_angle: float,
) -> tuple[list[list[int]], np.ndarray]:
    """Split the mesh into connected patches with a bounded normal cone."""
    cosine_limit = float(np.cos(np.deg2rad(max_normal_angle)))
    assigned = np.zeros(len(face_normals), dtype=bool)
    charts: list[list[int]] = []
    face_chart = np.full(len(face_normals), -1, dtype=np.int64)

    # Start larger, more stable faces first; this generally gives smoother charts.
    face_order = np.argsort(-np.linalg.norm(face_normals, axis=1))
    for seed in face_order:
        seed = int(seed)
        if assigned[seed]:
            continue
        chart_id = len(charts)
        seed_normal = face_normals[seed]
        chart_faces: list[int] = []
        queue: deque[int] = deque([seed])
        assigned[seed] = True

        while queue:
            current = queue.popleft()
            chart_faces.append(current)
            face_chart[current] = chart_id
            for neighbor in adjacency[current]:
                if assigned[neighbor]:
                    continue
                normal = face_normals[neighbor]
                # Degenerate faces have a zero normal and are cut into their own chart.
                if float(np.dot(seed_normal, normal)) >= cosine_limit:
                    assigned[neighbor] = True
                    queue.append(neighbor)

        charts.append(chart_faces)

    return charts, face_chart


def _chart_projection(
    vertices: np.ndarray,
    faces: np.ndarray,
    chart_faces: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return chart vertex IDs and their local 2-D projection/bounds."""
    chart_face_array = np.asarray(chart_faces, dtype=np.int64)
    vertex_ids = np.unique(faces[chart_face_array].reshape(-1))
    points = vertices[vertex_ids].astype(np.float64, copy=False)
    center = points.mean(axis=0)

    # Use the chart's averaged oriented face normal for a stable tangent frame.
    triangles = vertices[faces[chart_face_array]]
    raw_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    average_normal = raw_normals.sum(axis=0)
    normal_length = float(np.linalg.norm(average_normal))
    if normal_length <= 1e-12:
        average_normal = np.array([0.0, 0.0, 1.0])
    else:
        average_normal /= normal_length

    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, average_normal))) > 0.85:
        reference = np.array([0.0, 1.0, 0.0])
    tangent_u = np.cross(reference, average_normal)
    tangent_u /= max(float(np.linalg.norm(tangent_u)), 1e-12)
    tangent_v = np.cross(average_normal, tangent_u)
    tangent_v /= max(float(np.linalg.norm(tangent_v)), 1e-12)

    relative = points - center
    projected = np.column_stack((relative @ tangent_u, relative @ tangent_v))
    minimum = projected.min(axis=0)
    maximum = projected.max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-8)
    return vertex_ids, projected, minimum, extent


def _shelf_pack(
    extents: np.ndarray,
    scale: float,
    texture_size: int,
    padding: int,
) -> list[tuple[int, int, int, int, bool]] | None:
    """Pack chart rectangles into horizontal shelves without extra libraries."""
    inner = np.maximum(2, np.ceil(extents * scale).astype(np.int64))
    rects = inner + 2 * padding
    order = np.argsort(-np.max(rects, axis=1), kind="stable")
    placements: list[tuple[int, int, int, int, bool] | None] = [None] * len(rects)

    x = 0
    y = 0
    row_height = 0
    for chart_index in order:
        width, height = int(rects[chart_index, 0]), int(rects[chart_index, 1])
        orientations = [(width, height, False), (height, width, True)]
        fitting = [
            item for item in orientations
            if x + item[0] <= texture_size
            and y + max(row_height, item[1]) <= texture_size
        ]
        if fitting:
            chosen = min(
                fitting,
                key=lambda item: (max(row_height, item[1]), texture_size - x - item[0]),
            )
        else:
            if row_height:
                y += row_height
                x = 0
                row_height = 0
            fitting = [
                item for item in orientations
                if item[0] <= texture_size and item[1] <= texture_size
            ]
            if not fitting:
                return None
            chosen = min(fitting, key=lambda item: (item[1], item[0]))

        placed_width, placed_height, rotated = chosen
        if x + placed_width > texture_size or y + placed_height > texture_size:
            return None
        placements[int(chart_index)] = (
            x, y, placed_width, placed_height, rotated
        )
        x += placed_width
        row_height = max(row_height, placed_height)

    if any(item is None for item in placements):
        return None
    return [item for item in placements if item is not None]


def unwrap(
    vertices: np.ndarray,
    faces: np.ndarray,
    texture_size: int = 1024,
    padding: int = 1,
    max_normal_angle: float = 75.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate connected UV charts without third-party dependencies.

    Args:
        vertices: ``(N, 3)`` source vertex positions.
        faces: ``(M, 3)`` triangle indices into ``vertices``.
        texture_size: Square atlas resolution in pixels.
        padding: Empty texels reserved around every chart.
        max_normal_angle: Maximum angle between a chart seed normal and an
            included face normal. Smaller values make more, flatter charts.

    Returns:
        ``vertex_mapping``: Source vertex index for each UV-split output vertex.
        ``uv_faces``: Faces indexing the UV-split vertices.
        ``uvs``: Normalized UV coordinates in bottom-left origin.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if texture_size < 16:
        raise ValueError("texture_size must be at least 16 pixels")
    if padding < 1:
        raise ValueError("padding must be at least 1 pixel")
    if not 0.0 < max_normal_angle < 90.0:
        raise ValueError("max_normal_angle must be between 0 and 90 degrees")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices contain NaN or infinite values")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("face index is outside the vertex array")
    if len(faces) == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 2), dtype=np.float32),
        )

    face_normals, face_areas = _face_normals_and_areas(vertices, faces)
    # Degenerate faces cannot define a useful chart orientation. Give them a
    # stable normal so they remain represented rather than silently disappearing.
    degenerate = face_areas <= 1e-12
    face_normals[degenerate] = np.array([0.0, 0.0, 1.0])

    adjacency = _build_face_adjacency(faces)
    charts, _face_chart = _make_charts(face_normals, adjacency, max_normal_angle)

    chart_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    extents = np.zeros((len(charts), 2), dtype=np.float64)
    for chart_id, chart_faces in enumerate(charts):
        data = _chart_projection(vertices, faces, chart_faces)
        chart_data.append(data)
        extents[chart_id] = data[3]

    # Find the largest uniform scale that fits all chart rectangles.
    # Start from a conservative area estimate, then refine with binary search.
    total_area = float(np.sum(np.maximum(extents[:, 0] * extents[:, 1], 1e-10)))
    usable_area = float((texture_size - 2 * padding) ** 2) * 0.62
    high = float(np.sqrt(usable_area / max(total_area, 1e-12)))
    low = 0.0
    best_placements = _shelf_pack(extents, high, texture_size, padding)
    if best_placements is None:
        for _ in range(32):
            high *= 0.8
            best_placements = _shelf_pack(extents, high, texture_size, padding)
            if best_placements is not None:
                break
    if best_placements is None:
        raise RuntimeError(
            "Could not pack UV charts into the requested texture size; "
            "increase texture_size or reduce chart padding"
        )

    low = high
    upper = high * 1.5
    for _ in range(18):
        candidate = (low + upper) * 0.5
        candidate_placements = _shelf_pack(extents, candidate, texture_size, padding)
        if candidate_placements is None:
            upper = candidate
        else:
            low = candidate
            best_placements = candidate_placements

    vertex_mapping: list[int] = []
    uv_list: list[tuple[float, float]] = []
    face_indices = np.empty((len(faces), 3), dtype=np.int64)

    for chart_id, (vertex_ids, projected, minimum, extent) in enumerate(chart_data):
        x, y, _packed_w, _packed_h, rotated = best_placements[chart_id]
        local = (projected - minimum) * low
        if rotated:
            local_x = np.maximum(extent[1] * low - local[:, 1], 0.0)
            local_y = local[:, 0]
        else:
            local_x = local[:, 0]
            local_y = local[:, 1]

        # Atlas coordinates use a top-left pixel grid internally; returned UVs
        # use bottom-left origin as expected by the GLB writer.
        pixel_x = x + padding + local_x
        pixel_y = y + padding + local_y
        pixel_x = np.clip(pixel_x, 0.0, texture_size - 1.0)
        pixel_y = np.clip(pixel_y, 0.0, texture_size - 1.0)

        chart_vertex_map: dict[int, int] = {}
        for source_vertex, px, py in zip(vertex_ids, pixel_x, pixel_y, strict=True):
            output_index = len(vertex_mapping)
            chart_vertex_map[int(source_vertex)] = output_index
            vertex_mapping.append(int(source_vertex))
            uv_list.append((float(px / (texture_size - 1)), float(1.0 - py / (texture_size - 1))))

        for face_index in charts[chart_id]:
            face_indices[face_index] = [chart_vertex_map[int(v)] for v in faces[face_index]]

    return (
        np.asarray(vertex_mapping, dtype=np.int64),
        face_indices,
        np.asarray(uv_list, dtype=np.float32),
    )
