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



def _triangles_overlap_positive_area(
    left: np.ndarray, right: np.ndarray, epsilon: float = 1e-10
) -> bool:
    """Return True when two 2-D triangles overlap by positive area."""
    for triangle in (left, right):
        for index in range(3):
            edge = triangle[(index + 1) % 3] - triangle[index]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            length = float(np.linalg.norm(axis))
            if length <= 1e-14:
                continue
            axis /= length
            left_projection = left @ axis
            right_projection = right @ axis
            overlap = min(
                float(left_projection.max()), float(right_projection.max())
            ) - max(
                float(left_projection.min()), float(right_projection.min())
            )
            if overlap <= epsilon:
                return False
    return True


def _first_chart_overlap(
    faces: np.ndarray,
    chart_faces: list[int],
    vertex_ids: np.ndarray,
    projected: np.ndarray,
) -> tuple[int, int] | None:
    """Find a pair of source face IDs that folds over in this projection.

    A sweep over triangle bounding boxes keeps this check practical for chart
    sizes in the low hundreds; exact SAT testing is only used for candidates.
    """
    local_faces = np.searchsorted(vertex_ids, faces[np.asarray(chart_faces)])
    triangles = projected[local_faces]
    bounds_min = triangles.min(axis=1)
    bounds_max = triangles.max(axis=1)
    order = np.argsort(bounds_min[:, 0], kind="stable")

    for order_index, local_left in enumerate(order):
        left_max_x = bounds_max[local_left, 0]
        for local_right in order[order_index + 1:]:
            if bounds_min[local_right, 0] >= left_max_x - 1e-10:
                break
            if (
                bounds_max[local_left, 1] <= bounds_min[local_right, 1] + 1e-10
                or bounds_max[local_right, 1] <= bounds_min[local_left, 1] + 1e-10
            ):
                continue
            if _triangles_overlap_positive_area(
                triangles[local_left], triangles[local_right]
            ):
                return (
                    int(chart_faces[int(local_left)]),
                    int(chart_faces[int(local_right)]),
                )
    return None


def _split_projected_chart(
    vertices: np.ndarray,
    faces: np.ndarray,
    chart_faces: list[int],
    max_faces_per_chart: int,
) -> list[tuple[list[int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Recursively split charts until projections are locally one-to-one.

    The planar projection is efficient and sharp on locally flat regions, but
    even a small normal cone cannot prevent a long, curved or folded surface
    patch from covering itself in 2-D. Such a chart is bisected along projected
    face-centroid space, then each half is validated independently. This keeps
    the common case as connected multi-face charts while isolating only the
    regions that would otherwise produce a corrupted bake.
    """
    chart_faces = list(chart_faces)
    if len(chart_faces) <= 1:
        return [(chart_faces, _chart_projection(vertices, faces, chart_faces))]

    # Split oversized charts before performing pairwise UV collision checks.
    # This bounds the expensive overlap validation to small local patches even
    # for meshes containing hundreds of thousands of triangles.
    if len(chart_faces) > max_faces_per_chart:
        triangles_3d = vertices[faces[np.asarray(chart_faces)]]
        centroids_3d = triangles_3d.mean(axis=1)
        axis = int(np.argmax(np.ptp(centroids_3d, axis=0)))
        order = np.argsort(centroids_3d[:, axis], kind="stable")
    else:
        data = _chart_projection(vertices, faces, chart_faces)
        vertex_ids, projected, _minimum, _extent = data
        local_faces = np.searchsorted(
            vertex_ids, faces[np.asarray(chart_faces)]
        )
        triangles = projected[local_faces]
        centroids = triangles.mean(axis=1)
        overlap = _first_chart_overlap(
            faces, chart_faces, vertex_ids, projected
        )

        if overlap is None:
            return [(chart_faces, data)]

        left_face, right_face = overlap
        left_local = chart_faces.index(left_face)
        right_local = chart_faces.index(right_face)
        delta = np.abs(centroids[left_local] - centroids[right_local])
        axis = int(np.argmax(delta)) if float(delta.max()) > 1e-12 else int(
            np.argmax(np.ptp(centroids, axis=0))
        )
        order = np.argsort(centroids[:, axis], kind="stable")

    # Sorting by centroid makes the halves spatially compact, improving both
    # projection quality and packing efficiency. Stable sorting makes results
    # deterministic across runs.
    midpoint = len(order) // 2
    if midpoint == 0 or midpoint == len(order):
        midpoint = len(order) // 2
    left_indices = order[:midpoint]
    right_indices = order[midpoint:]
    left_faces = [chart_faces[int(index)] for index in left_indices]
    right_faces = [chart_faces[int(index)] for index in right_indices]

    # A median split always gives two non-empty groups for len > 1. Recurse
    # until every output atlas chart is both small enough and overlap-free.
    return (
        _split_projected_chart(
            vertices, faces, left_faces, max_faces_per_chart
        )
        + _split_projected_chart(
            vertices, faces, right_faces, max_faces_per_chart
        )
    )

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


def _find_pack_scale(
    extents: np.ndarray,
    texture_size: int,
    padding: int,
    iterations: int = 32,
) -> tuple[float, list[tuple[int, int, int, int, bool]]] | None:
    """Find the largest usable chart scale without false packing failures.

    A previous search only reduced its estimated scale by 20 percent for a
    fixed number of attempts. Very thin or tiny chart bounds can make the area
    estimate enormous, so that search could stop before reaching a scale that
    fits even though the minimum-size charts fit easily.

    This routine first verifies the guaranteed minimum interior size (2x2px),
    then brackets a feasible scale and binary-searches that bracket. The upper
    bound ensures no individual chart can exceed the atlas dimensions.
    """
    if len(extents) == 0:
        return 0.0, []

    # Establish feasibility before trying to optimize texture usage. A scale
    # of zero still gives each chart the packer's minimum 2x2px interior.
    best_placements = _shelf_pack(
        extents, 0.0, texture_size, padding
    )
    if best_placements is None:
        return None

    largest_extent = float(np.max(extents))
    if not np.isfinite(largest_extent) or largest_extent <= 0.0:
        largest_extent = 1e-8
    maximum_scale = (texture_size - 2 * padding) / largest_extent
    if not np.isfinite(maximum_scale) or maximum_scale <= 0.0:
        return 0.0, best_placements

    total_area = float(
        np.sum(np.maximum(extents[:, 0] * extents[:, 1], 1e-10))
    )
    usable_area = float((texture_size - 2 * padding) ** 2) * 0.62
    estimated_scale = float(
        np.sqrt(usable_area / max(total_area, 1e-12))
    )
    high = min(max(estimated_scale, 0.0), maximum_scale)

    low = 0.0
    upper = high
    candidate = _shelf_pack(extents, high, texture_size, padding)
    if candidate is not None:
        low = high
        best_placements = candidate

        # The area estimate is intentionally conservative, but test a little
        # higher so the final atlas does not lose resolution unnecessarily.
        upper = min(maximum_scale, max(high * 1.5, high + 1e-12))
        while upper > low:
            candidate = _shelf_pack(
                extents, upper, texture_size, padding
            )
            if candidate is None:
                break
            low = upper
            best_placements = candidate
            if low >= maximum_scale:
                return low, best_placements
            upper = min(maximum_scale, upper * 1.5)
    # If the initial estimate failed, low remains the already-verified zero
    # scale and upper is the failed estimate. Otherwise it is the first failed
    # expansion. In both cases, the bracket contains a feasible lower bound.
    if upper <= low:
        return low, best_placements

    for _ in range(max(1, int(iterations))):
        middle = low + (upper - low) * 0.5
        if middle <= low or middle >= upper:
            break
        candidate = _shelf_pack(
            extents, middle, texture_size, padding
        )
        if candidate is None:
            upper = middle
        else:
            low = middle
            best_placements = candidate

    return low, best_placements


def unwrap(
    vertices: np.ndarray,
    faces: np.ndarray,
    texture_size: int = 18432,
    padding: int = 8,
    max_normal_angle: float = 15.0,
    max_faces_per_chart: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate connected UV charts without third-party dependencies.

    Args:
        vertices: ``(N, 3)`` source vertex positions.
        faces: ``(M, 3)`` triangle indices into ``vertices``.
        texture_size: Square atlas resolution in pixels.
        padding: Empty texels reserved around every chart. The default 8-pixel
            margin keeps the rasterizer's 4-pixel edge dilation isolated.
        max_normal_angle: Initial maximum angle between a chart seed normal
            and an included face normal. If the resulting chart count cannot
            fit, wider cones are tried automatically up to 75 degrees. Every
            projected chart is still checked and split if it self-overlaps.
        max_faces_per_chart: Maximum number of faces in a projected chart.
            Oversized charts are split into smaller, spatially compact charts.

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
    if max_faces_per_chart < 1:
        raise ValueError("max_faces_per_chart must be at least 1")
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

    # Dense, noisy reconstructions can produce more tiny charts than a texture
    # can possibly hold when the normal cone is very conservative. Retry with
    # progressively wider cones before failing. Every candidate chart is still
    # checked for UV self-overlap and split when required, so this improves
    # packing capacity without allowing overlapping atlas islands.
    minimum_tile = 2 + 2 * padding
    grid_capacity = (texture_size // minimum_tile) ** 2
    angle_attempts = [float(max_normal_angle)]
    for candidate_angle in (30.0, 45.0, 60.0, 75.0):
        if candidate_angle > angle_attempts[-1] + 1e-9:
            angle_attempts.append(candidate_angle)

    selected_charts: list[list[int]] | None = None
    chart_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    best_placements: list[tuple[int, int, int, int, bool]] = []
    last_chart_count = 0
    last_attempt_angle = angle_attempts[0]

    for attempt_angle in angle_attempts:
        last_attempt_angle = attempt_angle
        charts, _face_chart = _make_charts(
            face_normals, adjacency, attempt_angle
        )
        last_chart_count = len(charts)

        # Chart projection can only preserve or increase the chart count. Skip
        # its more expensive overlap checks when the current count already
        # exceeds the absolute minimum-tile capacity of the target atlas.
        if len(charts) > grid_capacity:
            # If every face is already its own chart, widening the normal cone
            # cannot help: the mesh has no usable shared-edge connectivity.
            if len(charts) == len(faces):
                break
            continue

        safe_charts: list[list[int]] = []
        safe_chart_data: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        for chart_faces in charts:
            for safe_faces, data in _split_projected_chart(
                vertices, faces, chart_faces, max_faces_per_chart
            ):
                safe_charts.append(safe_faces)
                safe_chart_data.append(data)

        last_chart_count = len(safe_charts)
        if last_chart_count > grid_capacity:
            continue

        extents = np.asarray(
            [data[3] for data in safe_chart_data], dtype=np.float64
        ).reshape((-1, 2))
        pack_result = _find_pack_scale(extents, texture_size, padding)
        if pack_result is not None:
            _scale, best_placements = pack_result
            selected_charts = safe_charts
            chart_data = safe_chart_data
            break

    if selected_charts is None:
        raise RuntimeError(
            f"Could not pack {last_chart_count:,} UV charts into a "
            f"{texture_size}x{texture_size} texture with {padding}px chart padding, "
            "even after adaptive chart merging and at the minimum 2x2px chart interior. "
            f"Each chart needs at least {minimum_tile}x{minimum_tile}px; "
            f"a regular grid would hold about {grid_capacity:,} charts. "
            f"The widest attempted normal cone was {last_attempt_angle:.0f} degrees. "
            "Try a larger texture, lower Voxel Resolution, or Vertex Colors."
        )

    charts = selected_charts
    # Recompute the chosen scale from the placements' dimensions only once.
    # _find_pack_scale has already selected the best scale; infer it from any
    # non-zero chart extent and the corresponding packed interior dimensions.
    # Keep the exact scale returned by the successful attempt.
    low = _scale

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
