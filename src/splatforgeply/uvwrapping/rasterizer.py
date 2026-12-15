"""Rasterize interpolated vertex colors into isolated UV charts."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from splatforgeply.uvwrapping.texture_filters import blur_texture_charts


def _face_chart_labels(faces: np.ndarray) -> np.ndarray:
    """Return connected-component IDs for edge-connected UV faces."""
    face_count = len(faces)
    if face_count == 0:
        return np.zeros(0, dtype=np.int32)

    parent = np.arange(face_count, dtype=np.int64)
    rank = np.zeros(face_count, dtype=np.uint8)

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = int(parent[item])
        return item

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if rank[root_left] < rank[root_right]:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        if rank[root_left] == rank[root_right]:
            rank[root_left] += 1

    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, (a, b, c) in enumerate(faces):
        for x, y in ((a, b), (b, c), (c, a)):
            edge_faces[(int(min(x, y)), int(max(x, y)))].append(face_index)

    for linked_faces in edge_faces.values():
        if len(linked_faces) == 2:
            union(linked_faces[0], linked_faces[1])

    roots: dict[int, int] = {}
    labels = np.empty(face_count, dtype=np.int32)
    for face_index in range(face_count):
        root = find(face_index)
        labels[face_index] = roots.setdefault(root, len(roots))
    return labels


def _dilate_chart_edges(
    atlas: np.ndarray,
    covered: np.ndarray,
    chart_labels: np.ndarray,
    padding: int = 4,
) -> np.ndarray:
    """Extend colors into padding without mixing neighboring UV charts.

    An empty texel is filled only when all already-filled neighbors belong to
    the same chart. Texels reached simultaneously by two different charts are
    left empty, preventing color bleed across UV islands.
    """
    if padding <= 0 or covered.all() or not covered.any():
        return atlas

    height, width = covered.shape
    atlas_rgb = atlas[..., :3]  # view; writes below propagate to ``atlas``

    # Per-pass scratch buffers (allocated once, reused via .fill()).
    acc = np.zeros((height, width, 3), dtype=np.uint16)
    count = np.zeros((height, width), dtype=np.uint8)
    pending_label = np.full((height, width), -1, dtype=np.int32)

    known = covered.copy()

    for _ in range(padding):
        acc.fill(0)
        count.fill(0)
        pending_label.fill(-1)
        touched = False

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue

                dst_y = slice(max(0, dy), min(height, height + dy))
                dst_x = slice(max(0, dx), min(width, width + dx))
                src_y = slice(max(0, -dy), min(height, height - dy))
                src_x = slice(max(0, -dx), min(width, width - dx))

                dst_empty = ~known[dst_y, dst_x]
                src_known = known[src_y, src_x]
                use = dst_empty & src_known
                if not use.any():
                    continue

                touched = True
                source_labels = chart_labels[src_y, src_x]
                current_labels = pending_label[dst_y, dst_x]
                incoming = source_labels[use]
                existing = current_labels[use]

                unset = existing == -1
                already_conflict = existing == -2
                existing[unset] = incoming[unset]
                new_conflict = (
                    (~unset) & (~already_conflict) & (existing != incoming)
                )
                existing[new_conflict] = -2
                current_labels[use] = existing

                acc_view = acc[dst_y, dst_x]
                count_view = count[dst_y, dst_x]
                source_colors = atlas_rgb[src_y, src_x]
                acc_view[use] += source_colors[use]
                count_view[use] += 1

        if not touched:
            break

        newly = (~known) & (count > 0) & (pending_label >= 0)
        if not newly.any():
            break

        n_count = count[newly]
        n_acc = acc[newly]
        averages = (n_acc // n_count[:, None]).astype(np.uint8)

        new_y, new_x = np.where(newly)
        atlas[new_y, new_x, :3] = averages
        chart_labels[new_y, new_x] = pending_label[newly]
        known[new_y, new_x] = True

    return atlas


def _triangles_overlap_positive_area(
    left: np.ndarray, right: np.ndarray, epsilon: float = 1e-7
) -> bool:
    """Return True only when two 2D triangles overlap in positive area."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)

    for triangle in (left, right):
        for index in range(3):
            edge = triangle[(index + 1) % 3] - triangle[index]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            length = float(np.linalg.norm(axis))
            if length <= 1e-12:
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


def rasterize(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    texture_size: int,
    padding: int = 4,
    blur_iterations: int = 0,
) -> np.ndarray:
    """Bake per-vertex colors into a UV atlas using barycentric interpolation."""
    uvs = np.asarray(uvs, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.float32)

    if texture_size <= 0:
        raise ValueError("texture_size must be positive")
    if padding < 0:
        raise ValueError("padding cannot be negative")
    if blur_iterations < 0:
        raise ValueError("blur_iterations cannot be negative")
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
    owner = np.full((texture_size, texture_size), -1, dtype=np.int32)
    face_chart = _face_chart_labels(faces)

    for face_index, face in enumerate(faces):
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

        # Calculate centroid for fallback painting
        cx = int(np.clip(np.round((p0[0] + p1[0] + p2[0]) / 3.0), min_x, max_x))
        cy = int(np.clip(np.round((p0[1] + p1[1] + p2[1]) / 3.0), min_y, max_y))
        centroid_color = np.clip(((c0 + c1 + c2) / 3.0) * 255.0, 0, 255).astype(np.uint8)

        xs = np.arange(min_x, max_x + 1)
        ys = np.arange(min_y, max_y + 1)
        gx, gy = np.meshgrid(xs, ys)
        denom = (
            (p1[1] - p2[1]) * (p0[0] - p2[0])
            + (p2[0] - p1[0]) * (p0[1] - p2[1])
        )
        
        if abs(float(denom)) < 1e-12:
            # Degenerate in UV space. Force-paint the centroid so the triangle isn't left black.
            atlas[cy, cx, :3] = centroid_color
            covered[cy, cx] = True
            owner[cy, cx] = face_index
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
            # Triangle missed all pixel centers (extremely thin/spiky). Force-paint centroid.
            atlas[cy, cx, :3] = centroid_color
            covered[cy, cx] = True
            owner[cy, cx] = face_index
            continue

        region_owner = owner[min_y:max_y + 1, min_x:max_x + 1]
        existing_owners = region_owner[mask]
        for previous_face in np.unique(existing_owners[existing_owners >= 0]):
            previous_face = int(previous_face)
            if previous_face == face_index:
                continue
            previous_uvs = uvs[faces[previous_face]]
            if _triangles_overlap_positive_area(previous_uvs, uvs[face]):
                raise ValueError(
                    "UV overlap detected between faces "
                    f"{previous_face} and {face_index} (positive-area overlap); "
                    "reduce max_normal_angle or increase texture_size"
                )

        interpolated = (
            w0[mask, None] * c0
            + w1[mask, None] * c1
            + w2[mask, None] * c2
        )
        atlas_region = atlas[min_y:max_y + 1, min_x:max_x + 1]
        atlas_region[mask, :3] = np.clip(
            interpolated * 255.0, 0, 255
        ).astype(np.uint8)
        covered[min_y:max_y + 1, min_x:max_x + 1][mask] = True
        region_owner[mask] = face_index

    owner[covered] = face_chart[owner[covered]]

    atlas = _dilate_chart_edges(
        atlas,
        covered,
        owner,
        padding=padding,
    )
    return blur_texture_charts(atlas, owner, iterations=blur_iterations)