"""Gaussian-weighted sRGB color transfer onto reconstructed mesh vertices.

The transfer is deliberately more selective than geometry voxelization:
- color support defaults to 1.5 sigma (rather than a broad 3-sigma tail),
- weak contributions are rejected relative to the strongest contribution at
  each vertex,
- optional mesh normals prevent flattened Gaussians on differently oriented
  surfaces from contaminating one another,
- quaternions are normalized before covariance calculations.

The public functions remain backwards-compatible with callers that only pass
mesh vertices and a GaussianSplat. For the best surface-aware result, pass
``mesh_faces=faces`` or ``mesh_normals=vertex_normals``.
"""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply.reader import GaussianSplat
from splatforgeply.spatial.hash_grid import HashGrid


def transfer_colors(
    mesh_vertices: np.ndarray,
    splat_positions: np.ndarray,
    splat_colors: np.ndarray,
    splat_scales: np.ndarray | None = None,
    splat_rotations: np.ndarray | None = None,
    splat_opacity: np.ndarray | None = None,
    *,
    mesh_normals: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
    support_sigma: float = 1.5,
    min_alpha: float = 1e-5,
    relative_alpha_threshold: float = 0.05,
    min_normal_alignment: float = 0.35,
) -> np.ndarray:
    """Transfer source sRGB/display RGB colors to mesh vertices.

    Args:
        mesh_vertices: Mesh vertex positions, shape ``(V, 3)``.
        splat_positions: Gaussian centers, shape ``(N, 3)``.
        splat_colors: Linear RGB colors, shape ``(N, 3)``.
        splat_scales: Positive Gaussian standard deviations, shape ``(N, 3)``.
        splat_rotations: Gaussian quaternions in ``(w, x, y, z)`` order,
            shape ``(N, 4)``.
        splat_opacity: Gaussian opacity values, shape ``(N,)``.
        mesh_normals: Optional vertex normals, shape ``(V, 3)``.
        mesh_faces: Optional triangle indices, shape ``(F, 3)``. If supplied
            and ``mesh_normals`` is omitted, area-weighted vertex normals are
            calculated from these faces.
        support_sigma: Mahalanobis support radius used for color transfer.
            This is independent of the geometry reconstruction settings.
        min_alpha: Absolute minimum Gaussian contribution.
        relative_alpha_threshold: Keep contributions at least this fraction
            of the strongest contribution at the same vertex. Set to 0 to
            disable relative filtering.
        min_normal_alignment: Minimum signed dot product between a mesh
            normal and an oriented flattened-Gaussian normal. Values are in [0, 1].
            This filter is used only when mesh normals are available.

    Returns:
        Linear RGB vertex colors as ``float32`` with shape ``(V, 3)``.

    Notes:
        If covariance attributes are omitted, the legacy nearest-neighbor
        transfer is used. Surface-normal filtering is optional to preserve
        compatibility with existing pipeline calls.
    """
    mesh_vertices = np.asarray(mesh_vertices, dtype=np.float64)
    splat_positions = np.asarray(splat_positions, dtype=np.float64)
    splat_colors = np.asarray(splat_colors, dtype=np.float32)

    if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
        raise PipelineError(
            f"mesh_vertices must be (V, 3), got {mesh_vertices.shape}"
        )
    if splat_positions.ndim != 2 or splat_positions.shape[1] != 3:
        raise PipelineError(
            f"splat_positions must be (N, 3), got {splat_positions.shape}"
        )
    if splat_colors.shape != splat_positions.shape:
        raise PipelineError(
            f"positions {splat_positions.shape} and colors "
            f"{splat_colors.shape} must match"
        )
    if len(splat_positions) == 0:
        raise PipelineError("Cannot transfer colors from an empty splat cloud")
    if len(mesh_vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if not np.all(np.isfinite(mesh_vertices)):
        raise PipelineError("mesh_vertices contains NaN or infinite values")
    if not np.all(np.isfinite(splat_positions)):
        raise PipelineError("splat_positions contains NaN or infinite values")
    if not np.all(np.isfinite(splat_colors)):
        raise PipelineError("splat_colors contains NaN or infinite values")

    if not np.isfinite(support_sigma) or support_sigma <= 0.0:
        raise PipelineError("support_sigma must be a finite value greater than 0")
    if not np.isfinite(min_alpha) or min_alpha < 0.0:
        raise PipelineError("min_alpha must be a finite value greater than or equal to 0")
    if (
        not np.isfinite(relative_alpha_threshold)
        or not 0.0 <= relative_alpha_threshold <= 1.0
    ):
        raise PipelineError("relative_alpha_threshold must be in [0, 1]")
    if not np.isfinite(min_normal_alignment) or not 0.0 <= min_normal_alignment <= 1.0:
        raise PipelineError("min_normal_alignment must be in [0, 1]")

    if mesh_normals is not None and mesh_faces is not None:
        raise PipelineError("Pass mesh_normals or mesh_faces, not both")
    if mesh_faces is not None:
        mesh_normals = _compute_vertex_normals(mesh_vertices, mesh_faces)
    elif mesh_normals is not None:
        mesh_normals = _normalize_normals(mesh_normals, len(mesh_vertices))

    use_gaussian_weights = (
        splat_scales is not None
        and splat_rotations is not None
        and splat_opacity is not None
    )

    if not use_gaussian_weights:
        grid = HashGrid(splat_positions)
        nearest = grid.query_nearest_batch(mesh_vertices)
        return np.clip(splat_colors[nearest], 0.0, 1.0).astype(np.float32)

    scales = np.asarray(splat_scales, dtype=np.float64)
    rotations = np.asarray(splat_rotations, dtype=np.float64)
    opacity = np.asarray(splat_opacity, dtype=np.float64)

    if scales.shape != (len(splat_positions), 3):
        raise PipelineError(f"scales must be (N, 3), got {scales.shape}")
    if rotations.shape != (len(splat_positions), 4):
        raise PipelineError(f"rotations must be (N, 4), got {rotations.shape}")
    if opacity.shape != (len(splat_positions),):
        raise PipelineError(f"opacity must be (N,), got {opacity.shape}")
    if not np.all(np.isfinite(scales)):
        raise PipelineError("splat_scales contains NaN or infinite values")
    if not np.all(np.isfinite(rotations)):
        raise PipelineError("splat_rotations contains NaN or infinite values")
    if not np.all(np.isfinite(opacity)):
        raise PipelineError("splat_opacity contains NaN or infinite values")

    return _transfer_gaussian_colors(
        mesh_vertices,
        splat_positions,
        splat_colors,
        scales,
        rotations,
        opacity,
        mesh_normals=mesh_normals,
        support_sigma=support_sigma,
        min_alpha=min_alpha,
        relative_alpha_threshold=relative_alpha_threshold,
        min_normal_alignment=min_normal_alignment,
    )


def transfer_gaussian_colors(
    mesh_vertices: np.ndarray,
    gaussians: GaussianSplat,
    *,
    mesh_normals: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
    support_sigma: float = 1.5,
    min_alpha: float = 1e-5,
    relative_alpha_threshold: float = 0.05,
    min_normal_alignment: float = 0.35,
) -> np.ndarray:
    """Convenience wrapper accepting a decoded ``GaussianSplat`` object."""
    return transfer_colors(
        mesh_vertices,
        gaussians.positions,
        gaussians.colors,
        gaussians.scales,
        gaussians.rotations,
        gaussians.opacity,
        mesh_normals=mesh_normals,
        mesh_faces=mesh_faces,
        support_sigma=support_sigma,
        min_alpha=min_alpha,
        relative_alpha_threshold=relative_alpha_threshold,
        min_normal_alignment=min_normal_alignment,
    )


def _transfer_gaussian_colors(
    mesh_vertices: np.ndarray,
    positions: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    opacity: np.ndarray,
    *,
    mesh_normals: np.ndarray | None,
    support_sigma: float,
    min_alpha: float,
    relative_alpha_threshold: float,
    min_normal_alignment: float,
) -> np.ndarray:
    """Perform a two-pass, locally filtered Gaussian color transfer."""
    vertex_count = len(mesh_vertices)
    gaussian_count = len(positions)

    # Tiny/zero scales make the inverse covariance numerically unstable.
    # PLY Gaussian scales are standard deviations, so their magnitude is used.
    safe_scales = np.maximum(np.abs(scales), 1e-6)

    # Normalize first: PLY quaternions can have small numerical deviations
    # from unit length. The rotation matrix formula assumes unit quaternions.
    quaternion_lengths = np.linalg.norm(rotations, axis=1)
    if np.any(quaternion_lengths <= 1e-12):
        bad_index = int(np.flatnonzero(quaternion_lengths <= 1e-12)[0])
        raise PipelineError(f"Gaussian quaternion {bad_index} has zero length")
    normalized_rotations = rotations / quaternion_lengths[:, None]

    rotation_matrices = np.stack(
        [_quaternion_to_matrix(q) for q in normalized_rotations], axis=0
    )

    scale_squared = safe_scales * safe_scales
    # Diagonal of R diag(s^2) R^T: axis-aligned half extents of the
    # rotated Gaussian support box.
    axis_variance = np.einsum(
        "nij,nj->ni", rotation_matrices * rotation_matrices, scale_squared
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))
    support_limit = support_sigma * support_sigma

    # Include the full Gaussian support in the grid bounds. Using only center
    # positions can clip support boxes at the outer edge of the point cloud.
    mins = np.min(positions - axis_extent, axis=0)
    maxs = np.max(positions + axis_extent, axis=0)
    side = max(float(np.max(maxs - mins)), 1e-9)
    grid_resolution = int(
        np.clip(round(max(vertex_count, 1) ** (1.0 / 3.0) * 2.0), 16, 256)
    )
    cell_size = max(side / grid_resolution, 1e-12)

    buckets: dict[int, list[int]] = {}
    vertex_cells = np.floor((mesh_vertices - mins) / cell_size).astype(np.int64)
    vertex_cells = np.clip(vertex_cells, 0, grid_resolution - 1)
    for vertex_index, cell in enumerate(vertex_cells):
        key = _cell_key(cell, grid_resolution)
        buckets.setdefault(key, []).append(vertex_index)

    # A flattened Gaussian's shortest local axis approximates its surface
    # normal. Only use it when the Gaussian is sufficiently anisotropic.
    gaussian_normals = np.zeros((gaussian_count, 3), dtype=np.float64)
    normal_is_reliable = np.zeros(gaussian_count, dtype=bool)
    if mesh_normals is not None:
        # Gaussian plane normals have no inherent sign. Orient each one toward
        # the nearest mesh vertex normal so a signed test can reject the
        # opposite side of a thin surface.
        mesh_grid = HashGrid(mesh_vertices)
        nearest_mesh_vertices = mesh_grid.query_nearest_batch(positions)
        for gaussian_index in range(gaussian_count):
            order = np.argsort(safe_scales[gaussian_index])
            smallest = safe_scales[gaussian_index, order[0]]
            second_smallest = safe_scales[gaussian_index, order[1]]
            if second_smallest / smallest >= 1.25:
                local_axis = int(order[0])
                normal = rotation_matrices[gaussian_index, :, local_axis]
                normal_length = np.linalg.norm(normal)
                if normal_length > 1e-12:
                    normal = normal / normal_length
                    reference_normal = mesh_normals[nearest_mesh_vertices[gaussian_index]]
                    if np.linalg.norm(reference_normal) > 1e-12:
                        if float(np.dot(normal, reference_normal)) < 0.0:
                            normal = -normal
                        gaussian_normals[gaussian_index] = normal
                        normal_is_reliable[gaussian_index] = True

    # Precompute each Gaussian's inverse covariance matrix.
    inverse_covariances = np.empty((gaussian_count, 3, 3), dtype=np.float64)
    for gaussian_index in range(gaussian_count):
        inverse_scale_squared = 1.0 / scale_squared[gaussian_index]
        matrix = rotation_matrices[gaussian_index]
        inverse_covariances[gaussian_index] = (
            matrix @ np.diag(inverse_scale_squared) @ matrix.T
        )

    def candidate_vertices(gaussian_index: int) -> np.ndarray:
        """Find mesh vertices in this Gaussian's axis-aligned support box."""
        mu = positions[gaussian_index]
        extent = axis_extent[gaussian_index]
        low = np.floor((mu - extent - mins) / cell_size).astype(np.int64)
        high = np.floor((mu + extent - mins) / cell_size).astype(np.int64)
        low = np.clip(low, 0, grid_resolution - 1)
        high = np.clip(high, 0, grid_resolution - 1)

        candidate_lists: list[np.ndarray] = []
        for x in range(int(low[0]), int(high[0]) + 1):
            for y in range(int(low[1]), int(high[1]) + 1):
                for z in range(int(low[2]), int(high[2]) + 1):
                    cell_vertices = buckets.get(_cell_key((x, y, z), grid_resolution))
                    if cell_vertices:
                        candidate_lists.append(
                            np.asarray(cell_vertices, dtype=np.int64)
                        )

        if not candidate_lists:
            return np.empty(0, dtype=np.int64)
        if len(candidate_lists) == 1:
            return candidate_lists[0]
        return np.unique(np.concatenate(candidate_lists))

    def valid_contributions(
        gaussian_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return vertex indices and alpha weights for one Gaussian."""
        local_opacity = opacity[gaussian_index]
        if local_opacity <= 0.0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        candidates = candidate_vertices(gaussian_index)
        if candidates.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        delta = mesh_vertices[candidates] - positions[gaussian_index]
        mahalanobis = np.einsum(
            "ij,jk,ik->i",
            delta,
            inverse_covariances[gaussian_index],
            delta,
        )
        valid = np.isfinite(mahalanobis) & (mahalanobis <= support_limit)
        if not np.any(valid):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        candidate_indices = candidates[valid]
        distances = np.maximum(mahalanobis[valid], 0.0)

        # Reject splats whose oriented surface normal disagrees with the
        # target normal. Gaussian normals are first oriented to their nearest
        # mesh normal, allowing this signed test to reject opposite surfaces.
        if mesh_normals is not None and normal_is_reliable[gaussian_index]:
            candidate_normals = mesh_normals[candidate_indices]
            has_normal = np.linalg.norm(candidate_normals, axis=1) > 1e-12
            alignment = candidate_normals @ gaussian_normals[gaussian_index]
            normal_valid = (~has_normal) | (alignment >= min_normal_alignment)
            if not np.any(normal_valid):
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
            candidate_indices = candidate_indices[normal_valid]
            distances = distances[normal_valid]

        alpha = local_opacity * np.exp(-0.5 * distances)
        alpha_valid = np.isfinite(alpha) & (alpha > min_alpha)
        if not np.any(alpha_valid):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        return candidate_indices[alpha_valid], alpha[alpha_valid]

    # Pass one: find the strongest local alpha for every mesh vertex. Pass two
    # discards weak long-tail contributions relative to that local maximum.
    max_alpha = np.zeros(vertex_count, dtype=np.float64)
    for gaussian_index in range(gaussian_count):
        indices, weights = valid_contributions(gaussian_index)
        if indices.size:
            np.maximum.at(max_alpha, indices, weights)

    weight_sum = np.zeros(vertex_count, dtype=np.float64)
    weighted_colors = np.zeros((vertex_count, 3), dtype=np.float64)

    for gaussian_index in range(gaussian_count):
        indices, weights = valid_contributions(gaussian_index)
        if indices.size == 0:
            continue

        if relative_alpha_threshold > 0.0:
            keep = weights >= max_alpha[indices] * relative_alpha_threshold
            if not np.any(keep):
                continue
            indices = indices[keep]
            weights = weights[keep]

        np.add.at(weight_sum, indices, weights)
        np.add.at(
            weighted_colors,
            indices,
            weights[:, None] * colors[gaussian_index][None, :],
        )

    result = np.empty((vertex_count, 3), dtype=np.float64)
    contributed = weight_sum > 0.0
    result[contributed] = (
        weighted_colors[contributed] / weight_sum[contributed, None]
    )

    # Vertices outside every Gaussian support use the nearest-center fallback.
    # This is intentionally only a fallback; the filtered Gaussian blend above
    # handles the vast majority of reconstructed surface vertices.
    if np.any(~contributed):
        nearest_grid = HashGrid(positions)
        fallback_indices = np.flatnonzero(~contributed)
        nearest = nearest_grid.query_nearest_batch(mesh_vertices[fallback_indices])
        result[fallback_indices] = colors[nearest]

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def _compute_vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Compute area-weighted vertex normals from triangular mesh faces."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise PipelineError(f"mesh_faces must be (F, 3), got {faces.shape}")
    if faces.size == 0:
        raise PipelineError("mesh_faces is empty; cannot compute vertex normals")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise PipelineError("mesh_faces contains vertex indices outside mesh_vertices")

    triangles = vertices[faces]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    vertex_normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], face_normals)
    return _normalize_normals(vertex_normals, len(vertices))


def _normalize_normals(normals: np.ndarray, expected_count: int) -> np.ndarray:
    """Validate and normalize a per-vertex normal array."""
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != (expected_count, 3):
        raise PipelineError(
            f"mesh_normals must be ({expected_count}, 3), got {normals.shape}"
        )
    if not np.all(np.isfinite(normals)):
        raise PipelineError("mesh_normals contains NaN or infinite values")

    lengths = np.linalg.norm(normals, axis=1)
    normalized = np.zeros_like(normals)
    valid = lengths > 1e-12
    normalized[valid] = normals[valid] / lengths[valid, None]
    return normalized


def _cell_key(cell: np.ndarray | tuple[int, int, int], resolution: int) -> int:
    x, y, z = (int(cell[0]), int(cell[1]), int(cell[2]))
    return (x * resolution + y) * resolution + z


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a normalized (w, x, y, z) quaternion to a 3x3 matrix."""
    q = np.asarray(q, dtype=np.float64)
    length = float(np.linalg.norm(q))
    if not np.isfinite(length) or length <= 1e-12:
        raise PipelineError("Cannot convert a zero-length or invalid quaternion")
    w, x, y, z = q / length

    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )
