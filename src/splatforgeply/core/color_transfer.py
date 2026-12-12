"""Nearest-Gaussian sRGB color transfer onto reconstructed mesh vertices.

The original covariance/opacity/normal contribution rules determine whether a
mesh vertex is covered by the main transfer path. Covered vertices receive the
color of their globally nearest source Gaussian. Uncovered vertices retain the
existing opacity-aware multi-neighbor fallback. This preserves the successful
direct-nearest color selection without allowing distant overlapping Gaussian
contributions to darken or contaminate covered mesh vertices.

The covariance, opacity, normal, and relative-contribution checks are retained
to classify vertices as covered by the main path. They do not blend colors.
Uncovered vertices retain the existing opacity-aware multi-neighbor fallback.

All colors handled by the public functions are sRGB/display RGB, matching the
``GaussianSplat.colors`` produced by the PLY reader. The fallback blends in
sRGB space; :func:`smooth_mesh_colors` converts to linear light internally for
filtering and returns sRGB.
"""

from __future__ import annotations

import os

import numpy as np

from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply.reader import GaussianSplat
from splatforgeply.formats.ply.properties import linear_to_srgb, srgb_to_linear
from splatforgeply.spatial.hash_grid import HashGrid

_DEBUG_COLOR_TRANSFER = (
    os.environ.get("SPLATFORGEPLY_DEBUG_COLOR_TRANSFER") == "1"
)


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
    min_alpha: float = 1e-4,
    relative_alpha_threshold: float = 0.1,
    min_normal_alignment: float = 0.35,
) -> np.ndarray:
    """Transfer source sRGB/display RGB colors to mesh vertices.

    Args:
        mesh_vertices: Mesh vertex positions, shape ``(V, 3)``.
        splat_positions: Gaussian centers, shape ``(N, 3)``.
        splat_colors: sRGB/display RGB colors, shape ``(N, 3)``. These are the
            decoded colors from ``GaussianSplat.colors``; they are blended in
            sRGB space and must not be converted to linear light beforehand.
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
        min_alpha: Absolute minimum contribution. Contributions combine
            opacity (squared, as a confidence weight), the Gaussian falloff,
            and the optional normal ramp, so this threshold primarily rejects
            numerical dust rather than low-opacity floaters, which are instead
            out-competed by the opacity confidence weighting.
        relative_alpha_threshold: Contribution pruning threshold. Values
            greater than zero discard weights below this fraction of the
            strongest contribution at a vertex. Pruning trailing weak
            contributions keeps transparent floaters from tinting a vertex
            whose surface is dominated by opaque splats.
        min_normal_alignment: Minimum signed dot product between a mesh
            normal and an oriented flattened-Gaussian normal. Values are in [0, 1].
            This filter is used only when mesh normals are available.

    Returns:
        sRGB vertex colors as ``float32`` with shape ``(V, 3)``.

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
    min_alpha: float = 1e-4,
    relative_alpha_threshold: float = 0.1,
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


def _interpolated_fallback_colors(
    vertices: np.ndarray,
    positions: np.ndarray,
    colors: np.ndarray,
    opacity_confidence: np.ndarray,
    *,
    k: int = 8,
    power: float = 8.0,
    min_opacity_confidence: float = 0.25,
    vertex_chunk_size: int = 512,
    splat_chunk_size: int = 16384,
) -> np.ndarray:
    """Blend K nearest reliable splats by inverse-distance^power weighting.

    Used for mesh vertices whose normals face away from all nearby splats
    (typically the backside of a one-sided splat scene reconstructed as a
    thin mesh shell). The previous version randomly subsampled the reliable
    splats before querying, which destroyed local density and made adjacent
    vertices pick distant, unrelated splats. The result was severe salt-and-
    pepper noise that alternated between local and distant colors.

    This version processes the *full* reliable splat set in blocks so memory
    stays bounded, while K-NN remains exact. Weights use ``1 / d^power`` with
    a high default power so that when one splat is much closer than the rest
    the behaviour still matches pure nearest-neighbor; similarly distant
    candidates are blended evenly so local color gradients survive.
    """
    if len(vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    reliable_mask = opacity_confidence > min_opacity_confidence
    if not np.any(reliable_mask):
        reliable_mask = np.ones(len(positions), dtype=bool)

    reliable_positions = positions[reliable_mask]
    reliable_colors = colors[reliable_mask]
    n_reliable = len(reliable_positions)
    if n_reliable == 0:
        return np.zeros((len(vertices), 3), dtype=np.float32)

    k = min(k, n_reliable)
    out = np.empty((len(vertices), 3), dtype=np.float32)

    for v_start in range(0, len(vertices), vertex_chunk_size):
        v_end = min(v_start + vertex_chunk_size, len(vertices))
        v_chunk = vertices[v_start:v_end]
        v_count = len(v_chunk)

        # Running top-k state for this chunk of query vertices.
        best_dist_sq = np.full((v_count, k), np.inf, dtype=np.float64)
        best_idx = np.zeros((v_count, k), dtype=np.int64)

        for s_start in range(0, n_reliable, splat_chunk_size):
            s_end = min(s_start + splat_chunk_size, n_reliable)
            s_pos = reliable_positions[s_start:s_end]
            s_count = len(s_pos)

            diff = v_chunk[:, None, :] - s_pos[None, :, :]
            dist_sq = np.einsum("ijk,ijk->ij", diff, diff)

            # Reduce this splat block to its own top-k before merging with
            # the running best. Keeps intermediate arrays small regardless
            # of how many reliable splats exist.
            if s_count > k:
                local_part = np.argpartition(dist_sq, k - 1, axis=1)[:, :k]
                local_dist = np.take_along_axis(dist_sq, local_part, axis=1)
                local_idx = s_start + local_part
            else:
                local_dist = dist_sq
                local_idx = np.tile(
                    np.arange(s_start, s_end), (v_count, 1)
                )

            combined_dist = np.concatenate(
                [best_dist_sq, local_dist], axis=1
            )
            combined_idx = np.concatenate(
                [best_idx, local_idx], axis=1
            )
            final_part = np.argpartition(
                combined_dist, k - 1, axis=1
            )[:, :k]
            best_dist_sq = np.take_along_axis(
                combined_dist, final_part, axis=1
            )
            best_idx = np.take_along_axis(
                combined_idx, final_part, axis=1
            )

        nn_dist = np.sqrt(np.maximum(best_dist_sq, 0.0))
        weights = 1.0 / np.power(nn_dist + 1e-6, power)
        weight_sum = weights.sum(axis=1, keepdims=True)
        weights /= weight_sum

        nn_colors = reliable_colors[best_idx]
        out[v_start:v_end] = np.einsum(
            "ij,ijk->ik", weights, nn_colors
        )

    return np.clip(out, 0.0, 1.0).astype(np.float32)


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
    """Classify covered vertices, then sample their globally nearest splat."""
    vertex_count = len(mesh_vertices)
    gaussian_count = len(positions)

    safe_scales = np.maximum(np.abs(scales), 1e-6)

    quaternion_lengths = np.linalg.norm(rotations, axis=1)
    if np.any(quaternion_lengths <= 1e-12):
        bad_index = int(np.flatnonzero(quaternion_lengths <= 1e-12)[0])
        raise PipelineError(f"Gaussian quaternion {bad_index} has zero length")
    normalized_rotations = rotations / quaternion_lengths[:, None]

    rotation_matrices = np.stack(
        [_quaternion_to_matrix(q) for q in normalized_rotations], axis=0
    )

    opacity_confidence = np.maximum(opacity, 0.0) ** 2

    scale_squared = safe_scales * safe_scales
    axis_variance = np.einsum(
        "nij,nj->ni", rotation_matrices * rotation_matrices, scale_squared
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))
    support_limit = support_sigma * support_sigma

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

    gaussian_normals = np.zeros((gaussian_count, 3), dtype=np.float64)
    normal_is_reliable = np.zeros(gaussian_count, dtype=bool)
    if mesh_normals is not None:
        mesh_grid = HashGrid(mesh_vertices)
        nearest_mesh_vertices = mesh_grid.query_nearest_batch(positions)
        reference_normals = mesh_normals[nearest_mesh_vertices]
        reference_lengths = np.linalg.norm(reference_normals, axis=1)
        reliable_reference = reference_lengths > 1e-12
        normalized_reference = np.zeros_like(reference_normals)
        normalized_reference[reliable_reference] = (
            reference_normals[reliable_reference]
            / reference_lengths[reliable_reference, None]
        )

        gaussian_normals[reliable_reference] = (
            normalized_reference[reliable_reference]
        )
        normal_is_reliable[reliable_reference] = True

        order = np.argsort(safe_scales, axis=1)
        smallest = safe_scales[np.arange(gaussian_count), order[:, 0]]
        second_smallest = safe_scales[np.arange(gaussian_count), order[:, 1]]
        anisotropic = reliable_reference & (second_smallest / smallest >= 1.5)
        anisotropic_indices = np.flatnonzero(anisotropic)
        if anisotropic_indices.size:
            local_axes = order[anisotropic_indices, 0]
            covariance_normals = rotation_matrices[
                anisotropic_indices, :, local_axes
            ].copy()
            covariance_lengths = np.linalg.norm(covariance_normals, axis=1)
            valid_covariance = covariance_lengths > 1e-12
            covariance_normals[valid_covariance] /= covariance_lengths[
                valid_covariance, None
            ]
            alignments = np.einsum(
                "ij,ij->i",
                covariance_normals,
                normalized_reference[anisotropic_indices],
            )
            use_covariance = valid_covariance & (np.abs(alignments) >= 0.5)
            if np.any(use_covariance):
                selected = covariance_normals[use_covariance].copy()
                selected[alignments[use_covariance] < 0.0] *= -1.0
                selected_indices = anisotropic_indices[use_covariance]
                gaussian_normals[selected_indices] = selected
                normal_is_reliable[selected_indices] = True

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
                    cell_vertices = buckets.get(
                        _cell_key((x, y, z), grid_resolution)
                    )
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
        """Return vertex indices and confidence weights for one Gaussian."""
        confidence = opacity_confidence[gaussian_index]
        if confidence <= min_alpha:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )

        candidates = candidate_vertices(gaussian_index)
        if candidates.size == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )

        delta = mesh_vertices[candidates] - positions[gaussian_index]
        mahalanobis = np.einsum(
            "ij,jk,ik->i",
            delta,
            inverse_covariances[gaussian_index],
            delta,
        )
        valid = np.isfinite(mahalanobis) & (mahalanobis <= support_limit)
        if not np.any(valid):
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )

        candidate_indices = candidates[valid]
        distances = np.maximum(mahalanobis[valid], 0.0)

        if mesh_normals is not None and normal_is_reliable[gaussian_index]:
            candidate_normals = mesh_normals[candidate_indices]
            normal_lengths = np.linalg.norm(candidate_normals, axis=1)
            has_normal = normal_lengths > 1e-12
            alignment = np.ones(len(candidate_indices), dtype=np.float64)
            alignment[has_normal] = (
                candidate_normals[has_normal]
                @ gaussian_normals[gaussian_index]
            ) / normal_lengths[has_normal]
            soft_start = -0.5
            normal_weight = np.clip(
                (alignment - soft_start)
                / max(min_normal_alignment - soft_start, 1e-6),
                0.0,
                1.0,
            ) ** 2
            alpha = confidence * np.exp(-0.5 * distances) * normal_weight
        else:
            alpha = confidence * np.exp(-0.5 * distances)

        alpha_valid = np.isfinite(alpha) & (alpha > min_alpha)
        if not np.any(alpha_valid):
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )

        return candidate_indices[alpha_valid], alpha[alpha_valid]

    max_alpha = np.zeros(vertex_count, dtype=np.float64)
    for gaussian_index in range(gaussian_count):
        indices, weights = valid_contributions(gaussian_index)
        if indices.size:
            np.maximum.at(max_alpha, indices, weights)

    # Determine which vertices have at least one contribution accepted by
    # the original covariance/opacity/normal/pruning rules. Keep this mask as
    # the boundary between the main path and the existing uncovered-vertex
    # fallback, but do not average the accepted Gaussian colors.
    #
    # The validated experiment showed that direct nearest-Gaussian colors
    # remove the dark marks on vertices covered by the main path. The likely
    # issue is that a mesh vertex's nearest source Gaussian can lie outside
    # that Gaussian's covariance support, while a different, larger Gaussian
    # is accepted and then supplies a misleading blended color.
    contributed = np.zeros(vertex_count, dtype=bool)

    for gaussian_index in range(gaussian_count):
        indices, weights = valid_contributions(gaussian_index)
        if indices.size == 0:
            continue

        if relative_alpha_threshold > 0.0:
            keep = weights >= max_alpha[indices] * relative_alpha_threshold
            if not np.any(keep):
                continue
            indices = indices[keep]

        contributed[indices] = True

    result = np.empty((vertex_count, 3), dtype=np.float64)

    # Main path: use the globally nearest source Gaussian, exactly as in the
    # successful direct-nearest experiment. Do not restrict this lookup to
    # Gaussians that passed the covariance support test; the mask above only
    # determines which vertices belong to this main path.
    if np.any(contributed):
        nearest_grid = HashGrid(positions)
        nearest_indices = nearest_grid.query_nearest_batch(
            mesh_vertices[contributed]
        )
        result[contributed] = colors[nearest_indices]

    # Preserve the existing fallback unchanged for vertices that received no
    # accepted main-path contribution.
    fallback_indices = np.flatnonzero(~contributed)
    fallback_count = len(fallback_indices)
    if _DEBUG_COLOR_TRANSFER and fallback_count > 0:
        print(
            f"[color_transfer] {fallback_count}/{vertex_count} vertices fell "
            f"to fallback ({100.0 * fallback_count / max(vertex_count, 1):.1f}%)"
        )
    if fallback_count > 0:
        result[fallback_indices] = _interpolated_fallback_colors(
            mesh_vertices[fallback_indices],
            positions,
            colors,
            opacity_confidence,
        )

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def _suppress_isolated_color_outliers(
    colors_linear: np.ndarray,
    edge_a: np.ndarray,
    edge_b: np.ndarray,
    normals: np.ndarray,
    *,
    base_threshold: float = 0.08,
    dispersion_multiplier: float = 1.5,
    strength: float = 0.65,
    normal_alignment: float = 0.35,
    min_consensus: int = 2,
) -> np.ndarray:
    """Correct isolated color spikes when the connected surface agrees.

    This is deliberately not a general median blur. A vertex is adjusted only
    when its color is a clear outlier relative to at least ``min_consensus``
    neighboring vertices and those neighbors have a tight color consensus. At
    color boundaries, neighbor dispersion rises and the correction is
    suppressed. Neighbor selection is restricted to similarly oriented mesh
    surfaces, but the alignment gate is soft enough that concave, high-
    curvature regions -- where color speckles cluster -- still qualify.

    The neighborhood is built as a compact padded adjacency matrix and
    processed in chunks, keeping the operation practical for large meshes.
    Colors and thresholds are in linear RGB.
    """
    vertex_count = len(colors_linear)
    if vertex_count == 0 or len(edge_a) == 0 or strength <= 0.0:
        return colors_linear.copy()

    min_consensus = max(int(min_consensus), 2)

    source = np.concatenate((edge_a, edge_b)).astype(np.int64, copy=False)
    target = np.concatenate((edge_b, edge_a)).astype(np.int64, copy=False)
    order = np.argsort(source, kind="stable")
    source = source[order]
    target = target[order]

    degree = np.bincount(source, minlength=vertex_count)
    max_degree = int(degree.max(initial=0))
    if max_degree < min_consensus:
        return colors_linear.copy()

    row_starts = np.cumsum(degree, dtype=np.int64) - degree
    slots = np.arange(len(source), dtype=np.int64) - np.repeat(
        row_starts, degree
    )
    neighbors = np.zeros((vertex_count, max_degree), dtype=np.int64)
    neighbor_valid = np.zeros((vertex_count, max_degree), dtype=bool)
    neighbors[source, slots] = target
    neighbor_valid[source, slots] = True

    result = colors_linear.copy()
    chunk_size = max(1, min(65536, vertex_count))
    for start in range(0, vertex_count, chunk_size):
        end = min(start + chunk_size, vertex_count)
        local_neighbors = neighbors[start:end]
        valid = neighbor_valid[start:end].copy()

        alignment = np.einsum(
            "bkd,bd->bk", normals[local_neighbors], normals[start:end]
        )
        valid &= alignment >= normal_alignment
        active = np.flatnonzero(valid.sum(axis=1) >= min_consensus)
        if active.size == 0:
            continue

        active_neighbors = local_neighbors[active]
        active_valid = valid[active]
        neighbor_colors = colors_linear[active_neighbors].copy()
        neighbor_colors[~active_valid] = np.nan

        consensus = np.nanmedian(neighbor_colors, axis=1)
        neighbor_distance = np.linalg.norm(
            neighbor_colors - consensus[:, None, :], axis=2
        )
        dispersion = np.nanmedian(neighbor_distance, axis=1)

        vertex_ids = start + active
        residual = np.linalg.norm(
            colors_linear[vertex_ids] - consensus, axis=1
        )
        threshold = base_threshold + dispersion_multiplier * dispersion
        correction = strength * np.clip(
            (residual - threshold) / 0.35, 0.0, 1.0
        )
        changed = correction > 0.0
        if np.any(changed):
            selected = vertex_ids[changed]
            alpha = correction[changed, None]
            result[selected] = (
                colors_linear[selected] * (1.0 - alpha)
                + consensus[changed] * alpha
            )

    return result


def smooth_mesh_colors(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    iterations: int = 2,
    strength: float = 0.45,
    color_sigma: float = 0.5,
    normal_power: float = 4.0,
) -> np.ndarray:
    """Denoise transferred colors along the mesh without crossing hard creases.

    This approximates the local color averaging that occurs when overlapping
    Gaussian splats are rasterized to pixels. It operates on the mesh graph,
    not across 3-D space, so unrelated nearby surfaces are not mixed. Colors
    are filtered in linear light and returned in sRGB for texture baking.

    Args:
        vertices: Mesh positions with shape ``(V, 3)``.
        faces: Triangle indices with shape ``(F, 3)``.
        colors: sRGB colors with shape ``(V, 3)``.
        normals: Optional per-vertex normals. Computed from faces if omitted.
        iterations: Number of local denoising passes.
        strength: Blend amount toward the weighted neighbor average per pass.
        color_sigma: Bilateral color distance scale in linear RGB. Larger values
            remove stronger high-frequency color variation but soften details.
        normal_power: Exponent applied to positive normal alignment.

    Returns:
        Filtered sRGB colors as ``float32``.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.float32)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise PipelineError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise PipelineError("faces must have shape (F, 3)")
    if colors.shape != (len(vertices), 3):
        raise PipelineError("colors must have shape (V, 3)")
    if iterations <= 0 or len(faces) == 0:
        return colors.copy()
    if not 0.0 <= strength <= 1.0:
        raise PipelineError("strength must be in [0, 1]")
    if not np.isfinite(color_sigma) or color_sigma <= 0.0:
        raise PipelineError("color_sigma must be greater than 0")
    if not np.isfinite(normal_power) or normal_power < 0.0:
        raise PipelineError("normal_power must be non-negative")
    if not np.all(np.isfinite(colors)):
        raise PipelineError("colors contain NaN or infinite values")

    edge_parts = (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
    edges = np.unique(
        np.sort(np.concatenate(edge_parts, axis=0), axis=1), axis=0
    )
    if len(edges) == 0:
        return colors.copy()
    a, b = edges[:, 0], edges[:, 1]

    edge_lengths = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    positive_lengths = edge_lengths[edge_lengths > 1e-12]
    if positive_lengths.size == 0:
        return colors.copy()
    median_edge = float(np.median(positive_lengths))
    spatial_weight = np.exp(
        -0.5 * (edge_lengths / max(2.5 * median_edge, 1e-12)) ** 2
    )

    if normals is None:
        normals = _compute_vertex_normals(vertices, faces)
    else:
        normals = _normalize_normals(normals, len(vertices))
    normal_alignment = np.clip(
        np.einsum("ij,ij->i", normals[a], normals[b]), 0.0, 1.0
    )
    normal_weight = normal_alignment ** normal_power
    base_weight = spatial_weight * normal_weight

    current = srgb_to_linear(colors).astype(np.float64)

    current = _suppress_isolated_color_outliers(
        current,
        a,
        b,
        normals,
        base_threshold=0.08,
        dispersion_multiplier=1.5,
        strength=0.65,
        normal_alignment=0.25,
        min_consensus=2,
    )

    sigma_squared = float(color_sigma) ** 2
    for _ in range(int(iterations)):
        color_delta = current[a] - current[b]
        color_distance_squared = np.einsum(
            "ij,ij->i", color_delta, color_delta
        )
        color_weight = np.exp(
            -0.5 * color_distance_squared / sigma_squared
        )
        weights = base_weight * color_weight

        sums = np.zeros_like(current)
        weight_sums = np.zeros(len(current), dtype=np.float64)
        np.add.at(sums, a, weights[:, None] * current[b])
        np.add.at(sums, b, weights[:, None] * current[a])
        np.add.at(weight_sums, a, weights)
        np.add.at(weight_sums, b, weights)

        valid = weight_sums > 1e-12
        averages = current.copy()
        averages[valid] = sums[valid] / weight_sums[valid, None]
        current[valid] = (
            (1.0 - strength) * current[valid]
            + strength * averages[valid]
        )

    return linear_to_srgb(
        np.clip(current, 0.0, 1.0)
    ).astype(np.float32)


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
        raise PipelineError(
            "mesh_faces contains vertex indices outside mesh_vertices"
        )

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


def _cell_key(
    cell: np.ndarray | tuple[int, int, int], resolution: int
) -> int:
    x, y, z = (int(cell[0]), int(cell[1]), int(cell[2]))
    return (x * resolution + y) * resolution + z


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a normalized (w, x, y, z) quaternion to a 3x3 matrix."""
    q = np.asarray(q, dtype=np.float64)
    length = float(np.linalg.norm(q))
    if not np.isfinite(length) or length <= 1e-12:
        raise PipelineError(
            "Cannot convert a zero-length or invalid quaternion"
        )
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