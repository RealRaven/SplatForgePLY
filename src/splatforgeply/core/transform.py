"""Geometric transformations for Gaussian primitives."""

from __future__ import annotations

from dataclasses import replace
import numpy as np

from splatforgeply.formats.ply.reader import GaussianSplat


def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Return the combined XYZ rotation matrix for angles in degrees."""
    rx_rad = np.radians(rx)
    ry_rad = np.radians(ry)
    rz_rad = np.radians(rz)

    cx, sx = np.cos(rx_rad), np.sin(rx_rad)
    cy, sy = np.cos(ry_rad), np.sin(ry_rad)
    cz, sz = np.cos(rz_rad), np.sin(rz_rad)

    rx_mat = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry_mat = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz_mat = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz_mat @ ry_mat @ rx_mat


def rotate_points(
    positions: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
) -> np.ndarray:
    """Rotate positions around their bounding-box center."""
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return np.asarray(positions, dtype=np.float64)

    positions = np.asarray(positions, dtype=np.float64)
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    center = (mins + maxs) / 2.0
    matrix = rotation_matrix(rx, ry, rz)
    return ((matrix @ (positions - center).T).T + center).astype(np.float64)


def rotate_gaussians(
    gaussians: GaussianSplat,
    rx: float,
    ry: float,
    rz: float,
) -> GaussianSplat:
    """Rotate centers and covariance orientations together."""
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return gaussians

    positions = np.asarray(gaussians.positions, dtype=np.float64)
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2.0
    world_rotation = rotation_matrix(rx, ry, rz)
    rotated_positions = (
        (world_rotation @ (positions - center).T).T + center
    ).astype(np.float64)

    rotated_scales = np.empty_like(gaussians.scales, dtype=np.float64)
    rotated_rotations = np.empty_like(gaussians.rotations, dtype=np.float64)

    for i, (scale, quaternion) in enumerate(
        zip(gaussians.scales, gaussians.rotations)
    ):
        local_rotation = _quaternion_to_matrix(quaternion)
        covariance = (
            local_rotation
            @ np.diag(scale * scale)
            @ local_rotation.T
        )
        rotated_covariance = (
            world_rotation @ covariance @ world_rotation.T
        )
        eigenvalues, eigenvectors = np.linalg.eigh(rotated_covariance)
        eigenvalues = np.maximum(eigenvalues, 1e-16)

        if np.linalg.det(eigenvectors) < 0.0:
            eigenvectors[:, 0] *= -1.0

        rotated_scales[i] = np.sqrt(eigenvalues)
        rotated_rotations[i] = _matrix_to_quaternion(eigenvectors)

    return replace(
        gaussians,
        positions=rotated_positions,
        scales=rotated_scales,
        rotations=rotated_rotations,
    )


def validate_gaussians(gaussians: GaussianSplat) -> GaussianSplat:
    """Remove only mathematically invalid Gaussian samples.

    Isolated but finite Gaussians are deliberately preserved; isolated-point
    deletion is an aggressive point-cloud operation and is unsuitable for
    covariance-based reconstruction.
    """
    valid = (
        np.all(np.isfinite(gaussians.positions), axis=1)
        & np.all(np.isfinite(gaussians.colors), axis=1)
        & np.isfinite(gaussians.opacity)
        & np.all(np.isfinite(gaussians.scales), axis=1)
        & np.all(np.isfinite(gaussians.rotations), axis=1)
    )

    cleaned = replace(
        gaussians,
        positions=gaussians.positions[valid],
        colors=gaussians.colors[valid],
        opacity=np.clip(gaussians.opacity[valid], 0.0, 1.0),
        scales=np.maximum(gaussians.scales[valid], 1e-8),
        rotations=_normalize_rows(gaussians.rotations[valid]),
    )
    if len(cleaned.positions) == 0:
        raise ValueError("No valid finite Gaussians remain after validation")
    return cleaned


def _normalize_rows(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    out = np.tile(
        np.array([[1.0, 0.0, 0.0, 0.0]]), (len(quaternions), 1)
    )
    out[valid] = quaternions[valid] / norms[valid]
    return out


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to normalized ``[w, x, y, z]``."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]

    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ]
        )
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ]
        )
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ]
        )

    norm = np.linalg.norm(q)
    return q / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Legacy point-cloud helpers
# ---------------------------------------------------------------------------


def remove_statistical_outliers(
    positions: np.ndarray,
    colors: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy compatibility stub; the pipeline no longer performs this."""
    return positions, colors


def remove_isolated_points(
    positions: np.ndarray,
    colors: np.ndarray,
    min_neighbors: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy point-density filter retained only for API compatibility."""
    if len(positions) == 0:
        return positions, colors

    extent = positions.max(axis=0) - positions.min(axis=0)
    max_dist = float(extent.max())
    if max_dist == 0.0:
        return positions, colors

    voxel_size = max_dist * 0.005
    mins = positions.min(axis=0)
    indices = np.floor((positions - mins) / voxel_size).astype(np.int64)
    hash_multiplier = 1_000_000
    flat = (
        indices[:, 0] * hash_multiplier * hash_multiplier
        + indices[:, 1] * hash_multiplier
        + indices[:, 2]
    )
    unique, counts = np.unique(flat, return_counts=True)
    valid_voxels = unique[counts >= min_neighbors]
    mask = np.isin(flat, valid_voxels)
    return positions[mask], colors[mask]