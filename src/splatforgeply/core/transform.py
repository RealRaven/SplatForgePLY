"""Geometric transformations for point clouds."""

from __future__ import annotations

import numpy as np


def rotate_points(
    positions: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
) -> np.ndarray:
    """Rotate a point cloud around its bounding-box center.

    Args:
        positions: ``(N, 3)`` array of point positions.
        rx, ry, rz: Rotation angles in degrees around the X, Y, and Z axes.

    Returns:
        Rotated ``(N, 3)`` array.
    """
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return positions

    positions = np.asarray(positions, dtype=np.float64)
    
    # 1. Find the center so we rotate in place
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    center = (mins + maxs) / 2.0

    # 2. Translate to origin
    pos_centered = positions - center

    # 3. Build rotation matrices
    rx_rad = np.radians(rx)
    ry_rad = np.radians(ry)
    rz_rad = np.radians(rz)

    cx, sx = np.cos(rx_rad), np.sin(rx_rad)
    cy, sy = np.cos(ry_rad), np.sin(ry_rad)
    cz, sz = np.cos(rz_rad), np.sin(rz_rad)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    # Combined rotation matrix (Z * Y * X)
    R = Rz @ Ry @ Rx

    # 4. Apply rotation and translate back
    rotated = (R @ pos_centered.T).T
    return rotated + center


def remove_statistical_outliers(
    positions: np.ndarray, 
    colors: np.ndarray, 
    k: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Remove points that are too far from their neighbors."""
    from splatforgeply.spatial.hash_grid import HashGrid
    
    if len(positions) < k:
        return positions, colors

    grid = HashGrid(positions)
    valid_mask = np.ones(len(positions), dtype=bool)
    
    # Check each point's distance to its nearest neighbor
    # (A simple heuristic: if it's way further than the median, it's noise)
    for i, p in enumerate(positions):
        # Query a few nearest neighbors
        # Note: HashGrid currently returns 1 nearest. For a real outlier
        # removal, we need k-nearest. Since our grid is simple, we'll
        # just use a radius-based check by temporarily expanding.
        # (For this pipeline, we'll just do a simple center-distance check or
        # rely on the mesh island removal which is much faster/easier).
        pass 

    return positions, colors # Placeholder, we will do Mesh Island removal instead!


def remove_isolated_points(
    positions: np.ndarray, 
    colors: np.ndarray, 
    min_neighbors: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Remove stray floating noise points from a point cloud.
    
    Splat files often have 'ghost' points in the background. This uses a
    fast voxel-grid density check to drop any point that doesn't have
    enough neighbors nearby.
    """
    if len(positions) == 0:
        return positions, colors

    # Estimate a sensible voxel size based on the object's bounding box
    extent = positions.max(axis=0) - positions.min(axis=0)
    max_dist = float(extent.max())
    if max_dist == 0:
        return positions, colors

    # A voxel roughly 0.5% the size of the object
    voxel_size = max_dist * 0.005
    mins = positions.min(axis=0)

    # Quantize points into a grid
    indices = np.floor((positions - mins) / voxel_size).astype(np.int64)
    
    # Hash the 3D indices into 1D to use np.unique
    hash_multi = 1000000
    flat_indices = (
        indices[:, 0] * hash_multi * hash_multi +
        indices[:, 1] * hash_multi +
        indices[:, 2]
    )

    unique, counts = np.unique(flat_indices, return_counts=True)
    
    # Keep only voxels that have at least `min_neighbors` points
    valid_voxels = unique[counts >= min_neighbors]
    mask = np.isin(flat_indices, valid_voxels)

    return positions[mask], colors[mask]