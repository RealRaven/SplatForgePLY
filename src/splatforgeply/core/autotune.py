"""Auto-tune meshing parameters by comparing 2D projections."""

from __future__ import annotations

import numpy as np
from splatforgeply.core.pipeline import convert
from splatforgeply.formats.ply.reader import read_ply
from splatforgeply.core.voxelizer import voxelize
from splatforgeply.core.smoother import blur_density
from splatforgeply.meshing.surface_nets_mesher import surface_nets
from splatforgeply.meshing.mesh_utils import laplacian_smooth, compute_vertex_normals

def _project_to_2d(points: np.ndarray, size: int = 128) -> np.ndarray:
    """Project 3D points to a 2D binary mask."""
    # Center and scale
    pts = points - (points.min(0) + points.max(0)) / 2
    scale = size / max((points.max(0) - points.min(0)).max(), 1e-6)
    x = (pts[:, 0] * scale + size / 2).astype(int)
    y = (-pts[:, 2] * scale + size / 2).astype(int) # Top-down view
    
    mask = np.zeros((size, size), dtype=bool)
    valid = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    mask[y[valid], x[valid]] = True
    return mask

def _mesh_to_2d(vertices: np.ndarray, faces: np.ndarray, size: int = 128) -> np.ndarray:
    """Project mesh vertices to a 2D silhouette mask."""
    mask = np.zeros((size, size), dtype=bool)
    pts = vertices - (vertices.min(0) + vertices.max(0)) / 2
    scale = size / max((vertices.max(0) - vertices.min(0)).max(), 1e-6)
    
    # Just fill the bounding boxes of the triangles (fast approximation)
    for f in faces[::10]: # Skip every 10th face for speed
        v = pts[f]
        x = (v[:, 0] * scale + size / 2).astype(int)
        y = (-v[:, 2] * scale + size / 2).astype(int)
        
        min_x, max_x = max(0, x.min()), min(size-1, x.max())
        min_y, max_y = max(0, y.min()), min(size-1, y.max())
        if min_x <= max_x and min_y <= max_y:
            mask[min_y:max_y+1, min_x:max_x+1] = True
    return mask

def auto_tune(ply_path: str, max_iterations: int = 6) -> dict:
    """Find the best settings to match the PLY's silhouette."""
    print("Loading PLY...")
    positions, colors = read_ply(ply_path)
    
    # 1. Generate the Ground Truth (Target Mask)
    target_mask = _project_to_2d(positions, size=128)
    
    # 2. Start with baseline parameters
    best_params = {
        "voxel_resolution": 128,
        "smooth_sigma": 1.0,
        "level_fraction": 0.15,
        "mesh_smoothing": 10,
        "mode": "vertex"
    }
    
    best_score = -1.0
    
    print("Starting Auto-Tune optimization...")
    for i in range(max_iterations):
        # Generate mesh in memory (skip disk save for speed)
        glb, verts, faces, _ = convert(ply_path, None, **best_params)
        
        # 3. Score the result (Intersection over Union)
        mesh_mask = _mesh_to_2d(verts, faces, size=128)
        intersection = np.logical_and(target_mask, mesh_mask).sum()
        union = np.logical_or(target_mask, mesh_mask).sum()
        iou = intersection / max(union, 1)
        
        print(f"Iter {i+1}: IoU = {iou:.3f} (Res: {best_params['voxel_resolution']}, Level: {best_params['level_fraction']})")
        
        if iou > best_score:
            best_score = iou
            
        # 4. The "AI" Logic: If IoU is low, figure out why
        if iou < 0.95:
            # If mesh is smaller than target, decrease level (expand mesh)
            if mesh_mask.sum() < target_mask.sum() * 0.9:
                best_params["level_fraction"] = max(0.02, best_params["level_fraction"] - 0.03)
            # If mesh is too big or blocky, increase smoothing
            else:
                best_params["mesh_smoothing"] += 5
                best_params["voxel_resolution"] = min(256, best_params["voxel_resolution"] + 32)
        else:
            break
            
    print(f"\nOptimal Settings Found: {best_params}")
    print(f"Final Match Score (IoU): {best_score:.1%}")
    return best_params