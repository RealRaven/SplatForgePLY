"""End-to-end PLY → GLB conversion pipeline."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from splatforgeply.config import ConversionOptions
from splatforgeply.core.color_transfer import transfer_colors
from splatforgeply.core.smoother import blur_density
from splatforgeply.core.transform import rotate_points, remove_isolated_points
from splatforgeply.core.voxelizer import voxelize
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.gltf.writer import write_glb
from splatforgeply.formats.png.encoder import encode_png
from splatforgeply.formats.ply.reader import read_ply
from splatforgeply.meshing.surface_nets_mesher import surface_nets
from splatforgeply.meshing.mesh_utils import (
    compute_vertex_normals, 
    remove_small_islands, 
    remove_outlier_triangles,
    laplacian_smooth
)
from splatforgeply.uvwrapping.naive_packer import unwrap
from splatforgeply.uvwrapping.rasterizer import rasterize


def convert(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike | None = None,
    **options_overrides: Any,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a PLY to GLB. Returns (glb_bytes, vertices, faces, colors)."""
    input_path = Path(input_path)
    options = ConversionOptions(**options_overrides)

    if not input_path.exists():
        raise PipelineError(f"Input file not found: {input_path}")
    if options.mode not in ("vertex", "bake"):
        raise PipelineError(f"Unknown mode: {options.mode!r}")

    # 1. Read & Rotate
    positions, colors = read_ply(str(input_path))
    if len(positions) == 0:
        raise PipelineError(f"Input PLY has no vertex data: {input_path}")

    positions, colors = remove_isolated_points(positions, colors)
    
    positions = rotate_points(positions, options.rotation_x, options.rotation_y, options.rotation_z)

    # 2. Voxelize & Smooth
    density, origin, spacing = voxelize(positions, resolution=options.voxel_resolution)
    density = blur_density(density, sigma=options.smooth_sigma)

    # 3. Mesh
    max_density = float(density.max())
    if max_density <= 0:
        raise PipelineError("Density field is empty — adjust resolution or smoothing")
    
    level = max_density * options.level_fraction
    vertices, faces = surface_nets(density, level=level, spacing=spacing, origin=origin)
    
    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Surface nets produced an empty mesh")

    # Remove floaters and smooth the mesh
    vertices, faces = remove_small_islands(vertices, faces)
    vertices, faces = remove_outlier_triangles(vertices, faces)
    vertices = laplacian_smooth(vertices, faces, iterations=options.mesh_smoothing)
    
    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Mesh became empty after cleanup")

    # 4. Color Transfer
    vertex_colors = transfer_colors(vertices, positions, colors)
    normals = compute_vertex_normals(vertices, faces)

    # Optional fake lighting bake
    if options.bake_lighting:
        light_dir = np.array([0.5, -0.5, 0.7])
        light_dir = light_dir / np.linalg.norm(light_dir)
        intensity = np.dot(normals, light_dir)
        intensity = np.clip(intensity, 0.0, 1.0)
        lighting = 0.3 + 0.7 * intensity
        vertex_colors = vertex_colors * lighting[:, None]
        vertex_colors = np.clip(vertex_colors, 0.0, 1.0)

    # 5. Export to Memory (BytesIO)
    buffer = io.BytesIO()
    
    if options.mode == "vertex":
        write_glb(
            buffer, vertices, faces, 
            normals=normals, 
            vertex_colors=vertex_colors
        )
    else:
        unwelded_verts = vertices[faces.reshape(-1)]
        unwelded_colors = vertex_colors[faces.reshape(-1)]
        unwelded_normals = normals[faces.reshape(-1)] 
        
        uvs, new_faces = unwrap(faces)
        atlas = rasterize(uvs, new_faces, unwelded_colors, options.texture_size)
        png_bytes = encode_png(atlas)
        
        write_glb(
            buffer, unwelded_verts, new_faces, 
            normals=unwelded_normals, 
            uvs=uvs, 
            texture_png=png_bytes
        )
    
    glb_bytes = buffer.getvalue()

    # 6. Optional Disk Save
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(glb_bytes)

    return glb_bytes, vertices, faces, vertex_colors