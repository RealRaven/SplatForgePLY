"""End-to-end PLY → GLB conversion pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from splatforgeply.config import ConversionOptions
from splatforgeply.core.color_transfer import transfer_colors
from splatforgeply.core.smoother import blur_density
from splatforgeply.core.voxelizer import voxelize
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.gltf.writer import write_glb
from splatforgeply.formats.png.encoder import encode_png
from splatforgeply.formats.ply.reader import read_ply
from splatforgeply.meshing.surface_nets_mesher import surface_nets
from splatforgeply.uvwrapping.naive_packer import unwrap
from splatforgeply.uvwrapping.rasterizer import rasterize
from splatforgeply.core.transform import rotate_points


def convert(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike,
    **options_overrides,
) -> str:
    """Convert a Gaussian Splatting PLY file into a GLB mesh."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    options = ConversionOptions(**options_overrides)

    if not input_path.exists():
        raise PipelineError(f"Input file not found: {input_path}")
    if options.mode not in ("vertex", "bake"):
        raise PipelineError(f"Unknown mode: {options.mode!r}")
    if options.voxel_resolution < 3:
        raise PipelineError(f"voxel_resolution must be >= 3, got {options.voxel_resolution}")

    # 1. Read the PLY
    positions, colors = read_ply(str(input_path))
    if len(positions) == 0:
        raise PipelineError(f"Input PLY has no vertex data: {input_path}")

    # Apply rotation immediately after reading
    positions = rotate_points(
        positions, 
        options.rotation_x, 
        options.rotation_y, 
        options.rotation_z
    )

    # 2. Voxelize
    density, origin, spacing = voxelize(positions, resolution=options.voxel_resolution)

    # 3. Smooth
    density = blur_density(density, sigma=options.smooth_sigma)

    # 4. Extract the surface
    max_density = float(density.max())
    if max_density <= 0:
        raise PipelineError("Density field is empty — increase resolution or lower sigma")
    
    level = max_density * options.level_fraction
    vertices, faces = surface_nets(density, level=level, spacing=spacing, origin=origin)
    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Surface nets produced an empty mesh — adjust level or sigma")

    # 5. Transfer colors from splats to vertices
    vertex_colors = transfer_colors(vertices, positions, colors)

    # 6. Export
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if options.mode == "vertex":
        write_glb(str(output_path), vertices, faces, vertex_colors=vertex_colors)
    else:
        # Bake mode:
        # Unweld vertices so each triangle gets independent UVs
        unwelded_verts = vertices[faces.reshape(-1)]
        unwelded_colors = vertex_colors[faces.reshape(-1)]
        
        # Generate UVs and new faces
        uvs, new_faces = unwrap(faces)
        
        # Rasterize colors to atlas
        atlas = rasterize(uvs, new_faces, unwelded_colors, options.texture_size)
        
        # Encode atlas as PNG
        png_bytes = encode_png(atlas)
        
        # Write GLB with embedded texture
        write_glb(
            str(output_path),
            unwelded_verts,
            new_faces,
            uvs=uvs,
            texture_png=png_bytes,
        )

    return str(output_path)