"""End-to-end PLY → GLB conversion pipeline.

Orchestrates the five stages: read → voxelize → smooth → mesh → color →
export. Every stage is a self-contained module; this file just wires
them together in the right order with sensible defaults.
"""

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
from splatforgeply.formats.ply.reader import read_ply
from splatforgeply.meshing.surface_nets_mesher import surface_nets


def convert(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike,
    **options_overrides,
) -> str:
    """Convert a Gaussian Splatting PLY file into a GLB mesh.

    Args:
        input_path: Path to the input ``.ply`` file.
        output_path: Path to write the output ``.glb`` file.
        **options_overrides: Any field of :class:`ConversionOptions`
            (``mode``, ``voxel_resolution``, ``smooth_sigma``, ...).

    Returns:
        The output path as a string.

    Raises:
        PipelineError: If any stage fails or an option is invalid.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    options = ConversionOptions(**options_overrides)

    if not input_path.exists():
        raise PipelineError(f"Input file not found: {input_path}")
    if options.mode not in ("vertex", "bake"):
        raise PipelineError(f"Unknown mode: {options.mode!r}")
    if options.mode == "bake":
        raise PipelineError(
            "Bake mode is not yet implemented "
            "(texture atlas baking lands in Week 4)"
        )
    if options.voxel_resolution < 3:
        raise PipelineError(
            f"voxel_resolution must be >= 3, got {options.voxel_resolution}"
        )

    # 1. Read the PLY
    positions, colors = read_ply(str(input_path))
    if len(positions) == 0:
        raise PipelineError(f"Input PLY has no vertex data: {input_path}")

    # 2. Voxelize
    density, origin, spacing = voxelize(
        positions, resolution=options.voxel_resolution
    )

    # 3. Smooth
    density = blur_density(density, sigma=options.smooth_sigma)

    # 4. Extract the surface
    max_density = float(density.max())
    if max_density <= 0:
        raise PipelineError(
            "Density field is empty after smoothing — "
            "increase voxel_resolution or lower smooth_sigma"
        )
    level = max_density * options.level_fraction
    vertices, faces = surface_nets(
        density, level=level, spacing=spacing, origin=origin
    )
    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError(
            "Surface nets produced an empty mesh — try a lower "
            "level_fraction or a smaller smooth_sigma"
        )

    # 5. Transfer colors from the nearest splat to each vertex
    vertex_colors = transfer_colors(vertices, positions, colors)

    # 6. Export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_glb(
        str(output_path),
        vertices,
        faces,
        vertex_colors=vertex_colors,
    )
    return str(output_path)