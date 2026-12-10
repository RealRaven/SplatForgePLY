"""End-to-end PLY to GLB conversion pipeline."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from splatforgeply.config import ConversionOptions
from splatforgeply.core.color_transfer import (
    smooth_mesh_colors,
    transfer_gaussian_colors,
)
from splatforgeply.core.smoother import blur_density
from splatforgeply.core.transform import rotate_gaussians, validate_gaussians
from splatforgeply.core.voxelizer import voxelize, voxelize_gaussians
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.gltf.writer import write_glb
from splatforgeply.formats.png.encoder import encode_png
from splatforgeply.formats.ply.reader import read_gaussians
from splatforgeply.formats.ply.properties import linear_to_srgb, srgb_to_linear
from splatforgeply.meshing.mesh_utils import (
    compute_vertex_normals,
    remove_degenerate_faces,
    remove_outlier_triangles,
    remove_small_islands,
    taubin_smooth,
)
from splatforgeply.meshing.surface_nets_mesher import surface_nets
from splatforgeply.uvwrapping.naive_packer import unwrap
from splatforgeply.uvwrapping.rasterizer import rasterize


def convert(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike | None = None,
    **options_overrides: Any,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a PLY to GLB.

    Vertex-color mode remains the default and never enters the texture-baking
    branch.
    """
    input_path = Path(input_path)
    options = ConversionOptions(**options_overrides)

    if not input_path.exists():
        raise PipelineError(f"Input file not found: {input_path}")
    if options.mode not in ("vertex", "bake"):
        raise PipelineError(f"Unknown mode: {options.mode!r}")

    gaussians = validate_gaussians(read_gaussians(str(input_path)))
    gaussians = rotate_gaussians(
        gaussians,
        options.rotation_x,
        options.rotation_y,
        options.rotation_z,
    )

    if gaussians.has_gaussian_attributes:
        density, origin, spacing = voxelize_gaussians(
            gaussians,
            resolution=options.voxel_resolution,
            support_sigma=options.support_sigma,
        )
    else:
        # Ordinary position/color PLYs do not carry covariance information.
        # Retain the point-count voxelizer as a compatibility path.
        density, origin, spacing = voxelize(
            gaussians.positions,
            resolution=options.voxel_resolution,
        )

    # Gaussian reconstruction is already naturally smooth. The GUI exposes
    # this as optional minor volume smoothing; the default is zero.
    if options.smooth_sigma > 0.0:
        density = blur_density(density, sigma=options.smooth_sigma).astype(np.float32)

    if gaussians.has_gaussian_attributes or options.level_fraction is None:
        level = float(np.clip(options.opacity_threshold, 0.0, 1.0))
    else:
        maximum_density = float(np.max(density))
        if maximum_density <= 0.0:
            raise PipelineError(
                "Density field is empty — adjust resolution or threshold"
            )
        level = maximum_density * float(options.level_fraction)

    vertices, faces = surface_nets(
        density,
        level=level,
        spacing=spacing,
        origin=origin,
        interpolate=True,
    )

    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Surface extraction produced an empty mesh")

    vertices, faces = remove_small_islands(
        vertices,
        faces,
        min_face_ratio=options.min_face_ratio,
    )
    vertices, faces = remove_outlier_triangles(vertices, faces)
    vertices, faces = remove_degenerate_faces(vertices, faces)

    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Mesh became empty after cleanup")

    # Mild shape-preserving smoothing by default; zero disables smoothing.
    if options.mesh_smoothing > 0:
        vertices = taubin_smooth(
            vertices,
            faces,
            iterations=options.mesh_smoothing,
        )

    # Normals are needed by both export modes because color transfer happens
    # before the vertex-color or texture-bake branch. Supplying them here keeps
    # colors on the correct side of thin/nearby surfaces for both outputs.
    normals = compute_vertex_normals(vertices, faces)

    if gaussians.has_gaussian_attributes:
        # Use the same Gaussian support radius as geometry reconstruction so
        # the mesh surface remains fully covered by source color samples.
        # Surface-normal attenuation is used only for clearly anisotropic
        # splats, avoiding large uncolored areas on curved regions.
        vertex_colors = transfer_gaussian_colors(
            vertices,
            gaussians,
            mesh_normals=normals,
            support_sigma=options.support_sigma,
        )
        # Smooth high-frequency per-splat color variation on the mesh surface.
        # This shared stage runs before the export branch, so vertex colors and
        # baked textures receive identical color samples. It leaves geometry
        # and the user's mesh/voxel settings unchanged.
        vertex_colors = smooth_mesh_colors(
            vertices,
            faces,
            vertex_colors,
            normals,
            iterations=2,
            strength=0.45,
            color_sigma=0.5,
        )
    else:
        from splatforgeply.core.color_transfer import transfer_colors

        vertex_colors = transfer_colors(
            vertices,
            gaussians.positions,
            gaussians.colors,
            mesh_normals=normals,
        )

    if options.bake_lighting:
        light_direction = np.array([0.5, -0.5, 0.7], dtype=np.float64)
        light_direction /= np.linalg.norm(light_direction)
        intensity = np.clip(normals @ light_direction, 0.0, 1.0)
        lighting = 0.3 + 0.7 * intensity
        # Apply lighting in linear light, then return to source sRGB so the
        # texture branch can still write standards-compliant sRGB PNG texels.
        linear_colors = srgb_to_linear(vertex_colors)
        vertex_colors = linear_to_srgb(
            np.clip(linear_colors * lighting[:, None], 0.0, 1.0)
        )

    buffer = io.BytesIO()

    if options.mode == "vertex":
        # 3DGS SH DC colors and ordinary PLY RGB values are display-encoded.
        # glTF COLOR_0 is a linear multiplier, unlike baseColorTexture PNGs.
        gltf_vertex_colors = srgb_to_linear(vertex_colors)
        write_glb(
            buffer,
            vertices,
            faces,
            normals=normals,
            vertex_colors=gltf_vertex_colors,
        )
    else:
        # Build connected, locally planar UV charts with the NumPy-only unwrapper.
        # UV seams duplicate only vertices that belong to more than one chart.
        chart_padding = min(32, max(1, options.texture_size // 256))
        vertex_mapping, texture_faces, uvs = unwrap(
            vertices,
            faces,
            texture_size=options.texture_size,
            padding=chart_padding,
            max_normal_angle=(15.0 if options.texture_size >= 1024 else 30.0),
        )
        textured_vertices = vertices[vertex_mapping]
        textured_colors = vertex_colors[vertex_mapping]
        textured_normals = normals[vertex_mapping]

        atlas = rasterize(
            uvs,
            texture_faces,
            textured_colors,
            options.texture_size,
            padding=min(4, max(0, chart_padding - 1)),
        )
        png_bytes = encode_png(atlas)

        write_glb(
            buffer,
            textured_vertices,
            texture_faces,
            normals=textured_normals,
            uvs=uvs,
            texture_png=png_bytes,
        )

    glb_bytes = buffer.getvalue()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(glb_bytes)

    return glb_bytes, vertices, faces, vertex_colors