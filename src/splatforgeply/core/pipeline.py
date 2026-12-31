"""End-to-end PLY to GLB conversion pipeline."""

from __future__ import annotations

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



def _write_debug_mesh(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
) -> None:
    """Write a binary PLY mesh for inspection in Blender or other tools."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    count = len(vertices)
    if vertices.shape != (count, 3) or faces.ndim != 2 or faces.shape[1] != 3:
        raise PipelineError("Cannot export debug mesh with invalid vertex/face arrays")

    properties = ["property float x", "property float y", "property float z"]
    dtype_fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]

    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape == vertices.shape:
            for name in ("nx", "ny", "nz"):
                properties.append(f"property float {name}")
                dtype_fields.append((name, "<f4"))
        else:
            normals = None

    if colors is not None:
        colors = np.asarray(colors, dtype=np.float32)
        if colors.shape == vertices.shape:
            for name in ("red", "green", "blue"):
                properties.append(f"property uchar {name}")
                dtype_fields.append((name, "u1"))
        else:
            colors = None

    if uvs is not None:
        uvs = np.asarray(uvs, dtype=np.float32)
        if uvs.shape == (count, 2):
            properties.extend(("property float u", "property float v"))
            dtype_fields.extend((("u", "<f4"), ("v", "<f4")))
        else:
            uvs = None

    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        + "\n".join(properties)
        + f"\nelement face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    vertex_data = np.empty(count, dtype=np.dtype(dtype_fields))
    vertex_data["x"], vertex_data["y"], vertex_data["z"] = vertices.T
    if normals is not None:
        vertex_data["nx"], vertex_data["ny"], vertex_data["nz"] = normals.T
    if colors is not None:
        quantized = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        vertex_data["red"], vertex_data["green"], vertex_data["blue"] = quantized.T
    if uvs is not None:
        vertex_data["u"], vertex_data["v"] = uvs.T

    face_dtype = np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
    face_data = np.empty(len(faces), dtype=face_dtype)
    face_data["count"] = 3
    face_data["indices"] = faces.astype(np.int32)

    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertex_data.tobytes())
        stream.write(face_data.tobytes())


def _save_debug_arrays(directory: Path, filename: str, **arrays: np.ndarray) -> None:
    """Save named intermediate arrays without lossy conversion."""
    np.savez_compressed(directory / filename, **arrays)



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

    debug_dir = None
    if options.save_pipeline_steps:
        debug_dir = input_path.with_name(f"{input_path.stem}_steps")
        debug_dir.mkdir(parents=True, exist_ok=True)

    gaussians = validate_gaussians(read_gaussians(str(input_path)))
    gaussians = rotate_gaussians(
        gaussians,
        options.rotation_x,
        options.rotation_y,
        options.rotation_z,
    )
    if debug_dir is not None:
        _save_debug_arrays(
            debug_dir, "01_gaussian_input.npz",
            positions=gaussians.positions,
            colors=gaussians.colors,
        )

    if gaussians.has_gaussian_attributes:
        density, origin, spacing = voxelize_gaussians(
            gaussians,
            resolution=options.voxel_resolution,
            support_sigma=options.support_sigma,
            device=options.device,
        )
    else:
        density, origin, spacing = voxelize(
            gaussians.positions,
            resolution=options.voxel_resolution,
            device=options.device,
        )

    if options.smooth_sigma > 0.0:
        density = blur_density(density, sigma=options.smooth_sigma).astype(np.float32)

    if debug_dir is not None:
        _save_debug_arrays(
            debug_dir, "02_density_field.npz",
            density=density, origin=np.asarray(origin), spacing=np.asarray(spacing),
        )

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
        origin=origin + 0.5 * spacing,
        interpolate=True,
    )

    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Surface extraction produced an empty mesh")
    if debug_dir is not None:
        _write_debug_mesh(debug_dir / "03_surface_raw.ply", vertices, faces)

    vertices, faces = remove_small_islands(
        vertices,
        faces,
        min_face_ratio=options.min_face_ratio,
    )
    
    # Relaxed from default 0.1 to 0.5. Thin features like the horse's mane
    # generate long triangles that were being falsely deleted as "outliers".
    vertices, faces = remove_outlier_triangles(vertices, faces, max_edge_ratio=0.5)
    vertices, faces = remove_degenerate_faces(vertices, faces)

    if len(vertices) == 0 or len(faces) == 0:
        raise PipelineError("Mesh became empty after cleanup")
    if debug_dir is not None:
        _write_debug_mesh(debug_dir / "04_mesh_cleaned.ply", vertices, faces)

    if options.mesh_smoothing > 0:
        vertices = taubin_smooth(
            vertices,
            faces,
            iterations=options.mesh_smoothing,
        )

    if debug_dir is not None:
        _write_debug_mesh(debug_dir / "05_mesh_smoothed.ply", vertices, faces)

    # --- Fix Winding Order ---
    # Surface Nets can occasionally produce inverted winding in noisy/thin areas.
    # The signed volume of a closed mesh is positive if wound outward.
    # If it's negative, the entire mesh (or a large chunk) is inverted.
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    signed_volume = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
    
    if signed_volume < 0:
        # Flip the winding order so normals point outward
        faces = faces[:, [0, 2, 1]]

    # Recalculate normals after potential winding correction
    normals = compute_vertex_normals(vertices, faces)

    if gaussians.has_gaussian_attributes:
        vertex_colors = transfer_gaussian_colors(
            vertices,
            gaussians,
            mesh_normals=normals,
            support_sigma=options.support_sigma,
        )
        if debug_dir is not None:
            _write_debug_mesh(
                debug_dir / "06_colors_transferred_raw.ply",
                vertices, faces, colors=vertex_colors, normals=normals,
            )
        if options.color_smoothing_iterations > 0 and options.color_smoothing_strength > 0:
            vertex_colors = smooth_mesh_colors(
                vertices,
                faces,
                vertex_colors,
                normals,
                iterations=options.color_smoothing_iterations,
                strength=options.color_smoothing_strength,
                color_sigma=options.color_smoothing_sigma,
            )
    else:
        from splatforgeply.core.color_transfer import transfer_colors

        vertex_colors = transfer_colors(
            vertices,
            gaussians.positions,
            gaussians.colors,
            mesh_normals=normals,
        )

    if debug_dir is not None:
        _write_debug_mesh(
            debug_dir / "07_vertex_colors_final.ply",
            vertices, faces, colors=vertex_colors, normals=normals,
        )
        _save_debug_arrays(
            debug_dir, "07_vertex_colors_final.npz",
            colors=vertex_colors, normals=normals,
        )

    if options.bake_lighting:
        light_direction = np.array([0.5, -0.5, 0.7], dtype=np.float64)
        light_direction /= np.linalg.norm(light_direction)
        intensity = np.clip(normals @ light_direction, 0.0, 1.0)
        lighting = 0.3 + 0.7 * intensity
        linear_colors = srgb_to_linear(vertex_colors)
        vertex_colors = linear_to_srgb(
            np.clip(linear_colors * lighting[:, None], 0.0, 1.0)
        )

    if options.mode == "vertex":
        gltf_vertex_colors = srgb_to_linear(vertex_colors)
        glb_bytes = write_glb(
            None,
            vertices,
            faces,
            normals=normals,
            vertex_colors=gltf_vertex_colors,
        )
    else:
        # Reserve one isolation texel plus enough room for the rasterizer's
        # edge-color smear. The optional user padding is included in the UV
        # packer margin, so neighboring charts never get an overlapping bake.
        base_chart_padding = min(5, max(1, options.texture_size // 512 + 1))
        extra_smear = max(0, int(options.texture_smear_padding))
        chart_padding = base_chart_padding + extra_smear
        try:
            vertex_mapping, texture_faces, uvs = unwrap(
                vertices,
                faces,
                texture_size=options.texture_size,
                padding=chart_padding,
                max_normal_angle=(15.0 if options.texture_size >= 1024 else 30.0),
            )
        except RuntimeError as exc:
            # Some extremely fragmented/non-manifold meshes cannot fit a safe
            # UV atlas at the requested size. Do not fail an otherwise valid
            # PLY conversion: preserve the complete mesh and its per-vertex
            # colors in GLB instead of dropping the model or crashing the UI.
            if "Could not pack" not in str(exc):
                raise
            if debug_dir is not None:
                (debug_dir / "08_texture_fallback.txt").write_text(
                    "Texture atlas did not fit; exported GLB with vertex colors instead.\n"
                    + str(exc) + "\n",
                    encoding="utf-8",
                )
            glb_bytes = write_glb(
                None,
                vertices,
                faces,
                normals=normals,
                vertex_colors=srgb_to_linear(vertex_colors),
            )
        else:
            textured_vertices = vertices[vertex_mapping]
            textured_colors = vertex_colors[vertex_mapping]
            textured_normals = normals[vertex_mapping]
            if debug_dir is not None:
                _write_debug_mesh(
                    debug_dir / "08_uv_unwrapped_mesh.ply",
                    textured_vertices, texture_faces,
                    colors=textured_colors, normals=textured_normals, uvs=uvs,
                )
                _save_debug_arrays(
                    debug_dir, "08_uv_data.npz",
                    vertex_mapping=vertex_mapping, faces=texture_faces, uvs=uvs,
                )

            atlas = rasterize(
                uvs,
                texture_faces,
                textured_colors,
                options.texture_size,
                padding=max(0, chart_padding - 1),
                blur_iterations=max(0, int(options.texture_blur_iterations)),
            )
            png_bytes = encode_png(atlas)
            if debug_dir is not None:
                (debug_dir / "09_texture_atlas.png").write_bytes(png_bytes)
                _save_debug_arrays(debug_dir, "09_texture_atlas.npz", rgba=atlas)

            glb_bytes = write_glb(
                None,
                textured_vertices,
                texture_faces,
                normals=textured_normals,
                uvs=uvs,
                texture_png=png_bytes,
            )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(glb_bytes)

    if debug_dir is not None:
        (debug_dir / "10_final_output.glb").write_bytes(glb_bytes)

    return glb_bytes, vertices, faces, vertex_colors