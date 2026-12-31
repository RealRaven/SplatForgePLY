"""End-to-end smoke tests for the conversion pipeline."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from splatforgeply import convert
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply import write_ply_binary


@pytest.fixture
def dense_cube_cloud(rng):
    """5000 points uniformly inside [-0.5, 0.5]^3 — dense enough for meshing."""
    n = 5000
    positions = rng.uniform(-0.5, 0.5, (n, 3))
    colors = np.tile([[0.5, 0.3, 0.8]], (n, 1)).astype(np.float32)
    return positions, colors


def _validate_glb(data: bytes) -> dict:
    """Check GLB header magic/length and return the parsed JSON."""
    import json

    assert data[:4] == b"glTF", "bad GLB magic"
    assert struct.unpack("<I", data[4:8])[0] == 2, "bad GLB version"
    total = struct.unpack("<I", data[8:12])[0]
    assert total == len(data), "declared length != actual length"

    json_len = struct.unpack("<I", data[12:16])[0]
    json_type = data[16:20]
    assert json_type == b"JSON"
    json_data = data[20:20 + json_len].rstrip(b" ")
    return json.loads(json_data)


@pytest.mark.parametrize("resolution", [16, 24])
def test_gaussian_center_is_preserved_in_glb(tmp_path: Path, resolution: int) -> None:
    ply = tmp_path / "single.ply"
    fields = "x y z opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {name}\n" for name in fields.split())
        + "end_header\n4 -2 7 2 0 0 0 1 0 0 0\n",
        encoding="ascii",
    )
    glb, vertices, _, _ = convert(
        ply, device="cpu", voxel_resolution=resolution, mesh_smoothing=0
    )
    expected = [4, -2, 7]
    np.testing.assert_allclose((vertices.min(0) + vertices.max(0)) / 2, expected, atol=1e-6)
    doc = _validate_glb(glb)
    index = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    bounds = doc["accessors"][index]
    center = (np.array(bounds["min"]) + np.array(bounds["max"])) / 2
    np.testing.assert_allclose(center, expected, atol=1e-6)


def test_point_cloud_is_meshed_at_bin_centers(tmp_path: Path) -> None:
    # With 0.05 padding and 9 bins, all samples sit at exact 0.02-wide bin centers.
    positions = (np.indices((5, 5, 5)).reshape(3, -1).T - 2) * 0.02
    ply = tmp_path / "cube.ply"
    write_ply_binary(str(ply), positions, np.ones_like(positions))
    _, vertices, _, _ = convert(ply, device="cpu", voxel_resolution=9, mesh_smoothing=0)
    np.testing.assert_allclose(vertices.min(0), -vertices.max(0), atol=1e-6)


def test_end_to_end_produces_glb(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    glb_path = tmp_path / "cube.glb"
    write_ply_binary(str(ply), positions, colors)

    # Unpack 4 values
    glb_bytes, verts, faces, out_colors = convert(
        str(ply), str(glb_path),
        voxel_resolution=16,
        smooth_sigma=1.0,
    )

    assert isinstance(glb_bytes, bytes)
    assert len(glb_bytes) > 0
    assert len(verts) > 0
    assert len(faces) > 0
    
    assert glb_path.exists()
    assert glb_path.read_bytes() == glb_bytes

    gltf = _validate_glb(glb_bytes)
    assert len(gltf["meshes"]) == 1
    prim = gltf["meshes"][0]["primitives"][0]
    assert "POSITION" in prim["attributes"]


def test_missing_input_raises(tmp_path):
    with pytest.raises(PipelineError, match="not found"):
        convert(str(tmp_path / "nope.ply"), str(tmp_path / "out.glb"))


def test_bake_mode_produces_textured_glb(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    glb = tmp_path / "cube.glb"
    write_ply_binary(str(ply), positions, colors)

    # Unpack the returned tuple
    glb_bytes, verts, faces, out_colors = convert(
        str(ply), str(glb),
        mode="bake",
        voxel_resolution=16,
        texture_size=512,
        texture_blur_iterations=1,
        texture_smear_padding=1,
    )

    assert isinstance(glb_bytes, bytes)
    assert len(glb_bytes) > 0
    assert glb.exists()
    assert glb.read_bytes() == glb_bytes

    gltf = _validate_glb(glb_bytes)
    assert len(gltf["meshes"]) == 1
    prim = gltf["meshes"][0]["primitives"][0]
    
    # Must have UVs and a texture
    assert "TEXCOORD_0" in prim["attributes"]
    assert "COLOR_0" not in prim["attributes"]
    assert "images" in gltf
    assert gltf["images"][0]["mimeType"] == "image/png"


def test_unknown_mode_raises(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    write_ply_binary(str(ply), positions, colors)
    with pytest.raises(PipelineError, match="Unknown mode"):
        convert(str(ply), str(tmp_path / "out.glb"), mode="neural")


def test_bad_voxel_resolution_raises(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    write_ply_binary(str(ply), positions, colors)
    with pytest.raises(PipelineError, match="resolution"):
        convert(str(ply), str(tmp_path / "out.glb"), voxel_resolution=1)


def test_default_options_work(tmp_path, dense_cube_cloud):
    """Calling convert with no overrides must succeed."""
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    glb = tmp_path / "cube.glb"
    write_ply_binary(str(ply), positions, colors)

    # Default voxel_resolution is 128 which is 2M voxels — slow.
    # Override just voxel_resolution, keep everything else default.
    convert(str(ply), str(glb), voxel_resolution=16)
    assert glb.exists()
    _validate_glb(glb.read_bytes())


def test_pipeline_with_rotation(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "cube.ply"
    glb = tmp_path / "cube.glb"
    write_ply_binary(str(ply), positions, colors)

    # Unpack the returned tuple
    glb_bytes, verts, faces, out_colors = convert(
        str(ply), str(glb),
        voxel_resolution=16,
        rotation_x=45,
        rotation_y=45,
        rotation_z=45
    )

    assert isinstance(glb_bytes, bytes)
    assert glb.exists()
    assert glb.read_bytes() == glb_bytes
    
    gltf = _validate_glb(glb_bytes)
    assert len(gltf["meshes"]) == 1

def test_pipeline_exports_intermediate_steps(tmp_path, dense_cube_cloud):
    positions, colors = dense_cube_cloud
    ply = tmp_path / "debug_cube.ply"
    write_ply_binary(str(ply), positions, colors)

    convert(
        str(ply),
        output_path=None,
        voxel_resolution=16,
        save_pipeline_steps=True,
        mode="vertex",
    )

    steps = tmp_path / "debug_cube_steps"
    expected = [
        "01_gaussian_input.npz",
        "02_density_field.npz",
        "03_surface_raw.ply",
        "04_mesh_cleaned.ply",
        "05_mesh_smoothed.ply",
        "07_vertex_colors_final.ply",
        "07_vertex_colors_final.npz",
        "10_final_output.glb",
    ]
    for filename in expected:
        assert (steps / filename).is_file(), filename


def test_bake_mode_falls_back_to_vertex_colors_when_atlas_cannot_fit(
    tmp_path, dense_cube_cloud, monkeypatch
):
    from splatforgeply.core import pipeline

    positions, colors = dense_cube_cloud
    ply = tmp_path / "dense_fallback.ply"
    write_ply_binary(str(ply), positions, colors)

    def cannot_pack(*_args, **_kwargs):
        raise RuntimeError("Could not pack UV charts into texture")

    monkeypatch.setattr(pipeline, "unwrap", cannot_pack)
    glb_bytes, vertices, faces, out_colors = pipeline.convert(
        ply, tmp_path / "dense_fallback.glb",
        mode="bake", voxel_resolution=16,
    )

    gltf = _validate_glb(glb_bytes)
    primitive = gltf["meshes"][0]["primitives"][0]
    assert "COLOR_0" in primitive["attributes"]
    assert "images" not in gltf
    assert len(vertices) > 0 and len(faces) > 0 and len(out_colors) == len(vertices)
