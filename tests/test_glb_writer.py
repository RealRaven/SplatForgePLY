"""Unit tests for the from-scratch glTF binary writer.

Validates the GLB container and JSON structure using only the standard
library, then re-extracts typed arrays from the binary buffer and compares
them to the inputs.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from splatforgeply.exceptions import GLTFError
from splatforgeply.formats.gltf import write_glb
from splatforgeply.formats.png import encode_png


# ---------------------------------------------------------------------------
# Helper parsers (stdlib only)
# ---------------------------------------------------------------------------


def _parse_glb(data: bytes):
    assert data[:4] == b"glTF", "bad GLB magic"
    version = struct.unpack("<I", data[4:8])[0]
    total = struct.unpack("<I", data[8:12])[0]
    assert total == len(data), "declared length != actual length"

    chunks: dict[bytes, bytes] = {}
    offset = 12
    while offset < len(data):
        length = struct.unpack("<I", data[offset:offset + 4])[0]
        ctype = data[offset + 4:offset + 8]
        chunks[ctype] = data[offset + 8:offset + 8 + length]
        offset += 8 + length
    assert offset == len(data)

    gltf = json.loads(chunks[b"JSON"].rstrip(b" ").decode("utf-8"))
    return version, gltf, chunks.get(b"BIN\x00")


def _read_attribute(gltf: dict, bin_data: bytes, name: str) -> np.ndarray:
    attr_idx = gltf["meshes"][0]["primitives"][0]["attributes"][name]
    acc = gltf["accessors"][attr_idx]
    view = gltf["bufferViews"][acc["bufferView"]]

    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dtype = np.float32 if acc["componentType"] == 5126 else np.uint32
    itemsize = np.dtype(dtype).itemsize

    start = view["byteOffset"]
    end = start + acc["count"] * comps * itemsize
    arr = np.frombuffer(bin_data[start:end], dtype=dtype)
    return arr.reshape(acc["count"], comps)


# ---------------------------------------------------------------------------
# Vertex-colored GLB
# ---------------------------------------------------------------------------


def test_vertex_color_glb_structure(tmp_path):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

    path = tmp_path / "tri.glb"
    write_glb(str(path), positions, faces, vertex_colors=colors)

    version, gltf, bin_data = _parse_glb(path.read_bytes())
    assert version == 2
    assert gltf["asset"]["version"] == "2.0"

    prim = gltf["meshes"][0]["primitives"][0]
    assert "POSITION" in prim["attributes"]
    assert "COLOR_0" in prim["attributes"]
    assert "TEXCOORD_0" not in prim["attributes"]


def test_vertex_color_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    positions = rng.uniform(-1, 1, (20, 3)).astype(np.float32)
    faces = rng.integers(0, 20, (5, 3)).astype(np.uint32)
    colors = rng.uniform(0, 1, (20, 3)).astype(np.float32)

    path = tmp_path / "rt.glb"
    write_glb(str(path), positions, faces, vertex_colors=colors)
    _, gltf, bin_data = _parse_glb(path.read_bytes())

    np.testing.assert_array_equal(_read_attribute(gltf, bin_data, "POSITION"), positions)
    stored_colors = _read_attribute(gltf, bin_data, "COLOR_0")
    np.testing.assert_allclose(stored_colors[:, :3], colors, atol=1e-6)
    assert np.allclose(stored_colors[:, 3], 1.0)   # alpha filled in


def test_vertex_color_position_min_max(tmp_path):
    positions = np.array([[-2, -1, 0], [3, 4, 5]], dtype=np.float32)
    faces = np.array([[0, 1, 0]], dtype=np.uint32)
    colors = np.ones((2, 3), dtype=np.float32)

    path = tmp_path / "bounds.glb"
    write_glb(str(path), positions, faces, vertex_colors=colors)
    _, gltf, _ = _parse_glb(path.read_bytes())

    acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert acc["min"] == [-2.0, -1.0, 0.0]
    assert acc["max"] == [3.0, 4.0, 5.0]


# ---------------------------------------------------------------------------
# Textured GLB
# ---------------------------------------------------------------------------


def test_textured_glb_structure(tmp_path):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)

    tex_img = np.zeros((4, 4, 4), dtype=np.uint8)
    tex_img[..., 0] = 255
    tex_img[..., 3] = 255
    png = encode_png(tex_img)

    path = tmp_path / "tex.glb"
    write_glb(str(path), positions, faces, uvs=uvs, texture_png=png)
    _, gltf, _ = _parse_glb(path.read_bytes())

    prim = gltf["meshes"][0]["primitives"][0]
    assert "TEXCOORD_0" in prim["attributes"]
    assert "COLOR_0" not in prim["attributes"]
    assert gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert gltf["images"][0]["mimeType"] == "image/png"
    # UV atlases contain many independent islands. Avoid mipmap downsampling
    # that can blend colors from neighboring islands into the visible surface.
    sampler = gltf["samplers"][0]
    assert sampler["minFilter"] == 9729  # LINEAR, no mipmaps
    assert sampler["wrapS"] == 33071  # CLAMP_TO_EDGE
    assert sampler["wrapT"] == 33071  # CLAMP_TO_EDGE


def test_textured_uv_v_flip(tmp_path):
    """UVs are stored with V flipped from bottom-left to top-left."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    uvs = np.array([[0.1, 0.2], [0.9, 0.2], [0.1, 0.8]], dtype=np.float32)

    tex_img = np.zeros((2, 2, 4), dtype=np.uint8)
    tex_img[..., 3] = 255
    png = encode_png(tex_img)

    path = tmp_path / "flip.glb"
    write_glb(str(path), positions, faces, uvs=uvs, texture_png=png)
    _, gltf, bin_data = _parse_glb(path.read_bytes())

    stored = _read_attribute(gltf, bin_data, "TEXCOORD_0")
    np.testing.assert_allclose(stored[:, 0], uvs[:, 0], atol=1e-6)   # U unchanged
    np.testing.assert_allclose(stored[:, 1], 1.0 - uvs[:, 1], atol=1e-6)


def test_texture_bytes_embedded_verbatim(tmp_path):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    uvs = np.zeros((3, 2), dtype=np.float32)

    sentinel = b"fake png payload - this must round-trip byte-for-byte"
    path = tmp_path / "embed.glb"
    write_glb(str(path), positions, faces, uvs=uvs, texture_png=sentinel)
    _, gltf, bin_data = _parse_glb(path.read_bytes())

    tex_view = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    start = tex_view["byteOffset"]
    end = start + tex_view["byteLength"]
    assert bin_data[start:end] == sentinel


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


def test_bad_positions_shape(tmp_path):
    with pytest.raises(GLTFError, match="positions"):
        write_glb(
            str(tmp_path / "x.glb"),
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((1, 3), dtype=np.uint32),
        )


def test_face_index_out_of_range(tmp_path):
    with pytest.raises(GLTFError, match="face index"):
        write_glb(
            str(tmp_path / "x.glb"),
            np.zeros((3, 3), dtype=np.float32),
            np.array([[0, 1, 5]], dtype=np.uint32),
        )


def test_texture_without_uvs(tmp_path):
    with pytest.raises(GLTFError, match="uvs"):
        write_glb(
            str(tmp_path / "x.glb"),
            np.zeros((3, 3), dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            texture_png=b"fake",
        )


def test_bad_uv_count(tmp_path):
    with pytest.raises(GLTFError, match="uvs"):
        write_glb(
            str(tmp_path / "x.glb"),
            np.zeros((3, 3), dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            uvs=np.zeros((2, 2), dtype=np.float32),
            texture_png=b"fake",
        )


def test_bad_vertex_color_shape(tmp_path):
    with pytest.raises(GLTFError, match="vertex_colors"):
        write_glb(
            str(tmp_path / "x.glb"),
            np.zeros((3, 3), dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            vertex_colors=np.zeros((3, 5), dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_mesh(tmp_path):
    path = tmp_path / "empty.glb"
    write_glb(
        str(path),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.uint32),
        vertex_colors=np.zeros((0, 3), dtype=np.float32),
    )
    _, gltf, _ = _parse_glb(path.read_bytes())
    assert gltf["accessors"][0]["count"] == 0


def test_texture_wins_over_vertex_colors(tmp_path):
    """When both are given, the texture mode is used and colors are dropped."""
    positions = np.zeros((3, 3), dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    uvs = np.zeros((3, 2), dtype=np.float32)
    colors = np.ones((3, 3), dtype=np.float32)

    path = tmp_path / "prefer.glb"
    write_glb(
        str(path), positions, faces,
        uvs=uvs, vertex_colors=colors, texture_png=b"fake",
    )
    _, gltf, _ = _parse_glb(path.read_bytes())

    prim = gltf["meshes"][0]["primitives"][0]
    assert "TEXCOORD_0" in prim["attributes"]
    assert "COLOR_0" not in prim["attributes"]