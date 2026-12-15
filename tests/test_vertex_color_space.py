from __future__ import annotations

import json
import struct

import numpy as np

from splatforgeply import convert
from splatforgeply.formats.ply import write_ply_binary
from splatforgeply.formats.ply.properties import srgb_to_linear


def _read_glb_json_and_bin(glb: bytes) -> tuple[dict, bytes]:
    assert glb[:4] == b"glTF"
    json_length = struct.unpack_from("<I", glb, 12)[0]
    assert glb[16:20] == b"JSON"
    gltf = json.loads(glb[20 : 20 + json_length].rstrip(b" "))
    bin_header = 20 + json_length
    bin_length = struct.unpack_from("<I", glb, bin_header)[0]
    assert glb[bin_header + 4 : bin_header + 8] == b"BIN\x00"
    return gltf, glb[bin_header + 8 : bin_header + 8 + bin_length]


def test_vertex_color_glb_writes_linear_color_values(tmp_path):
    rng = np.random.default_rng(42)
    positions = rng.uniform(-0.5, 0.5, (5000, 3)).astype(np.float32)
    source_srgb = np.tile(
        np.array([[0.5, 0.3, 0.8]], dtype=np.float32), (len(positions), 1)
    )
    ply = tmp_path / "color_cube.ply"
    write_ply_binary(str(ply), positions, source_srgb)

    glb, _, _, returned_colors = convert(
        str(ply),
        mode="vertex",
        voxel_resolution=16,
        smooth_sigma=1.0,
        mesh_smoothing=0,
    )

    gltf, binary = _read_glb_json_and_bin(glb)
    primitive = gltf["meshes"][0]["primitives"][0]
    color_accessor_index = primitive["attributes"]["COLOR_0"]
    accessor = gltf["accessors"][color_accessor_index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    colors = np.frombuffer(
        binary[start : start + accessor["count"] * 16], dtype="<f4"
    ).reshape(-1, 4)

    expected_linear = srgb_to_linear(returned_colors)
    np.testing.assert_allclose(
        colors[:, :3], expected_linear, atol=2.0 / 255.0
    )
    np.testing.assert_allclose(colors[:, 3], 1.0, atol=1e-6)
