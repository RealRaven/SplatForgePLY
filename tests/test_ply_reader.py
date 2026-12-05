"""Unit tests for the from-scratch PLY reader."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.exceptions import PLYError
from splatforgeply.formats.ply import read_ply, write_ply_binary
from splatforgeply.formats.ply.properties import SH_C0


# ---------------------------------------------------------------------------
# Binary round-trip
# ---------------------------------------------------------------------------


def test_binary_roundtrip_positions(tmp_path, small_cloud):
    positions, colors = small_cloud
    path = tmp_path / "roundtrip.ply"
    write_ply_binary(str(path), positions, colors)

    read_positions, read_colors = read_ply(str(path))

    np.testing.assert_allclose(read_positions, positions, atol=1e-5)
    np.testing.assert_allclose(read_colors, colors, atol=1.0 / 255.0)


def test_binary_empty_cloud(tmp_path):
    path = tmp_path / "empty.ply"
    write_ply_binary(
        str(path),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
    )
    positions, colors = read_ply(str(path))
    assert positions.shape == (0, 3)
    assert colors.shape == (0, 3)


def test_output_dtypes(tmp_path, small_cloud):
    positions, colors = small_cloud
    path = tmp_path / "dtype.ply"
    write_ply_binary(str(path), positions, colors)
    p, c = read_ply(str(path))
    assert p.dtype == np.float64
    assert c.dtype == np.float32


# ---------------------------------------------------------------------------
# ASCII
# ---------------------------------------------------------------------------


def test_ascii_rgb_colors(tmp_path):
    path = tmp_path / "ascii.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 2\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
        "0 0 0 255 0 0\n"
        "1 1 1 0 0 255\n"
    )
    positions, colors = read_ply(str(path))

    np.testing.assert_allclose(positions, [[0, 0, 0], [1, 1, 1]])
    np.testing.assert_allclose(colors, [[1, 0, 0], [0, 0, 1]], atol=1e-6)


def test_ascii_float_colors_kept_in_range(tmp_path):
    """Values already in [0, 1] must not be divided by 255."""
    path = tmp_path / "ascii_float.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 1\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float red\n"
        "property float green\n"
        "property float blue\n"
        "end_header\n"
        "0 0 0 0.25 0.5 0.75\n"
    )
    _, colors = read_ply(str(path))
    np.testing.assert_allclose(colors, [[0.25, 0.5, 0.75]], atol=1e-6)


# ---------------------------------------------------------------------------
# SH DC color encoding (3DGS native)
# ---------------------------------------------------------------------------


def test_sh_dc_colors(tmp_path):
    path = tmp_path / "sh.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 1\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "end_header\n"
        "0 0 0 0.0 0.0 0.0\n"
    )
    _, colors = read_ply(str(path))
    # DC = 0 → 0.5 in every channel
    np.testing.assert_allclose(colors, [[0.5, 0.5, 0.5]], atol=1e-6)


def test_sh_dc_extremes_clipped(tmp_path):
    path = tmp_path / "sh_clip.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 1\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "end_header\n"
        "0 0 0 100.0 -100.0 1.0\n"
    )
    _, colors = read_ply(str(path))
    assert colors[0, 0] == 1.0
    assert colors[0, 1] == 0.0
    np.testing.assert_allclose(colors[0, 2], 0.5 + SH_C0 * 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Missing properties
# ---------------------------------------------------------------------------


def test_missing_position_raises(tmp_path):
    path = tmp_path / "nopos.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 1\n"
        "property float x\n"
        "property float y\n"
        "end_header\n"
        "0 0\n"
    )
    with pytest.raises(PLYError, match="'z'"):
        read_ply(str(path))


def test_missing_colors_defaults_to_white(tmp_path):
    path = tmp_path / "nocolor.ply"
    path.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 1\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
        "1 2 3\n"
    )
    positions, colors = read_ply(str(path))
    np.testing.assert_allclose(positions, [[1, 2, 3]])
    np.testing.assert_allclose(colors, [[1.0, 1.0, 1.0]])


# ---------------------------------------------------------------------------
# Header validation
# ---------------------------------------------------------------------------


def test_missing_magic_word(tmp_path):
    path = tmp_path / "nomagic.ply"
    path.write_text(
        "format ascii 1.0\n"
        "element vertex 0\n"
        "end_header\n"
    )
    with pytest.raises(PLYError, match="'ply'"):
        read_ply(str(path))


def test_missing_end_header(tmp_path):
    path = tmp_path / "noend.ply"
    path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\n")
    with pytest.raises(PLYError, match="end_header"):
        read_ply(str(path))


def test_unsupported_format(tmp_path):
    path = tmp_path / "badfmt.ply"
    path.write_text(
        "ply\n"
        "format quantum_encoded 1.0\n"
        "element vertex 0\n"
        "end_header\n"
    )
    with pytest.raises(PLYError, match="unsupported format"):
        read_ply(str(path))