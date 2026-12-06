"""Unit tests for the color transfer module."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.core.color_transfer import transfer_colors
from splatforgeply.exceptions import PipelineError


def test_basic_transfer():
    splat_positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    splat_colors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    mesh_verts = np.array([
        [0.1, 0.1, 0.1],   # nearest to splat 0 (red)
        [0.9, 0.1, 0.1],   # nearest to splat 1 (green)
        [0.1, 0.9, 0.1],   # nearest to splat 2 (blue)
    ])
    colors = transfer_colors(mesh_verts, splat_positions, splat_colors)
    np.testing.assert_array_equal(colors[0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(colors[1], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(colors[2], [0.0, 0.0, 1.0])


def test_output_dtype():
    splats = np.zeros((1, 3))
    colors_in = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    verts = np.zeros((5, 3))
    result = transfer_colors(verts, splats, colors_in)
    assert result.dtype == np.float32
    assert result.shape == (5, 3)


def test_empty_mesh_returns_empty():
    splats = np.array([[0.0, 0.0, 0.0]])
    colors_in = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    verts = np.zeros((0, 3))
    result = transfer_colors(verts, splats, colors_in)
    assert result.shape == (0, 3)
    assert result.dtype == np.float32


def test_empty_splats_raises():
    with pytest.raises(PipelineError, match="empty splat"):
        transfer_colors(np.zeros((5, 3)), np.zeros((0, 3)), np.zeros((0, 3)))


def test_shape_mismatch_raises():
    with pytest.raises(PipelineError, match="match"):
        transfer_colors(
            np.zeros((5, 3)),
            np.zeros((10, 3)),
            np.zeros((9, 3)),
        )


def test_bad_mesh_shape_raises():
    with pytest.raises(PipelineError, match=r"\(V, 3\)"):
        transfer_colors(
            np.zeros((5, 2)),
            np.zeros((10, 3)),
            np.zeros((10, 3)),
        )