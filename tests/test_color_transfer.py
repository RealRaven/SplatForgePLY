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

def test_surface_normals_prevent_color_bleed_for_anisotropic_splats():
    """Reliable covariance normals reject samples from the opposite surface."""
    mesh_vertices = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.01]], dtype=np.float64
    )
    mesh_normals = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    splat_positions = np.array(
        [[0.0, 0.0, 0.001], [0.0, 0.0, 0.009]], dtype=np.float64
    )
    splat_colors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    # The short local Z axis is a reliable covariance normal.
    splat_scales = np.tile([0.01, 0.01, 0.004], (2, 1))
    splat_rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    splat_opacity = np.ones(2, dtype=np.float64)

    unfiltered = transfer_colors(
        mesh_vertices, splat_positions, splat_colors,
        splat_scales, splat_rotations, splat_opacity, support_sigma=3.0,
    )
    filtered = transfer_colors(
        mesh_vertices, splat_positions, splat_colors,
        splat_scales, splat_rotations, splat_opacity,
        mesh_normals=mesh_normals, support_sigma=3.0,
    )

    assert unfiltered[0, 2] > 0.0
    assert unfiltered[1, 0] > 0.0
    np.testing.assert_allclose(filtered[0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(filtered[1], [0.0, 0.0, 1.0], atol=1e-6)


def test_isotropic_splats_use_soft_nearest_surface_orientation():
    """Isotropic splats use a soft local normal hint to avoid opposite-side bleed."""
    mesh_vertices = np.array(
        [[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float64
    )
    mesh_normals = np.array(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
    )
    positions = mesh_vertices.copy()
    colors = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    scales = np.full((2, 3), 0.05, dtype=np.float64)
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    opacity = np.ones(2, dtype=np.float64)

    unfiltered = transfer_colors(
        mesh_vertices, positions, colors, scales, rotations, opacity,
        support_sigma=3.0,
    )
    filtered = transfer_colors(
        mesh_vertices, positions, colors, scales, rotations, opacity,
        mesh_normals=mesh_normals, support_sigma=3.0,
    )

    # Both splats geometrically reach both surfaces, so the unfiltered result
    # contains a visible mixture. The soft normal hint separates the sides.
    assert unfiltered[0, 2] > 0.2
    assert unfiltered[1, 0] > 0.2
    assert filtered[0, 0] > 0.95
    assert filtered[0, 2] < 0.05
    assert filtered[1, 2] > 0.95
    assert filtered[1, 0] < 0.05


def test_default_transfer_does_not_drop_weak_neighbor_splats():
    """Default color transfer keeps all in-support Gaussian contributions."""
    mesh_vertices = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.025, 0.0, 0.0]], dtype=np.float64
    )
    colors = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    scales = np.full((2, 3), 0.05, dtype=np.float64)
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    opacity = np.ones(2, dtype=np.float64)

    result = transfer_colors(
        mesh_vertices, positions, colors, scales, rotations, opacity,
        support_sigma=3.0,
    )
    assert result[0, 2] > 0.1
    assert result[0, 0] > 0.1


def test_uncovered_vertex_fallback_uses_nearest_source_gaussian():
    """Fallback samples the dense source cloud instead of copying a mesh color."""
    mesh_vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
        dtype=np.float64,
    )
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
    )
    colors = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    scales = np.full((2, 3), 0.001, dtype=np.float64)
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    opacity = np.ones(2, dtype=np.float64)

    result = transfer_colors(
        mesh_vertices, positions, colors, scales, rotations, opacity,
        support_sigma=0.5,
    )
    np.testing.assert_allclose(result[0], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(result[1], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(result[2], [0, 0, 1], atol=1e-6)
