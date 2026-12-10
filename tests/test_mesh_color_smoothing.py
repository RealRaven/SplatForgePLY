from __future__ import annotations

import numpy as np

from splatforgeply.core.color_transfer import smooth_mesh_colors


def test_mesh_color_smoothing_reduces_isolated_color_outlier():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    colors = np.full((4, 3), 0.5, dtype=np.float32)
    colors[0] = [1.0, 0.0, 0.0]
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))

    result = smooth_mesh_colors(
        vertices, faces, colors, normals, iterations=2, color_sigma=0.5
    )

    before = np.linalg.norm(colors[0] - np.array([0.5, 0.5, 0.5]))
    after = np.linalg.norm(result[0] - np.array([0.5, 0.5, 0.5]))
    assert after < before
    assert result.dtype == np.float32
    assert np.all((result >= 0.0) & (result <= 1.0))


def test_mesh_color_smoothing_does_not_cross_opposite_or_orthogonal_normals():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    normals = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )

    result = smooth_mesh_colors(vertices, faces, colors, normals, iterations=2)

    # Vertex 0 has zero normal alignment with both neighbors, so it must remain
    # unchanged rather than bleeding its color across a sharp orientation break.
    np.testing.assert_allclose(result[0], colors[0], atol=1e-7)


def test_uniform_mesh_colors_remain_unchanged():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.tile(np.array([[0.25, 0.5, 0.75]], dtype=np.float32), (3, 1))

    result = smooth_mesh_colors(vertices, faces, colors, iterations=3)

    np.testing.assert_allclose(result, colors, atol=1e-6)
