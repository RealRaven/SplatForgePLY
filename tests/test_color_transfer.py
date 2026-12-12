"""Regression tests for the nearest-anchor color-transfer experiment."""

import numpy as np

from splatforgeply.core.color_transfer import transfer_colors


def test_covered_vertex_uses_global_nearest_gaussian_not_larger_support_splat():
    # Gaussian 0 is the globally nearest color source, but is deliberately
    # outside its own tiny covariance support. Gaussian 1 is farther away but
    # broad enough to pass the main-path support test.
    vertices = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    positions = np.array([
        [0.01, 0.0, 0.0],
        [1.00, 0.0, 0.0],
    ], dtype=np.float64)
    colors = np.array([
        [1.0, 0.0, 0.0],  # nearest source: red
        [0.0, 0.0, 1.0],  # farther broad support: blue
    ], dtype=np.float32)
    scales = np.array([
        [0.001, 0.001, 0.001],
        [1.0, 1.0, 1.0],
    ], dtype=np.float64)
    rotations = np.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float64)
    opacity = np.ones(2, dtype=np.float64)

    result = transfer_colors(
        vertices,
        positions,
        colors,
        scales,
        rotations,
        opacity,
        support_sigma=1.5,
        relative_alpha_threshold=0.0,
    )

    np.testing.assert_allclose(result[0], colors[0], atol=1e-6)


def test_uncovered_vertex_keeps_nearest_reliable_fallback():
    vertices = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    positions = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
    ], dtype=np.float64)
    colors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    scales = np.full((2, 3), 0.001, dtype=np.float64)
    rotations = np.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float64)
    opacity = np.ones(2, dtype=np.float64)

    result = transfer_colors(
        vertices,
        positions,
        colors,
        scales,
        rotations,
        opacity,
        support_sigma=0.5,
    )

    np.testing.assert_allclose(result[0], colors[0], atol=1e-5)
