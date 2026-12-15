"""Unit tests for the uniform grid hash nearest-neighbor."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.spatial import HashGrid


# ---------------------------------------------------------------------------
# Correctness against brute force
# ---------------------------------------------------------------------------


def test_nearest_matches_brute_force(rng):
    points = rng.uniform(-10, 10, (500, 3))
    grid = HashGrid(points)
    queries = rng.uniform(-10, 10, (200, 3))

    for q in queries:
        idx = grid.query_nearest(q)
        brute = int(np.argmin(((points - q) ** 2).sum(axis=1)))
        # Either index is valid if distances are tied
        assert np.isclose(
            np.linalg.norm(points[idx] - q),
            np.linalg.norm(points[brute] - q),
            atol=1e-10,
        )


def test_batch_matches_single(rng):
    points = rng.uniform(-5, 5, (100, 3))
    grid = HashGrid(points)
    queries = rng.uniform(-5, 5, (50, 3))

    batch = grid.query_nearest_batch(queries)
    for i, q in enumerate(queries):
        assert batch[i] == grid.query_nearest(q)


def test_query_exact_point_returns_self(rng):
    points = rng.uniform(-3, 3, (50, 3))
    grid = HashGrid(points)
    for i, p in enumerate(points):
        assert grid.query_nearest(p) == i


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_grid_raises():
    grid = HashGrid(np.zeros((0, 3)))
    with pytest.raises(ValueError, match="empty"):
        grid.query_nearest(np.zeros(3))


def test_single_point():
    grid = HashGrid(np.array([[1.0, 2.0, 3.0]]))
    assert grid.query_nearest(np.zeros(3)) == 0
    assert grid.query_nearest(np.array([100.0, 100.0, 100.0])) == 0


def test_duplicate_points():
    points = np.tile(np.array([[1.0, 1.0, 1.0]]), (5, 1))
    grid = HashGrid(points)
    # Any of the 5 duplicates is valid
    assert 0 <= grid.query_nearest(np.array([5.0, 5.0, 5.0])) < 5


def test_query_far_outside_extent():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    grid = HashGrid(points)
    # Query way outside — should still find the correct nearest (index 1)
    assert grid.query_nearest(np.array([1000.0, 0.0, 0.0])) == 1
    assert grid.query_nearest(np.array([0.0, 1000.0, 0.0])) == 2


def test_cluster_in_single_cell():
    points = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], dtype=np.float64)
    grid = HashGrid(points, cell_size=1.0)
    assert grid.query_nearest(np.array([0.015, 0, 0])) in (0, 1, 2)
    assert grid.query_nearest(np.array([0.019, 0, 0])) == 2


# ---------------------------------------------------------------------------
# Cell size estimation
# ---------------------------------------------------------------------------


def test_estimates_reasonable_cell_size(rng):
    # Uniform points on a 1×1×1 cube with spacing ~0.1
    points = rng.uniform(0, 1, (1000, 3))
    grid = HashGrid(points)
    # Median NN distance for 1000 uniform points in unit cube is ~0.08.
    # Times 2 for the factor = ~0.16. Be permissive on the range.
    assert 0.05 < grid.cell_size < 0.5


def test_explicit_cell_size_override():
    points = np.zeros((10, 3))
    points[0] = [0, 0, 0]
    points[1] = [10, 10, 10]
    grid = HashGrid(points, cell_size=0.5)
    assert grid.cell_size == 0.5


def test_degenerate_points_fallback(rng):
    # All-identical points: median NN distance is 0, must fall back
    points = np.zeros((10, 3))
    grid = HashGrid(points)
    assert grid.cell_size > 0
    assert np.isfinite(grid.cell_size)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_bad_point_shape_raises():
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        HashGrid(np.zeros((10, 2)))

    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        HashGrid(np.zeros(10))


def test_bad_query_shape_raises():
    grid = HashGrid(np.zeros((5, 3)))
    with pytest.raises(ValueError, match=r"\(3,\)"):
        grid.query_nearest(np.zeros(2))