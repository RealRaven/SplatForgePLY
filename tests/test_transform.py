"""Unit tests for the geometric transformations."""

import numpy as np
from splatforgeply.core.transform import rotate_points


def test_no_rotation():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    out = rotate_points(pts, 0, 0, 0)
    np.testing.assert_array_equal(out, pts)


def test_90_degrees_z():
    # Square in XY plane
    pts = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    # Center is (0,0,0). Rotate 90deg around Z.
    out = rotate_points(pts, 0, 0, 90)
    np.testing.assert_allclose(out, [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], atol=1e-6)


def test_center_remains_centered():
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    # Center is (1,1,1)
    out = rotate_points(pts, 45, 45, 45)
    # The distance between the two points should be preserved
    orig_dist = np.linalg.norm(pts[0] - pts[1])
    new_dist = np.linalg.norm(out[0] - out[1])
    assert np.isclose(orig_dist, new_dist)
    
    # The center should still be at (1,1,1)
    assert np.allclose(out.mean(axis=0), [1.0, 1.0, 1.0])