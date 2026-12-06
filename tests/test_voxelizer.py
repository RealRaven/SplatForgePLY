"""Unit tests for the voxelizer."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.core.voxelizer import voxelize
from splatforgeply.exceptions import PipelineError


def test_basic_shapes_and_types():
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    density, origin, spacing = voxelize(positions, resolution=8)
    assert density.shape == (8, 8, 8)
    assert density.dtype == np.float32
    assert origin.shape == (3,)
    assert spacing.shape == (3,)
    assert np.all(spacing > 0)


def test_all_points_counted(rng):
    positions = rng.uniform(-0.5, 0.5, (500, 3))
    density, _, _ = voxelize(positions, resolution=16, padding=0.1)
    assert int(density.sum()) == 500


def test_empty_points_raises():
    with pytest.raises(PipelineError, match="empty"):
        voxelize(np.zeros((0, 3)))


def test_bad_shape_raises():
    with pytest.raises(PipelineError, match=r"\(N, 3\)"):
        voxelize(np.zeros((10, 2)))


def test_low_resolution_raises():
    with pytest.raises(PipelineError, match="resolution"):
        voxelize(np.zeros((5, 3)), resolution=2)


def test_padding_prevents_clipping():
    # Points exactly at the bbox boundary should still land in-range.
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    density, _, _ = voxelize(positions, resolution=8, padding=0.05)
    assert int(density.sum()) == 2
    # Points must be strictly inside, not clipped to 0 or res-1
    nonzero = np.argwhere(density > 0)
    assert (nonzero > 0).all()
    assert (nonzero < 7).all()


def test_single_point_produces_single_voxel():
    density, _, _ = voxelize(np.array([[0.0, 0.0, 0.0]]), resolution=8)
    assert (density > 0).sum() == 1
    assert density.max() == 1.0


def test_multiple_points_same_voxel_accumulate():
    # Points extremely close together should land in the same voxel.
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1e-6, 1e-6, 1e-6],
        [-1e-6, -1e-6, -1e-6],
    ])
    density, _, _ = voxelize(positions, resolution=8)
    assert density.max() == 3.0


def test_origin_and_spacing_align_with_input():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    density, origin, spacing = voxelize(positions, resolution=8, padding=0.1)
    # Original bbox side is 1.0, padded to 1.2. Voxel size = 1.2/8 = 0.15.
    assert np.allclose(spacing, [0.15, 0.15, 0.15])
    # Origin = center - side/2 = (0.5, 0.5, 0.5) - (0.6, 0.6, 0.6) = -0.1
    assert np.allclose(origin, [-0.1, -0.1, -0.1])