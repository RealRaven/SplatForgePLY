"""Unit tests for the separable Gaussian smoother."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.core.smoother import blur_density, gaussian_kernel_1d


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


def test_kernel_sums_to_one():
    for sigma in (0.5, 1.0, 2.0, 3.0):
        k = gaussian_kernel_1d(sigma)
        assert np.isclose(k.sum(), 1.0)


def test_kernel_is_symmetric():
    k = gaussian_kernel_1d(1.5)
    np.testing.assert_array_equal(k, k[::-1])


def test_kernel_length_is_odd():
    for sigma in (0.5, 1.0, 1.5, 2.0):
        k = gaussian_kernel_1d(sigma)
        assert len(k) % 2 == 1


def test_kernel_rejects_nonpositive_sigma():
    with pytest.raises(ValueError, match="sigma"):
        gaussian_kernel_1d(0)
    with pytest.raises(ValueError, match="sigma"):
        gaussian_kernel_1d(-1)


# ---------------------------------------------------------------------------
# Blur
# ---------------------------------------------------------------------------


def test_sigma_zero_is_identity():
    density = np.random.default_rng(0).random((8, 8, 8))
    out = blur_density(density, sigma=0)
    np.testing.assert_array_equal(out, density)
    # Must be a copy, not the same array
    assert out is not density


def test_negative_sigma_raises():
    with pytest.raises(ValueError, match="sigma"):
        blur_density(np.zeros((4, 4, 4)), sigma=-1)


def test_bad_density_shape_raises():
    with pytest.raises(ValueError, match="3D"):
        blur_density(np.zeros((10, 10)), sigma=1)


def test_delta_pulse_spreads():
    """A unit pulse at the center should diffuse into a symmetric blob."""
    density = np.zeros((11, 11, 11))
    density[5, 5, 5] = 1.0
    out = blur_density(density, sigma=1.0)

    # Sum should still be ~1 (all mass preserved for interior source)
    assert np.isclose(out.sum(), 1.0, atol=1e-6)

    # Peak should be at the original location
    assert np.unravel_index(np.argmax(out), out.shape) == (5, 5, 5)

    # Symmetry along each axis
    np.testing.assert_allclose(out, out[::-1], atol=1e-10)
    np.testing.assert_allclose(out, out[:, ::-1], atol=1e-10)
    np.testing.assert_allclose(out, out[:, :, ::-1], atol=1e-10)


def test_uniform_field_stays_uniform_interior():
    """A constant field should stay constant in the interior after blur."""
    density = np.ones((21, 21, 21))
    out = blur_density(density, sigma=1.0)
    # Interior (away from the edges) should still be ~1
    interior = out[5:-5, 5:-5, 5:-5]
    np.testing.assert_allclose(interior, 1.0, atol=1e-6)


def test_output_is_float64():
    density = np.zeros((5, 5, 5), dtype=np.float32)
    out = blur_density(density, sigma=1.0)
    assert out.dtype == np.float64


def test_larger_sigma_spreads_more():
    density = np.zeros((21, 21, 21))
    density[10, 10, 10] = 1.0
    narrow = blur_density(density, sigma=1.0)
    wide = blur_density(density, sigma=3.0)
    # Peak is lower and support is wider for larger sigma
    assert wide.max() < narrow.max()
    # Mass is the same
    assert np.isclose(wide.sum(), narrow.sum(), atol=1e-6)