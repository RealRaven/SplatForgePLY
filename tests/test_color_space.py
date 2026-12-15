from __future__ import annotations

import numpy as np

from splatforgeply.formats.ply.properties import linear_to_srgb, srgb_to_linear, sh_dc_to_rgb


def test_srgb_to_linear_known_values():
    source = np.array([[0.0, 0.04045, 0.5], [1.0, 0.25, 0.75]], dtype=np.float32)
    actual = srgb_to_linear(source)
    expected = np.array(
        [[0.0, 0.0031308, 0.21404114], [1.0, 0.05087609, 0.52252156]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_linear_srgb_round_trip():
    linear = np.linspace(0.0, 1.0, 101, dtype=np.float32).reshape(-1, 1)
    round_trip = srgb_to_linear(linear_to_srgb(linear))
    np.testing.assert_allclose(round_trip, linear, atol=2e-6)


def test_sh_dc_values_are_display_srgb_and_convert_for_vertex_colors():
    dc = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    display_rgb = sh_dc_to_rgb(dc)
    np.testing.assert_allclose(display_rgb, [[0.5, 0.5, 0.5]], atol=1e-7)
    linear_rgb = srgb_to_linear(display_rgb)
    np.testing.assert_allclose(linear_rgb, [[0.21404114] * 3], atol=2e-6)
