"""Unit tests for the surface nets mesher."""

from __future__ import annotations

import numpy as np
import pytest

from splatforgeply.meshing import surface_nets
from splatforgeply.meshing.mesh_utils import (
    face_normals,
    is_watertight,
    mesh_bounds,
)


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


def test_bad_density_shape_raises():
    with pytest.raises(ValueError, match="3D"):
        surface_nets(np.zeros((10, 10)), level=0.5)


def test_empty_density_returns_empty():
    v, f = surface_nets(np.zeros((0, 0, 0)), level=0.5)
    assert v.shape == (0, 3)
    assert f.shape == (0, 3)


def test_all_inside_returns_empty():
    density = np.ones((5, 5, 5))
    v, f = surface_nets(density, level=0.5)
    assert len(v) == 0 and len(f) == 0


def test_all_outside_returns_empty():
    density = np.zeros((5, 5, 5))
    v, f = surface_nets(density, level=0.5)
    assert len(v) == 0 and len(f) == 0


def test_too_small_grid_returns_empty():
    density = np.zeros((2, 3, 3))
    density[1, 1, 1] = 1.0
    v, f = surface_nets(density, level=0.5)
    assert len(v) == 0 and len(f) == 0


# ---------------------------------------------------------------------------
# Single-voxel cube (3×3×3 with center inside)
# ---------------------------------------------------------------------------


def test_single_voxel_produces_eight_verts():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    v, f = surface_nets(density, level=0.5)

    # All 8 cells share the single inside corner, so all 8 are active.
    assert len(v) == 8
    # 6 crossing edges → 6 quads → 12 triangles.
    assert len(f) == 12


def test_single_voxel_vertex_positions_at_cell_centers():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    v, f = surface_nets(
        density, level=0.5,
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
    )
    # Expected cell centers: all 8 corners of the cube from (0.5,0.5,0.5)
    # to (1.5,1.5,1.5).
    expected = {
        (0.5, 0.5, 0.5), (1.5, 0.5, 0.5), (0.5, 1.5, 0.5), (1.5, 1.5, 0.5),
        (0.5, 0.5, 1.5), (1.5, 0.5, 1.5), (0.5, 1.5, 1.5), (1.5, 1.5, 1.5),
    }
    got = {tuple(np.round(row, 6)) for row in v}
    assert got == expected


def test_single_voxel_mesh_is_watertight():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    _, f = surface_nets(density, level=0.5)
    assert is_watertight(f)


def test_single_voxel_winding_points_outward():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    v, f = surface_nets(density, level=0.5)

    # Center of the sphere we encoded is at cell (1,1,1) → (1.5, 1.5, 1.5).
    center = np.array([1.0, 1.0, 1.0])

    normals = face_normals(v, f)
    centroids = v[f].mean(axis=1)
    radial = centroids - center
    dots = (normals * radial).sum(axis=1)

    # Every face's normal must point away from the center.
    assert (dots > 0).all(), f"inward-facing triangles: {np.sum(dots <= 0)}"


# ---------------------------------------------------------------------------
# Sphere: bigger, more realistic
# ---------------------------------------------------------------------------


def _sphere_density(n=21, radius=1.0, extent=2.0):
    """Return (density, spacing, origin) for a padded density grid."""
    coords = np.linspace(-extent, extent, n)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    density = np.where(X * X + Y * Y + Z * Z < radius * radius, 1.0, 0.0)
    step = coords[1] - coords[0]
    spacing = (step, step, step)
    origin = (coords[0], coords[0], coords[0])
    return density, spacing, origin


def test_sphere_produces_surface():
    density, spacing, origin = _sphere_density()
    v, f = surface_nets(density, level=0.5, spacing=spacing, origin=origin)
    assert len(v) > 100
    assert len(f) > 200


def test_sphere_is_watertight():
    density, spacing, origin = _sphere_density()
    _, f = surface_nets(density, level=0.5, spacing=spacing, origin=origin)
    assert is_watertight(f)


def test_sphere_bounds_match_radius():
    density, spacing, origin = _sphere_density(n=41, radius=1.0, extent=2.0)
    v, _ = surface_nets(density, level=0.5, spacing=spacing, origin=origin)
    mins, maxs = mesh_bounds(v)
    # Surface should reach roughly ±1 along each axis (with some padding).
    assert -1.2 <= mins.min() <= -0.8
    assert 0.8 <= maxs.max() <= 1.2


def test_sphere_winding_points_outward():
    density, spacing, origin = _sphere_density()
    v, f = surface_nets(density, level=0.5, spacing=spacing, origin=origin)

    normals = face_normals(v, f)
    centroids = v[f].mean(axis=1)
    dots = (normals * centroids).sum(axis=1)   # sphere centered at origin

    # Allow a tiny margin for near-tangent faces at voxel resolution.
    outward_fraction = (dots > 0).mean()
    assert outward_fraction > 0.99, (
        f"only {outward_fraction:.2%} of faces point outward"
    )


# ---------------------------------------------------------------------------
# Geometry transform
# ---------------------------------------------------------------------------


def test_spacing_and_origin_are_applied():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    v, _ = surface_nets(
        density, level=0.5,
        spacing=(2.0, 3.0, 4.0),
        origin=(-10.0, 100.0, 0.5),
    )
    # Cell center (i+0.5, j+0.5, k+0.5) in voxel space, scaled then shifted.
    # Vertex positions lie on the 3 axes at half-spacing intervals.
    mins, maxs = mesh_bounds(v)
    assert np.allclose(mins, [-10.0 + 2.0 * 0.5,
                              100.0 + 3.0 * 0.5,
                              0.5 + 4.0 * 0.5])
    assert np.allclose(maxs, [-10.0 + 2.0 * 1.5,
                              100.0 + 3.0 * 1.5,
                              0.5 + 4.0 * 1.5])


def test_input_types_accepted():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    # Lists and tuples both accepted for spacing/origin.
    v1, f1 = surface_nets(density, 0.5, [1.0, 1.0, 1.0], (0.0, 0.0, 0.0))
    v2, f2 = surface_nets(density, 0.5, (1.0, 1.0, 1.0), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(f1, f2)


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------


def test_output_dtypes():
    density = np.zeros((3, 3, 3))
    density[1, 1, 1] = 1.0
    v, f = surface_nets(density, level=0.5)
    assert v.dtype == np.float64
    assert f.dtype == np.int64