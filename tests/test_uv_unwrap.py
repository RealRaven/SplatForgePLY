"""Tests for the dependency-free connected UV chart unwrapper."""

import numpy as np

from splatforgeply.uvwrapping.naive_packer import _shelf_pack, unwrap


def test_empty_mesh():
    mapping, out_faces, uvs = unwrap(
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.int64),
    )
    assert mapping.shape == (0,)
    assert out_faces.shape == (0, 3)
    assert uvs.shape == (0, 2)


def test_two_coplanar_faces_share_chart_vertices():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    mapping, out_faces, uvs = unwrap(vertices, faces, texture_size=128)

    assert len(mapping) == 4  # Shared edge vertices are not split inside a chart.
    assert out_faces.shape == (2, 3)
    assert uvs.shape == (4, 2)
    assert np.all((uvs >= 0.0) & (uvs <= 1.0))
    # The shared source vertices have the same output index in both faces.
    assert out_faces[0, 0] == out_faces[1, 0]
    assert out_faces[0, 2] == out_faces[1, 1]


def test_sharp_edge_splits_uv_chart_and_duplicates_seam_vertices():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)

    mapping, out_faces, uvs = unwrap(
        vertices, faces, texture_size=128, max_normal_angle=25.0
    )

    assert len(mapping) == 6
    assert out_faces.shape == (2, 3)
    assert uvs.shape == (6, 2)
    assert len(set(mapping.tolist())) == 4
    assert not np.array_equal(out_faces[0, 0], out_faces[1, 1])


def test_invalid_face_index_raises():
    vertices = np.zeros((3, 3), dtype=np.float32)
    faces = np.array([[0, 1, 3]], dtype=np.int64)
    try:
        unwrap(vertices, faces)
    except ValueError as exc:
        assert "face index" in str(exc)
    else:
        raise AssertionError("Expected invalid face index to raise ValueError")


def test_default_unwrap_uses_conservative_charts_and_padding():
    # Two faces meeting at a 45-degree fold should be split by the 30-degree
    # default chart-angle limit. The UVs should remain at least 8 px from the
    # atlas border to reserve dilation padding.
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)

    mapping, out_faces, uvs = unwrap(vertices, faces, texture_size=128)

    assert len(mapping) == 6
    assert out_faces.shape == (2, 3)
    pixel_uvs = uvs * 127
    assert pixel_uvs.min() >= 7.9
    assert pixel_uvs.max() <= 120.1


def test_unwrap_splits_a_slowly_twisting_self_overlapping_ribbon():
    """A locally flat ribbon that loops twice must not share overlapping UVs."""
    from splatforgeply.uvwrapping.rasterizer import rasterize

    segments = 32
    theta = np.linspace(0.0, 4.0 * np.pi, segments + 1)
    vertices = []
    for angle in theta:
        for radius in (1.0, 2.0):
            vertices.append(
                [
                    radius * np.cos(angle),
                    radius * np.sin(angle),
                    0.01 * angle,
                ]
            )

    faces = []
    for segment in range(segments):
        inner = 2 * segment
        outer = inner + 1
        next_outer = inner + 3
        next_inner = inner + 2
        faces.extend(
            [[inner, outer, next_outer], [inner, next_outer, next_inner]]
        )

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    mapping, uv_faces, uvs = unwrap(
        vertices,
        faces,
        texture_size=256,
        padding=2,
        max_normal_angle=15.0,
        max_faces_per_chart=256,
    )

    assert uv_faces.shape == faces.shape
    assert len(mapping) > len(np.unique(mapping))

    # The rasterizer retains a final collision guard. A successful bake proves
    # the unwrapper split the folded projection into independent atlas charts.
    colors = np.tile(
        np.array([[0.7, 0.3, 0.5]], dtype=np.float32), (len(uvs), 1)
    )
    atlas = rasterize(uvs, uv_faces, colors, texture_size=256, padding=2)
    assert atlas.shape == (256, 256, 4)


def test_2048_atlas_can_pack_many_small_charts_with_rasterizer_padding():
    """A 5px chart margin fits dense chart sets while preserving 4px dilation."""
    extents = np.ones((13_000, 2), dtype=np.float64)

    # Eight pixels per side consumes too much space for this many small charts.
    assert _shelf_pack(extents, 0.0, texture_size=2048, padding=8) is None

    # Five pixels per side reserves the rasterizer's 4px dilation plus a
    # one-pixel isolation gap, and the same atlas can now be packed.
    placements = _shelf_pack(
        extents, 0.0, texture_size=2048, padding=5
    )
    assert placements is not None
    assert len(placements) == len(extents)


def test_80689_small_charts_fit_in_4096_atlas_with_five_pixel_padding():
    """The dense-mesh chart count from the reported failure fits at 4096px."""
    extents = np.ones((80_689, 2), dtype=np.float64)

    # At 2048px, the minimum 12x12 packed tile cannot fit 80,689 charts.
    assert _shelf_pack(extents, 0.0, texture_size=2048, padding=5) is None

    # At 4096px, the same 5px margin (4px dilation + 1px gap) fits them.
    placements = _shelf_pack(
        extents, 0.0, texture_size=4096, padding=5
    )
    assert placements is not None
    assert len(placements) == 80_689


def test_pack_scale_handles_extremely_thin_chart_bounds():
    """A huge area estimate must not stop the search before feasible scale."""
    from splatforgeply.uvwrapping.naive_packer import _find_pack_scale

    extents = np.tile(np.array([[1.0, 1e-12]], dtype=np.float64), (80_689, 1))

    # This is the exact failure mode of the former fixed 32-step shrink loop:
    # it starts at an enormous scale and still cannot reach a feasible value.
    area = float(np.sum(np.maximum(extents[:, 0] * extents[:, 1], 1e-10)))
    usable_area = float((4096 - 10) ** 2) * 0.62
    old_scale = float(np.sqrt(usable_area / max(area, 1e-12)))
    for _ in range(32):
        assert _shelf_pack(extents, old_scale, 4096, 5) is None
        old_scale *= 0.8

    result = _find_pack_scale(extents, 4096, 5)
    assert result is not None
    scale, placements = result
    assert scale >= 0.0
    assert len(placements) == 80_689


def test_pack_scale_reports_true_minimum_capacity_failure():
    """80k minimum-size charts must not be reported as packable at 2048px."""
    from splatforgeply.uvwrapping.naive_packer import _find_pack_scale

    extents = np.ones((80_689, 2), dtype=np.float64)
    assert _find_pack_scale(extents, 2048, 5) is None


def test_dense_curved_mesh_adaptively_merges_charts_to_fit_atlas():
    """A conservative 15-degree charting pass should retry before failing."""
    from splatforgeply.meshing.surface_nets_mesher import surface_nets
    from splatforgeply.uvwrapping.naive_packer import (
        _build_face_adjacency,
        _face_normals_and_areas,
        _make_charts,
    )
    from splatforgeply.uvwrapping.rasterizer import rasterize

    axis = np.linspace(-1.2, 1.2, 32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    density = 1.0 - np.sqrt(x * x + y * y + z * z)
    vertices, faces = surface_nets(density, 0.0)

    normals, _areas = _face_normals_and_areas(vertices, faces)
    adjacency = _build_face_adjacency(faces)
    strict_charts, _ = _make_charts(normals, adjacency, 15.0)
    assert len(strict_charts) > (128 // 12) ** 2

    mapping, uv_faces, uvs = unwrap(
        vertices, faces, texture_size=128, padding=5, max_normal_angle=15.0
    )
    assert uv_faces.shape == faces.shape
    assert len(mapping) >= len(vertices)
    assert np.all((uvs >= 0.0) & (uvs <= 1.0))

    atlas = rasterize(
        uvs, uv_faces, np.tile([0.4, 0.6, 0.8], (len(uvs), 1)),
        texture_size=128, padding=4,
    )
    assert atlas.shape == (128, 128, 4)
