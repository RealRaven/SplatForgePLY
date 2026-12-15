"""Unit tests for the color rasterizer."""

import numpy as np

from splatforgeply.uvwrapping.rasterizer import rasterize


def test_empty_faces():
    uvs = np.zeros((0, 2), dtype=np.float32)
    faces = np.zeros((0, 3), dtype=np.int64)
    colors = np.zeros((0, 3), dtype=np.float32)
    atlas = rasterize(uvs, faces, colors, texture_size=16)
    assert atlas.shape == (16, 16, 4)
    assert (atlas[..., 3] == 255).all()


def test_single_triangle_solid_color():
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.ones((3, 3), dtype=np.float32)

    atlas = rasterize(uvs, faces, colors, texture_size=32, padding=3)

    assert np.array_equal(atlas[3, 3], [255, 255, 255, 255])
    # Background far away from the UV triangle stays untouched rather than
    # propagating one face's color across the entire atlas.
    assert np.array_equal(atlas[0, 31], [0, 0, 0, 255])


def test_gradient_interpolation():
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    atlas = rasterize(uvs, faces, colors, texture_size=32)

    # Pixels inside the chart contain a barycentric color mixture.
    center_pixel = atlas[20, 8]
    assert center_pixel[3] == 255
    assert center_pixel[:3].max() > 0
    assert center_pixel[:3].min() < 255


def test_dilation_does_not_mix_colors_between_uv_charts():
    # Two separate square charts with a one-pixel gap. Their padding dilation
    # must not blend red texels from the left chart with blue texels on the right.
    uvs = np.array(
        [
            [2 / 31, 1 - 2 / 31],
            [10 / 31, 1 - 2 / 31],
            [10 / 31, 1 - 10 / 31],
            [2 / 31, 1 - 10 / 31],
            [12 / 31, 1 - 2 / 31],
            [20 / 31, 1 - 2 / 31],
            [20 / 31, 1 - 10 / 31],
            [12 / 31, 1 - 10 / 31],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
        ],
        dtype=np.int64,
    )
    colors = np.array(
        [[1, 0, 0]] * 4 + [[0, 0, 1]] * 4,
        dtype=np.float32,
    )

    atlas = rasterize(uvs, faces, colors, texture_size=32, padding=4)

    # The gap is touched by both chart dilations in the same pass. It must
    # remain empty instead of becoming a purple mixture.
    assert np.array_equal(atlas[5, 11, :3], [0, 0, 0])
    assert np.array_equal(atlas[5, 9, :3], [255, 0, 0])
    assert np.array_equal(atlas[5, 13, :3], [0, 0, 255])


def test_non_adjacent_triangles_with_overlapping_uvs_are_rejected():
    triangle = np.array(
        [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]],
        dtype=np.float32,
    )
    uvs = np.vstack((triangle, triangle))
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    colors = np.ones((6, 3), dtype=np.float32)

    try:
        rasterize(uvs, faces, colors, texture_size=64)
    except ValueError as exc:
        assert "UV overlap detected" in str(exc)
    else:
        raise AssertionError("Expected overlapping UV triangles to be rejected")


def test_uv_triangles_touching_along_edge_are_not_reported_as_overlap():
    # The two triangles tile a square and share only a geometric UV edge. They
    # use separate vertex indices, as can happen at a UV chart seam. Integer
    # texel sampling may see the common boundary in both masks, but their
    # continuous interiors do not overlap and must not trigger the guard.
    uvs = np.array(
        [
            [0.1, 0.1], [0.8, 0.1], [0.1, 0.8],
            [0.8, 0.1], [0.8, 0.8], [0.1, 0.8],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    colors = np.array(
        [[1, 0, 0]] * 3 + [[0, 0, 1]] * 3,
        dtype=np.float32,
    )

    atlas = rasterize(uvs, faces, colors, texture_size=64, padding=0)

    assert atlas.shape == (64, 64, 4)
    assert np.count_nonzero(atlas[..., :3]) > 0


def test_texture_blur_is_disabled_at_zero_strength():
    from splatforgeply.uvwrapping.texture_filters import blur_texture_charts

    atlas = np.zeros((7, 7, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    atlas[3, 3, :3] = [255, 40, 20]
    labels = np.full((7, 7), -1, dtype=np.int32)
    labels[1:6, 1:6] = 0
    original = atlas.copy()

    result = blur_texture_charts(atlas, labels, iterations=0)

    assert result is atlas
    assert np.array_equal(atlas, original)


def test_texture_blur_stays_inside_uv_chart_boundaries():
    from splatforgeply.uvwrapping.texture_filters import blur_texture_charts

    atlas = np.zeros((9, 12, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    labels = np.full((9, 12), -1, dtype=np.int32)
    labels[1:8, 1:5] = 0
    labels[1:8, 7:11] = 1
    atlas[1:8, 7:11, :3] = [25, 100, 200]
    atlas[4, 3, :3] = [255, 255, 255]
    before_second_chart = atlas[1:8, 7:11, :3].copy()

    blur_texture_charts(atlas, labels, iterations=1)

    # The isolated bright texel is softened inside chart 0.
    assert atlas[4, 3, 0] < 255
    assert atlas[4, 2, 0] > 0
    # Chart 1 and the unassigned gap remain untouched.
    assert np.array_equal(atlas[1:8, 7:11, :3], before_second_chart)
    assert np.count_nonzero(atlas[:, 5:7, :3]) == 0


def test_rasterize_accepts_texture_blur_iterations():
    uvs = np.array(
        [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    atlas = rasterize(
        uvs,
        faces,
        colors,
        texture_size=32,
        padding=2,
        blur_iterations=1,
    )

    assert atlas.shape == (32, 32, 4)
    assert np.any(atlas[..., :3])
