"""Unit tests for the color rasterizer."""

import numpy as np
from splatforgeply.uvwrapping.rasterizer import rasterize


def test_empty_faces():
    uvs = np.zeros((0, 2), dtype=np.float32)
    faces = np.zeros((0, 3), dtype=np.int64)
    colors = np.zeros((0, 3), dtype=np.float32)
    atlas = rasterize(uvs, faces, colors, texture_size=16)
    
    assert atlas.shape == (16, 16, 4)
    assert (atlas[..., 3] == 255).all()  # Opaque background


def test_single_triangle_solid_color():
    # Half-screen triangle filling the bottom-left
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    
    atlas = rasterize(uvs, faces, colors, texture_size=16)
    
    # Pixel in bottom-left (inside triangle) should be red
    np.testing.assert_array_equal(atlas[2, 2], [255, 0, 0, 255])
    
    # The top-right pixel was initially background gray (40,40,40), but
    # `_fill_background` dilates the red triangle to fill the entire
    # texture, which prevents gray speckles during texture filtering.
    np.testing.assert_array_equal(atlas[14, 14], [255, 0, 0, 255])


def test_gradient_interpolation():
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    # Red at bottom-left, Green at bottom-right, Blue at top-left
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    
    atlas = rasterize(uvs, faces, colors, texture_size=16)
    
    # Center of triangle (bottom-left corner region) gets a mix
    center_pixel = atlas[4, 4]
    assert center_pixel[3] == 255
    # Should be roughly an even mix of R, G, B
    assert center_pixel[0] > 0
    assert center_pixel[1] > 0
    assert center_pixel[2] > 0