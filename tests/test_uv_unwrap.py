"""Unit tests for the naive UV unwrapper."""

import numpy as np
from splatforgeply.uvwrapping.naive_packer import unwrap


def test_empty_mesh():
    uvs, faces = unwrap(np.zeros((0, 3), dtype=np.int64))
    assert uvs.shape == (0, 2)
    assert faces.shape == (0, 3)


def test_single_triangle():
    input_faces = np.array([[0, 1, 2]], dtype=np.int64)
    uvs, out_faces = unwrap(input_faces)
    
    assert uvs.shape == (3, 2)
    assert out_faces.shape == (1, 3)
    np.testing.assert_array_equal(out_faces, [[0, 1, 2]])
    
    # All UVs must be inside [0, 1]
    assert (uvs >= 0).all()
    assert (uvs <= 1).all()


def test_multiple_triangles_dont_overlap():
    # 4 triangles
    faces = np.array([
        [0, 1, 2],
        [0, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ], dtype=np.int64)
    
    uvs, out_faces = unwrap(faces)
    
    assert uvs.shape == (12, 2)
    assert out_faces.shape == (4, 3)
    
    # Check each triangle's cell is isolated
    # Triangle 0 UVs
    t0 = uvs[out_faces[0]]
    # Triangle 1 UVs
    t1 = uvs[out_faces[1]]
    
    # Bounding boxes should not overlap
    assert t0[:, 0].max() <= t1[:, 0].min()