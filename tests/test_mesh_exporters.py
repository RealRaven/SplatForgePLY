from pathlib import Path
import numpy as np

from splatforgeply.formats.mesh.exporters import write_fbx, write_obj


def mesh():
    return (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
            np.tile([0, 0, 1.0], (3, 1)))


def test_obj_writes_material_and_texture_reference(tmp_path: Path):
    v, f, c, n = mesh()
    obj, mtl = write_obj(tmp_path / "asset.obj", v, f, c, n,
                         np.array([[0, 0], [1, 0], [0, 1]], dtype=float),
                         texture_name="asset_texture.png")
    assert "mtllib asset.mtl" in obj.read_text()
    assert "f 1/1/1 2/2/2 3/3/3" in obj.read_text()
    assert "map_Kd asset_texture.png" in mtl.read_text()


def test_fbx_contains_geometry_and_vertex_colors(tmp_path: Path):
    v, f, c, n = mesh()
    path = write_fbx(tmp_path / "asset.fbx", v, f, c, n)
    data = path.read_text()
    assert "Geometry::SplatForgeMesh" in data
    assert "PolygonVertexIndex" in data
    assert "LayerElementColor" in data


def test_obj_falls_back_to_vertex_colors_when_atlas_cannot_fit(tmp_path, monkeypatch):
    from splatforgeply import batch

    v, f, c, _n = mesh()

    def cannot_pack(*_args, **_kwargs):
        raise RuntimeError("Could not pack UV charts into texture")

    monkeypatch.setattr(batch, "unwrap", cannot_pack)
    batch._export((b"unused", v, f, c), tmp_path / "dense.obj", "obj")

    obj_text = (tmp_path / "dense.obj").read_text()
    mtl_text = (tmp_path / "dense.mtl").read_text()
    assert "v 0 0 0 1 0 0" in obj_text
    assert "mtllib dense.mtl" in obj_text
    assert "Texture atlas omitted" in mtl_text
    assert not (tmp_path / "dense_texture.png").exists()
