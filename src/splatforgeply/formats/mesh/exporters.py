"""Dependency-free OBJ and ASCII FBX mesh exporters."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def write_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray,
              colors: np.ndarray | None = None, normals: np.ndarray | None = None,
              uvs: np.ndarray | None = None, texture_name: str | None = None) -> tuple[Path, Path]:
    """Write OBJ plus MTL. Vertex colors use the widely supported OBJ extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = path.with_suffix('.mtl')
    lines = [f"mtllib {mtl_path.name}", "o SplatForgeMesh"]
    for i, vertex in enumerate(np.asarray(vertices)):
        suffix = ""
        if colors is not None:
            rgb = np.clip(colors[i], 0, 1)
            suffix = f" {rgb[0]:.7g} {rgb[1]:.7g} {rgb[2]:.7g}"
        lines.append("v " + " ".join(f"{v:.9g}" for v in vertex) + suffix)
    if uvs is not None:
        lines.extend("vt " + " ".join(f"{v:.9g}" for v in uv) for uv in uvs)
    if normals is not None:
        lines.extend("vn " + " ".join(f"{v:.9g}" for v in normal) for normal in normals)
    lines.append("usemtl SplatForgeMaterial")
    for face in np.asarray(faces, dtype=np.int64):
        idx = face + 1
        if uvs is not None and normals is not None:
            refs = [f"{i}/{i}/{i}" for i in idx]
        elif uvs is not None:
            refs = [f"{i}/{i}" for i in idx]
        elif normals is not None:
            refs = [f"{i}//{i}" for i in idx]
        else:
            refs = [str(i) for i in idx]
        lines.append("f " + " ".join(refs))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mtl_text = "newmtl SplatForgeMaterial\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
    if texture_name:
        mtl_text += f"map_Kd {texture_name}\n"
    mtl_path.write_text(mtl_text, encoding="utf-8")
    return path, mtl_path


def write_fbx(path: str | Path, vertices: np.ndarray, faces: np.ndarray,
              colors: np.ndarray | None = None, normals: np.ndarray | None = None) -> Path:
    """Write a self-contained ASCII FBX 7.4 geometry document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float64).reshape(-1)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    polygon = np.column_stack((f[:, :2], f[:, 2] * -1 - 1)).reshape(-1)
    def arr(values): return ",".join(f"{float(x):.9g}" for x in values)
    blocks = [
        "; FBX 7.4.0 project file", "FBXHeaderExtension:  { FBXHeaderVersion: 1003 FBXVersion: 7400 }",
        "GlobalSettings:  { Version: 1000 }", "Definitions:  { Version: 100 Count: 2 ObjectType: \"Geometry\" { Count: 1 } ObjectType: \"Model\" { Count: 1 } }",
        "Objects:  {", f' Geometry: 100000, "Geometry::SplatForgeMesh", "Mesh" {{',
        f'  Vertices: *{len(v)} {{ a: {arr(v)} }}',
        f'  PolygonVertexIndex: *{len(polygon)} {{ a: {arr(polygon)} }}',
    ]
    if normals is not None:
        n = np.asarray(normals, dtype=np.float64).reshape(-1)
        blocks += [f'  LayerElementNormal: 0 {{ Version: 101 Name: "Normals" MappingInformationType: "ByVertice" ReferenceInformationType: "Direct" Normals: *{len(n)} {{ a: {arr(n)} }} }}']
    if colors is not None:
        c = np.asarray(colors, dtype=np.float64)
        rgba = np.column_stack((np.clip(c, 0, 1), np.ones(len(c)))).reshape(-1)
        blocks += [f'  LayerElementColor: 0 {{ Version: 101 Name: "Color" MappingInformationType: "ByVertice" ReferenceInformationType: "Direct" Colors: *{len(rgba)} {{ a: {arr(rgba)} }} }}']
    blocks += ['  Layer: 0 { Version: 1000 }', ' }',
               ' Model: 100001, "Model::SplatForgeMesh", "Mesh" { Version: 232 }',
               '}', 'Connections: { C: "OO",100000,100001 }', '']
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path
