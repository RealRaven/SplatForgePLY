"""From-scratch glTF 2.0 binary (.glb) writer.

Produces a single-mesh, single-material GLB. Two output shapes are supported:

- **Textured**: ``uvs`` + ``texture_png`` → material with a baseColorTexture
- **Vertex-colored**: ``vertex_colors`` → material with white baseColorFactor
  so ``COLOR_0`` passes through

If both ``texture_png`` and ``vertex_colors`` are supplied, the texture wins
(matching the pipeline's behavior).
"""

from __future__ import annotations

import io
import json
import os
import struct
from typing import Optional

import numpy as np

from splatforgeply.exceptions import GLTFError
from splatforgeply.formats.gltf.accessors import (
    FLOAT,
    TYPE_SCALAR,
    TYPE_VEC2,
    TYPE_VEC3,
    TYPE_VEC4,
    UNSIGNED_INT,
    make_accessor,
)
from splatforgeply.formats.gltf.buffer_views import (
    TARGET_ARRAY_BUFFER,
    TARGET_ELEMENT_ARRAY_BUFFER,
    BufferBuilder,
)
from splatforgeply.formats.gltf.materials import (
    textured_material,
    vertex_color_material,
)

_MAGIC = b"glTF"
_VERSION = 2
_JSON_CHUNK_TYPE = b"JSON"
_BIN_CHUNK_TYPE = b"BIN\x00"

_SAMPLER_MAG_LINEAR = 9729
# Do not request mipmaps for packed UV atlases: mip generation blends
# neighboring chart colors once their padding shrinks at lower levels.
_SAMPLER_MIN_LINEAR = 9729
_SAMPLER_WRAP_CLAMP_TO_EDGE = 33071
_SAMPLER_WRAP_REPEAT = 10497


def write_glb(
    path: str | os.PathLike | io.BytesIO | None,
    positions: np.ndarray,
    faces: np.ndarray,
    *,
    normals: Optional[np.ndarray] = None,
    uvs: Optional[np.ndarray] = None,
    vertex_colors: Optional[np.ndarray] = None,
    texture_png: Optional[bytes] = None,
) -> bytes:
    """Write a GLB file containing a single triangle mesh.

    Args:
        path: Output path, file-like object, or ``None``. When ``None`` no
            file is written and the assembled GLB bytes are returned directly.
            When a path or buffer is given, they receive the same bytes the
            function returns, so callers no longer need a separate
            ``BytesIO``/``getvalue`` round trip.
        positions: ``(N, 3)`` vertex positions.
        faces: ``(M, 3)`` triangle indices into ``positions``.
        uvs: Optional ``(N, 2)`` UVs in bottom-left origin, ``[0, 1]`` range.
            Required if ``texture_png`` is given. Flipped to glTF's top-left
            convention inside this function.
        vertex_colors: Optional ``(N, 3)`` or ``(N, 4)`` colors in ``[0, 1]``.
            Ignored if ``texture_png`` is also provided.
        texture_png: Optional raw PNG bytes to embed as the base color texture.

    Returns:
        The assembled ``.glb`` bytes.

    Raises:
        GLTFError: If inputs are inconsistent or invalid.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise GLTFError(f"positions must be (N, 3), got {positions.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise GLTFError(f"faces must be (M, 3), got {faces.shape}")
    if faces.size and int(faces.max()) >= len(positions):
        raise GLTFError(
            f"face index {int(faces.max())} exceeds vertex count "
            f"{len(positions)}"
        )

    # Choose the appearance mode
    use_texture = texture_png is not None
    if use_texture:
        if uvs is None:
            raise GLTFError("texture_png requires uvs")
        uvs = np.ascontiguousarray(uvs, dtype=np.float32)
        if uvs.shape != (len(positions), 2):
            raise GLTFError(
                f"uvs must be ({len(positions)}, 2), got {uvs.shape}"
            )
        uvs = uvs.copy()
        uvs[:, 1] = 1.0 - uvs[:, 1]     # bottom-left → top-left
        vertex_colors = None
    elif vertex_colors is not None:
        vc = np.asarray(vertex_colors, dtype=np.float32)
        if vc.shape == (len(positions), 3):
            alpha = np.ones((len(positions), 1), dtype=np.float32)
            vc = np.concatenate([vc, alpha], axis=1)
        elif vc.shape != (len(positions), 4):
            raise GLTFError(
                f"vertex_colors must be (N, 3) or (N, 4), got {vc.shape}"
            )
        vertex_colors = np.ascontiguousarray(np.clip(vc, 0.0, 1.0))

    # ----- Binary layout -----
    buf = BufferBuilder()
    accessors: list[dict] = []
    attributes: dict[str, int] = {}

    pos_view = buf.add(positions.tobytes(), target=TARGET_ARRAY_BUFFER)
    if len(positions):
        pos_min = positions.min(axis=0).tolist()
        pos_max = positions.max(axis=0).tolist()
    else:
        pos_min = [0.0, 0.0, 0.0]
        pos_max = [0.0, 0.0, 0.0]
    accessors.append(
        make_accessor(
            pos_view, FLOAT, len(positions), TYPE_VEC3,
            min_value=pos_min, max_value=pos_max,
        )
    )
    attributes["POSITION"] = 0

    if normals is not None:
        normals = np.ascontiguousarray(normals, dtype=np.float32)
        norm_view = buf.add(normals.tobytes(), target=TARGET_ARRAY_BUFFER)
        accessors.append(make_accessor(norm_view, FLOAT, len(normals), TYPE_VEC3))
        attributes["NORMAL"] = len(accessors) - 1

    if use_texture:
        uv_view = buf.add(uvs.tobytes(), target=TARGET_ARRAY_BUFFER)
        accessors.append(make_accessor(uv_view, FLOAT, len(uvs), TYPE_VEC2))
        attributes["TEXCOORD_0"] = len(accessors) - 1

    if vertex_colors is not None:
        col_view = buf.add(vertex_colors.tobytes(), target=TARGET_ARRAY_BUFFER)
        accessors.append(
            make_accessor(col_view, FLOAT, len(vertex_colors), TYPE_VEC4)
        )
        attributes["COLOR_0"] = len(accessors) - 1

    idx_view = buf.add(
        faces.reshape(-1).tobytes(), target=TARGET_ELEMENT_ARRAY_BUFFER
    )
    accessors.append(
        make_accessor(idx_view, UNSIGNED_INT, int(faces.size), TYPE_SCALAR)
    )
    indices_accessor = len(accessors) - 1

    # Materials + textures
    extra: dict = {}
    if use_texture:
        tex_view = buf.add(texture_png)  # type: ignore[arg-type]
        extra["images"] = [{"bufferView": tex_view, "mimeType": "image/png"}]
        extra["samplers"] = [{
            "magFilter": _SAMPLER_MAG_LINEAR,
            "minFilter": _SAMPLER_MIN_LINEAR,
            "wrapS": _SAMPLER_WRAP_CLAMP_TO_EDGE,
            "wrapT": _SAMPLER_WRAP_CLAMP_TO_EDGE,
        }]
        extra["textures"] = [{"sampler": 0, "source": 0}]
        materials = [textured_material(texture_index=0)]
    else:
        materials = [vertex_color_material()]

    bin_data = buf.finalize()

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "SplatForgePLY"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": attributes,
            "indices": indices_accessor,
            "material": 0,
        }]}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buf.views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    gltf.update(extra)

    # ----- Assemble the GLB container -----
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_padding = (4 - len(json_bytes) % 4) % 4
    if json_padding:
        json_bytes = json_bytes + b" " * json_padding

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_data)

    # ``b"".join`` pre-allocates the exact total length and copies each part
    # exactly once. ``bytearray.extend(bin_data)`` would reallocate the
    # growing buffer and copy ``bin_data`` a second time before
    # ``bytes(output)`` copied it a third time.
    glb_bytes = b"".join([
        _MAGIC,
        struct.pack("<I", _VERSION),
        struct.pack("<I", total_length),
        struct.pack("<I", len(json_bytes)),
        _JSON_CHUNK_TYPE,
        json_bytes,
        struct.pack("<I", len(bin_data)),
        _BIN_CHUNK_TYPE,
        bin_data,
    ])

    if path is not None:
        if isinstance(path, (str, os.PathLike)):
            with open(path, "wb") as f:
                f.write(glb_bytes)
        else:
            path.write(glb_bytes)

    return glb_bytes