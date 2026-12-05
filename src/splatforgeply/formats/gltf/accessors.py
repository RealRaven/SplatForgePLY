"""glTF 2.0 accessor construction.

An *accessor* describes how to interpret a slice of binary data as a typed
array (``VEC3`` of floats, ``SCALAR`` of uint32, etc.). Every attribute we
write (POSITION, TEXCOORD_0, COLOR_0, indices) gets its own accessor.
"""

from __future__ import annotations

from typing import Sequence

# glTF component type enum values (see spec §3.6.2.2)
FLOAT = 5126
UNSIGNED_INT = 5125
UNSIGNED_SHORT = 5123
UNSIGNED_BYTE = 5121

# Accessor type strings
TYPE_SCALAR = "SCALAR"
TYPE_VEC2 = "VEC2"
TYPE_VEC3 = "VEC3"
TYPE_VEC4 = "VEC4"


def make_accessor(
    buffer_view: int,
    component_type: int,
    count: int,
    type_: str,
    *,
    min_value: Sequence[float] | None = None,
    max_value: Sequence[float] | None = None,
) -> dict:
    """Build an accessor dictionary ready to append to ``gltf['accessors']``."""
    acc: dict = {
        "bufferView": buffer_view,
        "componentType": component_type,
        "count": count,
        "type": type_,
    }
    if min_value is not None:
        acc["min"] = [float(v) for v in min_value]
    if max_value is not None:
        acc["max"] = [float(v) for v in max_value]
    return acc