"""glTF 2.0 PBR material construction."""

from __future__ import annotations


def textured_material(texture_index: int) -> dict:
    """An unlit material that samples the given texture."""
    return {
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": texture_index},
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
        },
        "doubleSided": True,
        "extensions": {"KHR_materials_unlit": {}},
    }


def vertex_color_material() -> dict:
    """An unlit material that lets COLOR_0 pass through."""
    return {
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
        },
        "doubleSided": True,
        "extensions": {"KHR_materials_unlit": {}},
    }