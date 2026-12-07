"""glTF 2.0 PBR material construction."""

from __future__ import annotations


def textured_material(texture_index: int) -> dict:
    """A PBR material that samples the given texture as base color."""
    return {
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": texture_index},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.9,
        },
        "doubleSided": True,
    }


def vertex_color_material() -> dict:
    """A material that lets ``COLOR_0`` pass through unmodified."""
    return {
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.9,
        },
        "doubleSided": True,
    }