"""Global configuration and conversion options."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversionOptions:
    """Parameters controlling the PLY → GLB conversion pipeline."""

    mode: str = "vertex"
    voxel_resolution: int = 128
    texture_size: int = 1024
    smooth_sigma: float = 1.0
    level_fraction: float = 0.15
    mesh_smoothing: int = 10
    
    rotation_x: float = 0.0
    rotation_y: float = 0.0
    rotation_z: float = 0.0
    
    bake_lighting: bool = False
    device: str = "auto"