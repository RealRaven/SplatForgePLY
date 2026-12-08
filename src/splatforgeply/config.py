"""Global configuration and conversion options."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversionOptions:
    """Parameters controlling the PLY to GLB conversion pipeline."""

    # Output
    mode: str = "vertex"          # "vertex" or "bake"
    texture_size: int = 1024

    # Gaussian-aware reconstruction
    voxel_resolution: int = 384
    support_sigma: float = 3.0
    opacity_threshold: float = 0.05
    smooth_sigma: float = 0.0

    # Legacy fractional threshold for position-only PLY compatibility.
    # Gaussian PLYs use the absolute opacity_threshold above.
    level_fraction: float | None = None

    # Mesh cleanup and shape-preserving smoothing
    min_face_ratio: float = 0.002
    mesh_smoothing: int = 1

    # User transform, in degrees
    rotation_x: float = 0.0
    rotation_y: float = 0.0
    rotation_z: float = 0.0

    bake_lighting: bool = False
    device: str = "auto"