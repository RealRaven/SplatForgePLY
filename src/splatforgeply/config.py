"""Global configuration and conversion options."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversionOptions:
    """Parameters controlling the PLY to GLB conversion pipeline."""

    # Output
    mode: str = "vertex"          # "vertex" or "bake"
    device: str = "auto"          # "auto", "cpu" or "gpu"
    texture_size: int = 18432  # Only used in bake mode
    texture_blur_iterations: int = 0  # Chart-aware texture blur; zero disables it
    texture_smear_padding: int = 0  # Extra UV edge-color padding in pixels

    # Gaussian-aware reconstruction
    voxel_resolution: int = 576
    support_sigma: float = 3.0
    opacity_threshold: float = 0.05
    smooth_sigma: float = 0.0

    # Legacy fractional threshold for position-only PLY compatibility.
    # Gaussian PLYs use the absolute opacity_threshold above.
    level_fraction: float | None = 0.15

    # Mesh cleanup and shape-preserving smoothing
    min_face_ratio: float = 0.002
    mesh_smoothing: int = 50

    # Surface color denoising; zero passes disables this operation.
    color_smoothing_iterations: int = 2
    color_smoothing_strength: float = 0.45
    color_smoothing_sigma: float = 0.5

    # Export intermediate arrays, meshes, UV data, and texture atlas.
    save_pipeline_steps: bool = False

    # User transform, in degrees
    rotation_x: float = 0.0
    rotation_y: float = 0.0
    rotation_z: float = 0.0

    bake_lighting: bool = False
