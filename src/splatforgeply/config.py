"""Global configuration and conversion options."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversionOptions:
    """Parameters controlling the PLY → GLB conversion pipeline.

    Attributes:
        mode: ``"vertex"`` for per-vertex colors, ``"bake"`` for a texture
            atlas (not yet implemented; coming in Week 4).
        voxel_resolution: Edge length of the density volume. Higher values
            capture more detail but use O(res³) memory and time.
        texture_size: Atlas size in pixels, only used in bake mode.
        smooth_sigma: Gaussian blur applied to the density field before
            meshing. Higher values close more gaps but lose fine detail.
        level_fraction: Isovalue as a fraction of the maximum density.
            Lower values make the surface expand outward; higher values
            pull it inward.
    """

    mode: str = "vertex"
    voxel_resolution: int = 128
    texture_size: int = 1024
    smooth_sigma: float = 1.0
    level_fraction: float = 0.15