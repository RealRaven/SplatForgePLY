"""SplatForgePLY — from-scratch PLY → GLB converter for Gaussian Splatting.

This package reimplements every parsing, meshing, UV-wrapping, PNG-encoding,
and glTF-writing step from scratch. The only external runtime dependency is
``numpy``.
"""

from splatforgeply.config import ConversionOptions
from splatforgeply.core.pipeline import convert
from splatforgeply.exceptions import (
    GLTFError,
    PipelineError,
    PLYError,
    PNGError,
    PresetError,
    SplatForgeError,
)
from splatforgeply.formats.ply import read_ply
from splatforgeply.version import __version__

__all__ = [
    "__version__",
    "convert",
    "read_ply",
    "ConversionOptions",
    "SplatForgeError",
    "PLYError",
    "GLTFError",
    "PNGError",
    "PipelineError",
    "PresetError",
]
