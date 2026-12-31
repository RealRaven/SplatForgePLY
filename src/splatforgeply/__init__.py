"""SplatForgePLY: from-scratch PLY to GLB conversion for Gaussian Splatting.

The conversion pipeline is implemented with NumPy and Python's standard
library. No separate version module is required.
"""

from splatforgeply.config import ConversionOptions
from splatforgeply.batch import convert_batch, convert_batch_to_zip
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

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "convert",
    "convert_batch",
    "convert_batch_to_zip",
    "read_ply",
    "ConversionOptions",
    "SplatForgeError",
    "PLYError",
    "GLTFError",
    "PNGError",
    "PipelineError",
    "PresetError",
]
