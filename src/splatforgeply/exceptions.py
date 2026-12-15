"""Custom exception hierarchy for SplatForgePLY."""


class SplatForgeError(Exception):
    """Base exception for all SplatForgePLY errors."""


class PLYError(SplatForgeError):
    """Raised for PLY parsing or writing errors."""


class GLTFError(SplatForgeError):
    """Raised for glTF/GLB serialization errors."""


class PNGError(SplatForgeError):
    """Raised for PNG encoding errors."""


class PipelineError(SplatForgeError):
    """Raised for pipeline orchestration errors."""


class PresetError(SplatForgeError):
    """Raised for preset loading or validation errors."""