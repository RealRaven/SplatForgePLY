"""PLY scalar type table and color conversions."""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PLYError

#: Maps a PLY type name to ``(numpy character code, byte size)``.
#: Aliases per the PLY spec are listed in the ``PLY_TYPE_ALIASES`` set.
PLY_TYPE_TABLE: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

#: Standard 0th-order spherical-harmonics coefficient used by 3DGS to encode
#: per-Gaussian display RGB as SH DC. The decoded values are gamma-space
#: (sRGB/display-referred), not linear-light RGB.
SH_C0: float = 0.28209479177387814


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB/display-encoded RGB values to linear-light RGB.

    glTF ``COLOR_0`` vertex attributes are linear multipliers, while glTF
    base-color PNG textures are stored in sRGB. Keep source colors in sRGB
    until the export branch is known, then convert only the vertex-color path.
    """
    values = np.asarray(rgb, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise PLYError("RGB colors contain NaN or infinite values")
    values = np.clip(values, 0.0, 1.0)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32, copy=False)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Convert linear-light RGB values to sRGB/display-encoded RGB."""
    values = np.asarray(rgb, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise PLYError("RGB colors contain NaN or infinite values")
    values = np.clip(values, 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    ).astype(np.float32, copy=False)


def numpy_dtype(data_type: str, endian: str = "<") -> np.dtype:
    """Return a numpy dtype for a PLY scalar type name.

    Args:
        data_type: PLY type name (e.g. ``"float"``).
        endian: ``"<"`` for little-endian, ``">"`` for big-endian.

    Raises:
        PLYError: If the type name is unknown.
    """
    entry = PLY_TYPE_TABLE.get(data_type)
    if entry is None:
        raise PLYError(f"Unknown PLY scalar type: {data_type!r}")
    return np.dtype(endian + entry[0])


def sh_dc_to_rgb(dc: np.ndarray) -> np.ndarray:
    """Convert 3DGS spherical-harmonics DC coefficients to sRGB RGB.

    The 3DGS reference implementation stores unnormalized color as SH DC
    coefficients and recovers RGB via ``0.5 + SH_C0 * dc``.

    Args:
        dc: Array of shape ``(..., 3)`` with SH DC coefficients.

    Returns:
        Gamma-space/display-encoded RGB values in ``[0, 1]``. Convert with
        :func:`srgb_to_linear` when writing glTF ``COLOR_0`` attributes.
    """
    rgb = 0.5 + SH_C0 * dc
    return np.clip(rgb, 0.0, 1.0)