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
#: per-Gaussian RGB as SH DC. Converts SH DC to linear color in ``[0, 1]``.
SH_C0: float = 0.28209479177387814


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
    """Convert 3DGS spherical-harmonics DC coefficients to linear RGB.

    The 3DGS reference implementation stores unnormalized color as SH DC
    coefficients and recovers RGB via ``0.5 + SH_C0 * dc``.

    Args:
        dc: Array of shape ``(..., 3)`` with SH DC coefficients.

    Returns:
        Array of the same shape with values clipped to ``[0, 1]``.
    """
    rgb = 0.5 + SH_C0 * dc
    return np.clip(rgb, 0.0, 1.0)