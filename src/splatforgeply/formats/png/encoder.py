"""Encode an RGBA numpy array to PNG bytes — no Pillow, no external codecs.

Uses filter type 0 (None) on every scanline, which keeps the implementation
trivial while still producing fully valid PNGs. The tradeoff is a slightly
larger file than one produced by a filtering encoder; for texture atlases
(already highly redundant) this is negligible.
"""

from __future__ import annotations

import zlib

import numpy as np

from splatforgeply.exceptions import PNGError
from splatforgeply.formats.png.chunks import (
    IDAT,
    IEND,
    build_chunk,
    build_ihdr,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_FILTER_NONE = 0


def encode_png(rgba: np.ndarray) -> bytes:
    """Encode a ``(H, W, 4) uint8`` array to a complete PNG file.

    Raises:
        PNGError: If the input has the wrong shape or dtype.
    """
    rgba = np.asarray(rgba)
    if rgba.dtype != np.uint8:
        raise PNGError(f"expected uint8 array, got {rgba.dtype}")
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise PNGError(f"expected (H, W, 4) array, got {rgba.shape}")

    height, width = rgba.shape[:2]

    # Prepend a filter byte (None) to every scanline, then zlib-compress.
    filtered = np.empty((height, width * 4 + 1), dtype=np.uint8)
    filtered[:, 0] = _FILTER_NONE
    filtered[:, 1:] = rgba.reshape(height, width * 4)

    # Pass the numpy buffer to zlib directly (buffer protocol). Avoids a
    # full-size ``.tobytes()`` copy that would otherwise sit next to
    # ``filtered`` while compression runs.
    compressed = zlib.compress(memoryview(filtered), level=9)

    # ``b"".join`` pre-allocates the exact total length and copies each
    # chunk in once. Plain ``+`` concatenation creates three temporaries.
    return b"".join([
        _PNG_SIGNATURE,
        build_ihdr(width, height),
        build_chunk(IDAT, compressed),
        build_chunk(IEND, b""),
    ])