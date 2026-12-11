"""PNG chunk framing primitives.

Every PNG chunk has the form::

    length (4 bytes, big-endian)
    type   (4 ASCII bytes)
    data   (length bytes)
    crc    (4 bytes, big-endian, over type + data)
"""

from __future__ import annotations

import struct
import zlib

IHDR = b"IHDR"
IDAT = b"IDAT"
IEND = b"IEND"

#: PNG color-type code for RGBA (8 bits per channel).
COLOR_TYPE_RGBA = 6


def build_chunk(tag: bytes, data: bytes) -> bytes:
    """Wrap ``data`` in a complete PNG chunk with a correct CRC."""
    if len(tag) != 4:
        raise ValueError(f"chunk tag must be 4 bytes, got {len(tag)}")

    # Compute the CRC in two passes over the tag and data, avoiding the
    # ``tag + data`` intermediate copy.
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF

    return b"".join([
        struct.pack(">I", len(data)),
        tag,
        data,
        struct.pack(">I", crc),
    ])


def build_ihdr(width: int, height: int) -> bytes:
    """Return a chunk payload for an 8-bit RGBA image."""
    payload = struct.pack(
        ">IIBBBBB",
        width, height,
        8,                     # bit depth
        COLOR_TYPE_RGBA,       # color type
        0,                     # compression method (deflate)
        0,                     # filter method (adaptive)
        0,                     # interlace method (none)
    )
    return build_chunk(IHDR, payload)