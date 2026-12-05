"""Unit tests for the from-scratch PNG encoder.

We parse the produced PNG using only the standard library to prove the
output is structurally valid — no external decoder is used.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from splatforgeply.exceptions import PNGError
from splatforgeply.formats.png import encode_png


def _parse_png(data: bytes):
    """Return a list of (tag, payload) chunks after validating CRCs."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad PNG signature"
    chunks = []
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        tag = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        crc = struct.unpack(">I", data[offset + 8 + length:offset + 12 + length])[0]
        expected = zlib.crc32(tag + payload) & 0xFFFFFFFF
        assert crc == expected, f"CRC mismatch on chunk {tag!r}"
        chunks.append((tag, payload))
        offset += 12 + length
    return chunks


def test_encode_minimal_png():
    img = np.zeros((1, 1, 4), dtype=np.uint8)
    img[0, 0] = [255, 0, 0, 255]
    chunks = _parse_png(encode_png(img))

    tags = [tag for tag, _ in chunks]
    assert tags == [b"IHDR", b"IDAT", b"IEND"]


def test_ihdr_fields():
    img = np.zeros((64, 128, 4), dtype=np.uint8)
    chunks = _parse_png(encode_png(img))
    ihdr = dict(chunks)[b"IHDR"]
    width, height, depth, ctype, comp, filt, inter = struct.unpack(
        ">IIBBBBB", ihdr
    )
    assert (width, height) == (128, 64)
    assert depth == 8
    assert ctype == 6          # RGBA
    assert (comp, filt, inter) == (0, 0, 0)


def test_idat_roundtrip():
    img = np.random.default_rng(0).integers(
        0, 256, size=(8, 8, 4), dtype=np.uint8
    )
    chunks = dict(_parse_png(encode_png(img)))
    raw = zlib.decompress(chunks[b"IDAT"])

    expected = np.zeros((8, 8 * 4 + 1), dtype=np.uint8)
    expected[:, 0] = 0                                  # filter byte None
    expected[:, 1:] = img.reshape(8, 8 * 4)
    assert raw == expected.tobytes()


def test_wrong_dtype_rejected():
    with pytest.raises(PNGError, match="uint8"):
        encode_png(np.zeros((4, 4, 4), dtype=np.float32))


def test_wrong_shape_rejected():
    with pytest.raises(PNGError, match=r"\(H, W, 4\)"):
        encode_png(np.zeros((4, 4, 3), dtype=np.uint8))


def test_wrong_ndim_rejected():
    with pytest.raises(PNGError, match=r"\(H, W, 4\)"):
        encode_png(np.zeros((4, 4), dtype=np.uint8))