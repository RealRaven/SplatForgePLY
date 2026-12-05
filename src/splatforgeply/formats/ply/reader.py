"""From-scratch PLY reader for Gaussian Splatting files.

Supports:

- ASCII, little-endian binary, and big-endian binary formats
- Vertex properties stored as ``x``/``y``/``z`` plus either
  ``red``/``green``/``blue`` (uchar or float) or ``f_dc_0``/``f_dc_1``/``f_dc_2``
  (SH DC coefficients, as written by the 3DGS reference trainer)

Elements other than ``vertex`` that precede it are skipped, which covers
standard 3DGS exports (which only contain a ``vertex`` element). List
properties on the vertex element itself are rejected because Gaussian
Splatting never uses them.
"""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PLYError
from splatforgeply.formats.ply.header import PLYHeader, parse_header
from splatforgeply.formats.ply.properties import (
    PLY_TYPE_TABLE,
    numpy_dtype,
    sh_dc_to_rgb,
)

_HEADER_END_MARKERS = (b"end_header\r\n", b"end_header\n")


def read_ply(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a Gaussian Splatting PLY file.

    Args:
        path: Filesystem path to a ``.ply`` file.

    Returns:
        A tuple ``(positions, colors)`` where:

        - ``positions`` is ``float64`` of shape ``(N, 3)``
        - ``colors`` is ``float32`` of shape ``(N, 3)`` in ``[0, 1]``

    Raises:
        PLYError: If the file is malformed or uses an unsupported layout.
    """
    with open(path, "rb") as f:
        raw = f.read()

    header, body_offset = _split_header(raw)

    if header.format == "ascii":
        return _read_ascii(raw, body_offset, header)
    if header.format == "binary_little_endian":
        return _read_binary(raw, body_offset, header, endian="<")
    if header.format == "binary_big_endian":
        return _read_binary(raw, body_offset, header, endian=">")

    raise PLYError(f"Unsupported PLY format: {header.format!r}")


# ---------------------------------------------------------------------------
# Header boundary detection
# ---------------------------------------------------------------------------


def _split_header(raw: bytes) -> tuple[PLYHeader, int]:
    """Locate ``end_header`` and return (parsed header, body byte offset)."""
    for marker in _HEADER_END_MARKERS:
        idx = raw.find(marker)
        if idx >= 0:
            text = raw[:idx].decode("ascii", errors="replace")
            header = parse_header(text.strip().splitlines())
            return header, idx + len(marker)
    raise PLYError("Missing end_header marker")


# ---------------------------------------------------------------------------
# ASCII reader
# ---------------------------------------------------------------------------


def _read_ascii(
    raw: bytes, offset: int, header: PLYHeader
) -> tuple[np.ndarray, np.ndarray]:
    text = raw[offset:].decode("ascii", errors="strict")
    lines = text.splitlines()
    row = 0
    for element in header.elements:
        if element.name == "vertex":
            if any(p.is_list for p in element.properties):
                raise PLYError("List properties on 'vertex' are not supported")
            names = [p.name for p in element.properties]
            data = np.empty((element.count, len(names)), dtype=np.float64)
            for i in range(element.count):
                try:
                    vals = lines[row + i].split()
                    data[i] = [float(v) for v in vals[: len(names)]]
                except (IndexError, ValueError) as exc:
                    raise PLYError(
                        f"Malformed ASCII vertex row at line {row + i + 1}"
                    ) from exc
            columns = {name: data[:, i] for i, name in enumerate(names)}
            return _extract_vertex(columns)
        row += element.count
    raise PLYError("PLY file has no 'vertex' element")


# ---------------------------------------------------------------------------
# Binary reader
# ---------------------------------------------------------------------------


def _read_binary(
    raw: bytes, offset: int, header: PLYHeader, endian: str
) -> tuple[np.ndarray, np.ndarray]:
    for element in header.elements:
        if element.name == "vertex":
            return _read_vertex_binary(raw, offset, element, endian)  # type: ignore[arg-type]
        offset = _skip_element(raw, offset, element, endian)  # type: ignore[arg-type]
    raise PLYError("PLY file has no 'vertex' element")


def _skip_element(raw: bytes, offset: int, element, endian: str) -> int:
    if any(p.is_list for p in element.properties):
        raise PLYError(
            f"Cannot skip element '{element.name}' containing list properties"
        )
    row_size = sum(PLY_TYPE_TABLE[p.data_type][1] for p in element.properties)
    return offset + row_size * element.count


def _read_vertex_binary(
    raw: bytes, offset: int, element, endian: str
) -> tuple[np.ndarray, np.ndarray]:
    if any(p.is_list for p in element.properties):
        raise PLYError("List properties on 'vertex' are not supported")

    dtype = np.dtype(
        [(p.name, numpy_dtype(p.data_type, endian)) for p in element.properties]
    )
    try:
        structured = np.frombuffer(
            raw, dtype=dtype, count=element.count, offset=offset
        )
    except ValueError as exc:
        raise PLYError(f"Truncated binary body: {exc}") from exc

    columns = {name: structured[name] for name in dtype.names or ()}
    return _extract_vertex(columns)


# ---------------------------------------------------------------------------
# Shared extraction logic
# ---------------------------------------------------------------------------


def _extract_vertex(
    columns: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract positions and colors from named vertex columns."""
    for required in ("x", "y", "z"):
        if required not in columns:
            raise PLYError(f"Vertex element missing '{required}' property")

    positions = np.stack(
        [columns["x"], columns["y"], columns["z"]], axis=1
    ).astype(np.float64, copy=False)

    if all(k in columns for k in ("red", "green", "blue")):
        rgb = np.stack(
            [columns["red"], columns["green"], columns["blue"]], axis=1
        ).astype(np.float64, copy=False)
        # uchar channels are stored as ints in 0..255; floats in 0..1.
        # Guard against empty clouds — .max() has no identity there.
        if rgb.size > 0 and rgb.max() > 1.001:
            rgb = rgb / 255.0
        colors = np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)
    elif all(k in columns for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        dc = np.stack(
            [columns["f_dc_0"], columns["f_dc_1"], columns["f_dc_2"]], axis=1
        ).astype(np.float64, copy=False)
        colors = sh_dc_to_rgb(dc).astype(np.float32, copy=False)
    else:
        colors = np.ones((len(positions), 3), dtype=np.float32)

    return positions, colors