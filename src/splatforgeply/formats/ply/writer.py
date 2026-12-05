"""Minimal PLY writer used for round-trip tests and debugging.

Only writes binary little-endian with ``float`` positions and ``uchar`` RGB,
which is the smallest valid representation and sufficient for testing the
reader end-to-end.
"""

from __future__ import annotations

import numpy as np

from splatforgeply.exceptions import PLYError


def write_ply_binary(
    path: str,
    positions: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Write a binary little-endian PLY file.

    Args:
        path: Output file path.
        positions: ``(N, 3)`` float array of vertex positions.
        colors: ``(N, 3)`` float array in ``[0, 1]``, written as ``uchar``.

    Raises:
        PLYError: If the input arrays have invalid shapes.
    """
    positions = np.asarray(positions, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise PLYError(f"positions must be (N, 3), got {positions.shape}")
    if colors.shape != positions.shape:
        raise PLYError(f"colors must match positions, got {colors.shape}")

    n = positions.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    data = np.empty(n, dtype=dtype)
    data["x"] = positions[:, 0]
    data["y"] = positions[:, 1]
    data["z"] = positions[:, 2]
    quantized = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    data["red"] = quantized[:, 0]
    data["green"] = quantized[:, 1]
    data["blue"] = quantized[:, 2]

    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())