"""PLY reader with complete Gaussian Splatting attribute decoding.

``read_ply()`` keeps the original backward-compatible interface and returns
``(positions, colors)``.  New reconstruction code should use
``read_gaussians()``, which also decodes opacity, anisotropic scale, and
rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from splatforgeply.exceptions import PLYError
from splatforgeply.formats.ply.header import PLYHeader, parse_header
from splatforgeply.formats.ply.properties import (
    PLY_TYPE_TABLE,
    numpy_dtype,
    sh_dc_to_rgb,
)

_HEADER_END_MARKERS = (b"end_header\r\n", b"end_header\n")
_MAX_EXPONENT = 80.0


@dataclass
class GaussianSplat:
    """Decoded Gaussian primitive set.

    Attributes:
        positions: ``(N, 3)`` Gaussian centers.
        colors: ``(N, 3)`` sRGB/display RGB colors in ``[0, 1]``.
        opacity: ``(N,)`` opacity values in ``[0, 1]``.
        scales: ``(N, 3)`` physical standard deviations, not log-scales.
        rotations: ``(N, 4)`` normalized quaternions in ``[w, x, y, z]`` order.
        has_gaussian_attributes: True when covariance/opacity properties were
            present in the source PLY.
    """

    positions: np.ndarray
    colors: np.ndarray
    opacity: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    has_gaussian_attributes: bool = False

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.colors = np.asarray(self.colors, dtype=np.float32)
        self.opacity = np.asarray(self.opacity, dtype=np.float64)
        self.scales = np.asarray(self.scales, dtype=np.float64)
        self.rotations = np.asarray(self.rotations, dtype=np.float64)

        n = len(self.positions)
        shapes = {
            "colors": self.colors.shape,
            "opacity": self.opacity.shape,
            "scales": self.scales.shape,
            "rotations": self.rotations.shape,
        }
        expected = {
            "colors": (n, 3),
            "opacity": (n,),
            "scales": (n, 3),
            "rotations": (n, 4),
        }
        for name, shape in shapes.items():
            if shape != expected[name]:
                raise PLYError(
                    f"GaussianSplat.{name} must have shape "
                    f"{expected[name]}, got {shape}"
                )


def read_ply(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible PLY reader returning only positions and colors."""
    gaussians = read_gaussians(path)
    return gaussians.positions, gaussians.colors


def read_gaussians(path: str) -> GaussianSplat:
    """Read positions, colors, opacity, scales, and rotations from a PLY."""
    with open(path, "rb") as f:
        raw = f.read()

    header, body_offset = _split_header(raw)

    if header.format == "ascii":
        columns = _read_ascii_columns(raw, body_offset, header)
    elif header.format == "binary_little_endian":
        columns = _read_binary_columns(raw, body_offset, header, "<")
    elif header.format == "binary_big_endian":
        columns = _read_binary_columns(raw, body_offset, header, ">")
    else:
        raise PLYError(f"Unsupported PLY format: {header.format!r}")

    return _extract_gaussians(columns)


def _split_header(raw: bytes) -> tuple[PLYHeader, int]:
    for marker in _HEADER_END_MARKERS:
        idx = raw.find(marker)
        if idx >= 0:
            text = raw[:idx].decode("ascii", errors="replace")
            return parse_header(text.strip().splitlines()), idx + len(marker)
    raise PLYError("Missing end_header marker")


def _read_ascii_columns(
    raw: bytes, offset: int, header: PLYHeader
) -> dict[str, np.ndarray]:
    lines = raw[offset:].decode("ascii", errors="strict").splitlines()
    row = 0

    for element in header.elements:
        if element.name != "vertex":
            row += element.count
            continue

        if any(p.is_list for p in element.properties):
            raise PLYError("List properties on 'vertex' are not supported")

        names = [p.name for p in element.properties]
        data = np.empty((element.count, len(names)), dtype=np.float64)

        for i in range(element.count):
            try:
                values = lines[row + i].split()
                data[i] = [float(v) for v in values[: len(names)]]
            except (IndexError, ValueError) as exc:
                raise PLYError(
                    f"Malformed ASCII vertex row at line {row + i + 1}"
                ) from exc

        return {name: data[:, i] for i, name in enumerate(names)}

    raise PLYError("PLY file has no 'vertex' element")


def _read_binary_columns(
    raw: bytes, offset: int, header: PLYHeader, endian: str
) -> dict[str, np.ndarray]:
    for element in header.elements:
        if element.name != "vertex":
            offset = _skip_element(offset, element)
            continue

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

        return {name: structured[name] for name in dtype.names or ()}

    raise PLYError("PLY file has no 'vertex' element")


def _skip_element(offset: int, element) -> int:
    if any(p.is_list for p in element.properties):
        raise PLYError(
            f"Cannot skip element '{element.name}' containing list properties"
        )
    row_size = sum(PLY_TYPE_TABLE[p.data_type][1] for p in element.properties)
    return offset + row_size * element.count


def _extract_vertex(
    columns: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    for required in ("x", "y", "z"):
        if required not in columns:
            raise PLYError(f"Vertex element missing '{required}' property")

    positions = np.stack(
        [columns["x"], columns["y"], columns["z"]], axis=1
    ).astype(np.float64, copy=False)
    colors = _extract_colors(columns, len(positions))
    return positions, colors


def _extract_colors(
    columns: dict[str, np.ndarray], count: int
) -> np.ndarray:
    if all(k in columns for k in ("red", "green", "blue")):
        rgb = np.stack(
            [columns["red"], columns["green"], columns["blue"]], axis=1
        ).astype(np.float64, copy=False)
        if rgb.size and rgb.max() > 1.001:
            rgb /= 255.0
        return np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)

    if all(k in columns for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        dc = np.stack(
            [columns["f_dc_0"], columns["f_dc_1"], columns["f_dc_2"]],
            axis=1,
        ).astype(np.float64, copy=False)
        return sh_dc_to_rgb(dc).astype(np.float32, copy=False)

    return np.ones((count, 3), dtype=np.float32)


def _decode_scale(scale_log: np.ndarray) -> np.ndarray:
    """Decode 3DGS logarithmic scale with overflow protection."""
    safe_log = np.clip(
        np.asarray(scale_log, dtype=np.float64),
        -_MAX_EXPONENT,
        _MAX_EXPONENT,
    )
    return np.exp(safe_log)


def _decode_opacity(opacity_logit: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x = np.asarray(opacity_logit, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    positive = x >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def _normalize_quaternions(rotations: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    out = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (len(rotations), 1))
    out[valid] = rotations[valid] / norms[valid]
    return out


def _default_scales(positions: np.ndarray) -> np.ndarray:
    """Estimate a conservative point spacing for ordinary color-only PLYs."""
    count = len(positions)
    if count == 0:
        return np.ones((0, 3), dtype=np.float64)

    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    extent = maxs - mins
    volume = max(float(np.prod(np.maximum(extent, 0.0))), 1e-12)
    spacing = (volume / count) ** (1.0 / 3.0)
    scale = max(spacing * 0.35, 1e-6)
    return np.full((count, 3), scale, dtype=np.float64)


def _extract_gaussians(columns: dict[str, np.ndarray]) -> GaussianSplat:
    positions, colors = _extract_vertex(columns)
    count = len(positions)

    has_scales = all(k in columns for k in ("scale_0", "scale_1", "scale_2"))
    has_rotations = all(
        k in columns for k in ("rot_0", "rot_1", "rot_2", "rot_3")
    )
    has_opacity = "opacity" in columns

    if has_scales:
        scales = _decode_scale(
            np.stack(
                [columns["scale_0"], columns["scale_1"], columns["scale_2"]],
                axis=1,
            )
        )
    else:
        scales = _default_scales(positions)

    if has_rotations:
        rotations = _normalize_quaternions(
            np.stack(
                [
                    columns["rot_0"],
                    columns["rot_1"],
                    columns["rot_2"],
                    columns["rot_3"],
                ],
                axis=1,
            ).astype(np.float64, copy=False)
        )
    else:
        rotations = np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]]), (count, 1)
        ).astype(np.float64)

    if has_opacity:
        opacity = _decode_opacity(columns["opacity"])
    else:
        opacity = np.ones(count, dtype=np.float64)

    return GaussianSplat(
        positions=positions,
        colors=colors,
        opacity=np.clip(opacity, 0.0, 1.0),
        scales=np.maximum(scales, 1e-8),
        rotations=rotations,
        has_gaussian_attributes=has_scales and has_rotations and has_opacity,
    )