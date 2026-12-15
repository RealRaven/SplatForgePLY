"""Discrete power-of-two texture-size helpers for the GUI."""

from __future__ import annotations

TEXTURE_SIZE_MIN = 128
TEXTURE_SIZE_MAX = 32768
TEXTURE_SIZE_LEVELS = 8
TEXTURE_SIZES = tuple(TEXTURE_SIZE_MIN << level for level in range(TEXTURE_SIZE_LEVELS + 1))


def texture_size_from_level(level: float | int) -> int:
    """Return a supported texture size for a discrete slider level.

    Level 0 maps to 128px and each subsequent level doubles the texture size.
    Values are rounded and clamped so the result is always one of the nine
    supported power-of-two sizes.
    """
    index = max(0, min(TEXTURE_SIZE_LEVELS, int(round(float(level)))))
    return TEXTURE_SIZE_MIN << index


def texture_level_from_size(size: int) -> int:
    """Return the slider level for an exact supported texture size."""
    try:
        index = TEXTURE_SIZES.index(int(size))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported texture size {size!r}; choose one of {TEXTURE_SIZES}."
        ) from exc
    return index


def format_texture_size(size: int) -> str:
    """Format a texture size for the settings panel."""
    size = int(size)
    if size >= 1024 and size % 1024 == 0:
        return f"{size:,} px  ·  {size // 1024}K"
    return f"{size:,} px"
