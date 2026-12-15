"""Tests for the UI's power-of-two texture-resolution control."""

from __future__ import annotations

import pytest

from splatforgeply.ui.texture_scale import (
    TEXTURE_SIZES,
    format_texture_size,
    texture_level_from_size,
    texture_size_from_level,
)


def test_texture_sizes_double_at_every_step():
    assert TEXTURE_SIZES == (
        128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
    )
    assert all(
        right == left * 2
        for left, right in zip(TEXTURE_SIZES, TEXTURE_SIZES[1:])
    )


@pytest.mark.parametrize("level, expected", list(enumerate(TEXTURE_SIZES)))
def test_texture_size_from_level(level: int, expected: int):
    assert texture_size_from_level(level) == expected


@pytest.mark.parametrize("size, expected", list(enumerate(TEXTURE_SIZES)))
def test_texture_level_round_trip(size: int, expected: int):
    assert texture_level_from_size(expected) == size


def test_texture_level_is_clamped_and_rounded():
    assert texture_size_from_level(-3) == 128
    assert texture_size_from_level(99) == 32768
    assert texture_size_from_level(4.6) == 4096


def test_unsupported_texture_size_is_rejected():
    with pytest.raises(ValueError, match="Unsupported texture size"):
        texture_level_from_size(3000)


def test_texture_size_formatting():
    assert format_texture_size(512) == "512 px"
    assert format_texture_size(32768) == "32,768 px  ·  32K"
