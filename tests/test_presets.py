"""Unit tests for the preset loader."""

from __future__ import annotations

import pytest

from splatforgeply.exceptions import PresetError
from splatforgeply.presets import load_preset


def test_load_fast_preset():
    data = load_preset("fast")
    assert data["mode"] == "vertex"
    assert data["voxel_resolution"] == 64


def test_load_balanced_preset():
    data = load_preset("balanced")
    assert data["mode"] == "bake"
    assert data["texture_size"] == 4096


def test_load_high_quality_preset():
    data = load_preset("high_quality")
    assert data["voxel_resolution"] == 192


def test_invalid_preset_name():
    with pytest.raises(PresetError, match="not found"):
        load_preset("super_ultra_mega_quality")


def test_corrupt_preset(tmp_path):
    # Write a malformed JSON file to a temp directory
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{invalid json")

    with pytest.raises(PresetError, match="Invalid JSON"):
        load_preset("corrupt", preset_dir=tmp_path)


def test_custom_preset_dir(tmp_path):
    # Write a valid custom preset
    custom = tmp_path / "my_custom.json"
    custom.write_text('{"voxel_resolution": 42, "mode": "vertex"}')

    data = load_preset("my_custom", preset_dir=tmp_path)
    assert data["voxel_resolution"] == 42
    assert data["mode"] == "vertex"