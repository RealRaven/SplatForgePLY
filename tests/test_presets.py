"""Unit tests for the preset loader."""

import json
from pathlib import Path
import pytest

from splatforgeply.presets import load_preset
from splatforgeply.exceptions import PresetError


def test_load_fast_preset():
    data = load_preset("fast")
    assert data["mode"] == "vertex"
    assert data["voxel_resolution"] == 64


def test_load_balanced_preset():
    data = load_preset("balanced")
    assert data["mode"] == "bake"
    assert data["texture_size"] == 1024


def test_load_high_quality_preset():
    data = load_preset("high_quality")
    assert data["voxel_resolution"] == 192


def test_invalid_preset_name():
    with pytest.raises(PresetError, match="not found"):
        load_preset("super_ultra_mega_quality")


def test_corrupt_preset(tmp_path, monkeypatch):
    # Write a corrupt JSON file to a temporary preset dir
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{invalid json")
    
    # Monkeypatch the loader to look in tmp_path
    import splatforgeply.presets.loader as loader
    original_path = loader.Path
    
    class MockPath:
        def __init__(self, path):
            self.path = tmp_path if str(path).endswith("presets") else Path(path)
        def __truediv__(self, other):
            return Path(self.path) / other
        def exists(self):
            return True
        def open(self, *args, **kwargs):
            return open(self.path / "corrupt.json", *args, **kwargs)

    monkeypatch.setattr(loader, "Path", MockPath)
    
    with pytest.raises(PresetError, match="Invalid JSON"):
        load_preset("corrupt")