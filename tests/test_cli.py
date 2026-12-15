"""Tests for the command-line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "splatforgeply", "--help"],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert "Convert 3D Gaussian Splatting" in result.stdout


def test_cli_version():
    result = subprocess.run(
        [sys.executable, "-m", "splatforgeply", "--version"],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "SplatForgePLY" in result.stdout


def test_cli_missing_file(tmp_path: Path):
    missing = tmp_path / "does_not_exist.ply"
    result = subprocess.run(
        [sys.executable, "-m", "splatforgeply", str(missing)],
        capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "not found" in result.stderr