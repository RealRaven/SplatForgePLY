"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic random generator for reproducible test data."""
    return np.random.default_rng(seed=42)


@pytest.fixture
def small_cloud(rng):
    """100 random positions and colors."""
    positions = rng.uniform(-1.0, 1.0, size=(100, 3))
    colors = rng.uniform(0.0, 1.0, size=(100, 3)).astype(np.float32)
    return positions, colors