"""Abstract mesher interface.

Every mesher takes a density volume plus the geometric transform from voxel
coordinates to world coordinates, and returns triangle geometry in world
space. Concrete implementations may differ wildly (surface nets, marching
cubes, dual contouring), but they all share this contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Mesher(ABC):
    """Extract a triangle mesh from a density volume."""

    @abstractmethod
    def extract(
        self,
        density: np.ndarray,
        level: float,
        spacing: tuple[float, float, float],
        origin: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(vertices, faces)`` in world space.

        Args:
            density: ``(X, Y, Z)`` float array of density values.
            level: Isovalue at which to extract the surface.
            spacing: Voxel size along each axis.
            origin: World position of the ``(0, 0, 0)`` sample.

        Returns:
            ``vertices``: ``(V, 3)`` float64 world-space positions.
            ``faces``: ``(F, 3)`` int64 triangle indices.
        """