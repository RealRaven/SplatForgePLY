"""Uniform grid hash for fast nearest-neighbor queries.

Splats are bucketed into a regular 3D grid. To find the nearest splat to a
query point, we look at the 3×3×3 block of cells centered on the query's
cell, and if that fails, the 7×7×7 block, and if that fails, we do a full
brute-force scan. In practice, the 3×3×3 fast path succeeds for almost every
query, giving O(1) per-lookup after O(N) build.

Cell size is estimated from a random sample of the points by taking the
median nearest-neighbor distance within the sample and multiplying by 2.
Doubling ensures that nearby points tend to fall in adjacent cells, so the
3×3×3 neighborhood covers more than just the query cell.
"""

from __future__ import annotations

import numpy as np

_DEFAULT_SAMPLE = 500
_CELL_SIZE_FACTOR = 2.0
_RADII = (1, 2, 4)  # expanding search radii (in cells) before brute force


class HashGrid:
    """Uniform grid hash for 3D point nearest-neighbor queries.

    Args:
        points: ``(N, 3)`` array of point positions.
        cell_size: Optional explicit cell size. If omitted, estimated from
            the point distribution.

    Raises:
        ValueError: If ``points`` is not a 2D array with shape ``(N, 3)``.
    """

    def __init__(
        self,
        points: np.ndarray,
        cell_size: float | None = None,
    ) -> None:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"points must have shape (N, 3), got {points.shape}"
            )

        self.points = points
        self._origin = (
            points.min(axis=0) if len(points) else np.zeros(3, dtype=np.float64)
        )
        self._cell_size = (
            float(cell_size) if cell_size is not None else self._estimate_cell_size()
        )
        if self._cell_size <= 0 or not np.isfinite(self._cell_size):
            self._cell_size = 1.0
        self._grid = self._build_grid()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def cell_size(self) -> float:
        """The cell size used by this grid."""
        return self._cell_size

    def query_nearest(self, point: np.ndarray) -> int:
        """Return the index of the point nearest to ``point``.

        Raises:
            ValueError: If the grid is empty.
        """
        if len(self.points) == 0:
            raise ValueError("Cannot query an empty HashGrid")

        p = np.asarray(point, dtype=np.float64)
        if p.shape != (3,):
            raise ValueError(f"point must have shape (3,), got {p.shape}")

        key = self._cell_of(p)
        for radius in _RADII:
            candidates = self._gather(key, radius)
            if candidates:
                return self._nearest_among(candidates, p)

        # Fall back to a full scan for queries far outside the point extent.
        diff = self.points - p
        return int(np.argmin((diff * diff).sum(axis=1)))

    def query_nearest_batch(self, points: np.ndarray) -> np.ndarray:
        """Return the nearest point index for each query in ``points``.

        Returns:
            ``(M,)`` int64 array of nearest-point indices.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"points must have shape (M, 3), got {points.shape}"
            )
        out = np.empty(len(points), dtype=np.int64)
        for i, p in enumerate(points):
            out[i] = self.query_nearest(p)
        return out

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _estimate_cell_size(self) -> float:
        n = len(self.points)
        if n <= 1:
            return 1.0

        m = min(n, _DEFAULT_SAMPLE)
        rng = np.random.default_rng(0)
        if m < n:
            idx = rng.choice(n, m, replace=False)
        else:
            idx = np.arange(n)
        sample = self.points[idx]

        diff = sample[:, None, :] - sample[None, :, :]
        dist = np.sqrt((diff * diff).sum(axis=-1))
        np.fill_diagonal(dist, np.inf)
        nn = dist.min(axis=1)
        median_nn = float(np.median(nn))

        if not np.isfinite(median_nn) or median_nn <= 0:
            # All-identical or degenerate distribution — fall back to
            # bbox-volume heuristic so the grid is still useful.
            extent = self.points.max(axis=0) - self.points.min(axis=0)
            volume = float(np.prod(np.maximum(extent, 1e-6)))
            return max((volume / n) ** (1.0 / 3.0), 1e-6)

        return median_nn * _CELL_SIZE_FACTOR

    def _cell_of(self, point: np.ndarray) -> tuple[int, int, int]:
        return tuple(
            int(v) for v in np.floor((point - self._origin) / self._cell_size)
        )

    def _build_grid(self) -> dict[tuple[int, int, int], list[int]]:
        if len(self.points) == 0:
            return {}
        keys = np.floor((self.points - self._origin) / self._cell_size).astype(np.int64)
        grid: dict[tuple[int, int, int], list[int]] = {}
        for i, k in enumerate(map(tuple, keys)):
            grid.setdefault(k, []).append(i)
        return grid

    def _gather(
        self, key: tuple[int, int, int], radius: int
    ) -> list[int]:
        cx, cy, cz = key
        out: list[int] = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    cell = self._grid.get((cx + dx, cy + dy, cz + dz))
                    if cell is not None:
                        out.extend(cell)
        return out

    def _nearest_among(self, candidates: list[int], point: np.ndarray) -> int:
        idx = np.asarray(candidates, dtype=np.int64)
        diff = self.points[idx] - point
        return int(idx[int(np.argmin((diff * diff).sum(axis=1)))])