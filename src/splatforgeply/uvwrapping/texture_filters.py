"""Memory-conscious, UV-chart-aware texture finishing filters.

All operations use NumPy only. Blur is performed one row at a time so large
atlases do not require a second full-size RGB image in memory. Pixels are only
averaged with neighbors carrying the same UV-chart label; separate islands
therefore cannot bleed into one another.
"""

from __future__ import annotations

import numpy as np


def blur_texture_charts(
    atlas: np.ndarray,
    chart_labels: np.ndarray,
    iterations: int = 0,
) -> np.ndarray:
    """Apply a gentle 3x3 Gaussian-like blur inside each UV chart.

    ``chart_labels`` must contain the chart ID for every covered or padded
    texel, and a negative value for unassigned background pixels. Each pass
    uses the separable ``[1, 2, 1]`` kernel. The implementation keeps only a
    few scanlines in memory, which is important for 8K–32K atlases.

    The input atlas is modified in place and returned. A zero iteration count
    is a no-op.
    """
    iterations = int(iterations)
    if iterations < 0:
        raise ValueError("iterations cannot be negative")
    if atlas.ndim != 3 or atlas.shape[2] < 3:
        raise ValueError("atlas must have shape (H, W, 3+)")
    if chart_labels.shape != atlas.shape[:2]:
        raise ValueError("chart_labels must match the atlas dimensions")
    if iterations == 0 or atlas.shape[0] == 0 or atlas.shape[1] == 0:
        return atlas

    height, width = chart_labels.shape
    kernel_weights = ((1, 2, 1), (2, 4, 2), (1, 2, 1))

    for _ in range(iterations):
        # Keep the previous source row before it is overwritten. The current
        # and next rows are copied before writing the current output row.
        previous_rgb: np.ndarray | None = None

        for y in range(height):
            current_rgb = atlas[y, :, :3].copy()
            next_rgb = atlas[y + 1, :, :3].copy() if y + 1 < height else None
            current_labels = chart_labels[y]

            accumulated = np.zeros((width, 3), dtype=np.uint32)
            weight_sum = np.zeros(width, dtype=np.uint16)

            for dy, source_rgb, source_y in (
                (-1, previous_rgb, y - 1),
                (0, current_rgb, y),
                (1, next_rgb, y + 1),
            ):
                if source_rgb is None:
                    continue
                source_labels = chart_labels[source_y]
                vertical_kernel_index = dy + 1

                for dx in (-1, 0, 1):
                    if dx < 0:
                        destination = slice(1, width)
                        source = slice(0, width - 1)
                    elif dx > 0:
                        destination = slice(0, width - 1)
                        source = slice(1, width)
                    else:
                        destination = slice(0, width)
                        source = slice(0, width)

                    center_chart = current_labels[destination]
                    neighbor_chart = source_labels[source]
                    valid = (center_chart >= 0) & (neighbor_chart == center_chart)
                    if not valid.any():
                        continue

                    weight = kernel_weights[vertical_kernel_index][dx + 1]
                    accumulated_view = accumulated[destination]
                    accumulated_view[valid] += source_rgb[source][valid].astype(
                        np.uint32
                    ) * weight
                    weight_view = weight_sum[destination]
                    weight_view[valid] += weight

            valid_centers = (current_labels >= 0) & (weight_sum > 0)
            if valid_centers.any():
                blurred = (
                    accumulated[valid_centers]
                    + (weight_sum[valid_centers, None] // 2)
                ) // weight_sum[valid_centers, None]
                atlas[y, valid_centers, :3] = blurred.astype(np.uint8)

            # ``current_rgb`` is the unmodified source row for the next scan.
            previous_rgb = current_rgb

    return atlas
