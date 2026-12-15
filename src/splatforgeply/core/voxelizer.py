"""Point and Gaussian covariance voxelization on NumPy CPU or optional CUDA."""

from __future__ import annotations

import numpy as np

from splatforgeply.core.device import cp, get_xp, resolve_device, to_cpu
from splatforgeply.exceptions import PipelineError
from splatforgeply.formats.ply.reader import GaussianSplat


_GPU_GAUSSIAN_KERNEL = None
_GPU_GAUSSIAN_KERNEL_SOURCE = r"""
extern "C" __global__
void rasterize_gaussians(
    const double* positions,
    const double* inverse_sigma,
    const double* opacity,
    const int* lower,
    const int* upper,
    const long long* offsets,
    const long long total_candidates,
    const long long start_candidate,
    const long long stop_candidate,
    const int gaussian_count,
    const int resolution,
    const double origin_x,
    const double origin_y,
    const double origin_z,
    const double spacing,
    const double max_support,
    const double min_alpha,
    float* log_field
) {
    const long long candidate = start_candidate
        + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate >= stop_candidate || candidate >= total_candidates) return;

    // Find the Gaussian whose prefix-sum interval contains this candidate.
    int left = 0;
    int right = gaussian_count;
    while (left + 1 < right) {
        const int middle = left + (right - left) / 2;
        if (offsets[middle] <= candidate) left = middle;
        else right = middle;
    }
    const int g = left;
    const long long local = candidate - offsets[g];

    const int lx = lower[g * 3 + 0];
    const int ly = lower[g * 3 + 1];
    const int lz = lower[g * 3 + 2];
    const int nx = upper[g * 3 + 0] - lx + 1;
    const int ny = upper[g * 3 + 1] - ly + 1;
    const int nz = upper[g * 3 + 2] - lz + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0) return;

    const long long plane = (long long)nx * (long long)ny;
    const int ix = lx + (int)(local % nx);
    const int iy = ly + (int)((local / nx) % ny);
    const int iz = lz + (int)(local / plane);
    if (iz > upper[g * 3 + 2]) return;

    const double dx = origin_x + ((double)ix + 0.5) * spacing - positions[g * 3 + 0];
    const double dy = origin_y + ((double)iy + 0.5) * spacing - positions[g * 3 + 1];
    const double dz = origin_z + ((double)iz + 0.5) * spacing - positions[g * 3 + 2];

    const double* m = inverse_sigma + g * 9;
    const double q =
        dx * (m[0] * dx + m[1] * dy + m[2] * dz) +
        dy * (m[3] * dx + m[4] * dy + m[5] * dz) +
        dz * (m[6] * dx + m[7] * dy + m[8] * dz);
    if (q > max_support) return;

    double alpha = opacity[g] * exp(-0.5 * q);
    if (alpha <= min_alpha) return;
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0 - 1.0e-7) alpha = 1.0 - 1.0e-7;

    const long long voxel =
        (long long)ix * (long long)resolution * (long long)resolution +
        (long long)iy * (long long)resolution + (long long)iz;
    atomicAdd(log_field + voxel, (float)log1p(-alpha));
}
"""


def voxelize(
    positions: np.ndarray,
    resolution: int = 128,
    padding: float = 0.05,
    device: str = "auto",
):
    """Voxelize point-only PLY data on the selected NumPy/CuPy backend."""
    xp = get_xp(device)
    pos = xp.asarray(positions, dtype=xp.float32)

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise PipelineError(f"positions must have shape (N, 3), got {pos.shape}")
    if len(pos) == 0:
        raise PipelineError("Cannot voxelize an empty point cloud")
    if resolution < 3:
        raise PipelineError(f"resolution must be >= 3, got {resolution}")

    mins = pos.min(axis=0) - padding
    maxs = pos.max(axis=0) + padding
    side = float(to_cpu((maxs - mins).max()))
    center = (mins + maxs) / 2.0
    origin = center - side / 2.0
    spacing_scalar = side / resolution

    indices = xp.floor((pos - origin) / spacing_scalar).astype(xp.int64)
    indices = xp.clip(indices, 0, resolution - 1)

    flat = (
        indices[:, 0] * resolution * resolution
        + indices[:, 1] * resolution
        + indices[:, 2]
    )
    counts = xp.bincount(flat, minlength=resolution**3)
    density = counts.reshape(resolution, resolution, resolution).astype(xp.float32)

    origin_np = np.asarray(to_cpu(origin), dtype=np.float64)
    spacing = np.full(3, spacing_scalar, dtype=np.float64)
    return to_cpu(density), origin_np, spacing


def voxelize_gaussians(
    gaussians: GaussianSplat,
    resolution: int = 576,
    *,
    support_sigma: float = 3.0,
    padding: float = 0.0,
    chunk_size: int = 4096,
    min_alpha: float = 0.0,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize anisotropic Gaussian volumes into an occupancy field.

    ``device='cpu'`` uses the original NumPy implementation. ``device='gpu'``
    uses a CuPy CUDA kernel for Gaussian-to-voxel accumulation. ``'auto'`` uses
    CUDA when CuPy can access a device, otherwise CPU. The returned arrays are
    always NumPy arrays because meshing and the downstream export pipeline are
    currently NumPy-based.
    """
    if resolution < 3:
        raise PipelineError(f"resolution must be >= 3, got {resolution}")
    if support_sigma <= 0.0:
        raise PipelineError(f"support_sigma must be > 0, got {support_sigma}")
    if chunk_size <= 0:
        raise PipelineError(f"chunk_size must be > 0, got {chunk_size}")
    if min_alpha < 0.0:
        raise PipelineError(f"min_alpha must be >= 0, got {min_alpha}")

    try:
        backend = resolve_device(device)
    except (RuntimeError, ValueError) as exc:
        raise PipelineError(str(exc)) from exc

    positions = np.asarray(gaussians.positions, dtype=np.float64)
    scales = np.asarray(gaussians.scales, dtype=np.float64)
    rotations = np.asarray(gaussians.rotations, dtype=np.float64)
    opacity = np.asarray(gaussians.opacity, dtype=np.float64)

    count = len(positions)
    if count == 0:
        raise PipelineError("Cannot voxelize an empty Gaussian set")
    if not (
        np.all(np.isfinite(positions))
        and np.all(np.isfinite(scales))
        and np.all(np.isfinite(rotations))
        and np.all(np.isfinite(opacity))
    ):
        raise PipelineError("Gaussian set contains non-finite values")

    scales = np.maximum(scales, 1e-8)
    rotation_matrices = np.stack(
        [_quaternion_to_matrix(q) for q in rotations], axis=0
    )

    # diag(R diag(s^2) R^T) gives conservative per-axis physical extents.
    squared_scales = scales * scales
    axis_variance = np.einsum(
        "nij,nj,nij->ni", rotation_matrices, squared_scales, rotation_matrices
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))

    mins = np.min(positions - axis_extent, axis=0) - padding
    maxs = np.max(positions + axis_extent, axis=0) + padding
    side = float(np.max(maxs - mins))
    if not np.isfinite(side) or side <= 0.0:
        raise PipelineError("Gaussian volume has no finite extent")

    center = (mins + maxs) / 2.0
    origin = center - side / 2.0
    spacing_value = side / resolution
    spacing = np.full(3, spacing_value, dtype=np.float64)

    if backend == "gpu":
        return _voxelize_gaussians_gpu(
            positions=positions,
            scales=scales,
            rotation_matrices=rotation_matrices,
            opacity=opacity,
            origin=origin,
            spacing=spacing,
            resolution=resolution,
            support_sigma=support_sigma,
            min_alpha=min_alpha,
        )

    # Original CPU path: stable log-space accumulation for overlapping splats.
    log_field = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    flat_field = log_field.reshape(-1)
    max_support = support_sigma * support_sigma

    xyz = np.floor((positions - origin) / spacing_value).astype(np.int64)
    xyz = np.clip(xyz, 0, resolution - 1)
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))

    for chunk_start in range(0, count, chunk_size):
        chunk_indices = order[chunk_start : chunk_start + chunk_size]
        for idx in chunk_indices:
            _rasterize_gaussian(
                flat_field,
                positions[idx],
                scales[idx],
                rotation_matrices[idx],
                opacity[idx],
                origin,
                spacing,
                resolution,
                support_sigma,
                max_support,
                min_alpha,
            )

    with np.errstate(under="ignore"):
        density = np.clip(-np.expm1(log_field), 0.0, 1.0)
    return density.astype(np.float32, copy=False), origin, spacing


def _voxelize_gaussians_gpu(
    *,
    positions: np.ndarray,
    scales: np.ndarray,
    rotation_matrices: np.ndarray,
    opacity: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    resolution: int,
    support_sigma: float,
    min_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CUDA implementation using one thread per voxel in each splat AABB."""
    if cp is None:  # Defensive: resolve_device should already catch this.
        raise PipelineError("GPU backend unavailable: CuPy is not installed")

    squared_scales = scales * scales
    axis_variance = np.einsum(
        "nij,nj,nij->ni", rotation_matrices, squared_scales, rotation_matrices
    )
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))
    spacing_value = float(spacing[0])

    lower = np.ceil(
        (positions - axis_extent - origin) / spacing_value - 0.5
    ).astype(np.int64)
    upper = np.floor(
        (positions + axis_extent - origin) / spacing_value - 0.5
    ).astype(np.int64)
    lower = np.clip(lower, 0, resolution - 1)
    upper = np.clip(upper, 0, resolution - 1)

    valid = (opacity > 0.0) & np.all(upper >= lower, axis=1)
    if not np.any(valid):
        return np.zeros((resolution, resolution, resolution), np.float32), origin, spacing

    positions = positions[valid]
    scales = scales[valid]
    rotation_matrices = rotation_matrices[valid]
    opacity = opacity[valid]
    lower = lower[valid].astype(np.int32, copy=False)
    upper = upper[valid].astype(np.int32, copy=False)

    inverse_scale_sq = 1.0 / np.maximum(scales * scales, 1e-16)
    inverse_sigma = np.einsum(
        "nij,nj,nkj->nik",
        rotation_matrices,
        inverse_scale_sq,
        rotation_matrices,
    )
    inverse_sigma = inverse_sigma.astype(np.float64, copy=False)

    widths = upper.astype(np.int64) - lower.astype(np.int64) + 1
    candidate_counts = np.prod(widths, axis=1, dtype=np.int64)
    total_as_python_int = sum(int(value) for value in candidate_counts)
    if total_as_python_int > np.iinfo(np.int64).max:
        raise PipelineError("GPU voxelization requires too many candidate voxels")
    offsets = np.empty(len(candidate_counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(candidate_counts, dtype=np.int64, out=offsets[1:])
    total_candidates = int(offsets[-1])
    if total_candidates <= 0:
        return np.zeros((resolution, resolution, resolution), np.float32), origin, spacing

    # Check available VRAM before allocating the dense float32 density field.
    output_bytes = resolution**3 * np.dtype(np.float32).itemsize
    input_bytes = (
        positions.nbytes + inverse_sigma.nbytes + opacity.nbytes
        + lower.nbytes + upper.nbytes + offsets.nbytes
    )
    try:
        free_bytes, _ = cp.cuda.runtime.memGetInfo()
    except Exception as exc:  # pragma: no cover - CUDA driver-specific
        raise PipelineError(f"Could not query GPU memory: {exc}") from exc
    required_bytes = output_bytes + input_bytes
    if required_bytes > int(free_bytes * 0.85):
        required_gib = required_bytes / (1024**3)
        free_gib = free_bytes / (1024**3)
        raise PipelineError(
            "Not enough free GPU memory for Gaussian voxelization: "
            f"approximately {required_gib:.2f} GiB required, "
            f"{free_gib:.2f} GiB currently free. Select CPU or reduce voxel resolution."
        )

    try:
        gpu_positions = cp.asarray(positions, dtype=cp.float64)
        gpu_inverse = cp.asarray(inverse_sigma, dtype=cp.float64)
        gpu_opacity = cp.asarray(opacity, dtype=cp.float64)
        gpu_lower = cp.asarray(lower, dtype=cp.int32)
        gpu_upper = cp.asarray(upper, dtype=cp.int32)
        gpu_offsets = cp.asarray(offsets, dtype=cp.int64)
        log_field = cp.zeros(resolution**3, dtype=cp.float32)

        global _GPU_GAUSSIAN_KERNEL
        if _GPU_GAUSSIAN_KERNEL is None:
            _GPU_GAUSSIAN_KERNEL = cp.RawKernel(
                _GPU_GAUSSIAN_KERNEL_SOURCE,
                "rasterize_gaussians",
                options=("--std=c++11",),
            )

        threads = 256
        # Keep each launch well below CUDA's grid-x limit on all supported GPUs.
        launch_chunk = 100_000_000
        for start in range(0, total_candidates, launch_chunk):
            stop = min(start + launch_chunk, total_candidates)
            blocks = (stop - start + threads - 1) // threads
            _GPU_GAUSSIAN_KERNEL(
                (blocks,),
                (threads,),
                (
                    gpu_positions,
                    gpu_inverse,
                    gpu_opacity,
                    gpu_lower,
                    gpu_upper,
                    gpu_offsets,
                    np.int64(total_candidates),
                    np.int64(start),
                    np.int64(stop),
                    np.int32(len(positions)),
                    np.int32(resolution),
                    np.float64(origin[0]),
                    np.float64(origin[1]),
                    np.float64(origin[2]),
                    np.float64(spacing_value),
                    np.float64(support_sigma * support_sigma),
                    np.float64(min_alpha),
                    log_field,
                ),
            )

        density_gpu = cp.clip(-cp.expm1(log_field), 0.0, 1.0)
        density = cp.asnumpy(density_gpu.reshape((resolution, resolution, resolution)))
        return density.astype(np.float32, copy=False), origin, spacing
    except PipelineError:
        raise
    except Exception as exc:  # pragma: no cover - requires real CUDA hardware
        raise PipelineError(f"GPU Gaussian voxelization failed: {exc}") from exc


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert normalized ``[w, x, y, z]`` quaternion to a rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rasterize_gaussian(
    flat_field: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: float,
    origin: np.ndarray,
    spacing: np.ndarray,
    resolution: int,
    support_sigma: float,
    max_support: float,
    min_alpha: float,
) -> None:
    if opacity <= 0.0:
        return

    # Sigma^-1 = R diag(1/s^2) R^T, avoiding an explicit covariance inverse.
    inverse_scale_sq = 1.0 / np.maximum(scale * scale, 1e-16)
    inverse_sigma = rotation @ np.diag(inverse_scale_sq) @ rotation.T

    axis_variance = np.einsum("ij,j,ij->i", rotation, scale * scale, rotation)
    axis_extent = support_sigma * np.sqrt(np.maximum(axis_variance, 0.0))

    low_world = mu - axis_extent
    high_world = mu + axis_extent
    low = np.ceil((low_world - origin) / spacing - 0.5).astype(np.int64)
    high = np.floor((high_world - origin) / spacing - 0.5).astype(np.int64)
    low = np.clip(low, 0, resolution - 1)
    high = np.clip(high, 0, resolution - 1)
    if np.any(high < low):
        return

    x_coords = np.arange(low[0], high[0] + 1, dtype=np.float64)
    y_coords = np.arange(low[1], high[1] + 1, dtype=np.float64)
    z_coords = np.arange(low[2], high[2] + 1, dtype=np.float64)
    xx, yy = np.meshgrid(x_coords, y_coords, indexing="ij")
    xy_count = xx.size
    x_world = origin[0] + (xx.reshape(-1) + 0.5) * spacing[0]
    y_world = origin[1] + (yy.reshape(-1) + 0.5) * spacing[1]
    x_index = xx.reshape(-1).astype(np.int64)
    y_index = yy.reshape(-1).astype(np.int64)

    base_delta = np.empty((xy_count, 3), dtype=np.float64)
    base_delta[:, 0] = x_world - mu[0]
    base_delta[:, 1] = y_world - mu[1]
    plane_stride = resolution * resolution

    for z_index in z_coords.astype(np.int64):
        delta = base_delta.copy()
        delta[:, 2] = origin[2] + (float(z_index) + 0.5) * spacing[2] - mu[2]
        mahalanobis = np.einsum("ij,jk,ik->i", delta, inverse_sigma, delta)
        supported = mahalanobis <= max_support
        if not np.any(supported):
            continue

        alpha = opacity * np.exp(-0.5 * mahalanobis[supported])
        if min_alpha > 0.0:
            alpha_mask = alpha > min_alpha
            if not np.any(alpha_mask):
                continue
            supported_indices = np.flatnonzero(supported)[alpha_mask]
            alpha = alpha[alpha_mask]
        else:
            supported_indices = np.flatnonzero(supported)

        local_x = x_index[supported_indices]
        local_y = y_index[supported_indices]
        flat_indices = local_x * plane_stride + local_y * resolution + int(z_index)
        stable_alpha = np.clip(alpha, 0.0, 1.0 - 1e-7)
        np.add.at(flat_field, flat_indices, np.log1p(-stable_alpha))
