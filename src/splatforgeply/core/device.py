"""Optional CPU/CUDA backend selection.

NumPy is always available and is the default dependency.  CuPy is detected at
runtime so users who do not install it can continue to use the CPU backend.
"""

from __future__ import annotations

import numpy as np

try:  # CuPy is an optional acceleration backend, never a hard dependency.
    import cupy as cp
except Exception:  # pragma: no cover - tolerate broken/mismatched CUDA installs
    cp = None


def cuda_available() -> bool:
    """Return True only when CuPy can see and initialize a CUDA device."""
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # CUDA driver/runtime can be missing despite CuPy import.
        return False


def resolve_device(device: str = "auto") -> str:
    """Resolve ``auto``, ``cpu`` or ``gpu`` into an available backend."""
    normalized = str(device).strip().lower()
    if normalized not in {"auto", "cpu", "gpu"}:
        raise ValueError(
            f"Unknown compute device {device!r}; expected 'auto', 'cpu' or 'gpu'."
        )

    available = cuda_available()
    if normalized == "auto":
        return "gpu" if available else "cpu"
    if normalized == "gpu" and not available:
        if cp is None:
            raise RuntimeError(
                "GPU was selected, but CuPy is not installed. "
                "Install a CuPy package matching your CUDA environment to enable "
                "GPU voxelization. CPU mode does not require CuPy."
            )
        raise RuntimeError(
            "GPU was selected, but CuPy cannot access a CUDA device. "
            "Check your NVIDIA driver, CUDA runtime and CuPy installation, "
            "or select CPU/Auto."
        )
    return normalized


def get_xp(device: str = "auto"):
    """Return NumPy or CuPy for the requested backend."""
    backend = resolve_device(device)
    return cp if backend == "gpu" else np


def to_cpu(array):
    """Copy an array to NumPy memory; NumPy arrays are returned unchanged."""
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def get_device_status() -> str:
    """Return concise backend availability text suitable for the GUI."""
    if cuda_available():
        try:
            name = cp.cuda.runtime.getDeviceProperties(0)["name"]
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            return f"CUDA available: {name}. GPU accelerates volume voxelization."
        except Exception:  # pragma: no cover - driver-specific property format
            return "CUDA available. GPU accelerates volume voxelization."
    if cp is None:
        return "GPU unavailable: optional CuPy package not installed. CPU is ready."
    return "GPU unavailable: no accessible CUDA device. CPU is ready."
