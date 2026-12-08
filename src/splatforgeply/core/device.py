"""Device (CPU/GPU) acceleration handler."""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


def get_xp(device: str = "auto"):
    """Return the array module (numpy or cupy) based on the device.
    
    Args:
        device: "cpu", "gpu", or "auto".
    """
    if device == "auto":
        device = "gpu" if HAS_CUPY else "cpu"

    if device == "gpu":
        if not HAS_CUPY:
            raise ImportError(
                "GPU selected but CuPy is not installed. "
                "Please run `pip install cupy-cuda11x` or `cupy-cuda12x`."
            )
        return cp
    
    return np


def to_cpu(arr):
    """Convert a CuPy array back to a NumPy array (no-op for NumPy)."""
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return arr