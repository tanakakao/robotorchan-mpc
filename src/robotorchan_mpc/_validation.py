"""Shared input checks for the NumPy reference path."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def check(name: str, value: Array | None, *shape: int | None) -> Array:
    """Return a validated array. None in the shape matches a positive length."""
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float64
        or value.ndim != len(shape)
        or any((s == 0 if n is None else s != n) for s, n in zip(value.shape, shape, strict=True))
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be a finite float64 array of shape {shape}")
    return value


def snapshot(value: Array) -> Array:
    """Keep a read-only copy independent of the caller's memory."""
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)


def scalar(name: str, value: float) -> float:
    """Reject booleans, arrays, non-real values and nonfinite scalars."""
    if isinstance(value, bool) or not isinstance(value, (float, int, np.float64)):
        raise ValueError(f"{name} must be a real scalar")
    if not np.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)
