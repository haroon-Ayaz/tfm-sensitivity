"""Image metrics."""

from __future__ import annotations

import numpy as np


def peak_amplitude(image: np.ndarray, x: np.ndarray, z: np.ndarray, x0: float, z0: float, radius: float) -> float:
    """Maximum image value within a disc of the given radius around (x0, z0). Image shape (len(z), len(x))."""
    X, Z = np.meshgrid(np.asarray(x, float), np.asarray(z, float))
    mask = (X - x0) ** 2 + (Z - z0) ** 2 <= radius ** 2
    if not mask.any():
        raise ValueError("disc contains no pixels")
    return float(np.asarray(image)[mask].max())


def peak_location(image: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """(x, z) of the global image maximum."""
    iz, ix = np.unravel_index(int(np.argmax(image)), np.shape(image))
    return float(np.asarray(x)[ix]), float(np.asarray(z)[iz])
