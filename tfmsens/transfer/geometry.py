"""Array-plane distance of a hole below a (possibly curved) front surface.

Mirrors the Surface.z convention of tfmsens.sim.geometry (contact/flat: z = water_path;
convex: surface bulges towards the array, concave: away). Kept here so calibration and
transfer code can use it without importing the physics package.
"""
from __future__ import annotations

import numpy as np


def surface_z(kind, water_path, radius, x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.ndim(kind) == 0 and kind in ("contact", "flat"):
        return np.full_like(x, float(water_path))
    radius = float(radius)
    sag = radius - np.sqrt(np.maximum(radius**2 - x**2, 0.0))
    sign = np.where(np.asarray(kind) == "convex", 1.0, -1.0)
    return float(water_path) + sign * sag


def array_distance(kind, water_path, radius, x, depth) -> np.ndarray:
    """z = surface height at x + depth below the surface (array-plane distance)."""
    x = np.asarray(x, dtype=float)
    depth = np.asarray(depth, dtype=float)
    if np.ndim(kind) == 0:
        return surface_z(str(kind), water_path, radius, x) + depth
    return np.array([surface_z(str(k), water_path, radius, xi) for k, xi in zip(kind, x)]).ravel() + depth
