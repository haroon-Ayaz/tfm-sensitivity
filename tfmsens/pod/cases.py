"""Simulated inspection cases (vectorised generation, fixed seeds)."""
from __future__ import annotations

import numpy as np

CASE_DTYPE = np.dtype([
    ("id", np.int64),
    ("diameter", np.float64),   # m, true size a
    ("depth", np.float64),      # m, below the front surface
    ("x", np.float64),          # m, lateral position
    ("noise", np.float64),      # m-scale absolute noise std in sim amplitude units
    ("kind", "U8"),             # contact | flat | convex | concave
    ("radius", np.float64),     # m, curvature radius (inf for flat)
    ("water_path", np.float64), # m, array-to-surface distance at centre
    ("seed", np.int64),
])


def make_cases(n: int, seed: int, *, kind: str = "contact", noise_levels=(0.01,),
               d_range=(0.2e-3, 3.0e-3), depth_range=(0.010, 0.040), x_range=(-2e-3, 2e-3),
               water_path: float = 0.0, radius: float = float("inf"), id_offset: int = 0) -> np.ndarray:
    """n cases per noise level, sizes log-uniform, depths and lateral positions uniform.

    The noise entries are absolute noise std values in sim amplitude units; callers convert
    relative (SNR-style) levels using the calibrated reference amplitude.
    """
    rng = np.random.default_rng(seed)
    noise_levels = tuple(noise_levels)
    total = n * len(noise_levels)
    out = np.zeros(total, dtype=CASE_DTYPE)
    out["id"] = np.arange(total) + id_offset
    out["diameter"] = np.exp(rng.uniform(np.log(d_range[0]), np.log(d_range[1]), total))
    out["depth"] = rng.uniform(depth_range[0], depth_range[1], total)
    out["x"] = rng.uniform(x_range[0], x_range[1], total)
    out["noise"] = np.repeat(np.asarray(noise_levels, dtype=float), n)
    out["kind"] = kind
    out["radius"] = radius
    out["water_path"] = water_path
    out["seed"] = seed * 1_000_003 + out["id"]
    return out
