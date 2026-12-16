"""The three transfer approaches, plus the flat-geometry baseline.

baseline          flat immersion part, flat calibration, known geometry imaging (no transfer)
flat_naive        flat calibration (TCG, threshold); curved part imaged with naive TFM
flat_adaptive     flat calibration; curved part imaged with surface-adaptive TFM
adaptive_geomthr  surface-adaptive TFM; threshold shifted by the curved-reference level offset
                  (curved reference block minus flat block, per depth)
"""
from __future__ import annotations

import numpy as np

from tfmsens.calib.dac import Calibration

APPROACHES = ("flat_naive", "flat_adaptive", "adaptive_geomthr")
LABELS = {
    "baseline": "Flat part, flat calibration (baseline)",
    "flat_naive": "1. Flat calibration, naive TFM on curved part",
    "flat_adaptive": "2. Flat calibration, surface-adaptive TFM",
    "adaptive_geomthr": "3. Surface-adaptive TFM, geometry-corrected threshold",
}
IMAGING = {"flat_naive": "naive", "flat_adaptive": "adaptive", "adaptive_geomthr": "adaptive"}


def approach_margin(approach: str, amp: np.ndarray, z: np.ndarray, cal_flat: Calibration,
                    cal_geom: Calibration | None) -> np.ndarray:
    """Log margin (y > 0 is a detection) for one approach. amp is the measurement of IMAGING[approach]."""
    if approach == "adaptive_geomthr":
        if cal_geom is None:
            raise ValueError("geometry-corrected calibration required")
        return cal_geom.margin_log(amp, z)
    return cal_flat.margin_log(amp, z)


def noise_bounds(floor_amp: np.ndarray, ref_amp: float, z: np.ndarray, cal: Calibration,
                 sat_factor: float = 2.0):
    """Left (noise floor, per case, measured from blank acquisitions) and right (saturation at
    sat_factor x reference amplitude) censoring levels in log-margin units."""
    lo = cal.margin_log(floor_amp, z)
    hi = cal.margin_log(np.full_like(z, sat_factor * ref_amp), z)
    return lo, hi
