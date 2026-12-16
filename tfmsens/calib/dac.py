"""DAC curve, TCG gain and detection threshold.

All depths are array-plane distances z (m), i.e. water path + depth below the front surface
in immersion. Amplitudes are linear envelope values; levels are in dB (20 log10).

- DAC(z): reference-hole peak level (dB) against depth, linear interpolation between cal holes.
- TCG gain(z) = ref_db - DAC(z): applied to every echo so that a reference hole reads ref_db at any depth.
- Threshold(z) = ref_db - n_db + geometry(z); geometry is zero for the flat calibration and is the
  curved-reference level offset for the geometry-corrected threshold.
- margin(amp, z) = 20 log10(amp) - DAC(z) + n_db - geometry(z), in dB. margin >= 0 is a detection.
  The natural-log version (margin_log) is the response variable of the POD fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def to_db(amp) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(amp, dtype=float), 1e-300))


@dataclass(frozen=True)
class Curve:
    """Piecewise-linear dB curve against depth (constant beyond the end points)."""
    depths: np.ndarray
    level_db: np.ndarray

    def __call__(self, z) -> np.ndarray:
        return np.interp(np.asarray(z, dtype=float), self.depths, self.level_db)


@dataclass(frozen=True)
class Calibration:
    dac: Curve
    z_ref: float
    n_db: float
    geometry: Curve | None = None

    @property
    def ref_db(self) -> float:
        return float(self.dac(self.z_ref))

    def gain_db(self, z):
        """TCG gain in dB."""
        return self.ref_db - self.dac(z)

    def threshold_db(self, z):
        geo = 0.0 if self.geometry is None else self.geometry(z)
        return self.ref_db - self.n_db + geo

    def corrected_db(self, amp, z):
        return to_db(amp) + self.gain_db(z)

    def margin_db(self, amp, z):
        return self.corrected_db(amp, z) - self.threshold_db(z)

    def margin_log(self, amp, z):
        return self.margin_db(amp, z) * np.log(10.0) / 20.0

    def detect(self, amp, z):
        return self.margin_db(amp, z) >= 0.0


def build_calibration(z_cal, amp_cal, z_ref: float, n_db: float = 6.0,
                      geometry_db: Curve | None = None) -> Calibration:
    """Build DAC from calibration-hole amplitudes. z_ref must lie inside the calibrated range."""
    z = np.asarray(z_cal, dtype=float)
    o = np.argsort(z)
    dac = Curve(z[o], to_db(np.asarray(amp_cal, dtype=float)[o]))
    if not (dac.depths[0] <= z_ref <= dac.depths[-1]):
        raise ValueError("reference depth outside the calibrated depth range")
    return Calibration(dac=dac, z_ref=float(z_ref), n_db=float(n_db), geometry=geometry_db)


def tcg_spread_db(calib: Calibration, z, amp) -> float:
    """Peak-to-peak spread (dB) of corrected levels for holes of one size. Flatness metric."""
    c = calib.corrected_db(np.asarray(amp, dtype=float), np.asarray(z, dtype=float))
    return float(np.max(c) - np.min(c))
