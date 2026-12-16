"""Specimen geometry: front surface profile, point scatterers, backwall."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config

_SIGN = {"contact": 0, "flat": 0, "convex": 1, "concave": -1}


@dataclass(frozen=True)
class Surface:
    """Steel front surface z = water_path + sign * sag(x), z measured from the array plane (z = 0).

    kind: "contact" (steel face on the array, z = 0), "flat", "convex" or "concave" (immersion).
    convex: centre of curvature inside the steel, apex nearest the array at x = 0.
    concave: centre of curvature in the water, apex farthest from the array at x = 0.
    water_path: array-to-surface distance at the array centre (immersion only).
    radius: radius of curvature for convex/concave.
    sag(x) = R - sqrt(R^2 - x^2) (zero for flat).
    """

    kind: str
    water_path: float = 0.0
    radius: float = float("inf")

    def __post_init__(self):
        if self.kind not in _SIGN:
            raise ValueError(f"unknown surface kind {self.kind!r}")
        if self.kind in ("convex", "concave") and not np.isfinite(self.radius):
            raise ValueError(f"{self.kind} surface needs a finite radius")
        if self.kind in ("convex", "concave") and self.radius <= 0:
            raise ValueError("radius must be positive")

    @property
    def immersion(self) -> bool:
        return self.kind != "contact"

    @property
    def sign(self) -> int:
        return _SIGN[self.kind]

    def sag(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.sign == 0:
            return np.zeros_like(x)
        R = self.radius
        return x * x / (R + np.sqrt(np.maximum(R * R - x * x, 0.0)))

    def z(self, x) -> np.ndarray:
        """Front-surface depth (z from the array plane) at lateral positions x."""
        x = np.asarray(x, dtype=float)
        if self.kind == "contact":
            return np.zeros_like(x)
        return self.water_path + self.sign * self.sag(x)

    def slope(self, x) -> np.ndarray:
        """dz/dx of the front surface."""
        x = np.asarray(x, dtype=float)
        if self.sign == 0:
            return np.zeros_like(x)
        R = self.radius
        return self.sign * x / np.sqrt(np.maximum(R * R - x * x, 1e-300))

    def params(self) -> tuple[float, float, float]:
        """(water_path, sign, radius) for the numba kernels; radius is a dummy 1.0 when flat."""
        if self.kind == "contact":
            return 0.0, 0.0, 1.0
        R = self.radius if self.sign != 0 else 1.0
        return float(self.water_path), float(self.sign), float(R)


@dataclass(frozen=True)
class Scatterer:
    """Side-drilled hole as a point scatterer. x lateral, z from the array plane (array at z = 0).

    Echo amplitude is linear in diameter: A = diameter / 1 mm (simplified; a Born-type proportionality).
    """

    x: float
    z: float
    diameter: float


@dataclass(frozen=True)
class Specimen:
    surface: Surface
    thickness: float  # backwall depth below the front surface (m)
    scatterers: tuple[Scatterer, ...] = field(default_factory=tuple)


def element_positions(cfg: Config) -> np.ndarray:
    """Element x positions, centred on x = 0."""
    n = cfg.n_el
    return (np.arange(n, dtype=float) - (n - 1) / 2.0) * cfg.pitch
