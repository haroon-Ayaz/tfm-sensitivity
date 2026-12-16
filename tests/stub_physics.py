"""Synthetic stand-in for tfmsens.sim + tfmsens.imaging.

Used only until the real physics lands, and by unit tests that must run without it.
Numbers produced here are NOT physics: scripts write them to results/ with a
"physics": "stub" tag, and build_readme.py refuses to put stub numbers in the report.

Model: a Gaussian spot whose peak falls with depth (beam spread + attenuation), with
additive noise on the quadrature envelope. Curved surfaces give the naive imaging a
lateral-dependent loss; surface-aware imaging recovers most of it.
"""
from __future__ import annotations

import numpy as np

D_REF = 1.5e-3      # reference hole diameter (m)
Z_REF = 0.02        # reference depth (m)
ATT_PER_M = 12.0    # illustrative attenuation (Np/m)
NAIVE_LOSS_DB = 8.0     # max loss of naive imaging on a curved surface
ADAPT_LOSS_DB = 1.0     # residual loss of surface-aware imaging


def surface_z(kind, water_path, radius, x) -> np.ndarray:
    """Array-plane distance of the front surface at lateral position x (stub geometry).

    kind, radius and water_path may be scalars or arrays matching x.
    """
    x = np.asarray(x, dtype=float)
    kind = np.broadcast_to(np.asarray(kind).astype(str), x.shape)
    radius = np.broadcast_to(np.asarray(radius, dtype=float), x.shape)
    flat = np.isin(kind, ["contact", "flat"])
    with np.errstate(invalid="ignore", divide="ignore"):
        sag = np.where(flat, 0.0, radius - np.sqrt(np.maximum(radius**2 - x**2, 0.0)))
    sign = np.where(kind == "concave", -1.0, 1.0)
    return water_path + np.where(flat, 0.0, sign * sag)


def spot_amplitude(diameter, depth):
    """Peak amplitude of a hole (linear, arbitrary units) at array distance `depth`."""
    diameter = np.asarray(diameter, dtype=float)
    depth = np.asarray(depth, dtype=float)
    return (diameter / D_REF) * np.sqrt(Z_REF / depth) * np.exp(-ATT_PER_M * (depth - Z_REF))


def gaussian_image(x, z, x0, z0, amp, width, noise, rng):
    """Envelope image of a Gaussian spot plus Rayleigh-like noise, shape (len(z), len(x))."""
    X, Z = np.meshgrid(x, z)
    spot = amp * np.exp(-((X - x0) ** 2 + (Z - z0) ** 2) / (2.0 * width**2))
    n1 = noise * rng.standard_normal(spot.shape)
    n2 = noise * rng.standard_normal(spot.shape)
    return np.sqrt((spot + n1) ** 2 + n2**2).astype(np.float32)


def stub_peak(diameter, depth, x, kind, water_path, radius, noise_std, imaging, rng):
    """Peak envelope value for one case under one imaging mode ('naive'|'adaptive'|'known')."""
    diameter = np.asarray(diameter, dtype=float)
    depth = np.asarray(depth, dtype=float)
    x = np.asarray(x, dtype=float)
    curved = np.isin(kind, ["convex", "concave"])
    loss = np.zeros_like(x)
    if imaging == "naive":
        loss = np.where(curved, NAIVE_LOSS_DB * (1.0 - np.exp(-((x / 2e-3) ** 2))), 0.0)
    elif imaging == "adaptive":
        loss = np.where(curved, ADAPT_LOSS_DB, 0.0)
    z_h = surface_z(kind, water_path, radius, x) + depth
    amp = spot_amplitude(diameter, z_h) * 10.0 ** (-loss / 20.0)
    n1 = noise_std * rng.standard_normal(amp.shape)
    n2 = noise_std * rng.standard_normal(amp.shape)
    return np.sqrt((amp + n1) ** 2 + n2**2)
