"""Front-surface extraction from pulse-echo front-wall echoes (immersion)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from ..sim.geometry import Surface
from .backends.numba_backend import analytic_signal


def _first_arrival_distance(env: np.ndarray, t0: float, fs: float, cw: float, guard: int) -> float:
    """Distance to the first strong envelope peak (front wall) from a pulse-echo A-scan."""
    # Leading edge of the STRONGEST echo. In immersion the water-steel front wall is by far the strongest
    # pulse-echo reflector, so 50% of the envelope maximum is cleared by it and not by noise spikes.
    # (A 2%-of-max first crossing was tripped early by noise and wrecked the profile fit.)
    emax = float(env.max())
    noise = float(np.median(env[:guard])) if guard > 0 else 0.0
    thr = max(0.5 * emax, 4.0 * noise)
    n = env.size
    i = int(np.argmax(env >= thr)) if np.any(env >= thr) else 0
    while i + 1 < n and env[i + 1] > env[i]:
        i += 1
    delta = 0.0
    if 0 < i < n - 1:
        den = env[i - 1] - 2.0 * env[i] + env[i + 1]
        if den < 0.0:
            delta = float(np.clip(0.5 * (env[i - 1] - env[i + 1]) / den, -0.5, 0.5))
    t = t0 + (i + delta) / fs
    return 0.5 * cw * t


def _sag(x: np.ndarray, R: float) -> np.ndarray:
    return x * x / (R + np.sqrt(np.maximum(R * R - x * x, 0.0)))


def _perp_distance(x_el: np.ndarray, w: float, sgn: int, R: float) -> np.ndarray:
    """Shortest distance from each element (x_el, 0) to the arc z = w + sgn * sag(x; R).

    A pulse-echo front-wall echo travels along this perpendicular distance. Parabolic refinement of the
    discrete minimum keeps the result smooth in (w, R) for least-squares.
    """
    span = float(np.abs(x_el).max()) + 0.01
    xs = np.linspace(-span, span, 1201)
    zs = w + sgn * _sag(xs, R)
    d = np.sqrt((xs[None, :] - x_el[:, None]) ** 2 + zs[None, :] ** 2)
    k = np.argmin(d, axis=1)
    rows = np.arange(x_el.size)
    kc = np.clip(k, 1, xs.size - 2)
    y0, y1, y2 = d[rows, kc - 1], d[rows, kc], d[rows, kc + 1]
    den = y0 - 2.0 * y1 + y2
    delta = np.where(den > 0, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0)
    delta = np.clip(delta, -1.0, 1.0)
    refined = y1 - 0.25 * (y0 - y2) * delta
    return np.where((k > 0) & (k < xs.size - 1), refined, d[rows, k])


def fit_profile(x, z) -> Surface:
    """Fit a flat, convex or concave arc to surface depths measured under each element.

    Depths are the perpendicular distances from the elements to the arc (what a pulse-echo measures).
    A coarse fit on a radius grid selects the shape; least-squares then refines (water path, radius).
    """
    from scipy.optimize import least_squares

    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    w_flat = float(z.mean())
    sse_flat = float(np.sum((z - w_flat) ** 2))

    def coarse(sgn: int, R: float):
        s = sgn * _sag(x, R)
        w = float(np.mean(z - s))
        return float(np.sum((z - w - s) ** 2)), w

    grid = np.logspace(np.log10(0.03), np.log10(3.0), 400)
    best = (np.inf, 1, 0.05, w_flat)
    for sgn in (1, -1):
        for R in grid:
            sse, w = coarse(sgn, R)
            if sse < best[0]:
                best = (sse, sgn, float(R), w)
    sse_c, sgn, R0, w0 = best
    if sse_c >= 0.5 * sse_flat:
        return Surface("flat", water_path=w_flat)

    def resid(p):
        return _perp_distance(x, float(p[0]), sgn, float(np.exp(p[1]))) - z

    # robust loss: a few elements with a bad arrival must not drag the profile
    res = least_squares(resid, x0=[w0, np.log(R0)], x_scale=[1e-3, 0.05], loss="soft_l1", f_scale=5e-5)
    w, R = float(res.x[0]), float(np.exp(res.x[1]))
    return Surface("convex" if sgn > 0 else "concave", water_path=w, radius=R)


def extract_surface(fmc) -> Surface:
    """Recover the front surface (flat/convex/concave, water path, radius) from the FMC front-wall echoes.

    Uses the pulse-echo A-scan of each element: the leading edge of the strongest envelope arrival t gives
    the surface depth under that element, d = c_water * t / 2. Depths are median-filtered and fitted with
    an arc (robust loss). Needs a high front-wall SNR: in the POD studies the surface is extracted from a
    separate noise-free surface-finding acquisition of the same part (see tfmsens.pod.measure).
    """
    cfg = fmc.cfg
    ne = fmc.el_x.size
    idx = np.arange(ne)
    env_all = np.abs(analytic_signal(fmc.data[idx, idx]))
    guard = int(round(cfg.toneburst_duration * fmc.fs))
    depths = np.array([_first_arrival_distance(env_all[j].astype(float), fmc.t0, fmc.fs, cfg.c_water, guard)
                       for j in range(ne)])
    from scipy.ndimage import median_filter
    depths = median_filter(depths, size=5, mode="nearest")  # remove isolated bad arrivals
    return fit_profile(fmc.el_x, depths)
