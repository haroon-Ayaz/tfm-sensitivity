"""Travel times: straight rays and Fermat refraction through a water-steel front surface.

One-way time from an element at (xe, 0) in water to a point (xp, zp) in steel:
    T = min over surface points xs of [ |e - s| / c_w + |s - p| / c_s ],  s = (xs, z_surface(xs)).
The minimum is found on a dense grid over [min(xe,xp), max(xe,xp)] and refined by golden-section search.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
from numba import njit, prange

from ..config import Config
from ..sim.geometry import Surface

NS_FERMAT = 129  # surface samples for the coarse Fermat search
_GOLD = 0.6180339887498949
_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_CACHE_MAX = 8


@njit(cache=True)
def sag_nb(x, R):
    d = R * R - x * x
    if d < 0.0:
        d = 0.0
    return x * x / (R + math.sqrt(d))


@njit(cache=True)
def _cost(xs, xe, xp, zp, wp, sgn, R, cw, cs):
    zs = wp + sgn * sag_nb(xs, R)
    lw = math.sqrt((xs - xe) * (xs - xe) + zs * zs)
    ls = math.sqrt((xp - xs) * (xp - xs) + (zp - zs) * (zp - zs))
    return lw / cw + ls / cs


@njit(cache=True)
def oneway(xe, xp, zp, wp, sgn, R, cw, cs, ns):
    """Fermat one-way time element (xe, 0) -> point (xp, zp) through the surface.

    Returns (T, xs, water_length, steel_length)."""
    lo = min(xe, xp)
    hi = max(xe, xp)
    if hi - lo < 1e-12:
        xs = xe
    else:
        h = (hi - lo) / (ns - 1)
        best = 1e300
        kb = 0
        for k in range(ns):
            c = _cost(lo + k * h, xe, xp, zp, wp, sgn, R, cw, cs)
            if c < best:
                best = c
                kb = k
        a = lo + max(kb - 1, 0) * h
        b = lo + min(kb + 1, ns - 1) * h
        c1 = b - _GOLD * (b - a)
        d1 = a + _GOLD * (b - a)
        fc = _cost(c1, xe, xp, zp, wp, sgn, R, cw, cs)
        fd = _cost(d1, xe, xp, zp, wp, sgn, R, cw, cs)
        for _ in range(60):
            if fc < fd:
                b = d1
                d1 = c1
                fd = fc
                c1 = b - _GOLD * (b - a)
                fc = _cost(c1, xe, xp, zp, wp, sgn, R, cw, cs)
            else:
                a = c1
                c1 = d1
                fc = fd
                d1 = a + _GOLD * (b - a)
                fd = _cost(d1, xe, xp, zp, wp, sgn, R, cw, cs)
        xs = 0.5 * (a + b)
    zs = wp + sgn * sag_nb(xs, R)
    lw = math.sqrt((xs - xe) * (xs - xe) + zs * zs)
    ls = math.sqrt((xp - xs) * (xp - xs) + (zp - zs) * (zp - zs))
    return lw / cw + ls / cs, xs, lw, ls


@njit(parallel=True, cache=True)
def _fermat_table(el_x, px, pz, wp, sgn, R, cw, cs, ns, out):
    for p in prange(px.shape[0]):
        for j in range(el_x.shape[0]):
            t, xs, lw, ls = oneway(el_x[j], px[p], pz[p], wp, sgn, R, cw, cs, ns)
            out[p, j] = t


def fermat_path(xe: float, xp: float, zp: float, surface: Surface, cfg: Config) -> dict:
    """Single Fermat path from an element to a point, with Snell's-law residual for testing.

    Snell residual = sin(theta_w)/c_w - sin(theta_s)/c_s, normalised by sin(theta_w)/c_w.
    """
    wp, sgn, R = surface.params()
    if not surface.immersion:
        dx = xp - xe
        L = math.hypot(dx, zp)
        return {"T": L / cfg.c_steel, "xs": float(xe), "zs": 0.0, "lw": 0.0, "ls": L, "snell_rel": 0.0}
    T, xs, lw, ls = oneway(float(xe), float(xp), float(zp), wp, sgn, R, cfg.c_water, cfg.c_steel, NS_FERMAT)
    zs = float(surface.z(xs))
    slope = float(surface.slope(xs))
    n = np.array([-slope, 1.0]) / math.hypot(slope, 1.0)
    dw = np.array([xs - xe, zs]) / lw
    ds = np.array([xp - xs, zp - zs]) / ls
    sin_w = abs(dw[0] * n[1] - dw[1] * n[0])
    sin_s = abs(ds[0] * n[1] - ds[1] * n[0])
    a_w = sin_w / cfg.c_water
    a_s = sin_s / cfg.c_steel
    return {"T": float(T), "xs": float(xs), "zs": zs, "lw": float(lw), "ls": float(ls),
            "snell_rel": float((a_w - a_s) / a_w) if a_w > 0 else 0.0}


def delay_table(el_x, x, z, surface: Surface | None, cfg: Config, naive: bool = False) -> np.ndarray:
    """One-way delay table (npix, n_el) in seconds, pixel index p = iz * nx + ix.

    naive (or surface None, or contact): straight rays at c_steel from the array plane.
    Otherwise: Fermat delays through the surface. Cached per geometry and grid.
    """
    el_x = np.ascontiguousarray(el_x, dtype=float)
    x = np.ascontiguousarray(x, dtype=float)
    z = np.ascontiguousarray(z, dtype=float)
    X, Z = np.meshgrid(x, z)
    px = np.ascontiguousarray(X.ravel())
    pz = np.ascontiguousarray(Z.ravel())
    if naive or surface is None or not surface.immersion:
        return np.sqrt((px[:, None] - el_x[None, :]) ** 2 + pz[:, None] ** 2) / cfg.c_steel
    wp, sgn, R = surface.params()
    key = (wp, sgn, R, cfg.c_water, cfg.c_steel, el_x.tobytes(), x.tobytes(), z.tobytes())
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    out = np.empty((px.size, el_x.size), dtype=float)
    _fermat_table(el_x, px, pz, wp, sgn, R, cfg.c_water, cfg.c_steel, NS_FERMAT, out)
    _CACHE[key] = out
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out
