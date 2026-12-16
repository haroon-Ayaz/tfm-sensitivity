"""Analytical full-matrix-capture (FMC) simulator for point scatterers, backwall and front wall.

Model (2D, isotropic steel, single-mode longitudinal):
- Each echo is a Hann-windowed toneburst of n_cycles at f0 placed at its round-trip time.
- Round-trip time: Fermat one-way times (water then steel for immersion, straight for contact), summed
  for transmit and receive (reciprocal).
- Amplitude per leg: element directivity cos(th) * sinc(pi a sin(th) / lambda) (lambda of the first medium,
  water for immersion), 2D spreading sqrt(d_ref / L) with L the total leg length, steel attenuation
  exp(-alpha * L_steel). Scatterer echo is linear in diameter (diameter / 1 mm).
- Backwall: specular reflection (min over backwall position, R = 0.95). Front wall (immersion): specular
  reflection at the water-steel interface in water (R from the impedance ratio).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit

from ..config import Config
from ..imaging.delays import NS_FERMAT, oneway, sag_nb
from .geometry import Specimen, element_positions

DREF = 1e-3          # 2D spreading reference distance, m
R_BACKWALL = 0.95    # backwall reflection coefficient (magnitude)
NB_GRID = 161        # backwall search positions
NS_FW = 129          # front-wall search samples (golden refinement follows)


@dataclass
class FMC:
    data: np.ndarray        # float32 (n_tx, n_rx, n_t)
    fs: float
    t0: float               # time of sample 0 (s)
    el_x: np.ndarray        # element x positions (n_el,)
    cfg: Config
    specimen: Specimen


@njit(cache=True)
def _directivity(th, a, lam):
    u = math.pi * a * math.sin(th) / lam
    s = 1.0
    if abs(u) > 1e-12:
        s = math.sin(u) / u
    return math.cos(th) * s


@njit(cache=True)
def _leg_table(el, px, pz, wp, sgn, R, cw, cs, imm, ns, a, lam_first, dref, alpha):
    """One-way time T[j, k] and leg amplitude g[j, k] from element j to point k."""
    ne = el.shape[0]
    m = px.shape[0]
    T = np.empty((ne, m))
    g = np.empty((ne, m))
    for j in range(ne):
        for k in range(m):
            if imm:
                t, xs, lw, ls = oneway(el[j], px[k], pz[k], wp, sgn, R, cw, cs, ns)
                zs = wp + sgn * sag_nb(xs, R)
                th = math.atan2(xs - el[j], zs)
                L = lw + ls
            else:
                dx = px[k] - el[j]
                L = math.sqrt(dx * dx + pz[k] * pz[k])
                t = L / cs
                ls = L
                th = math.atan2(dx, pz[k])
            T[j, k] = t
            g[j, k] = _directivity(th, a, lam_first) * math.sqrt(dref / L) * math.exp(-alpha * ls)
    return T, g


@njit(cache=True)
def _fw_cost(xs, xa, xb, wp, sgn, R, cw):
    zs = wp + sgn * sag_nb(xs, R)
    da = math.sqrt((xs - xa) * (xs - xa) + zs * zs)
    db = math.sqrt((xs - xb) * (xs - xb) + zs * zs)
    return (da + db) / cw


@njit(cache=True)
def _frontwall_pairs(el, wp, sgn, R, cw, lam_w, a, dref, rfw, ns):
    """Specular front-wall echo for each (tx, rx) pair: min over surface point of the water legs."""
    ne = el.shape[0]
    tau = np.empty((ne, ne))
    amp = np.empty((ne, ne))
    gr = 0.6180339887498949
    for i in range(ne):
        for j in range(ne):
            xa = el[i]
            xb = el[j]
            # The specular point of a curved surface can lie well outside the pair's own span, so search
            # the whole aperture (plus margin).
            lo = el[0] - 3e-3
            hi = el[el.shape[0] - 1] + 3e-3
            h = (hi - lo) / (ns - 1)
            best = 1e300
            kb = 0
            for k in range(ns):
                c = _fw_cost(lo + k * h, xa, xb, wp, sgn, R, cw)
                if c < best:
                    best = c
                    kb = k
            p = lo + max(kb - 1, 0) * h
            q = lo + min(kb + 1, ns - 1) * h
            c1 = q - gr * (q - p)
            d1 = p + gr * (q - p)
            fc = _fw_cost(c1, xa, xb, wp, sgn, R, cw)
            fd = _fw_cost(d1, xa, xb, wp, sgn, R, cw)
            for _ in range(60):
                if fc < fd:
                    q = d1
                    d1 = c1
                    fd = fc
                    c1 = q - gr * (q - p)
                    fc = _fw_cost(c1, xa, xb, wp, sgn, R, cw)
                else:
                    p = c1
                    c1 = d1
                    fc = fd
                    d1 = p + gr * (q - p)
                    fd = _fw_cost(d1, xa, xb, wp, sgn, R, cw)
            xs = 0.5 * (p + q)
            zs = wp + sgn * sag_nb(xs, R)
            da = math.sqrt((xs - xa) * (xs - xa) + zs * zs)
            db = math.sqrt((xs - xb) * (xs - xb) + zs * zs)
            tau[i, j] = (da + db) / cw
            amp[i, j] = (rfw * _directivity(math.atan2(xs - xa, zs), a, lam_w)
                         * _directivity(math.atan2(xs - xb, zs), a, lam_w)
                         * math.sqrt(dref / da) * math.sqrt(dref / db))
    return tau, amp


@njit(cache=True)
def _backwall_pairs(T, g, rbw):
    """Specular backwall echo per pair: min over backwall grid point of summed one-way times."""
    ne = T.shape[0]
    m = T.shape[1]
    tau = np.empty((ne, ne))
    amp = np.empty((ne, ne))
    for i in range(ne):
        for j in range(ne):
            best = 1e300
            kb = 0
            for k in range(m):
                s = T[i, k] + T[j, k]
                if s < best:
                    best = s
                    kb = k
            val = best
            if 0 < kb < m - 1:
                y0 = T[i, kb - 1] + T[j, kb - 1]
                y2 = T[i, kb + 1] + T[j, kb + 1]
                den = y0 - 2.0 * best + y2
                if den > 0.0:
                    delta = 0.5 * (y0 - y2) / den
                    if delta > 1.0:
                        delta = 1.0
                    if delta < -1.0:
                        delta = -1.0
                    val = best - 0.25 * (y0 - y2) * delta
            tau[i, j] = val
            amp[i, j] = rbw * g[i, kb] * g[j, kb]
    return tau, amp


@njit(cache=True)
def _add_pulses(data, t0, fs, f0, Tb, taus, amps):
    ne = taus.shape[0]
    E = taus.shape[2]
    nt = data.shape[2]
    half = 0.5 * Tb
    hw = int(math.ceil(half * fs)) + 1
    wc = 2.0 * math.pi / Tb
    w0 = 2.0 * math.pi * f0
    for j in range(ne):
        for r in range(ne):
            for e in range(E):
                A = amps[j, r, e]
                if A == 0.0:
                    continue
                tc = taus[j, r, e]
                ic = int(round((tc - t0) * fs))
                for i in range(max(ic - hw, 0), min(ic + hw + 1, nt)):
                    t = t0 + i / fs - tc
                    if abs(t) < half:
                        w = 0.5 * (1.0 + math.cos(wc * t))
                        data[j, r, i] += A * w * math.sin(w0 * t)


def simulate_fmc(specimen: Specimen, cfg: Config, rng: np.random.Generator | None = None) -> FMC:
    """Simulate the full matrix capture (n_el, n_el, n_t) of a specimen."""
    if rng is None:
        rng = np.random.default_rng(cfg.seed)
    el = element_positions(cfg)
    surf = specimen.surface
    wp, sgn, R = surf.params()
    imm = surf.immersion
    cw, cs, f0, fs = cfg.c_water, cfg.c_steel, cfg.f0, cfg.fs
    lam_first = cfg.lambda_water if imm else cfg.lambda_steel
    a = cfg.elem_width
    alpha = cfg.alpha_steel
    Tb = cfg.toneburst_duration
    half = 0.5 * Tb

    taus: list[np.ndarray] = []
    amps: list[np.ndarray] = []
    if specimen.scatterers:
        px = np.array([s.x for s in specimen.scatterers], dtype=float)
        pz = np.array([s.z for s in specimen.scatterers], dtype=float)
        T, g = _leg_table(el, px, pz, wp, sgn, R, cw, cs, imm, NS_FERMAT, a, lam_first, DREF, alpha)
        for k, sc in enumerate(specimen.scatterers):
            taus.append(T[:, k][:, None] + T[:, k][None, :])
            amps.append((sc.diameter / DREF) * np.outer(g[:, k], g[:, k]))
    if imm:
        tau_fw, amp_fw = _frontwall_pairs(el, wp, sgn, R, cw, cfg.lambda_water, a, DREF,
                                          _front_reflection(cfg), NS_FW)
        taus.append(tau_fw)
        amps.append(amp_fw)
    xb = np.linspace(el[0] - 3e-3, el[-1] + 3e-3, NB_GRID)
    zb = surf.z(xb) + specimen.thickness
    Tb_tab, gb = _leg_table(el, xb, zb, wp, sgn, R, cw, cs, imm, NS_FERMAT, a, lam_first, DREF, alpha)
    tau_bw, amp_bw = _backwall_pairs(Tb_tab, gb, R_BACKWALL)
    taus.append(tau_bw)
    amps.append(amp_bw)

    tau_all = np.stack(taus, axis=2)
    amp_all = np.stack(amps, axis=2)
    t0 = float(tau_all.min() - 2.0 * Tb - 2.0 / fs)
    nt = int(math.ceil((float(tau_all.max()) + half - t0) * fs)) + 4
    data = np.zeros((el.size, el.size, nt), dtype=np.float32)
    _add_pulses(data, t0, fs, f0, Tb, tau_all, amp_all)
    if cfg.noise_std > 0.0:
        data += rng.normal(0.0, cfg.noise_std, data.shape).astype(np.float32)
    return FMC(data=data, fs=fs, t0=t0, el_x=el, cfg=cfg, specimen=specimen)


def _front_reflection(cfg: Config) -> float:
    """Pressure reflection coefficient, water incident on steel (magnitude)."""
    zs = cfg.rho_steel * cfg.c_steel
    zw = cfg.rho_water * cfg.c_water
    return abs((zs - zw) / (zs + zw))


def _simulate_job(job):
    specimen, cfg, seed, reduce = job
    fmc = simulate_fmc(specimen, cfg, np.random.default_rng(seed))
    return reduce(fmc) if reduce is not None else fmc


def simulate_fmc_batch(specimens: Sequence[Specimen], cfg: Config, seeds: Sequence[int],
                       workers: int | None = None, reduce=None) -> list:
    """Simulate many specimens in parallel processes (workers default: NCPU env var or all cores).

    reduce: optional picklable function applied to each FMC inside its worker (e.g. compute an image or a
    metric there). Returning full FMC arrays through the process pipe is the bottleneck for large batches.
    """
    if len(seeds) != len(specimens):
        raise ValueError("specimens and seeds must have the same length")
    if workers is None:
        workers = int(os.environ.get("NCPU", os.cpu_count() or 1))
    jobs = [(sp, cfg, int(sd), reduce) for sp, sd in zip(specimens, seeds)]
    if workers <= 1 or len(jobs) <= 1:
        return [_simulate_job(j) for j in jobs]
    chunk = max(1, len(jobs) // (4 * workers))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_simulate_job, jobs, chunksize=chunk))
