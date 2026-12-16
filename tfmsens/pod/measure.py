"""Measure peak amplitudes for case tables.

Imaging modes (each case is simulated once, then imaged once per mode):
  naive     tfm(surface=None): straight rays at c_steel from the array (ignores the surface)
  adaptive  tfm(surface=extract_surface(clean_fmc)): surface profile estimated from a separate noise-free
            surface-finding acquisition of the same part (real systems find the front wall in a high-gain
            pass; at the studied noise levels a single noisy frame's front wall is too weak to fit)
  known     tfm(surface=true Surface): only for calibration blocks whose geometry is known

physics="real" uses tfmsens.sim / tfmsens.imaging; physics="stub" uses tests/stub_physics.py.
Default is ONE process: the Numba TFM and simulation kernels are already multi-threaded (prange over
pixels), so a process pool on top oversubscribes the cores and was measured slower (laptop M4: 9.7 cases/s
in one process; pod: serial 8.1 vs pool 4.0). Pass workers > 1 only for single-threaded backends.
Every call prints cases/s and wall time.
"""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROI_HALF = 4e-3      # m, half width of the imaging window around the expected hole
ROI_N = 41           # pixels per side (~0.2 mm)
PEAK_RADIUS = 1.0e-3 # m, neighbourhood for the peak search
THICKNESS = 0.060    # m, backwall depth (matches cad/reference_block.json)


def ncpu() -> int:
    return int(os.environ.get("NCPU", os.cpu_count() or 1))


def _init_worker():
    """One numba thread per worker process: workers x threads must not exceed the cores."""
    os.environ["NUMBA_NUM_THREADS"] = "1"
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass


def _real_chunk(cases: np.ndarray, cfg_dict: dict, imagings: tuple, backend: str, thickness: float):
    from tfmsens.config import Config
    from tfmsens.imaging import extract_surface, peak_amplitude, tfm
    from tfmsens.sim.fmc import simulate_fmc
    from tfmsens.sim.geometry import Scatterer, Specimen, Surface

    cfg = Config(**cfg_dict)
    out = {m: np.zeros(len(cases)) for m in imagings}
    for i, c in enumerate(cases):
        kind = str(c["kind"]); wp = float(c["water_path"]); radius = float(c["radius"])
        x = float(c["x"]); depth = float(c["depth"]); seed = int(c["seed"])
        surf = Surface(kind=kind, water_path=wp, radius=radius)
        zh = float(np.asarray(surf.z(np.array([x])), float)[0]) + depth
        spec = Specimen(surface=surf, thickness=thickness,
                        scatterers=(Scatterer(x=x, z=zh, diameter=float(c["diameter"])),))
        cfg_i = dataclasses.replace(cfg, noise_std=float(c["noise"]), seed=seed)
        fmc = simulate_fmc(spec, cfg_i, rng=np.random.default_rng(seed))
        xr = x + np.linspace(-ROI_HALF, ROI_HALF, ROI_N)
        zr = zh + np.linspace(-ROI_HALF, ROI_HALF, ROI_N)
        surf_est = None
        for m in imagings:
            if m == "naive" or kind == "contact":
                s = None
            elif m == "known":
                s = surf
            else:  # adaptive: surface from a separate noise-free surface-finding acquisition of the same part
                if surf_est is None:
                    clean = simulate_fmc(spec, dataclasses.replace(cfg, noise_std=0.0, seed=seed),
                                         rng=np.random.default_rng(seed))
                    surf_est = extract_surface(clean)
                s = surf_est
            img = tfm(fmc, xr, zr, surface=s, backend=backend)
            out[m][i] = peak_amplitude(img, xr, zr, x, zh, radius=PEAK_RADIUS)
    return out


def _stub_chunk(cases: np.ndarray, imagings: tuple, seed: int):
    sys.path.insert(0, str(ROOT / "tests"))
    from stub_physics import stub_peak

    rng = np.random.default_rng(seed)
    out = {}
    for m in imagings:
        out[m] = stub_peak(cases["diameter"], cases["depth"], cases["x"], cases["kind"].astype(str),
                           cases["water_path"], cases["radius"], cases["noise"], m, rng)
    return out


def measure(cases: np.ndarray, *, physics: str = "real", imagings=("naive",), cfg=None,
            backend: str = "auto", workers: int | None = None, chunk: int | None = None,
            thickness: float = THICKNESS, label: str = "sweep") -> dict[str, np.ndarray]:
    imagings = tuple(imagings)
    t0 = time.perf_counter()
    n = len(cases)
    if physics == "stub":
        res = _stub_chunk(cases, imagings, seed=int(cases["seed"][0]) if n else 0)
        dt = time.perf_counter() - t0
        print(f"[{label}] stub physics: {n} cases in {dt:.2f} s ({n / max(dt, 1e-9):.0f} cases/s)")
        return res
    if cfg is None:
        from tfmsens.config import load_config
        cfg = load_config()
    cfg_dict = dataclasses.asdict(cfg)
    workers = workers or 1
    chunk = chunk or max(1, int(np.ceil(n / (workers * 4))))
    pieces = [cases[i:i + chunk] for i in range(0, n, chunk)]
    if workers <= 1:  # one process: let the Numba prange kernels use every core
        parts = [_real_chunk(p, cfg_dict, imagings, backend, thickness) for p in pieces]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_real_chunk, p, cfg_dict, imagings, backend, thickness) for p in pieces]
            parts = [f.result() for f in futs]
    res = {m: np.concatenate([p[m] for p in parts]) for m in imagings}
    dt = time.perf_counter() - t0
    print(f"[{label}] real physics: {n} cases, {len(imagings)} imaging mode(s), workers={workers}, "
          f"wall {dt:.1f} s, {n / max(dt, 1e-9):.2f} cases/s")
    return res


def blank_floor(noise_abs_levels, *, kind: str, water_path: float, radius: float, imagings, physics: str,
                cfg=None, backend: str = "numba", n_blank: int = 60, seed: int = 991,
                quantile: float = 0.99, workers=None, label: str = "noise floor", return_raw: bool = False):
    """Noise-floor amplitude per (imaging, noise level): quantile of peak values from blank acquisitions
    (a hole of 1e-7 m, i.e. no echo, with the same noise). Returns {imaging: {noise_abs: floor}};
    with return_raw=True returns (floors, blank_cases, blank_peaks) so callers can compute false-call rates."""
    from tfmsens.pod.cases import make_cases

    levels = tuple(float(v) for v in noise_abs_levels)
    cases = make_cases(n_blank, seed=seed, kind=kind, noise_levels=levels, water_path=water_path,
                       radius=radius, d_range=(1e-7, 1e-7))
    meas = measure(cases, physics=physics, imagings=tuple(imagings), cfg=cfg, backend=backend,
                   workers=workers, label=label)
    out = {}
    for im in imagings:
        out[im] = {}
        for lv in levels:
            m = np.isclose(cases["noise"], lv)
            out[im][lv] = float(np.quantile(meas[im][m], quantile))
    if return_raw:
        return out, cases, meas
    return out
