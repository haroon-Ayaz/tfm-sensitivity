"""Benchmark FMC simulation and TFM throughput on a 64-element array at a realistic grid.

Grid: 40 x 40 mm region at 0.3 mm pixels (lambda/4 in steel is ~0.3 mm at 5 MHz).
Usage: .venv/bin/python scripts/bench_tfm.py [n_cases]     (NCPU env var sets worker count)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tfmsens.config import load_config
from tfmsens.imaging import peak_amplitude, tfm
from tfmsens.imaging.tfm import resolve_backend
from tfmsens.sim.fmc import simulate_fmc, simulate_fmc_batch
from tfmsens.sim.geometry import Scatterer, Specimen, Surface


def _peak_at_hole(fmc):
    """Worker-side reduction: TFM image of a case, reduced to one number (keeps pipes small)."""
    x = np.arange(-20e-3, 20e-3 + 0.15e-3, 0.3e-3)
    z = np.arange(20e-3, 40e-3 + 0.15e-3, 0.3e-3)
    img = tfm(fmc, x, z, surface=None, backend="numba")
    return peak_amplitude(img, x, z, 0.0, 30e-3, 1e-3)


def _case(k: int, surface: Surface) -> Specimen:
    rng = np.random.default_rng(1000 + k)
    x = float(rng.uniform(-8e-3, 8e-3))
    z = float(rng.uniform(15e-3, 35e-3))
    return Specimen(surface, 40e-3, (Scatterer(x, z, 1.5e-3),))


def main(argv: list[str]) -> None:
    n = int(argv[1]) if len(argv) > 1 else 200
    cfg = load_config()
    workers = int(os.environ.get("NCPU", os.cpu_count() or 1))
    print(f"cores/workers: {workers}, numba threads: {os.environ.get('NUMBA_NUM_THREADS')}, backend: "
          f"{resolve_backend('auto')}, cases: {n}")

    contact = Surface("contact")
    specs = [_case(k, contact) for k in range(n)]
    simulate_fmc(specs[0], cfg)
    t = time.perf_counter()
    for s in specs[:50]:
        simulate_fmc(s, cfg)
    print(f"contact simulate_fmc, serial:        {50 / (time.perf_counter() - t):8.1f} sims/s")

    t = time.perf_counter()
    simulate_fmc_batch(specs, cfg, range(n), workers=workers, reduce=_peak_at_hole)
    dt = time.perf_counter() - t
    print(f"contact batch + TFM in workers:      {n / dt:8.1f} sim+image/s  ({workers} workers)")

    t = time.perf_counter()
    simulate_fmc_batch(specs, cfg, range(n), workers=workers)
    dt = time.perf_counter() - t
    print(f"contact batch, FMC returned:         {n / dt:8.1f} sims/s  (pipe-bound)")

    fmcs = [simulate_fmc(s, cfg) for s in specs[:20]]
    x = np.arange(-20e-3, 20e-3 + 0.15e-3, 0.3e-3)
    z = np.arange(5e-3, 45e-3 + 0.15e-3, 0.3e-3)
    tfm(fmcs[0], x, z, None)
    t = time.perf_counter()
    for f in fmcs:
        tfm(f, x, z, None)
    print(f"naive TFM (numba, {x.size}x{z.size} px): {len(fmcs) / (time.perf_counter() - t):8.1f} images/s")

    imm = Surface("convex", water_path=20e-3, radius=40e-3)
    imm_specs = [Specimen(imm, 40e-3, s.scatterers) for s in specs[:20]]
    imm_fmcs = [simulate_fmc(s, cfg) for s in imm_specs]
    t = time.perf_counter()
    tfm(imm_fmcs[0], x, z, imm)
    print(f"surface-adaptive: Fermat table build + 1 image: {time.perf_counter() - t:6.2f} s")
    t = time.perf_counter()
    for f in imm_fmcs:
        tfm(f, x, z, imm)
    print(f"surface-adaptive TFM (cached table): {len(imm_fmcs) / (time.perf_counter() - t):8.1f} images/s")


if __name__ == "__main__":
    main(sys.argv)
