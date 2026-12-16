"""Phase 3 + 4: flat-block calibration, then POD on flat (contact) geometry for several noise levels.

usage: .venv/bin/python scripts/run_flat_pod.py [--physics real|stub] [--n 400] [--workers N]
Writes results/calibration_flat.json, results/flat_pod.json, results/flat_pod.png.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tfmsens.calib.block import load_block  # noqa: E402
from tfmsens.calib.calibrate import Z_REF_DEPTH, calibrate_from_holes, flatness_report, measure_holes  # noqa: E402
from tfmsens.pod.analysis import grouped, plot_pod, save_json  # noqa: E402
from tfmsens.pod.cases import make_cases  # noqa: E402
from tfmsens.pod.measure import blank_floor, measure  # noqa: E402
from tfmsens.transfer.approaches import noise_bounds  # noqa: E402
from tfmsens.transfer.geometry import array_distance  # noqa: E402

NOISE_REL = (0.3, 2.0, 5.0, 8.0)  # per-A-scan noise std relative to the reference-hole amplitude. TFM sums 4096 A-scans, so the imaged noise floor is ~17x lower: these put it at roughly 3%, 23%, 57% and 92% of the -6 dB detection threshold (checked by a 40-case pilot)
N_DB = 6.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", default="real", choices=["real", "stub"])
    ap.add_argument("--n", type=int, default=400, help="cases per noise level")
    ap.add_argument("--workers", type=int, default=None, help="default 1: the Numba kernels are already multi-threaded")
    ap.add_argument("--n-blank", type=int, default=400, help="blank (no-hole) acquisitions per noise level")
    ap.add_argument("--backend", default="numba", help="numba (CPU workers) or torch; GPU only when free")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    t_start = time.perf_counter()
    OUTDIR = ROOT / "results" / ("" if args.physics == "real" else "stub")
    cfg = None
    if args.physics == "real":
        from tfmsens.config import load_config
        cfg = load_config()
    block = load_block()

    # Phase 3: calibration on the flat block (contact, naive == correct for a flat front surface)
    res = measure_holes(block, physics=args.physics, cfg=cfg, kind="contact", water_path=0.0,
                        radius=float("inf"), imaging="naive", seed=args.seed, label="flat block")
    cal = calibrate_from_holes(res, z_ref=Z_REF_DEPTH, n_db=N_DB)
    flat = flatness_report(cal, res)
    ref_amp = 10.0 ** (cal.ref_db / 20.0)
    save_json({"physics": args.physics, "z_ref_m": Z_REF_DEPTH, "n_db": N_DB, "ref_db": cal.ref_db,
               "threshold_db_at_ref": cal.threshold_db(Z_REF_DEPTH), "ref_amplitude": ref_amp,
               "dac_depths_m": cal.dac.depths.tolist(), "dac_db": cal.dac.level_db.tolist(),
               "tcg_gain_db_at_depths": cal.gain_db(cal.dac.depths).tolist(),
               "holes": {k: res[k] for k in ("id", "set", "role")} | {"z_m": res["z"].tolist(),
                         "amp": res["amp"].tolist()},
               "flatness": flat},
              OUTDIR / "calibration_flat.json")
    print("flatness (dB spread):", {k: round(v["spread_db"], 3) for k, v in flat.items() if k != "levels_db"})

    # Phase 4: POD sweep on flat geometry
    cases_all = []
    for i, rel in enumerate(NOISE_REL):
        c = make_cases(args.n, seed=args.seed + 10 * (i + 1), kind="contact",
                       noise_levels=(rel * ref_amp,), id_offset=i * args.n)
        cases_all.append(c)
    cases = np.concatenate(cases_all)
    meas = measure(cases, physics=args.physics, imagings=("naive",), cfg=cfg, backend=args.backend,
                   workers=args.workers, label="flat POD")
    amp = meas["naive"]
    z = array_distance("contact", 0.0, float("inf"), cases["x"], cases["depth"])
    floor, bcases, bmeas = blank_floor(np.unique(cases["noise"]), kind="contact", water_path=0.0,
                                       radius=float("inf"), imagings=("naive",), physics=args.physics, cfg=cfg,
                                       backend=args.backend, workers=args.workers, n_blank=args.n_blank,
                                       label="flat noise floor", return_raw=True)
    # False-call rate: blank acquisitions (no hole) whose peak clears the DAC threshold at that depth.
    bz = array_distance("contact", 0.0, float("inf"), bcases["x"], bcases["depth"])
    bcall = cal.detect(bmeas["naive"], bz)
    floor_arr = np.array([floor["naive"][float(v)] for v in cases["noise"]])
    y = cal.margin_log(amp, z)
    lo, hi = noise_bounds(floor_arr, ref_amp, z, cal)
    groups = np.repeat(np.array(NOISE_REL), args.n)
    per_noise = grouped(cases["diameter"], y, lo, hi, groups)
    for k, rel in zip(per_noise, NOISE_REL):
        per_noise[k]["noise_rel_to_ref"] = rel
        mb = np.isclose(bcases["noise"], rel * ref_amp)
        per_noise[k]["false_call_rate"] = float(bcall[mb].mean())
        per_noise[k]["n_blank"] = int(mb.sum())
    out = {"physics": args.physics, "n_cases": int(len(cases)), "n_per_noise": args.n,
           "geometry": "flat contact", "imaging": "naive (= correct for flat contact)",
           "noise_floor_amp": {f"{k:.6g}": v for k, v in floor["naive"].items()},
           "size_range_m": [float(cases["diameter"].min()), float(cases["diameter"].max())],
           "depth_range_m": [float(cases["depth"].min()), float(cases["depth"].max())],
           "per_noise": per_noise, "wall_seconds_total": time.perf_counter() - t_start}
    save_json(out, OUTDIR / "flat_pod.json")
    plot_pod({f"noise {r*100:.0f}% of ref": per_noise[k] for k, r in zip(per_noise, NOISE_REL)},
             OUTDIR / "flat_pod.png", "Flat block, contact: POD by noise level")
    for k, r in per_noise.items():
        print(f"noise {float(r['noise_rel_to_ref'])*100:.0f}% ref: a90={r['a90']*1e3:.3f} mm  "
              f"a90/95={r['a90_95']*1e3:.3f} mm  (n={r['n']}, cens_lo={r['n_low_censored']}, "
              f"converged={r['converged']}, false calls={r['false_call_rate']*100:.1f}% of {r['n_blank']} blanks)")


if __name__ == "__main__":
    main()
