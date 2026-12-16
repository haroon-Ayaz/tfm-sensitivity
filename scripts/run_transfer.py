"""Phase 5 + 6: transfer of a flat-block calibration to curved (convex, concave) immersion parts.

Each approach is run on the same simulated cases (one FMC per case, imaged naive and adaptive).
Geometry-corrected threshold: a curved reference block (same holes, same curvature) is measured
with surface-adaptive TFM; threshold(z) is shifted by its level minus the flat-block level at z.

usage: .venv/bin/python scripts/run_transfer.py [--physics real|stub] [--n 300] [--workers N]
Writes results/transfer_pod.json, results/transfer_pod.png, results/calibration_geometry.json.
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
from tfmsens.calib.dac import Curve, to_db  # noqa: E402
from tfmsens.pod.analysis import plot_pod, save_json  # noqa: E402
from tfmsens.pod.cases import make_cases  # noqa: E402
from tfmsens.pod.measure import blank_floor, measure  # noqa: E402
from tfmsens.pod.stats import analyse  # noqa: E402
from tfmsens.transfer.approaches import APPROACHES, IMAGING, LABELS, approach_margin, noise_bounds  # noqa: E402
from tfmsens.transfer.geometry import array_distance  # noqa: E402

NOISE_REL = (0.3, 2.0, 5.0, 8.0)  # per-A-scan noise std relative to the reference-hole amplitude. TFM sums 4096 A-scans, so the imaged noise floor is ~17x lower: these put it at roughly 3%, 23%, 57% and 92% of the -6 dB detection threshold (checked by a 40-case pilot)
N_DB = 6.0
WATER_PATH = 0.015          # m, array to surface distance at the centre
RADIUS = 0.100              # m, curvature radius of convex and concave parts
CURVED = ("convex", "concave")
KINDS = ("flat",) + CURVED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", default="real", choices=["real", "stub"])
    ap.add_argument("--n", type=int, default=300, help="cases per noise level per part geometry")
    ap.add_argument("--workers", type=int, default=None, help="default 1: the Numba kernels are already multi-threaded")
    ap.add_argument("--n-blank", type=int, default=200, help="blank (no-hole) acquisitions per noise level and geometry")
    ap.add_argument("--backend", default="numba", help="numba (CPU workers) or torch; GPU only when free")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t_start = time.perf_counter()
    OUTDIR = ROOT / "results" / ("" if args.physics == "real" else "stub")
    cfg = None
    if args.physics == "real":
        from tfmsens.config import load_config
        cfg = load_config()
    block = load_block()
    z_ref = WATER_PATH + Z_REF_DEPTH

    # Flat immersion calibration block, geometry known (correct imaging for a flat surface)
    flat_res = measure_holes(block, physics=args.physics, cfg=cfg, kind="flat", water_path=WATER_PATH,
                             radius=float("inf"), imaging="known", seed=args.seed, label="flat block")
    cal_flat = calibrate_from_holes(flat_res, z_ref=z_ref, n_db=N_DB)
    flat_flat = flatness_report(cal_flat, flat_res)
    ref_amp = 10.0 ** (cal_flat.ref_db / 20.0)

    # Curved reference blocks, surface-adaptive imaging; geometry offset per curved kind
    cal_geom, geom_report = {}, {}
    for kind in CURVED:
        res_c = measure_holes(block, physics=args.physics, cfg=cfg, kind=kind, water_path=WATER_PATH,
                              radius=RADIUS, imaging="adaptive", seed=args.seed + 1, label=f"{kind} ref")
        same = np.array(flat_res["id"]) == np.array(res_c["id"])
        assert same.all()
        cal_c_levels = to_db(res_c["amp"])
        cal_f_levels = to_db(flat_res["amp"])
        m = np.array([s == "A" and r == "cal" for s, r in zip(flat_res["set"], flat_res["role"])])
        geo = Curve(np.sort(flat_res["z"][m]), (cal_c_levels - cal_f_levels)[m][np.argsort(flat_res["z"][m])])
        cal_geom[kind] = calibrate_from_holes(flat_res, z_ref=z_ref, n_db=N_DB, geometry=geo)
        geom_report[kind] = {"offset_db_at_depths": {str(round(z, 6)): float(v) for z, v in
                             zip(geo.depths, geo.level_db)}, "adaptive_ref_flatness":
                             flatness_report(cal_geom[kind], res_c)["A_cal"]}

    # Part cases: flat immersion (baseline) and curved, three noise levels each
    cases_by_kind = {}
    for ki, kind in enumerate(KINDS):
        parts = []
        for i, rel in enumerate(NOISE_REL):
            parts.append(make_cases(args.n, seed=args.seed + 100 * (ki + 1) + 10 * i, kind=kind,
                                    noise_levels=(rel * ref_amp,), water_path=WATER_PATH,
                                    radius=RADIUS if kind in CURVED else float("inf"),
                                    id_offset=(ki * len(NOISE_REL) + i) * args.n))
        cases_by_kind[kind] = np.concatenate(parts)

    results = {}
    groups_noise = np.repeat(np.array(NOISE_REL), args.n)
    for kind in KINDS:
        cases = cases_by_kind[kind]
        imagings = ("known",) if kind == "flat" else ("naive", "adaptive")
        meas = measure(cases, physics=args.physics, imagings=imagings, cfg=cfg, backend=args.backend,
                       workers=args.workers, label=f"{kind} parts")
        z = array_distance(kind, WATER_PATH, RADIUS if kind in CURVED else float("inf"),
                           cases["x"], cases["depth"])
        noise_abs = cases["noise"]
        rad = RADIUS if kind in CURVED else float("inf")
        floor, bcases, bmeas = blank_floor(np.unique(noise_abs), kind=kind, water_path=WATER_PATH, radius=rad,
                                           imagings=imagings, physics=args.physics, cfg=cfg, backend=args.backend,
                                           workers=args.workers, n_blank=args.n_blank,
                                           label=f"{kind} noise floor", return_raw=True)
        bz = array_distance(kind, WATER_PATH, rad, bcases["x"], bcases["depth"])
        floor_by_im = {im: np.array([floor[im][float(v)] for v in noise_abs]) for im in imagings}
        if kind == "flat":
            approaches = {"baseline": ("known", cal_flat, None)}
        else:
            approaches = {a: (IMAGING[a], cal_flat, cal_geom.get(kind)) for a in APPROACHES}
        for name, (im, cal, geo_cal) in approaches.items():
            if name == "adaptive_geomthr" and geo_cal is None:
                continue
            amp = meas[im]
            y = approach_margin(name if name != "baseline" else "flat_naive", amp, z, cal, geo_cal)
            lo, hi = noise_bounds(floor_by_im[im], ref_amp, z, cal)
            # false-call rate: blank acquisitions (no hole) that clear this approach's threshold
            bcall = approach_margin(name if name != "baseline" else "flat_naive", bmeas[im], bz, cal, geo_cal) >= 0.0
            per = {}
            # method per (kind, approach) is recorded inside each analyse() dict
            for rel in NOISE_REL:
                m = np.isclose(noise_abs, rel * ref_amp)
                if m.sum() < 3:
                    continue
                per[f"{rel:g}"] = {**analyse(cases["diameter"][m], y[m], lo[m], hi[m]),
                                   "noise_rel_to_ref": rel,
                                   "false_call_rate": float(bcall[np.isclose(bcases["noise"], rel * ref_amp)].mean()),
                                   "n_blank": int(np.isclose(bcases["noise"], rel * ref_amp).sum())}
            results.setdefault(kind, {})[name] = per
            print(f"[{kind}] {name}: " + ", ".join(
                f"noise {float(k)*100:.0f}%: a90/95={v['a90_95']*1e3:.3f} mm, FC {v['false_call_rate']*100:.1f}%" for k, v in per.items()))

    # Headline: a90/95 per approach, curved kinds, against the flat-immersion baseline
    headline = {}
    for kind in CURVED:
        for name in ("baseline_flat",) + APPROACHES:
            key = name
            src = results["flat"]["baseline"] if name == "baseline_flat" else results[kind].get(name, {})
            headline.setdefault(kind, {})[key] = {k: v["a90_95"] for k, v in src.items()}
    out = {"physics": args.physics, "n_per_noise": args.n, "water_path_m": WATER_PATH,
           "radius_m": RADIUS, "n_db": N_DB, "labels": LABELS,
           "flat_calibration_flatness": flat_flat, "geometry": geom_report,
           "results": results, "headline_a90_95_m": headline,
           "wall_seconds_total": time.perf_counter() - t_start,
           "noise_rel_to_ref": list(NOISE_REL)}
    save_json(out, OUTDIR / "transfer_pod.json")
    save_json(geom_report, OUTDIR / "calibration_geometry.json")
    for kind in CURVED:
        k = f"{NOISE_REL[1]:g}"
        series = {LABELS["baseline"]: results["flat"]["baseline"][k]}
        for a in APPROACHES:
            if a in results[kind]:
                series[LABELS[a]] = results[kind][a][k]
        plot_pod(series, OUTDIR / f"transfer_pod_{kind}.png",
                 f"{kind} immersion, noise {NOISE_REL[1]*100:g}% of ref: transfer approaches")
    print(f"total wall {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
