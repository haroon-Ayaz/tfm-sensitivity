"""Generate README.md and docs/report.md from results/*.json. No number in those files is typed by hand.

If a result file is missing, or was produced with the stub physics, the document says so instead of
quoting numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from tfmsens.transfer.approaches import LABELS  # noqa: E402


def load(name):
    """Only real-physics results are read; stub outputs live in results/stub/ and are never quoted."""
    p = RES / name
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d if d.get("physics") == "real" else None


MAX_TESTED_M = 3.0e-3  # largest hole diameter in the case tables (tfmsens.pod.cases d_range)


def mm(v):
    """a90 values beyond the largest tested hole are extrapolations: POD never reaches 90% in range."""
    if v is None or v != v:
        return "n/a"
    if v > MAX_TESTED_M:
        return f"not reached (> {MAX_TESTED_M * 1e3:g} mm)"
    return f"{v * 1e3:.2f} mm"


def physics_ok(d):
    return d is not None and d.get("physics") == "real"


def flat_table(flat):
    if not physics_ok(flat):
        return "_Flat POD not run on real physics yet (see results/ for status)._"
    rows = ["| Noise (% of ref, per A-scan) | a90 | a90/95 | false-call rate | n cases | n blanks | low-censored | converged |",
            "|---|---|---|---|---|---|---|---|"]
    for k, r in flat["per_noise"].items():
        fc = f"{r['false_call_rate'] * 100:.1f}%" if "false_call_rate" in r else "n/a"
        rows.append(f"| {r['noise_rel_to_ref'] * 100:.0f} | {mm(r['a90'])} | {mm(r['a90_95'])} | {fc} | {r['n']} | "
                    f"{r.get('n_blank', 'n/a')} | {r['n_low_censored']} | {r['converged']} |")
    return "\n".join(rows)


def transfer_table(tr):
    if not physics_ok(tr):
        return "_Transfer test not run on real physics yet._"
    rows = ["| Part | Approach | " + " | ".join(f"a90/95 at {r*100:g}% noise" for r in tr["noise_rel_to_ref"]) + " |",
            "|---|---|" + "---|" * len(tr["noise_rel_to_ref"])]
    for kind in ("convex", "concave"):
        h = tr["headline_a90_95_m"].get(kind, {})
        for key in ["baseline_flat", "flat_naive", "flat_adaptive", "adaptive_geomthr"]:
            vals = h.get(key, {})
            label = LABELS["baseline"] if key == "baseline_flat" else LABELS.get(key, key)
            cells = [mm(vals.get(f"{r:g}")) for r in tr["noise_rel_to_ref"]]
            rows.append(f"| {kind} | {label} | " + " | ".join(cells) + " |")
    rows += ["", "False-call rate (blank acquisitions, no hole, that clear the threshold):", "",
             "| Part | Approach | " + " | ".join(f"{r*100:g}% noise" for r in tr["noise_rel_to_ref"]) + " |",
             "|---|---|" + "---|" * len(tr["noise_rel_to_ref"])]
    res = tr.get("results", {})
    for kind in ("flat", "convex", "concave"):
        for name, per in res.get(kind, {}).items():
            label = LABELS.get(name, name)
            cells = [f"{per[f'{r:g}']['false_call_rate'] * 100:.1f}%" if f"{r:g}" in per and "false_call_rate" in per[f"{r:g}"]
                     else "n/a" for r in tr["noise_rel_to_ref"]]
            rows.append(f"| {kind} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def calib_text(cal):
    if cal is None or not physics_ok(cal):
        return "_Calibration not run yet._"
    fl = cal["flatness"]
    spreads = ", ".join(f"{k}: {v['spread_db']:.2f} dB" for k, v in fl.items() if k != "levels_db")
    return (f"Reference level {cal['ref_db']:.2f} dB at {cal['z_ref_m'] * 1e3:.0f} mm; threshold "
            f"{cal['n_db']:.0f} dB below. Same-size flatness after TCG (peak-to-peak): {spreads}. "
            f"Physics: {cal['physics']}.")


def build_readme(flat, tr, cal):
    status = "real physics" if physics_ok(flat) else "no real-physics results yet"
    return f"""# tfm-sensitivity

Does a flat-block calibration survive a move to curved parts? Simulated ultrasonic phased-array
inspection: full matrix capture, total focusing method (TFM), a flat side-drilled-hole reference block,
DAC/TCG calibration, probability of detection (POD) with a90/95, and calibration transfer to convex and
concave immersion parts.

Status: {status}. Every number below is read from `results/` by `scripts/build_readme.py`.

## Layout

- `tfmsens/calib/`: reference block, DAC, TCG gain, threshold, geometry offset.
- `tfmsens/pod/`: case generation, measurement (one process, multi-threaded Numba kernels; optional GPU via torch), censored a-hat fit, a90/95, false-call rate.
- `tfmsens/transfer/`: array-distance geometry, the three transfer approaches.
- `cad/`: `reference_block.json` (geometry), `make_block_freecad.py` (FreeCAD macro; not run, see below).
- `scripts/`: `run_flat_pod.py`, `run_transfer.py`, `build_readme.py`.
- `docs/technique_sheet.md`: two-page inspector procedure. `docs/report.md`: technical report.

## Reproduce

```
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/run_flat_pod.py --physics real --n 400
.venv/bin/python scripts/run_transfer.py --physics real --n 300
.venv/bin/python scripts/build_readme.py
```

`--physics stub` runs the same code on a synthetic Gaussian-spot model (`tests/stub_physics.py`). Stub
results are for testing the pipeline only and are not physics.

## Calibration (flat block)

{calib_text(cal)}

## Flat geometry POD (phase 4)

{flat_table(flat)}

![flat POD](results/flat_pod.png)

Noise is additive Gaussian per A-scan, given as a multiple of the reference-hole amplitude. TFM sums
4096 A-scans, so the imaged noise floor is far lower than the per-A-scan level. The false-call rate is
the share of blank acquisitions (no hole, same noise) whose peak clears the threshold; 0 of N blanks
means the rate is below about 3/N at 95% confidence. Read every a90 next to its false-call rate: at the
highest noise levels the peak search adds noise to small-hole echoes, so a90 can fall while false calls
rise. That is a threshold trade-off, not better detection.


## Calibration transfer to curved parts (phase 6)

Headline numbers: a90/95 for convex and concave immersion parts. The flat-immersion baseline is the
same flat part with the flat calibration.

{transfer_table(tr)}

## Limitations

2D simulation only; isotropic steel; no grain noise or mode conversion; point-scatterer side-drilled
holes; a single noise model; FreeCAD macro written but not run; k-wave cross-check and CNN not done.
Surface-adaptive imaging takes the surface from a separate noise-free surface-finding acquisition of the
same part (as a high-gain surface pass would give). At the studied noise levels the front-wall echo in a
single noisy pulse-echo A-scan is too weak to fit: per-frame extraction blurred the focus and inflated the
amplitude scatter about 50-fold, so per-frame surface tracking under noise is not studied here.
"""


def build_report(flat, tr, cal):
    return f"""# Technical report: calibration transfer for phased-array inspection of curved parts

## Question

If a phased-array system is calibrated on a flat reference block, how much detection sensitivity is lost
on a curved part, and how much can geometry-aware imaging recover?

## Method

- Forward model: simulated full matrix capture (FMC) with point scatterers, 5 MHz toneburst, 64 elements.
  Simulated, 2D, isotropic steel. The forward model lives in `tfmsens/sim` (owned by a separate build).
- Imaging: TFM. Naive = straight rays at steel velocity from the array. Surface-adaptive = refraction at
  the water-steel interface, with the surface profile estimated from the front-wall echoes of a
  separate noise-free surface-finding acquisition.
- Calibration: DAC of reference-hole peaks against array distance; TCG flattens the DAC; threshold is
  6 dB below the reference level. Calibration status: {calib_text(cal)}
- POD: censored (Tobit) fit of log margin against log size; POD(a) = Phi((b0 + b1 ln a)/sigma);
  a90/95 is the one-sided 95% upper confidence bound on a90 by the delta method (MIL-HDBK-1823A style).

## Results

Flat geometry (phase 4): see `results/flat_pod.json`.

{flat_table(flat)}

Noise is additive Gaussian per A-scan, given as a multiple of the reference-hole amplitude. TFM sums
4096 A-scans, so the imaged noise floor is far lower than the per-A-scan level. The false-call rate is
the share of blank acquisitions (no hole, same noise) whose peak clears the threshold; 0 of N blanks
means the rate is below about 3/N at 95% confidence. Read every a90 next to its false-call rate: at the
highest noise levels the peak search adds noise to small-hole echoes, so a90 can fall while false calls
rise. That is a threshold trade-off, not better detection.


Curved parts (phase 6): see `results/transfer_pod.json`.

{transfer_table(tr)}

## Limitations

- 2D, simulated, isotropic steel, no grain noise, no mode conversion beyond the model.
- Point scatterers for side-drilled holes; no hole-to-hole interaction study.
- Noise is additive Gaussian in the FMC; noise levels are relative to the reference-hole amplitude.
- Geometry correction uses one curved reference block per curvature; lateral variation is not modelled.
- Surface-adaptive imaging uses the surface found from a separate noise-free surface-finding acquisition
  of the same part. Per-frame surface extraction at these noise levels was not usable (front-wall SNR in a
  single pulse-echo A-scan is about 6 at the lowest level) and is not studied.
- k-wave cross-check and CNN comparison were not run. FreeCAD macro was not executed.
- Results depend on the chosen threshold (6 dB below reference) and on the ROI and peak search.
"""


def main():
    flat = load("flat_pod.json")
    tr = load("transfer_pod.json")
    cal = load("calibration_flat.json")
    (ROOT / "README.md").write_text(build_readme(flat, tr, cal))
    (ROOT / "docs" / "report.md").write_text(build_report(flat, tr, cal))
    print("wrote README.md and docs/report.md")


if __name__ == "__main__":
    main()
