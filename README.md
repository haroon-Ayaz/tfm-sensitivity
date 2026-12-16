# tfm-sensitivity

Does a flat-block calibration survive a move to curved parts? Simulated ultrasonic phased-array
inspection: full matrix capture, total focusing method (TFM), a flat side-drilled-hole reference block,
DAC/TCG calibration, probability of detection (POD) with a90/95, and calibration transfer to convex and
concave immersion parts.

Status: real physics. Every number below is read from `results/` by `scripts/build_readme.py`.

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

Reference level -27.60 dB at 20 mm; threshold 6 dB below. Same-size flatness after TCG (peak-to-peak): A_cal: 0.00 dB, A_check: 0.34 dB, B_cal: 0.00 dB, A_all: 0.34 dB. Physics: real.

## Flat geometry POD (phase 4)

| Noise (% of ref, per A-scan) | a90 | a90/95 | false-call rate | n cases | n blanks | low-censored | converged |
|---|---|---|---|---|---|---|---|
| 30 | 0.76 mm | 0.77 mm | 0.0% | 400 | 400 | 0 | True |
| 200 | 0.79 mm | 0.80 mm | 0.0% | 400 | 400 | 1 | True |
| 500 | 0.75 mm | 0.76 mm | 0.0% | 400 | 400 | 50 | True |
| 800 | 0.70 mm | 0.72 mm | 6.2% | 400 | 400 | 118 | True |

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

| Part | Approach | a90/95 at 30% noise | a90/95 at 200% noise | a90/95 at 500% noise | a90/95 at 800% noise |
|---|---|---|---|---|---|
| convex | Flat part, flat calibration (baseline) | 0.77 mm | 0.81 mm | 0.78 mm | 0.72 mm |
| convex | 1. Flat calibration, naive TFM on curved part | not reached (> 3 mm) | not reached (> 3 mm) | not reached (> 3 mm) | not reached (> 3 mm) |
| convex | 2. Flat calibration, surface-adaptive TFM | 0.89 mm | 0.95 mm | 0.94 mm | 0.85 mm |
| convex | 3. Surface-adaptive TFM, geometry-corrected threshold | 0.77 mm | 0.79 mm | 0.75 mm | 0.66 mm |
| concave | Flat part, flat calibration (baseline) | 0.77 mm | 0.81 mm | 0.78 mm | 0.72 mm |
| concave | 1. Flat calibration, naive TFM on curved part | not reached (> 3 mm) | not reached (> 3 mm) | not reached (> 3 mm) | not reached (> 3 mm) |
| concave | 2. Flat calibration, surface-adaptive TFM | 0.73 mm | 0.74 mm | 0.70 mm | 0.64 mm |
| concave | 3. Surface-adaptive TFM, geometry-corrected threshold | 0.77 mm | 0.81 mm | 0.78 mm | 0.73 mm |

False-call rate (blank acquisitions, no hole, that clear the threshold):

| Part | Approach | 30% noise | 200% noise | 500% noise | 800% noise |
|---|---|---|---|---|---|
| flat | Flat part, flat calibration (baseline) | 0.0% | 0.0% | 0.0% | 6.0% |
| convex | 1. Flat calibration, naive TFM on curved part | 0.0% | 0.0% | 0.0% | 0.0% |
| convex | 2. Flat calibration, surface-adaptive TFM | 0.0% | 0.0% | 0.0% | 6.5% |
| convex | 3. Surface-adaptive TFM, geometry-corrected threshold | 0.0% | 0.0% | 0.5% | 18.5% |
| concave | 1. Flat calibration, naive TFM on curved part | 0.0% | 0.0% | 0.0% | 3.5% |
| concave | 2. Flat calibration, surface-adaptive TFM | 0.0% | 0.0% | 0.0% | 5.0% |
| concave | 3. Surface-adaptive TFM, geometry-corrected threshold | 0.0% | 0.0% | 0.0% | 2.0% |

## Limitations

2D simulation only; isotropic steel; no grain noise or mode conversion; point-scatterer side-drilled
holes; a single noise model; FreeCAD macro written but not run; k-wave cross-check and CNN not done.
Surface-adaptive imaging takes the surface from a separate noise-free surface-finding acquisition of the
same part (as a high-gain surface pass would give). At the studied noise levels the front-wall echo in a
single noisy pulse-echo A-scan is too weak to fit: per-frame extraction blurred the focus and inflated the
amplitude scatter about 50-fold, so per-frame surface tracking under noise is not studied here.
