# Technical report: calibration transfer for phased-array inspection of curved parts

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
  6 dB below the reference level. Calibration status: Reference level -27.60 dB at 20 mm; threshold 6 dB below. Same-size flatness after TCG (peak-to-peak): A_cal: 0.00 dB, A_check: 0.34 dB, B_cal: 0.00 dB, A_all: 0.34 dB. Physics: real.
- POD: censored (Tobit) fit of log margin against log size; POD(a) = Phi((b0 + b1 ln a)/sigma);
  a90/95 is the one-sided 95% upper confidence bound on a90 by the delta method (MIL-HDBK-1823A style).

## Results

Flat geometry (phase 4): see `results/flat_pod.json`.

| Noise (% of ref, per A-scan) | a90 | a90/95 | false-call rate | n cases | n blanks | low-censored | converged |
|---|---|---|---|---|---|---|---|
| 30 | 0.76 mm | 0.77 mm | 0.0% | 400 | 400 | 0 | True |
| 200 | 0.79 mm | 0.80 mm | 0.0% | 400 | 400 | 1 | True |
| 500 | 0.75 mm | 0.76 mm | 0.0% | 400 | 400 | 50 | True |
| 800 | 0.70 mm | 0.72 mm | 6.2% | 400 | 400 | 118 | True |

Noise is additive Gaussian per A-scan, given as a multiple of the reference-hole amplitude. TFM sums
4096 A-scans, so the imaged noise floor is far lower than the per-A-scan level. The false-call rate is
the share of blank acquisitions (no hole, same noise) whose peak clears the threshold; 0 of N blanks
means the rate is below about 3/N at 95% confidence. Read every a90 next to its false-call rate: at the
highest noise levels the peak search adds noise to small-hole echoes, so a90 can fall while false calls
rise. That is a threshold trade-off, not better detection.


Curved parts (phase 6): see `results/transfer_pod.json`.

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

- 2D, simulated, isotropic steel, no grain noise, no mode conversion beyond the model.
- Point scatterers for side-drilled holes; no hole-to-hole interaction study.
- Noise is additive Gaussian in the FMC; noise levels are relative to the reference-hole amplitude.
- Geometry correction uses one curved reference block per curvature; lateral variation is not modelled.
- Surface-adaptive imaging uses the surface found from a separate noise-free surface-finding acquisition
  of the same part. Per-frame surface extraction at these noise levels was not usable (front-wall SNR in a
  single pulse-echo A-scan is about 6 at the lowest level) and is not studied.
- k-wave cross-check and CNN comparison were not run. FreeCAD macro was not executed.
- Results depend on the chosen threshold (6 dB below reference) and on the ROI and peak search.
