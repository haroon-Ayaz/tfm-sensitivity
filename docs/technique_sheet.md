# Technique sheet: phased-array calibration and detection on curved components

Scope: simulated study. This sheet describes the procedure the simulation was built to test. It has
not been validated on hardware. Values in brackets are the study's settings; replace them with your
procedure's values after a qualification run.

## 1. Equipment

- Linear phased array, 64 elements, 0.6 mm pitch, 5 MHz centre frequency [study settings].
- Full matrix capture (FMC) instrument with at least 50 MHz sampling.
- Immersion tank or water-path shoe giving a fixed array-to-surface distance (water path) [15 mm].
- Flat reference block of the same steel (longitudinal velocity about 5900 m/s), with side-drilled holes
  of two sizes at 10, 20, 30 and 40 mm depth (see `cad/reference_block.json`).

## 2. Set-up

1. Couple the array in water at the water path used for the part. Keep it fixed for the whole job.
2. Acquire FMC on the reference block. Check the front-wall echo lies at the expected water path.
3. Record the backwall echo. Check its time against the known thickness.

## 3. Calibration on the flat block

1. Image each calibration hole with TFM at the flat-surface delay law. Record the peak amplitude in a
   window of about one wavelength (1 mm) around the expected hole position.
2. Build the DAC curve: peak level (dB) against array distance, for the larger size set.
3. Set the reference level at the reference depth (20 mm below the surface). Build the TCG so every
   echo is corrected to that level at its depth.
4. Check flatness: holes of the same size at depths not used for the DAC must read within 1 dB of the
   reference after TCG. If not, stop and review the gain curve before going on.
5. Set the detection threshold 6 dB below the reference level [study setting]. Record it with the
   calibration date and the water path.

## 4. Curved components: choose one of the three approaches

- **Flat calibration with naive TFM** (baseline; expect the largest loss). Use only as a lower bound.
- **Flat calibration with surface-adaptive TFM.** Estimate the front-surface profile from the
  front-wall echoes in the same FMC data, then image with refraction at the water-steel interface.
- **Surface-adaptive TFM with a geometry-corrected threshold.** Also calibrate on a curved reference
  block of the same curvature. Shift the threshold, at each depth, by the level difference between
  the curved and flat reference blocks.

Use the third approach when a90/95 for the curved part must be reported against the flat baseline.

## 5. Scan plan

- Lateral scan at constant water path, with the array index step at or below half a wavelength.
- Scan the full curved zone. The imaging window must extend at least 4 mm either side of the expected
  hole position so that refraction shifts are captured.
- Record the surface profile on each scan line.

## 6. Acceptance and reporting

For each indication above the threshold, record: position in the part, depth below the local
surface, corrected level in dB, calibration identifier, surface profile identifier, and the imaging
approach used. Report the detection limit as a90/95 for the approach used, with the number of cases
and the noise level behind it.

## 7. Limitations

Two-dimensional, simulated, isotropic steel, point-scatterer holes, no grain noise. Field use needs
a qualification trial on real parts with real defects before the threshold is relied on.
