"""Phase 3: reference block, DAC, TCG flatness and threshold."""
import numpy as np
import pytest

from stub_physics import stub_peak
from tfmsens.calib.block import load_block
from tfmsens.calib.calibrate import Z_REF_DEPTH, calibrate_from_holes, flatness_report
from tfmsens.calib.dac import build_calibration
from tfmsens.transfer.geometry import array_distance


def _stub_block_results(block, kind="contact", water_path=0.0, radius=float("inf")):
    rng = np.random.default_rng(0)
    holes = block.holes
    d = np.array([h.diameter for h in holes]); dep = np.array([h.depth for h in holes])
    x = np.array([h.x for h in holes])
    amp = stub_peak(d, dep, x, np.array([kind] * len(holes)), water_path, radius, 0.0, "known", rng)
    z = array_distance(kind, water_path, radius, x, dep)
    return {"id": [h.id for h in holes], "set": [h.set for h in holes], "role": [h.role for h in holes],
            "diameter": d, "z": z, "amp": amp}


def test_block_definition():
    block = load_block()
    assert len(block.holes) == 11
    assert {h.set for h in block.holes} == {"A", "B"}
    assert len(block.select("A", "cal")) == 4 and len(block.select("A", "check")) == 3
    assert all(h.depth < block.thickness for h in block.holes)


def test_dac_decreases_with_depth():
    res = _stub_block_results(load_block())
    m = np.array([s == "A" for s in res["set"]])
    order = np.argsort(res["z"][m])
    amps = res["amp"][m][order]
    assert np.all(np.diff(amps) < 0)


def test_tcg_flatness_same_size_within_1db():
    block = load_block()
    res = _stub_block_results(block)
    cal = calibrate_from_holes(res, z_ref=Z_REF_DEPTH, n_db=6.0)
    rep = flatness_report(cal, res)
    assert rep["A_cal"]["spread_db"] < 1e-9          # exact at the calibration holes
    assert rep["A_check"]["spread_db"] < 1.0         # held-out depths read within 1 dB
    assert rep["A_all"]["spread_db"] < 1.0


def test_threshold_is_reference_minus_6db():
    res = _stub_block_results(load_block())
    cal = calibrate_from_holes(res, z_ref=Z_REF_DEPTH, n_db=6.0)
    assert cal.threshold_db(Z_REF_DEPTH) == pytest.approx(cal.ref_db - 6.0)


def test_detection_boundary_at_threshold():
    z = np.array([0.02, 0.02])
    cal = build_calibration(z, np.array([1.0, 1.0]), z_ref=0.02, n_db=6.0)
    amp_at_thr = 10 ** (-6.0 / 20.0)
    just_above = amp_at_thr * 1.001
    assert cal.detect(np.array([just_above]), np.array([0.02]))[0]
    assert not cal.detect(np.array([amp_at_thr * 0.999]), np.array([0.02]))[0]


def test_geometry_offset_shifts_threshold():
    from tfmsens.calib.dac import Curve
    z = np.array([0.02, 0.03])
    base = build_calibration(z, np.array([1.0, 0.5]), z_ref=0.02, n_db=6.0)
    shifted = build_calibration(z, np.array([1.0, 0.5]), z_ref=0.02, n_db=6.0,
                                geometry_db=Curve(z, np.array([-3.0, -3.0])))
    assert shifted.threshold_db(0.03) == pytest.approx(base.threshold_db(0.03) - 3.0)


def test_real_tcg_flatness_if_physics_present():
    pytest.importorskip("tfmsens.imaging")
    from tfmsens.calib.calibrate import measure_holes
    from tfmsens.config import load_config
    block = load_block()
    res = measure_holes(block, physics="real", cfg=load_config(), kind="contact", water_path=0.0,
                        radius=float("inf"), imaging="naive", label="test")
    cal = calibrate_from_holes(res, z_ref=Z_REF_DEPTH, n_db=6.0)
    rep = flatness_report(cal, res)
    assert rep["A_check"]["spread_db"] < 1.0
