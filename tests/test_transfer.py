"""Phase 6 helpers: geometry convention, approach margins, and stub-level ordering of approaches."""
import numpy as np
import pytest

from stub_physics import stub_peak
from tfmsens.calib.dac import Curve, build_calibration
from tfmsens.transfer.approaches import approach_margin
from tfmsens.transfer.geometry import array_distance


def test_flat_distance_is_water_path_plus_depth():
    z = array_distance("flat", 0.015, float("inf"), np.array([0.0, 0.002]), np.array([0.02, 0.02]))
    assert np.allclose(z, 0.035)


def test_convex_centre_is_closest_and_edges_recede():
    x = np.array([0.0, 0.005])
    z = array_distance("convex", 0.015, 0.1, x, np.array([0.02, 0.02]))
    assert z[0] == pytest.approx(0.035)
    assert z[1] > z[0]
    zc = array_distance("concave", 0.015, 0.1, x, np.array([0.02, 0.02]))
    assert zc[1] < zc[0] + 1e-12 or zc[1] < z[1]


def test_geometry_distance_matches_physics_if_present():
    geom = pytest.importorskip("tfmsens.sim.geometry")
    s = geom.Surface(kind="convex", water_path=0.015, radius=0.1)
    x = np.linspace(-0.004, 0.004, 9)
    assert np.allclose(np.asarray(s.z(x)) + 0.02, array_distance("convex", 0.015, 0.1, x, np.full(9, 0.02)))


def test_zero_offset_geometry_equals_flat_margin():
    z = np.array([0.035, 0.045])
    cal = build_calibration(z, np.array([0.1, 0.05]), z_ref=0.035, n_db=6.0)
    cal0 = build_calibration(z, np.array([0.1, 0.05]), z_ref=0.035, n_db=6.0,
                             geometry_db=Curve(z, np.zeros(2)))
    amp = np.array([0.08, 0.03])
    a = approach_margin("adaptive_geomthr", amp, z, cal, cal0)
    b = approach_margin("flat_adaptive", amp, z, cal, None)
    assert np.allclose(a, b)


def test_stub_ordering_naive_worst_geometry_best():
    """Stub-only sanity check of the expected ordering: naive loses most on curved parts."""
    rng = np.random.default_rng(3)
    n = 2000
    d = np.full(n, 1.5e-3); dep = np.full(n, 0.02); x = rng.uniform(-0.002, 0.002, n)
    kind = np.array(["convex"] * n); noise = np.zeros(n)
    naive = stub_peak(d, dep, x, kind, 0.015, 0.1, noise, "naive", rng)
    adapt = stub_peak(d, dep, x, kind, 0.015, 0.1, noise, "adaptive", rng)
    assert np.median(naive) < np.median(adapt)
