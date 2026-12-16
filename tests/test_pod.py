"""Phase 4: censored a-hat fit, POD curve, a90/95 and case generation."""
import numpy as np

from stub_physics import stub_peak
from tfmsens.calib.block import load_block
from tfmsens.calib.calibrate import Z_REF_DEPTH, calibrate_from_holes
from tfmsens.pod.analysis import grouped
from tfmsens.pod.cases import make_cases
from tfmsens.pod.stats import analyse, a90_95, fit_ahat, pod_curve
from tfmsens.transfer.geometry import array_distance

B1 = 1.2
B0 = 0.5 - B1 * np.log(1e-3)   # so the response is centred near 0 for sizes near 1 mm
SIGMA = 0.4


def _synthetic(n=3000, sigma=SIGMA, seed=1):
    rng = np.random.default_rng(seed)
    a = np.exp(rng.uniform(np.log(0.4e-3), np.log(2e-3), n))
    y = B0 + B1 * np.log(a) + sigma * rng.standard_normal(n)
    lo = np.full(n, -1.5)
    hi = np.full(n, 2.5)
    return a, np.clip(y, lo, hi), lo, hi


def test_censored_fit_recovers_parameters():
    a, y, lo, hi = _synthetic()
    fit = fit_ahat(a, y, lo, hi)
    assert fit["converged"]
    assert fit["n_low_censored"] > 0
    assert abs(fit["b1"] - B1) < 0.05
    assert abs(fit["sigma"] - SIGMA) < 0.03


def test_a90_is_where_pod_is_90_percent():
    fit = {"b0": 0.5, "b1": 1.2, "sigma": 0.4, "cov": (np.eye(3) * 1e-4).tolist()}
    r = a90_95(fit)
    assert abs(float(pod_curve(fit, [r["a90"]])[0]) - 0.9) < 1e-9
    assert r["a90_95"] > r["a90"]


def test_bound_relatively_wider_with_more_scatter():
    a, y, lo, hi = _synthetic(n=3000, seed=2)
    tight = analyse(a, y, lo, hi)
    a2, y2, lo2, hi2 = _synthetic(n=300, sigma=3 * SIGMA, seed=3)
    loose = analyse(a2, y2, lo2, hi2)
    assert loose["a90_95"] / loose["a90"] > tight["a90_95"] / tight["a90"]


def test_a9095_exceeds_a90_on_data():
    a, y, lo, hi = _synthetic(seed=4)
    r = analyse(a, y, lo, hi)
    assert r["a90_95"] > r["a90"] > 0


def test_cases_reproducible_and_ranged():
    c1 = make_cases(50, seed=9, noise_levels=(0.01, 0.1))
    c2 = make_cases(50, seed=9, noise_levels=(0.01, 0.1))
    assert np.array_equal(c1, c2)
    assert len(c1) == 100
    assert c1["diameter"].min() >= 0.2e-3 and c1["diameter"].max() <= 3e-3


def test_stub_noise_raises_a90():
    """Stub-only check: with the stub calibration, a90/95 rises with noise."""
    block = load_block()
    rng = np.random.default_rng(0)
    holes = block.holes
    amp_cal = stub_peak(np.array([h.diameter for h in holes]), np.array([h.depth for h in holes]),
                        np.array([h.x for h in holes]), np.array(["contact"] * len(holes)), 0.0,
                        np.inf, 0.0, "known", rng)
    res = {"id": [h.id for h in holes], "set": [h.set for h in holes], "role": [h.role for h in holes],
           "z": np.array([h.depth for h in holes]), "amp": amp_cal}
    cal = calibrate_from_holes(res, z_ref=Z_REF_DEPTH, n_db=6.0)
    ref_amp = 10 ** (cal.ref_db / 20)
    rel = (0.01, 0.05, 0.15)
    cases = np.concatenate([make_cases(500, seed=11 + i, noise_levels=(r * ref_amp,), id_offset=i * 500)
                            for i, r in enumerate(rel)])
    z = array_distance("contact", 0.0, np.inf, cases["x"], cases["depth"])
    amp = stub_peak(cases["diameter"], cases["depth"], cases["x"], cases["kind"].astype(str),
                    0.0, np.inf, cases["noise"], "known", rng)
    y = cal.margin_log(amp, z)
    lo = cal.margin_log(3 * cases["noise"], z)
    hi = cal.margin_log(4 * ref_amp + 0 * z, z)
    groups = np.repeat(np.array(rel), 500)
    per = grouped(cases["diameter"], y, lo, hi, groups)
    vals = [v["a90_95"] for v in per.values()]
    assert vals[0] < vals[1] < vals[2]
