import numpy as np

from tfmsens.config import load_config
from tfmsens.imaging.backends.numba_backend import analytic_signal
from tfmsens.sim.fmc import simulate_fmc, simulate_fmc_batch
from tfmsens.sim.geometry import Scatterer, Specimen, Surface, element_positions


def _env(sig):
    return np.abs(analytic_signal(np.asarray(sig, dtype=float)))


def test_contact_echo_arrives_at_2d_over_c():
    cfg = load_config()
    el = element_positions(cfg)
    j = 31
    d = 10e-3
    spec = Specimen(Surface("contact"), thickness=30e-3, scatterers=(Scatterer(el[j], d, 1e-3),))
    fmc = simulate_fmc(spec, cfg)
    assert fmc.data.shape[:2] == (cfg.n_el, cfg.n_el)
    assert fmc.data.dtype == np.float32
    env = _env(fmc.data[j, j])
    t_exp = 2 * d / cfg.c_steel
    i_exp = int(round((t_exp - fmc.t0) * fmc.fs))
    lo, hi = i_exp - 30, i_exp + 30
    i_pk = lo + int(np.argmax(env[lo:hi]))
    t_pk = fmc.t0 + i_pk / fmc.fs
    assert abs(t_pk - t_exp) <= 1.0 / fmc.fs


def test_pair_reciprocity_contact():
    cfg = load_config()
    el = element_positions(cfg)
    spec = Specimen(Surface("contact"), 25e-3, (Scatterer(0.004, 12e-3, 2e-3),))
    fmc = simulate_fmc(spec, cfg)
    assert np.array_equal(fmc.data, np.transpose(fmc.data, (1, 0, 2)))


def test_front_wall_echo_immersion_at_2wp_over_cw():
    cfg = load_config()
    el = element_positions(cfg)
    wp = 20e-3
    spec = Specimen(Surface("flat", water_path=wp), 20e-3, ())
    fmc = simulate_fmc(spec, cfg)
    j = 10
    env = _env(fmc.data[j, j])
    t_exp = 2 * wp / cfg.c_water
    i_pk = int(np.argmax(env))
    assert abs(fmc.t0 + i_pk / fmc.fs - t_exp) <= 1.0 / fmc.fs
    # the earliest energy is the front-wall toneburst, which starts half a burst before its centre
    half = 0.5 * cfg.toneburst_duration
    first = int(np.argmax(env >= 0.01 * env.max()))
    assert abs(fmc.t0 + first / fmc.fs - (t_exp - half)) <= 3.0 / fmc.fs


def test_noise_and_batch_are_reproducible():
    cfg = load_config(noise_std=0.01)
    specs = [Specimen(Surface("contact"), 20e-3, (Scatterer(0.0, 5e-3 + k * 1e-3, 1e-3),)) for k in range(3)]
    seeds = [1, 2, 3]
    serial = simulate_fmc_batch(specs, cfg, seeds, workers=1)
    par = simulate_fmc_batch(specs, cfg, seeds, workers=2)
    for a, b in zip(serial, par):
        assert np.array_equal(a.data, b.data)
    assert not np.array_equal(serial[0].data, serial[1].data)
