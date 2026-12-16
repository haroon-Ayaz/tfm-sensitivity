import numpy as np

from tfmsens.config import load_config
from tfmsens.imaging.delays import delay_table, fermat_path
from tfmsens.sim.geometry import Surface, element_positions


def test_pair_delays_symmetric_in_tx_rx():
    cfg = load_config()
    el = element_positions(cfg)
    x = np.linspace(-5e-3, 5e-3, 9)
    z = np.linspace(22e-3, 30e-3, 5)
    surf = Surface("convex", water_path=20e-3, radius=60e-3)
    D = delay_table(el, x, z, surf, cfg)
    tau = D[:, :, None] + D[:, None, :]          # (npix, tx, rx)
    assert np.array_equal(tau, np.transpose(tau, (0, 2, 1)))
    assert tau.shape == (D.shape[0], cfg.n_el, cfg.n_el)


def test_fermat_reduces_to_straight_rays_when_speeds_equal():
    cfg = load_config(c_water=5900.0)
    el = element_positions(cfg)
    x = np.linspace(-8e-3, 8e-3, 7)
    z = np.linspace(30e-3, 40e-3, 4)
    for surf in (Surface("flat", water_path=15e-3), Surface("convex", water_path=15e-3, radius=40e-3),
                 Surface("concave", water_path=15e-3, radius=40e-3)):
        D_f = delay_table(el, x, z, surf, cfg)
        D_n = delay_table(el, x, z, None, cfg, naive=True)
        np.testing.assert_allclose(D_f, D_n, rtol=1e-7, atol=0)


def test_snell_law_at_minimising_surface_point():
    cfg = load_config()
    surf = Surface("convex", water_path=20e-3, radius=50e-3)
    for xe, xp, zp in [(-12e-3, 4e-3, 35e-3), (9e-3, -6e-3, 30e-3), (0.0, 0.0, 45e-3)]:
        out = fermat_path(xe, xp, zp, surf, cfg)
        assert abs(out["snell_rel"]) < 1e-6
        assert abs(out["zs"] - float(surf.z(out["xs"]))) < 1e-12
