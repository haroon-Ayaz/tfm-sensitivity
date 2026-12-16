import numpy as np

from tfmsens.config import load_config
from tfmsens.imaging import extract_surface, peak_location, tfm
from tfmsens.sim.fmc import simulate_fmc
from tfmsens.sim.geometry import Scatterer, Specimen, Surface, element_positions

PIX = 0.2e-3


def test_extract_surface_recovers_convex_radius():
    cfg = load_config()
    true = Surface("convex", water_path=20e-3, radius=40e-3)
    fmc = simulate_fmc(Specimen(true, 25e-3, ()), cfg)
    est = extract_surface(fmc)
    assert est.kind == "convex"
    assert abs(est.radius - 40e-3) / 40e-3 < 0.03
    assert abs(est.water_path - 20e-3) < 0.2e-3


def test_extract_surface_recovers_concave_and_flat():
    cfg = load_config()
    est = extract_surface(simulate_fmc(Specimen(Surface("concave", water_path=18e-3, radius=60e-3), 25e-3, ()), cfg))
    assert est.kind == "concave"
    assert abs(est.radius - 60e-3) / 60e-3 < 0.03
    flat = extract_surface(simulate_fmc(Specimen(Surface("flat", water_path=22e-3), 25e-3, ()), cfg))
    assert flat.kind == "flat"
    assert abs(flat.water_path - 22e-3) < 0.2e-3


def test_surface_adaptive_tfm_places_hole_naive_does_not():
    cfg = load_config()
    surf = Surface("convex", water_path=20e-3, radius=40e-3)
    xh = 4e-3
    zh = float(surf.z(xh)) + 10e-3
    spec = Specimen(surf, 40e-3, (Scatterer(xh, zh, 1.5e-3),))
    fmc = simulate_fmc(spec, cfg)
    x = np.arange(-8e-3, 8e-3 + PIX / 2, PIX)
    z = np.arange(18e-3, 42e-3 + PIX / 2, PIX)
    adaptive = tfm(fmc, x, z, surface=extract_surface(fmc))
    naive = tfm(fmc, x, z, surface=None)
    xa, za = peak_location(adaptive, x, z)
    xn, zn = peak_location(naive, x, z)
    err_a = float(np.hypot(xa - xh, za - zh))
    err_n = float(np.hypot(xn - xh, zn - zh))
    assert err_a <= 2 * PIX, f"adaptive error {err_a * 1e3:.2f} mm"
    assert err_n > 4 * err_a and err_n > 2e-3, f"naive error {err_n * 1e3:.2f} mm"
    # the naive image is also much weaker: the 20 mm water path timed at steel speed misplaces the echo
    assert float(naive.max()) < 0.5 * float(adaptive.max())
