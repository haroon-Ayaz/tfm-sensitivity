import numpy as np

from tfmsens.config import load_config
from tfmsens.imaging import peak_amplitude, peak_location, sscan, tfm
from tfmsens.sim.fmc import simulate_fmc
from tfmsens.sim.geometry import Scatterer, Specimen, Surface, element_positions

PIX = 0.25e-3


def test_contact_tfm_images_single_hole_at_right_place_with_about_one_wavelength_width():
    cfg = load_config()
    el = element_positions(cfg)
    xh, zh = 1.0e-3, 15e-3
    spec = Specimen(Surface("contact"), 30e-3, (Scatterer(xh, zh, 1e-3),))
    fmc = simulate_fmc(spec, cfg)
    x = np.arange(-10e-3, 10e-3 + PIX / 2, PIX)
    z = np.arange(8e-3, 22e-3 + PIX / 2, PIX)
    img = tfm(fmc, x, z)
    assert img.shape == (z.size, x.size)
    xp, zp = peak_location(img, x, z)
    assert abs(xp - xh) <= PIX * 1.01 and abs(zp - zh) <= PIX * 1.01
    # lateral -6 dB width through the peak row
    row = img[int(np.argmin(abs(z - zh)))]
    row = row / row.max()
    ip = int(np.argmax(row))
    lo = ip
    while lo > 0 and row[lo - 1] >= 0.5:
        lo -= 1
    hi = ip
    while hi < row.size - 1 and row[hi + 1] >= 0.5:
        hi += 1
    width = (hi - lo + 1) * PIX
    lam = cfg.lambda_steel
    assert 0.3 * lam <= width <= 2.0 * lam, f"width {width / lam:.2f} lambda"


def test_peak_amplitude_scales_with_diameter():
    cfg = load_config()
    x = np.arange(-6e-3, 6e-3 + PIX / 2, PIX)
    z = np.arange(8e-3, 22e-3 + PIX / 2, PIX)
    a = []
    for dia in (1e-3, 2e-3):
        spec = Specimen(Surface("contact"), 30e-3, (Scatterer(0.0, 15e-3, dia),))
        img = tfm(simulate_fmc(spec, cfg), x, z)
        a.append(peak_amplitude(img, x, z, 0.0, 15e-3, 0.5e-3))
    assert abs(a[1] / a[0] - 2.0) < 0.1


def test_sscan_focuses_hole_at_focal_depth():
    cfg = load_config()
    xh, zh = 0.0, 15e-3
    spec = Specimen(Surface("contact"), 30e-3, (Scatterer(xh, zh, 1e-3),))
    fmc = simulate_fmc(spec, cfg)
    x = np.arange(-4e-3, 4e-3 + PIX / 2, PIX)
    z = np.arange(10e-3, 20e-3 + PIX / 2, PIX)
    img = sscan(fmc, np.linspace(-40, 40, 17), 15e-3, x, z)
    xp, zp = peak_location(img, x, z)
    assert abs(zp - zh) <= 1e-3 and abs(xp - xh) <= 1e-3
