"""Conventional phased-array S-scan (sectorial focal laws) synthesised from the same FMC data."""

from __future__ import annotations

import numpy as np

from .backends.numba_backend import analytic_signal, beamform
from .delays import delay_table


def sscan_stack(fmc, angles_deg, focal_depth: float, x, z) -> np.ndarray:
    """Per-angle envelope images (n_angles, len(z), len(x)).

    Each angle is a transmit focal law focusing at (focal_depth sin th, focal_depth cos th) using the
    naive straight-ray model at c_steel (conventional PAUT assumes a flat, unwedged geometry). The
    transmit is synthesised exactly from the FMC by shifting each element record by its emission delay.
    Receive is dynamically focused on every pixel.
    """
    cfg = fmc.cfg
    el = np.asarray(fmc.el_x, dtype=float)
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    D = delay_table(el, x, z, None, cfg, naive=True)
    A = analytic_signal(fmc.data)
    angles = np.deg2rad(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    out = np.empty((angles.size, D.shape[0]), dtype=np.float32)
    for k, th in enumerate(angles):
        xf = focal_depth * np.sin(th)
        zf = focal_depth * np.cos(th)
        dF = np.sqrt((xf - el) ** 2 + zf ** 2)
        emit = (dF.max() - dF) / cfg.c_steel      # element j fires later by emit_j; all waves meet at F
        T_focus = dF.max() / cfg.c_steel          # arrival time at F of every element's wave
        # Echo from pixel p in pair (j, r) sits at D_j(p) + D_r(p) in the FMC record. Under a focused
        # transmit it is shifted by emit_j, so the receive-focused sample time is D_r(p) + T_focus - emit_j.
        tdel = np.broadcast_to((T_focus - emit)[None, :], D.shape)
        beamform(A, tdel, D, fmc.t0, fmc.fs, out[k])
    return out.reshape(angles.size, z.size, x.size)


def sscan(fmc, angles_deg, focal_depth: float, x, z) -> np.ndarray:
    """S-scan sector image (len(z), len(x)): maximum envelope over the focal-law angles."""
    return sscan_stack(fmc, angles_deg, focal_depth, x, z).max(axis=0)
