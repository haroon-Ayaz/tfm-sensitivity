"""Run a reference block through the simulator and build the calibration from its holes."""
from __future__ import annotations

import numpy as np

from tfmsens.calib.block import ReferenceBlock
from tfmsens.calib.dac import Calibration, Curve, build_calibration, tcg_spread_db
from tfmsens.pod.cases import CASE_DTYPE
from tfmsens.transfer.geometry import array_distance

Z_REF_DEPTH = 0.020  # m below the front surface, reference level depth (set A)


def block_cases(block: ReferenceBlock, holes, *, kind: str, water_path: float, radius: float,
                seed: int) -> np.ndarray:
    out = np.zeros(len(holes), dtype=CASE_DTYPE)
    out["id"] = np.arange(len(holes))
    out["diameter"] = [h.diameter for h in holes]
    out["depth"] = [h.depth for h in holes]
    out["x"] = [h.x for h in holes]
    out["noise"] = 0.0          # calibration measurements are noise-free
    out["kind"] = kind
    out["radius"] = radius
    out["water_path"] = water_path
    out["seed"] = seed + np.arange(len(holes))
    return out


def measure_holes(block: ReferenceBlock, *, physics: str, cfg, kind: str, water_path: float,
                  radius: float, imaging: str, seed: int = 101, label: str = "block") -> dict:
    """Per-hole peak amplitude (linear) and array distance z for the block's holes."""
    from tfmsens.pod.measure import measure

    holes = block.holes
    cases = block_cases(block, holes, kind=kind, water_path=water_path, radius=radius, seed=seed)
    amps = measure(cases, physics=physics, imagings=(imaging,), cfg=cfg, label=label)[imaging]
    z = array_distance(kind, water_path, radius, cases["x"], cases["depth"])
    return {"id": [h.id for h in holes], "set": [h.set for h in holes], "role": [h.role for h in holes],
            "diameter": cases["diameter"], "z": z, "amp": amps}


def select(res: dict, size_set: str | None = None, role: str | None = None) -> np.ndarray:
    m = np.ones(len(res["id"]), bool)
    if size_set is not None:
        m &= np.array([s == size_set for s in res["set"]])
    if role is not None:
        m &= np.array([r == role for r in res["role"]])
    return m


def calibrate_from_holes(res: dict, *, z_ref: float, n_db: float = 6.0,
                         geometry: Curve | None = None) -> Calibration:
    """Calibration from set-A cal holes. Set B and the check holes are returned for flatness tests."""
    m = select(res, size_set="A", role="cal")
    return build_calibration(res["z"][m], res["amp"][m], z_ref=z_ref, n_db=n_db, geometry_db=geometry)


def flatness_report(calib: Calibration, res: dict) -> dict:
    """Corrected-level spread (dB) per size set and role. Same-size holes should read within ~1 dB."""
    out = {}
    for s in ("A", "B"):
        for role in ("cal", "check"):
            m = select(res, size_set=s, role=role)
            if m.sum() >= 2:
                out[f"{s}_{role}"] = {"spread_db": tcg_spread_db(calib, res["z"][m], res["amp"][m]),
                                      "n": int(m.sum())}
    m = select(res, size_set="A")
    out["A_all"] = {"spread_db": tcg_spread_db(calib, res["z"][m], res["amp"][m]), "n": int(m.sum())}
    out["levels_db"] = {h: float(v) for h, v in zip(res["id"],
                        calib.corrected_db(res["amp"], res["z"]))}
    return out
