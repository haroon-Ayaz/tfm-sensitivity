"""Single source of physical constants, loaded from config/default.yaml."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


@dataclass(frozen=True)
class Config:
    c_steel: float = 5900.0      # longitudinal, m/s
    c_water: float = 1480.0
    rho_steel: float = 7850.0    # kg/m^3
    rho_water: float = 1000.0
    f0: float = 5e6              # centre frequency, Hz
    n_cycles: float = 3.0        # toneburst length
    n_el: int = 64
    pitch: float = 0.6e-3        # m
    elem_width: float = 0.54e-3  # m
    fs: float = 100e6            # sampling rate, Hz
    atten_db_per_m_steel: float = 20.0  # illustrative
    noise_std: float = 0.0
    seed: int = 0

    @property
    def lambda_steel(self) -> float:
        return self.c_steel / self.f0

    @property
    def lambda_water(self) -> float:
        return self.c_water / self.f0

    @property
    def toneburst_duration(self) -> float:
        return self.n_cycles / self.f0

    @property
    def alpha_steel(self) -> float:
        """Steel attenuation in nepers per metre."""
        return self.atten_db_per_m_steel * math.log(10.0) / 20.0


def load_config(path=None, **overrides) -> Config:
    """Load Config from a YAML file (default: config/default.yaml) and apply keyword overrides."""
    p = Path(path) if path is not None else DEFAULT_PATH
    data: dict = {}
    if p.exists():
        with open(p) as fh:
            data = yaml.safe_load(fh) or {}
    known = {f.name: f.type for f in fields(Config)}
    unknown = (set(data) | set(overrides)) - set(known)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    data.update(overrides)
    casted = {}
    for k, v in data.items():
        typ = known[k]
        casted[k] = int(v) if typ in ("int", int) else float(v) if typ in ("float", float) else v
    return Config(**casted)
