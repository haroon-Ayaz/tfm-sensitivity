"""Reference block geometry, loaded from cad/reference_block.json (SI units)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BLOCK = Path(__file__).resolve().parents[2] / "cad" / "reference_block.json"


@dataclass(frozen=True)
class Hole:
    id: str
    set: str          # size set, "A" or "B"
    role: str         # "cal" (used to build DAC/TCG) or "check" (held out for flatness test)
    diameter: float   # m
    depth: float      # m, below the front surface
    x: float = 0.0    # m, lateral position


@dataclass(frozen=True)
class ReferenceBlock:
    name: str
    thickness: float  # m, backwall depth below the front surface
    holes: tuple[Hole, ...]

    def select(self, size_set: str | None = None, role: str | None = None) -> tuple[Hole, ...]:
        return tuple(
            h for h in self.holes
            if (size_set is None or h.set == size_set) and (role is None or h.role == role)
        )


def load_block(path: str | Path | None = None) -> ReferenceBlock:
    data = json.loads(Path(path or DEFAULT_BLOCK).read_text())
    if data.get("units") != "m":
        raise ValueError("reference_block.json must declare units 'm'")
    holes = tuple(
        Hole(id=h["id"], set=h["set"], role=h["role"], diameter=float(h["diameter"]),
             depth=float(h["depth"]), x=float(h.get("x", 0.0)))
        for h in data["holes"]
    )
    return ReferenceBlock(name=data["name"], thickness=float(data["thickness"]), holes=holes)
