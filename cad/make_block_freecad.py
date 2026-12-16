"""FreeCAD macro: build the flat reference block from cad/reference_block.json.

Run inside FreeCAD (Macro > Execute, or `freecadcmd make_block_freecad.py`). Not executed in this
project: FreeCAD is not installed on the build machine, so the output STEP file is not yet produced.

Geometry: block of width W and length L in the x-y plane, front surface at z = 0 and the block
extending to z = -thickness. Side-drilled holes are cylinders whose axis runs along y (across the
block), centred at (x, z = -depth). Units in the JSON are metres; FreeCAD works in mm.
"""
import json
import os

import FreeCAD as App  # noqa: F401  (available inside FreeCAD only)
import Part

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(HERE, "reference_block.json")
OUT_STEP = os.path.join(HERE, "reference_block.step")
WIDTH_MM = 200.0    # along y (hole axis)
LENGTH_MM = 200.0   # along x (lateral)


def main():
    with open(JSON_PATH) as fh:
        spec = json.load(fh)
    if spec.get("units") != "m":
        raise SystemExit("reference_block.json must use metres")
    t_mm = spec["thickness"] * 1000.0
    doc = App.newDocument("ReferenceBlock")
    block = Part.makeBox(LENGTH_MM, WIDTH_MM, t_mm, App.Vector(-LENGTH_MM / 2, -WIDTH_MM / 2, -t_mm))
    for h in spec["holes"]:
        r = h["diameter"] * 1000.0 / 2.0
        cx = h.get("x", 0.0) * 1000.0
        cz = -h["depth"] * 1000.0
        cyl = Part.makeCylinder(r, WIDTH_MM + 2.0, App.Vector(cx, -WIDTH_MM / 2 - 1.0, cz),
                                App.Vector(0, 1, 0))
        block = block.cut(cyl)
    shape = doc.addObject("Part::Feature", "ReferenceBlock")
    shape.Shape = block
    doc.recompute()
    block.exportStep(OUT_STEP)
    print("wrote", OUT_STEP)


if __name__ == "__main__":
    main()
