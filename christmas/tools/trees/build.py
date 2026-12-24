"""Grows trees. usage: tools/blender.sh -b --factory-startup -P tools/trees/build.py -- NAME ... (or `all`) [--rough] [--trial]
--rough: openness from few rays, for trying things; --trial: whole. Both are saved in out/kit/trial, where `sketch.py --trial` and `look.py --trial` find it, never over what the page gets.

Each has three levels: NAME.near (to 14 m), NAME.far (14 to 40 m), NAME.speck (beyond; the great spruce has none). Corner tint alpha is openness: 1 in the open, 0 deep in the crown.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bare
import brush
import heap
import kit
import spruce
from heap import Heap, save
from kit import Asset, fresh


def bare_tree(name: str) -> tuple[Asset, Heap]:
    a, speck = Asset(name), Heap()
    a.near, a.far = Heap(), Heap()
    k = bare.build(bare.SHAPES[name], a.near, a.far, speck)
    if name == "sapling_lit":
        bare.mini(k, a.near, a.far, a)
    a.solid_circle((0, 0), 0.45 if bare.SHAPES[name].stems and bare.SHAPES[name].part < 0.3 else round(float(k.r[8]) * 1.15 + 0.08, 2))
    return a, speck


def small(name: str) -> tuple[Asset, Heap]:
    a, speck = Asset(name), Heap()
    a.near, a.far = Heap(), Heap()
    brush.MADE[name]((a.near, a.far, speck))
    brush.solid(name, a)
    return a, speck


def spruce_tree(name: str) -> tuple[Asset, Heap | None]:
    great = name == "great_spruce"
    a, speck = Asset(name), None if great else Heap()
    a.near, a.far = Heap(), Heap()
    s = spruce.SHAPES[name]
    if great:
        a.near.crumble = a.far.crumble = 0.06
    spruce.build(s, a.near, a.far, speck, json.loads(spruce.STRUNG.read_text()) if great and spruce.STRUNG.exists() else ())
    if great:
        spruce.wind(s, a)
        spruce.star(s, a, a.far)
    # Low boughs can be brushed past, not walked through.
    a.solid_circle((0, 0), 0.8 if s.first < 1.5 else round(s.trunk * 1.6 + 0.12, 2))
    return a, speck


def main() -> None:
    names = sys.argv[sys.argv.index("--") + 1 :]
    rough = "--rough" in names
    if rough or "--trial" in names:
        kit.KIT = heap.KIT = kit.KIT / "trial"
    names = [n for n in names if not n.startswith("--")]
    if names == ["all"]:
        names = [*bare.SHAPES, *brush.MADE, *spruce.SHAPES]
    for name in names:
        fresh()
        a, speck = (spruce_tree if name in spruce.SHAPES else small if name in brush.MADE else bare_tree)(name)
        save(a, speck, 6 if rough else 28)


main()
