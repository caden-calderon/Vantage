"""Builds `blue_in`, the inside of the third house there is to walk through. usage: tools/blender.sh -b --factory-startup -P tools/blue/bbuild.py -- [--shell] [--only ROOM,...]
--shell: walls, floors, doors and what is built in, nothing else; two bare lamps stand where his will, so that one sees where one goes. --only: furnish these alone. BLUE_OUT=DIR writes there instead of out/kit. What has no function yet stays empty."""

from __future__ import annotations

import collections
import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE):
    sys.path.insert(0, str(q))
import bfit
import bplan
import bwalls
import kit
import numpy as np
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "BLUE_OUT" in os.environ:
    kit.KIT = Path(os.environ["BLUE_OUT"]).resolve()

FURNISH = {"living": ("bliving", 1900), "entry": ("bliving", 260), "dining": ("bliving", 500), "kitchen": ("bliving", 500), "hall": ("bnight", 100), "bedroom": ("bnight", 200), "bath": ("bnight", 60), "music": ("bnight", 900), "closet": ("bnight", 0)}
"""The module in tools/blue that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"living": 420, "hall": 220, "music": 300, "kitchen": 260, "bedroom": 100, "bath": 60}


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    t = time.time()
    fresh()
    a = Asset(bplan.NAME, house=True)
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, bplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    bwalls.walls(a)
    for name in bplan.ROOMS:
        group(f"{name} walls", lambda a, name=name: bwalls.room(a, name), WALLS.get(name, 0))
        group(f"{name} fittings", getattr(bfit, name), {"living": 160, "kitchen": 200}.get(name, 0))
    print("shell", p.triangles, flush=True)
    if "--shell" in args:
        group("bare lamps", bfit.bare, 0)
    else:
        for name in only:
            module, far = FURNISH[name]
            if not (HERE / f"{module}.py").exists():
                continue
            fn = getattr(importlib.import_module(module), name, None)
            if fn is None:
                print(f"  {module}.py has no function called {name}: it stays empty", flush=True)
            else:
                group(name, fn, far)
    a.far.pop()
    for name, (bits, most) in kept.items():
        began = time.time()
        thinned(a.far, bits, most)
        took[f"{name}, far"] = round(time.time() - began, 1)
    print("seconds", {k: v for k, v in took.items() if v > 1}, flush=True)
    print("near", p.triangles, count, "far", a.far.triangles, flush=True)
    by: collections.Counter[str] = collections.Counter()
    for f, mat in zip(p.faces, p.mats, strict=True):
        by[mat] += len(f) - 2
    print("  ", ", ".join(f"{k} {v}" for k, v in by.most_common(14)), f"{time.time() - t:.0f} s before unwrapping", flush=True)
    a.save(4096)
    # What the page needs besides: the boxes reflections are taken in; where something steams; a television's picture, should he ever get one
    more: dict = {"mirrors": bplan.mirrors(), "steam": []}
    for module in {m for m, _ in FURNISH.values()} & set(sys.modules):
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
        if screen := getattr(sys.modules[module], "SCREEN", None):
            more["screen"] = screen
        if spin := getattr(sys.modules[module], "SPIN", None):
            more["spin"] = spin["at"]
    f = kit.KIT / f"{bplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
