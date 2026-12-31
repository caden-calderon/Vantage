"""Builds `dark_in`, the inside of the house whose people are away. usage: tools/blender.sh -b --factory-startup -P tools/dark/build_dark.py -- [--shell] [--only ROOM,...] [--quick]
--shell: walls, floors, doors and what is built in, nothing else. --only: furnish these alone. --just: only the walls and fittings of these are there. --quick: no far shape and no map of light, enough to look at. DARK_OUT=DIR writes there instead of out/kit. What has no function yet stays empty."""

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
for q in (HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "gran", HERE.parent / "blue", HERE):
    sys.path.insert(0, str(q))
import bpy
import dacards as cards
import dacut
import dafit
import daplan
import dawalls
import kit
import numpy as np
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "DARK_OUT" in os.environ:
    kit.KIT = Path(os.environ["DARK_OUT"]).resolve()

FURNISH = {"living": ("daday", 900), "kitchen": ("daday", 700), "back": ("daday", 700), "hall": ("danight", 160), "hers": ("danight", 80), "bedroom": ("danight", 260), "bath": ("danight", 60), "garage": ("dashop", 260)}
"""The module in tools/dark that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"living": 340, "hall": 200, "kitchen": 260, "back": 220, "hers": 200, "bedroom": 100, "bath": 60, "garage": 160}
FITTINGS = {"living": 420, "kitchen": 700, "back": 80, "hall": 60, "hers": 260, "bedroom": 220, "bath": 200, "garage": 60}
"""Blinds hang in most windows: seen from the street they are the house's face."""


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    t = time.time()
    fresh()
    a = Asset(daplan.NAME, house=True)
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, daplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    dawalls.walls(a)
    for name in args[args.index("--just") + 1].split(",") if "--just" in args else daplan.ROOMS:
        group(f"{name} walls", lambda a, name=name: dawalls.room(a, name), WALLS.get(name, 0))
        group(f"{name} fittings", getattr(dafit, name), FITTINGS.get(name, 0))
    print("shell", p.triangles, flush=True)
    if "--shell" not in args:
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
    if "--whole" not in args:
        began = time.time()
        dacut.cut(p, a.pieces)
        took["cut"] = round(time.time() - began, 1)
    if "--quick" in args:
        kept.clear()
        a.far.box((0, 0, 0), (0.1, 0.1, 0.1), "paint")
        kit.unwrap = lambda *_: None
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
    # What goes on shining for a while when the bulb is off: a thing of its own in the house's axes, one version, no map of light
    if cards.GLOWS:
        g = Asset("dark_glow")
        for frame, draw, k, much in cards.GLOWS:
            g.near.frames.append(frame)
            draw(cards.Glow(g.near, k, much))
            g.near.frames.pop()
        g.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
        g.save()
        col, note = bpy.data.collections["dark_glow"], kit.KIT / "dark_glow.json"
        bpy.data.objects.remove(col.objects["dark_glow.far"])
        bpy.data.libraries.write(str(kit.KIT / "dark_glow.blend"), {col}, fake_user=True, compress=True)
        told = json.loads(note.read_text())
        del told["triangles"]["far"]
        note.write_text(json.dumps(told))
    # What the page needs besides: the boxes reflections are taken in; where something steams
    more: dict = {"mirrors": daplan.mirrors(), "steam": [], "glow": "dark_glow"}
    for module in {m for m, _ in FURNISH.values()} & set(sys.modules):
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
        if screen := getattr(sys.modules[module], "SCREEN", None):
            more["screen"] = screen
        if spin := getattr(sys.modules[module], "SPIN", None):
            more["spin"] = spin["at"]
    f = kit.KIT / f"{daplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
