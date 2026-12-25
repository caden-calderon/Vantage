"""Builds `grandmother_in`, the inside of the second house there is to walk through. usage: tools/blender.sh -b --factory-startup -P tools/gran/gbuild.py -- [--shell] [--only ROOM,...]
--shell: walls, floors, doors, fittings and the tree, nothing else in them. --only: furnish these rooms alone. GRAN_OUT=DIR writes there instead of out/kit. Rooms whose module does not exist yet stay empty."""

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
import gfit
import gplan
import gstairs
import gtree
import gup
import gwalls
import kit
import numpy as np
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "GRAN_OUT" in os.environ:
    kit.KIT = Path(os.environ["GRAN_OUT"]).resolve()

ROOMS = {"living": ("gliving", 2100), "dining": ("gdining", 800), "kitchen": ("gkitchen", 500), "hall": ("ghall", 260), "bedroom": ("gbedroom", 500), "sewing": ("gsewing", 400), "bath": ("gbath", 60), "linen": ("ghall", 0), "girls": ("gready", 160), "boys": ("gready", 160)}
"""The module in tools/gran a room is furnished by, in a function of the room's own name, taking the Asset; and how many triangles of it are left when seen from across the street."""


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(ROOMS)
    if odd := set(only) - set(ROOMS):
        raise SystemExit(f"no room called {', '.join(sorted(odd))}; there are {', '.join(ROOMS)}")
    t = time.time()
    fresh()
    a = Asset(gplan.NAME, house=True)
    a.upper = gplan.FLOOR + gplan.UP
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, gplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    gwalls.walls(a)
    for name in gplan.ROOMS:
        group(f"{name} walls", lambda a, name=name: gwalls.room(a, name), {"living": 500, "dining": 260, "bedroom": 200, "sewing": 160, "hall": 260, "kitchen": 200}.get(name, 80))
        group(f"{name} fittings", getattr(gfit, name), {"living": 160, "dining": 120}.get(name, 0))
    group("stairs", gstairs.stairs, 200)
    group("upstairs", gup.upstairs, 260)
    print("shell", p.triangles, flush=True)
    group("tree", gtree.tree, 700)
    if "--shell" not in args:
        for name in only:
            module, far = ROOMS[name]
            if not (HERE / f"{module}.py").exists():
                continue
            fn = getattr(importlib.import_module(module), name, None)
            if fn is None:
                print(f"  {module}.py has no function called {name}: the room stays empty", flush=True)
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
    # What the page needs besides: the boxes reflections are taken in; from the living room, once there is one, the corners of the television's picture and where a cup steams
    more: dict = {"mirrors": gplan.mirrors()}
    if room := sys.modules.get("gliving"):
        more |= {key: getattr(room, word) for key, word in (("screen", "SCREEN"), ("steam", "STEAM")) if hasattr(room, word)}
    more["steam"] = [q for room_ in ("gliving", "gkitchen") if room_ in sys.modules for q in getattr(sys.modules[room_], "STEAM", [])]
    f = kit.KIT / f"{gplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
