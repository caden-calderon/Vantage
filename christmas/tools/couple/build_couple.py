"""Builds `couple_in`, the inside of the young couple's house, the fifth or so there is to walk through. usage: tools/blender.sh -b --factory-startup -P tools/couple/build_couple.py -- [--shell] [--only ROOM,...]
--shell: walls, floors, doors and what is built in, nothing else; four bare lamps stand where theirs will, so that one sees where one goes. --only: furnish these alone. COUPLE_OUT=DIR writes there instead of out/kit. What has no function yet stays empty.
--quick: to look at one room soon: its own walls alone (and those named after --with), no far version, no map for its light."""

from __future__ import annotations

import collections
import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "props", HERE.parent / "gran", HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "blue", HERE):
    sys.path.insert(0, str(q))
import cofit
import coplan
import cowalls
import kit
import numpy as np
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "COUPLE_OUT" in os.environ:
    kit.KIT = Path(os.environ["COUPLE_OUT"]).resolve()

FURNISH = {"entry": ("coday", 300), "living": ("coday", 2400), "hall": ("coday", 100), "nursery": ("conursery", 2600), "kitchen": ("cokitchen", 700), "dining": ("cokitchen", 900), "empty": ("conight", 200), "bath": ("conight", 0), "bedroom": ("conight", 500)}
"""The module in tools/couple that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"living": 620, "hall": 200, "nursery": 420, "empty": 240, "kitchen": 260, "dining": 160, "bedroom": 140, "bath": 40}


SEEN = {
    "living": ((-0.75, 0.35, 1.0, 6.55, 4.0, 1.8), (0.8, 4.3, 1.2, 1.6, 5.4, 1.8), (-3.0, 3.4, 1.2, -1.1, 4.0, 1.8), (-1.5, -4.0, 0.6, 7.5, -0.8, 1.6)), "hall": ((-5.3, 3.35, 1.0, -0.4, 4.0, 1.8), (-6.6, 3.2, 1.2, -5.6, 4.0, 1.8), (-0.8, 2.4, 1.2, 1.5, 4.0, 1.8)),
    "nursery": ((-9.05, 0.35, 1.0, -5.7, 4.0, 1.8), (-5.4, 3.35, 1.2, -1.0, 4.0, 1.8), (-9.5, -4.0, 0.6, -5.0, -0.8, 1.6), (-12.5, 1.0, 0.6, -10.2, 3.5, 1.6)), "empty": ((-4.6, 0.35, 1.0, -1.2, 2.95, 1.8), (-5.3, 1.9, 1.2, -4.9, 2.75, 1.8), (-2.05, 3.2, 1.2, -1.25, 4.0, 1.8), (-5.0, -4.0, 0.6, -1.5, -0.8, 1.6)),
    "kitchen": ((0.75, 4.4, 1.0, 6.6, 6.95, 1.8), (0.75, 6.9, 1.0, 1.85, 7.5, 1.8), (0.6, 3.0, 1.2, 1.9, 4.2, 1.8), (-0.6, 5.1, 1.2, 0.5, 6.2, 1.8), (0.4, 8.2, 0.4, 5.5, 11.0, 1.9)), "dining": ((-2.35, 4.4, 1.0, 0.4, 7.45, 1.8), (-2.2, 3.35, 1.2, -1.25, 4.2, 1.8), (0.6, 5.1, 1.2, 2.0, 6.2, 1.8), (-3.5, 8.6, 0.4, 0.4, 11.0, 1.7)),
    "bath": ((-4.05, 4.4, 1.0, -2.75, 7.45, 1.8), (-4.1, 3.35, 1.2, -3.3, 4.2, 1.8)), "bedroom": ((-8.4, 4.4, 1.0, -4.45, 7.45, 1.8), (-9.0, 5.1, 1.0, -8.6, 6.8, 1.8), (-5.3, 3.35, 1.2, -4.5, 4.2, 1.8), (-7.5, 8.6, 0.4, -4.5, 11.0, 1.7)),
}
"""For each room where eyes may be, over its floor: in it, at its doors, before its windows."""


def unseen(a: Asset, spans: dict[str, list[tuple[int, int]]]) -> None:
    """Takes away what nobody and no lamp gets to see, room by room (girl.in_sight). What answers to a visitor hides nothing here and is kept whole: behind what goes there must be no hole."""
    from girl import in_sight
    p = a.near
    v = np.vstack(p.verts)
    gone: list[int] = []
    for room, eyes in SEEN.items():
        mine = [i for name, some in spans.items() if name == room or (room == "living" and name == "entry") or (room == "empty" and name == "closet") or (room == "bedroom" and name == "wardrobe") for lo, hi in some for i in range(lo, hi)]
        mine = [i for i in mine if not any(((q := v[list(p.faces[i])]) >= np.array(b["lo"])).all() and (q <= np.array(b["hi"])).all() for b in a.pieces)]
        some = SimpleNamespace(verts=[v], faces=[p.faces[i] for i in mine], mats=[p.mats[i] for i in mine], smooth=[p.smooth[i] for i in mine], uvs=mine[:], tints=mine[:])
        in_sight(some, 0, *((x0, y0, coplan.FLOOR + z0, x1, y1, coplan.FLOOR + z1) for x0, y0, z0, x1, y1, z1 in eyes), lamps=[k for k in a.lamps if k["room"] == room], step=0.6)
        left = set(some.uvs)
        gone += (out := [i for i in mine if i not in left])
        print(f"  unseen in {room}: {sum(len(p.faces[i]) - 2 for i in out)} of {sum(len(p.faces[i]) - 2 for i in mine)}", flush=True)
    keep = np.ones(len(p.faces), bool)
    keep[gone] = False
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[:] = [q for q, k in zip(part, keep, strict=True) if k]


def whole(a: Asset) -> None:
    """Says which boxes of what answers to a visitor cut through something, as tools/pack.py will."""
    p = a.near
    v = np.vstack(p.verts)
    tri = np.array([(f[0], f[i], f[i + 1]) for f in p.faces for i in range(1, len(f) - 1)])
    mats = np.array([m for f, m in zip(p.faces, p.mats, strict=True) for _ in range(len(f) - 2)])
    for q in a.pieces:
        held = ((v >= np.array(q["lo"])) & (v <= np.array(q["hi"]))).all(1)[tri].sum(1)
        cut = (held > 0) & (held < 3)
        print(f"  piece {q['name']}: {int((held == 3).sum())} whole" + (f", CUTS {int(cut.sum())} of {sorted(set(mats[cut]))} at {v[tri[cut][0][0]].round(3)}" if cut.any() else ""), flush=True)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    quick = "--quick" in args
    hosts = {"living" if n == "entry" else n for n in only} | set(args[args.index("--with") + 1].split(",") if "--with" in args else ())
    if quick:
        kit.unwrap = lambda ob, size: None
    t = time.time()
    fresh()
    a = Asset(coplan.NAME, house=True)
    p, kept, count = a.near, {}, {}
    spans: dict[str, list[tuple[int, int]]] = {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, coplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        spans.setdefault(name.split()[0], []).append((i, len(p.faces)))
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    cowalls.walls(a)
    for name in coplan.ROOMS:
        if quick and name not in hosts and not (name == "closet" and "empty" in hosts) and not (name == "wardrobe" and "bedroom" in hosts):
            continue
        group(f"{name} walls", lambda a, name=name: cowalls.room(a, name), WALLS.get(name, 0))
        group(f"{name} fittings", getattr(cofit, name), {"living": 260, "kitchen": 300}.get(name, 0))
    print("shell", p.triangles, flush=True)
    if "--shell" in args:
        group("bare lamps", cofit.bare, 0)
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
    if quick:
        kept.clear()
        a.far.box((0, 0, 0), (0.1, 0.1, 0.1), "trim")
    for name, (bits, most) in kept.items():
        began = time.time()
        thinned(a.far, bits, most)
        took[f"{name}, far"] = round(time.time() - began, 1)
    print("seconds", {k: v for k, v in took.items() if v > 1}, flush=True)
    print("near", p.triangles, count, "far", a.far.triangles, flush=True)
    if not quick:
        began = time.time()
        unseen(a, spans)
        print(f"  unseen: {time.time() - began:.0f} s, near {p.triangles}", flush=True)
    whole(a)
    by: collections.Counter[str] = collections.Counter()
    for f, mat in zip(p.faces, p.mats, strict=True):
        by[mat] += len(f) - 2
    print("  ", ", ".join(f"{k} {v}" for k, v in by.most_common(14)), f"{time.time() - t:.0f} s before unwrapping", flush=True)
    a.save(4096)
    # What the page needs besides: the boxes reflections are taken in; where something steams; a television's picture, should he ever get one
    more: dict = {"mirrors": coplan.mirrors(), "steam": []}
    for module in {m for m, _ in FURNISH.values()} & set(sys.modules):
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
        if screen := getattr(sys.modules[module], "SCREEN", None):
            more["screen"] = screen
        if spin := getattr(sys.modules[module], "SPIN", None):
            more["spin"] = spin["at"]
    f = kit.KIT / f"{coplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
