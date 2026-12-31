"""Builds `engineer_in`, the inside of the fourth house there is to walk through. usage: tools/blender.sh -b --factory-startup -P tools/engineer/build_engineer.py -- [--shell] [--only ROOM,...] [--no-trains] [--quick]
--shell: walls, floors, doors and what is built in, nothing else; two bare lamps stand where his will. --only: furnish these alone. --no-trains: the trains that stand on the line are left away, for a page that lets one run.
HOUSE_OUT=DIR writes there instead of out/kit; track.json, the middle of the line, lies beside it. What has no function yet stays empty.
--quick: for a look only: no picture of light is laid out, and nothing from afar."""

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
for q in (HERE.parent / "props", HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "gran", HERE.parent / "blue", HERE):
    sys.path.insert(0, str(q))
import endeeds
import enfit
import enline
import enplan
import enstairs
import enwalls
import kit
import numpy as np
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "HOUSE_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSE_OUT"]).resolve()

FURNISH = {"town": ("entown", 2600), "living": ("enliving", 900), "hall": ("enhall", 260), "kitchen": ("enkitchen", 500), "bench": ("enbench", 900), "wash": ("enwash", 0), "trains": ("encars", 200)}
"""The module in tools/engineer that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"living": 420, "hall": 220, "kitchen": 260, "bench": 260}

_RAIL = ((1.45, 0.30, 1.0, 8.2, 2.2, 1.8), (1.45, 2.2, 1.0, 2.65, 5.1, 1.8), (5.15, 2.2, 1.0, 8.2, 5.05, 1.8), (0.9, 0.5, 1.2, 1.3, 2.2, 1.8), (1.6, 5.3, 1.2, 2.5, 6.2, 1.8), (2.4, -3.6, 0.6, 7.2, -0.7, 1.6))
_KITCHEN = ((0.1, 6.3, 1.0, 8.2, 7.95, 1.8), (1.45, 5.35, 1.0, 8.2, 6.3, 1.8), (0.1, 5.2, 1.2, 1.1, 6.2, 1.8), (1.6, 4.0, 1.2, 2.5, 5.2, 1.8), (1.2, 8.3, 0.6, 7.6, 10.0, 1.9))
_HALL = ((-0.95, 0.25, 1.0, 1.15, 2.95, 1.8), (0.0, 3.0, 1.0, 1.15, 6.4, 1.8), (1.4, 0.4, 1.2, 2.6, 2.4, 1.8), (-1.6, 1.9, 1.2, -1.2, 2.9, 1.8), (-0.8, -2.2, 0.6, 0.9, -0.1, 1.6))
_BENCH = ((-3.0, 0.30, 1.0, -1.25, 5.9, 1.8), (-1.1, 1.9, 1.2, -0.3, 2.9, 1.8), (-3.4, -3.6, 0.6, -1.5, -0.7, 1.6))
_WASH = ((-3.6, 6.25, 1.0, -0.25, 7.9, 1.8), (-0.1, 6.5, 1.2, 0.8, 7.5, 1.8))
SEEN = {"living": _RAIL, "town": _RAIL, "kitchen": _KITCHEN, "hall": _HALL, "stairs": _HALL, "bench": _BENCH, "wash": _WASH, "line": _RAIL + _KITCHEN + _HALL + _BENCH}
"""Where eyes may be for whatever a function has built, over the floor: in its room, at its doors, before its windows."""


def unseen(a: Asset, spans: dict[str, tuple[int, int]]) -> None:
    """Takes away what nobody and no lamp gets to see, room by room (girl.in_sight), as the couple's house does. What answers to a visitor hides nothing here, and is kept whole."""
    from girl import in_sight
    p = a.near
    v = np.vstack(p.verts)
    gone: list[int] = []
    boxes = [(np.array(b["lo"]), np.array(b["hi"])) for b in a.pieces]
    for name, eyes in SEEN.items():
        mine = [i for k in (name, f"{name} walls", f"{name} fittings") if k in spans for i in range(*spans[k])]
        if not mine:
            continue
        mine = [i for i in mine if not any(((q := v[list(p.faces[i])]) >= lo).all() and (q <= hi).all() for lo, hi in boxes)]
        some = SimpleNamespace(verts=[v], faces=[p.faces[i] for i in mine], mats=[p.mats[i] for i in mine], smooth=[p.smooth[i] for i in mine], uvs=mine[:], tints=mine[:])
        room = {"town": "living", "stairs": "hall"}.get(name, name)
        in_sight(some, 0, *((x0, y0, enplan.FLOOR + z0, x1, y1, enplan.FLOOR + z1) for x0, y0, z0, x1, y1, z1 in eyes), lamps=[k for k in a.lamps if k["room"] == room], step=0.6)
        left = set(some.uvs)
        gone += (out := [i for i in mine if i not in left])
        print(f"  unseen in {name}: {sum(len(p.faces[i]) - 2 for i in out)} of {sum(len(p.faces[i]) - 2 for i in mine)}", flush=True)
    keep = np.ones(len(p.faces), bool)
    keep[gone] = False
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        part[:] = [q for q, k in zip(part, keep, strict=True) if k]


COST: collections.Counter[str] = collections.Counter()


def weigh(module: object, p: kit.Mesh) -> None:
    """--cost: from now on every function of a module says how many triangles it has added, what it calls included."""
    for name, fn in list(vars(module).items()):
        if callable(fn) and getattr(fn, "__module__", "") not in ("", "kit", "math", "typing", "collections.abc") and not isinstance(fn, type):  # type: ignore[attr-defined]
            def counted(*a: object, fn: Callable = fn, name: str = name, **k: object) -> object:
                n = len(p.faces)
                got = fn(*a, **k)
                COST[f"{module.__name__}.{name}"] += sum(len(f) - 2 for f in p.faces[n:])  # type: ignore[attr-defined]
                return got
            setattr(module, name, counted)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    if "--quick" in args:
        kit.unwrap = lambda ob, size: None
    if "--no-trains" in args:
        only = [n for n in only if n != "trains"]
    t = time.time()
    fresh()
    a = Asset(enplan.NAME, house=True)
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    spans: dict[str, tuple[int, int]] = {}
    for m in (a.near, a.far):
        m.push((0, 0, enplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        spans[name] = (i, len(p.faces))
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    enwalls.walls(a)
    for name in enplan.ROOMS:
        group(f"{name} walls", lambda a, name=name: enwalls.room(a, name), WALLS.get(name, 0))
        group(f"{name} fittings", getattr(enfit, name), {"living": 160, "kitchen": 200}.get(name, 0))
    group("stairs", enstairs.stairs, 120)
    group("line", enline.line, 500)
    print("shell", p.triangles, flush=True)
    if "--cost" in args:
        for name in only:
            weigh(importlib.import_module(FURNISH[name][0]), p)
    if "--shell" in args:
        group("bare lamps", enfit.bare, 0)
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
    if COST:
        print("cost", ", ".join(f"{k} {v}" for k, v in COST.most_common(70)), flush=True)
    endeeds.deeds(a)
    a.far.pop()
    for name, (bits, most) in kept.items():
        if "--quick" not in args:
            thinned(a.far, bits, most)
    if "--quick" in args:
        a.far.box((0, 0, 0), (0.1, 0.1, 0.1), "paint")
    print("seconds", {k: v for k, v in took.items() if v > 1}, flush=True)
    print("near", p.triangles, count, "far", a.far.triangles, flush=True)
    if "--quick" not in args or "--unseen" in args:
        began = time.time()
        unseen(a, spans)
        print(f"  unseen: {time.time() - began:.0f} s, near {p.triangles}", flush=True)
    by: collections.Counter[str] = collections.Counter()
    for f, mat in zip(p.faces, p.mats, strict=True):
        by[mat] += len(f) - 2
    print("  ", ", ".join(f"{k} {v}" for k, v in by.most_common(14)), f"{time.time() - t:.0f} s before unwrapping", flush=True)
    endeeds.check(a)
    a.save(4096)
    # What the page needs besides: the boxes reflections are taken in; where something steams; the line's middle, in the asset's axes, over the ground
    course = np.round(enline.course() + (0, 0, enplan.FLOOR), 4).tolist()
    out = np.round(enline.garden() + (0, 0, enplan.FLOOR), 4).tolist()
    more: dict = {"mirrors": enplan.mirrors(), "steam": [], "track": course, "garden": out}
    for module in {m for m, _ in FURNISH.values()} & set(sys.modules):
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
        if screen := getattr(sys.modules[module], "SCREEN", None):
            more["screen"] = screen
    f = kit.KIT / f"{enplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    if "HOUSE_OUT" in os.environ:
        (kit.KIT / "track.json").write_text(json.dumps({"axes": "kit axes of engineer: x right seen from the street, y into the lot, z over the ground, metres; the page's are (x, z, -y)", "closed": True, "points": course, "garden": out}))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
