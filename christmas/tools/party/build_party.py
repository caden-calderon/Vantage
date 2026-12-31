"""Builds `party_in`, the inside of the house where the party is always in the next room, and the things in it that come, go or move: assets of their own named party_*.
usage: tools/blender.sh -b --factory-startup -P tools/party/build_party.py -- [--shell] [--only ROOM,...] [--with ROOM,...] [--quick] [--apart]
--shell: walls, floors and doors, nothing else. --only: furnish these alone. --quick: to look at one room soon: its own walls (and those named after --with), no far version, no map for its light. --apart: only the things of their own.
PARTY_OUT=DIR writes there instead of out/kit. What has no function yet stays empty."""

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
for q in (HERE.parent / "props", HERE.parent / "gran", HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "blue", HERE.parent / "couple", HERE):
    sys.path.insert(0, str(q))
sys.path.append(str(HERE.parent / "dark"))  # tub, basin and water closet are the ones of the empty house
import bpy
import kit
import numpy as np
import paparty
import paplan
import pawalls
from flatten import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "PARTY_OUT" in os.environ:
    kit.KIT = Path(os.environ["PARTY_OUT"]).resolve()

FURNISH = {"hall": ("pahall", 500), "living": ("paliving", 2600), "picture": ("papicture", 900), "kitchen": ("pakitchen", 2400), "garage": ("pagarage", 300), "wing": ("pacoats", 40), "coats": ("pacoats", 900), "bath": ("pabath", 100)}
"""The module in tools/party that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"hall": 340, "living": 560, "picture": 300, "kitchen": 420, "garage": 160, "wing": 60, "coats": 220, "bath": 160}


def alone(name: str, draw: Callable[[Asset], object]) -> None:
    """A thing of its own in the house's axes: one version, no map of light. draw(a) builds it with the floor at z 0."""
    a = Asset(name)
    a.near.push((0, 0, paplan.FLOOR))
    note_more = draw(a) or {}
    a.near.pop()
    n = a.near.triangles
    a.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
    a.save()
    col, note = bpy.data.collections[name], kit.KIT / f"{name}.json"
    bpy.data.objects.remove(col.objects[f"{name}.far"])
    bpy.data.libraries.write(str(kit.KIT / f"{name}.blend"), {col}, fake_user=True, compress=True)
    told = json.loads(note.read_text())
    del told["triangles"]["far"]
    note.write_text(json.dumps(told | (note_more if isinstance(note_more, dict) else {})))
    print(f"  {name}: {n} triangles", flush=True)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    quick, shell = "--quick" in args, "--shell" in args
    hosts = set(only) | set(args[args.index("--with") + 1].split(",") if "--with" in args else ())
    if quick:
        kit.unwrap = lambda ob, size: None
    t = time.time()
    fresh()
    a = Asset(paplan.NAME, house=True)
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, paplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    if "--apart" not in args:
        pawalls.walls(a)
        for name in paplan.ROOMS:
            if not quick or name in hosts:
                group(f"{name} walls", lambda a, name=name: pawalls.room(a, name), WALLS.get(name, 0))
        print("shell", p.triangles, flush=True)
    for name in () if shell else only:
        module, far = FURNISH[name]
        if not (HERE / f"{module}.py").exists():
            continue
        fn = getattr(importlib.import_module(module), name, None)
        if fn is None:
            print(f"  {module}.py has no function called {name}: it stays empty", flush=True)
        elif "--apart" not in args:
            group(name, fn, far)
            if name in paparty.MORE:  # what the guests put down comes last, wherever there is room
                group(f"{name}, party", paparty.MORE[name], far // 12)
    if "--apart" not in args:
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
        by: collections.Counter[str] = collections.Counter()
        for f, mat in zip(p.faces, p.mats, strict=True):
            by[mat] += len(f) - 2
        print("  ", ", ".join(f"{k} {v}" for k, v in by.most_common(14)), f"{time.time() - t:.0f} s before unwrapping", flush=True)
        a.save(4096)
        if "living" in only and not quick:
            import paliving
            alone(f"{paplan.LOT}_spill", lambda a: paliving.spill(a.near))
    # Things of their own: each room's module may have APART, name -> fn(Asset), and STEAM
    more: dict = {"mirrors": paplan.mirrors(), "steam": [], "apart": []}
    for module in sorted({m for m, _ in FURNISH.values()} & set(sys.modules)):
        for name, draw in getattr(sys.modules[module], "APART", {}).items():
            alone(name, draw)
            more["apart"].append(name)
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
        if spin := getattr(sys.modules[module], "SPIN", None):
            more["spin"] = [spin[0], spin[1], round(spin[2] + paplan.FLOOR, 4)]
    if "--apart" not in args:
        f = kit.KIT / f"{paplan.NAME}.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
