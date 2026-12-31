"""Builds `candles_in`, the inside of the retired teachers' house, two storeys. usage: tools/blender.sh -b --factory-startup -P tools/candles/build_candles.py -- [--shell] [--only ROOM,...]
--shell: walls, floors, doors, stairs and what is built in, nothing else; bare lamps stand where theirs will. --only: furnish these alone. CANDLES_OUT=DIR writes there instead of out/kit. What has no function yet stays empty.
--quick: to look at one room soon: its own walls alone (and those named after --with), no far version, no map for its light.
--open: only for looking: the bookcase that is a door stands open. Else it is built shut, and says to the page when it swings (cathings.py, docs/DEEDS.md)."""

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
for q in (HERE.parent / "props", HERE.parent / "gran", HERE.parent / "home", HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE.parent / "blue", HERE.parent / "couple", HERE.parent / "dark", HERE):
    sys.path.insert(0, str(q))
import caplan
import castairs
import cawalls
import kit
import numpy as np
from caflat import unwrap
from kit import Asset, fresh
from thin import thinned

kit.unwrap = unwrap
if "CANDLES_OUT" in os.environ:
    kit.KIT = Path(os.environ["CANDLES_OUT"]).resolve()
if not (kit.TEX / "prints3_c.png").exists():  # until tools/kit/textures.py has made it for everybody
    kit.TEX = kit.ROOT / "out/v5/candles/tex"

FURNISH = {"library": ("calibrary", 3000), "hall": ("cahall", 700), "dining": ("cadining", 900), "kitchen": ("cakitchen", 500), "secret": ("casecret", 200), "landing": ("caup", 240), "spare": ("caspare", 400), "bedroom": ("cabedroom", 400)}
"""The module in tools/candles that furnishes it, in a function of this name, taking the Asset; and how many triangles of it are left when seen from across the street."""
WALLS = {"library": 420, "hall": 260, "dining": 260, "kitchen": 200, "secret": 40, "landing": 200, "spare": 120, "bedroom": 160}


def held(a: Asset) -> None:
    """What tools/pack.py asks of a piece: its box holds it whole, and no corner of anything else."""
    v = np.vstack(a.near.verts)
    many = [len(f) for f in a.near.faces]
    of, corner = np.repeat(np.arange(len(many)), many), np.concatenate([np.asarray(f) for f in a.near.faces])
    for q in a.pieces:
        inside = ((v >= q["lo"]) & (v <= q["hi"])).all(1)[corner]
        n = np.bincount(of, inside, len(many)).astype(int)
        if ((n > 0) & (n < many)).any() or not (n > 0).any():
            bad = np.flatnonzero((n > 0) & (n < many))[:3]
            print(f"  PIECE {q['name']}: " + ("holds nothing" if not len(bad) else f"cuts through {int(((n > 0) & (n < many)).sum())} faces, " + "; ".join(f"{a.near.mats[i]} at {v[list(a.near.faces[i])].mean(0).round(3).tolist()}" for i in bad)), flush=True)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    word = lambda k: args[args.index(k) + 1].split(",") if k in args else []
    only = [n for n in word("--only") if n != "nothing"] if "--only" in args else list(FURNISH)
    if odd := set(only) - set(FURNISH):
        raise SystemExit(f"nothing called {', '.join(sorted(odd))}; there are {', '.join(FURNISH)}")
    quick, t = "--quick" in args, time.time()
    hosts = {*only, *word("--with")}
    fresh()
    if quick:
        kit.unwrap = lambda ob, size: None
    a = Asset(caplan.NAME, house=True)
    a.upper = caplan.FLOOR + caplan.UP
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, caplan.FLOOR))

    def group(name: str, fn: Callable[[Asset], None], far: int, up: bool = False) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        if up:
            p.push((0, 0, caplan.UP))
        fn(a)
        if up:
            p.pop()
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    cawalls.walls(a)
    p.push((0, 0, caplan.UP))
    cawalls.walls_up(a)
    p.pop()
    for name in (*caplan.ROOMS, *caplan.UPPER):
        if not quick or name in hosts:
            group(f"{name} walls", lambda a, name=name: cawalls.room(a, name), WALLS[name], name in caplan.UPPER)
    if not quick or hosts & {"hall", "landing"}:
        group("stairs", castairs.stairs, 260)
        group("stairs above", castairs.stairs_up, 160, True)
    print("shell", p.triangles, flush=True)
    if "--shell" in args:
        only = []
        for x, y, z, much in ((-4.0, 3.6, 1.2, 0.35), (0.2, 1.8, 2.0, 0.2), (3.8, 2.0, 1.6, 0.25), (3.0, 6.0, 1.9, 0.2), (-0.8, 7.2, 1.2, 0.16), (0.2, 3.4, 4.6, 0.12), (2.6, 2.4, 4.0, 0.1), (-4.0, 2.4, 4.0, 0.12)):
            a.lamp("table", (x, y, z), much, room="shell")
    for name in only:
        module, far = FURNISH[name]
        if not (HERE / f"{module}.py").exists():
            continue
        fn = getattr(importlib.import_module(module), name, None)
        if fn is None:
            print(f"  {module}.py has no function called {name}: it stays empty", flush=True)
        else:
            group(name, fn, far, name in caplan.UPPER)
    if not quick or hosts & {"library", "secret"}:
        import cathings

        group("case", lambda a: cathings.case(a, "--open" in args), 90)
        if "secret" in hosts and "--shell" not in args:
            group("ticks", cathings.ticks, 0)
            group("grains", cathings.grains, 0)
    held(a)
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
    if not quick:  # what falls out of the open case: one version, no map of light, as dark_glow
        import bpy
        import cathings

        name = f"{caplan.LOT}_spill"
        g = Asset(name)
        g.near.push((0, 0, caplan.FLOOR))
        cathings.spill(g.near)
        g.near.pop()
        g.far.box((0, 0, 0), (0.01, 0.01, 0.01), "paint")
        g.save()
        col, note = bpy.data.collections[name], kit.KIT / f"{name}.json"
        bpy.data.objects.remove(col.objects[f"{name}.far"])
        bpy.data.libraries.write(str(kit.KIT / f"{name}.blend"), {col}, fake_user=True, compress=True)
        told = json.loads(note.read_text())
        del told["triangles"]["far"]
        note.write_text(json.dumps(told))
    more: dict = {"mirrors": caplan.mirrors(), "steam": []}
    for module in {m for m, _ in FURNISH.values()} & set(sys.modules):
        more["steam"] += getattr(sys.modules[module], "STEAM", [])
    f = kit.KIT / f"{caplan.NAME}.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | more))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
