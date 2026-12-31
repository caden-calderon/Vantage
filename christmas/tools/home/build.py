"""Builds `ladder_in`, the inside of the one house there is to walk through. usage: tools/blender.sh -b --factory-startup -P tools/home/build.py -- [--shell] [--only ROOM,...]
--shell: walls, floors, doors and nothing in them. --only: furnish these rooms alone. HOME_OUT=DIR writes there instead of out/kit."""

from __future__ import annotations

import collections
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE):
    sys.path.insert(0, str(q))
import kit
import layout
import numpy as np
import walls
from flatten import unwrap
from kit import Asset, fresh
from layout import FLOOR
from thin import thinned

kit.unwrap = unwrap
if "HOME_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOME_OUT"])

ROOMS = {"living": ("living", 2100), "entry": ("living", 260), "dining": ("kitchen", 1100), "kitchen": ("kitchen", 700), "hall": ("hall", 160), "girl": ("girl", 520), "bath": ("bath", 60), "baby": ("baby", 160), "parents": ("parents", 260), "tonight": ("tonight", 0), "film": ("film", 0)}
"""Function of what is in each part of the house, its module, and how many triangles of it are left when seen from across the street."""


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(ROOMS)
    t = time.time()
    fresh()
    a = Asset("ladder_in", house=True)
    p, kept, count = a.near, {}, {}
    took: dict[str, float] = {}
    for m in (a.near, a.far):
        m.push((0, 0, FLOOR))

    def group(name: str, fn, far: int) -> None:
        i, j, k, n, began = len(p.faces), len(p.verts), p.count, p.triangles, time.time()
        fn(a) if name != "fittings" else fn(p)
        assert len(p.frames) == 2, f"{name} left a frame open"
        p.uvs[i:] = [np.nan_to_num(q) for q in p.uvs[i:]]
        count[name] = p.triangles - n
        took[name] = round(time.time() - began, 1)
        if count[name] and far:
            kept[name] = ((p.faces[i:], p.uvs[i:], p.mats[i:], p.tints[i:], p.smooth[i:], np.vstack(p.verts[j:]), k), far)

    group("shell", walls.shell, 1500)
    group("fittings", walls.fittings, 0)
    if "--shell" not in args:
        for name in only:
            module, far = ROOMS[name]
            if (HERE / f"{module}.py").exists():
                group(name, getattr(importlib.import_module(module), name), far)
    a.far.pop()
    assert "film" not in only or list(only)[-1] == "film", "film lies on what the others have built: it comes last"
    for name, (bits, most) in kept.items():
        began = time.time()
        thinned(a.far, bits, most)
        took[f"{name}, far"] = round(time.time() - began, 1)
    print("seconds", {k: v for k, v in took.items() if v > 1}, flush=True)
    print("near", p.triangles, count, "far", a.far.triangles, flush=True)
    by = collections.Counter()
    for f, mat in zip(p.faces, p.mats):
        by[mat] += len(f) - 2
    print("  ", ", ".join(f"{k} {v}" for k, v in by.most_common(14)), f"{time.time() - t:.0f} s before unwrapping", flush=True)
    a.save(4096)
    if "living" in sys.modules:  # what the page needs besides: the corners of the TV's picture (left low, right low, right high, left high; `tile` runs 0..1 over it), where a cup steams, and the boxes its reflections are taken in
        import living

        f = kit.KIT / "ladder_in.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | {"screen": living.SCREEN, "steam": living.STEAM, "eve": living.EVE, "mirrors": layout.mirrors()}))
    print(f"  {time.time() - t:.0f} s", flush=True)


main()
