"""Rooms on their own, to look at: a piece of house wall with a window, and the room behind it.

    tools/blender.sh -b --factory-startup -P tools/rooms/try.py -- NAME ...          builds out/kit/room_NAME (NAME: a preset of rooms.py, or `lend` for the borrowed things, `tree` for a tree)
    tools/blender-gpu.sh -b --factory-startup -P tools/kit/night.py -- room_NAME VIEW --size 960x540 --samples 48
tools/rooms/look.sh does both, for several at once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import rooms
from borrow import LOANS, borrow, put
from kit import Asset, fresh
from trees import ceramic, garland, tree, wreath

FLOOR = 0.45
"""The floor lies this much over the snow outside."""


def room(name: str) -> Asset:
    a = Asset(f"room_{name.partition('@')[0]}{'_wide' if '@' in name else ''}")
    name, _, other = name.partition("@")  # NAME@w,d,h,window's width: at another size than it was composed for
    p, o = a.near, dict(rooms.PRESETS[name])
    w, d, h = o.pop("size")
    ww = 2.4
    if other:
        w, d, h, ww = map(float, other.split(","))
    cx, ww, wh, sill = o.setdefault("window", (w / 2, ww, 1.45, 0.55))
    p.push((-cx, 0.15, FLOOR))
    got = rooms.furnish(a, o.pop("kind"), w, d, h, o.pop("seed"), **o)
    print("ROOM", name, got, flush=True)
    x0, x1, z0, z1 = cx - ww / 2, cx + ww / 2, sill, sill + wh
    for box in ((-1.2, -0.15, -FLOOR, x0, 0, 3.0), (x1, -0.15, -FLOOR, w + 1.2, 0, 3.0), (x0, -0.15, -FLOOR, x1, 0, z0), (x0, -0.15, z1, x1, 0, 3.0)):
        p.box(box[:3], box[3:], "siding", (0.36, 0.4, 0.46, 0))
    for box in ((x0 - 0.09, z0 - 0.09, x0 + 0.03, z1 + 0.09), (x1 - 0.03, z0 - 0.09, x1 + 0.09, z1 + 0.09), (x0, z1 - 0.03, x1, z1 + 0.09), (x0, z0 - 0.09, x1, z0 + 0.03), (cx - 0.02, z0, cx + 0.02, z1)):
        p.box((box[0], -0.19, box[1]), (box[2], -0.08, box[3]), "trim")
    p.snow([(x0 - 0.1, -0.27, z0 - 0.03), (x1 + 0.1, -0.27, z0 - 0.03), (x1 + 0.1, -0.1, z0 - 0.03), (x0 - 0.1, -0.1, z0 - 0.03)], 0.07, 0.02, 0.12, 0.01)
    p.pop()
    return a


def lend(names: list[str]) -> Asset:
    a = Asset("room_lend")
    for i, n in enumerate(names or list(LOANS)):
        b = borrow(n)
        put(a.near, b, ((i % 8) * 1.0, (i // 8) * 1.4, 0), 25, 0.85 / float(np.ptp(b["v"], axis=0).max()))
    return a


def one_tree() -> Asset:
    a, rng = Asset("room_tree"), np.random.default_rng(4)
    tree(a, "x", rng)
    n = a.near.triangles
    a.near.push((0.95, -0.2, 0))
    ceramic(a, "x", rng)
    a.near.pop()
    m = a.near.triangles
    a.near.push((1.1, 0, 1.4))
    wreath(a, rng, lit="multi")
    a.near.pop()
    k = a.near.triangles
    garland(a, rng, [(-1.6, 0, 1.5), (-1.2, 0, 1.4), (-0.8, 0, 1.5)], bows=(0.5,))
    a.lamp("table", (1.2, -1.6, 1.4), 1.0)
    print("TREE", n, "ceramic", m - n, "wreath", k - m, "garland", a.near.triangles - k)
    return a


if __name__ == "__main__":
    for name in sys.argv[sys.argv.index("--") + 1 :]:
        fresh()
        a = lend([]) if name == "lend" else one_tree() if name == "tree" else room(name)
        a.far_from_near(0.3)
        a.save()
