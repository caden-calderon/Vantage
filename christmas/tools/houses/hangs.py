"""Bulbs that hang in the air: for every house those further than 2 cm from any wire or socket, and wires that lead to no plug.

usage: tools/blender.sh -b --factory-startup -P tools/houses/hangs.py -- [NAME ...]     (HOUSES_OUT: another folder than out/kit; without names all houses)
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit

if "HOUSES_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSES_OUT"])
HOUSES = ("show", "couple", "icicles", "dark", "candles", "kids", "blue", "engineer", "party", "grandmother", "den", "dinner", "ladder")
FAR = 0.02
TOUCH = 0.012
"""Two pieces of wire closer than this are one."""


def pieces(faces: np.ndarray, count: int) -> np.ndarray:
    """For each corner the number of the piece it belongs to."""
    root = np.arange(count)

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b, c in faces:
        for j in (b, c):
            p, q = find(a), find(j)
            if p != q:
                root[p] = q
    return np.array([find(i) for i in range(count)])


def check(name: str) -> int:
    kit.fresh()
    me = kit.load(name).objects[f"{name}.near"].data
    info = json.loads((kit.KIT / f"{name}.json").read_text())
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3).astype(float)
    n = len(me.loop_triangles)
    t, own, slot = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    me.loop_triangles.foreach_get("loops", own)
    me.loop_triangles.foreach_get("material_index", slot)
    tint = np.empty(len(me.loops) * 4, np.float32)
    me.color_attributes["tint"].data.foreach_get("color", tint)
    tint = tint.reshape(-1, 4)[own.reshape(-1, 3)[:, 0]]
    plastic = slot == me.materials.find("plastic")
    berry = (tint[:, 0] > 2.2 * tint[:, 1]) & (tint[:, 0] > 2.2 * tint[:, 2]) & (tint[:, 0] > 0.15)
    t = t.reshape(-1, 3)
    trees = {k: BVHTree.FromPolygons(v.tolist(), t[on].tolist()) for k, on in (("wire", plastic & ~berry), ("any", plastic))}
    loose: dict[int, list] = defaultdict(list)
    for b in info["bulbs"]:
        hit = trees["any" if b["kind"] == "bubble" else "wire"].find_nearest(Vector(b["at"]))
        if hit[3] is None or hit[3] > FAR:
            loose[b["string"]].append((round(hit[3] or 9, 3), b["kind"], b["at"]))
    many = sum(map(len, loose.values()))
    print(f"{name}: {many} of {len(info['bulbs'])} bulbs hang on nothing", flush=True)
    for s, some in sorted(loose.items()):
        p = np.array([q[2] for q in some])
        print(f"   string {s} ({some[0][1]}): {len(some)}, up to {max(q[0] for q in some)} m off, between {p.min(0).round(2).tolist()} and {p.max(0).round(2).tolist()}")
    # Wires that touch are one; each has to come to a socket, or go down into the snow or into the house.
    wire = plastic & ~berry 
    piece = pieces(t[wire], len(v))
    used = np.unique(t[wire])
    e = np.vstack([t[wire][:, [0, 1]], t[wire][:, [1, 2]], t[wire][:, [2, 0]]])  # long stretches of wire have no corners of their own
    far = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    e, far = e[far > TOUCH], far[far > TOUCH]
    more = np.repeat(np.arange(len(e)), np.ceil(far / TOUCH).astype(int))
    u = (np.arange(len(more)) - np.r_[0, np.cumsum(np.ceil(far / TOUCH).astype(int))[:-1]][more])[:, None] * TOUCH / far[more][:, None]
    spots = np.vstack([v[used], v[e[more, 0]] * (1 - u) + v[e[more, 1]] * u])
    whose = np.r_[piece[used], piece[e[more, 0]]]
    cells: dict[tuple, int] = {}
    root = {int(k): int(k) for k in np.unique(piece[used])}

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for cell, i in zip(map(tuple, np.floor(spots / TOUCH).astype(int)), whose, strict=True):
        cells.setdefault(cell, int(i))
        root[find(int(i))] = find(cells[cell])
    near = [d for d in np.ndindex(3, 3, 3) if d > (1, 1, 1)]
    for cell, i in list(cells.items()):
        for d in near:
            j = cells.get((cell[0] + d[0] - 1, cell[1] + d[1] - 1, cell[2] + d[2] - 1))
            if j is not None:
                root[find(i)] = find(j)
    of = np.array([find(int(i)) for i in whose])
    tree = {k: spots[of == k] for k in np.unique(of)}
    lit = {k: 0 for k in tree}
    where = {tuple(c): k for k, q in tree.items() for c in np.floor(q / 0.03).astype(int)}
    for b in info["bulbs"]:
        c = np.floor(np.array(b["at"]) / 0.03).astype(int)
        for d in np.ndindex(3, 3, 3):
            k = where.get((c[0] + d[0] - 1, c[1] + d[1] - 1, c[2] + d[2] - 1))
            if k is not None:
                lit[k] += 1
                break
    socket = (tint[:, 0] > 1.6 * tint[:, 1]) & (tint[:, 1] > 1.6 * tint[:, 2]) & (slot == me.materials.find("plastic"))  # the orange adapter in it
    boxes = v[np.unique(t[socket])] if socket.any() else np.empty((0, 3))
    for k, q in sorted(tree.items(), key=lambda kv: -lit[kv[0]]):
        if lit[k] < 3 or q[:, 2].min() < 0.0 or (len(boxes) and min(np.linalg.norm(boxes - p, axis=1).min() for p in q[:: max(1, len(q) // 4000)]) < 0.2):
            continue
        if np.ptp(q, axis=0).max() < 0.95 and lit[k] < 30 and {b["kind"] for b in info["bulbs"] if np.linalg.norm(np.array(b["at"]) - q.mean(0)) < 0.35} == {"mini"}:
            print(f"   a wreath at {q.mean(0).round(2).tolist()}: in at the door?")
            continue
        print(f"   {lit[k]} bulbs on a wire that leads nowhere, between {q.min(0).round(2).tolist()} and {q.max(0).round(2).tolist()}")
    return many


def main() -> None:
    names = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    total = sum(check(n) for n in names or HOUSES if (kit.KIT / f"{n}.blend").exists())
    print(f"altogether {total}")


main()
