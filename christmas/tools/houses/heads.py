"""Where a visitor's head could get into a house from outside: whatever is lower than 1.85 m over the ground he can stand on, with nothing under it that keeps his body away.

usage: tools/blender.sh -b --factory-startup -P tools/houses/heads.py -- [NAME ...] [--all]     (HOUSES_OUT: another folder than out/kit; without names all houses; --all: small things too, not only those a head's breadth across)
The ground is that of plan/ground.npy with the snow blown against the walls, floors and low steps raise it; solids are the shell's, its inside's and those of what stands on the lot.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import kit

if "HOUSES_OUT" in os.environ:
    kit.KIT = Path(os.environ["HOUSES_OUT"])
HOUSES = ("show", "couple", "icicles", "dark", "candles", "kids", "blue", "engineer", "party", "grandmother", "den", "dinner", "ladder")
PLAN = json.loads((kit.ROOT / "plan/plan.json").read_text())
GROUND = np.load(kit.ROOT / "plan/ground.npy")
W, D = PLAN["tile"]
CELL = 0.08
KNEE = 0.45
"""What is lower than that is stepped on (src/world/obstacles.ts)."""
LOW, HEAD = 1.25, 1.85
"""Metres over the ground between which a head goes: eyes are at 1.62, and bow a little."""
AWAY = 0.27 - 0.11
"""The body stays 0.27 m off a solid, eyes go 0.11 m ahead of it."""
SOFT = ("sprig", "needles", "ice", "glass_dark", "lit", "plastic", "curtain")
"""What a head may brush: greenery, icicles, wires"""


def inside(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    q, r = poly, np.roll(poly, -1, 0)
    hit = np.zeros(len(p), bool)
    for (ax, ay), (bx, by) in zip(q, r, strict=True):
        if ay != by:
            hit ^= ((ay > p[:, 1]) != (by > p[:, 1])) & (p[:, 0] < (bx - ax) * (p[:, 1] - ay) / (by - ay) + ax)
    return hit


def gap(p: np.ndarray, s: dict) -> np.ndarray:
    """How far places are outside a solid; 0 in it."""
    if "at" in s:
        return np.maximum(np.hypot(*(p - s["at"]).T) - s["r"], 0)
    q = np.array(s["poly"], float)
    away = np.full(len(p), 9e9)
    for a, b in zip(q, np.roll(q, -1, 0), strict=True):
        e = b - a
        t = np.clip(((p - a) @ e) / max(e @ e, 1e-9), 0, 1)
        away = np.minimum(away, np.hypot(*(p - a - t[:, None] * e).T))
    return np.where(inside(p, q), 0, away)


def on_lot(name: str, lot: dict) -> list[dict]:
    """Solids of the things that stand on this lot, in the house's axes."""
    out = []
    for t in PLAN["things"]:
        f = kit.ROOT / f"out/kit/{t['asset']}.json"
        if t.get("lot") != name or not f.exists():
            continue
        c, s = np.cos(t["yaw"]), np.sin(t["yaw"])
        a, b = np.cos(lot["yaw"]), np.sin(lot["yaw"])

        def back(q: list[float]) -> list[float]:
            x, z = t["x"] + (q[0] * c - q[1] * s) * t["scale"] - lot["x"], t["z"] + (-q[0] * s - q[1] * c) * t["scale"] - lot["z"]  # noqa: B023
            return [x * a - z * b, -(x * b + z * a)]  # noqa: B023

        for q in json.loads(f.read_text())["solids"]:
            out.append({**q, "poly": [back(p) for p in q["poly"]]} if "poly" in q else {**q, "at": back(q["at"]), "r": q["r"] * t["scale"]})
    return out


def check(name: str, small: bool) -> int:
    kit.fresh()
    lot = next(q for q in PLAN["lots"] if q["name"] == name)
    me = kit.load(name).objects[f"{name}.near"].data
    info = json.loads((kit.KIT / f"{name}.json").read_text())
    inner = kit.ROOT / f"out/kit/{name}_in.json"
    solids, floors = info["solids"], list(info["floors"])
    if inner.exists():
        more = json.loads(inner.read_text())
        solids, floors = solids + more["solids"], floors + more["floors"]
    solids = [s for s in solids + on_lot(name, lot) if s.get("z", 0) < 1.0 + 1e-6 or s.get("z") is None]
    me.calc_loop_triangles()
    mats = [m.name for m in me.materials]
    v = np.array([p.co for p in me.vertices])
    tri = np.array([q.vertices[:] for q in me.loop_triangles])
    mat = np.array([mats[q.material_index] for q in me.loop_triangles])
    tri, mat = tri[~np.isin(mat, SOFT)], mat[~np.isin(mat, SOFT)]
    high = v[tri][:, :, 2]
    near = (high.min(1) < 3.4) & (high.max(1) > LOW - 1)
    tri, mat = v[tri[near]], mat[near]
    # Points all over each face, a hand apart; faces of one size at a time.
    many = np.maximum(1, np.ceil(np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(1) / CELL)).astype(int)
    points, of = [], []
    for n in np.unique(many):
        q = tri[many == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        i, j = (i[i + j <= n] / n)[None, :, None], (j[i + j <= n] / n)[None, :, None]
        points.append((q[:, :1] + i * (q[:, 1:2] - q[:, :1]) + j * (q[:, 2:] - q[:, :1])).reshape(-1, 3))
        of.append(np.repeat(np.flatnonzero(many == n), i.shape[1]))
    p, of = np.vstack(points), np.concatenate(of)
    keep = (p[:, 2] > LOW - 1) & (p[:, 2] < 3.2)
    for q in info["solids"]:  # the walls, and all that is in them: most of a house
        a = np.array(q.get("poly", [[0, 0]]), float)
        if q.get("top", 9) > 3 and np.ptp(a, axis=0).min() > 1 and len(a) == 4:
            keep &= ~((p[:, :2] > a.min(0)) & (p[:, :2] < a.max(0))).all(1) | (np.abs(np.roll(a, -1, 0) - a).min(1) > 0.01).any()
    p, of = p[keep], of[keep]
    _, one = np.unique(np.c_[np.round(p / 0.04).astype(int)], axis=0, return_index=True)  # one for every place
    p, of = p[one], of[one]
    # The ground under each.
    c, s = np.cos(lot["yaw"]), np.sin(lot["yaw"])
    x, z = lot["x"] + p[:, 0] * c - p[:, 1] * s, lot["z"] - p[:, 0] * s - p[:, 1] * c
    h, w = GROUND.shape
    g = GROUND[np.clip(((z + D / 2) / D * h).astype(int), 0, h - 1), np.clip(((x + W / 2) / W * w).astype(int), 0, w - 1)] - lot["y"]
    for f in floors:
        on = inside(p[:, :2], np.array(f["poly"], float))
        g = np.where(on & (f["z"] < 1.2), np.maximum(g, f["z"]), g)
    up = p[:, 2] - g
    bad = (up > LOW) & (up < HEAD)
    over = (up >= HEAD) & (mat[of] != "metal")
    for q in solids:
        if q.get("top", 9) >= KNEE:
            over &= gap(p[:, :2], q) > AWAY
    least = f"; lowest overhead {up[over].min():.2f} at {p[over][up[over].argmin()].round(2).tolist()} ({mat[of[over][up[over].argmin()]]})" if over.any() else ""
    p, of, up = p[bad], of[bad], up[bad]
    free = np.ones(len(p), bool)
    for q in solids:
        if q.get("top", 9) >= KNEE:
            free &= gap(p[:, :2], q) > AWAY
    p, of, up = p[free], of[free], up[free]
    # In heaps a third of a metre wide.
    key = np.round(p / 0.34).astype(int)
    heaps: list[set] = []
    cells = {tuple(k) for k in key}
    while cells:
        todo, heap = [cells.pop()], set()
        while todo:
            a = todo.pop()
            heap.add(a)
            for d in np.ndindex(3, 3, 3):
                b = (a[0] + d[0] - 1, a[1] + d[1] - 1, a[2] + d[2] - 1)
                if b in cells:
                    cells.remove(b)
                    todo.append(b)
        heaps.append(heap)
    said = []
    for heap in heaps:
        on = np.array([tuple(k) in heap for k in key])
        lo, hi = p[on].min(0), p[on].max(0)
        if not small and (hi - lo).max() < 0.16:
            continue
        what = sorted({str(m) for m in mat[of[on]]})
        said.append((float(up[on].min()), f"   {lo.round(2).tolist()} to {hi.round(2).tolist()}, lowest {up[on].min():.2f} over the ground: {', '.join(what)}"))
    print(f"{name}: {len(said)} places a head could get into{least}", *(q for _, q in sorted(said)), sep="\n", flush=True)
    return len(said)


def main() -> None:
    words = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    names = [w for w in words if not w.startswith("--")] or [n for n in HOUSES if (kit.KIT / f"{n}.blend").exists()]
    print(f"altogether {sum(check(n, '--all' in words) for n in names)}")


main()
