# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""What lies so close upon something else that the two take turns on the screen: a label on its tin, a drawing on its wall. Largest first.
Packing rounds every point to the asset's size / 65535, a quarter of a millimetre in a house, so what is nearer than twice that may come out behind what it lies on; and afar the card tells depths no finer.

usage: uv run tools/layers.py ASSET ... [--mm 0.6] [--top 25] [--cm2 1]     KIT=folder for shapes built elsewhere; places are in the asset's own axes, as corners.py gives them
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("KIT") or ROOT / "out/kit")
sys.path.insert(0, str(ROOT / "tools/kit"))
from palette import PALETTE

NAMES = np.array(list(PALETTE))
LEAFY = ["needles", "sprig", "sprigs", "snow", "leaf", "lace"]
CELL = 0.05


def cells(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells each triangle passes through: (triangle, cell)."""
    long = np.max([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    n = np.clip(np.ceil(long / (CELL * 0.5)).astype(int), 1, 400)
    of, at = [], []
    for k in np.unique(n):
        t = np.flatnonzero(n == k)
        i, j = np.divmod(np.arange((k + 1) ** 2), k + 1)
        keep = i + j <= k
        u, v = i[keep] / k, j[keep] / k
        for part in np.array_split(t, max(1, len(t) * len(u) // 2_000_000)):
            q = p[part, 0][:, None] * (1 - u - v)[None, :, None] + p[part, 1][:, None] * u[None, :, None] + p[part, 2][:, None] * v[None, :, None]
            c = np.floor(q / CELL).astype(np.int64) + 4096
            key = ((c[..., 0] << 26) | (c[..., 1] << 13) | c[..., 2]).ravel()
            # Both in one number, 24 bits and 39: sorting rows takes ten times as long.
            pair = np.unique((np.repeat(part, len(u)).astype(np.int64) << 39) | key)
            of.append(pair >> 39); at.append(pair & ((1 << 39) - 1))
    return np.concatenate(of), np.concatenate(at)


def pairs(pos: np.ndarray, tri: np.ndarray, mat: np.ndarray, tint: np.ndarray, mm: float) -> tuple[np.ndarray, ...]:
    """Triangles that lie on larger ones, both facing one way and looking different: (which triangles were asked, upper, lower, share of the upper that does, millimetres between them and over it if more than 0, normals, twice the areas)."""
    asked = np.flatnonzero(~np.isin(mat[tri[:, 0]], LEAFY))
    p = pos[tri[asked]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice = np.linalg.norm(n, axis=1)
    ok = twice > 2e-7
    asked, p, n, twice = asked[ok], p[ok], n[ok] / twice[ok][:, None], twice[ok]
    kind, hue = mat[tri[asked, 0]], tint[tri[asked]].mean(1)
    of, at = cells(p)
    way = (np.round(n * 5).astype(np.int64) + 8) @ (256, 16, 1)
    # How high each lies in its cell along its own normal, in steps of 4 mm: only what shares a step or has the next one can touch.
    middle = (np.stack([at >> 26, (at >> 13) & 8191, at & 8191], 1) - 4096 + 0.5) * CELL
    high = np.floor(((p[of, 0] - middle) * n[of]).sum(1) / 0.004).astype(np.int64)
    fits = np.abs(high) < 30
    of, at, high = of[fits], at[fits], high[fits]
    of, key = np.r_[of, of], np.r_[at, at] * (1 << 18) + np.r_[way[of], way[of]] * 64 + np.r_[high, high + 1] + 31
    order = np.argsort(key, kind="stable")
    of, key = of[order], key[order]
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    size = np.diff(np.r_[start, len(key)])
    hits = [np.empty(0, np.int64)]
    for k in np.unique(size[size > 1]):
        rows = start[size == k]
        for part in np.array_split(rows, max(1, len(rows) * k * k // 3_000_000)):
            g = of[part[:, None] + np.arange(k)]
            a, b = np.repeat(g, k, axis=1).ravel(), np.tile(g, (1, k)).ravel()
            near = (a != b) & (twice[a] <= twice[b])
            a, b = a[near], b[near]
            near = np.abs(((p[a, 0] - p[b, 0]) * n[b]).sum(1)) < 0.004
            a, b = a[near], b[near]
            keep = ((n[a] * n[b]).sum(1) > 0.9995) & ((kind[a] != kind[b]) | (np.abs(hue[a] - hue[b])[:, :3].max(1) > 0.03))
            hits.append(np.unique((a[keep].astype(np.int64) << 32) | b[keep]))
    both = np.unique(np.concatenate(hits))
    a, b = both >> 32, both & 0xFFFFFFFF
    e1, e2 = p[b, 1] - p[b, 0], p[b, 2] - p[b, 0]
    share, over = np.zeros(len(a)), np.full(len(a), 9.0)
    for u, v in ((1 / 3, 1 / 3), (0.1, 0.1), (0.8, 0.1), (0.1, 0.8)):
        s = p[a, 0] * (1 - u - v) + p[a, 1] * u + p[a, 2] * v - p[b, 0]
        high = (s * n[b]).sum(1) * 1000
        x, y = (np.cross(s, e2) * n[b]).sum(1) / twice[b], (np.cross(e1, s) * n[b]).sum(1) / twice[b]
        on = (x > 1e-3) & (y > 1e-3) & (x + y < 1 - 1e-3) & (np.abs(high) < mm)
        share += on / 4
        over = np.where(on & (np.abs(high) < np.abs(over)), high, over)
    on = share > 0
    return asked, a[on], b[on], share[on], over[on], n, twice


def lifted(pos: np.ndarray, tri: np.ndarray, mat: np.ndarray, tint: np.ndarray, boxes: list[tuple] = (), mm: float = 0.75, to: float = 1.0) -> tuple[np.ndarray, int]:
    """The points, with whatever lies nearer than `mm` upon something else brought `to` millimetres off it: (points, how many moved). What lies in one of the `boxes` answers to a deed by where it is, and stays."""
    out = pos.astype(float).copy()
    free = np.ones(len(pos), bool)
    for lo, hi in boxes:
        lo, hi = np.array(lo) - 0.003, np.array(hi) + 0.003
        free &= ~((pos > lo) & (pos < hi)).all(1)
        # And what such a thing lies on, however large: lifted, it would bury it.
        under = tri[((pos[tri].min(1) < hi) & (pos[tri].max(1) > lo)).all(1)]
        q = pos[under]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        near = np.abs((((lo + hi) / 2 - q[:, 0]) * n).sum(1)) <= (np.abs(n) * (hi - lo) / 2).sum(1)
        free[under[near].ravel()] = False
    # One point may stand there several times, each with a normal of its own; and what is stacked, line on sheet on wall, is lifted from below up.
    _, one = np.unique(np.round(pos * 20000).astype(np.int64), axis=0, return_inverse=True)
    one = one.ravel()
    for _ in range(3):
        asked, a, _, _, over, n, _ = pairs(out, tri, mat, tint, mm)
        up = over > -0.02
        a, need = a[up], (to - over[up]) / 1000
        if not len(a):
            break
        push = np.zeros(len(n)); np.maximum.at(push, a, need)
        moved = np.flatnonzero(push)
        corner, way = tri[asked[moved]].ravel(), np.repeat(n[moved], 3, axis=0)
        far = np.repeat(push[moved], 3)
        # Along the sum of its faces' ways, as far as the one that needs most.
        total, most = np.zeros((one.max() + 1, 3)), np.zeros(one.max() + 1)
        np.add.at(total, one[corner], way); np.maximum.at(most, one[corner], far)
        total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
        # Only the points of these faces: the same place may be the wall's own corner.
        mine = np.unique(corner); mine = mine[free[mine]]
        out[mine] += total[one[mine]] * most[one[mine]][:, None]
    return out, int((np.abs(out - pos).max(1) > 1e-6).sum())


def layers(name: str, mm: float, lift: bool = False) -> list[tuple]:
    d = np.load(KIT / f"{name}.npz", allow_pickle=True)
    pos, tri, mat = d["near_pos"].astype(float), d["near_index"], NAMES[d["near_mat"]]
    tint = d["near_tint"].astype(float) if "near_tint" in d.files else np.zeros((len(pos), 4))
    if lift:
        pos, _ = lifted(pos, tri, mat, tint)
    asked, a, b, share, over, _, twice = pairs(pos, tri, mat, tint, mm)
    p, kind, gap = pos[tri[asked]], mat[tri[asked, 0]], np.abs(over)
    mid, size_ = p[a].mean(1), twice[a] / 2 * share * 1e4
    groups: dict[tuple, list] = {}
    for i in range(len(a)):
        g = groups.setdefault((*np.floor(mid[i] / 0.3).astype(int), kind[a[i]], kind[b[i]]), [0.0, 9.0, np.zeros(3)])
        g[0] += size_[i]; g[1] = min(g[1], gap[i]); g[2] += mid[i] * size_[i]
    return sorted(((g[0], g[1], g[2] / g[0], k[3], k[4]) for k, g in groups.items()), key=lambda q: -q[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("assets", nargs="+"); ap.add_argument("--mm", type=float, default=0.6); ap.add_argument("--top", type=int, default=25); ap.add_argument("--cm2", type=float, default=1.0); ap.add_argument("--lifted", action="store_true", help="as pack.py leaves it")
    o = ap.parse_args()
    for name in o.assets:
        r = [q for q in layers(name, o.mm, o.lifted) if q[0] >= o.cm2]
        print(f"{name}: {len(r)} places, {sum(q[0] for q in r):.0f} cm2 closer than {o.mm} mm")
        for area, gap, at, up, down in r[: o.top]:
            print(f"  {area:7.0f} cm2  {gap:.2f} mm  {up} on {down}  at {at[0]:.2f},{at[1]:.2f},{at[2]:.2f}")
