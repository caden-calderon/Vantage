"""No hidden layers. What lies less than a finger's breadth of a hair over a flat face (ink on card, paint on a plank, a card on a wall) is cut out of that face, so that two of them never fight for the same dot of the
picture, however far off one stands and however the pack rounds (0.23 mm a step in this house). Nothing is moved: only what nobody could see goes.
build_dark.py calls cut() last, before the light's map is laid out. The areas are worked out by shapely, which Blender has not: this file, run by uv, is also that half of it."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kit import Mesh

NEAR = 0.0016
"""Metres: what lies closer than this over another face is one with it."""
RIM = 0.00015
"""So far the lower one still reaches in under the edge of the upper, or there would be a slit."""
SOFT = {"snow", "ice"}
"""What is never cut: the page crumbles it at its edges."""
WIDE = 0.022
"""A smooth face is cut too if it is at least so wide both ways, the front of a plate with rounded edges; smaller ones are bits of something round, and would show as facets."""


def cut(p: Mesh, pieces: Sequence[dict]) -> None:
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    v = np.vstack(p.verts)
    tris, owner = [], []
    for i, f in enumerate(p.faces):
        for k in range(1, len(f) - 1):
            tris.append((f[0], f[k], f[k + 1]))
            owner.append(i)
    ix, own = np.array(tris), np.array(owner)
    t = v[ix]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(n, axis=1)
    n /= np.maximum(size, 1e-30)[:, None]
    first = np.zeros(len(p.faces), int)
    whole = np.zeros(len(p.faces))
    way = np.zeros((len(p.faces), 3))
    np.add.at(way, own, np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    whole = np.linalg.norm(way, axis=1)
    way /= np.maximum(whole, 1e-30)[:, None]
    first[own[::-1]] = np.arange(len(own))[::-1]
    lo, hi = np.full((len(p.faces), 3), 1e9), np.full((len(p.faces), 3), -1e9)
    np.minimum.at(lo, own, t.min(1))
    np.maximum.at(hi, own, t.max(1))
    # What comes, goes or swings must leave something behind it
    moves = np.zeros(len(p.faces), int)
    for k, q in enumerate(pieces):
        moves[((lo >= np.array(q["lo"]) - 1e-4) & (hi <= np.array(q["hi"]) + 1e-4)).all(1)] = k + 1
    own_ways = hasattr(p, "normals")  # the props' mesh
    level = np.array([len(f) == 3 or np.abs((v[list(f)] - v[f[0]]) @ way[i]).max() < 2e-5 for i, f in enumerate(p.faces)])
    cloth = np.array([m in ("cloth_plain", "wool", "curtain") for m in p.mats])
    if own_ways:
        level &= np.array([not np.any(q) for q in p.normals])
    broad = np.sort(hi - lo, axis=1)[:, 1] > WIDE
    under = level & (~np.array(p.smooth) | (broad & ~cloth)) & np.array([m not in SOFT for m in p.mats]) & (whole > 1e-10)
    over = np.array([m != "snow" for m in p.mats]) & (whole > 1e-10)
    tree = BVHTree.FromPolygons([Vector(q) for q in t.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(t))], epsilon=0.0)
    spots = np.array([(1 / 3, 1 / 3, 1 / 3), (0.96, 0.02, 0.02), (0.02, 0.96, 0.02), (0.02, 0.02, 0.96), (0.49, 0.49, 0.02), (0.02, 0.49, 0.49), (0.49, 0.02, 0.49)])
    pairs: dict[int, set[int]] = {}
    for i in np.flatnonzero(over[own] & (size > 1e-12)):
        down, me = Vector(-n[i]), int(own[i])
        many = spots if size[i] < 0.02 else np.vstack([spots, np.random.default_rng(int(i)).dirichlet((1, 1, 1), min(400, int(size[i] / 0.003)))])
        for b in many:
            at = Vector(b @ t[i]) - down * 2e-5
            left = NEAR + 2e-5
            for _ in range(12):
                hit, _w, j, far = tree.ray_cast(at, down, left)
                if hit is None:
                    break
                other = int(own[j])
                if other != me and moves[other] == moves[me] and under[other] and way[other] @ n[i] > 0.9995:
                    deep = (NEAR + 2e-5 - left + far) - 2e-5
                    if deep > 1.5e-5 or other < me:  # level with each other: the later one is the one meant to be seen
                        pairs.setdefault(other, set()).add(me)
                left -= far + 1e-6
                at = hit + down * 1e-6
                if left <= 0:
                    break
    if not pairs:
        return
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "in.npz", Path(d) / "out.npz"
        low = np.array(sorted(pairs))
        need = np.array(sorted(set(low) | {k for s in pairs.values() for k in s}))
        flat = [np.array(p.faces[i]) for i in need]
        np.savez(a, v=v, need=need, corners=np.concatenate(flat), ends=np.cumsum([len(f) for f in flat]), way=way[need], low=low, tops=np.concatenate([sorted(pairs[i]) for i in low]), many=np.cumsum([len(pairs[i]) for i in low]))
        subprocess.run(["uv", "run", "-q", "--with", "shapely", "--with", "numpy", "python", __file__, str(a), str(b)], check=True)
        got = np.load(b)
    gone, was, points = set(got["gone"].tolist()), got["was"], got["points"]
    # Colours and the lie of the pattern as they were at each spot of the old face
    first_new = len(p.faces)
    for i in np.unique(was):
        mine = points[was == i]
        q = mine.reshape(-1, 3)
        if not moves[i] and any(((q >= np.array(k["lo"]) - 1e-5) & (q <= np.array(k["hi"]) + 1e-5)).all(1).any() for k in pieces):
            gone.discard(int(i))  # a corner in the box of something that moves would keep that from moving
            continue
        f = list(p.faces[i])
        c, uv, tint = v[f], np.asarray(p.uvs[i], float), np.asarray(p.tints[i], float)
        A = np.c_[c - c[0], np.ones(len(c))]
        solve = np.linalg.pinv(A, rcond=1e-9)
        Q = mine.reshape(-1, 3)
        spots_, back = np.unique(np.round(Q, 7), axis=0, return_inverse=True)
        B = np.c_[spots_ - c[0], np.ones(len(spots_))]
        faces = back.reshape(-1, 3)
        faces = list({frozenset(q.tolist()): tuple(q.tolist()) for q in faces if len(set(q.tolist())) == 3}.values())
        base = p.count
        p.verts.append(spots_)
        p.count += len(spots_)
        new_uv, new_tint = B @ (solve @ uv), B @ (solve @ tint) if tint.ndim == 2 else None
        for q in faces:
            p.faces.append(tuple(base + k for k in q))
            p.uvs.append(new_uv[list(q)])
            p.mats.append(p.mats[i])
            p.tints.append(new_tint[list(q)] if new_tint is not None else tint)
            p.smooth.append(False)
            if own_ways:
                p.normals.append(np.zeros((3, 3)))
    keep = [k for k in range(len(p.faces)) if k not in gone]
    for name in ("faces", "uvs", "mats", "tints", "smooth", *(["normals"] if own_ways else [])):
        setattr(p, name, [getattr(p, name)[k] for k in keep])
    print(f"cut: {len(gone)} faces that had something lying on them, now {len(p.faces) - (first_new - len(gone))}", flush=True)


def areas(a: str, b: str) -> None:
    import shapely
    from shapely.geometry import Polygon

    z = np.load(a)
    v, need, corners, ends, ways, tops, many = (z[k] for k in ("v", "need", "corners", "ends", "way", "tops", "many"))
    place = {int(k): i for i, k in enumerate(need)}
    of = lambda k: v[corners[(ends[place[k] - 1] if place[k] else 0) : ends[place[k]]]]
    gone, was, points = [], [], []
    for i, low in enumerate(z["low"]):
        low = int(low)
        c, n = of(low), ways[place[low]]
        x = np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        put = lambda q, c=c, x=x, y=y: np.c_[(q - c[0]) @ x, (q - c[0]) @ y]
        mine = shapely.make_valid(Polygon(put(c)))
        top = shapely.union_all([shapely.make_valid(Polygon(put(of(int(k)))).buffer(1e-6)) for k in tops[(many[i - 1] if i else 0) : many[i]]])
        rest = mine.difference(top.buffer(-RIM, join_style="mitre"))
        if mine.area - rest.area < 1e-8:
            continue
        gone.append(low)
        for part in shapely.get_parts(rest):
            if part.geom_type != "Polygon" or part.area < 2e-9:
                continue
            for q in shapely.get_parts(shapely.constrained_delaunay_triangles(part)):
                r = np.array(q.exterior.coords)[:3]
                turn = (r[1, 0] - r[0, 0]) * (r[2, 1] - r[0, 1]) - (r[2, 0] - r[0, 0]) * (r[1, 1] - r[0, 1])
                if abs(turn) < 1e-10:
                    continue
                r = r if turn > 0 else r[::-1]
                was.append(low)
                points.append(c[0] + r[:, :1] * x + r[:, 1:] * y)
    np.savez(b, gone=np.array(gone, int), was=np.array(was, int), points=np.array(points).reshape(-1, 3, 3))


if __name__ == "__main__":
    areas(sys.argv[1], sys.argv[2])
