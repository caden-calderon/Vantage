"""Finds what stands in something else, and what stands on nothing. Every face is remembered with the calls that made it, so that `range_` and `counter` are told apart although both end up in one mesh.

    CLASH=1 tools/blender.sh -b --factory-startup -P tools/gran/gbuild.py -- --only kitchen      # any build.py: writes clash_NAME.txt beside what it builds
    CLASH=1 CLASH_LEAST=0.004 ...                                                                # finer than 8 mm

In each function that puts several things together, all pairs of them: how deep the first reaches into the second and how much of it does so, then the other way round, and where (the asset's own axes). A knob's stem in
its door, a leg in its seat are meant to be there; a pillow in a blanket, a counter in a refrigerator, a coat in a wall are not. Faces have an outside only, so a sheet counts as solid behind it.
`floats` names whatever touches nothing within 1.2 m of it, and by how much. What hangs in the air on purpose (glass over a picture) shows up as well: this is a list to read, not a test to pass.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

import numpy as np

LEAST = float(os.environ.get("CLASH_LEAST", "0.008"))
"""Metres; what is less deep is not told."""
STOP = ("group", "main", "<module>", "save", "both")


class Part:
    """One call: what it drew itself, and the calls it made."""

    def __init__(self, name: str, line: int) -> None:
        self.name, self.line = name, line
        self.kids: dict[object, Part] = {}
        self.verts: list[np.ndarray] = []
        self.faces: list[tuple[int, ...]] = []
        self.count = 0

    def take(self, v: np.ndarray, faces: Sequence[Sequence[int]]) -> None:
        self.verts.append(v)
        self.faces += [tuple(int(i) + self.count for i in f) for f in faces]
        self.count += len(v)

    def whole(self) -> tuple[np.ndarray, list[tuple[int, ...]]]:
        """All faces from here down."""
        v, f, n = list(self.verts), list(self.faces), self.count
        for k in self.kids.values():
            a, b = k.whole()
            v.append(a)
            f += [tuple(i + n for i in q) for q in b]
            n += len(a)
        return (np.vstack(v) if v else np.empty((0, 3))), f


_roots: dict[int, Part] = {}


def remember(mesh: object, v: np.ndarray, faces: Sequence[Sequence[int]]) -> None:
    """Called by Mesh.add with corners as they lie in the asset. Calls into the kit itself count as one, by the line they stand on."""
    chain: list[tuple[object, str, int]] = []
    f: FrameType | None = sys._getframe(2)
    line = 0
    while f is not None and f.f_code.co_name not in STOP:
        if f.f_code.co_filename.endswith(("kit/kit.py", "props/shape.py", "home/small.py")) or f.f_code.co_name.startswith("<"):
            chain.clear()
        else:
            chain.append((f, f.f_code.co_name, line or f.f_lineno))
        line = 0
        f = f.f_back
    at = _roots.setdefault(id(mesh), Part("", 0))
    for key, name, _ in reversed(chain):
        at = at.kids.setdefault(key, Part(name, key.f_lineno))
    # A bare box or tube: known by its line.
    own = chain[0][0].f_lineno if chain else 0
    at.kids.setdefault(("line", own), Part(f"line {own}", own)).take(v, faces)


def reach(tree: object, points: np.ndarray, lo: np.ndarray, hi: np.ndarray, most: float = 0.4) -> tuple[float, float, np.ndarray]:
    """How deep the points lie behind the faces of a tree, what share of them does, and where the deepest is."""
    deep, many, spot = 0.0, 0, np.zeros(3)
    near = np.flatnonzero(((points > lo) & (points < hi)).all(1))
    for i in near:
        hit, normal, _, d = tree.find_nearest(points[i].tolist(), most)
        if hit is None or d < 1e-4:
            continue
        way = (points[i] - np.array(hit)) / d
        if way @ np.array(normal) < -0.8:
            many += d > LEAST
            if d > deep:
                deep, spot = d, points[i]
    return deep, many / max(1, len(points)), spot


def samples(v: np.ndarray, faces: Sequence[tuple[int, ...]]) -> np.ndarray:
    """Corners and middles; more of them on large faces."""
    out = [v]
    for f in faces:
        p = v[list(f)]
        mid = p.mean(0)
        out.append(mid[None])
        if np.ptp(p, axis=0).max() > 0.12:
            n = min(6, int(np.ptp(p, axis=0).max() / 0.08))
            for i in range(1, n):
                out.append(p + (mid - p) * i / n)
    q = np.vstack(out)
    return q if len(q) < 6000 else q[np.random.default_rng(0).permutation(len(q))[:6000]]


def tell(part: Part, path: str, lines: list[tuple[float, str]], afloat: list[str]) -> None:
    from mathutils.bvhtree import BVHTree

    kids = [k for k in part.kids.values()]
    made = []
    for k in kids:
        v, f = k.whole()
        if len(f):
            made.append((k, v, f, v.min(0), v.max(0)))
    here = f"{path}/{part.name}" if part.name else path
    if len(made) > 1:
        trees = [BVHTree.FromPolygons(v.tolist(), f, epsilon=0.0) for _, v, f, _, _ in made]
        points = [samples(v, f) for _, v, f, _, _ in made]
        name = lambda k: k.name if k.name.startswith("line") else f"{k.name} (line {k.line})"
        for i in range(len(made)):
            touches = False
            for j in range(len(made)):
                if i == j or (made[i][3] > made[j][4] + 0.004).any() or (made[j][3] > made[i][4] + 0.004).any():
                    continue
                touches = True
                if j < i or not trees[i].overlap(trees[j]):
                    continue
                a, sa, wa = reach(trees[j], points[i], made[j][3], made[j][4])
                b, sb, wb = reach(trees[i], points[j], made[i][3], made[i][4])
                if max(a, b) < LEAST:
                    continue
                w = wa if a >= b else wb
                lines.append((max(min(a, 0.4) * min(1, 4 * sa + 0.1), min(b, 0.4) * min(1, 4 * sb + 0.1)),
                              f"{here}: {name(made[i][0])} x {name(made[j][0])}: {a * 1000:.0f} mm ({sa:.0%} of it) / {b * 1000:.0f} mm ({sb:.0%}) at {w[0]:.2f},{w[1]:.2f},{w[2]:.2f}"))
            if not touches:
                gap = min((np.linalg.norm(np.maximum(0, np.maximum(made[i][3] - made[j][4], made[j][3] - made[i][4]))) for j in range(len(made)) if j != i), default=9)
                if gap < 1.2:
                    c = (made[i][3] + made[i][4]) / 2
                    afloat.append(f"{here}: {name(made[i][0])} floats, {gap * 1000:.0f} mm from the nearest, middle {c[0]:.2f},{c[1]:.2f},{c[2]:.2f}")
    for k, v, *_ in made:
        # Small things of a few boxes are left alone.
        if any(not q.name.startswith("line") for q in k.kids.values()) or np.linalg.norm(np.ptp(v, axis=0)) > 0.5:
            tell(k, here, lines, afloat)


def report(asset: str, mesh: object, into: Path) -> None:
    root = _roots.get(id(mesh))
    if root is None:
        return
    lines: list[tuple[float, str]] = []
    afloat: list[str] = []
    tell(root, asset, lines, afloat)
    into.mkdir(parents=True, exist_ok=True)
    lines.sort(key=lambda q: -q[0])
    (into / f"clash_{asset}.txt").write_text("\n".join(["# worst first: depth weighed by how much of the thing is in there", *(t for _, t in lines), "", "# touching nothing", *afloat]) + "\n")
    print(f"clash: {len(lines)} pairs, {len(afloat)} afloat, {into}/clash_{asset}.txt", flush=True)
