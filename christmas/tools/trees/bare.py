"""Bare trees: maples, an oak, birches, snags, saplings, the little lit one. grow.py makes the skeleton, wood.py the skin; here is what each of them is like, and how one skeleton is drawn
three times over.

The levels are matched by mass: the thinner ones draw fewer branches and twigs, and each of them wider, by just so much that all fine wood together covers what it covers near by. So a crown
keeps its darkness and its outline when one gives way to the next.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from cover import pictures
from grow import Shape, Skeleton, thin
from heap import (
    PALETTE,
    SNOW,
    UP,
    Asset,
    Heap,
    bank,
    dome,
    lumps,
    quads,
    snow_at,
    streaks,
    tube,
    unit,
)
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pillow import load
from wood import RIDGED, Slivers, limb, rows, tint

OLD = {"maple": (0.100, 0.088, 0.074), "oak": (0.082, 0.072, 0.060), "birch": (0.60, 0.565, 0.50), "dead": (0.185, 0.175, 0.160)}
YOUNG = {"maple": (0.056, 0.047, 0.041), "oak": (0.052, 0.045, 0.038), "birch": (0.050, 0.036, 0.032), "dead": (0.12, 0.108, 0.095)}
TWIG = {"maple": (0.036, 0.029, 0.026), "oak": (0.034, 0.029, 0.025), "birch": (0.034, 0.024, 0.022), "dead": (0.060, 0.054, 0.048)}
BARK = {"maple": RIDGED, "oak": RIDGED, "birch": "plaster", "dead": RIDGED}
THIN = 0.0125
"""Below this radius wood is flat strips, metres."""
DEEP = {"maple": 0.017, "oak": 0.027, "birch": 0.002, "dead": 0.008}


def colour(kind: str, r: np.ndarray) -> np.ndarray:
    """Young wood is darker and browner than old bark."""
    a, b = (0.012, 0.030) if kind == "birch" else (0.015, 0.09)
    t = np.clip((np.asarray(r, float) - a) / (b - a), 0, 1)[..., None]
    return np.array(YOUNG[kind]) * (1 - t) + np.array(OLD[kind]) * t


# --- What is on a trunk ---------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Marks:
    """Swellings and hollows of a trunk: (azimuth, height, ...) each."""

    ribs: list[tuple[float, float, float]]
    burls: list[tuple[float, float, float, float]]
    scars: list[tuple[float, float, float]]
    ground: float
    r: float
    seed: int
    roots: float
    knots: int
    even: float = 1.0
    """How far from round it is."""

    def __call__(self, a: np.ndarray, z: np.ndarray, out: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.random.default_rng(self.seed).uniform(0, 6.28, 8)
        turn = lambda b: (a - b + np.pi) % (2 * np.pi) - np.pi
        # Never quite round, and not the same way at any two heights.
        dr = self.even * out * (0.050 * np.sin(2 * a + f[0] + z * 0.5) + 0.035 * np.sin(3 * a + f[1] - z * 0.8) + 0.02 * np.sin(5 * a + f[2] + z * 1.1))
        shade = 1 + 0.16 * np.sin(a + f[3] + z * 0.6) * np.sin(z * 0.9 + f[4]) + 0.10 * np.sin(3 * a + f[5] + z * 2.3)
        for b, h, r in self.ribs:
            # What a limb brings down runs on below it as a rib, and folds into its neighbours above.
            low = np.clip(h - z, 0, None)
            dr = dr + (0.25 + 0.3 * self.even) * r * np.exp(-low / (0.35 + 5 * r)) * np.exp(-((turn(b) * out / (1.15 * r + 0.02)) ** 2)) * (z < h + r) * np.exp(-(np.clip(z - h, 0, None) / (r + 0.01)) ** 2)
        for b, h, size, up in self.burls:
            q = np.hypot(turn(b) * out, z - h) / size
            lump = np.exp(-(q**2)) * up
            dr = dr + lump * (1 + 0.35 * np.sin(turn(b) * out / size * 7 + f[6]) * np.sin((z - h) / size * 8 + f[7]))
            shade = shade * (1 - 0.25 * np.exp(-(q**2)))
        for b, h, size in self.scars:
            # A limb came off here long ago: a lip of new wood round a dark hollow, and an eyebrow over it.
            q = np.hypot(turn(b) * out, (z - h) * 0.8) / size
            dr = dr + size * 0.42 * np.exp(-(((q - 1) / 0.42) ** 2)) - size * 0.6 * np.exp(-((q / 0.6) ** 2))
            shade = shade * (1 - 0.72 * np.exp(-((q / 0.62) ** 4)))
        up = np.clip(z - self.ground, 0, None)
        spread = np.exp(-up / (0.10 + self.r * 0.62))
        rib = np.maximum(0, np.cos(a * self.knots * 0.5 + f[0] + 0.5 * np.sin(a + f[1]))) ** 2.2
        dr = dr + self.r * self.roots * (0.34 * spread + 0.85 * rib * spread**1.6)
        shade = shade * (1 - 0.3 * spread * (1 - rib))
        return dr, shade


def marks(k: Skeleton, line: list[int], roots: float) -> Marks:
    s, rng = k.s, np.random.default_rng(k.s.seed + 31)
    z = k.p[line, 2]
    base, on = sum(s.ground[:2]) * 0.95, set(line)
    ribs = []
    for i in line:
        for j in k.kids[i]:
            if j not in on and k.r[j] > 0.018 and k.p[i][2] > 1:
                far = j
                for _ in range(2):
                    far = max(k.kids[far], key=lambda q: k.r[q]) if k.kids[far] else far
                go = k.p[far] - k.p[i]
                ribs.append((float(np.arctan2(go[1], go[0])), float(k.p[i][2]), float(k.r[j])))
    r = float(np.interp(base + 1.0, z, k.r[line]))
    top = min(s.low, 5.5)
    burls = [(rng.uniform(-3.1, 3.1), base + rng.uniform(0.4, max(0.6, top - 0.6)), r * rng.uniform(0.3, 0.6), r * rng.uniform(0.14, 0.28)) for _ in range(s.burls)]
    scars = [(rng.uniform(-3.1, 3.1), base + rng.uniform(0.9, max(1.0, top - 0.3)), max(0.022, r * rng.uniform(0.14, 0.26))) for _ in range(2 if r > 0.1 and s.kind != "dead" else 0)]
    return Marks(ribs, burls, scars, base, r, s.seed, roots, 5 if s.trunk > 0.2 else 4, 0.35 if s.kind == "birch" else 1.0)


# --- Snow ------------------------------------------------------------------------------------------------------------------------------------------------------
def lie(h: Heap, p: np.ndarray, r: np.ndarray, rng: np.random.Generator, much: float = 1.0, full: bool = True) -> None:
    """Snow along the top of a limb: a low ridge, narrower than the limb, broken where it is steep or the wind has been. full: with rounded shoulders."""
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(3, round(long[-1] / (np.clip(0.16 + 2.2 * r.mean(), 0.2, 0.42) if full else 0.9)) + 1)
    at = np.linspace(0, long[-1], n)
    q, w = np.stack([np.interp(at, long, p[:, k]) for k in range(3)], -1), np.interp(at, long, r)
    d = unit(np.gradient(q, axis=0))
    flat = np.sqrt(np.clip(1 - d[:, 2] ** 2, 0, 1))
    keep = np.clip((flat - 0.40) / 0.42, 0, 1) * much
    f = keep * (1 + (0.32 * np.sin(at * 4.3 + rng.uniform(0, 6)) + rng.uniform(-0.3, 0.3, n)) * full)
    f = np.where(keep < 0.14, 0, np.clip(f, 0.25, 1.4))
    if full and n > 5:
        f[rng.uniform(0, 1, n) < 0.05 + 0.35 * (1 - np.clip(keep, 0, 1))] = 0
    up = unit(UP - d * d[:, 2:3])
    side = np.cross(d, up)
    big = full and w.max() > 0.05
    prof = [(-0.74, 0.42, -0.10), (-0.86, 0.62, 0.42), (-0.42, 0.90, 0.92), (0.05, 1.0, 1.0), (0.46, 0.88, 0.86), (0.86, 0.60, 0.38), (0.74, 0.42, -0.10)] if big else [(-0.92, 0.35, 0.0), (0.0, 0.8, 1.0), (0.92, 0.35, 0.0)]
    i = 0
    while i < n:
        if f[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < n and f[j + 1] > 0:
            j += 1
        k, i = np.arange(max(0, i - (not full)), min(n - 1, j + (not full)) + 1), j + 1
        if len(k) < 2:
            continue
        end = np.ones(len(k))
        end[0] = end[-1] = 0.3
        s = np.maximum(f[k], 0.3)
        ww, hh = w[k] * (0.45 + 0.55 * end * np.minimum(s, 1)), (0.016 + 0.34 * np.minimum(w[k], 0.12)) * s * end
        rows_ = np.stack([q[k] + side[k] * (x * ww)[:, None] + up[k] * (y * w[k] + z * hh)[:, None] for x, y, z in prof], 1)
        nn = np.stack([side[k] * x * 0.9 + up[k] * max(0.2, 1 - abs(x) * 0.8) for x, _, _ in prof], 1)
        h.put(rows_.reshape(-1, 3), quads(len(k), len(prof)), "snow", 0.5, None, unit(nn.reshape(-1, 3)))


def thread(white: Slivers, p: np.ndarray, r: np.ndarray, high: float, rng: np.random.Generator, miss: float = 0.25, much: float = 1.0, half: bool = False) -> None:
    """The thin line of snow on a thin branch: a band that stands on it."""
    side = rng.choice([-1.0, 1.0])
    for i in range(len(p) - 1):
        d = p[i + 1] - p[i]
        flat = np.linalg.norm(d[:2]) / max(np.linalg.norm(d), 1e-6)
        if flat < 0.5 or rng.uniform() < miss + 0.5 * (1 - flat):
            continue
        over = unit(np.cross(unit(d), UP)) * side
        a, b = p[i] + UP * r[i] * 0.7 + over * r[i] * 0.4, p[i + 1] + UP * r[i + 1] * 0.7 + over * r[i + 1] * 0.4
        t0, t1 = high * much * rng.uniform(0.6, 1.2), high * much * rng.uniform(0.35, 1.0)
        lean = UP - over * 0.45
        n = unit(over * 0.6 + UP * 0.6)
        c = np.zeros(3)
        white.one(a, b, b + lean * t1, n, c)
        if not half and (i or rng.uniform() < 0.5):
            white.one(a, b + lean * t1, a + lean * t0, n, c)


# --- Fine wood -------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Stroke:
    """A line of fine wood: points, and how wide it is at each."""

    p: np.ndarray
    wide: np.ndarray
    out: np.ndarray
    small: list[np.ndarray]
    end: bool = False

    @property
    def long(self) -> float:
        return float(np.linalg.norm(np.diff(self.p, axis=0), axis=1).sum())

    @property
    def area(self) -> float:
        return float((np.linalg.norm(np.diff(self.p, axis=0), axis=1) * (self.wide[1:] + self.wide[:-1]) / 2).sum())


def rod(h: Heap, p: np.ndarray, wide: np.ndarray, colour_: np.ndarray, rng: np.random.Generator) -> None:
    """Fine wood one may look at from a step away and from any side: three-sided, in one piece, with a bend or two of its own where it had none. wide: at each point, as for a stroke."""
    if len(p) == 2:
        d = p[1] - p[0]
        off = unit(np.cross(d, rng.normal(size=3))) * np.linalg.norm(d) * rng.uniform(0.04, 0.10)
        p, wide = np.array([p[0], p[0] + d * rng.uniform(0.4, 0.6) + off, p[1]]), np.array([wide[0], wide[0] * 0.62 + wide[1] * 0.38, wide[1]])
    r = np.asarray(wide, float) / 2
    d = unit(p[1] - p[0])
    # It starts within what bears it.
    p = np.vstack([p[0] - d * r[0] * 2, p[1:]])
    limb(h, p, np.maximum(r, 0.0011), "bark_maple", colour_, 3)


def cap(h: Heap, p: np.ndarray, r: np.ndarray, rng: np.random.Generator, much: float, across: int, miss: float = 0.12) -> None:
    """Snow on a branch: whole loads, one after the other along it, each closed all round, none where it is steep. r: of the wood, at each point."""
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = 0.03
    while at < run[-1] - 0.05:
        mean = float(np.interp(at, run, r))
        long = min(run[-1] - at, rng.uniform(0.35, 0.95) * (0.5 + min(1.0, mean / 0.02)))
        t = np.linspace(at, at + long, 5 if long < 0.45 else 7)
        q, w = np.stack([np.interp(t, run, p[:, k]) for k in range(3)], -1), np.interp(t, run, r)
        way = q[-1] - q[0]
        flat = float(np.hypot(*way[:2]) / max(np.linalg.norm(way), 1e-6))
        if flat > 0.55 and long > 0.1 and rng.uniform() > miss:
            t = (t - t[0]) / (t[-1] - t[0])
            full = np.sqrt(np.maximum(0, 1 - np.abs(2 * t - 1) ** 2.6))
            deep = (0.012 + 0.75 * np.minimum(w, 0.05)) * much * rng.uniform(0.75, 1.3) * min(1.0, flat * 1.3)
            load(h, q + UP * (w * 0.72)[:, None], (w * 0.86 + 0.003) * full, deep * full, across, int(rng.integers(1 << 30)), False, 0.6, 0.3, closed=True)
        at += long + rng.uniform(0.0, 0.12)


def twigs(k: Skeleton, chains: list[list[int]]) -> list[Stroke]:
    """Young wood: on a maple in pairs across from each other, each pair turned a quarter from the last. First those at the ends of branches, then the others in no order."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 77)
    ends: list[Stroke] = []
    out: list[Stroke] = []
    mid = np.array([*np.array(s.lean) * 0.7, 0])

    def one(into: list[Stroke], at: np.ndarray, go: np.ndarray, long: float, end: bool = False) -> None:
        d, pts = go, [at]
        parts = (0.38, 0.34, 0.28) if long > s.twig * 1.1 else (0.52, 0.48) if long > s.twig * 0.55 else (1.0,)
        for j, part in enumerate(parts):
            d = unit(d + UP * s.curl * (0.25 + 0.3 * j) + rng.normal(0, s.knots, 3))
            pts.append(pts[-1] + d * long * part)
        p, small = np.array(pts), []
        side = unit(np.cross(p[-1] - p[0], rng.normal(size=3)))
        for t in range(1, len(p)):
            here = p[t] if t < len(p) - 1 else p[t - 1] * 0.5 + p[t] * 0.5
            for sign in (1, -1):
                if rng.uniform() < 0.7:
                    way = unit(unit(p[t] - p[t - 1]) * 0.9 + side * sign * rng.uniform(0.5, 0.95) + UP * s.curl * 0.35 + rng.normal(0, 0.22, 3))
                    small.append(np.array([here, here + way * long * rng.uniform(0.2, 0.46) * (1 - 0.2 * t)]))
            side = np.cross(side, unit(p[-1] - p[0]))
        base = 0.0062 + 0.0055 * min(1.0, long / 0.5)
        wide = np.interp(np.arange(len(p)), [0, len(p) - 1], [base, base * 0.35])
        wide[-1] = 0
        into.append(Stroke(p, wide, unit((at - mid) * [1, 1, 0.15] - [0, 0, 0]), small, end))

    for c in chains:
        p, r = k.p[c], k.r[c]
        turn = rng.uniform(0, 6.28)
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        at = 0.12
        while at < long[-1]:
            i = min(int(np.searchsorted(long, at)), len(c) - 1)
            if r[i] < 0.02 and p[i][2] > s.low * 0.7:
                q = np.array([np.interp(at, long, p[:, j]) for j in range(3)])
                d = unit(p[i] - p[i - 1])
                a = unit(np.cross(d, UP + rng.normal(0, 0.05, 3)))
                b = np.cross(d, a)
                turn += 1.57 if s.pairs else 2.4
                for sign in (1, -1) if s.pairs else (1,):
                    if rng.uniform() < 0.85:
                        o = (np.cos(turn) * a + np.sin(turn) * b) * sign
                        one(out, q, unit(d * rng.uniform(0.5, 0.95) + o * 0.8), s.twig * rng.uniform(0.3, 1.0))
            at += rng.uniform(0.09, 0.2) / s.dense
        if k.r[c[-1]] < 0.02:
            d = unit(p[-1] - p[-2])
            for j in range(3 if s.dense >= 1 else 2):
                one(ends, p[-1], unit(d + rng.normal(0, 0.10 + 0.3 * j, 3)), s.twig * rng.uniform(0.8, 1.25), True)
    return ends + [out[i] for i in rng.permutation(len(out))]


# --- Limbs -----------------------------------------------------------------------------------------------------------------------------------------------------
def part(k: Skeleton, c: list[int], p: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How a limb leaves what bears it. It has run along inside the old wood for a while: it comes out of it slowly, thick at its foot, and only then goes its own way."""
    base, up = c[0], k.parent[c[0]]
    along = unit(k.p[base] - k.p[up]) if up >= 0 else UP
    thick, own = float(k.r[base]), float(r[1])
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    # As far as this from where it starts it is still bending round.
    bend = min(thick * 1.5 + own * 2.6, long[-1] * 0.7)
    to = np.array([np.interp(bend, long, p[:, j]) for j in range(3)])
    go = unit(to - p[0])
    alike = min(1.0, own / thick)
    foot = p[0] - along * min(thick * (0.5 + 1.1 * alike), 0.5) + go * [1, 1, 0] * thick * 0.25
    middle = p[0] + go * thick * 0.55 + along * own * 0.25
    t = np.array([0.0, 0.3, 0.55, 0.78, 1.0]) if own > 0.02 else np.array([0.0, 0.5, 1.0])
    curve = ((1 - t) ** 2)[:, None] * foot + (2 * t * (1 - t))[:, None] * middle + (t**2)[:, None] * to
    swell = 1 + (0.55 - 0.25 * alike) * (1 - t) ** 1.2
    rest = long > bend + own
    return np.vstack([curve, p[rest]]), np.r_[own * swell, r[rest]]


def limbs(h: Heap, k: Skeleton, chains: list[list[int]], level: int, least: float) -> list[tuple[list[int], np.ndarray, np.ndarray]]:
    """Draws all wood thicker than `least` and gives back each limb as drawn."""
    s, out = k.s, []
    bark, base = BARK[s.kind], sum(s.ground[:2]) * 0.95
    for c in chains:
        p, r = k.p[c].copy(), k.r[c].copy()
        root = k.parent[c[0]] < 0
        first = 0 if root else 1
        if r[first] < least:
            continue
        if not root:
            r[0] = r[1]
            p, r = part(k, c, p, r)
        elif len(p) > 2 and not s.broken:
            r[-1] *= 0.6
        # As far up as it is thick enough; the rest is fine wood.
        n = len(p) if r[-1] >= least else max(2, int(np.argmax(r < least)) + 1)
        p, r = p[:n], r[:n]
        out.append((c, p, r))
        if level:
            i = thin(p, r, (0, 0.10, 0.12 if root else 0.28)[level])
            q, w = p[i], r[i]
            grades = [(0.10, 8, 4), (0.05, 4, 3), (0.0, 3, 3)]
            a = 0
            while a < len(q) - 1:
                g = next(g for g in grades if w[a] >= g[0])
                b = a + 1
                while b < len(q) - 1 and w[b] >= g[0]:
                    b += 1
                mat = bark if w[a : b + 1].max() > 0.022 or s.kind != "birch" else "bark_maple"
                limb(h, q[a : b + 1], w[a : b + 1], mat, colour(s.kind, w[a : b + 1]), g[level])
                a = b
            continue
        more: Callable | None = marks(k, c, 1.0 if root else 0.0) if root else None
        other = None
        if s.kind == "dead":
            seed = s.seed
            # Bark that has not come off yet, in tongues from below.
            other = ((0.066, 0.053, 0.043), lambda a, z: lumps(np.stack([np.cos(a) * 1.4, np.sin(a) * 1.4, z * 0.7], -1), 1.6, seed) - 0.15 + 0.25 * (z - 2.0), 0.013)  # noqa: B023
        elif s.kind == "birch" and root:
            seed = s.seed
            other = ((0.055, 0.05, 0.045), lambda a, z: 0.95 * lumps(np.stack([np.cos(a) * 1.3, np.sin(a) * 1.3, z * 0.8], -1), 0.7, seed) + 0.12 - (z - base) / 0.42, 0.005)  # noqa: B023
        # Pieces, each with as many corners round as it is thick and near to the eye.
        a, ways = 0, unit(np.gradient(p, axis=0))
        while a < len(p) - 1:
            z, w = p[a][2], r[a]
            grade = (0 if z < base + 2.2 else 1 if z < base + 4.3 else 2) if w > 0.10 else 3 if w > 0.055 else 4 if w > 0.030 else 5 if w > 0.020 else 6
            stop = {0: base + 2.2, 1: base + 4.3}.get(grade, 1e9)
            floor_ = {0: 0.10, 1: 0.10, 2: 0.10, 3: 0.055, 4: 0.030, 5: 0.020, 6: 0.0}[grade]
            b = a + 1
            while b < len(p) - 1 and r[b] >= floor_ and p[b][2] < stop:
                b += 1
            q, w = p[a : b + 1], r[a : b + 1]
            mat = bark if w.max() > 0.022 or s.kind != "birch" else "bark_maple"
            if grade < 4 or root and s.kind in ("birch", "dead"):
                apart, every = {0: (0.033, 0.085), 1: (0.055, 0.14), 2: (0.085, 0.24)}.get(grade, (0.055, 0.22))
                if s.kind in ("birch", "dead"):
                    apart, every = max(0.02, apart * 0.75), every if s.kind == "dead" else 0.12
                sides = int(np.clip(round(2 * np.pi * float(w.max()) / apart), 9, 72))
                q, w = rows(q, w, every)
                deep_ = q[:, 2] > base - 0.12
                deep_[[0, -1]] = True
                q, w = q[deep_], w[deep_]
                limb(h, q, w, mat, colour(s.kind, w), sides, DEEP[s.kind], more, 1.6 if s.kind == "oak" else 1.2, 0.0, (a > 0, b < len(p) - 1), other, 0.22 if s.kind == "dead" else 1.0, (ways[a], ways[b]))
            else:
                sides = {4: 6, 5: 4, 6: 3}[grade]
                i = thin(q, w, {4: 0.014, 5: 0.02, 6: 0.028}[grade])
                limb(h, q[i], w[i], mat, colour(s.kind, w[i]), sides)
            a = b
    return out


def stroke(k: Skeleton, c: list[int], least: float, slack: float) -> Stroke | None:
    """What is left of a limb where it is too thin to be drawn round."""
    p, r = k.p[c], k.r[c].copy()
    if k.parent[c[0]] >= 0:
        r[0] = r[min(1, len(r) - 1)]
    a = 0 if r[0] < least else int(np.argmax(r < least)) if (r < least).any() else -1
    if a < 0 or len(p) - a < 2:
        return None
    p, r = p[a:], r[a:]
    i = thin(p, r, slack)
    w = 2 * r[i]
    w[-1] = 0.0035
    mid = np.array([*np.array(k.s.lean) * 0.7, 0])
    return Stroke(p[i], w, unit((p[0] - mid) * [1, 1, 0.15]), [])


def covered(h: Heap, more: tuple[Slivers, Slivers] | None = None) -> tuple[float, float]:
    """How much of the sky the crown takes, dark and white, with fine wood and its snow that are not in yet."""
    p, f, m = (h.whole()[i] for i in (0, 1, 3)) if h.t else (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int))
    white = m == SNOW
    for s, snow in zip(more or (), (False, True)):
        if s.v:
            f, white = np.vstack([f, np.arange(len(s.v) * 3).reshape(-1, 3) + len(p)]), np.r_[white, np.full(len(s.v), snow)]
            p = np.vstack([p, np.array(s.v).reshape(-1, 3)])
    a, b = pictures(p, f, white)
    return float(a[:, 6:].sum()), float(b[:, 6:].sum())


def web(k: Skeleton, laid: list[list[int]], pool: list[Stroke], most: int, slack: float, rng: np.random.Generator, level: int) -> list[Stroke]:
    """The fine wood of the thinner levels, no more than `most` triangles of it: the longest way out that nothing is drawn of yet, from wood that is there already to its tip; and again, and again.
    So whatever is drawn hangs on the tree, and the outline comes first. When the branches are done, twigs, each where most is missing."""
    n = len(k.p)
    on = np.zeros(n, bool)
    for c in laid:
        on[c] = True
    mid, out, used = np.array([*np.array(k.s.lean) * 0.7, 0]), [], 0
    tips = [i for i in range(n) if not k.kids[i]]
    # How long the way is from each tip back to wood that is drawn.
    def way(i: int) -> list[int]:
        c = [i]
        while not on[c[-1]] and k.parent[c[-1]] >= 0:
            c.append(k.parent[c[-1]])
        return c[::-1]

    heap = []
    for i in tips:
        c = way(i)
        heapq.heappush(heap, (-len(c) * rng.uniform(0.9, 1.1), i, len(c)))
    share = 0.72 if level == 1 else 1.0
    while heap and used < most * share:
        _, i, m = heapq.heappop(heap)
        c = way(i)
        if len(c) < 3:
            continue
        if len(c) < m:
            heapq.heappush(heap, (-len(c) * 1.0, i, len(c)))
            continue
        on[c] = True
        p, r = k.p[c], k.r[c].copy()
        r[0] = min(r[0], r[1] * 1.1)
        j = thin(p, r, slack if level == 1 else max(slack, 0.2 * float(np.linalg.norm(p[-1] - p[0]))))
        out.append(Stroke(p[j], np.r_[2 * r[j[:-1]], 0], unit((p[0] - mid) * [1, 1, 0.15]), []))
        used += 2 * len(j) - 3
    if not pool:
        return out
    at = np.array([(t.p[0] + t.p[-1]) / 2 for t in pool])
    have = np.vstack([t.p for t in out]) if out else np.zeros((1, 3))
    have = np.vstack([have, *[(t.p[:-1] + t.p[1:]) / 2 for t in out]])
    gap = np.full(len(at), 1e9)
    for a in range(0, len(have), 300):
        gap = np.minimum(gap, np.linalg.norm(at[:, None] - have[None, a : a + 300], axis=2).min(1))
    gap = (gap + 0.12) * rng.uniform(0.5, 1.0, len(gap)) * np.array([1.3 if t.end else 1.0 for t in pool])
    while used < most and gap.max() > 0:
        i = int(gap.argmax())
        t = pool[i]
        out.append(Stroke(np.array([t.p[0], t.p[0] + (t.p[-1] - t.p[0]) * (1.0 if level == 1 else 1.3)]), np.array([t.wide[0], 0.0]), t.out, []))
        used += 1
        gap[i] = 0
        gap = np.minimum(gap, np.linalg.norm(at - at[i], axis=1) + 0.03)
    return out


# --- The tree --------------------------------------------------------------------------------------------------------------------------------------------------
def build(s: Shape, near: Heap, far: Heap, speck: Heap) -> Skeleton:
    k = Skeleton(s)
    k.grow()
    chains = k.chains()
    rng = np.random.default_rng(s.seed + 5)
    fine = np.array(TWIG[s.kind])
    young = np.array(YOUNG[s.kind])

    # Near.
    drawn = limbs(near, k, chains, 0, THIN)
    k.drawn = drawn[0][1], drawn[0][2]
    k.feet = [(p, r) for c, p, r in drawn if k.parent[c[0]] < 0]
    if s.snow:
        for c, p, r in drawn:
            if k.parent[c[0]] < 0:
                a = int(np.argmax(p[:, 2] > max(1.6, s.low * 0.6)))
                p, r = p[a:], r[a:]
            thick = r > 0.02
            m = len(p) if thick.all() else int(np.argmin(thick))
            if m > 2:
                if s.stands:
                    cap(near, p[:m], r[:m], rng, s.snow, 5)
                else:
                    lie(near, p[:m], r[:m], rng, s.snow)
    dark, white = Slivers(rng), Slivers(rng)
    thin_ = [t for c in chains if (t := stroke(k, c, THIN, 0.03)) is not None]
    for t in thin_:
        if s.stands:
            rod(near, t.p, t.wide, young, rng)
            cap(near, t.p, t.wide / 2, rng, s.snow, 3, 0.25)
            continue
        dark.add(t.p, t.wide, young, t.out)
        if s.snow:
            thread(white, t.p, t.wide / 2, 0.010, rng, 0.12, s.snow)
    for _, p, r in drawn:
        if s.snow and r.min() < 0.02:
            a = int(np.argmax(r <= 0.02))
            i = a + thin(p[a:], r[a:], 0.02) if len(p) - a > 1 else []
            if len(i) > 1:
                if s.stands:
                    cap(near, p[i], r[i], rng, s.snow, 3)
                else:
                    thread(white, p[i], r[i], 0.018, rng, 0.2, s.snow)
    details(k, near, far, dark, white, drawn)
    if s.kind == "birch":
        skin(k, near, drawn)
    many = twigs(k, chains)
    left = s.budget[0] - near.triangles - len(dark.v) - len(white.v)
    count = 0
    for t in many:
        if left <= 0:
            break
        count += 1
        if s.stands:
            was = near.triangles
            rod(near, t.p, t.wide, fine, rng)
            for q in t.small:
                rod(near, q, np.array([t.wide[0] * 0.62, 0]), fine, rng)
            if count % 2 == 0:
                cap(near, t.p, t.wide / 2, rng, s.snow, 3, 0.3)
            left -= near.triangles - was
            continue
        was = len(dark.v) + len(white.v)
        dark.add(t.p, t.wide, fine, t.out)
        for q in t.small:
            dark.add(q, np.array([t.wide[0] * 0.62, 0]), fine, t.out)
        if s.snow and count % 2 == 0:
            thread(white, t.p[:2], t.wide[:2] / 2, 0.009, rng, 0.2, s.snow)
        left -= len(dark.v) + len(white.v) - was
    mass = dark.area + sum(2 * float((np.linalg.norm(np.diff(p, axis=0), axis=1) * (r[1:] + r[:-1]) / 2).sum()) for _, p, r in drawn if r.max() < 0.05)
    snow = white.area
    dark.put(near, "bark_maple")
    white.put(near, "snow")
    aim = covered(near)

    # Far, and farther: fewer strokes, each wider, until the mass is the same.
    for h, level, least, room, slack in ((far, 1, 0.034, s.budget[1], 0.07), (speck, 2, 0.075, s.budget[2], 0.4)):
        dark, white, rng = Slivers(rng), Slivers(rng), np.random.default_rng(s.seed + 8 + level)
        got = limbs(h, k, chains, level, max(least, s.trunk * (0.10, 0.24)[level - 1]))
        tall = h.triangles
        if s.snow and level == 1:
            for c, p, r in got:
                if k.parent[c[0]] < 0:
                    a = int(np.argmax(p[:, 2] > max(1.6, s.low * 0.6)))
                    p, r = p[a:], r[a:]
                if len(p) > 2:
                    lie(h, p, r, rng, s.snow, False)
        rest = room - h.triangles - (95 if level == 1 else 0)
        # The rest is shared out between dark and white.
        most = int(rest * ((0.80, 0.78)[level - 1] if s.snow else 1.0))
        picked = web(k, [c[: int(np.sum(k.r[c] >= max(least, s.trunk * (0.10, 0.24)[level - 1]))) + (k.parent[c[0]] >= 0)] for c, _, _ in got], many[:count], most, slack, rng, level)
        own = sum(t.area for t in picked) + sum(2 * float((np.linalg.norm(np.diff(p, axis=0), axis=1) * (r[1:] + r[:-1]) / 2).sum()) for _, p, r in got if r.max() < 0.05)
        # Every stroke gets as much wider as every other, at its foot; it still ends in a point. How much is tried, and put right by what it covers.
        room_ = max(sum(t.long * (0.5 if len(t.p) == 2 else 0.68) for t in picked), 1e-6)
        long = sorted(picked, key=lambda t: -t.long * np.linalg.norm(unit(t.p[-1] - t.p[0])[:2]))[: max(4, int((rest - most) / 1.7))] if s.snow else []
        wider, high = max(0.0, (mass - own) / room_), snow / max(sum(t.long for t in long) * 0.36, 1e-6)
        for turn in range(5):
            dark, white, rng = Slivers(np.random.default_rng(s.seed + level)), Slivers(rng), np.random.default_rng(s.seed + 18 + level)
            for t in picked:
                w = t.wide + wider * np.linspace(1, 0.35 if len(t.p) > 2 else 0, len(t.p))
                w[-1] = 0
                dark.add(t.p, np.maximum(w, 0), young if t.wide[0] > 0.012 else fine, t.out)
            for t in long:
                if len(white.v) >= rest - most:
                    break
                thread(white, t.p, np.full(len(t.p), max(t.wide[0], wider) / 2), high, rng, 0.0, 1.0, True)
            if turn == 4 or not picked:
                break
            now = covered(h, (dark, white))
            wider = float(np.clip(wider + (aim[0] - now[0]) / 8 * 0.16 / room_ * 1.5, 0, (0.055, 0.15)[level - 1]))
            high = float(np.clip(high * np.clip(aim[1] / max(now[1], 1e-6), 0.4, 2.5), 0.005, 0.10 if level == 1 else 0.30))
        print(f"    {('far', 'speck')[level - 1]}: {len(got)} limbs {tall}, {len(picked)} strokes {len(dark.v)}, {wider * 100:.1f} cm wider, snow {high * 100:.1f} cm; dark {now[0] / aim[0]:.2f}, white {now[1] / max(aim[1], 1e-6):.2f} of what is near")
        dark.put(h, "bark_maple", s.stands)
        white.put(h, "snow", s.stands)
    foot(k, near, far)
    if s.scale != 1:
        k.p, k.r = k.p * s.scale, k.r * s.scale
        for h in (near, far, speck):
            h.verts = [v * s.scale for v in h.verts]
            h.uv = [v * s.scale for v in h.uv]
    print(f"    {len(k.p)} nodes, {len(chains)} limbs, {count} of {len(many)} twigs, trunk {k.r[k.trunks[0][6]]:.3f}; near {near.triangles} far {far.triangles} speck {speck.triangles}")
    return k


def details(k: Skeleton, near: Heap, far: Heap, dark: Slivers, white: Slivers, drawn: list) -> None:
    """Stubs of limbs that came off, tufts of young shoots, and the splinters of a trunk that broke."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 51)
    kind = s.kind
    thick = [i for i in range(k.old) if k.p[i][2] > max(1.4, s.low * 0.5) and k.r[i] > 0.03 and k.parent[i] >= 0]
    # A birch sheds its dead twigs low down and leaves no pegs; what is left higher up is thin, dark, broken, and points up as it grew.
    birch = kind == "birch"
    high_ = [i for i in thick if k.p[i][2] > 3.0] if birch else thick
    for _ in range((max(1, s.stubs // 2) if birch else max(1, round(s.stubs * 0.7))) if high_ else 0):
        i = int(rng.choice(high_))
        d = unit(k.p[i] - k.p[k.parent[i]])
        o = unit(np.cross(d, rng.normal(size=3)))
        go = unit(o + d * rng.uniform(0.7, 1.5))
        r = min(0.011, float(k.r[i]) * 0.2) if birch else float(k.r[i]) * rng.uniform(0.13, 0.3)
        long = r * rng.uniform(6, 16) + 0.05
        p = np.array([k.p[i], k.p[i] + go * (k.r[i] + long * 0.4), k.p[i] + unit(go + UP * 0.25 + rng.normal(0, 0.18, 3)) * (k.r[i] + long)])
        w = np.array([r * 1.35, r * 1.0, r * 0.7])
        limb(near, p, w, RIDGED if kind != "dead" else "wood_raw", colour("maple" if kind != "dead" else kind, w) * (0.55 if birch else 0.8), 6)
        e = unit(p[2] - p[1])
        # Broken, not sawn: pale splinters.
        for j in range(5):
            a = j * 1.257 + rng.uniform(0, 0.6)
            x = unit(np.cross(e, UP + 0.01))
            q = p[2] + (np.cos(a) * x + np.sin(a) * np.cross(e, x)) * r * 0.6
            dark.add(np.array([q - e * 0.01, q + e * r * rng.uniform(0.6, 2.6)]), np.array([r * 1.1, 0]), np.array([0.13, 0.105, 0.075]), o)
        if s.snow and abs(go[2]) < 0.7:
            thread(white, p[1:], w[1:], 0.03, rng, 0.0)
        if r > 0.03:
            limb(far, p[[0, 2]], w[[0, 2]], RIDGED if kind != "dead" else "wood_raw", colour("maple" if kind != "dead" else kind, w[[0, 2]]), 3)
    tufts = max(0, round(s.shoots / 7))
    top = [i for i in thick if k.p[i][2] < s.low + 0.55 * (s.height - s.low)]
    for _ in range(tufts if top else 0):
        i = int(rng.choice(top))
        for _ in range(rng.integers(4, 10)):
            o = unit(rng.normal(size=3) * [1, 1, 0.4])
            at, long = k.p[i] + o * k.r[i] * 0.9 + rng.normal(0, 0.03, 3), rng.uniform(0.3, 1.15)
            a = at + unit(o * 0.8 + UP * 0.6) * long * 0.2
            b = a + unit(o * 0.18 + UP + rng.normal(0, 0.09, 3)) * long * 0.45
            c = b + unit(o * 0.05 + UP + rng.normal(0, 0.09, 3)) * long * 0.35
            dark.add(np.array([at, a, b, c]), np.array([0.010, 0.009, 0.006, 0]), np.array(YOUNG[kind]) * 1.15, o)
    if s.broken:
        i = k.trunks[0][-1]
        top_, r = k.p[i], float(k.r[i])
        for h, n in ((near, 13), (far, 5)):
            for j in range(n):
                a = j / n * 6.28 + rng.uniform(0, 0.4)
                o = np.array([np.cos(a), np.sin(a), 0])
                tall = r * rng.uniform(0.8, 5.0) * (1.5 if np.cos(a - 1) > 0.3 else 0.6)
                q, x = top_ + o * r * 0.8, np.cross(o, UP)
                w = r * 7.4 / n
                v = np.array([q - UP * 0.1 - x * w / 2, q - UP * 0.1 + x * w / 2, q + UP * tall * 0.6 + x * w * 0.2, q + UP * tall + x * w * 0.05, q + UP * tall * 0.5 - x * w * 0.3])
                h.put(v, np.array([(0, 1, 2), (0, 2, 4), (4, 2, 3)]), "wood_raw", 0.8 * rng.uniform(0.6, 1.0), None, np.repeat(o[None], 5, 0))
        if s.snow:
            dome(near, top_ - UP * r * 0.2, UP, r * 0.9, r * 0.8, rng, 9, 3)


def skin(k: Skeleton, near: Heap, drawn: list) -> None:
    """What makes a birch a birch: dark dashes across the white, black brackets where a branch leaves, and strips of it curling off."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 61)
    black, base = np.array([0.05, 0.043, 0.04]), sum(s.ground[:2]) * 0.95
    flat = Slivers(rng)
    v, f, _, mat = near.whole()
    bark = BVHTree.FromPolygons(v.tolist(), f[mat == list(PALETTE).index("plaster")].tolist())
    peel: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for c, p, r in drawn:
        if r.max() < 0.028:
            continue
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        root = k.parent[c[0]] < 0
        m = marks(k, c, 1.0) if root else None
        d = unit(np.gradient(p, axis=0))

        def on(at: float, a: float, up: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
            """A spot on the bark: how far along, which way round."""
            i = np.clip(np.interp(at, long, np.arange(len(p))), 0, len(p) - 1)  # noqa: B023
            q = np.array([np.interp(at, long, p[:, j]) for j in range(3)])  # noqa: B023
            w, e = float(np.interp(at, long, r)), d[int(i)]  # noqa: B023
            x = unit(np.array([1.0, 0, 0]) - e * e[0])
            o = np.cos(a) * x + np.sin(a) * np.cross(e, x)
            # Where the bark really is there, as it was drawn.
            far = 2.4 * w + 0.03
            hit = bark.ray_cast(Vector(q + o * far), Vector(-o), far)[3]
            return q + o * ((w if hit is None else far - hit) + 0.0022 + up), o

        def patch(at: float, a: float, wide: float, tall: float, sag: float, much: np.ndarray) -> None:
            """A dark mark of the shape of a lens, or with its ends hanging, of an eyebrow."""
            w = float(np.interp(at, long, r))  # noqa: B023
            n = 2 if wide < 0.035 else 4
            half = min(1.9, wide / 2 / w)
            t = np.linspace(-1, 1, n + 1)
            up_ = [on(at + tall / 2 * (1 - q * q) - sag * q * q, a + q * half) for q in t]
            lo_ = [on(at - tall / 2 * (1 - q * q) - sag * q * q, a + q * half) for q in t]
            for j in range(n):
                for tri_ in ((lo_[j], lo_[j + 1], up_[j + 1]), (lo_[j], up_[j + 1], up_[j])):
                    if np.linalg.norm(np.cross(tri_[1][0] - tri_[0][0], tri_[2][0] - tri_[0][0])) > 1e-7:
                        flat.one(*(q[0] for q in tri_), tri_[0][1], much)

        at, reach = (base + 0.5 if root else 0.25), min(long[-1], 4.6 if root else 1.4)
        while at < reach:
            patch(at, rng.uniform(0, 6.28), float(rng.uniform(0.016, 0.042) + (rng.uniform() < 0.3) * rng.uniform(0.03, 0.08)), float(rng.uniform(0.004, 0.010)), 0.0, black * rng.uniform(1, 5.0))
            at += rng.exponential(0.010) * 0.085 / max(0.05, float(np.interp(at, long, r)))
        if root:
            for b, z, w in m.ribs:
                if z < 6.5:
                    x = float(np.interp(z, p[:, 2], long))
                    patch(x - 0.02, b, 0.05 + 3.2 * w, 0.025 + 1.4 * w, 0.03 + 1.6 * w, black)
            for _ in range(9):
                patch(base + 0.45 + rng.exponential(0.5), rng.uniform(0, 6.28), rng.uniform(0.04, 0.09), rng.uniform(0.03, 0.10), 0.0, black)
            # Shavings, thin and close: what lifts by a hand's breadth reads as a peg.
            for _ in range(6):
                at, a, tall, turn = base + rng.uniform(0.5, 2.9), rng.uniform(0, 6.28), rng.uniform(0.008, 0.022), rng.choice([-1, 1])
                w = float(np.interp(at, long, r))
                long_ = rng.uniform(0.035, 0.085)
                pts = []
                for t in np.linspace(0, 1, 6):
                    # Off the trunk, and round upon itself.
                    q, o = on(at, a + turn * long_ * min(t, 0.45) / w, 0.0)
                    x = np.cross(UP, o) * turn
                    loose = max(0.0, t - 0.25) / 0.75
                    ring = long_ * 0.09
                    q = q + o * ring * (1 - np.cos(loose * 3.6)) + x * ring * np.sin(loose * 3.6) * 0.9
                    pts.append(np.stack([q, q + UP * tall * (1 - 0.5 * t) + o * 0.004]))
                peel.append((np.array(pts).reshape(-1, 3), quads(6, 2), np.repeat(np.array([[0.46, 0.41, 0.34], [0.34, 0.24, 0.16], [0.20, 0.12, 0.08]])[[0, 0, 0, 1, 1, 2]], 2, 0)))
    flat.put(near, "bark_maple")
    for v, f, c in peel:
        near.put(v, f, "plaster", np.array([tint("plaster", q) for q in c]))


def foot(k: Skeleton, near: Heap, far: Heap) -> None:
    """Snow drifted up round the root, wedged into the forks, and driven into the bark on one side of the trunk."""
    s, rng = k.s, np.random.default_rng(k.s.seed + 9)
    if not s.snow:
        return
    for i in (i for i in range(len(k.p)) if k.r[i] > 0.028 and k.p[i][2] > 1.2):
        for j in sorted(k.kids[i], key=lambda j: -k.r[j])[1:]:
            # More of it stays where a limb leaves what bears it.
            q = j
            for _ in range(1 + int(k.r[i] / 0.08)):
                q = max(k.kids[q], key=lambda m: k.r[m]) if k.kids[q] else q
            go = k.p[q] - k.p[i]
            if k.r[j] < 0.014 or np.linalg.norm(go[:2]) < 0.3 * np.linalg.norm(go) or go[2] < -0.1:
                continue
            along, own = unit(go), float(k.r[j])
            size = min(0.13, own * 0.95 + 0.012) * rng.uniform(0.85, 1.15)
            at = k.p[i] + along * (k.r[i] * 1.25 + size * 0.7) + UP * own * 0.95
            if s.stands:
                t = np.linspace(-1, 1, 7)
                full = np.sqrt(np.maximum(0, 1 - np.abs(t) ** 2.4))
                load(near, at + along * (t * size * 1.3)[:, None] - UP * own * 0.25, size * 0.8 * full, size * 0.8 * full, 5, int(rng.integers(1 << 30)), False, 0.6, 0.3, closed=True)
            else:
                dome(near, at, UP + unit(go * [1, 1, 0]) * 0.2 + rng.normal(0, 0.1, 3), size, size * 0.75, rng, 7, 2 if own > 0.025 else 1)
            if own > 0.05:
                dome(far, at, UP, size * 1.2, size, rng, 5, 1)
    if s.scale != 1:
        return
    q, w = k.drawn
    old = s.trunk > 0.15
    if s.trunk > 0.03 and s.kind != "birch":
        streaks(near, q, w, s.seed * 1.7, min(2.4, s.low * 0.95), rng, 15 if old else 9, 17 if old else 10, sum(s.ground[:2]) * 0.95)
    for n, (q, w) in enumerate(k.feet):
        g = float(np.interp(sum(s.ground[:2]) + 0.9, q[:, 2], w))
        bank([(near, 28 if old else 16, 6 if old else 5), (far, 10 if old else 7, 3)], q, w, s.seed * 1.7 + n, rng, 0.07 + 0.32 * g, 0.24 + 0.75 * g, s.ground)


def mini(k: Skeleton, near: Heap, far: Heap, a: Asset) -> None:
    """Warm white minis wound round the trunk and out along the limbs, by someone patient who then ran out of string."""
    rng = np.random.default_rng(k.s.seed + 4)
    count, wire = 0, np.array([0.03, 0.07, 0.035])
    for n, c in enumerate(k.chains()[:9]):
        p, r = k.p[c], k.r[c]
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        end = long[-1] * (0.95 if n == 0 else rng.uniform(0.65, 0.9))
        s, turn, path, since = max(0.05, float(np.interp(0.04, p[:, 2], long)) if n == 0 else 0.02), rng.uniform(0, 6), [], 0.0
        while s < end:
            i = min(int(np.searchsorted(long, s)), len(c) - 1)
            q, w = np.array([np.interp(s, long, p[:, j]) for j in range(3)]), float(np.interp(s, long, r)) + 0.005
            d = unit(p[i] - p[max(i - 1, 0)])
            u = unit(np.cross(d, (0.3, 1.0, 0.1)))
            out = np.cos(turn) * u + np.sin(turn) * np.cross(d, u)
            at = q + out * w
            step = 0.0 if not path else float(np.linalg.norm(at - path[-1]))
            path.append(at)
            since += step
            if since > 0.062:
                since = 0.0
                a.bulb("mini", "white", at, unit(out + d * rng.normal(0, 0.5) + rng.normal(0, 0.35, 3)), count // 50, dead=rng.uniform() < 0.03 or 162 < count < 175, clear=True)
                count += 1
            turn += 1.35
            s += (0.045 if n == 0 else 0.075) / 6.28 * 1.35 * rng.uniform(0.7, 1.3)
        if len(path) > 2:
            tube(near, np.array(path), np.full(len(path), 0.0022), "plastic", 3, wire)


SHAPES: dict[str, Shape] = {
    # A street tree that had all the light it wanted: a short trunk, six limbs, a round crown.
    "maple_1": Shape(11, 12.6, 5.7, 0.29, 2.9, 0.42, 0.55, [(2.5, 20, 48, 4.2), (2.8, 145, 52, 4.4), (3.0, 262, 44, 4.2), (3.7, 80, 58, 3.8), (4.4, 205, 56, 3.4), (5.2, 320, 58, 3.0)], 0.62, shoots=28, light=1500),
    # Taller than wide: two leaders that never settled which of them is the tree.
    "maple_2": Shape(22, 13.8, 4.9, 0.31, 3.6, 0.45, 0.6, [(4.3, 200, 44, 3.4), (4.9, 330, 46, 3.4), (5.8, 90, 52, 3.0), (6.8, 215, 55, 2.6)], 0.74, (0.4, -0.3), stems=[(65, 2.6, 13.0, 0.8)], part=3.1, crook=0.18, light=1450, shoots=14),
    # Broad and low, topped once, long ago: heavy crooked limbs and tufts of shoots.
    "maple_3": Shape(33, 11.2, 6.1, 0.33, 2.2, 0.48, 0.5, [(2.1, 170, 40, 5.0), (2.3, 350, 34, 4.6), (2.5, 262, 26, 4.4), (3.0, 80, 36, 4.4), (3.6, 215, 55, 3.4), (3.8, 20, 60, 3.0)], 0.42, (-0.3, 0.3), crook=0.34, sag=0.35, light=1500, shoots=70, stubs=7, burls=3),
    # Narrow, steep, still young.
    "maple_4": Shape(44, 14.0, 4.1, 0.22, 3.8, 0.38, 0.62, [(3.6, 120, 50, 3.0), (4.4, 30, 56, 3.0), (4.9, 240, 54, 3.2), (5.9, 140, 58, 2.6), (7.1, 320, 60, 2.4), (8.0, 60, 62, 2.0)], 0.86, (0.3, 0.5), crook=0.15, light=1200, burls=0),
    # Woodland trees. They grew up toward what light there was: a long bare pole, dead stubs along it, and a small high crown.
    "maple_tall": Shape(45, 17.0, 3.3, 0.20, 9.2, 0.55, 0.6, [(8.6, 40, 52, 2.4), (9.6, 170, 56, 2.6), (10.8, 290, 56, 2.4), (12.0, 95, 60, 2.0)], 0.84, (0.7, -0.4), 0.4, wander=0.035, crook=0.2, light=900, stubs=11, burls=1, budget=(27000, 2300, 240)),
    # Leaned after a gap that has closed since, and then straight up again.
    "maple_lean": Shape(56, 14.5, 3.6, 0.19, 7.0, 0.5, 0.55, [(6.2, 10, 40, 3.0), (7.2, 330, 60, 2.8), (8.4, 60, 62, 2.6), (9.6, 200, 58, 2.0)], 0.8, (3.1, 1.0), 1.0, wander=0.03, crook=0.26, light=950, stubs=9, shoots=28, budget=(27000, 2300, 240)),
    # Cut or bitten off when it was young, and grown again as two.
    "maple_twin": Shape(67, 15.5, 3.7, 0.19, 7.4, 0.52, 0.6, [(6.8, 200, 50, 2.6), (8.0, 280, 58, 2.6), (9.4, 170, 60, 2.2)], 0.82, (-1.0, 0.2), 0.3, wander=0.04, light=1050, stubs=9, stems=[(12, 2.2, 14.6, 0.85)], budget=(29000, 2400, 240)),
    # The old one that was here before the houses. An oak: limbs as thick as trees, that go out level and turn at every elbow.
    "oak_1": Shape(78, 13.2, 7.4, 0.46, 2.8, 0.42, 0.42, [(2.5, 15, 16, 7.0), (2.9, 140, 24, 6.6), (3.2, 258, 14, 6.8), (3.9, 75, 34, 5.6), (4.4, 200, 40, 5.4), (5.0, 320, 46, 4.6), (5.8, 120, 60, 3.6)], 0.5, (0.3, 0.2), crook=0.48, sag=0.55,
                   rise=0.24, light=1250, reach=0.54, stubs=9, burls=3, shoots=21, twig=0.36, pairs=False, curl=0.3, knots=0.34, kind="oak", wander=0.03, budget=(35500, 3000, 250)),
    # Birches: white, thin, their young wood hanging like hair.
    "birch_1": Shape(55, 9.6, 1.9, 0.085, 2.6, 0.4, 0.7, [], 0.95, (0.8, 0.2), wander=0.06, crook=0.12, rise=-0.02, light=640, reach=0.34, tip=0.0032, twig=0.6, pairs=False, curl=-0.55, knots=0.14, dense=1.3, kind="birch", stubs=3, burls=0, snow=0.8, budget=(12500, 1450, 170)),
    "birch_2": Shape(66, 9.0, 2.6, 0.08, 2.4, 0.45, 0.65, [], 0.93, (-0.4, 0.2), wander=0.05, crook=0.12, rise=-0.02, light=620, reach=0.36, tip=0.0032, twig=0.6, pairs=False, curl=-0.55, knots=0.14, dense=1.2, kind="birch", stubs=4, burls=0, snow=0.8,
                     stems=[(20, 1.9, 8.4, 0.9), (150, 1.5, 7.4, 0.75), (265, 1.8, 7.0, 0.7)], budget=(22000, 1650, 220)),
    # What is left of a big one: broken off in some storm, silver where the bark has gone, holes where the limbs were.
    "snag_1": Shape(77, 7.6, 1.8, 0.21, 2.0, 0.5, 0.5, [(2.6, 40, 8, 1.3), (3.7, 190, 24, 0.7), (4.4, 290, 4, 1.7), (5.2, 110, 30, 0.8), (6.1, 230, 18, 1.0)], 1.0, (0.5, -0.3), wander=0.04, crook=0.5, sag=0.5, light=0, tip=0.012, stubs=7, burls=2, twig=0.4,
                    kind="dead", broken=True, budget=(5600, 420, 90)),
    # Died standing among the others, of shade: a pole with its branches still on.
    "snag_2": Shape(88, 6.6, 1.2, 0.055, 1.3, 0.35, 0.8, [], 0.97, (0.5, 0.35), wander=0.06, rise=0.02, light=190, reach=0.34, tip=0.0045, stubs=9, burls=0, twig=0.3, dense=0.5, curl=0.05, knots=0.3, kind="dead", budget=(5600, 850, 120)),
    "sapling_lit": Shape(99, 7.8, 2.9, 0.115, 3.0, 0.45, 0.6, [(2.9, 10, 46, 2.6), (3.2, 130, 50, 2.4), (3.6, 250, 48, 2.5), (4.2, 70, 56, 2.2), (4.8, 190, 58, 2.0)], 0.78, light=420, reach=0.52, tip=0.007, twig=0.7, stubs=0, burls=0, snow=0.85, scale=0.385, stands=True,
                         budget=(14900, 1200, 170)),
}
for name, shape in SHAPES.items():
    shape.ground = snow_at(name)
