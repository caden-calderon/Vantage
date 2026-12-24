"""Spruces under heavy snow. Every bough is a hand: a stem that droops, fingers to both sides that hang from it, a dark ragged sheet of needles under them with sprays
hanging from its edge, and on top a thick cushion of snow that follows the fingers. From below it is black and green, from above white.

The thinner levels are made of the same boughs, laid with fewer corners through the same finger tips, so the outline stays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from heap import ORDER, PALETTE, UP, Asset, Heap, mound, quads, ribbon, tube, unit
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GREEN = np.array([0.40, 0.43, 0.42])


@dataclass
class Shape:
    seed: int
    height: float
    spread: float
    """Length of the longest boughs, metres from the trunk."""
    trunk: float
    first: float
    """Where the lowest boughs leave the trunk."""
    every: float = 0.64
    """Metres between whorls low down."""
    ring: int = 5
    """Boughs in a whorl."""
    snow: float = 1.0
    ragged: float = 0.18
    """How uneven the lengths are, and how many boughs are missing."""
    taper: float = 0.85
    """1 is a straight cone, below that fuller."""
    hang: float = 1.0
    lean: float = 0.0
    clear: float = 0.12
    """No tip hangs lower than this."""
    full: float = 0.95
    """How far out toward the finger tips the snow reaches; the rest is green."""
    great: bool = False


@dataclass
class Bough:
    base: np.ndarray
    way: float
    long: float
    rise: float
    sag: float
    wide: float
    load: float
    age: float
    """0 at the top of the tree, 1 at the bottom."""
    seed: int
    bend: float

    def stem(self, s: np.ndarray) -> np.ndarray:
        """Out along the bough, s 0 to 1: rising or falling as it leaves the trunk, sagging under snow, lifting a little again at its tip."""
        out = np.array([np.cos(self.way), np.sin(self.way), 0])
        side = np.array([-out[1], out[0], 0])
        s = np.asarray(s, float)[..., None]
        return self.base + self.long * (out * (s - 0.10 * self.sag * s**2) + UP * (self.rise * s - self.sag * s**1.8 + 0.16 * self.age * s**5) + side * self.bend * s**2)


def boughs(s: Shape) -> list[Bough]:
    rng = np.random.default_rng(s.seed)
    out, z, turn = [], s.first, 0.0
    while z < s.height * (0.945 if s.great else 0.965):
        t = (z - s.first) / (s.height - s.first)
        reach = s.spread * ((1 - t) ** s.taper * 0.95 + 0.05) * (0.80 + 0.20 * min(1, t / 0.10))
        n = max(3, round(s.ring * (1 - 0.42 * t)))
        turn += rng.uniform(0.3, 0.9)
        for k in range(n):
            if rng.uniform() < s.ragged * 0.55:
                continue
            long = max(0.16, reach * (1 + s.ragged * rng.normal(0, 0.75)))
            way = turn + (k + rng.uniform(-0.28, 0.28)) / n * 2 * np.pi
            at = z + rng.uniform(-0.5, 0.5) * s.every * (1 - 0.6 * t)
            age = float(np.clip(1 - t, 0, 1))
            rise = 0.70 * (1 - age) ** 2.6 + 0.12 - 0.12 * age + rng.normal(0, 0.07)
            sag = (0.42 + 0.32 * age) * s.hang * rng.uniform(0.75, 1.25) * (0.35 + 0.65 * min(1, long / 1.2))
            low = at + long * (rise - sag)
            if low < s.clear:
                rise += (s.clear + rng.uniform(0, 0.35) - low) / long
            out.append(Bough(np.array([s.lean * at / s.height, 0, at]), way, long, rise, sag, (0.30 + 0.12 * rng.uniform()) * (1.25 if long < 1 else min(1.0, (2.6 / long) ** 0.7)), s.snow * rng.uniform(0.72, 1.2),
                             age, int(rng.integers(1 << 30)), rng.normal(0, 0.10)))
        z += s.every * (1 - 0.60 * t) * rng.uniform(0.85, 1.15)
    return out


def fingers(b: Bough, n: int, per: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of a bough: where each leaves the stem, how much farther along its end is, how far it reaches to each side. A gap, then the corners of a blunt finger (1 from
    a distance, 2, or 3 for a rounder one), in turn, and last the tip of the bough."""
    rng = np.random.default_rng(b.seed)
    rows = per * n + 1
    root = np.r_[np.linspace(0.08, 0.93, rows - 1) + rng.uniform(-0.01, 0.01, rows - 1), 1.0]
    full = np.sin(np.pi * np.clip(root, 0, 1) ** 0.85) ** 0.7
    one = np.arange(rows) % per
    much = np.repeat(rng.uniform(0.74, 1.22, (n + 1, 2)), per, axis=0)[:rows]
    reach = np.array([0.54, 1.0] if per == 2 else [0.54, 0.84, 1.0] if per == 3 else [0.52, 0.80, 1.04, 0.84])[one][:, None] * np.where(one[:, None] == 0, 1, much) * rng.uniform(0.92, 1.08, (rows, 2)) * full[:, None] * b.wide * b.long
    ahead = np.array([0.06, 0.15] if per == 2 else [0.06, 0.15, 0.13] if per == 3 else [0.06, 0.13, 0.15, 0.10])[one][:, None] * rng.uniform(0.8, 1.25, (rows, 2)) * (1.05 - root * 0.6)[:, None]
    reach[0] *= 0.6
    reach[-1] = 0.05 * b.wide * b.long
    ahead[-1] = 0.03
    return root, ahead, reach


def across(b: Bough, root: np.ndarray, ahead: np.ndarray, reach: np.ndarray, q: np.ndarray, draw: np.ndarray | None = None) -> np.ndarray:
    """Points of the bough's sheet: rows by q, which goes from -1 (one side's finger tips) through the stem to 1. Fingers hang the more the farther out. draw: how far each is drawn in."""
    side = np.array([-np.sin(b.way), np.cos(b.way), 0])
    p = np.empty((len(root), len(q), 3))
    for k, x in enumerate(q):
        i = int(x > 0)
        a = abs(x) * (np.ones(len(root)) if draw is None else draw[:, i])
        stem = b.stem(np.minimum(root + ahead[:, i] * a, 1.06))
        drop = (0.40 + 0.42 * b.age) * reach[:, i] * a**1.8 / (1 + 0.35 * reach[:, i])
        p[:, k] = stem + side * (np.sign(x) * reach[:, i] * a)[:, None] - UP * drop[:, None]
    return p


def lay(b: Bough, h: Heap, n: int, fine: int, sprays: float, rng: np.random.Generator, per: int = 3, reach_: float = 0.95) -> None:
    """One bough as it is near by. fine 0: small ones high up; 1: ordinary; 2: the great spruce's."""
    root, ahead, reach = fingers(b, n, per)
    rows = len(root)
    # Here and there a finger has shed some of its snow and shows green.
    draw = np.repeat(np.clip(rng.normal(reach_, 0.15, (n + 1, 2)), 0.45, 1.05), per, axis=0)[:rows]
    draw = 0.5 * draw + 0.25 * np.vstack([draw[:1], draw[:-1]]) + 0.25 * np.vstack([draw[1:], draw[-1:]])
    # Needles: the sheet under the snow, never past it, since its edge is straight. What one sees of the green are the sprigs along that edge.
    pick = np.unique(np.r_[np.arange(0, rows, per), np.arange(2, rows, per), rows - 1])
    q = {0: np.array([-0.93, 0, 0.93]), 1: np.array([-0.90, 0, 0.90]), 2: np.array([-0.90, -0.5, 0, 0.5, 0.90])}[fine]
    p = across(b, root, ahead, reach, q, draw)
    p -= UP * (0.03 + 0.012 * np.abs(q))[None, :, None]
    green = GREEN * rng.uniform(0.85, 1.12)
    uv = np.stack([np.broadcast_to(q * 0.4 * b.long, (rows, len(q))), np.broadcast_to((root * b.long)[:, None], (rows, len(q)))], -1)
    h.put(p[pick].reshape(-1, 3), quads(len(pick), len(q)), "needles", np.tile((0.6 + 0.4 * np.abs(q))[:, None] * green, (len(pick), 1)), uv[pick].reshape(-1, 2))
    side, out = np.array([-np.sin(b.way), np.cos(b.way), 0]), np.array([np.cos(b.way), np.sin(b.way), 0])
    v, t = [], []
    count = int(sprays / 3 * (0.3 + 0.7 * min(1.4, b.long / 2.0)))
    for k in range(count):
        # Sprigs of three, evenly along both edges, thickest at the finger ends; one in six hangs from under the middle.
        j = 1.0 + (rows - 2.001) * (k // 2 + rng.uniform()) / (count // 2 + 1)
        if round(j) % per == 0 and rng.uniform() < 0.4:
            j = min(j + 1.0, rows - 1.001)
        i, f, a = k % 2, j % 1, 1.0 if k % 6 else rng.uniform(0.15, 0.8)
        j = int(j)
        edge = p[j, -1 if i else 0] * (1 - f) + p[j + 1, -1 if i else 0] * f
        mid = p[j, len(q) // 2] * (1 - f) + p[j + 1, len(q) // 2] * f
        at = mid + (edge - mid) * (0.94 * a)
        flat = unit((edge - mid) * [1, 1, 0] + out * 1e-3)
        go = unit(flat * rng.uniform(0.5, 1.0) * a + out * rng.uniform(0.0, 0.7) - UP * rng.uniform(0.15, 1.1))
        long = rng.uniform(0.19, 0.33) * (0.65 + 0.5 * b.age) * min(1, 0.6 + b.long * 0.3)
        # Where the snow has gone they show from farther in.
        long += 0.45 * a * max(0.0, 0.95 - float(draw[j, i])) * float(reach[j, i])
        over = unit(np.cross(go, UP) + rng.normal(0, 0.35, 3))
        for turn, share in ((0.0, 1.0), (0.62, 0.74), (-0.62, 0.74)):
            d = unit(go + over * turn + rng.normal(0, 0.08, 3))
            w = unit(np.cross(d, rng.normal(size=3))) * rng.uniform(0.013, 0.021) * (1 if fine else 1.4)
            v += [at - w, at + w, at + d * long * share * rng.uniform(0.85, 1.15)]
            t += [green * 0.7, green * 0.7, green * 1.15]
    if v:
        # Lit as part of the bough and not each by itself.
        v_ = np.array(v)
        c = b.stem(np.array([0.5]))[0]
        h.put(v_, np.arange(len(v)).reshape(-1, 3), "needles", np.array(t), None, unit(unit(v_ - c) + out * 0.5 - UP * 0.35))
    if b.long > 0.7:
        s = np.array([0, 0.3, 0.72]) if fine < 2 else np.array([0, 0.2, 0.45, 0.8])
        tube(h, b.stem(s) - UP * 0.05, (0.012 + 0.012 * b.long) * np.linspace(1, 0.25, len(s)), "bark_spruce", 3 if fine < 2 else 5, 0.35)
    if b.load <= 0.05:
        return
    # Snow.
    s_ = {0: [-0.94, -0.5, 0, 0.5, 0.94], 1: [-0.90, -0.98, -0.55, 0, 0.55, 0.98, 0.90], 2: [-0.88, -0.98, -0.8, -0.42, 0, 0.42, 0.8, 0.98, 0.88]}[fine]
    rise = {0: [-0.3, 0.9, 1, 0.9, -0.3], 1: [-0.3, 0.36, 0.92, 1, 0.92, 0.36, -0.3], 2: [-0.3, 0.30, 0.76, 0.97, 1, 0.97, 0.76, 0.30, -0.3]}[fine]
    p = across(b, root, ahead, reach, np.array(s_), draw)
    deep = b.load * (0.06 + 0.036 * min(b.long, 3.2)) * (0.5 + 0.5 * np.sin(np.pi * np.clip(root, 0.05, 0.96) ** 0.75))
    gap = (np.arange(rows) % per == 0)[:, None]
    lift = deep[:, None] * np.array(rise) * (1 + rng.uniform(-0.34, 0.34, (rows, len(s_)))) * (1 - 0.40 * gap * np.abs(np.array(s_)))
    p += lift[..., None] * unit(np.cross(unit(b.stem(np.array([0.6]))[0] - b.stem(np.array([0.3]))[0]), side) + UP * 0.8)
    # Shut at both ends.
    p[0] -= UP * deep[0] * 1.2
    p[-1] = p[-1] * 0.5 + p[-1].mean(0) * 0.5
    p[-1] -= UP * deep[-1] * 0.5
    h.put(p.reshape(-1, 3), quads(rows, len(s_))[:, ::-1], "snow", 0.5)


def plain(b: Bough, h: Heap, n: int, full: float) -> None:
    """A bough of the great spruce from 14 m on: fingers of one corner each, a jagged dark sheet that stands for its sprays, a ridge of snow."""
    root, ahead, reach = fingers(b, n, 2)
    rows, deep = len(root), b.load * (0.06 + 0.036 * min(b.long, 3.2)) * (0.5 + 0.5 * np.sin(np.pi * np.clip(fingers(b, n, 2)[0], 0.05, 0.96) ** 0.75))
    p = across(b, root, ahead, reach, np.array([-0.97, 0, 0.97])) - UP * np.array([0.10, 0.04, 0.10])[None, :, None]
    h.put(p.reshape(-1, 3), quads(rows, 3), "needles", GREEN)
    p = across(b, root, ahead, reach, np.array([-full, -0.5, 0.5, full])) + UP * (deep[:, None] * np.array([0.1, 1, 1, 0.1]))[..., None]
    p[0] -= UP * deep[0]
    p[-1] = p[-1] * 0.4 + p[-1].mean(0) * 0.6 - UP * deep[-1] * 0.5
    h.put(p.reshape(-1, 3), quads(rows, 4)[:, ::-1], "snow")


def fan(b: Bough, h: Heap, full: int, fat: float = 1.0) -> None:
    """One bough from a distance: a dark star through its finger tips and a ridge of snow, 17 to 23 triangles; or as good as nothing, a bent leaf of each, 4."""
    n = 3
    root, ahead, reach = fingers(b, n)
    p = across(b, root, ahead, reach * fat, np.array([-1.10, -0.9, 0, 0.9, 1.10]))
    deep = b.load * (0.06 + 0.036 * min(b.long, 3.2))
    low = UP * (0.08 + 0.07 * b.age) * min(1.0, b.long)
    stem = lambda x: b.stem(np.array([x]))[0]
    mid = stem(0.55)
    if not full:
        a, c = p[4, 0] * 0.5 + p[5, 0] * 0.5, p[4, 4] * 0.5 + p[5, 4] * 0.5
        for v, mat in (([stem(0.0), a - low * 1.5, stem(1.06) - low, c - low * 1.5], "needles"), ([stem(0.1) + UP * deep, (a - mid) * 0.86 + mid, stem(0.98), (c - mid) * 0.86 + mid], "snow")):
            v = np.array(v) + (UP * deep * 0.5 if mat == "snow" else 0)
            h.put(v, np.array([(0, 1, 2), (0, 2, 3)] if mat == "snow" else [(0, 2, 1), (0, 3, 2)]), mat, GREEN if mat == "needles" else 0.5)
        return
    left, right = [], []
    for j in (2, 5, 8):
        left += [p[j, 0] - low * 1.4, p[min(j + 1, 9), 0] * 0.42 + mid * 0.58] if j < 8 else [p[j, 0] - low * 1.2]
        right += [p[j, 4] - low * 1.4, p[min(j + 1, 9), 4] * 0.42 + mid * 0.58] if j < 8 else [p[j, 4] - low * 1.2]
    ring = [b.base, *left, stem(1.06) - low, *right[::-1]]
    v = np.array([mid + UP * deep * 0.05, *ring])
    h.put(v, np.array([(0, 1 + (i + 1) % len(ring), 1 + i) for i in range(len(ring))]), "needles", GREEN)
    if full > 1:
        gaps = [p[j, k] * 0.72 + mid * 0.28 + UP * deep * 0.3 for j, k in ((3, 1), (6, 1), (6, 3), (3, 3))]
        ring = [stem(0.08), p[2, 1], gaps[0], p[5, 1], gaps[1], p[8, 1], stem(1.0), p[8, 3], gaps[2], p[5, 3], gaps[3], p[2, 3]]
    else:
        ring = [stem(0.08), p[2, 1], p[5, 1], stem(1.0), p[5, 3], p[2, 3]]
    k = len(ring)
    h.put(np.array([*ring, mid + UP * deep * 1.1]) + UP * 0.02, np.array([(k, i, (i + 1) % k) for i in range(k)]), "snow")


def core(s: Shape, h: Heap, sides: int, tiers: int, many: list[Bough]) -> None:
    """The dark inside, so no sky shows through the middle: ragged skirts, a third as wide as the tree."""
    rng = np.random.default_rng(s.seed + 3)
    lo, hi = s.first + 0.35, s.height * (0.93 if tiers > 3 else 0.985)
    for k in range(tiers):
        a, b = lo + (hi - lo) * k / tiers, lo + (hi - lo) * min(1.0, (k + 1.5) / tiers)
        wide = lambda z: s.spread * (1 - (z - s.first) / (s.height - s.first)) ** s.taper
        t = np.arange(sides) / sides * 2 * np.pi + rng.uniform(0, 6)
        low = np.stack([np.cos(t), np.sin(t), np.zeros(sides)], -1) * (wide(a) * rng.uniform(0.15, 0.38, sides) * (1 if tiers > 3 else 0.7))[:, None] + UP * (a - rng.uniform(0, 0.4, sides))[:, None]
        x = np.array([s.lean * a / s.height, 0, 0])
        v = np.vstack([low + x, [[s.lean * b / s.height, 0, b]]])
        h.put(v, np.array([(i, (i + 1) % sides, sides) for i in range(sides)]), "needles", GREEN * 0.45)
        if tiers > 6:
            # Its own dead twigs, so that its rim is not a line.
            for i in range(sides * 2):
                f = rng.uniform()
                q = v[i % sides] * (1 - f) + v[(i + 1) % sides] * f
                out = unit((q - x) * [1, 1, 0])
                ribbon(h, np.array([q - out * 0.08 + UP * 0.12, q + out * rng.uniform(0.15, 0.5) - UP * rng.uniform(0.05, 0.35)]), np.array([0.06, 0]), rng.normal(size=3), "needles", GREEN * 0.5)


def build(s: Shape, near: Heap, far: Heap, speck: Heap | None) -> list[Bough]:
    many = boughs(s)
    rng = np.random.default_rng(s.seed + 1)
    axis = lambda z: np.stack([s.lean * np.asarray(z) / s.height, 0 * np.asarray(z), z], -1)
    girth = lambda z: s.trunk * (1 - 0.94 * np.clip(np.asarray(z) / s.height, 0, 1)) * (1 + 0.75 * np.exp(-np.maximum(z, 0) / (s.trunk * 1.3)))
    big = s.great
    for h, z, sides in ((near, np.r_[-0.4, 0, 0.12, 0.3, 0.6, 1.1, s.first + 0.6, s.height * 0.5, s.height * 0.8, s.height * 0.99], 18 if big else 10),
                        (far, np.r_[-0.4, 0.05, 0.5, s.first + 1, s.height * 0.99], 9 if big else 5), (speck, np.r_[-0.4, s.first + 1.2], 3)):
        if h is None:
            continue
        lobes = 0.45 * np.exp(-np.maximum(z, 0) / (s.trunk * 1.1)) if h is not speck else None
        tube(h, axis(z), girth(z), "bark_spruce", sides, 0.40, lobes)
    core(s, near, 9, 11, many)
    core(s, far, 6, 4, many)
    for b in many:
        # What hangs at the height of the eyes is worth the most.
        low = b.base[2] < (3.4 if not big else 4.6)
        fine = 2 if big and low else int(low or big)
        n = int(np.clip(round((0.9 + 1.25 * b.long) * (1.1 if big else 1.2 if low else 0.85)), 1, 7 if big else 5 if low else 3))
        lay(b, near, n, fine, (190 if low else 60) if big else 160 if low else 34, rng, 4 if low and big else 3, s.full)
        if big:
            plain(b, far, int(np.clip(round(0.9 + 1.25 * b.long), 1, 6)), s.full)
        else:
            fan(b, far, int(b.long > 0.95) + int(b.long > 1.5))
    if speck is not None:
        core(s, speck, 5, 3, many)
        # The boughs that make the outline, one for each stretch of it, each standing for its neighbours.
        left, kept = sorted(many, key=lambda b: -b.long * (1 + 2 * b.base[2] / s.height)), []
        for b in left:
            near_ = [c for c in kept if abs((b.way - c.way + np.pi) % (2 * np.pi) - np.pi) < (0.6 if b.age > 0.3 else 0.9) and abs(b.base[2] - c.base[2]) < 0.05 * s.height * (0.25 + b.age)]
            if not near_:
                kept.append(b)
        for b in kept[:46]:
            fan(b, speck, 0, 1.0 + 0.3 * b.age)
    for h in (near, far, speck):
        if h is None:
            continue
        top = axis(np.array([s.height * 0.94, s.height * 1.0]))
        ribbon(h, top, np.array([0.12, 0.0]), np.array([1.0, 0.4, 0]), "needles", GREEN)
        ribbon(h, top, np.array([0.12, 0.0]), np.array([-0.4, 1.0, 0]), "needles", GREEN)
    mound(near, float(girth(0.0)), 16, s.seed)
    mound(far, float(girth(0.0)), 7, s.seed)
    for h in (near, far, speck):
        if h is not None:
            print("   ", {m: sum(len(q) for q, c in zip(h.t, h.mat) if list(PALETTE)[c[0]] == m) for m in ("snow", "needles", "bark_spruce")}, "of", h.triangles, "boughs", len(many))
    return many


def wind(s: Shape, a: Asset, many: list[Bough], count: int = 700) -> None:
    """The bulbs of the great spruce: strings of 25 joined end to end and wound round from a ladder truck, close together where one could reach from the ground and wider and wider
    apart above. Where a bough stands out they lie on it, between boughs they hang across, and some have since been snowed under."""
    rng = np.random.default_rng(s.seed + 40)
    v, f, _, m = a.near.whole()
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist())
    snow = list(PALETTE).index("snow")

    def edge(turn: float, z: float) -> float:
        """How far out the tree reaches there."""
        out = Vector((np.cos(turn), np.sin(turn), 0))
        most = 0.05
        for dz in (-0.16, 0.0, 0.16):
            hit = tree.ray_cast(out * 9 + Vector((s.lean * z / s.height, 0, z + dz)), -out, 9)[3]
            if hit is not None:
                most = max(most, 9 - hit)
        return most

    # The way of the string, finely.
    step, turn, z, line = 0.025, rng.uniform(0, 6.28), 1.75, []
    top = s.height - 0.75
    while z < top:
        t = (z - 1.7) / (top - 1.7)
        dip = 0.24 * np.sin(turn * 1.7 + 1) + 0.16 * np.sin(turn * 2.9 + 2) + 0.08 * np.sin(turn * 5.3)
        y = float(np.clip(z + dip * (1 - 0.6 * t), 1.5, top))
        # It is laid on the boughs that stand out, not strung past them.
        near_ = [(edge(turn, y + d) - 0.55 * abs(d), y + d) for d in (-0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45) if 1.4 < y + d < top]
        y = max(near_)[1]
        line.append((turn, y, 0.0))
        z += (0.62 + 0.95 * t) * step / 6.28
        turn += step
    q = np.array(line)
    soft = np.hanning(13) / np.hanning(13).sum()
    q[:, 1] = np.convolve(np.pad(q[:, 1], 6, mode="edge"), soft, mode="valid")
    q[:, 2] = [edge(*w) for w in q[:, :2]]
    # Pulled taut: over a gap it stays near the line from bough to bough, a little slack.
    r = q[:, 2]
    n = 20
    pad = np.pad(r, n, mode="edge")
    crest = np.array([pad[i : i + 2 * n + 1].max() for i in range(len(r))])
    crest = np.convolve(np.pad(crest, n, mode="edge"), np.hanning(2 * n + 1) / np.hanning(2 * n + 1).sum(), mode="valid")
    lie_ = np.minimum(np.maximum(r, crest * 0.86 - 0.05), np.maximum(r, r + 1.1))
    air = lie_ - r
    path = np.stack([np.cos(q[:, 0]) * (lie_ + 0.02) + s.lean * q[:, 1] / s.height, np.sin(q[:, 0]) * (lie_ + 0.02), q[:, 1] - np.minimum(air, 0.4) * 0.3], -1)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.linspace(0.1, run[-1] - 0.1, count) + rng.uniform(-0.06, 0.06, count)
    spots = np.stack([np.interp(at, run, path[:, k]) for k in range(3)], -1)
    turns, colours = np.interp(at, run, q[:, 0]), list(ORDER)
    print(f"    {count} bulbs on {run[-1]:.0f} m of string, one every {run[-1] / count * 100:.0f} cm, {100 * np.mean(air > 0.1):.0f}% of it in the air")
    ends = []
    for i in range(count):
        p, out = spots[i], np.array([np.cos(turns[i]), np.sin(turns[i]), 0])
        colour = colours[i % 5] if rng.uniform() > 0.125 else str(rng.choice(["red", "red", "amber", "white", "white", "pink", "green", "orange"]))
        way, under = unit(out * rng.uniform(0.0, 0.8) - UP + rng.normal(0, 0.35, 3)), 0.0
        if rng.uniform() < 0.17:
            # Farther in, on top of the bough, with the snow of the evening over it.
            for back in (0.2, 0.35, 0.5):
                x = p - out * back + UP * 0.8
                hit, normal, face, _ = tree.ray_cast(Vector(x), Vector((0, 0, -1)), 1.3)
                if hit is not None and m[face] == snow and abs(normal[2]) > 0.55:
                    deep = rng.uniform(0.02, 0.075)
                    p, under, way = np.array(hit) - UP * (deep + 0.01), float(np.clip(deep / 0.085, 0.15, 1)), unit(out + rng.normal(0, 0.3, 3))
                    break
        ends.append(p)
        a.bulb("c9", colour, p, way, i // 25, dead=rng.uniform() < 0.035, blink=int(rng.uniform() < 0.05), buried=under)
    wire = np.array(ends)
    for k in range(0, count - 1, 25):
        w = wire[k : k + 26]
        mid = (w[:-1] + w[1:]) / 2 - UP * 0.025
        both = np.empty((len(w) * 2 - 1, 3))
        both[0::2], both[1::2] = w, mid
        tube(a.near, both, np.full(len(both), 0.0035), "plastic", 3, np.array([0.02, 0.06, 0.03]))


def star(s: Shape, a: Asset, far: Heap) -> None:
    """Five points of tin and yellowed plastic with lamps in it, on a pole tied to the leader."""
    x = s.lean
    at = np.array([x, 0, s.height + 0.28])
    t = np.arange(10) / 10 * 2 * np.pi + np.pi / 2
    r = np.where(np.arange(10) % 2 == 0, 0.44, 0.185)
    rim = np.stack([np.cos(t) * r, np.zeros(10), np.sin(t) * r], -1) + at
    v = np.vstack([rim, [at - [0, 0.11, 0], at + [0, 0.11, 0]]])
    f = np.array([(i, (i + 1) % 10, 10) for i in range(10)] + [((i + 1) % 10, i, 11) for i in range(10)])
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    f = np.where((np.sum(c * (v[f].mean(1) - at), axis=1) < 0)[:, None], f[:, ::-1], f)
    # Brighter at the middle, where the lamps are.
    tint = np.vstack([np.tile([1.0, 0.44, 0.10], (10, 1)), np.tile([1.0, 0.62, 0.24], (2, 1))])
    for h in (a.near, far):
        h.put(v, f, "lit", tint)
        tube(h, np.array([[x * 0.93, 0.05, s.height - 1.0], [x, 0.0, s.height + 0.12]]), np.array([0.02, 0.02]), "metal", 4, 0.3)
    for y in (-0.2, 0.2):
        a.lamp("figure", (x, y, float(at[2])), 0.45, (1.0, 0.44, 0.11), 0.2)


SHAPES: dict[str, Shape] = {
    "spruce_1": Shape(101, 10.2, 2.45, 0.16, 0.55, every=0.66, ragged=0.13),
    "spruce_2": Shape(102, 12.0, 2.75, 0.21, 2.1, every=0.62, hang=1.25, taper=0.75),
    "spruce_3": Shape(103, 11.0, 2.5, 0.17, 1.3, ragged=0.42, every=0.66, hang=1.1, lean=0.35),
    "spruce_4": Shape(104, 9.4, 1.55, 0.12, 0.6, every=0.44, ring=4, hang=1.3, taper=0.7),
    "great_spruce": Shape(105, 14.7, 5.0, 0.52, 2.9, every=0.80, ring=10, ragged=0.16, taper=0.80, hang=0.80, snow=1.15, great=True, lean=0.12, clear=1.5, full=0.84),
}
