"""Spruces under heavy snow. Every bough is a feather: a stem that droops, twigs to both sides that hang from it, each a comb of dark needles, and on some twigs and parts of the
stem a soft roll of snow. Between the rolls it is green, between the twigs black. No sheet of anything is large enough to be seen as one.

The thinner levels are made of the same boughs, laid with fewer corners through the same twig tips, so the outline stays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from heap import (
    ORDER,
    PALETTE,
    UP,
    Asset,
    Heap,
    blown,
    dome,
    pillow,
    quads,
    ribbon,
    tube,
    unit,
)
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GREEN = np.array([0.44, 0.51, 0.44])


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
            out.append(Bough(np.array([s.lean * at / s.height, 0, at]), way, long, rise, sag, (0.30 + 0.12 * rng.uniform()) * (1.25 if long < 1 else min(1.0, (2.6 / long) ** 0.7)), s.snow * float(rng.choice([rng.uniform(0.05, 0.25), rng.uniform(0.45, 0.85), rng.uniform(0.9, 1.2)], p=[0.2, 0.42, 0.38])),
                             age, int(rng.integers(1 << 30)), rng.normal(0, 0.10)))
        z += s.every * (1 - 0.60 * t) * rng.uniform(0.85, 1.15)
    return out


@dataclass
class Twig:
    root: float
    """Where on the stem, 0 to 1."""
    side: int
    ahead: float
    reach: float
    hang: float
    snow: float
    """0 none, 1 heavy."""

    def line(self, b: Bough, a: np.ndarray) -> np.ndarray:
        """Points along it, a 0 to 1: out to the side and forward, drooping the more the farther out."""
        a = np.asarray(a, float)
        side = np.array([-np.sin(b.way), np.cos(b.way), 0]) * self.side
        return b.stem(self.root + self.ahead * a) + side * (self.reach * a)[:, None] - UP * (self.hang * self.reach * a**1.8)[:, None]


def feather(b: Bough) -> list[Twig]:
    """The twigs of a bough, from the trunk out, to one side and the other in turn, and last the end of the bough itself."""
    rng = np.random.default_rng(b.seed)
    n = int(np.clip(round(1.5 + 2.5 * b.long), 2, 13))
    out = []
    for i in range(n * 2):
        s = 0.10 + 0.80 * (i + rng.uniform(-0.3, 0.3)) / (n * 2 - 1)
        full = np.sin(np.pi * np.clip(s, 0.02, 1) ** 0.85) ** 0.7
        reach = float(full * b.wide * b.long * rng.uniform(0.72, 1.28))
        out.append(Twig(float(s), 1 if i % 2 else -1, reach * rng.uniform(0.55, 1.0) / b.long, reach, (0.34 + 0.42 * b.age) * rng.uniform(0.7, 1.4) / (1 + 0.35 * reach),
                        float(np.clip(b.load * rng.uniform(0.3, 1.35), 0, 1.25)) if rng.uniform() < 0.12 + 0.62 * b.load else 0.0))
    out.append(Twig(0.80, 1, 0.24, 0.02, 0.5, b.load))
    return out


def comb(p: np.ndarray, side: np.ndarray, teeth: float, rng: np.random.Generator, green: np.ndarray) -> tuple[list, list, list]:
    """A twig of needles: along the points, a tooth to each side for every stretch, leaning forward and hanging, and one at its tip."""
    v, t, n = [], [], []
    k = len(p) - 1
    for i in range(k):
        a, c = p[i], p[i + 1]
        go = c - a
        fat = teeth * (1.15 - 0.55 * i / max(k, 1))
        for s in (1, -1):
            tip = a + go * rng.uniform(1.0, 1.7) + side * s * fat * rng.uniform(0.7, 1.25) - UP * fat * rng.uniform(0.1, 0.85)
            e = a + go * 0.62
            v += [a, e, tip] if s < 0 else [e, a, tip]
            shade = rng.uniform(0.8, 1.2)
            t += [green * 0.50 * shade, green * 0.50 * shade, green * 1.2 * shade]
            m = unit(side * s * 0.7 + UP * 0.6)
            n += [m, m, unit(side * s + UP * 0.25)]
    d = unit(p[-1] - p[-2])
    v += [p[-1] - side * teeth * 0.2, p[-1] + side * teeth * 0.2, p[-1] + d * teeth * 1.2 - UP * teeth * 0.3]
    t += [green * 0.6, green * 0.6, green * 1.25]
    n += [unit(UP + d * 0.3)] * 3
    return v, t, n


def lay(b: Bough, h: Heap, fine: int, dense: float = 1.0) -> None:
    """One bough. fine 0: from 14 m on (the great spruce); 1: small ones high up; 2: what hangs near the eyes. dense: how many teeth a twig's comb has."""
    rng = np.random.default_rng(b.seed + 1)
    twigs = feather(b)
    green = GREEN * rng.uniform(0.85, 1.15)
    side, out = np.array([-np.sin(b.way), np.cos(b.way), 0]), np.array([np.cos(b.way), np.sin(b.way), 0])
    # The dark in the middle of it, where twig lies on twig.
    s = np.linspace(0.02, 0.88, 5 if fine else 3)
    half = np.sin(np.pi * np.clip(s, 0.05, 1) ** 0.85) ** 0.7 * b.wide * b.long * 0.42 * (1 + 0.45 * np.where(np.arange(len(s)) % 2, 1, -1))
    mid = b.stem(s) - UP * 0.045
    v = np.stack([mid - side * half[:, None] - UP * (half * 0.45)[:, None], mid, mid + side * half[:, None] - UP * (half * 0.45)[:, None]], 1)
    h.put(v.reshape(-1, 3), quads(len(s), 3), "needles", green * 0.34)
    vs, ts, ns = [], [], []
    teeth = (0.085 + 0.04 * b.age) * min(1.0, 0.65 + 0.3 * b.long)
    for w in twigs:
        size = float(np.hypot(w.reach, w.ahead * b.long))
        k = int(np.clip(round(size * dense / 0.08), 2, 12)) if fine == 2 else int(np.clip(round(size * dense / 0.20), 1, 7)) if fine else 1
        p = w.line(b, np.linspace(0.0, 1.0, k + 1))
        d = unit(p[-1] - p[0])
        across = unit(np.cross(d, UP) + 1e-6)
        got = comb(p, across, teeth * (1 if fine == 2 else 1.25 if fine else 1.7), rng, green)
        for a, c in zip((vs, ts, ns), got):
            a += c
        if fine == 2 and rng.uniform() < 0.5:
            # Some hang straight down from under it.
            f = rng.uniform(0.25, 0.9)
            q = w.line(b, np.array([f]))[0] - UP * 0.02
            go = unit(out * rng.uniform(-0.1, 0.5) + across * rng.uniform(-0.4, 0.4) - UP)
            got = comb(np.array([q, q + go * 0.07, q + (go * 0.15 - UP * 0.01)]), unit(np.cross(go, rng.normal(size=3))), teeth * 0.75, rng, green * 0.8)
            for a, c in zip((vs, ts, ns), got):
                a += c
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if b.long > 0.7:
        s = np.array([0, 0.3, 0.72])
        tube(h, b.stem(s) - UP * 0.03, (0.010 + 0.011 * b.long) * np.linspace(1, 0.25, 3), "bark_spruce", 3, 0.35)
    # Snow: rolls along the twigs that kept theirs, then a few along the stem, with gaps.
    lift = UP * 0.012
    for w in twigs[:-1]:
        size = float(np.hypot(w.reach, w.ahead * b.long))
        if w.snow <= 0 or size < 0.16 or fine == 0 and (w.snow < 0.12 or size < 0.3):
            continue
        a, c = rng.uniform(-0.05, 0.18), rng.uniform(0.55, 0.95)
        parts = [(a, c)]
        if fine == 2 and size > 0.6 and rng.uniform() < 0.45:
            m = rng.uniform(0.4, 0.6)
            parts = [(a, m - 0.04), (m + 0.08, c)]
        for a, c in parts:
            long = size * (c - a)
            k = int(np.clip(round(2.2 + long / 0.13), 5, 7)) if fine == 2 else 4 if fine and long > 0.3 else 3
            q = np.linspace(max(a, 0.0), c, 6)
            fat = (0.036 + 0.050 * min(1.0, long / 0.45)) * (0.55 + 0.6 * w.snow) * (0.75 + 0.35 * b.age) * rng.uniform(0.8, 1.25)
            if fine == 2 and long < 0.2:
                dome(h, w.line(b, np.array([(a + c) / 2]))[0], UP + w.side * side * 0.25 + out * 0.2, fat * 1.25, fat * 1.1, rng, 8, 2)
                continue
            pillow(h, w.line(b, q) + lift, fat * (1 + rng.uniform(-0.25, 0.25, k)), fat * 0.95 * (1 + rng.uniform(-0.2, 0.2, k)), 4 if fine == 2 else 3, rng)
    # Tufts, a hand or a fist of snow caught in the needles.
    for _ in range(int((9 if fine == 2 else 4 if fine else 0) * min(1.0, 0.25 + b.load) * min(1.0, b.long / 1.8))):
        w = twigs[rng.integers(len(twigs))]
        q = w.line(b, np.array([rng.uniform(0.3, 1.0)]))[0] + side * rng.normal(0, 0.04) + out * rng.normal(0, 0.04)
        size = rng.uniform(0.022, 0.055)
        dome(h, q, UP + rng.normal(0, 0.25, 3), size, size * 0.8, rng, 6, 1)
    s = rng.uniform(0.03, 0.25)
    while s < 0.9:
        long = rng.uniform(0.22, 0.55) * (0.5 + 0.6 * b.load) / max(1.0, b.long * 0.75)
        if b.long < 0.7:
            long = 0.7
        e = min(s + long, 1.04)
        if rng.uniform() < 0.35 + 0.75 * b.load and e - s > 0.06:
            size = (e - s) * b.long
            k = int(np.clip(round(2.5 + size / 0.14), 5, 8)) if fine == 2 else 4 if fine else 3
            fat = min(0.13, 0.045 + 0.045 * b.long) * (0.55 + 0.55 * min(b.load, 1.2)) * (1.25 - 0.6 * s) * rng.uniform(0.85, 1.2)
            pillow(h, b.stem(np.linspace(s, e, 8)) + lift, fat * (1 + rng.uniform(-0.25, 0.25, k)), fat * 0.9 * (1 + rng.uniform(-0.2, 0.2, k)), 5 if fine == 2 else 4 if fine else 3, rng)
        s = e + rng.uniform(0.04, 0.16)


def fan(b: Bough, h: Heap, full: int, fat: float = 1.0) -> None:
    """One bough from a distance: a dark spike for every other twig, soft slivers of snow on those that have it. full 0: beyond 40 m, seven triangles."""
    twigs = feather(b)
    side = np.array([-np.sin(b.way), np.cos(b.way), 0])
    if full:
        pick = twigs[:-1] if b.long > 1.4 or len(twigs) < 6 else twigs[:-1:2]
        if b.long <= 1.4:
            pick = [w if i % 2 == (w.side > 0) else Twig(w.root, -w.side, w.ahead, w.reach, w.hang, w.snow) for i, w in enumerate(pick)]
    else:
        long = max(twigs[:-1], key=lambda w: w.reach)
        pick = [Twig(0.42, k, long.ahead, long.reach * fat, long.hang * 1.2, b.load) for k in (1, -1)]
    pick = [*pick, twigs[-1]]
    vs, ts, ns, sv, sn = [], [], [], [], []
    base = (0.11 if full else 0.24) * (1.0 if b.long > 1 else 1.4)
    for i, w in enumerate(pick):
        last = i == len(pick) - 1
        root = 0.02 if last else w.root
        tip = b.stem(np.array([1.09]))[0] - UP * 0.05 if last else w.line(b, np.array([1.14]))[0] - UP * 0.05
        lo, hi = b.stem(np.array([max(0.0, root - base)]))[0], b.stem(np.array([min(1.0, root + base)]))[0]
        if last:
            wide = side * 0.16 * b.wide * b.long * fat
            lo, hi = b.stem(np.array([0.0]))[0] - wide, b.stem(np.array([0.25]))[0] + wide
        vs += [lo - UP * 0.05, hi - UP * 0.05, tip]
        ts += [GREEN * 0.6, GREEN * 0.6, GREEN * 1.05]
        ns += [unit(UP * 0.6 + side * w.side * 0.5)] * 3
        if w.snow > (0.45 if full else 0.0) and not last and (full or i == b.seed % 2):
            # A leaf of snow, bent over the twig, round to the light.
            q = w.line(b, np.array([0.02, 0.5, 0.92]))
            d = unit(q[2] - q[0])
            a = unit(np.cross(d, UP) + 1e-6)
            thick = (0.05 + 0.05 * min(1.0, w.reach / 0.5)) * (0.6 + 0.5 * w.snow) * (1.0 if full else 1.7)
            sv += [q[0] + UP * 0.03, q[1] + a * thick, q[2] + UP * 0.02, q[1] - a * thick + UP * thick * 0.9]
            sn += [UP, unit(a + UP * 0.35), unit(UP + d * 0.5), unit(UP - a * 0.35)]
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if sv:
        k = np.arange(len(sv) // 4)[:, None] * 4
        h.put(np.array(sv), np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]), "snow", 0.5, None, np.array(sn))
    if b.load > 0.3:
        rng = np.random.default_rng(b.seed + 2)
        if not full:
            q = b.stem(np.array([0.05, 0.55, 1.0])) + UP * 0.05
            v = np.array([q[0], q[1] - side * 0.13, q[2], q[1] + side * 0.13])
            h.put(v, np.array([(0, 1, 2), (0, 2, 3)]), "snow", 0.5, None, unit(np.array([UP, UP - side * 0.7, UP, UP + side * 0.7])))
            return
        k = 3
        s = np.linspace(0.06, 0.96, 5)
        fat_ = min(0.13, 0.045 + 0.045 * b.long) * (0.6 + 0.5 * min(b.load, 1.2)) * (1.0 if full else 1.4)
        pillow(h, b.stem(s) + UP * 0.015, np.full(k, fat_) * rng.uniform(0.6, 1.2, k), np.full(k, fat_ * 0.95), 3, rng)


def core(s: Shape, h: Heap, sides: int, tiers: int, many: list[Bough]) -> None:
    """The dark inside, so no sky shows through the middle: ragged skirts, a third as wide as the tree."""
    rng = np.random.default_rng(s.seed + 3)
    lo, hi = s.first + 0.35, s.height * (0.93 if tiers > 3 else 0.985)
    for k in range(tiers):
        a, b = lo + (hi - lo) * k / tiers, lo + (hi - lo) * min(1.0, (k + 1.5) / tiers)
        wide = lambda z: s.spread * (1 - (z - s.first) / (s.height - s.first)) ** s.taper
        t = np.arange(sides) / sides * 2 * np.pi + rng.uniform(0, 6)
        low = np.stack([np.cos(t), np.sin(t), np.zeros(sides)], -1) * (wide(a) * rng.uniform(0.15, 0.38, sides) * (1 if tiers > 6 else 0.6))[:, None] + UP * (a - rng.uniform(0, 0.4, sides))[:, None]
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
        lay(b, near, 2 if b.base[2] < (2.8 if not big else 8.0) else 1, 1.35 if big else 1.0)
        if big:
            lay(b, far, 0)
        else:
            fan(b, far, int(b.long > 0.55) + int(b.long > 1.3))
    if speck is not None:
        core(s, speck, 5, 3, many)
        # The boughs that make the outline, one for each stretch of it, each standing for its neighbours.
        left, kept = sorted(many, key=lambda b: -b.long * (1 + 2 * b.base[2] / s.height)), []
        for b in left:
            near_ = [c for c in kept if abs((b.way - c.way + np.pi) % (2 * np.pi) - np.pi) < (0.6 if b.age > 0.3 else 0.9) and abs(b.base[2] - c.base[2]) < 0.05 * s.height * (0.25 + b.age)]
            if not near_:
                kept.append(b)
        for b in kept[:38]:
            fan(b, speck, 0, 1.0 + 0.3 * b.age)
    for h in (near, far, speck):
        if h is None:
            continue
        top = axis(np.array([s.height * 0.94, s.height * 1.0]))
        ribbon(h, top, np.array([0.12, 0.0]), np.array([1.0, 0.4, 0]), "needles", GREEN)
        ribbon(h, top, np.array([0.12, 0.0]), np.array([-0.4, 1.0, 0]), "needles", GREEN)
    z = np.linspace(-0.05, min(s.first + 1.5, 4.0), 14)
    blown(near, far, axis(z), girth(z), s.seed * 1.7, np.random.default_rng(s.seed + 11), 0.55 if big else 0.4, 5 if big else 3)
    for h in (near, far, speck):
        if h is not None:
            print("   ", {m: sum(len(q) for q, c in zip(h.t, h.mat) if list(PALETTE)[c[0]] == m) for m in ("snow", "needles", "bark_spruce")}, "of", h.triangles, "boughs", len(many))
    return many


def wind(s: Shape, a: Asset, far: Heap, count: int = 700) -> None:
    """The bulbs of the great spruce: strings of 25 joined end to end and wound round from a ladder truck, close together where one could reach from the ground and wider and wider
    apart above. Where a bough stands out they lie on it, between boughs they hang across, and some have since been snowed under."""
    rng = np.random.default_rng(s.seed + 40)
    v, f, _, _ = a.near.whole()
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist())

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
    soft = np.hanning(33) / np.hanning(33).sum()
    q[:, 1] = np.convolve(np.pad(q[:, 1], 16, mode="edge"), soft, mode="valid")
    q[:, 2] = [edge(*w) for w in q[:, :2]]
    # Not from needle to needle: a string is stiffer than that.
    q[:, 2] = np.convolve(np.pad(q[:, 2], 8, mode="edge"), np.hanning(19)[1:-1] / np.hanning(19).sum(), mode="valid") - 0.04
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
            for back in (0.12, 0.25, 0.4, 0.6):
                x = p - out * back + UP * 0.6
                hit = tree.ray_cast(Vector(x), Vector((0, 0, -1)), 1.1)[0]
                if hit is not None:
                    deep = rng.uniform(0.02, 0.075)
                    p, under, way = np.array(hit) + UP * 0.01, float(np.clip(deep / 0.085, 0.15, 1)), unit(out + rng.normal(0, 0.3, 3))
                    for h, sides, rings in ((a.near, 8, 2), (far, 5, 1)):
                        dome(h, p - UP * 0.015, UP + out * 0.2, 0.075 + deep, 0.05 + deep, rng, sides, rings)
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
    "great_spruce": Shape(105, 14.7, 5.0, 0.52, 2.9, every=0.80, ring=10, ragged=0.16, taper=0.80, hang=0.80, snow=0.40, great=True, lean=0.12, clear=1.5),
}
