"""Spruces under heavy snow. Every bough is a feather: a stem that droops, twigs to both sides that hang from it, with sprays of needles cut out of a picture,
and on parts of the stem and some twigs an uneven loaf of snow. Between the loaves it is green, between the twigs dark.

The thinner levels are made of the same boughs, laid with fewer corners through the same twig tips, so the outline stays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from heap import (
    ORDER,
    PALETTE,
    UP,
    Asset,
    Heap,
    blown,
    drift,
    quads,
    ribbon,
    sleeve,
    tube,
    unit,
)
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GREEN = np.array([0.72, 0.78, 0.72])
"""What is drawn from 14 m on, as light as the mean of the pictured sprays."""
STRUNG = Path(__file__).with_name("great_bulbs.json")
DARK = np.array([0.19, 0.22, 0.19])
LEAF = np.array([0.74, 0.80, 0.72])
PICTURE = (  # The three sprays in the picture: tip, stem (u), lower and upper edge (v), and the height of the stem at its foot, half way and at the tip.
    (0.285, 0.715, 0.725, 0.945, (0.861, 0.846, 0.826)), (0.070, 0.900, 0.385, 0.695, (0.646, 0.545, 0.600)), (0.038, 0.935, 0.020, 0.362, (0.204, 0.200, 0.120)))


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
    great: bool = False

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
                             age, int(rng.integers(1 << 30)), rng.normal(0, 0.10), s.great))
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


def frond(p: np.ndarray, side: np.ndarray, broad: float, rng: np.random.Generator, green: np.ndarray) -> tuple[list, list, list]:
    """A twig with its sprays from a distance: a blunt leaf of three triangles from p[0] to p[1], its edges hanging. broad: half its width."""
    go = p[1] - p[0]
    one, two = rng.uniform(0.75, 1.25, 2) * broad
    sag = UP * broad * 0.45
    v = [p[0], p[0] + go * rng.uniform(0.4, 0.6) + side * one - sag, p[1] + side * broad * rng.uniform(0.2, 0.5) - go * 0.02, p[1] - side * broad * rng.uniform(0.3, 0.6) - go * rng.uniform(0.02, 0.16) - sag * 0.4,
         p[0] + go * rng.uniform(0.35, 0.65) - side * two - sag]
    n = [UP, unit(side * 0.7 + UP * 0.6), unit(UP + side * 0.4 + go), unit(UP - side * 0.4 + go), unit(UP * 0.6 - side * 0.7)]
    t = [green * k * rng.uniform(0.9, 1.1) for k in (0.55, 0.9, 1.15, 1.15, 0.9)]
    pick = (0, 1, 2, 0, 2, 3, 0, 3, 4)
    return [v[k] for k in pick], [t[k] for k in pick], [n[k] for k in pick]


class Sprays:
    """Cards with a pictured spray on each, bent once, gathered for one bough."""

    def __init__(self, rng: np.random.Generator, tint: np.ndarray, out: np.ndarray) -> None:
        self.rng, self.tint, self.out = rng, tint, out
        self.v: list[np.ndarray] = []
        self.uv: list[tuple[float, float]] = []
        self.c: list[np.ndarray] = []
        self.n: list[np.ndarray] = []

    def add(self, foot: np.ndarray, go: np.ndarray, long: float, face: np.ndarray, droop: float, shade: float = 1.0) -> None:
        """foot: where its stem is; go: the way it grows; face: roughly the way its flat side looks; droop: how much its outer half bows down."""
        rng = self.rng
        u0, u1, v0, v1, stem = PICTURE[int(rng.choice(3, p=[0.42, 0.2, 0.38]))]
        go = unit(go)
        across = unit(np.cross(go, face)) * (1 if rng.uniform() < 0.5 else -1)
        size = long / (u1 - u0)
        end = unit(go - UP * droop)
        axis = (foot, foot + go * long * 0.5, foot + go * long * 0.5 + end * long * 0.5)
        shade = shade * rng.uniform(0.82, 1.18)
        for k, (at, t) in enumerate(zip(axis, (0.0, 0.5, 1.0))):
            for v in (v0, v1):
                self.v.append(at + across * (v - stem[k]) * size)
                self.uv.append((u1 + (u0 - u1) * t, v))
                self.c.append(self.tint * shade * (0.55 + 0.55 * t))
                self.n.append(unit(UP * 0.75 + self.out * 0.35 + go * 0.35 + across * (0.35 if v == v1 else -0.35)))

    def put(self, h: Heap) -> None:
        if not self.v:
            return
        k = np.arange(len(self.v) // 6)[:, None] * 6
        f = np.concatenate([k + [0, 1, 3], k + [0, 3, 2], k + [2, 3, 5], k + [2, 5, 4]])
        h.put(np.array(self.v), f, "sprig", np.array(self.c), np.array(self.uv), np.array(self.n))


@dataclass
class Load:
    """Snow on a bough or a twig, finely: the line it lies on, how far it reaches to both sides, how deep it is. Near by and from a distance the same, so that the change does not show."""

    p: np.ndarray
    left: np.ndarray
    right: np.ndarray
    deep: np.ndarray
    main: bool

    @property
    def long(self) -> float:
        return float(np.linalg.norm(np.diff(self.p, axis=0), axis=1).sum())


def loads(b: Bough, twigs: list[Twig], fine: int) -> list[Load]:
    """One load along the bough, broken once or twice at most, and fingers of it out along the twigs, each beginning under the load itself: snow lies on something everywhere.
    It never reaches as far as the needles do."""
    rng = np.random.default_rng(b.seed + 2)
    great, out = b.great, []
    heavy = min(b.load, 1.15) if not great else float(np.clip(b.load / 0.4 * (0.42 + 0.76 * b.age), 0.2, 1.1))
    waves = lambda x, much, f: 1 + much * (np.sin(x * 9 + f[0]) + 0.6 * np.sin(x * 17 + f[1]) + 0.45 * np.sin(x * 29 + f[2]))
    if heavy > 0.42:
        ends = [(rng.uniform(0.05, 0.18), 1.0 - rng.uniform(0.0, 0.10))]
        for _ in range(int(rng.uniform() < 1.25 - heavy) + int(b.long > 2.5 and rng.uniform() < 0.5)):
            m, (lo, hi) = rng.uniform(0.25, 0.8), ends.pop()
            ends += [(lo, m), (m + rng.uniform(0.05, 0.12) / b.long, hi)]
    else:
        lo = rng.uniform(0.1, 0.55)
        ends = [(lo, lo + rng.uniform(0.18, 0.4))]
    kept = []
    for lo, hi in ends:
        if (hi - lo) * b.long < 0.14:
            continue
        s = np.linspace(lo, hi, max(9, int((hi - lo) * b.long / 0.04)))
        x, f = s * b.long, rng.uniform(0, 6.28, (4, 3))
        needles = np.sin(np.pi * np.clip(s, 0.03, 1) ** 0.85) ** 0.7 * b.wide * b.long
        half = np.minimum(0.025 + (0.56 if great else 0.43) * needles, 0.27 if great else 0.15) * (0.6 + 0.45 * heavy) * (1.0 if fine == 2 or great else 0.85)
        left, right = half * waves(x, 0.21, f[0]), half * waves(x, 0.21, f[1])
        deep = np.minimum((0.055 + 0.045 * heavy) * waves(x, 0.13, f[2]) * (1.0 if b.long > 1 else 0.75), half * 0.95 + 0.008)
        side = np.array([-np.sin(b.way), np.cos(b.way), 0])
        out.append(Load(b.stem(s) + side * (half * 0.18 * np.sin(x * 5 + f[3, 0]))[:, None], left, right, deep, True))
        kept.append((lo, hi))
    for w in twigs[:-1]:
        size = float(np.hypot(w.reach, w.ahead * b.long))
        lot = rng.uniform(0, 1, 5)
        if size < 0.18 or lot[0] > (0.14 + (0.62 if great else 0.44) * heavy) * (1.0 if fine == 2 or great else 0.75) or not any(lo - 0.01 < w.root < hi + 0.01 for lo, hi in kept):
            continue
        a = np.linspace(0, 0.28 + 0.55 * lot[1] ** 1.6, 12)
        p = w.line(b, a)
        # Where a twig hangs too steeply it has slid off.
        fall = -unit(np.gradient(p, axis=0))[:, 2]
        n = 12 if fall.max() < 0.78 else int(np.argmax(fall >= 0.78))
        if n < 5:
            continue
        x, f = a[:n] * size, lot[2:5] * 6.28
        # Broad where it leaves the load, so that both are one.
        half = (0.036 + 0.034 * lot[2]) * np.linspace(1.75, 0.8, 12)[:n] * (0.7 + 0.35 * heavy) * (1.35 if great else 1.0) * waves(x, 0.14, f)
        out.append(Load(p[:n], half, half * waves(x, 0.08, f[::-1]), np.minimum(0.036 + 0.026 * lot[3], half * 0.9), False))
    return out


def pack(h: Heap, w: Load, step: float, across: int, least: int = 3, sink: float = 0.0) -> None:
    """Draws a load with a row of corners every `step` metres."""
    rows = int(np.clip(round(w.long / step) + 2, least, 34))
    drift(h, w.p - UP * sink, w.left, w.right, w.deep, 0.9, rows, across)


def bear(b: Bough, h: Heap, fine: int, gap: float) -> None:
    """One bough within 14 m. fine 1: high up; 2: near the eyes. gap: metres between sprays along a twig."""
    rng = np.random.default_rng(b.seed + 1)
    twigs = feather(b)
    side, out = np.array([-np.sin(b.way), np.cos(b.way), 0]), np.array([np.cos(b.way), np.sin(b.way), 0])
    sp = Sprays(rng, LEAF * rng.uniform(0.85, 1.15), out)
    # Close under the stem, dark: the bed the snow lies on, and what one sees of it from below.
    for k in range(int(np.clip(round(b.long / (0.15 if fine == 2 else 0.2)), 2, 26))):
        f = (k + rng.uniform(0.0, 1.0)) * (0.15 if fine == 2 else 0.2) / b.long
        if f < 0.9:
            t = 1 if k % 2 else -1
            sp.add(b.stem(np.array([f]))[0] - UP * 0.035, out * rng.uniform(0.35, 0.8) + side * t * rng.uniform(0.5, 0.9) - UP * rng.uniform(0.1, 0.4), rng.uniform(0.28, 0.42), UP + side * t * 0.4, rng.uniform(0.2, 0.6), 0.6)
    for w in twigs:
        size = float(np.hypot(w.reach, w.ahead * b.long))
        last = w is twigs[-1]
        # Along the twig, to both sides of it.
        at = 0.05 if fine == 2 else 0.12
        while at < size - 0.12 and not last:
            f = at / size
            q, q1 = w.line(b, np.array([f, min(1.0, f + 0.1)]))
            d = unit(q1 - q)
            a = unit(np.cross(d, UP) + 1e-6)
            for k in (1, -1):
                sp.add(q, d * rng.uniform(0.6, 0.95) + a * k * rng.uniform(0.5, 0.85) - UP * rng.uniform(0.0, 0.35), rng.uniform(0.22, 0.34) * (0.8 + 0.25 * b.age), UP + a * k * rng.uniform(0.0, 0.5), rng.uniform(0.3, 0.9), 0.72 + 0.28 * f)
            if fine == 2 and rng.uniform() < 0.5:
                # Some hang down from under it: the fringe one sees against the light.
                sp.add(q, d * 0.35 + a * rng.uniform(-0.4, 0.4) - UP * rng.uniform(0.6, 1.0), rng.uniform(0.2, 0.32), a + d * rng.uniform(-0.5, 0.5), 0.5, 0.66)
            at += gap * rng.uniform(0.8, 1.25)
        long = float(np.clip(size * 0.85, 0.2, 0.42)) * rng.uniform(0.9, 1.15)
        f = max(0.0, 1 - 0.72 * long / max(size, 0.05))
        q, q1 = w.line(b, np.array([f, 1.0]))
        d = unit(q1 - q)
        a = unit(np.cross(d, UP) + 1e-6)
        sp.add(q, d, long, UP + a * rng.uniform(-0.4, 0.4), rng.uniform(0.25, 0.7))
        if fine == 2 or size > 0.35 or rng.uniform() < 0.35:
            sp.add(q, d - UP * 0.12, long * 0.88, a + UP * rng.uniform(-0.3, 0.3), rng.uniform(0.3, 0.8), 0.85)
    sp.put(h)
    if b.long > 0.7:
        s = np.array([0, 0.3, 0.72])
        tube(h, b.stem(s) - UP * 0.03, (0.010 + 0.011 * b.long) * np.linspace(1, 0.25, 3), "bark_spruce", 3, 0.35)
    top = b.base[2] > (6.5 if b.great else 3.6)
    for w in loads(b, twigs, fine):
        if w.main:
            pack(h, w, 0.10 if fine == 2 and not top else 0.17, (7 if b.great else 5) if fine == 2 and not top else 4, 5)
            if w.left.max() > 0.06:
                # The dark needles it lies on, for those who stand below.
                k = np.linspace(0, len(w.p) - 1, int(np.clip(round(w.long / 0.3) + 1, 3, 12))).astype(int)
                a = side * 0.72 * np.minimum(w.left, w.right)[k][:, None] * np.sin(np.linspace(0.35, np.pi - 0.35, len(k)))[:, None]
                q = w.p[k] - UP * 0.028
                h.put(np.stack([q - a, q + a], 1).reshape(-1, 3), quads(len(k), 2), "needles", LEAF * 0.6)
        else:
            pack(h, w, 0.10 if not top else 0.2, 4 if not top else 3, 5 if not top else 4)


def lay(b: Bough, h: Heap, fine: int) -> None:
    """One bough of the great spruce from 14 m on, solid: a dark spike or two for each twig, slivers of snow."""
    rng = np.random.default_rng(b.seed + 1)
    twigs = feather(b)
    green = GREEN * rng.uniform(0.85, 1.15)
    side = np.array([-np.sin(b.way), np.cos(b.way), 0])
    s = np.linspace(0.02, 0.88, 3)
    half = np.sin(np.pi * np.clip(s, 0.05, 1) ** 0.85) ** 0.7 * b.wide * b.long * 0.34
    mid = b.stem(s) - UP * 0.045
    v = np.stack([mid - side * half[:, None] - UP * (half * 0.45)[:, None], mid, mid + side * half[:, None] - UP * (half * 0.45)[:, None]], 1)
    h.put(v.reshape(-1, 3), quads(len(s), 3), "needles", DARK * 1.5)
    vs, ts, ns = [], [], []
    for w in twigs:
        p = w.line(b, np.array([0.0, 1.0]))
        d = unit(p[-1] - p[0])
        got = frond(p, unit(np.cross(d, UP) + 1e-6), (0.105 + 0.04 * b.age) * min(1.0, 0.65 + 0.3 * b.long), rng, green)
        for a, c in zip((vs, ts, ns), got):
            a += c
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if b.long > 0.7:
        tube(h, b.stem(np.array([0, 0.3, 0.72])) - UP * 0.03, (0.010 + 0.011 * b.long) * np.linspace(1, 0.25, 3), "bark_spruce", 3, 0.35)
    for w in loads(b, twigs, fine):
        if w.main or w.long > 0.34:
            pack(h, w, 0.44 if w.main else 0.4, 3, 3, -0.015)


def fan(b: Bough, h: Heap, full: int, fine: int) -> None:
    """One bough from 14 to 40 m, solid: for its twigs small blunt fronds of three triangles, as broad as the sprays of needles they stand for, and the largest of its loaves of snow."""
    twigs, rng = feather(b), np.random.default_rng(b.seed + 1)
    side, green = np.array([-np.sin(b.way), np.cos(b.way), 0]), GREEN * rng.uniform(0.85, 1.15)
    half = b.wide * b.long * 0.4
    mid = b.stem(np.array([0.0, 0.5, 0.9])) - UP * 0.05
    h.put(np.array([mid[0], mid[1] + side * half - UP * half * 0.5, mid[2], mid[1] - side * half - UP * half * 0.5]), np.array([(0, 1, 2), (0, 2, 3)]), "needles", green * 0.62, None, np.tile(UP, (4, 1)))
    broad = (0.14 + 0.05 * b.age) * min(1.0, 0.6 + 0.35 * b.long)
    vs, ts, ns = [], [], []
    for i, w in enumerate(twigs):
        last = i == len(twigs) - 1
        # Every other pair stands for its neighbours as well.
        if not last and i % 4 > 1 and len(twigs) > 5:
            continue
        p = b.stem(np.array([0.72, 1.0])) if last else w.line(b, np.array([0.05, 1.02]))
        d = unit(p[1] - p[0])
        got = frond(p - UP * 0.03, unit(np.cross(d, UP) + 1e-6), broad, rng, green)
        for a, c in zip((vs, ts, ns), got):
            a += c
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    many = loads(b, twigs, fine)
    fingers = sorted((w for w in many if not w.main), key=lambda w: -w.long * float(w.left.max()))
    for w in [*(w for w in many if w.main), *fingers[:full]]:
        pack(h, w, 0.42, 3, 3, -0.02)


def speck_(b: Bough, h: Heap, fat: float) -> None:
    """One bough beyond 40 m, seven triangles."""
    twigs = feather(b)
    side = np.array([-np.sin(b.way), np.cos(b.way), 0])
    long = max(twigs[:-1], key=lambda w: w.reach)
    vs, ts, ns = [], [], []
    for i, k in enumerate((1, -1, 0)):
        w = Twig(0.42, k, long.ahead, long.reach * fat, long.hang * 1.2, b.load)
        tip = w.line(b, np.array([1.04]))[0] - UP * 0.05 if k else b.stem(np.array([1.05]))[0] - UP * 0.05
        base = 0.24 if b.long > 1 else 0.34
        lo, hi = b.stem(np.array([max(0.0, 0.42 - base)]))[0], b.stem(np.array([0.42 + base]))[0]
        if not k:
            wide = side * 0.16 * b.wide * b.long * fat
            lo, hi = b.stem(np.array([0.0]))[0] - wide, b.stem(np.array([0.25]))[0] + wide
        vs += [lo - UP * 0.05, hi - UP * 0.05, tip]
        ts += [GREEN * 0.6, GREEN * 0.6, GREEN * 1.05]
        ns += [unit(UP * 0.6 + side * k * 0.5)] * 3
        if k and b.load > 0 and i == b.seed % 2:
            # A leaf of snow, bent over the twig, round to the light.
            q = w.line(b, np.array([0.02, 0.5, 0.92]))
            d = unit(q[2] - q[0])
            a = unit(np.cross(d, UP) + 1e-6)
            t = (0.05 + 0.05 * min(1.0, w.reach / 0.5)) * (0.6 + 0.5 * w.snow) * 1.7
            v = np.array([q[0] + UP * 0.03, q[1] + a * t, q[2] + UP * 0.02, q[1] - a * t + UP * t * 0.9])
            h.put(v, np.array([(0, 1, 2), (0, 2, 3)]), "snow", 0.5, None, unit(np.array([UP, a + UP * 0.35, UP + d * 0.5, UP - a * 0.35])))
    h.put(np.array(vs), np.arange(9).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if b.load > 0.3:
        q = b.stem(np.array([0.05, 0.55, 1.0])) + UP * 0.05
        v = np.array([q[0], q[1] - side * 0.13, q[2], q[1] + side * 0.13])
        h.put(v, np.array([(0, 1, 2), (0, 2, 3)]), "snow", 0.5, None, unit(np.array([UP, UP - side * 0.7, UP, UP + side * 0.7])))


def core(s: Shape, h: Heap, sides: int, tiers: int, many: list[Bough]) -> None:
    """The dark inside, so no sky shows through the middle: ragged skirts, a third as wide as the tree."""
    rng = np.random.default_rng(s.seed + 3)
    lo, hi = s.first + 0.35, s.height * (0.93 if tiers > 3 else 0.985)
    for k in range(tiers):
        a, b = lo + (hi - lo) * k / tiers, lo + (hi - lo) * min(1.0, (k + 1.5) / tiers)
        wide = lambda z: s.spread * (1 - (z - s.first) / (s.height - s.first)) ** s.taper
        t = np.arange(sides) / sides * 2 * np.pi + rng.uniform(0, 6)
        low = np.stack([np.cos(t), np.sin(t), np.zeros(sides)], -1) * (wide(a) * rng.uniform(0.15, 0.38, sides) * 0.6)[:, None] + UP * (a - rng.uniform(0, 0.4, sides))[:, None]
        x = np.array([s.lean * a / s.height, 0, 0])
        v = np.vstack([low + x, [[s.lean * b / s.height, 0, b]]])
        h.put(v, np.array([(i, (i + 1) % sides, sides) for i in range(sides)]), "needles", DARK)
        if tiers > 6:
            # Twigs of its own, darker for lying deep, so that one never sees what it is.
            sp = Sprays(rng, LEAF * 0.62, UP * 0.2)
            for i in range(sides * 4):
                f, g = rng.uniform(), rng.uniform(0.0, 0.75)
                q = (v[i % sides] * (1 - f) + v[(i + 1) % sides] * f) * (1 - g) + v[-1] * g
                out = unit((q - x) * [1, 1, 0])
                sp.add(q - out * 0.05, out * rng.uniform(0.6, 1.0) + np.cross(UP, out) * rng.uniform(-0.6, 0.6) - UP * rng.uniform(0.0, 0.8), rng.uniform(0.3, 0.44), UP + out * rng.uniform(-0.2, 0.9), 0.4)
            sp.put(h)


def build(s: Shape, near: Heap, far: Heap, speck: Heap | None) -> list[Bough]:
    many = boughs(s)
    axis = lambda z: np.stack([s.lean * np.asarray(z) / s.height, 0 * np.asarray(z), z], -1)
    girth = lambda z: s.trunk * (1 - 0.94 * np.clip(np.asarray(z) / s.height, 0, 1)) * (1 + 0.42 * np.exp(-np.maximum(z, 0) / (s.trunk * 1.3)))
    big = s.great
    for h, z, sides in ((near, np.r_[-0.4, 0, 0.12, 0.3, 0.6, 1.1, s.first + 0.6, s.height * 0.5, s.height * 0.8, s.height * 0.99], 18 if big else 10),
                        (far, np.r_[-0.4, 0.05, 0.5, s.first + 1, s.height * 0.99], 9 if big else 5), (speck, np.r_[-0.4, s.first + 1.2], 3)):
        if h is None:
            continue
        if h is near:
            top = min(s.first + 0.35, 3.0)
            y = np.r_[-0.4, np.linspace(0, top + 0.2, 24)]
            sleeve(near, axis(y), girth(y), top, "bark_spruce", np.array([0.40, 0.40, 0.40]), 0.10 if big else 0.06, 0.034 if big else 0.016, 0.12, np.random.default_rng(s.seed + 21))
            z = np.r_[top - 0.15, z[z > top + 0.2]]
        tube(h, axis(z), girth(z), "bark_spruce", sides, 0.40)
    core(s, near, 9, 11, many)
    core(s, far, 6, 4, many)
    for b in many:
        # What hangs at the height of the eyes is worth the most.
        fine = 2 if b.base[2] < (3.0 if not big else 7.0) else 1
        bear(b, near, fine, 0.36 if big or fine == 1 else 0.27)
        if big:
            lay(b, far, fine)
        else:
            fan(b, far, int(b.long > 0.55) + int(b.long > 1.3), fine)
    if speck is not None:
        core(s, speck, 5, 3, many)
        # The boughs that make the outline, one for each stretch of it, each standing for its neighbours.
        left, kept = sorted(many, key=lambda b: -b.long * (1 + 2 * b.base[2] / s.height)), []
        for b in left:
            near_ = [c for c in kept if abs((b.way - c.way + np.pi) % (2 * np.pi) - np.pi) < (0.6 if b.age > 0.3 else 0.9) and abs(b.base[2] - c.base[2]) < 0.05 * s.height * (0.25 + b.age)]
            if not near_:
                kept.append(b)
        for b in kept[:38]:
            speck_(b, speck, 1.0 + 0.3 * b.age)
    for h in (near, far, speck):
        if h is None:
            continue
        top = axis(np.array([s.height * 0.94, s.height * 1.0]))
        if h is near:
            sp = Sprays(np.random.default_rng(s.seed), LEAF, UP * 0.1)
            for k in range(5):
                a = k * 1.257
                way = np.array([np.cos(a), np.sin(a), 0])
                sp.add(top[0] + UP * 0.05 * k, UP * 1.3 + way * 0.7, 0.3, way, -0.3)
                sp.add(top[1] - UP * 0.22, UP + way * 0.12, 0.28, way, 0.0)
            sp.put(h)
            continue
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
    if STRUNG.exists():
        a.bulbs = json.loads(STRUNG.read_text())
    else:
        string(s, a, count)
        STRUNG.write_text("[\n" + ",\n".join(map(json.dumps, a.bulbs)) + "\n]\n")
    rng = np.random.default_rng(s.seed + 41)
    for h in (a.near, far):
        melt(s, h, a.bulbs)
    # Snowed under: a clump on the nearest twig, high and wide enough to have the bulb inside it.
    on, way = [], []
    for b in boughs(s):
        for line in [b.stem(np.linspace(0.05, 1, 30)), *(w.line(b, np.linspace(0, 1, 9)) for w in feather(b)[:-1])]:
            on.append(line)
            way.append(unit(np.gradient(line, axis=0)))
    on, way, lost = np.vstack(on), np.vstack(way), 0
    for b in a.bulbs:
        if b["buried"] > 0:
            p = np.array(b["at"]) + np.array(b["dir"]) * 0.026
            k = int(np.argmin(np.linalg.norm((on - p) * [1, 1, 0.8], axis=1) + 0.5 * np.maximum(0, on[:, 2] - p[2])))
            off = float(np.linalg.norm((on[k] - p)[:2]))
            lost += float(np.linalg.norm(on[k] - p)) > 0.25
            x = np.linspace(-1, 1, 11)
            half = (0.06 + 0.4 * min(off, 0.2)) * np.sqrt(1 - 0.8 * x**2) * (1 + 0.26 * np.sin(x * 4 + rng.uniform(0, 6)))
            mid = on[k] * [1, 1, 0] + (p - on[k]) * [0.55, 0.55, 0] + UP * max(on[k][2] - 0.01, p[2] - 0.095)
            deep = float(np.clip(p[2] - mid[2] + 0.02 + 0.05 * b["buried"], 0.055, 0.14))
            line = mid + way[k] * (x * (0.17 + 0.9 * half.mean()))[:, None]
            half = np.maximum(half, deep * 0.8 * np.sqrt(1 - 0.8 * x**2))
            for h, rows, across in ((a.near, 7, 7), (far, 3, 3)):
                drift(h, line, half, half * 1.05, deep * np.sqrt(1 - 0.7 * x**2) * (1 + 0.08 * np.sin(x * 5)), 0.9, rows, across)
    print(f"    {lost} buried bulbs have no twig within a hand")
    wire = np.array([b["at"] for b in a.bulbs])
    for k in range(0, len(wire) - 1, 25):
        w = wire[k : k + 26]
        mid = (w[:-1] + w[1:]) / 2 - UP * 0.025
        both = np.empty((len(w) * 2 - 1, 3))
        both[0::2], both[1::2] = w, mid
        tube(a.near, both, np.full(len(both), 0.0035), "plastic", 3, np.array([0.02, 0.06, 0.03]))


def melt(s: Shape, h: Heap, bulbs: list[dict]) -> None:
    """An old bulb is hot: snow that lies over one, or in front of it, has sunk round it into a hollow."""
    v, f, _, m = h.whole()
    f = f[m == list(PALETTE).index("snow")]
    free = [np.array(b["at"]) + np.array(b["dir"]) * 0.03 for b in bulbs if b["buried"] == 0]
    was = v[:, 2].copy()
    for turn in range(7):
        tree, down, hid = BVHTree.FromPolygons(v.tolist(), f.tolist()), np.zeros(len(v)), 0
        for c in free:
            out = unit((c - [s.lean * c[2] / s.height, 0, 0]) * [1, 1, 0])
            side = np.array([-out[1], out[0], 0])
            seen = True
            for d in (out, unit(out + UP * 0.6), unit(out + side * 0.6), unit(out - side * 0.6), unit(out - UP * 0.4)):
                k = tree.ray_cast(Vector(c), Vector(d), 0.4)[2]
                if k is not None:
                    down[f[k]], seen = 0.05, False
            hid += not seen
        if turn in (0, 6):
            print(f"    {hid} of {len(free)} open bulbs have snow before them")
        if turn < 6:
            # No deeper than a hand is wide, or a corner would be drawn out into a spike.
            v[:, 2] = np.maximum(v[:, 2] - down, was - 0.09)
    ends = np.cumsum([len(q) for q in h.verts])[:-1]
    h.verts = np.split(v, ends)


def string(s: Shape, a: Asset, count: int) -> None:
    """Winds the string over the tree as it stands. The page's light is worked out for these places, so once wound it stays: they are kept in STRUNG. To wind it anew, delete that."""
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
                    break
        a.bulb("c9", colour, p, way, i // 25, dead=rng.uniform() < 0.035, blink=int(rng.uniform() < 0.05), buried=under)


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
