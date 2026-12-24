"""Spruces under heavy snow. Every bough is a feather: a stem that droops, twigs to both sides that hang from it, with sprays of needles cut out of a picture,
and many small loads of snow along its stem and out on its twigs (`Bed`). Between the loads it is green, between the twigs dark.

The thinner levels are made of the same boughs, laid with fewer corners through the same twig tips, so the outline stays.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cover import pictures
from heap import (
    ORDER,
    PALETTE,
    UP,
    Asset,
    Heap,
    bank,
    crust,
    lumps,
    quads,
    ribbon,
    sleeve,
    snow_at,
    streaks,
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


def plume(p: np.ndarray, broad: float, hang: float, rng: np.random.Generator, green: np.ndarray) -> tuple[list, list, list]:
    """A twig with its sprays from a distance, two slender triangles from its root p[0] over p[1] to its tip p[2]: one lying along it, one hanging from it like a fringe, with a tip of its own."""
    side = unit(np.cross(p[2] - p[0], UP) + 1e-6) * (1 if rng.uniform() < 0.5 else -1)
    low = p[0] * 0.35 + p[2] * 0.65 - UP * hang * rng.uniform(1.0, 1.7) - side * broad * rng.uniform(0.2, 0.7)
    v = [p[0] + side * broad * 0.35, p[1] - side * broad * rng.uniform(0.5, 0.9), p[2], p[0] + (p[1] - p[0]) * 0.2, low, p[1] + (p[2] - p[1]) * rng.uniform(0.3, 0.6)]
    n = [unit(UP + side * 0.3), unit(UP - side * 0.6), unit(UP * 0.8 + p[2] - p[0]), unit(UP * 0.4 + side * 0.6), unit(side * 0.8 - UP * 0.2), unit(UP * 0.5 + side * 0.5 + p[2] - p[0])]
    return v, [green * k * rng.uniform(0.88, 1.12) for k in (0.55, 0.9, 1.35, 0.45, 1.1, 0.85)], n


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
        u0, u1, v0, v1, stem = PICTURE[int(rng.choice(3, p=[0.14, 0.42, 0.44]))]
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


class Bed:
    """The snow on one bough: many small loads along its stem, out on its twigs and at their ends, grown into one another here and apart there, kept as a field of depths over the sheet the twigs make.
    x runs along the stem and y to its side, in metres. Near by and from a distance it is the same field, drawn finely or not, so that the change does not show."""

    def __init__(self, b: Bough, twigs: list[Twig], much: float = 1.0) -> None:
        rng = np.random.default_rng(b.seed + 2)
        self.b, self.seed = b, b.seed % 100000
        self.side, self.out = np.array([-np.sin(b.way), np.cos(b.way), 0]), np.array([np.cos(b.way), np.sin(b.way), 0])
        self.blobs: list[tuple[float, ...]] = []
        self.free: list[tuple[float, ...]] = []
        size = min(1.0, 0.62 + 0.24 * b.long) * (1.1 if b.great else 1.2)

        def add(x: float, y: float, a: float, w: float, turn: float, deep: float) -> None:
            k = self.level(x, y)
            self.blobs.append((x, y, a * (0.6 + 0.4 * k), w * (0.55 + 0.45 * k), turn, deep * k))

        # Along the stem: a chain with gaps, no two alike.
        x = (0.5 if b.great else 0.22) * rng.uniform(0.6, 1.2) if b.long > 0.8 else 0.1 * b.long
        while x < b.long * 0.99:
            a = size * rng.uniform(0.09, 0.2)
            if rng.uniform() < 0.86 * much:
                add(x + a * 0.5, rng.normal(0, 0.03), a, a * rng.uniform(0.5, 0.75), rng.normal(0, 0.3), size * rng.uniform(0.055, 0.105))
            x += a * rng.uniform(1.0, 1.9)
        for w in twigs[:-1]:
            long = float(np.hypot(w.reach, w.ahead * b.long))
            if long < 0.13:
                continue
            turn, at = float(np.arctan2(w.side * w.reach, w.ahead * b.long)), rng.uniform(0.25, 0.7)
            while at < 1.0:
                a = size * rng.uniform(0.07, 0.14) * (0.75 + 0.4 * min(1.0, long))
                # Tips carry most of what one sees from below.
                if rng.uniform() < (0.5 + 0.3 * at) * much:
                    add(b.long * (w.root + w.ahead * at), w.side * w.reach * at, a, a * rng.uniform(0.42, 0.7), turn + rng.normal(0, 0.25), size * rng.uniform(0.038, 0.078))
                at += (a / long) * rng.uniform(1.4, 3.2)

    def sheet(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Where the twigs are, over any x and y."""
        b, s = self.b, x / self.b.long
        root = np.clip(s - 0.78 * np.abs(y) / b.long, 0.06, 0.94)
        reach = np.maximum(np.sin(np.pi * root**0.85) ** 0.7 * b.wide * b.long, 0.09)
        hang = (0.34 + 0.42 * b.age) * 1.05 / (1 + 0.35 * reach)
        return b.stem(np.maximum(s, 0)) + self.side * y[..., None] + self.out * np.minimum(x, 0)[..., None] - UP * (hang * reach * np.minimum(np.abs(y) / reach, 1.35) ** 1.8)[..., None]

    def upward(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        e = 0.03
        n = unit(np.cross(self.sheet(x + e, y) - self.sheet(x - e, y), self.sheet(x, y + e) - self.sheet(x, y - e)))
        return n * np.where(n[..., 2:] < 0, -1, 1)

    def level(self, x: float, y: float) -> float:
        """What slopes too steeply keeps less."""
        return float(np.clip((self.upward(np.array(x), np.array(y))[2] - 0.4) / 0.42, 0.12, 1))

    def place(self, p: np.ndarray) -> tuple[float, float, float]:
        """Of a point in space: x, y, and how high over the sheet."""
        b, r = self.b, p - self.b.base
        x, y = float(r @ self.out), float(r @ self.side)
        s = np.clip(x / b.long, 0, 1.1)
        x, y = x + 0.10 * b.sag * s**2 * b.long, y - b.bend * s**2 * b.long
        return x, y, float(p[2] - self.sheet(np.array(x), np.array(y))[2])

    def deep(self, x: np.ndarray, y: np.ndarray, fat: float = 0.0) -> np.ndarray:
        """How much snow lies there; under 0 none. fat: metres added to every load, for grids too wide to catch the small ones."""
        q = np.stack([x, y], -1)
        torn = 1 + 0.20 * lumps(q, 0.19, self.seed) + 0.13 * lumps(q, 0.085, self.seed + 1) if not fat else np.ones_like(x)
        much, none = np.zeros_like(x), np.full_like(x, -1.0)
        for cx, cy, a, w, turn, high in self.blobs:
            near = (np.abs(x - cx) < 0.6) & (np.abs(y - cy) < 0.6)
            if not near.any():
                continue
            dx, dy = x[near] - cx, y[near] - cy
            u, v = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn)
            g = 1 - ((u / (a + fat)) ** 2 + (v / (w + fat)) ** 2) * torn[near] ** 2
            much[near] += (np.maximum(g, 0) ** 0.7 * high) ** 3
            none[near] = np.maximum(none[near], g * high)
        d = np.where(much > 0, np.cbrt(much), none)
        if not fat:
            d = d * np.where(d > 0, 1 + 0.26 * lumps(q, 0.12, self.seed + 2) + 0.12 * lumps(q, 0.06, self.seed + 3), 1)
            # An old bulb is hot: it stands in a hollow of its own, melted down to the needles.
            for cx, cy, high in self.free:
                d = np.minimum(d, high - 0.035 + 0.62 * np.maximum(0, np.hypot(x - cx, y - cy) - 0.045))
        return d

    def tell(self, h: Heap, whole: int, many: int, fat: float) -> None:
        """From a distance: the `whole` largest loads as blunt little roofs over their twigs, six corners and none like another, and then slivers for the next `many`, greyer the smaller they are,
        since the needles show through."""
        k = np.array(sorted(self.blobs, key=lambda q: -q[2] * q[5])[: whole + many]).reshape(-1, 6)
        rng = np.random.default_rng(self.seed)
        for q, corners, faces, slim in ((k[:whole], ((-1, 0.1), (-0.45, 1), (0.5, 0.9), (1, -0.1), (0.4, -1), (-0.5, -0.9)), ((0, 1, 5), (1, 2, 5), (2, 4, 5), (2, 3, 4)), 0.8),
                                        (k[whole:], ((-1.1, 0.1), (-0.2, 0.8), (1.1, -0.1), (0.25, -0.8)), ((0, 1, 2), (0, 2, 3)), 0.55)):
            if not len(q):
                continue
            x, y, a, w, turn, high = q.T[..., None]
            c = np.array(corners) * rng.uniform(0.7, 1.3, (len(q), len(corners), 2))
            u, v = c[..., 0] * (a + fat), c[..., 1] * (w * slim + fat * 0.5)
            px, py = x + u * np.cos(turn) - v * np.sin(turn), y + u * np.sin(turn) + v * np.cos(turn)
            # One long side of it stands up, the other hangs: it shows from the side as well as from above.
            lift = np.where((c[..., 1] > 0) == (rng.uniform(0, 1, (len(q), 1)) < 0.5), 0.9, 0.05) * high
            n = self.upward(px, py) + self.side * (np.sign(v) * 0.5)[..., None] + self.out * (np.sign(u) * 0.2)[..., None]
            f = np.arange(len(q))[:, None] * len(corners)
            grey = np.repeat(np.clip(high / 0.075, 0.72, 1) * 0.5, len(corners), 1).ravel()[:, None]
            h.put((self.sheet(px, py) + UP * (lift + 0.015)[..., None]).reshape(-1, 3), np.concatenate([f + t for t in faces]), "snow", np.repeat(grey, 3, 1), None, unit(n + UP * 0.4).reshape(-1, 3))

    def draw(self, h: Heap, step: float, thin: float = 0.042, fat: float = 0.0, wide: float = 1.0, least: float = 0.0) -> None:
        if not self.blobs:
            return
        k = np.array(self.blobs)
        r = k[:, 2] * 1.55 + fat
        grid = lambda lo, hi, step: np.linspace(lo, hi, max(2, round((hi - lo) / step) + 1))
        y, x = np.meshgrid(grid((k[:, 1] - r).min(), (k[:, 1] + r).max(), step), grid((k[:, 0] - r).min(), (k[:, 0] + r).max(), step * wide), indexing="ij")
        # The rows do not run straight, or one would see them.
        if not fat:
            x, y = x + step * 0.28 * np.sin(y * 41 + x * 23), y + step * 0.28 * np.sin(x * 37 - y * 19)
        n = self.upward(x, y)
        crust(h, self.sheet(x, y) + n * 0.012, unit(n * 0.55 + UP * 0.45), self.deep(x, y, fat), thin, 0.02, 0.4, least)


def bear(b: Bough, bed: Bed, h: Heap, fine: int, gap: float) -> None:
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
                sp.add(q, d * rng.uniform(0.8, 1.25) + a * k * rng.uniform(0.4, 0.75) - UP * rng.uniform(0.1, 0.5), rng.uniform(0.25, 0.4) * (0.8 + 0.25 * b.age), UP + a * k * rng.uniform(0.0, 0.5), rng.uniform(0.3, 0.9), 0.72 + 0.28 * f)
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
        # Swollen where it leaves the trunk, and never quite straight.
        s = np.array([0, 0.05, 0.12, 0.3, 0.5, 0.74])[:: 1 if b.great else 2]
        p = b.stem(s) - UP * 0.03 + side * (0.022 * b.long * np.sin(s * 11 + b.seed % 6) * (s > 0.04))[:, None]
        tube(h, p, (0.010 + 0.011 * b.long) * np.interp(s, (0, 0.05, 0.12, 0.74), (1.75, 1.2, 0.95, 0.25)), "bark_spruce", 4 if b.great and fine == 2 else 3, 0.35)
    bed.draw(h, float(np.interp(b.base[2], (3.5, 8.5) if b.great else (2.5, 6.0), (0.1, 0.2) if b.great else (0.104, 0.18))))


def lay(b: Bough, bed: Bed, h: Heap) -> None:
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
        k = (0.105 + 0.04 * b.age) * min(1.0, 0.65 + 0.3 * b.long)
        got = plume(w.line(b, np.array([0.0, 0.5, 1.03])), k, k * 1.3, rng, green)
        for a, c in zip((vs, ts, ns), got):
            a += c
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if b.long > 0.7:
        tube(h, b.stem(np.array([0, 0.3, 0.72])) - UP * 0.03, (0.010 + 0.011 * b.long) * np.linspace(1, 0.25, 3), "bark_spruce", 3, 0.35)
    bed.tell(h, 9, 14, 0.02)


def fan(b: Bough, bed: Bed, h: Heap) -> None:
    """One bough from 14 to 40 m, solid: for every twig a plume of two slender triangles, about as broad as the sprays of needles it stands for, and its snow."""
    twigs, rng = feather(b), np.random.default_rng(b.seed + 1)
    side, green = np.array([-np.sin(b.way), np.cos(b.way), 0]), GREEN * rng.uniform(0.85, 1.15)
    half = b.wide * b.long * 0.4
    mid = b.stem(np.array([0.0, 0.5, 0.9])) - UP * 0.05
    h.put(np.array([mid[0], mid[1] + side * half - UP * half * 0.5, mid[2], mid[1] - side * half - UP * half * 0.5]), np.array([(0, 1, 2), (0, 2, 3)]), "needles", green * 0.62, None, np.tile(UP, (4, 1)))
    broad = (0.14 + 0.05 * b.age) * min(1.0, 0.6 + 0.35 * b.long)
    vs, ts, ns = [], [], []
    for w in twigs:
        p = b.stem(np.array([0.7, 0.86, 1.03])) if w is twigs[-1] else w.line(b, np.array([0.03, 0.5, 1.04]))
        got = plume(p - UP * 0.03, broad, broad * 1.25, rng, green)
        for a, c in zip((vs, ts, ns), got):
            a += c
    h.put(np.array(vs), np.arange(len(vs)).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    bed.tell(h, 0, 12, 0.015)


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
        # Tipped, as the hanging twigs it stands for show from the side.
        deep = UP * 0.11 * b.long * fat * bool(k)
        vs += [lo - UP * 0.05 + deep, hi - UP * 0.05 - deep, tip]
        ts += [GREEN * 0.6, GREEN * 0.6, GREEN * 1.05]
        ns += [unit(UP * 0.6 + side * k * 0.5)] * 3
        if k and b.load > 0 and i == b.seed % 2:
            # A leaf of snow, bent over the twig, round to the light.
            q = w.line(b, np.array([0.02, 0.5, 0.92]))
            d = unit(q[2] - q[0])
            a = unit(np.cross(d, UP) + 1e-6)
            t = (0.05 + 0.05 * min(1.0, w.reach / 0.5)) * (0.6 + 0.5 * w.snow) * 1.2
            v = np.array([q[0] + UP * 0.03, q[1] + a * t, q[2] + UP * 0.02, q[1] - a * t + UP * t * 0.9])
            h.put(v, np.array([(0, 1, 2), (0, 2, 3)]), "snow", 0.5, None, unit(np.array([UP, a + UP * 0.35, UP + d * 0.5, UP - a * 0.35])))
    h.put(np.array(vs), np.arange(9).reshape(-1, 3), "needles", np.array(ts), None, np.array(ns))
    if b.load > 0.3:
        q = b.stem(np.array([0.05, 0.55, 1.0])) + UP * 0.05
        v = np.array([q[0], q[1] - side * 0.11, q[2], q[1] + side * 0.11])
        h.put(v, np.array([(0, 1, 2), (0, 2, 3)]), "snow", 0.5, None, unit(np.array([UP, UP - side * 0.7, UP, UP + side * 0.7])))


def core(s: Shape, h: Heap, sides: int, tiers: int, many: list[Bough], broad: float = 1.0) -> None:
    """The dark inside, so no sky shows through the middle: ragged skirts, a third as wide as the tree."""
    rng = np.random.default_rng(s.seed + 3)
    lo, hi = s.first + 0.35, s.height * (0.93 if tiers > 3 else 0.985)
    for k in range(tiers):
        a, b = lo + (hi - lo) * k / tiers, lo + (hi - lo) * min(1.0, (k + 1.5) / tiers)
        wide = lambda z: s.spread * (1 - (z - s.first) / (s.height - s.first)) ** s.taper
        t = np.arange(sides) / sides * 2 * np.pi + rng.uniform(0, 6)
        low = np.stack([np.cos(t), np.sin(t), np.zeros(sides)], -1) * (wide(a) * rng.uniform(0.15, 0.38, sides) * 0.6 * broad)[:, None] + UP * (a - rng.uniform(0, 0.4, sides))[:, None]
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


def settle(beds: list[Bed], bulbs: Sequence[dict], near: Heap, far: Heap) -> None:
    """Bulbs and snow on the same boughs: what is snowed under gets a hump on the bough it lies on, what is not has melted itself free."""
    rng, lost, open_ = np.random.default_rng(41), 0, 0
    for b in bulbs:
        p = np.array(b["at"]) + np.array(b["dir"]) * 0.026
        best, least = None, 9.0
        for bed in beds:
            if np.linalg.norm(p[:2] - bed.b.base[:2]) > bed.b.long + 0.3 or abs(p[2] - bed.b.base[2]) > bed.b.long + 0.5:
                continue
            x, y, high = bed.place(p)
            root = np.clip(x / bed.b.long - 0.78 * abs(y) / bed.b.long, 0.06, 1)
            over = max(0.0, abs(y) - np.sin(np.pi * root**0.85) ** 0.7 * bed.b.wide * bed.b.long) + max(0.0, x - bed.b.long * 1.02) + max(0.0, -x)
            if b["buried"] == 0:
                if over < 0.15 and -0.10 < high < 0.25:
                    bed.free.append((x, y, high))
            elif (score := abs(high - 0.03) + 2 * over) < least:
                best, least = (bed, x, y, high), score
        if b["buried"] > 0:
            lost += least > 0.25
            bed, x, y, _ = best
            e = np.array([0.06, 0.0])
            along = unit(bed.sheet(np.array(x) + e[0], np.array(y)) - bed.sheet(np.array(x) - e[0], np.array(y)) + (bed.side * np.sign(y) * 0.09 if abs(y) > 0.06 else 0))
            hump(near, far, p, along, b["buried"], rng)
        else:
            open_ += 1
    print(f"    {lost} buried bulbs lie on no bough, {open_} are free")


def hump(near: Heap, far: Heap, p: np.ndarray, along: np.ndarray, under: float, rng: np.random.Generator) -> None:
    """A bulb snowed under: a small uneven load on the end of a twig, longer than wide, its back over the bulb, crumbling into the needles all round."""
    along = unit(along * [1, 1, 0] + UP * np.clip(along[2], -0.45, 0.2))
    side = unit(np.cross(UP, along))
    high = 0.055 + 0.035 * under
    long, wide, seed = rng.uniform(0.15, 0.21), rng.uniform(0.09, 0.125), int(rng.integers(1 << 30))
    mid = p + UP * (0.024 + 0.02 * under - high) + along * rng.uniform(-0.03, 0.03)
    for h, n, m in ((near, 11, 8), (far, 5, 4)):
        y, x = np.meshgrid(np.linspace(-1.5, 1.5, m), np.linspace(-1.5, 1.5, n), indexing="ij")
        edge = np.maximum(np.abs(x), np.abs(y)) > 1.4
        x, y = x + 0.06 * np.sin(y * 9), y + 0.07 * np.sin(x * 7)
        q = np.stack([x * long, y * wide], -1)
        g = 1 - (x**2 + (y + 0.18 * np.sin(x * 2.4 + seed % 7)) ** 2) * (1 + 0.24 * lumps(q, 0.16, seed) + 0.12 * lumps(q, 0.07, seed + 1)) ** 2 if h is near else 1.15 - x**2 - y**2
        g = np.where(edge, np.minimum(g, -0.2), g)
        d = np.where(g > 0, np.maximum(g, 0) ** 0.62 * high * (1 + (0.34 * lumps(q, 0.12, seed + 2) + 0.12 * lumps(q, 0.065, seed + 3) if h is near else 0)), g * high)
        # It hangs down a little to both sides and at its end.
        base = mid + along * (x * long)[..., None] + side * (y * wide)[..., None] - UP * (0.045 * np.abs(y) ** 1.8 + 0.03 * np.maximum(x, 0) ** 2)[..., None]
        crust(h, base, np.broadcast_to(unit(UP + side * 0.0), base.shape) + side * (y * 0.35)[..., None] + along * (x * 0.3)[..., None], d, 0.05, 0.015, 0.3, 0.0 if h is near else 0.5)


def covered(h: Heap) -> tuple[float, float]:
    p, f, m = (h.whole()[i] for i in (0, 1, 3))
    a, b = pictures(p, f, m == list(PALETTE).index("snow"))
    return float(a[:, 6:].sum()), float(b[:, 6:].sum())


def build(s: Shape, near: Heap, far: Heap, speck: Heap | None, bulbs: Sequence[dict] = ()) -> list[Bough]:
    many = boughs(s)
    axis = lambda z: np.stack([s.lean * np.asarray(z) / s.height, 0 * np.asarray(z), z], -1)
    big = s.great
    snow = (0.0, 0.055, 0.95) if big else snow_at("spruce")
    low = sum(snow[:2]) * 0.97
    girth = lambda z: s.trunk * (1 - 0.94 * np.clip(np.asarray(z) / s.height, 0, 1)) * (1 + 0.42 * np.exp(-np.maximum(z - low, 0) / (s.trunk * 1.3)))
    for h, z, sides in ((near, np.r_[-0.4, 0, 0.12, 0.3, 0.6, 1.1, s.first + 0.6, s.height * 0.5, s.height * 0.8, s.height * 0.99], 18 if big else 10),
                        (far, np.r_[-0.4, 0.05, 0.5, s.first + 1, s.height * 0.99], 9 if big else 5), (speck, np.r_[-0.4, s.first + 1.2], 3)):
        if h is None:
            continue
        if h is near:
            top = max(min(s.first + 0.35, 3.0), low + 0.65)
            y = np.r_[-0.4, np.linspace(0, top + 0.2, 24)]
            sleeve(near, axis(y), girth(y), top, "bark_spruce", np.array([0.40, 0.40, 0.40]), 0.10 if big else 0.06, 0.034 if big else 0.016, 0.04 if big else 0.15, np.random.default_rng(s.seed + 21), 1.0, low)
            z = np.r_[top - 0.15, z[z > top + 0.2]]
        tube(h, axis(z), girth(z), "bark_spruce", sides, 0.40)
    core(s, near, 9, 11, many)
    core(s, far, 6, 4, many)
    beds = [Bed(b, feather(b), 1.0 if big else float(np.clip(0.62 + 0.5 * b.load, 0.4, 1.12))) for b in many]
    if big:
        settle(beds, bulbs, near, far)
    for b, bed in zip(many, beds):
        # What hangs at the height of the eyes is worth the most.
        fine = 2 if b.base[2] < (3.0 if not big else 7.0) else 1
        bear(b, bed, near, fine, (0.5 if fine == 2 else 0.58) if big else 0.38 if fine == 1 else 0.31)
        (lay if big else fan)(b, bed, far)
    if speck is not None:
        core(s, speck, 5, 3, many, 1.9)
        # The boughs that make the outline, one for each stretch of it, each standing for its neighbours.
        left, kept = sorted(many, key=lambda b: -b.long * (1 + 2 * b.base[2] / s.height)), []
        for b in left:
            near_ = [c for c in kept if abs((b.way - c.way + np.pi) % (2 * np.pi) - np.pi) < (0.6 if b.age > 0.3 else 0.9) and abs(b.base[2] - c.base[2]) < 0.05 * s.height * (0.25 + b.age)]
            if not near_:
                kept.append(b)
        kept = kept[:34]
        # Each stands for so many that together they cover what the boughs of the level before cover.
        aim, more, best = covered(far)[0], 1.0, 1.0
        for _ in range(5):
            trial = Heap()
            core(s, trial, 5, 3, many, 1.9)
            for b in kept:
                speck_(b, trial, (1.0 + 0.3 * b.age) * more)
            best = more
            more = float(np.clip(more * (aim / covered(trial)[0]) ** 1.3, 0.8, 1.7))
        print(f"    speck: boughs {best:.2f} as wide, cover {covered(trial)[0] / aim:.2f} of far")
        for b in kept:
            speck_(b, speck, (1.0 + 0.3 * b.age) * best)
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
    rng = np.random.default_rng(s.seed + 11)
    streaks(near, axis(z), girth(z), s.seed * 1.7, min(s.first + 0.4, 2.6), rng, 19 if big else 11, 17 if big else 11, low)
    # The toy train's boards leave the great one little room.
    bank([(near, 40, 7), (far, 14, 4)] if big else [(near, 22, 6), (far, 7, 3)], axis(z), girth(z), s.seed * 1.7, rng, 0.12 if big else 0.13, 0.24 if big else 0.45, snow)
    for h in (near, far, speck):
        if h is not None:
            print("   ", {m: sum(len(q) for q, c in zip(h.t, h.mat) if list(PALETTE)[c[0]] == m) for m in ("snow", "needles", "bark_spruce")}, "of", h.triangles, "boughs", len(many))
    return many


def wind(s: Shape, a: Asset, count: int = 700) -> None:
    """The bulbs of the great spruce: strings of 25 joined end to end and wound round from a ladder truck, close together where one could reach from the ground and wider and wider
    apart above. Where a bough stands out they lie on it, between boughs they hang across, and some have since been snowed under."""
    if not STRUNG.exists():
        string(s, a, count)
        STRUNG.write_text("[\n" + ",\n".join(map(json.dumps, a.bulbs)) + "\n]\n")
        raise SystemExit("The string is wound anew: build once more, so that the snow knows of it.")
    a.bulbs = json.loads(STRUNG.read_text())
    wire = np.array([b["at"] for b in a.bulbs])
    for k in range(0, len(wire) - 1, 25):
        w = wire[k : k + 26]
        mid = (w[:-1] + w[1:]) / 2 - UP * 0.025
        both = np.empty((len(w) * 2 - 1, 3))
        both[0::2], both[1::2] = w, mid
        tube(a.near, both, np.full(len(both), 0.0035), "plastic", 3, np.array([0.02, 0.06, 0.03]))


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
