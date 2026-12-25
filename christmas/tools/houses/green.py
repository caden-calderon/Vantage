"""Clipped evergreens under snow, wreaths and garlands."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import bpy
import numpy as np
from lights import FACTORY, GREEN_WIRE, REACH, pick, socket
from shell import House, Tint, hue, rimmed


def lumps(p: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Noise in space, about -1 to 1, with lumps of about this size."""
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(6, 3))
    k *= (6.28 / size / np.linalg.norm(k, axis=1) * rng.uniform(0.75, 1.3, 6))[:, None]
    return np.sin(p @ k.T + rng.uniform(0, 6.28, 6)).sum(-1) / 2.6


PICTURES = {"small": (0.29, 0.71, 0.73, 0.94, 0.855), "middle": (0.075, 0.895, 0.39, 0.69, 0.6), "large": (0.04, 0.93, 0.02, 0.36, 0.2)}
"""The three sprays on the `sprig` picture: u from tip to stem, v from edge to edge, and the v their stem lies at."""


def spray(m: object, root: np.ndarray, way: np.ndarray, face: np.ndarray, long: float, tint: Tint, rng: np.random.Generator, kind: str = "", droop: float = 0.2, both: bool = False, bends: int = 1, deep: float = 0.6) -> None:
    """A twig as a card with a picture on it, from its stem along `way`, bowed at the tip, its front turned toward `face`; both: a back as well, for the page draws only fronts."""
    way = way / max(np.linalg.norm(way), 1e-9)
    side = np.cross(way, face)
    side /= max(np.linalg.norm(side), 1e-9)
    u0, u1, v0, v1, stem = PICTURES[kind or ("small", "middle", "large")[int(rng.choice(3, p=(0.3, 0.35, 0.35)))]]
    scale, s = long / (u1 - u0), np.linspace(0, 1, bends + 1)
    line = root + np.outer(s * long, way) - np.outer(s**2 * droop * long, (0, 0, 1.0))
    if rng.random() < 0.5:  # the same twig the other way up
        v0, v1 = v1, v0
    a, b = line + side * (v0 - stem) * scale * 1.15, line + side * (v1 - stem) * scale * 1.15
    u = u1 + (u0 - u1) * s
    uv = np.vstack([np.c_[u, np.full(len(s), v0)], np.c_[u, np.full(len(s), v1)]])
    shade = np.r_[deep + (1.05 - deep) * s, deep + (1.05 - deep) * s]
    c = np.c_[np.minimum(shade[:, None] * np.array(tint[:3]), 1), np.zeros(len(shade))]
    k, v = bends + 1, np.vstack([a, b])
    faces = [(i, i + 1, k + i + 1, k + i) for i in range(bends)]
    if np.cross(v[1] - v[0], v[k] - v[0]) @ face < 0:
        faces = [f[::-1] for f in faces]
    m.add(v, faces, "sprig", c, uv, smooth=True)  # type: ignore[attr-defined]
    if both:  # corners of its own: two faces on the same four would be taken for one
        m.add(v - face / max(np.linalg.norm(face), 1e-9) * 0.002, [f[::-1] for f in faces], "sprig", c * (0.9, 0.9, 0.9, 1), uv, smooth=True)  # type: ignore[attr-defined]


def geodesic(f: int) -> tuple[np.ndarray, np.ndarray]:
    """A ball of even triangles: directions, and faces counterclockwise from outside. f: how often each edge of an icosahedron is parted."""
    g = (1 + math.sqrt(5)) / 2
    ico = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)])
    tri = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    index: dict[tuple, int] = {}
    points, faces = [], []

    def corner(p: np.ndarray) -> int:
        key = tuple(np.round(p, 6))
        if key not in index:
            index[key] = len(points)
            points.append(p / np.linalg.norm(p))
        return index[key]

    for a, b, c in tri:
        at = lambda i, k, a=a, b=b, c=c: corner(ico[a] + (ico[b] - ico[a]) * i / f + (ico[c] - ico[a]) * k / f)
        for i in range(f):
            for k in range(f - i):
                faces.append((at(i, k), at(i + 1, k), at(i, k + 1)))
                if i + k < f - 1:
                    faces.append((at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)))
    return np.array(points), np.array(faces)


class Shrub:
    """The shape of one bush, asked by direction from its heart: where its outline is, and how much snow lies there. Snow is some twenty loads, no two of a size, each with a round edge of its own,
    close together on top and further apart down the sides, where they lie along the boughs, broader than high; twigs stand between them."""

    def __init__(self, w: float, d: float, tall: float, power: float, snow: float, cover: float, seed: int, rng: np.random.Generator) -> None:
        self.half, self.heart, self.tall, self.power, self.seed = np.array([w / 2, d / 2, tall * 0.58]), np.array([0, 0, tall * 0.42]), tall, power, seed
        self.size, self.pits = min(w, d, tall), np.empty((0, 3))
        pointed = power < 1.9
        scale = math.sqrt(w * d) / 1.1
        # The light on the ground was worked out for the bulbs as they hang: what is drawn from `rng` here stays as it was, or they would all move.
        old, own = (14 if pointed else 12), np.random.default_rng(seed + 71)
        sizes = np.array([0.21, 0.19, 0.18, 0.16, 0.155, 0.145, 0.135, 0.13, 0.12, 0.115, 0.11, 0.1, 0.095, 0.09, 0.085, 0.08, 0.075, 0.07, 0.065, 0.06]) * scale
        if pointed:
            sizes = np.array([0.17, 0.17, 0.16, 0.16, 0.15, 0.15, 0.14, 0.13, 0.13, 0.12, 0.12, 0.11, 0.11, 0.1, 0.1, 0.09, 0.09, 0.08, 0.08, 0.07]) * scale * 1.1
        # Many places, best first: the large ones want the top, small ones the shoulders and the front.
        way = rng.normal(size=(900, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        way = way[(way[:, 2] > (-0.35 if pointed else -0.12 - 0.3 * cover)) & (way[:, 1] < 0.75)]
        at, up = self.skin(way), self.normal(way)[:, 2]
        for _ in range(old):
            rng.uniform(0, 0.25, len(at)), rng.uniform()
        rng.uniform(size=old)
        self.at, self.r, self.tight = np.empty((0, 3)), np.empty(0), np.empty(0)
        for k, r in enumerate(sizes):
            t = k / len(sizes)
            aim = (0.95 - 1.25 * t) if pointed else (0.97 - 0.85 * t)
            score = -np.abs((at[:, 2] / tall * 2 - 1 if pointed else up) - aim) - 0.35 * np.maximum(at[:, 1] / d, 0) + own.uniform(0, 0.25, len(at))
            if len(self.at):
                gap = (np.linalg.norm(at[:, None] - self.at[None], axis=2) / (self.r + r)[None]).min(1)
                score -= 6 * np.maximum(1.02 + 0.25 * t - gap, 0) + 0.5 * np.maximum(gap - 1.3, 0)
            best = int(np.argmax(score))
            self.at, self.r = np.vstack([self.at, at[best]]), np.r_[self.r, r * own.uniform(0.88, 1.2)]
            self.tight = np.r_[self.tight, 1 + 1.25 * (1 - max(up[best], 0.0)) ** 1.5]
        self.high = snow * (0.42 + 2.6 * self.r) * own.uniform(0.75, 1.3, len(self.r)) * (0.8 if pointed else 1.0)

    def skin(self, way: np.ndarray, grow: float = 0.0) -> np.ndarray:
        """The outline of the green, `grow` metres further out."""
        half = np.where(way[..., 2:] < 0, self.half * (1, 1, 0.42 / 0.58 * 2.0), self.half)
        r = (np.abs(way / half) ** self.power).sum(-1) ** (-1 / self.power)
        p = way * r[..., None]
        return self.heart + p + way * (0.075 * lumps(p, 0.55, self.seed) * min(1, self.size) + grow)[..., None]

    def normal(self, way: np.ndarray) -> np.ndarray:
        g = np.sign(way) * np.abs(way / self.half) ** min(self.power - 1, 2.0) / self.half
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)

    def snow(self, p: np.ndarray, fine: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """At places on the outline: how far inside the snow's edge (under 0: none), and how thick it is."""
        gap = p[:, None] - self.at[None]
        far = np.sqrt(gap[..., 0] ** 2 + gap[..., 1] ** 2 + (gap[..., 2] * self.tight) ** 2) / (self.r * (1.0 if fine else 1.12))
        # Their edges are torn, no two alike.
        torn = 1 + (0.2 * lumps(p, 0.21, self.seed + 2) + 0.17 * lumps(p, 0.1, self.seed + 3) if fine else 0)
        g = 1 - (far * np.reshape(torn, (-1, 1))) ** 2
        if not fine:  # the small ones would not be caught by so wide a mesh
            g = g[:, :12]
        inside = g.max(1)
        for q in self.pits:  # a warm bulb has sunk into it
            inside = inside - 1.0 * np.exp(-((p - q) ** 2).sum(1) / 0.0034)
        # The highest counts, and little of the others: where two meet, a crease is left.
        thick = ((np.maximum(g, 0) ** 0.62 * self.high[: g.shape[1]]) ** 5).sum(1) ** 0.2 * np.clip(inside / np.maximum(g.max(1), 1e-6), 0, 1) ** 0.6
        # Below, where it hangs, it thins out before it ends; on top it ends round.
        hang = np.clip((self.heart[2] + 0.62 * (self.tall - self.heart[2]) - p[:, 2]) / (0.3 * self.tall), 0, 1)
        thick = thick * np.clip(inside / 0.5, 0, 1) ** (0.4 * hang)
        return inside, thick * (1 + (0.2 * lumps(p, 0.13, self.seed + 5) + 0.05 * lumps(p, 0.09, self.seed + 6) if fine else 0))


LEAF = (0.6, 0.86, 0.54, 0.0)


def bush(h: House, x: float, y: float, w: float, d: float, tall: float, power: float = 2.4, snow: float = 0.125, cover: float = 0.0, lights: dict | None = None, seed: int = 0, solid: bool = True, shoots: float = 1.0, tint: Tint = LEAF, free: bool = False) -> None:
    """A foundation bush: dense sprays round a dark heart, and snow in soft pillows on its boughs with the twigs coming out between and from under them.
    power: 2 a ball, 5 a clipped box, 1.5 pointed. cover: snow further down its sides (+) or less far. lights: kind, n, colors, space, spread (degrees either side of the front), low, high.
    free: it stands past the corner of the house, where one walks round it: green on every side."""
    fine = h.fine
    s, rng = seed * 13 + int(abs(x) * 100), h.rand(f"shape{x:.2f}")
    b = Shrub(w, d, tall, power, snow, cover, s, rng)
    where = None
    if lights:
        kind, n, space = lights.get("kind", "c9"), lights.get("n", 25), lights.get("space", 0.28)
        spread, low, high = math.radians(lights.get("spread", 105)), lights.get("low", -14), lights.get("high", 72)
        sweeps = max(2, round(n * space / (spread * max(w, d) * 0.62)))
        t = np.linspace(0, 1, 60 * sweeps)
        leg = t * sweeps
        f = leg - np.floor(leg)
        phi = -math.pi / 2 + spread * (2 * np.where(np.floor(leg) % 2 == 0, f, 1 - f) - 1)
        el = np.radians(low + (high - low) * t**0.9) + 0.16 * np.sin(leg * 5.1 + s) + 0.1 * np.sin(leg * 11.7 + s)
        way = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
        line = b.skin(way)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        put = np.cumsum(space * rng.uniform(0.75, 1.2, n))
        put = put[put < run[-1]]
        way = np.stack([np.interp(put, run, way[:, k]) for k in range(3)], -1)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        p = b.skin(way)
        inside, _ = b.snow(p)
        under = (inside > 0.25) & (rng.random(len(p)) < 0.62)
        if kind != "mini":
            b.pits = p[(inside > 0) & ~under]
        where = (p, b.normal(way), b.snow(p)[1] * (b.snow(p)[0] > 0), under)
    hides = lambda p: np.zeros(p.shape[:-1], bool) if free else (y + p[..., 1] > -0.02) | ((y > -1.2) & (p[..., 1] > 0.26 * d))  # against the wall nobody looks
    with h.at((x, y, 0)):
        _heart(h, b, hides)
        lie = Drift(b, y, where, snow * 0.92)
        lie.draw(h, round(560 + 800 * math.sqrt(w * d) * (1.3 if tall > 1.6 else 1.0)) if fine else 260)
        _boughs(h, b, lie, x, hides, tint, shoots)
        _skirt(h, b, hides, tint, h.rand(f"skirt{x:.2f}"))
        _fallen(h, b, hides, h.rand(f"fallen{x:.2f}"))
        if where and fine:
            _held(h, where, tint, h.rand(f"held{x:.2f}"))
            _thrown(h, where, lights or {})
    if solid and fine:
        h.a.solid_circle((x, y), min(w, d) / 2 * 0.9 if max(w, d) < 1.4 * min(w, d) else min(w, d) / 2, 2.0)
        if max(w, d) >= 1.4 * min(w, d):
            h.a.solid_box(x - w / 2 + 0.05, y - d / 2 + 0.05, x + w / 2 - 0.05, y + d / 2 - 0.05, 2.0)


def _heart(h: House, b: Shrub, hides: Callable) -> None:
    """The dark one sees between twigs: well inside the outline, so that it is never the outline."""
    way, faces = geodesic(3 if h.fine else 2)
    p = b.skin(way, -0.12 if h.fine else -0.1)
    p[:, :2] *= 1 - 0.38 * np.clip(1 - p[:, 2:] / (0.4 * b.tall), 0, 1)  # drawn in toward its foot, where nothing hides it
    keep = [tuple(f) for f in faces if p[f, 2].max() > -0.02 and not hides(p[f]).all()]
    shade = 0.17 + 0.07 * lumps(p, 0.25, b.seed + 9)[:, None]
    top = np.arccos(np.clip(way[:, 2], -1, 1))[:, None] * way[:, :2] / np.maximum(np.linalg.norm(way[:, :2], axis=1, keepdims=True), 1e-9)
    h.m.add(p, keep, "needles", np.c_[np.clip(shade, 0.08, 0.4) * (0.8, 1.05, 0.8), np.zeros(len(p))], top * b.size * 0.5, smooth=True)


class Drift:
    """What a night has laid on one bush. Its boughs are pads, each bent down by its load, in tiers one below the other; the snow lies over them as over any uneven ground: broad and flat on top, bridging from
    bough to bough and sagging between them, thin toward the tips, none where it is too steep or where a clump has slid off. All of it is a map seen from above: what the boughs reach up to (`green`), how far
    inside the snow's edge one is (`inside`, metres, under 0 none) and how deep it is there (`deep`)."""

    cell = 0.0145

    def __init__(self, b: Shrub, y: float, where: tuple[np.ndarray, ...] | None, much: float) -> None:
        rng, self.b = np.random.default_rng(b.seed + 977), b
        pointed = b.power < 1.9
        room = b.half[:2] + 0.2
        self.lo, many = -room, np.ceil(2 * room / self.cell).astype(int) + 1
        self.x, self.y = np.meshgrid(self.lo[0] + np.arange(many[0]) * self.cell, self.lo[1] + np.arange(many[1]) * self.cell, indexing="ij")
        self.pads = self._boughs(rng, pointed)
        half = b.half - ((0.2, 0.2, 0.14) if pointed else (0.1, 0.1, 0.1))
        q = 1 - np.abs(self.x / half[0]) ** b.power - np.abs(self.y / half[1]) ** b.power
        body = np.where(q > 0, b.heart[2] + half[2] * np.maximum(q, 0) ** (1 / b.power) * (0.9 if pointed else 1.0), -1.0)
        at = np.stack([self.x, self.y, 0 * self.x], -1)
        body = body + 0.03 * lumps(at, 0.3, b.seed + 4) - 0.02
        green = body
        for x, y_, z, phi, long, wide, bow in self.pads:
            green = np.maximum(green, self._pad(x, y_, z, phi, long, wide, bow))
        keep, forced = np.ones_like(green), np.zeros_like(green)
        if where is not None:
            for p, n, under in zip(where[0], where[1], where[3]):
                far = np.hypot(self.x - p[0], self.y - p[1])
                if under:  # it glows from below: there must be snow over it
                    r = 0.085 if len(where[0]) > 40 else 0.12
                    green = np.maximum(green, np.where(far < r, p[2] + 0.012 - 0.55 * far**2 / r, -1.0))
                    forced = np.maximum(forced, np.clip(1.6 - 1.6 * far / r, 0, 1))
                elif len(where[0]) <= 40:  # a warm one has sunk into it, down to the needles
                    q_ = p + n * 0.06
                    keep = np.minimum(keep, np.clip((np.hypot(self.x - q_[0], self.y - q_[1]) - 0.026) / 0.03, 0, 1))
        self.green = green
        wide_ = _soft(np.maximum(green, -0.1), 4)
        slope = np.hypot(*np.gradient(wide_, self.cell))
        # Bridges sag a little into the gaps between two boughs, and break over the wide ones.
        lie = np.maximum(green, _soft(green, 7) - 0.006)
        gone = 0.5 * lumps(at, 0.34, b.seed + 21) + 0.32 * lumps(at, 0.13, b.seed + 22) + 0.16 * lumps(at, 0.06, b.seed + 23)
        out = np.sqrt((self.x / b.half[0]) ** 2 + (self.y / b.half[1]) ** 2)
        want = 1.72 - slope - 0.8 * np.maximum(gone - 0.34, 0) * (0.55 + 0.6 * out) * 2.2 - 1.2 * np.maximum(out - 1.02, 0) / 0.1 * 0.4
        on = ((want > 0) | ((forced > 0.35) & (slope < 2.1))) & (keep > 0.5) & (green > 0.1 * b.tall)
        on &= _far(~on) * self.cell > 0  # nothing narrower than a finger holds
        core = _far(~on) * self.cell > 0.022
        on &= _far(core) * self.cell < 0.03 if core.any() else on
        edge = np.where(on, _far(~on) - 0.5, 0.5 - _far(on)) * self.cell
        self.inside = _soft(edge, 2)
        # Thickest over the crown and where boughs lie close, a hand's breadth at most; it thins out toward the tips.
        full = much * (1.0 if pointed else 1.12) * (0.66 + 0.24 * lumps(at, 0.42, b.seed + 31) + 0.1 * lumps(at, 0.16, b.seed + 32)) * np.clip(1.25 - 0.62 * out**2, 0.34, 1.2) + 0.035 * forced
        rim = np.clip(full * 1.05, 0.02, 0.12)
        t = np.clip(self.inside / rim, 0, 1)
        self.deep = full * np.clip(1 - (1 - t) ** 2.2, 0, 1) ** 0.5
        self.lie = np.where(on, lie, green)
        # It settles: over the humps of single boughs it lies thinner, between them deeper, and what one sees is one calm surface that only the larger shapes show through.
        calm = _soft(self.lie, 2) if pointed else np.maximum(0.45 * _soft(self.lie, 2) + 0.55 * _soft(np.where(on, self.lie, wide_), 12), np.where(on, green + 0.012 - self.deep, -1.0))
        self.top = calm + self.deep
        if where is not None:
            for p, under in zip(where[0], where[3]):
                if under:
                    far = np.hypot(self.x - p[0], self.y - p[1])
                    self.top = np.maximum(self.top, np.where(self.inside > 0, p[2] + 0.055 - 5 * far**2, -1))
        self.wall = y
        self.shelves: list[tuple[np.ndarray, ...]] = []
        if pointed:
            self._shelves(rng, body, at, much, where)

    def _boughs(self, rng: np.random.Generator, pointed: bool) -> list[tuple[float, ...]]:
        """The ends of its boughs, spread over it at even distances, and how each lies: where, which way, how long and broad, how far bent down."""
        b = self.b
        way = rng.normal(size=(1400, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        way = way[way[:, 2] > -0.35 if pointed else way[:, 2] > -0.16]
        p = b.skin(way, 0.01 if pointed else -0.025)
        out, scale = [], math.sqrt(b.size)
        for size in (0.25, 0.19, 0.145):
            size = size * scale * (0.92 if pointed else 1.0)
            for q in p:
                if all(np.linalg.norm((q - o[:3]) * (1, 1, 1.1 if pointed else 1.5)) > 0.82 * (size + o[4]) for o in out):
                    phi = math.atan2(q[1] / b.half[1], q[0] / b.half[0]) + rng.normal(0, 0.25)
                    long = size * rng.uniform(0.9, 1.25)
                    out.append((q[0], q[1], q[2] - rng.uniform(0, 0.03), phi, long, long * rng.uniform(0.62, 0.85), (rng.uniform(0.1, 0.35) if pointed else rng.uniform(0.3, 0.7)) * min(1.0, 0.25 + math.hypot(q[0] / b.half[0], q[1] / b.half[1]))))
        return out

    def _shelves(self, rng: np.random.Generator, body: np.ndarray, at: np.ndarray, much: float, where: tuple[np.ndarray, ...] | None) -> None:
        """A pointed one bears its snow bough by bough, each load a cushion of its own with green and dark between it and the next; so each has a map of its own: (inside, lie, deep)."""
        pads = [(q, False) for q in self.pads if rng.random() < 0.86]
        if where is not None:
            pads += [((p[0], p[1], p[2] + 0.0, math.atan2(p[1], p[0]), 0.1, 0.09, 0.3), True) for p, under in zip(where[0], where[3]) if under]
        pads.sort(key=lambda q: -q[0][2])
        roof, self.inside, self.top = np.full_like(body, -1.0), np.full_like(body, -0.2), np.where(body > 0, body, -1.0)
        torn = 0.02 * lumps(at, 0.15, self.b.seed + 41) + 0.012 * lumps(at, 0.06, self.b.seed + 42)
        for (x, y, z, phi, long, wide, bow), sure in pads:
            if not sure and math.hypot(x, y) < 0.16 and z > 0.86 * self.b.tall:
                z -= 0.055  # the cap sits down on its tip
            pad = self._pad(x, y, z, phi, long, wide, bow)
            hidden = (body > pad + 0.06) | (roof > pad + (0.09 if sure else 0.02))
            # Its rim ends where the bough bends down, and does not run down with it.
            fall = np.hypot(*np.gradient(np.where(pad > -0.5, pad, np.nan), self.cell))
            on = (pad > -0.5) & ~hidden & ~(fall > 1.15)
            if on.sum() < 25:
                continue
            i0, j0 = np.maximum(np.argwhere(on).min(0) - 4, 0)
            i1, j1 = np.argwhere(on).max(0) + 5
            w = (slice(i0, i1), slice(j0, j1))
            inside = _soft(np.where(on[w], _far(~on[w]) - 0.5, 0.5 - _far(on[w])) * self.cell, 2) + torn[w] * (0.3 if sure else 1.0) - 0.004
            if (inside > 0).sum() < 20:
                continue
            full = much * (0.42 + 0.9 * long) * rng.uniform(0.7, 1.2) + (0.02 if sure else 0.0)
            t = np.clip(inside / max(0.03, min(full, 0.07)), 0, 1)
            deep = full * np.clip(1 - (1 - t) ** 2.2, 0, 1) ** 0.5
            ground = np.where(pad[w] > -0.5, pad[w], z - 0.05)
            self.shelves.append((w, inside, ground, deep))
            new = inside > self.inside[w]
            self.inside[w] = np.where(new, inside, self.inside[w])
            self.top[w] = np.where(new & (inside > 0), ground + deep, self.top[w])
            roof = np.maximum(roof, pad)

    def _pad(self, x: float, y: float, z: float, phi: float, long: float, wide: float, bow: float) -> np.ndarray:
        """One bough from above: a shallow vault that comes out of the heart level and bends down toward its tip, its outline fingered by its twigs."""
        c, s = math.cos(phi), math.sin(phi)
        u, v = (self.x - x) * c + (self.y - y) * s, (self.y - y) * c - (self.x - x) * s
        u = u + 0.35 * long
        a = np.arctan2(v, u)
        r = np.sqrt((u / long) ** 2 + (v / wide) ** 2) / (1 + 0.13 * np.sin(5 * a + z * 40) + 0.07 * np.sin(9 * a + x * 50))
        high = z + 0.022 - bow * np.maximum(u, 0) ** 2 / long - 0.9 * v**2 / wide * 0.4
        return np.where(r < 1, high - 0.05 * r**6, -1.0)

    def at(self, p: np.ndarray, field: np.ndarray) -> np.ndarray:
        return _at(p, field, self.lo, self.cell)

    def draw(self, h: House, triangles: int) -> None:
        """The snow as one skin, cut off where it runs out, its lip rolled over the edge and tucked in below, thinned to so many triangles."""
        if self.shelves:
            size = [math.sqrt(float((q[1] > 0).sum())) for q in self.shelves]
            for (w, inside, lie, deep), k in zip(self.shelves, size):
                self._sheet(h, max(22 if h.fine else 5, round(triangles * k / sum(size))), self.x[w], self.y[w], inside, lie, deep)
        else:
            self._sheet(h, triangles, self.x, self.y, self.inside, self.lie, self.deep)

    def _sheet(self, h: House, triangles: int, x: np.ndarray, y: np.ndarray, field: np.ndarray, lie: np.ndarray, thick: np.ndarray) -> None:
        inside = np.where(y + self.wall > -0.015, -0.02, field)
        nx, ny = inside.shape
        lo, soft_lie = (x[0, 0], y[0, 0]), _soft(lie, 2)
        top = soft_lie + thick if self.shelves else self.top
        gx, gy = np.gradient(_soft(field, 3), self.cell)
        size = np.maximum(np.hypot(gx, gy), 1e-6)
        gx, gy = gx / size, gy / size
        t = np.clip(field / np.clip(thick, 0.02, 0.1), 0, 1)
        # A rounded side leans out over what bears it.
        lean = 0.024 * np.sin(np.pi * np.clip(t * 1.6, 0, 1)) * np.clip(thick / 0.05, 0, 1)
        p = np.stack([x - gx * lean, y - gy * lean, top], -1).reshape(-1, 3)
        low = np.stack([x + gx * 0.008, y + gy * 0.008, soft_lie - 0.014], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        k = (i * ny + j).ravel()
        odd = ((i + j) % 2).ravel().astype(bool)[:, None]
        f = np.concatenate([np.where(odd, np.stack([k, k + ny, k + 1], -1), np.stack([k, k + ny, k + ny + 1], -1)), np.where(odd, np.stack([k + ny, k + ny + 1, k + 1], -1), np.stack([k, k + ny + 1, k + 1], -1))])
        v, f = _cut(p, low, f, inside.ravel())
        if not len(f):
            return
        v, f = _thinned(v, f, triangles)
        e, many = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
        rim = e[many == 1]
        a, along = v[rim[:, 0]], v[rim[:, 1]] - v[rim[:, 0]]
        s = np.clip(((v[:, None] - a[None]) * along[None]).sum(-1) / np.maximum((along**2).sum(-1), 1e-12), 0, 1)
        away = np.linalg.norm(v[:, None] - a[None] - along[None] * s[..., None], axis=-1).min(1)
        deep = _at(v, thick, lo, self.cell)
        # Only a finger's breadth of its edge breaks into grains: on its steep side more would run down in teeth.
        whole = np.clip(0.55 + away / 0.02, 0, 1) * np.clip(0.7 + deep / 0.08, 0, 1)
        whole = whole * whole * (3 - 2 * whole)
        # Laid out flat as it lies, its sides folded out, so that it stays in one piece on the picture of light.
        g = np.stack([_at(v, gx, lo, self.cell), _at(v, gy, lo, self.cell)], -1)
        drop = np.clip(_at(v, top, lo, self.cell) - v[:, 2], 0, 0.12) + 0.5 * np.clip(0.05 - _at(v, field, lo, self.cell), 0, 0.05)
        uv = v[:, :2] - g * drop[:, None]
        h.m.add(v, f, "snow", np.c_[np.full((len(v), 2), 0.5), 0.5 * whole, np.zeros(len(v))], uv, smooth=True)


def _at(p: np.ndarray, field: np.ndarray, lo: Sequence[float], cell: float) -> np.ndarray:
    """A map's value at places (n, 2 or 3)."""
    g = np.clip((p[:, :2] - lo) / cell, 0, np.array(field.shape) - 1.001)
    i = g.astype(int)
    u = g - i
    a, c = field[i[:, 0], i[:, 1]], field[i[:, 0] + 1, i[:, 1]]
    d, e = field[i[:, 0], i[:, 1] + 1], field[i[:, 0] + 1, i[:, 1] + 1]
    return (a * (1 - u[:, 0]) + c * u[:, 0]) * (1 - u[:, 1]) + (d * (1 - u[:, 0]) + e * u[:, 0]) * u[:, 1]


def _soft(a: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        for ax in (0, 1):
            q = np.pad(a, [(1, 1) if k == ax else (0, 0) for k in (0, 1)], mode="edge")
            a = 0.25 * np.take(q, range(a.shape[ax]), ax) + 0.5 * a + 0.25 * np.take(q, range(2, a.shape[ax] + 2), ax)
    return a


def _far(on: np.ndarray) -> np.ndarray:
    """For each cell the distance, in cells, to the nearest that is on."""
    j = np.arange(on.shape[1])
    row = np.where(on[:, None, :], np.abs(j[:, None] - j[None])[None], 10**4).min(2).astype(float) ** 2
    i = np.arange(on.shape[0])
    lift = ((i[:, None] - i[None]) ** 2).astype(float)
    return np.sqrt((row[None] + lift[:, :, None]).min(1))


def _cut(p: np.ndarray, low: np.ndarray, f: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A sheet's triangles as far as g is above 0, its rim laid on `low`."""
    on = g[f] > 0
    many = on.sum(1)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e[(g[e[:, 0]] > 0) != (g[e[:, 1]] > 0)], 1), axis=0)
    t = (g[e[:, 0]] / (g[e[:, 0]] - g[e[:, 1]]))[:, None]
    v = np.vstack([p, low[e[:, 0]] * (1 - t) + low[e[:, 1]] * t])
    key = e[:, 0].astype(np.int64) * len(p) + e[:, 1]
    rim = lambda a, b: len(p) + np.searchsorted(key, np.minimum(a, b).astype(np.int64) * len(p) + np.maximum(a, b))
    out = [f[many == 3]]
    for n, first in ((1, on), (2, ~on)):
        q = f[many == n]
        r = first[many == n].argmax(1)
        a, b, c = (q[np.arange(len(q)), (r + k) % 3] for k in range(3))
        out += [np.stack([a, rim(a, b), rim(a, c)], -1)] if n == 1 else [np.stack([b, c, rim(c, a)], -1), np.stack([b, rim(c, a), rim(b, a)], -1)]
    f = np.vstack(out)
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3)


def _thinned(v: np.ndarray, f: np.ndarray, triangles: int) -> tuple[np.ndarray, np.ndarray]:
    if len(f) <= triangles:
        return v, f
    me = bpy.data.meshes.new("thin")
    me.from_pydata(v, [], f.tolist())
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("t", "DECIMATE")
    mod.ratio, mod.use_collapse_triangulate = triangles / len(f), True
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    got.calc_loop_triangles()
    a, b = np.empty(len(got.vertices) * 3, np.float32), np.empty(len(got.loop_triangles) * 3, np.int32)
    got.vertices.foreach_get("co", a)
    got.loop_triangles.foreach_get("vertices", b)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    a, b = a.reshape(-1, 3).astype(float), b.reshape(-1, 3)
    # Thinning can leave the same face twice, or one without width.
    b = b[np.sort(np.unique(np.sort(b, 1), axis=0, return_index=True)[1])]
    b = b[np.linalg.norm(np.cross(a[b[:, 1]] - a[b[:, 0]], a[b[:, 2]] - a[b[:, 0]]), axis=1) > 1e-7]
    return a, b


def _boughs(h: House, b: Shrub, d: Drift, x: float, hides: Callable, tint: Tint, shoots: float) -> None:
    """Shoots all over, three sprays from one stem, small and close together: thick where the green lies open and along the lower edge of the snow, whose weight bends them down; a few stand up through it."""
    m, rng = h.m, h.rand(f"shoots{x:.2f}")
    way = rng.normal(size=(round(9000 * max(1.0, b.tall / b.half[:2].min() / 1.6) ** 2), 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    way = way[way[:, 2] > -0.95]
    p = b.skin(way, -0.02)
    n = b.normal(way)
    wide = np.linalg.norm(p - b.heart, axis=1) ** 2 / np.maximum(np.abs((way * n).sum(1)), 0.15)  # skin that one of these directions stands for
    keep = (rng.random(len(p)) < wide / np.quantile(wide, 0.97)) & (p[:, 2] > 0.03) & ~hides(p)
    way, p = way[keep], p[keep]
    # In from the snow's edge; what hangs well below a load is not under it but in its shade.
    e, over = d.at(p, d.inside), d.at(p, d.top) - p[:, 2]
    covered = (e > 0.02) & (over > -0.05) & (over < 0.2)
    lip = (np.abs(e) < 0.05) & (over < 0.25)
    want = np.where(covered & ~lip, 0.05, np.where(lip, 1.0, 0.8)) * np.where(p[:, 2] < 0.35 * b.tall, 1.15, 0.9)
    pick_ = np.flatnonzero(rng.random(len(p)) < want)
    area = 2 * (b.half[0] + b.half[1]) * b.tall * 1.6
    # Evenly: each new one keeps its distance from those before.
    many, got = round((128 * area**0.75 if h.fine else 26 * area**0.6) * shoots**0.4), []
    gap = 0.72 * math.sqrt(area * 0.8 / many)
    pick_ = pick_[: 9 * many]
    away = np.full(len(pick_), 9.0)
    for apart in (1.7, 1.35, 1.05, 0.8, 0.6, 0.4):  # wide gaps are closed first
        for i in range(len(pick_)):
            if away[i] > gap * apart and len(got) < many:
                got.append(int(pick_[i]))
                away = np.minimum(away, np.linalg.norm(p[pick_] - p[pick_[i]], axis=1))
    n = b.normal(way)
    dust = h.rand(f"dust{x:.2f}")
    long = (0.165 if b.tall < 1.5 else 0.2) if h.fine else 0.42
    for k in got:
        out = n[k] * (1, 1, 0.6)
        side = np.array([-n[k][1], n[k][0], 0.0]) if abs(n[k][2]) < 0.97 else np.array([1.0, 0, 0])
        side /= max(np.linalg.norm(side), 1e-6)
        loaded = bool(lip[k])
        poke = bool(covered[k] and not lip[k])
        up = 1.0 if poke else rng.uniform(-0.55, 0.05) if loaded else rng.uniform(-0.1, 0.75)
        go = out * rng.uniform(0.7, 1.1) + side * rng.normal(0, 0.45) + np.array([0, 0, up])
        go /= np.linalg.norm(go)
        size = long * rng.uniform(0.75, 1.3) * min(1.0, 0.62 + 0.4 * b.size)
        root = p[k] - go * size * (0.45 if not poke else 0.1)
        if poke:
            root[2] = float(d.at(p[k][None], d.top)[0]) - 0.05
            size *= 0.7
        if root[2] + go[2] * size < 0.03:
            go[2] = 0.08
        face = n[k] * 0.8 + np.array([0, -0.35, 0.4]) + rng.normal(0, 0.28, 3)
        green = float(np.clip(rng.normal(1.0, 0.17), 0.65, 1.45)) * (0.8 if loaded else 1.0)
        t = (green * tint[0] * rng.uniform(0.9, 1.2), green * tint[1], green * tint[2], 0)
        droop = rng.uniform(0.25, 0.55) if loaded else rng.uniform(0.05, 0.3)
        spray(m, root, go, face, size, t, rng, droop=droop, deep=0.42, bends=2 if h.fine and loaded else 1)
        if not h.fine or poke:
            continue
        # What has stayed on single twigs: here a small cushion bent over one, there a line of powder. Few of either: white dabs on every twig look like scraps of paper.
        if dust.random() < (0.2 if loaded else min(1.0, max(0.0, n[k][2] + 0.15) / 0.5) * 0.17):
            r, t_ = 0.022 + 0.026 * dust.random() ** 1.5, dust.uniform(0.45, 0.8)
            crumb(m, root + go * size * t_ - np.array([0, 0, droop * t_**2 * size]) + np.array([0, 0, 0.35 * r]), r, dust, go, 9, 0.012)
        elif dust.random() < 0.16:
            powder(m, root, go, size, droop, dust)
        for s in (-1, 1):
            if rng.random() < 0.86:
                spray(m, root + go * size * rng.uniform(0.0, 0.25), go + side * s * rng.uniform(0.45, 0.95) - np.array([0, 0, 0.12]), face + side * s * 0.35, size * rng.uniform(0.62, 0.9), t, rng, droop=droop, deep=0.36)
        if not loaded and rng.random() < 0.08:  # a dab caught in a fork
            crumb(m, root + go * size * rng.uniform(0.5, 0.8) + np.array([0, -0.004, 0.006]), 0.010 + 0.02 * rng.random() ** 2, rng, go)


def powder(m: object, root: np.ndarray, go: np.ndarray, size: float, droop: float, rng: np.random.Generator) -> None:
    """What has stayed on one twig: a thin line of snow along its upper side, frayed at its edges, so that the white does not end where the large loads do."""
    a, b = rng.uniform(0.12, 0.35), rng.uniform(0.75, 1.0)
    t = np.array([a, (a + b) / 2 + rng.uniform(-0.08, 0.08), b])
    line = root + np.outer(t * size, go) - np.outer(t**2 * droop * size, (0, 0, 1.0)) + np.array([0, 0, 0.007])
    side = np.cross((0, 0, 1.0), go)
    side /= max(np.linalg.norm(side), 1e-6)
    w = size * rng.uniform(0.12, 0.24) * np.array([0.5, 1.0, 0.4]) * rng.uniform(0.75, 1.25, 3)
    off = np.outer(w, side)
    high = np.zeros((3, 3))
    high[:, 2] = 0.35 * w + 0.004
    v = np.vstack([line - off - high * 0.6, line + high, line + off - high * 0.6])  # its right, ridge, left
    f = [(k * 3 + i + 1, k * 3 + i, k * 3 + i + 3, k * 3 + i + 4) for k in (0, 1) for i in (0, 1)]
    c = np.c_[np.full((9, 2), 0.5), np.r_[np.zeros(3), 0.12, rng.uniform(0.2, 0.34), 0.08, np.zeros(3)], np.zeros(9)]
    uv = np.c_[np.repeat([-1, 0, 1], 3) * np.tile(w, 3) * 1.15, np.tile(t * size, 3)]
    if np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][3]] - v[f[0][0]])[2] < 0:
        f = [q[::-1] for q in f]
    m.add(v, f, "snow", c, uv, smooth=True)  # type: ignore[attr-defined]


def _held(h: House, where: tuple[np.ndarray, ...], tint: Tint, rng: np.random.Generator) -> None:
    """The shoots a string lies on: under every bulb that hangs free, reaching past its socket."""
    for p, n, thick, under in zip(*where):
        if under:
            continue
        high = 0.05 + thick * 0.55
        side = np.cross(n, (0, 0, 1.0)) + rng.normal(0, 0.05, 3)
        side /= max(np.linalg.norm(side), 1e-6)
        for s in (-1, 1):
            go = n * rng.uniform(0.7, 1.0) + side * s * rng.uniform(0.35, 0.8) + (0, 0, rng.uniform(-0.1, 0.35))
            g = float(np.clip(rng.normal(0.95, 0.15), 0.6, 1.4))
            size = (high + 0.09) * rng.uniform(1.0, 1.3)
            spray(h.m, p - n * 0.05 + side * s * 0.012, go, n * 0.3 + side * -s * 0.4 + np.array([0, -0.4, 0.5]), size, (g * tint[0], g * tint[1], g * tint[2], 0), rng, droop=0.15, deep=0.4)


def _fallen(h: House, b: Shrub, hides: Callable, rng: np.random.Generator) -> None:
    """What has slid off a bough and lies at its foot: a few clumps, broken, half sunk in, and crumbs round them."""
    if not h.fine:
        return
    for _ in range(2 if b.size > 0.6 else 1):
        a = rng.uniform(-math.pi * 0.9, -math.pi * 0.1)
        at = np.array([math.cos(a) * b.half[0], math.sin(a) * b.half[1], 0]) * rng.uniform(1.0, 1.12)
        if hides(at):
            continue
        for k in range(int(rng.integers(3, 6))):
            r = (0.055 if k == 0 else 0.032 if k < 3 else 0.017) * rng.uniform(0.8, 1.3)
            q = at + np.array([*rng.normal(0, 0.09 if k else 0.0, 2), 0.004 + r * 0.12])
            crumb(h.m, q, r, rng, np.array([rng.normal(), rng.normal(), 0]), 8 if k < 2 else 6, 0.02)


def _skirt(h: House, b: Shrub, hides: Callable, tint: Tint, rng: np.random.Generator) -> None:
    """The lowest boughs, lying out over the snow, so that nobody sees what it stands on."""
    n = round((26 if h.fine else 5) * math.sqrt(b.half[0] + b.half[1]) * 1.6)
    for a in (np.arange(n) + rng.uniform(-0.45, 0.45, n)) / n * 2 * math.pi:
        out = np.array([math.cos(a), math.sin(a), 0.0])
        root = np.array([*(b.half[:2] * (rng.uniform(0.5, 0.86) if h.fine else 0.5) * out[:2]), rng.uniform(0.06, 0.2)])
        if hides(root + out * 0.15):
            continue
        g = float(np.clip(rng.normal(0.8, 0.15), 0.5, 1.2))
        t = (g * tint[0], g * tint[1], g * tint[2], 0)
        if h.fine:
            go = out + np.array([-out[1], out[0], 0]) * rng.normal(0, 0.55) + (0, 0, rng.uniform(-0.15, 0.25))
            spray(h.m, root, go, np.array([0, -0.5, 0.9]) + out * rng.uniform(0.2, 1.0), rng.uniform(0.15, 0.3), t, rng, droop=0.3, deep=0.4)
        else:
            spray(h.m, root, out + (0, 0, 0.05), np.array([0, -0.5, 0.9]) + out * 0.5, min(b.half[0], b.half[1]) * rng.uniform(0.75, 1.0), t, rng, droop=0.22)


def crumb(m: object, at: np.ndarray, r: float, rng: np.random.Generator, along: np.ndarray | None = None, k: int = 6, wide: float = 0.022) -> None:
    """A bit of snow caught in the needles, lying along the twig that holds it; or a clump on the ground. wide: how far in from its foot it is loose."""
    a = (np.arange(k) + rng.uniform(-0.25, 0.25, k)) / k * 2 * math.pi
    out = r * rng.uniform(0.72, 1.3, k)
    x = np.array([1.0, 0, 0]) if along is None or np.hypot(*along[:2]) < 1e-3 else np.array([along[0], along[1], 0]) / np.hypot(*along[:2])
    y = np.array([-x[1], x[0], 0])
    turn = lambda q, z, s: (q * s * np.cos(a) * 1.45)[:, None] * x + (q * s * np.sin(a) * 0.85)[:, None] * y + np.c_[0 * a, 0 * a, z]
    low, mid = turn(out, np.full(k, -0.3 * r), 1.0), turn(out, rng.uniform(0.12, 0.4, k) * r, 0.86)
    v = np.vstack([low, mid, [(rng.normal(0, 0.15) * r, rng.normal(0, 0.15) * r, rng.uniform(0.42, 0.62) * r)]]) + at
    f = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k) for i in range(k)]
    uv = np.vstack([low[:, :2] * 1.5, mid[:, :2], [(0, 0)]])
    first = len(m.faces)  # type: ignore[attr-defined]
    m.add(v, f, "snow", uv=uv, smooth=True)  # type: ignore[attr-defined]
    rimmed(m, first, wide=wide)  # type: ignore[arg-type]


def _thrown(h: House, where: tuple[np.ndarray, ...], o: dict) -> None:
    """A string thrown over a bush: bulbs at all angles among the twigs, sunk in pits of their own, or under the snow, which they light from inside."""
    p, n, thick, under = where
    kind, colors = o.get("kind", "c9"), o.get("colors", FACTORY)
    rng = h.rand(f"thrown{p[0][0]:.3f}{p[0][1]:.3f}")
    sid = h.next_string()
    mini = kind == "mini"
    line: list[np.ndarray] = []
    for k in range(len(p)):
        if k and k % (50 if mini else 25) == 0:
            sid = h.next_string()
        way = n[k] * 0.7 + rng.normal(0, 0.5, 3) + (0, 0, -0.35)
        if under[k]:
            way = way - n[k] * (way @ n[k]) * 0.8
        way /= np.linalg.norm(way)
        lift = 0.012 if under[k] else 0.05 + thick[k] * 0.55
        base = p[k] + n[k] * lift
        color, dead = pick(rng, colors, k, o.get("wrong", 0.12), o.get("dead", 0.03))
        socket(h, base, way, kind, GREEN_WIRE)
        depth = float(np.clip((thick[k] - lift) / 0.12, 0.3, 0.95)) if under[k] else 0.0
        h.a.bulb(kind, color, base + way * REACH[kind], way, sid, dead, o.get("blink", 0), depth, clear=mini)
        if under[k]:
            if len(line) > 1:
                h.m.tube(line, 0.0022 if mini else 0.0042, "plastic", 3, GREEN_WIRE, caps=False)
            line = []
            continue
        if line:  # it is pushed in among the twigs and hangs from bulb to bulb
            a, deep = line[-1], min(0.045, 0.16 * float(np.linalg.norm(line[-1] - base)))
            line += [a + (base - a) * t - (n[k] * deep + (0, 0, deep * 0.8)) * j for t, j in (((0.5, 1.0),) if mini else ((0.2, 0.7), (0.5, 1.0), (0.8, 0.7)))]
        line.append(base)
    if len(line) > 1:
        h.m.tube(line, 0.0022 if mini else 0.0042, "plastic", 3, GREEN_WIRE, caps=False)


def wreath(h: House, x: float, z: float, y: float = -0.04, r: float = 0.25, bow: str | None = "#a11218", lights: dict | None = None, thick: float = 0.055, hang: float | None = None) -> None:
    """On the wall in front of us, facing out. hang: how high up the ribbon goes that holds it; left out it is a brass hook just over it."""
    m = h.m
    if h.fine:
        if hang is None:
            m.box((x - 0.011, y - 0.004, z + r - 0.02), (x + 0.011, y + 0.001, z + r + thick + 0.05), "metal", hue("#c08a34", "metal"))
        else:
            m.poly([(x - 0.014, y - 0.006, z + r), (x + 0.014, y - 0.006, z + r), (x + 0.014, y - 0.006, hang), (x - 0.014, y - 0.006, hang)], "cloth_plain", hue(bow or "#a11218", "cloth_plain"))
    n, k = (20 if r > 0.2 else 14, 6 if r > 0.2 else 5) if h.fine else (8, 3)
    a, b = np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, k + 1)
    ring = [np.stack([x + (r + thick * 0.9 * np.cos(b)) * math.cos(t), y - thick * 0.6 - thick * 0.8 * np.sin(b), z + (r + thick * 0.9 * np.cos(b)) * math.sin(t)], -1) for t in a]
    m.add(np.vstack(ring), [(i * (k + 1) + j, (i + 1) * (k + 1) + j, (i + 1) * (k + 1) + j + 1, i * (k + 1) + j + 1) for i in range(n) for j in range(k)], "needles", (0.36, 0.36, 0.36, 0), smooth=True)
    rng = h.rand(f"wreath{x:.2f}{z:.2f}")
    if h.fine:
        for t in np.linspace(0, 2 * np.pi, round(150 * r), endpoint=False):
            f = rng.uniform(-0.6, 3.7)
            c = np.array([x + r * math.cos(t), y - thick * 0.6, z + r * math.sin(t)])
            out = np.array([math.cos(t) * math.cos(f), -abs(math.sin(f)) - 0.15, math.sin(t) * math.cos(f)])
            along = np.array([-math.sin(t), 0, math.cos(t)])
            g = float(np.clip(rng.normal(0.95, 0.2), 0.55, 1.4))
            spray(m, c + out * thick * 0.2 - along * 0.04, out * 0.8 + along * rng.uniform(0.7, 1.4), np.array([0, -1.0, 0]) + out * 0.4, rng.uniform(0.11, 0.16) * (0.6 + 1.6 * r), (g * LEAF[0], g * LEAF[1], g * LEAF[2], 0), rng, droop=0, deep=0.7)
        for t in rng.uniform(0, 2 * np.pi, 9):  # berries
            c = (x + r * math.cos(t), y - thick * 1.45, z + r * math.sin(t))
            m.lathe([(0, -0.011), (0.011, 0), (0, 0.011)], "plastic", 5, c, hue("#a51015", "plastic"))
    if bow:
        ribbon(h, x, y - thick * 1.7, z - r * 0.86, 0.115, hue(bow, "cloth_plain"))
    if lights and h.fine:
        c, sid = lights.get("n", 20), h.next_string()
        for i in range(c):
            t = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / c
            q = r + rng.uniform(-0.04, 0.04)
            color, dead = pick(rng, lights.get("colors", ("white",)), i, 0, 0.02)
            h.a.bulb("mini", color, (x + q * math.cos(t), y - thick * 1.45, z + q * math.sin(t)), (rng.normal(0, 0.4), -1, rng.normal(0, 0.4)), sid, dead, clear=True)


def ribbon(h: House, x: float, y: float, z: float, w: float, tint: Tint) -> None:
    """A bow: two loops, two tails, a knot."""
    m, n = h.m, 6 if h.fine else 3
    for s in (-1, 1):
        t = np.linspace(0, 1, n + 1)
        out = np.stack([x + s * w * np.sin(t * np.pi * 0.62) * 1.05, y - 0.03 * np.sin(t * np.pi), z + w * 0.42 * np.sin(t * np.pi * 2 * 0.78) * 0.9 + w * 0.12], -1)
        half = np.stack([0 * t, 0 * t, 0.022 + 0.012 * np.sin(t * np.pi)], -1)
        v = np.vstack([out - half, out + half])
        f = [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)]
        m.add(v, f if s > 0 else [q[::-1] for q in f], "cloth_plain", tint, smooth=True)
        m.poly([(x + s * 0.005, y - 0.004, z), (x + s * (w * 0.32), y, z - w * 1.45), (x + s * (w * 0.62), y, z - w * 1.3), (x + s * 0.028, y - 0.004, z)][:: s], "cloth_plain", tint)
    m.box((x - 0.018, y - 0.028, z - 0.012), (x + 0.018, y, z + 0.03), "cloth_plain", tint, skip="k")


def garland(h: House, path: Sequence[Sequence[float]], r: float = 0.045, sag: float = 0.0, tag: str = "") -> None:
    """Artificial pine along a path; sag: drop in the middle of each leg."""
    p = np.asarray(path, float)
    pts = []
    for a, b in itertools.pairwise(p):
        n = max(2, round(np.linalg.norm(b - a) / (0.16 if h.fine else 0.7)))
        t = np.linspace(0, 1, n + 1)[: -1 if b is not p[-1] else None]
        pts.append(a + (b - a) * t[:, None] - np.stack([0 * t, 0 * t, sag * 4 * t * (1 - t)], -1))
    q = np.vstack([*pts, p[-1:]])
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-4]]
    rng = h.rand(f"garland{tag}{p[0][0]:.2f}")
    h.m.tube(q, r * 0.8 * (1 + 0.15 * np.sin(np.arange(len(q)) * 2.1)), "needles", 5 if h.fine else 3, (0.34, 0.34, 0.34, 0))
    if not h.fine:
        return
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    for s in np.arange(0, run[-1], 0.062):
        c = np.array([np.interp(s, run, q[:, k]) for k in range(3)])
        t = np.array([np.interp(s, run, d[:, k]) for k in range(3)])
        way = np.cross(t, rng.normal(size=3))
        way /= max(np.linalg.norm(way), 1e-6)
        if way[1] > 0.5:
            way[1] *= -1
        g = float(np.clip(rng.normal(0.95, 0.2), 0.55, 1.4))
        spray(h.m, c + way * r * 0.1, way * 0.8 + t * 0.9, np.array([0, -1.0, 0.2]) + way * 0.5, rng.uniform(0.1, 0.15) * r / 0.045, (g * LEAF[0], g * LEAF[1], g * LEAF[2], 0), rng, droop=0.1, deep=0.7)


def little_tree(h: House, x: float, y: float, z: float, tall: float, lights: Sequence[tuple[str, int, Sequence[str]]] = (), star: bool = True) -> None:
    """A tree for a table by the window. lights: (kind, how many, colours); bubble lights stand upright on their branches."""
    m, n = h.m, 10 if h.fine else 6
    r = tall * 0.36
    tiers = 5 if h.fine else 3
    m.lathe([(0.03, 0), (0.03, tall * 0.12)], "bark_spruce", 6 if h.fine else 3, (x, y, z))
    for k in range(tiers):
        a, b = 0.1 + 0.8 * k / tiers, 0.1 + 0.8 * (k + 1.5) / tiers
        m.lathe([(0.0, z + tall * (a + 0.03)), (r * (1.02 - a), z + tall * a), (0.02, z + tall * min(b, 1))], "needles", n, (x, y, 0), (0.4, 0.4, 0.4, 0))
    if star:
        m.lathe([(0, -0.035), (0.03, 0), (0, 0.045)], "lit", 5, (x, y, z + tall * 1.02), (1.0, 0.55, 0.16, 0.3))
    if not h.fine:
        return
    rng = h.rand(f"little{x:.2f}")
    for _ in range(95):
        t, f = rng.uniform(0.1, 0.97) ** 1.3, rng.uniform(0, 2 * np.pi)
        out = np.array([math.cos(f), math.sin(f), 0])
        g = float(np.clip(rng.normal(1.0, 0.2), 0.6, 1.5))
        spray(m, np.array([x, y, z + tall * t]) + out * r * (1 - t) * 0.45, out + (0, 0, 0.15) + rng.normal(0, 0.2, 3), out * 0.6 + (0, -0.6, 0.5), 0.07 + r * (1 - t) * 0.62, (g * LEAF[0], g * LEAF[1], g * LEAF[2], 0), rng, droop=0.25, both=out[1] > -0.3)
    for kind, count, colors in lights:
        sid = h.next_string()
        for k in range(count):
            t = 0.12 + 0.76 * (k + 0.5) / count
            f = k * 2.4 + rng.uniform(-0.3, 0.3)
            out = np.array([math.cos(f), math.sin(f), 0])
            at = np.array([x, y, z + tall * t]) + out * (r * (1 - t) + 0.02)
            way = np.array([0, 0, 1.0]) if kind == "bubble" else out + (0, 0, 0.3)
            if kind == "bubble":
                m.lathe([(0.004, -0.022), (0.02, -0.012), (0.022, 0), (0.006, 0.008)], "plastic", 6, tuple(at), hue(("#a01818", "#1c6a30", "#c08a1c")[k % 3], "plastic"))
            h.a.bulb(kind, colors[k % len(colors)], at + way * 0.006, way, sid, clear=kind == "mini")
