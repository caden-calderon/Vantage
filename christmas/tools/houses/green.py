"""Clipped evergreens under snow, wreaths and garlands."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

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


LEAF = (0.6, 0.94, 0.58, 0.0)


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
        _pillows(h, b, hides)
        _boughs(h, b, x, hides, tint, shoots)
        _skirt(h, b, hides, tint, h.rand(f"skirt{x:.2f}"))
        if where and fine:
            _thrown(h, where, lights or {})
    if solid and fine:
        h.a.solid_circle((x, y), min(w, d) / 2 * 0.9 if max(w, d) < 1.4 * min(w, d) else min(w, d) / 2, 2.0)
        if max(w, d) >= 1.4 * min(w, d):
            h.a.solid_box(x - w / 2 + 0.05, y - d / 2 + 0.05, x + w / 2 - 0.05, y + d / 2 - 0.05, 2.0)


def _heart(h: House, b: Shrub, hides: Callable) -> None:
    """The dark one sees between twigs: well inside the outline, so that it is never the outline."""
    way, faces = geodesic(3 if h.fine else 2)
    p = b.skin(way, -0.13 if h.fine else -0.1)
    p[:, :2] *= 1 - 0.38 * np.clip(1 - p[:, 2:] / (0.4 * b.tall), 0, 1)  # drawn in toward its foot, where nothing hides it
    keep = [tuple(f) for f in faces if p[f, 2].max() > -0.02 and not hides(p[f]).all()]
    shade = 0.22 + 0.1 * lumps(p, 0.25, b.seed + 9)[:, None]
    top = np.arccos(np.clip(way[:, 2], -1, 1))[:, None] * way[:, :2] / np.maximum(np.linalg.norm(way[:, :2], axis=1, keepdims=True), 1e-9)
    h.m.add(p, keep, "needles", np.c_[np.clip(shade, 0.08, 0.4) * (0.8, 1.05, 0.8), np.zeros(len(p))], top * b.size * 0.5, smooth=True)


def _pillows(h: House, b: Shrub, hides: Callable) -> None:
    """The snow of all the loads, each cut off exactly where it runs out. The page crumbles what is thin."""
    span = float(np.linalg.norm(b.half))
    way, faces = geodesic(int(np.clip(round(span * 1.12 / 0.0595), 10, 21)) if h.fine else 6)
    p = b.skin(way)
    g, thick = b.snow(p, h.fine)
    n = b.normal(way) + (0, 0, 0.55)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = p + n * thick[:, None]
    turn = np.arccos(np.clip(way[:, 2], -1, 1))[:, None] * way[:, :2] / np.maximum(np.linalg.norm(way[:, :2], axis=1, keepdims=True), 1e-9) * span
    v, uv, cut, out = list(q), list(turn), {}, []

    def rim(i: int, j: int) -> int:
        """Where the edge crosses from a corner under snow to one without: tucked in among the twigs."""
        key = (min(i, j), max(i, j))
        if key not in cut:
            t = float(g[i] / (g[i] - g[j]))
            cut[key] = len(v)
            v.append(p[i] + (p[j] - p[i]) * t - n[i] * 0.012 - np.array([0, 0, 0.012]))
            uv.append(turn[i] + (turn[j] - turn[i]) * t)
        return cut[key]

    for f in faces:
        on = [k for k in range(3) if g[f[k]] > 0]
        if not on or hides(p[f]).all():
            continue
        if len(on) == 3:
            out.append(tuple(f))
        elif len(on) == 1:
            a, c, e = (int(f[(on[0] + k) % 3]) for k in range(3))
            out.append((a, rim(a, c), rim(a, e)))
        else:
            off = next(k for k in range(3) if k not in on)
            a, c, e = (int(f[(off + k) % 3]) for k in range(3))
            out += [(c, e, rim(e, a)), (c, rim(e, a), rim(c, a))]
    used = sorted({i for f in out for i in f})
    index = {i: k for k, i in enumerate(used)}
    first = len(h.m.faces)
    h.m.add(np.array(v)[used], [tuple(index[i] for i in f) for f in out], "snow", uv=np.array(uv)[used], smooth=True)
    rimmed(h.m, first)
    whole = 0.5 * np.clip(np.r_[thick, np.zeros(len(v) - len(thick))][used] / 0.045, 0, 1)
    base = h.m.count - len(used)
    for k in range(first, len(h.m.faces)):
        h.m.tints[k][:, 2] = np.minimum(np.maximum(h.m.tints[k][:, 2], 0.5 * whole[[i - base for i in h.m.faces[k]]]), whole[[i - base for i in h.m.faces[k]]] + 0.02)


def _boughs(h: House, b: Shrub, x: float, hides: Callable, tint: Tint, shoots: float) -> None:
    """Sprays all over where there is no snow, thickest along its lower edges; a few up through the dents; and crumbs of snow left on some."""
    m, rng = h.m, h.rand(f"boughs{x:.2f}")
    way = rng.normal(size=(5000, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    way = way[way[:, 2] > -0.8]
    p = b.skin(way)
    # As dense in one place as in another, whatever the shape.
    near = np.linalg.norm(p - b.heart, axis=1)
    keep = (rng.random(len(p)) < (near / near.max()) ** 2) & (p[:, 2] > 0.02) & ~hides(p)
    way, p = way[keep], p[keep]
    g, _ = b.snow(p)
    n = b.normal(way)
    want = np.where(g < -0.35, 0.75, np.where(g < 0.22, 1.0, 0.16)) * np.where(p[:, 2] < 0.3 * b.tall, 1.25, 0.85)
    pick_ = rng.random(len(p)) < want
    way, p, n, g = way[pick_], p[pick_], n[pick_], g[pick_]
    area = 2 * (b.half[0] + b.half[1]) * b.tall * 1.6
    many = min(len(p), round((75 * area**0.7 if h.fine else 26 * area**0.6) * shoots**0.5))
    long = 0.27 if h.fine else 0.42
    for k in range(many):
        side = np.array([-n[k][1], n[k][0], 0.0])
        go = n[k] * rng.uniform(0.5, 1.0) + side * rng.normal(0, 0.6) + np.array([0, 0, rng.uniform(-0.15, 0.8) if g[k] < 0.15 else 0.9])
        size = long * rng.uniform(0.7, 1.3) * min(1.0, 0.55 + 0.5 * b.size)
        root = p[k] - go / np.linalg.norm(go) * size * (0.42 if g[k] < 0 else 0.2)
        face = n[k] * 0.7 + np.array([0, -0.6, 0.45]) + rng.normal(0, 0.3, 3)
        if root[2] + (go / np.linalg.norm(go))[2] * size < 0.03:
            go[2] = 0.12
        green = float(np.clip(rng.normal(1.0, 0.2), 0.6, 1.5))
        t = (green * tint[0] * rng.uniform(0.9, 1.15), green * tint[1], green * tint[2], 0)
        spray(m, root, go, face, size, t, rng, droop=rng.uniform(0.1, 0.35), both=h.fine and abs(n[k][1]) < 0.75)
        if h.fine and rng.random() < 0.45:  # crossed by another, so that it has a body from every side
            spray(m, root, go + side * rng.normal(0, 0.35), np.cross(go, face) * rng.choice((-1, 1)) + np.array([0, -0.3, 0.3]), size * 0.85, t, rng, droop=0.2, both=True)
        if h.fine and g[k] < 0 and rng.random() < 0.11:
            crumb(m, root + go / np.linalg.norm(go) * size * rng.uniform(0.55, 0.85) + np.array([0, -0.004, 0.004]), 0.011 + 0.034 * rng.random() ** 2, rng)


def _skirt(h: House, b: Shrub, hides: Callable, tint: Tint, rng: np.random.Generator) -> None:
    """The lowest boughs, lying out over the snow, so that nobody sees what it stands on."""
    n = round((9 if h.fine else 5) * math.sqrt(b.half[0] + b.half[1]) * 1.6)
    for a in (np.arange(n) + rng.uniform(-0.3, 0.3, n)) / n * 2 * math.pi:
        out = np.array([math.cos(a), math.sin(a), 0.0])
        root = np.array([*(b.half[:2] * 0.5 * out[:2]), rng.uniform(0.09, 0.2)])
        if hides(root + out * 0.15):
            continue
        g = float(np.clip(rng.normal(0.85, 0.15), 0.5, 1.2))
        long = min(b.half[0], b.half[1]) * rng.uniform(0.75, 1.0)
        spray(h.m, root, out + (0, 0, 0.05), np.array([0, -0.5, 0.9]) + out * 0.5, long, (g * tint[0], g * tint[1], g * tint[2], 0), rng, droop=0.22)


def crumb(m: object, at: np.ndarray, r: float, rng: np.random.Generator) -> None:
    """A bit of snow caught in the needles."""
    k = 6
    a = (np.arange(k) + rng.uniform(-0.2, 0.2, k)) / k * 2 * math.pi
    out = r * rng.uniform(0.75, 1.3, k)
    low = np.stack([out * np.cos(a), out * np.sin(a) * 0.8, np.full(k, -0.35 * r)], -1)
    mid = np.stack([out * 0.8 * np.cos(a), out * 0.65 * np.sin(a), np.full(k, 0.3 * r)], -1)
    v = np.vstack([low, mid, [(0, 0, 0.62 * r)]]) + at
    f = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k) for i in range(k)]
    uv = np.vstack([low[:, :2] * 1.5, mid[:, :2], [(0, 0)]])
    first = len(m.faces)  # type: ignore[attr-defined]
    m.add(v, f, "snow", uv=uv, smooth=True)  # type: ignore[attr-defined]
    rimmed(m, first)  # type: ignore[arg-type]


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
        if line and not mini:
            line.append((line[-1] + base) / 2 - n[k] * 0.015 - (0, 0, 0.02))
        line.append(base)
    if len(line) > 1:
        h.m.tube(line, 0.0022 if mini else 0.0042, "plastic", 3, GREEN_WIRE, caps=False)


def wreath(h: House, x: float, z: float, y: float = -0.04, r: float = 0.25, bow: str | None = "#a11218", lights: dict | None = None, thick: float = 0.055) -> None:
    """On the wall in front of us, facing out."""
    m = h.m
    n, k = (20 if r > 0.2 else 14, 6 if r > 0.2 else 5) if h.fine else (8, 3)
    a, b = np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, k + 1)
    ring = [np.stack([x + (r + thick * 0.9 * np.cos(b)) * math.cos(t), y - thick * 0.6 - thick * 0.8 * np.sin(b), z + (r + thick * 0.9 * np.cos(b)) * math.sin(t)], -1) for t in a]
    m.add(np.vstack(ring), [(i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j + 1, (i + 1) * (k + 1) + j) for i in range(n) for j in range(k)], "needles", (0.36, 0.36, 0.36, 0), smooth=True)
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
