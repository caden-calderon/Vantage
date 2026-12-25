"""The skin of a tree: bark with its relief in the mesh, taken from the same picture that colours it, so that a furrow is dark and deep in one place; burls, scars and roots; and slivers, the
single triangles that fine twigs are made of.

The bark's picture is laid on true to its shape: where a limb gets thinner the picture gets smaller both ways. So nothing is stretched at any height, and young wood has finer bark than old.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import bpy
import numpy as np
from heap import PALETTE, UP, Heap, quads, unit
from kit import ROOT

BASE = {"bark_birch": (0.547, 0.511, 0.453), "bark_maple": (0.162, 0.122, 0.093), "bark_spruce": (0.138, 0.098, 0.072), "wood_raw": (0.152, 0.128, 0.100), "plaster": (0.673, 0.618, 0.515)}
"""Mean colour of each picture, linear: what a tint is worked out against."""
LIFT = 3.1
"""The page lights the three barks and the needles by this much more than other things (`green` in src/world/trees.ts); what else a tree is made of has to make up for it by its tint."""
RIDGED = "bark_birch"
"""Ridges and furrows, as an old maple or oak has them. Its name is what the palette calls it, not what it shows."""


def tint(mat: str, colour: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """The tint that makes a material this colour (linear) as if it were a bark."""
    c = np.asarray(colour, float) * (1.0 if mat.startswith("bark") else LIFT)
    return np.clip(c / (2 * np.array(BASE[mat])), 0.012, 1.0)


@lru_cache
def relief(folder: str, file: str) -> np.ndarray:
    """How high a bark stands, at 256 by 256 to its tile, lowest row first: 0 in the mean, about -2 to 2."""
    im = bpy.data.images.load(str(ROOT / "out/assets/textures" / folder / file))
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    n = im.size[0] // 256
    a = a.reshape(256, n, 256, n, 4).mean((1, 3))[..., 0].astype(float)
    a -= sum(np.roll(np.roll(a, i * 12, 0), j * 12, 1) for i in range(-2, 3) for j in range(-2, 3)) / 25
    return np.clip(a / a.std(), -2.2, 2.2)


def height(mat: str) -> np.ndarray:
    return {"bark_birch": lambda: relief("Bark012", "Bark012_2K-JPG_Displacement.jpg"), "bark_spruce": lambda: relief("pine_bark", "pine_bark_disp_2k.jpg")}.get(mat, lambda: relief("Bark012", "Bark012_2K-JPG_Displacement.jpg"))()


def look_up(m: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    x, y = (u % 1) * 256 - 0.5, (v % 1) * 256 - 0.5
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    f, g = y - i, x - j
    at = lambda a, b: m[a % 256, b % 256]
    return (at(i, j) * (1 - g) + at(i, j + 1) * g) * (1 - f) + (at(i + 1, j) * (1 - g) + at(i + 1, j + 1) * g) * f


def rows(p: np.ndarray, r: np.ndarray, every: float) -> tuple[np.ndarray, np.ndarray]:
    """The same line with a point every so many metres."""
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, long[-1], max(2, round(long[-1] / every) + 1))
    # Round the corners a little, or a thick limb shows where its line bends.
    q = np.stack([np.interp(at, long, p[:, k]) for k in range(3)], -1)
    for _ in range(2):
        q[1:-1] = q[1:-1] * 0.5 + (q[:-2] + q[2:]) * 0.25
    return q, np.interp(at, long, r)


def limb(h: Heap, p: np.ndarray, r: np.ndarray, mat: str, colour: np.ndarray, sides: int, deep: float = 0.0, more: Callable | None = None, coarse: float = 1.0, twist: float = 0.0, ends: tuple[bool, bool] = (False, False), stain: tuple[tuple[float, float, float], Callable, float] | None = None, grain: float = 1.0, way: tuple | None = None) -> None:
    """A limb along the points, a ring at each. colour: one, or one for each ring, linear. deep: metres the bark's ridges stand, for a trunk of 0.3 m. more(azimuth, z, r, s) gives what else
    changes its surface: metres outward, and what the colour is multiplied by. coarse: how much larger the picture lies than it is. stain: a second colour, where it lies (over 0 of a function of azimuth and z) and how much higher it stands, metres: bark left on dead wood, say.
    grain: below 1 picture and relief are drawn out along the limb, as the grain of bare wood is. ends: whether the relief dies away toward the first and the last ring, where another piece goes on; way: the directions of those two, so that the pieces meet."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    n = len(p)
    if n < 2:
        return
    d = unit(np.gradient(p, axis=0))
    if way is not None:
        d[0], d[-1] = way
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    metres = PALETTE[mat].metres
    turns = max(1, round(2 * np.pi * float(np.median(r)) / (metres * coarse)))
    fine = np.clip(turns * metres / (2 * np.pi * np.maximum(r, 0.004)), 0.4, 5.0)
    v = np.r_[0, np.cumsum((fine[1:] + fine[:-1]) / 2 * np.diff(run))]
    a = np.arange(sides + 1) / sides * 2 * np.pi
    u = np.cross(d[0], UP) if abs(d[0][2]) < 0.9 else np.array([1.0, 0, 0])
    ray = np.empty((n, sides + 1, 3))
    for i in range(n):
        if sides < 8 and abs(d[i][2]) < 0.93:
            u = -UP  # With few sides a corner points down and a flat side up, for snow to lie on.
        u = unit(u - d[i] * (u @ d[i]))
        ray[i] = np.cos(a + twist * run[i])[:, None] * u + np.sin(a + twist * run[i])[:, None] * np.cross(d[i], u)
    # With few sides it is as wide on the mean as if it were round.
    out = np.repeat(r[:, None] * (np.pi / sides / np.sin(np.pi / sides)), sides + 1, 1)
    c = np.broadcast_to(np.asarray(colour, float), (n, 3))
    shade = np.ones((n, sides + 1))
    fade = np.ones(n)
    if ends[0]:
        fade *= np.clip(run / 0.12, 0, 1)
    if ends[1]:
        fade *= np.clip((run[-1] - run) / 0.12, 0, 1)
    uu, vv = np.repeat(a[None] / (2 * np.pi) * turns, n, 0), np.repeat(v[:, None], sides + 1, 1) / metres
    if deep and sides > 8:
        # Every other line of the mesh climbs onto the nearest ridge, and those between go down into the furrows: so few corners show relief as fine as the picture's.
        sides_ = np.where(np.arange(sides + 1) % 2 == 0, 1.0, -1.0)
        step = turns / sides
        off = np.linspace(-0.46, 0.46, 9)
        seen = np.stack([look_up(height(mat), uu + o * step, vv * grain) * sides_ - 0.5 * o * o for o in off], -1)
        best = off[seen.argmax(-1)] * (fade[:, None] > 0.99)
        best[:, -1] = best[:, 0]
        uu = uu + best * step
        d_ = best * 2 * np.pi / sides
        ray = ray * np.cos(d_)[..., None] + np.cross(d[:, None], ray) * np.sin(d_)[..., None]
        w = look_up(height(mat), uu, vv * grain)
        much = np.minimum(1.0, r / 0.3)[:, None] ** 0.6 * fade[:, None]
        out = out + deep * much * (np.clip(w, -1.8, 1.4) * 0.55 - 0.2)
        shade = shade * np.clip(1 + 0.2 * w * fade[:, None], 0.5, 1.4)
    if more is not None:
        az = np.arctan2(ray[..., 1], ray[..., 0])
        dr, k = more(az, p[:, 2:3] + ray[..., 2] * out, out, run[:, None])
        out, shade = out + dr, shade * k
    if stain is not None:
        on = np.clip(stain[1](np.arctan2(ray[..., 1], ray[..., 0]), p[:, 2:3] + ray[..., 2] * out) * 7 + 0.5, 0, 1)
        out = out + on * stain[2]
    q = p[:, None] + ray * out[..., None]
    f = quads(n, sides + 1)
    q = q.reshape(-1, 3)
    if sides > 8:
        nn = np.zeros_like(q)
        x = np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]])
        for k in range(3):
            np.add.at(nn, f[:, k], x)
        nn = nn.reshape(n, sides + 1, 3)
        nn[:, 0] = nn[:, -1] = nn[:, 0] + nn[:, -1]
        if (nn * ray).sum() < 0:
            nn = -nn
        nn = unit(nn)
        # Where two pieces meet they are lit alike.
        nn = unit(nn * fade[:, None, None] + ray * (1 - fade[:, None, None]))
    else:
        nn = ray
    uv = np.stack([uu * metres, vv * grain * metres], -1).reshape(-1, 2)
    t = tint(mat, c)[:, None] * shade[..., None]
    if stain is not None:
        t = t * (1 - on[..., None]) + tint(mat, stain[0]) * shade[..., None] * on[..., None]
    h.put(q, f, mat, np.clip(t.reshape(-1, 3), 0.012, 1), uv, nn.reshape(-1, 3))


class Slivers:
    """Fine wood: triangles with one corner at the tip. Collected, and put into a heap all at once."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.v: list[np.ndarray] = []
        self.n: list[np.ndarray] = []
        self.c: list[np.ndarray] = []

    @property
    def area(self) -> float:
        if not self.v:
            return 0.0
        v = np.array(self.v)
        return float(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2)

    def across(self, d: np.ndarray) -> np.ndarray:
        """Which way a flat twig is wide: mostly so that who stands on the ground sees its breadth, from wherever."""
        return unit(np.cross(d, np.cross(UP * 1.3 + self.rng.normal(0, 0.75, 3), d)) + 1e-9)

    def add(self, p: np.ndarray, wide: np.ndarray, colour: np.ndarray, out: np.ndarray, side: np.ndarray | None = None) -> None:
        """A strip along the points, wide at each as told: two triangles for every reach, one for the last if it ends in a point. out: which way is out of the crown."""
        p = np.asarray(p, float)
        s = self.across(unit(p[-1] - p[0])) if side is None else side
        # Lit as something round would be on the side one sees from without.
        n = unit(out * 0.8 + UP * 0.35 + self.rng.normal(0, 0.35, 3))
        for i in range(len(p) - 1):
            a, b, w0, w1 = p[i], p[i + 1], wide[i] / 2, wide[i + 1] / 2
            self.one(a - s * w0, a + s * w0, b + s * w1, n, colour)
            if w1 > 0.0004:
                self.one(a - s * w0, b + s * w1, b - s * w1, n, colour)

    def one(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, n: np.ndarray, colour: np.ndarray) -> None:
        self.v.append(np.array([a, b, c]))
        self.n.append(n)
        self.c.append(colour)

    def put(self, h: Heap, mat: str, both: bool = False) -> None:
        """both: with a back to each, for what is drawn from its front only."""
        if not self.v:
            return
        v = np.array(self.v).reshape(-1, 3)
        k = len(self.v)
        uv = v[:, :2] * 0.7 + v[:, 2:] * [0.3, 0.9]
        h.put(v, np.arange(k * 3).reshape(-1, 3), mat, np.repeat(tint(mat, np.array(self.c)), 3, 0) if mat != "snow" else 0.5, uv if mat != "snow" else None, np.repeat(np.array(self.n), 3, 0), np.ones(k * 3) if mat == "snow" else None)
        if both:
            f = np.arange(k * 3).reshape(-1, 3)
            c = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * np.array(self.n)).sum(1) < 0
            back = np.where(c[:, None], f, f[:, ::-1])
            h.put(v, back, mat, np.repeat(tint(mat, np.array(self.c)), 3, 0) if mat != "snow" else 0.5, uv if mat != "snow" else None, np.repeat(np.array(self.n), 3, 0), np.ones(k * 3) if mat == "snow" else None, wound=True)
