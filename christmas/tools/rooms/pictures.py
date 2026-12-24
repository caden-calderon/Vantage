"""What hangs on walls and refrigerators: paintings, prints, photographs, posters, children's drawings. All our own, of nothing that exists: flat pieces laid over each other, each corner in its own colour,
so that skies fade and faces round. From 30 to 200 triangles; nobody comes nearer than the glass, but the camera zooms."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from kit import Mesh, Tint, srgb

Rng = np.random.Generator
Points = Sequence[tuple[float, float]]


def ink(s: str) -> Tint:
    return srgb(s, "paper")


class Easel:
    """A picture of half sizes a and c, painted from the back forward. Coordinates are halves of it, -1 to 1; round things stay round."""

    def __init__(self, p: Mesh, a: float, c: float, y: float = 0.0) -> None:
        self.p, self.a, self.c, self.y, self.n = p, a, c, y, 0

    def shape(self, points: Points, *dyes: str, k: float = 1.0) -> None:
        """dyes: one for all, two from the lowest corner to the highest, or one for each corner."""
        q = np.asarray(points, float)
        self.n += 1
        if len(dyes) == 1:
            t: object = tuple(min(1.0, v * k) for v in ink(dyes[0])[:3]) + (0.0,)
        elif len(dyes) == 2 and len(q) != 2:
            lo, hi = (np.array(ink(d)) for d in dyes)
            s = ((q[:, 1] - q[:, 1].min()) / max(np.ptp(q[:, 1]), 1e-9))[:, None]
            t = np.clip(lo * (1 - s) + hi * s, 0, 1)
        else:
            t = np.array([ink(d) for d in dyes])
        self.p.add(np.c_[q[:, 0] * self.a, np.full(len(q), self.y - 0.0008 * self.n), q[:, 1] * self.c], [range(len(q))], "paper", t)  # type: ignore[arg-type]

    def rect(self, u0: float, v0: float, u1: float, v1: float, *dyes: str) -> None:
        self.shape([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], *dyes)

    def disc(self, u: float, v: float, r: float, *dyes: str, sides: int = 10, tall: float = 1.0, turn: float = 0.0) -> None:
        """r in halves of its height."""
        self.shape([(u + r * self.c / self.a * math.cos(t), v + r * tall * math.sin(t)) for t in turn + np.arange(sides) / sides * 2 * math.pi], *dyes)

    def person(self, u: float, v: float, r: float, clothes: str, hair: str, skin: str = "#c8987a", cut: str = "short", foot: float = -1.0) -> None:
        """Head and shoulders, the middle of the face at (u, v), r its half height. cut: short, long, bald, curls, cap, veil, bonnet."""
        k = self.c / self.a
        x = lambda d: u + d * r * k
        dark = {"veil": "#d8d4cc"}.get(cut, hair)
        if cut in ("long", "veil"):
            self.shape([(x(-1.15), v - r * 1.7), (x(1.15), v - r * 1.7), (x(1.2), v + r * 0.2), (x(0.7), v + r * 1.15), (x(-0.7), v + r * 1.15), (x(-1.2), v + r * 0.2)], dark)
        elif cut == "curls":
            self.disc(u, v + r * 0.25, r * 1.25, dark)
        self.shape([(x(-2.1), foot), (x(2.1), foot), (x(1.95), v - r * 2.1), (x(1.2), v - r * 1.5), (x(0.4), v - r * 1.25), (x(-0.4), v - r * 1.25), (x(-1.2), v - r * 1.5), (x(-1.95), v - r * 2.1)], clothes)
        self.shape([(x(-0.38), v - r * 1.45), (x(0.38), v - r * 1.45), (x(0.36), v - r * 0.6), (x(-0.36), v - r * 0.6)], skin, k=0.75)
        self.disc(u, v, r, skin, sides=10, tall=1.0)
        if cut in ("short", "long", "veil", "curls"):
            self.shape([(x(-1.0), v + r * 0.2), (x(-0.6), v + r * 0.62), (x(0.35), v + r * 0.7), (x(1.0), v + r * 0.15), (x(0.95), v + r * 0.8), (x(0.4), v + r * 1.18), (x(-0.4), v + r * 1.18), (x(-0.95), v + r * 0.8)], hair)
        elif cut == "cap":
            self.shape([(x(-0.95), v + r * 0.5), (x(0.95), v + r * 0.5), (x(0.9), v + r * 0.95), (x(-0.9), v + r * 0.95)], clothes)
            self.shape([(x(-1.7), v + r * 1.1), (x(0), v + r * 0.75), (x(1.7), v + r * 1.1), (x(0), v + r * 1.45)], clothes, k=1.4)
        elif cut == "bonnet":
            self.disc(u, v + r * 0.75, r * 0.85, hair, tall=0.6)
        for s in (-1, 1):
            self.shape([(x(s * 0.36 - 0.1), v + r * 0.02), (x(s * 0.36 + 0.1), v + r * 0.02), (x(s * 0.36 + 0.1), v + r * 0.17), (x(s * 0.36 - 0.1), v + r * 0.17)], "#2a1c16")
        self.shape([(x(-0.3), v - r * 0.42), (x(0.0), v - r * 0.55), (x(0.3), v - r * 0.42), (x(0.0), v - r * 0.46)], "#8a4038")

    def fir(self, u: float, v: float, tall: float, low: str, high: str, tiers: int = 3) -> None:
        k = self.c / self.a
        for i in range(tiers):
            z, w = v + tall * (0.12 + 0.27 * i), tall * (0.3 - 0.075 * i) * k
            self.shape([(u - w, z), (u, z + tall * 0.05), (u + w, z), (u, z + tall * 0.4)], low, low, low, high)

    def house(self, u: float, v: float, s: float, wall: str, roof: str, light: str = "#e8b050") -> None:
        k = self.c / self.a
        w = s * k
        self.rect(u - w, v, u + w, v + s, wall)
        self.shape([(u - w * 1.2, v + s), (u + w * 1.2, v + s), (u + w * 0.75, v + s * 1.7), (u - w * 0.75, v + s * 1.7)], roof)
        self.rect(u + w * 0.45, v + s * 1.5, u + w * 0.65, v + s * 2.0, wall)
        for d in (-0.55, 0.5):
            self.rect(u + w * (d - 0.17), v + s * 0.4, u + w * (d + 0.17), v + s * 0.75, light)
        self.rect(u - w * 0.16, v, u + w * 0.14, v + s * 0.6, "#3a2418")


PEOPLE = ("family", "wedding", "baby", "graduate", "boy", "girl", "old", "sailor", "sisters")
VIEWS = ("landscape", "snow", "sea", "barn", "lighthouse", "deer", "fruit", "train", "map", "abstract", "boats", "ducks")


def paint(p: Mesh, a: float, c: float, kind: str, rng: Rng, y: float = 0) -> None:
    """The picture itself, half sizes a and c. kind: one of PEOPLE or VIEWS, or a plain colour as #hex."""
    e = Easel(p, a, c, y)
    wob = float(rng.uniform(-0.08, 0.08))
    if kind.startswith("#"):
        return e.rect(-1, -1, 1, 1, kind)
    if kind == "wreath":
        kind = "snow"
    if kind in PEOPLE:
        ground, high = (("#4a3c34", "#8a745c"), ("#3a4654", "#7488a0"), ("#5a4a3c", "#a08c6c"), ("#2e3a34", "#5f7466"))[int(rng.integers(4))]
        e.rect(-1, -1, 1, 1, ground, high)
        tone = ("#c8987a", "#d0a488", "#b98a68")[int(rng.integers(3))]
        jumpers = ("#24344f", "#7a2a2a", "#3c5a3e", "#8a6a34", "#5a3a5a", "#b0a48c")
        pick = lambda: jumpers[int(rng.integers(6))]
        if kind == "family":  # best jumpers, one of them not looking
            e.person(-0.42, 0.34, 0.21, "#24344f", "#2a1c12", tone)
            e.person(0.4, 0.28, 0.2, "#7a2a2a", "#6a4424", tone, "long")
            e.person(0.02, -0.28, 0.18, "#3c5a3e", "#8a6030", tone)
        elif kind == "sisters":
            e.person(-0.36, 0.1, 0.24, "#8a3a48", "#4a2a18", tone, "long")
            e.person(0.38, -0.1, 0.22, "#8a3a48", "#4a2a18", tone, "curls")
        elif kind == "wedding":
            e.person(-0.3, 0.3, 0.22, "#17181c", "#2a1c12", tone)
            e.shape([(-0.36, -1), (-0.24, -1), (-0.22, -0.02), (-0.38, -0.02)], "#d8d4cc")
            e.person(0.32, 0.12, 0.21, "#e0dcd2", "#5a3420", tone, "veil")
            for i in range(5):
                e.disc(0.06 + 0.09 * (i % 3), -0.72 + 0.12 * (i // 3), 0.09, ("#c87a80", "#e0d0c8", "#a83a40")[i % 3], sides=6)
        elif kind == "baby":
            e.disc(0, -0.75, 0.75, "#c8bca4", "#e0d8c8", tall=0.55)
            e.person(0, 0.05, 0.4, "#d8c8b8", "#c8b8d0", "#d8a890", "bonnet")
        elif kind == "graduate":
            e.person(0, 0.18, 0.32, "#1c2434", "#3a2418", tone, "cap")
        elif kind == "sailor":
            e.person(0, 0.12, 0.33, "#1a2438", "#3a2a1c", tone, "bald")
            e.shape([(-0.42, 0.46), (0.42, 0.46), (0.5, 0.66), (-0.5, 0.66)], "#d8d4c8")
            e.shape([(-0.3, -1), (0.3, -1), (0.34, -0.36), (0.0, -0.8), (-0.34, -0.36)], "#d8d4c8")
        elif kind == "old":
            e.person(-0.34, 0.2, 0.25, "#4a4438", "#b8b4ac", tone, "bald")
            e.person(0.38, 0.05, 0.24, "#5a4a68", "#c8c4bc", tone, "curls")
        else:
            e.person(0.02, 0.1, 0.36, pick(), ("#2a1c12", "#6a4424", "#a87a3c", "#8a3a1c")[int(rng.integers(4))], tone, "short" if kind == "boy" else ("long", "curls")[int(rng.integers(2))])
        return None
    if kind == "landscape":
        e.rect(-1, -1, 1, 1, "#e0cc98", "#6f8a98")
        for u, v, r in ((-0.5, 0.66, 0.1), (-0.34, 0.7, 0.13), (-0.16, 0.65, 0.09), (0.55, 0.78, 0.09), (0.7, 0.75, 0.07)):
            e.disc(u, v, r, "#e8dcc0", tall=0.55, sides=8)
        e.shape([(-1, -1), (1, -1), (1, 0.24), (0.72, 0.4 + wob), (0.3, 0.2), (-0.2, 0.5 - wob), (-0.62, 0.22), (-1, 0.36)], "#59694e", "#8a9a8a")
        e.shape([(-1, -1), (1, -1), (1, -0.02), (0.5, 0.14), (-0.1, -0.02), (-0.6, 0.1), (-1, 0.0)], "#4a5a30", "#7a8248")
        e.shape([(-1, -1), (1, -1), (1, -0.42), (0.3, -0.18), (-0.4, -0.34), (-1, -0.2)], "#3a4020", "#656a34")
        e.shape([(-0.12, -1), (0.42, -1), (0.18, -0.52), (0.32, -0.26), (0.22, -0.1), (0.12, -0.1), (0.16, -0.28), (-0.02, -0.55)], "#8aa0a0", "#d8d0a8")
        e.house(0.6, -0.36, 0.17, "#8a3a28", "#4a3a30")
        for u, v, r in ((-0.72, -0.12, 0.26), (-0.86, -0.02, 0.2), (-0.56, 0.0, 0.2), (0.88, -0.1, 0.17)):
            e.rect(u - 0.012, v - r * 1.4, u + 0.012, v, "#3a2a1c")
            e.disc(u, v + r * 0.4, r, "#2c3c1c", "#5a6a30", sides=8)
        for u in np.linspace(-0.5, -0.18, 4):
            e.rect(u, -0.72, u + 0.012, -0.55, "#c8b890")
        return None
    if kind in ("snow", "deer"):
        e.rect(-1, -1, 1, 1, "#d0a89c" if kind == "snow" else "#8a94b0", "#34446e")
        e.disc(0.56, 0.66, 0.1, "#f0e4c0")
        e.shape([(-1, -1), (1, -1), (1, 0.12), (0.6, 0.38 + wob), (0.15, 0.1), (-0.35, 0.44 - wob), (-0.75, 0.16), (-1, 0.3)], "#7a8cac", "#aab4c8")
        e.shape([(-1, -1), (1, -1), (1, -0.3), (0.3, -0.1), (-0.4, -0.28), (-1, -0.12)], "#a8b4cc", "#dce0e8")
        for u, v, t in ((-0.76, -0.5, 0.95), (-0.54, -0.42, 0.7), (-0.92, -0.36, 0.66), (0.86, -0.46, 0.85), (0.72, -0.3, 0.5)):
            e.fir(u, v, t, "#24383a", "#5a7478")
        if kind == "snow":
            e.shape([(-0.16, -1), (0.36, -1), (0.2, -0.5), (0.36, -0.24), (0.28, -0.24), (0.08, -0.54)], "#8496b8", "#c8d0e0")
            e.house(0.34, -0.28, 0.2, "#6a3828", "#e4e8f0")
        else:  # a stag at the edge of the wood
            b = "#3a2618"
            e.shape([(-0.2, -0.32), (0.24, -0.32), (0.3, -0.06), (0.1, -0.04), (-0.18, -0.06)], b)
            e.shape([(-0.2, -0.16), (-0.1, -0.06), (-0.2, 0.22), (-0.31, 0.18)], b)
            e.shape([(-0.2, 0.3), (-0.31, 0.3), (-0.46, 0.14), (-0.42, 0.1), (-0.22, 0.14)], b)
            for u in (-0.17, -0.08, 0.13, 0.21):
                e.rect(u, -0.72, u + 0.025, -0.3, b)
            for s, w in ((-1, 0.02), (1, 0.0)):
                for f0, f1 in (((-0.25, 0.28), (-0.25 + s * 0.13, 0.62)), ((-0.25 + s * 0.06, 0.44), (-0.25 + s * 0.2, 0.5)), ((-0.25 + s * 0.1, 0.55), (-0.25 + s * 0.02, 0.68))):
                    e.shape([f0, (f0[0] + 0.02, f0[1]), (f1[0] + 0.01, f1[1]), f1] if s > 0 else [f0, (f0[0] + 0.02, f0[1]), (f1[0] + 0.015, f1[1]), f1], "#8a7a60")
        return None
    if kind in ("sea", "boats"):
        e.rect(-1, -1, 1, 1, "#e8cc98", "#5f86a0")
        e.disc(-0.45, 0.24, 0.13, "#f0dca0")
        e.shape([(-1, -1), (1, -1), (1, 0.02), (-1, 0.02)], "#2c5a6c", "#7aa0a4")
        for u, v, w in ((-0.62, -0.1, 0.3), (-0.4, -0.2, 0.2), (0.4, -0.26, 0.34), (-0.2, -0.34, 0.3), (0.7, -0.12, 0.2)):
            e.shape([(u - w, v), (u + w, v), (u + w * 0.6, v + 0.02), (u - w * 0.6, v + 0.02)], "#c8d0b8")
        for u, v, k in (((0.1, -0.08, 1.0),) if kind == "sea" else ((0.35, -0.06, 0.7), (-0.35, -0.2, 0.9), (0.72, 0.0, 0.4))):
            f = lambda q, u=u, v=v, k=k: [(u + x * k, v + z * k) for x, z in q]
            e.shape(f([(-0.24, -0.1), (0.2, -0.1), (0.32, 0.05), (-0.3, 0.05)]), "#4a2a1c")
            e.shape(f([(0.02, 0.08), (0.3, 0.1), (0.04, 0.78)]), "#c8b898", "#f0e8d4")
            e.shape(f([(0.0, 0.08), (0.0, 0.66), (-0.24, 0.1)]), "#b0a488", "#dcd2bc")
        if kind == "sea":
            e.shape([(-1, -1), (1, -1), (1, -0.78), (0.2, -0.64), (-1, -0.44)], "#a88c5c", "#d8c498")
        for u, v in ((-0.6, 0.62), (-0.42, 0.7), (0.62, 0.56)):
            e.shape([(u - 0.09, v + 0.03), (u, v), (u + 0.09, v + 0.04), (u, v + 0.022)], "#e8e4d8")
        return None
    if kind == "barn":
        e.rect(-1, -1, 1, 1, "#e0a868", "#7a7a94")
        e.shape([(-1, -1), (1, -1), (1, -0.1), (0.2, 0.0), (-1, -0.12)], "#8a6a2c", "#c8a04c")
        e.rect(-0.5, -0.35, 0.3, 0.2, "#7a2a20")
        e.shape([(-0.56, 0.2), (0.36, 0.2), (0.2, 0.52), (-0.1, 0.68), (-0.4, 0.52)], "#4a4440")
        e.rect(-0.22, -0.35, 0.04, 0.0, "#2a1814")
        for s in (((-0.22, -0.35), (0.04, 0.0)), ((0.04, -0.35), (-0.22, 0.0))):
            (u0, v0), (u1, v1) = s
            e.shape([(u0, v0), (u0 + 0.03, v0), (u1 + 0.015, v1), (u1 - 0.015, v1)] if u1 > u0 else [(u0 - 0.03, v0), (u0, v0), (u1 + 0.015, v1), (u1 - 0.015, v1)], "#d8ccb8")
        e.shape([(0.45, -0.3), (0.72, -0.3), (0.72, 0.48), (0.585, 0.62), (0.45, 0.48)], "#8a8c8c", "#c0c0b8")
        for i in range(7):
            e.shape([(-1 + i * 0.3, -1), (-0.94 + i * 0.3, -1), (-0.55 + i * 0.16, -0.4), (-0.57 + i * 0.16, -0.4)], "#6a4c1c")
        return None
    if kind == "lighthouse":
        e.rect(-1, -1, 1, 1, "#c0b0b4", "#2a3a5c")
        e.shape([(-1, -1), (1, -1), (1, -0.3), (-1, -0.3)], "#1c3a4c", "#4a7080")
        e.shape([(-0.1, -1), (1, -1), (1, -0.28), (0.4, -0.16), (0.1, -0.34)], "#3a3430", "#6a6050")
        e.shape([(0.22, 0.46), (-1, 0.72), (-1, 0.24)], "#f0dc98")
        for i in range(5):
            lo, hi = -0.2 + 0.13 * i, -0.2 + 0.13 * (i + 1)
            w0, w1 = 0.13 - 0.012 * i, 0.13 - 0.012 * (i + 1)
            e.shape([(0.32 - w0, lo), (0.32 + w0, lo), (0.32 + w1, hi), (0.32 - w1, hi)], "#a83028" if i % 2 else "#e4e0d4")
        e.rect(0.25, 0.45, 0.39, 0.6, "#f8e8b0")
        e.shape([(0.22, 0.6), (0.42, 0.6), (0.32, 0.74)], "#7a2a20")
        return None
    if kind == "fruit":
        e.rect(-1, -1, 1, 1, "#4a3424", "#8a7450")
        e.rect(-1, -1, 1, -0.4, "#6a4a2c", "#a88450")
        for u, v, r, d0, d1 in ((-0.3, -0.05, 0.24, "#7a1c18", "#c04a30"), (0.05, 0.05, 0.24, "#a86a1c", "#e0a840"), (0.36, -0.06, 0.22, "#4a6a24", "#98a848")):
            e.disc(u, v, r, d0, d1, sides=12)
        for i in range(7):
            e.disc(0.52 + 0.08 * (i % 3), -0.12 - 0.1 * (i // 3), 0.075, "#3a1c3c", "#7a4a7a", sides=7)
        e.shape([(-0.62, -0.1), (0.62, -0.1), (0.4, -0.52), (0.18, -0.62), (-0.18, -0.62), (-0.4, -0.52)], "#c8c4b4", "#8aa0b8")
        return None
    if kind == "train":
        e.rect(-1, -1, 1, 1, "#d8c49c", "#7a8c98")
        for i in range(6):
            e.disc(-0.28 - 0.14 * i, 0.5 + 0.06 * math.sin(i * 2), 0.14 + 0.03 * i, "#c8c0b4", "#f0ece0", sides=8, tall=0.7)
        e.rect(-1, -1, 1, -0.45, "#4a4030", "#7a7048")
        e.rect(-0.35, -0.2, 0.45, 0.14, "#1c2420", "#4a5a54")
        e.rect(0.28, -0.2, 0.62, 0.42, "#1c2c24", "#3a5044")
        e.rect(0.36, 0.14, 0.54, 0.34, "#d8a850")
        e.shape([(-0.3, 0.12), (-0.18, 0.12), (-0.14, 0.36), (-0.34, 0.36)], "#17181a")
        e.shape([(-0.6, -0.42), (-0.35, -0.42), (-0.35, -0.15)], "#8a2420")
        for u, r in ((-0.22, 0.12), (0.04, 0.17), (0.3, 0.17), (0.54, 0.12)):
            e.disc(u, -0.42 + r, r, "#8a2420", sides=10)
            e.disc(u, -0.42 + r, r * 0.35, "#c8a040", sides=6)
        e.rect(-1, -0.47, 1, -0.42, "#a8a498")
        e.rect(0.66, -0.3, 1, 0.24, "#6a2a20", "#8a4030")
        return None
    if kind == "map":
        e.rect(-1, -1, 1, 1, "#c8c4a0", "#d8d4b4")
        for pts, d in (([(-0.9, -0.7), (-0.2, -0.85), (0.1, -0.3), (-0.3, 0.3), (-0.85, 0.2)], "#b8b078"), ([(0.0, -0.9), (0.9, -0.8), (0.85, 0.0), (0.3, 0.1), (0.1, -0.3)], "#a8b48c"), ([(-0.8, 0.3), (-0.3, 0.32), (0.25, 0.12), (0.88, 0.05), (0.8, 0.85), (-0.7, 0.9)], "#c8a888")):
            e.shape(pts, d)
        for i in range(4):
            u0, v0, u1, v1 = (float(q) for q in rng.uniform(-0.8, 0.8, 4))
            d = np.array([v1 - v0, u0 - u1]) / max(math.hypot(u1 - u0, v1 - v0), 1e-6) * 0.012
            e.shape([(u0 + d[0], v0 + d[1]), (u0 - d[0], v0 - d[1]), (u1 - d[0], v1 - d[1]), (u1 + d[0], v1 + d[1])], ("#a83028", "#2f5a80")[i % 2])
            e.shape([(u0 - d[0], v0 - d[1]), (u0 + d[0], v0 + d[1]), (u1 + d[0], v1 + d[1]), (u1 - d[0], v1 - d[1])], ("#a83028", "#2f5a80")[i % 2])
        return None
    if kind == "ducks":
        e.rect(-1, -1, 1, 1, "#d8c8a0", "#a8b0a0")
        e.rect(-1, -1, 1, -0.35, "#4a6a5c", "#8aa088")
        for u, v, k in ((-0.45, -0.2, 1.0), (0.3, -0.35, 1.15)):
            f = lambda q, u=u, v=v, k=k: [(u + x * k, v + z * k) for x, z in q]
            e.shape(f([(-0.28, 0.0), (0.2, -0.04), (0.3, 0.12), (0.05, 0.2), (-0.2, 0.18), (-0.36, 0.22)]), "#5a4430", "#a89878")
            e.shape(f([(0.14, 0.1), (0.28, 0.1), (0.3, 0.3), (0.18, 0.32)]), "#d8d0c0")
            e.disc(u + 0.25 * k, v + 0.38 * k, 0.11 * k, "#1c4a34", "#3a7a54")
            e.shape(f([(0.32, 0.33), (0.46, 0.33), (0.33, 0.4)]), "#c89830")
        for i in range(5):
            e.shape([(-0.95 + 0.06 * i, -0.6), (-0.93 + 0.06 * i, -0.6), (-0.9 + 0.08 * i, 0.5 - 0.1 * (i % 3))], "#5a6a34")
        return None
    # abstract: what hung over every sofa from the catalogue
    e.rect(-1, -1, 1, 1, "#c8b8a0", "#d8ccb8")
    for i, d in enumerate(("#8a3a48", "#4a6a70", "#c89a58", "#5a3a4a")):
        u, v = -0.6 + 0.4 * i, float(rng.uniform(-0.4, 0.4))
        e.shape([(u - 0.35, v - 0.4), (u + 0.2, v - 0.55), (u + 0.35, v + 0.3), (u - 0.15, v + 0.5)], d, "#d8b8a0")
    e.shape([(-0.9, -0.2), (0.9, 0.1), (0.9, 0.14), (-0.9, -0.14)], "#a8843c")
    return None


def drawing(p: Mesh, a: float, c: float, kind: int, rng: Rng, y: float = 0) -> None:
    """By a child, in crayon, on typing paper. kind: 0 house, 1 tree, 2 everyone, 3 snowman, 4 everyone and one more, 5 sleigh over roofs, 6 the cat, 7 rainbow."""
    e = Easel(p, a, c, y)
    e.rect(-1, -1, 1, 1, "#ece6d6")

    def line(u0: float, v0: float, u1: float, v1: float, dye: str, w: float = 0.035) -> None:
        d = np.array([v1 - v0, u0 - u1]) / max(math.hypot(u1 - u0, v1 - v0), 1e-6) * w / 2
        e.shape([(u0 + d[0], v0 + d[1]), (u1 + d[0], v1 + d[1]), (u1 - d[0], v1 - d[1]), (u0 - d[0], v0 - d[1])], dye)

    def stick(u: float, v: float, tall: float, dye: str, hair: str = "#5a3420") -> None:
        k = c / a
        e.shape([(u - tall * 0.16 * k, v + tall * 0.25), (u + tall * 0.16 * k, v + tall * 0.25), (u + tall * 0.05 * k, v + tall * 0.68), (u - tall * 0.05 * k, v + tall * 0.68)], dye)
        for s in (-1, 1):
            line(u + s * tall * 0.07 * k, v, u + s * tall * 0.05 * k, v + tall * 0.27, "#30281c", 0.03)
            line(u, v + tall * 0.58, u + s * tall * 0.26 * k, v + tall * (0.46 if s > 0 else 0.7), "#30281c", 0.03)
        e.disc(u, v + tall * 0.84, tall * 0.17, "#e0b090", sides=8)
        e.shape([(u - tall * 0.17 * k, v + tall * 0.88), (u + tall * 0.17 * k, v + tall * 0.88), (u + tall * 0.1 * k, v + tall * 1.04), (u - tall * 0.12 * k, v + tall * 1.03)], hair)

    if kind in (0, 5):
        e.rect(-1, -1, 1, -0.62, "#4a8a3a" if kind == 0 else "#c8d4e0")
        if kind == 5:
            e.rect(-1, -0.62, 1, 1, "#3a5a98")
        for u, s in ((-0.1, 0.55),) if kind == 0 else ((-0.6, 0.36), (0.1, 0.4), (0.7, 0.3)):
            e.rect(u - s * 0.55, -0.68, u + s * 0.5, -0.68 + s, "#b83a2a" if kind == 0 else "#a86a3a")
            e.shape([(u - s * 0.75, -0.68 + s), (u + s * 0.7, -0.68 + s), (u - 0.02, -0.68 + s * 1.8)], "#5a3420")
            e.rect(u - s * 0.12, -0.68, u + s * 0.12, -0.68 + s * 0.45, "#30508a")
            e.rect(u + s * 0.2, -0.68 + s * 0.5, u + s * 0.42, -0.68 + s * 0.75, "#e0c040")
        if kind == 0:
            e.disc(0.72, 0.7, 0.2, "#e0b820")
            for q in np.arange(8) * 0.785:
                line(0.72 + 0.17 * math.cos(q), 0.7 + 0.25 * math.sin(q), 0.72 + 0.26 * math.cos(q), 0.7 + 0.38 * math.sin(q), "#e0b820")
        else:
            e.shape([(0.2, 0.42), (0.6, 0.42), (0.7, 0.62), (0.55, 0.55), (0.24, 0.56), (0.14, 0.66)], "#b82a28")
            for i in range(3):
                u = -0.1 - 0.26 * i
                e.shape([(u - 0.1, 0.46 + 0.04 * i), (u + 0.08, 0.46 + 0.04 * i), (u + 0.08, 0.56 + 0.04 * i), (u - 0.1, 0.56 + 0.04 * i)], "#7a4a28")
                line(u - 0.1, 0.54 + 0.04 * i, u - 0.16, 0.7 + 0.04 * i, "#7a4a28")
                for s in (-0.07, 0.05):
                    line(u + s, 0.46 + 0.04 * i, u + s - 0.03, 0.34 + 0.04 * i, "#7a4a28")
                e.disc(u - 0.18, 0.72 + 0.04 * i, 0.035, "#c02020" if i == 2 else "#30281c", sides=5)
    elif kind == 1:
        for i in range(3):
            w = 0.66 - 0.17 * i
            e.shape([(-w, -0.62 + 0.4 * i), (w, -0.62 + 0.4 * i), (0.02, 0.0 + 0.42 * i)], "#2f7a3a")
        e.rect(-0.11, -0.9, 0.11, -0.62, "#5a3420")
        for i in range(9):
            e.disc(-0.36 + 0.09 * ((i * 5) % 9), -0.5 + 0.12 * i * 0.9, 0.06, ("#c02020", "#2050a0", "#d8a020")[i % 3], sides=6)
        e.disc(0.02, 0.86, 0.11, "#e0c020", sides=5, turn=0.3)
    elif kind in (2, 4):
        e.rect(-1, -1, 1, -0.75, "#4a8a3a")
        for i, (dye, tall, hair) in enumerate((("#2050a0", 1.3, "#3a2418"), ("#b03060", 1.2, "#a87a3c"), ("#20803a", 0.85, "#5a3420"), ("#c87020", 0.66, "#5a3420"))):
            stick(-0.74 + 0.4 * i, -0.8, tall, dye, hair)
        if kind == 4:  # taller than the rest, off to the side, drawn in one colour and without a face
            stick(0.86, -0.8, 1.5, "#4a4a55", "#4a4a55")
    elif kind == 3:
        e.rect(-1, -1, 1, 1, "#5a80a8")
        e.rect(-1, -1, 1, -0.6, "#ece8e0")
        for r, v in ((0.44, -0.38), (0.3, 0.2), (0.2, 0.6)):
            e.disc(0, v, r, "#f0ece4", sides=10)
        e.rect(-0.2, 0.74, 0.2, 0.8, "#201c20")
        e.rect(-0.12, 0.8, 0.12, 0.96, "#201c20")
        e.shape([(0.0, 0.58), (0.24, 0.55), (0.0, 0.64)], "#e07a20")
        line(-0.2, 0.25, -0.6, 0.5, "#5a3420")
        line(0.2, 0.25, 0.6, 0.45, "#5a3420")
        e.rect(-0.22, 0.4, 0.22, 0.48, "#c02828")
    elif kind == 6:
        e.disc(-0.05, -0.3, 0.42, "#c87828", tall=0.8)
        e.disc(0.36, 0.2, 0.28, "#c87828")
        for s in (0.24, 0.48):
            e.shape([(s - 0.1, 0.4), (s + 0.1, 0.4), (s, 0.66)], "#c87828")
        line(-0.4, -0.2, -0.78, 0.4, "#c87828", 0.09)
        for s in (-0.3, -0.1, 0.12, 0.26):
            line(s, -0.55, s, -0.86, "#c87828", 0.07)
        for s in (0.28, 0.44):
            e.disc(s, 0.24, 0.045, "#20803a", sides=6)
    else:
        for i, dye in enumerate(("#c02828", "#d87820", "#d8b820", "#2f8a3a", "#2858a8", "#6a3a8a")):
            r0, r1 = 0.95 - 0.09 * i, 0.86 - 0.09 * i
            q = np.linspace(0, math.pi, 9)
            e.shape([(r0 * math.cos(t), -0.55 + 1.3 * r0 * math.sin(t)) for t in q] + [(r1 * math.cos(t), -0.55 + 1.3 * r1 * math.sin(t)) for t in q[::-1]], dye)
        e.rect(-1, -1, 1, -0.55, "#4a8a3a")


def poster(p: Mesh, a: float, c: float, kind: str, rng: Rng, y: float = 0) -> None:
    """For a boy of fifteen, of no band and no film there ever was. kind: eclipse, wave, guitar, car, storm, peaks."""
    e = Easel(p, a, c, y)
    if kind == "eclipse":
        e.rect(-1, -1, 1, 1, "#1c0c14", "#0c0c14")
        for r, d in ((0.62, "#4a1c14"), (0.54, "#a84a1c"), (0.49, "#f0b050")):
            e.disc(0, 0.15, r, d, sides=20)
        e.disc(0.03, 0.17, 0.45, "#0a080c", sides=20)
        e.rect(-0.8, -0.82, 0.8, -0.72, "#d8d0c0")
        e.rect(-0.5, -0.66, 0.5, -0.62, "#a84a1c")
    elif kind == "wave":
        e.rect(-1, -1, 1, 1, "#e0a060", "#d8584a")
        e.disc(0.3, 0.3, 0.3, "#f0dc98", sides=16)
        for i in range(4):
            e.shape([(-1, -1), (1, -1), *[(u, -0.62 + 0.0 + (0.24 - 0.2 * i) + 0.09 * math.sin(u * 5 + i * 1.7)) for u in np.linspace(1, -1, 9)]], ("#2a5a78", "#1f4a68", "#163a56", "#0e2a42")[i])
    elif kind == "guitar":
        e.rect(-1, -1, 1, 1, "#8a1c1c", "#d8782a")
        e.shape([(-0.5, -0.75), (0.1, -0.9), (0.42, -0.55), (0.16, -0.3), (0.34, -0.02), (0.05, 0.0), (-0.12, -0.14), (-0.5, -0.02), (-0.36, -0.36)], "#17141a")
        e.shape([(-0.02, -0.25), (0.07, -0.29), (0.55, 0.72), (0.46, 0.76)], "#c8a060")
        e.shape([(0.44, 0.74), (0.58, 0.68), (0.7, 0.9), (0.56, 0.95)], "#17141a")
        for q in (-0.5, -0.38):
            e.shape([(-0.24, q), (0.12, q - 0.1), (0.13, q - 0.07), (-0.23, q + 0.03)], "#d8d4cc")
    elif kind == "car":
        e.rect(-1, -1, 1, 1, "#e07848", "#3a2458")
        e.disc(0, 0.05, 0.42, "#f0c060", sides=16)
        e.rect(-1, -1, 1, -0.1, "#1c1428", "#4a2c58")
        e.shape([(-0.8, -0.5), (0.8, -0.5), (0.86, -0.3), (0.5, -0.24), (0.24, -0.02), (-0.28, -0.02), (-0.5, -0.24), (-0.86, -0.3)], "#a81c1c", "#e04a30")
        e.shape([(-0.38, -0.24), (0.36, -0.24), (0.2, -0.07), (-0.24, -0.07)], "#17202c")
        for u in (-0.5, 0.5):
            e.disc(u, -0.5, 0.15, "#0c0c10", sides=12)
            e.disc(u, -0.5, 0.07, "#a8a8a8", sides=8)
    elif kind == "storm":
        e.rect(-1, -1, 1, 1, "#3a4468", "#0e1020")
        for u, v, r in ((-0.5, 0.6, 0.3), (0.0, 0.7, 0.34), (0.5, 0.62, 0.3)):
            e.disc(u, v, r, "#2c3048", "#5a6080", tall=0.6)
        e.shape([(0.05, 0.5), (-0.3, -0.1), (-0.04, -0.06), (-0.22, -0.7), (0.3, 0.08), (0.04, 0.06), (0.28, 0.5)], "#f0ecd8")
        e.shape([(-1, -1), (1, -1), (1, -0.72), (0.4, -0.62), (-0.3, -0.74), (-1, -0.6)], "#0a0c14")
    else:
        e.rect(-1, -1, 1, 1, "#e0b0a0", "#3a5a8a")
        for i, d in enumerate((("#7a84a8", "#c8c8d8"), ("#46547a", "#8a94b4"), ("#1f2c44", "#46547a"))):
            e.shape([(-1, -1), (1, -1), *[(u, 0.32 - 0.4 * i + (0.34 if k % 2 else 0.0) * (1 - 0.2 * i) + 0.05 * math.sin(k * 2.2 + i)) for k, u in enumerate(np.linspace(1, -1, 8))]], *d)
