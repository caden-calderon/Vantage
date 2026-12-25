"""What hangs on walls and refrigerators. Paintings, prints and photographs are real pictures (tools/kit/prints.py), chosen here by kind so that no house has one twice while there is another; posters and most of the
children's drawings are our own flat pieces laid over each other, each corner in its own colour, from 30 to 200 triangles."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from kit import PLAIN, Mesh, Tint, srgb
from prints import ALBUMS, SHEETS, SNAPS, framed, hang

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


SNAPSHOTS = {
    "family": ("porch", "four", "sixties", "cake", "beach", "camp"), "portrait": ("mark14", "susan12", "nurse", "david13", "anna17", "soldier"), "wedding": ("wedding", "old_wedding"), "baby": ("baby",), "graduate": ("anna17",),
    "boy": ("mark7", "david9", "mark10", "david6"), "girl": ("susan8", "anna6", "susan5", "anna10"), "sisters": ("sixties", "susan12"), "old": ("old_wedding",), "sailor": ("soldier",),
}
PAINTINGS = {
    "landscape": ("autumn", "bridge", "barn"), "snow": ("snow",), "sea": ("lighthouse", "ship"), "boats": ("ship", "lighthouse"), "barn": ("barn",), "lighthouse": ("lighthouse",), "deer": ("snow",), "fruit": ("fruit",),
    "train": ("bridge",), "map": ("map",), "abstract": ("flowers",), "ducks": ("ducks",), "wreath": ("card",),
}
"""What a kind may turn out to be, on the two sheets of tools/kit/prints.py. Any name of theirs is a kind as well."""
STANDING, LYING = ("cardinal", "roses", "botanical", "stitch_house"), ("cottage", "skaters", "cows", "surf")
"""What hangs where a house has run out of its own photographs."""


def lay(sheet: str, name: str, w: float, h: float) -> tuple[float, float]:
    """The frame turned on its side if its picture wants that."""
    return (h, w) if (w < h) != (SHEETS[sheet][name].aspect < 1) and min(w, h) / max(w, h) < 0.95 else (w, h)


def choose(p: Mesh, kind: str, upright: bool, turn: float = 0.0) -> tuple[str, str, bool]:
    """Sheet, picture, and whether mirrored: one that this house does not have yet, if there is any. turn: 0 to 1, where in the list to begin."""
    if kind == "family" and upright:
        kind = "portrait"
    sheet = "snaps" if kind in SNAPSHOTS or kind in SNAPS else "prints"
    of = SNAPSHOTS.get(kind) or PAINTINGS.get(kind) or (kind,)
    if of[0] not in SHEETS[sheet]:
        raise ValueError(f"no picture called {kind}")
    first = int(turn * len(of)) % len(of)
    seen: list[str] = p.__dict__.setdefault("hung", [])
    if (kind in SNAPSHOTS or kind == "portrait" or kind not in SNAPS) and sheet == "snaps" and (own := [n for n in ALBUMS.get(p.__dict__.get("house", ""), []) if n[:8] != "instant_"]):  # these walls belong to somebody: their own people, or else a print
        often = 2 if len(own) > 3 else 1
        left = [n for n in own if seen.count(n) < often]
        name = min(left, key=lambda n: (seen.count(n), (SNAPS[n].aspect < 1) != upright)) if left else min(STANDING if upright else LYING, key=seen.count)
        seen.append(name)
        return ("snaps" if left else "prints"), name, seen.count(name) == 2 and bool(left)
    name = min(of[first:] + of[:first], key=seen.count)
    seen.append(name)
    return sheet, name, sheet == "snaps" and seen.count(name) % 2 == 0


def spend(kind: str, rng: Rng) -> float:
    """Draws from rng what the pictures once drawn here took from it, so that whatever a room scatters after them stays where it was. Gives a number from 0 to 1."""
    turn = float(rng.uniform())
    if kind in SNAPSHOTS:
        rng.integers(4), rng.integers(3)
        if kind in ("boy", "girl"):
            rng.integers(6), rng.integers(4)
        if kind == "girl":
            rng.integers(2)
    elif kind in ("map", "abstract"):
        rng.uniform(size=16 if kind == "map" else 4)
    return turn


def paint(p: Mesh, a: float, c: float, kind: str, rng: Rng, y: float = 0) -> None:
    """The picture itself, half sizes a and c, without a frame. kind: one of SNAPSHOTS or PAINTINGS, a name from tools/kit/prints.py, or a plain colour as #hex."""
    turn = spend(kind, rng)
    if kind.startswith("#"):
        return Easel(p, a, c, y).rect(-1, -1, 1, 1, kind)
    sheet, name, flip = choose(p, kind, c > a, turn)
    hang(p, sheet, name, 2 * a, 2 * c, y - 0.0008, flip)


def hung(p: Mesh, w: float, h: float, kind: str, rng: Rng, frame: str = "walnut", tint: Tint = PLAIN, border: float = 0.045) -> None:
    """The same in a moulded frame, w by h over all, at y 0; photographs and flower prints of some size with a card round them."""
    turn = spend(kind, rng)
    if kind.startswith("#") or not border:
        return paint(p, w / 2 - border, h / 2 - border, kind, rng, -0.01)
    sheet, name, flip = choose(p, kind, h > w, turn)
    if p.__dict__.get("house") and sheet == "snaps":
        w, h = lay(sheet, name, w, h)
    card = 0.1 * min(w, h) if min(w, h) > 0.27 and (sheet == "snaps" or name == "botanical") else 0
    framed(p, sheet, name, w, h, frame, tint, border, card, glass=sheet == "snaps", flip=flip)


def stood(p: Mesh, w: float, h: float, kind: str, rng: Rng, frame: str = "metal", tint: Tint = PLAIN, border: float = 0.016) -> None:
    """A small photograph standing on z 0, leaning back on its strut, middle of its lower edge at the origin."""
    sheet, name, flip = choose(p, kind, h > w, spend(kind, rng))
    if p.__dict__.get("house") and sheet == "snaps":
        w, h = lay(sheet, name, w, h)
    framed(p, sheet, name, w, h, frame, tint, border, glass=sheet == "snaps", stand=True, flip=flip)


def drawing(p: Mesh, a: float, c: float, kind: int, rng: Rng, y: float = 0) -> None:
    """By a child, in crayon, on typing paper. kind: 0 house, 1 tree, 2 everyone, 3 snowman, 4 everyone and one more, 5 sleigh over roofs, 6 the cat, 7 rainbow."""
    if kind in (0, 1):  # these two were really drawn
        return hang(p, "prints", ("crayon_house", "crayon_tree")[kind], 2 * a, 2 * c, y - 0.0008)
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
