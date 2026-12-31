"""What twenty people leave about in four hours: glasses with their ribbons, plates, napkins, hats, paper, chains. It comes last into every room and looks for itself where something can be put down: a level place, free above and around, not in the way.
Heights over the house's floor."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from forms import soft
from kit import Asset, Mesh, srgb
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from paplan import CEIL, FLOOR
from pathings import (
    GUESTS,
    KINDS,
    chain,
    crown,
    glass,
    milk_bottle,
    napkin,
    streamer,
    tints,
    wire_carrier,
)
from things import at, ball, dim

Spot = tuple[float, float, float]
Box = tuple[float, float, float, float]
LIPS = srgb("#a3172c", "glaze")


class Free:
    """The rooms as they stand, to be asked where there is room."""

    def __init__(self, p: Mesh, seed: int) -> None:
        self.tree = BVHTree.FromPolygons(np.vstack(p.verts).tolist(), [list(map(int, f)) for f in p.faces])
        self.own = np.random.default_rng(seed)
        self.taken: list[tuple[float, float, float, float]] = []

    def level(self, x: float, y: float, top: float, r: float, tall: float, low: float) -> float | None:
        """The height at which something of this size can stand there, looking down from `top`; not under `low`."""
        zs = []
        for k in range(9):
            q, s = k * math.pi / 4, 0.0 if k == 8 else r
            hit = self.tree.ray_cast(Vector((x + s * math.cos(q), y + s * math.sin(q), top + FLOOR)), Vector((0, 0, -1)), top - low + 0.02)[0]
            if hit is None:
                return None
            zs.append(hit.z)
        if max(zs) - min(zs) > 0.004:
            return None
        z = max(zs)
        for k in range(8):  # nothing beside it, at two heights
            for h in (0.012, tall * 0.5, tall * 0.95):
                d = Vector((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0))
                if self.tree.ray_cast(Vector((x, y, z + h)), d, r + 0.012)[0] is not None:
                    return None
        return z - FLOOR

    def find(self, box: Box, top: float, n: int, r: float = 0.042, tall: float = 0.15, low: float = 0.0, apart: float = 0.02) -> list[Spot]:
        out: list[Spot] = []
        for _ in range(n * 60):
            if len(out) == n:
                break
            x, y = float(self.own.uniform(box[0], box[2])), float(self.own.uniform(box[1], box[3]))
            if any(math.hypot(x - a, y - b) < r + s + apart for a, b, _z, s in self.taken):
                continue
            if (z := self.level(x, y, top, r, tall, low)) is not None and z >= low - 0.004:
                out.append((x, y, z + 0.0006))
                self.taken.append((x, y, z, r))
        return out


def lipstick(p: Mesh, kind: str, turn: float) -> None:
    """Where she drank: two lips on the rim, more in the middle than at the ends."""
    r, z = KINDS[kind][0][-1]
    t = np.linspace(-0.30, 0.30, 9)
    for z0, h in ((z - 0.0015, 0.0055), (z - 0.0085, 0.0062)):
        k = np.sqrt(np.clip(1 - (t / 0.31) ** 2, 0, 1))
        rr = r + 0.0008
        up = np.c_[rr * np.cos(t + turn), rr * np.sin(t + turn), z0 - 0.0002 * k]
        dn = np.c_[rr * np.cos(t + turn), rr * np.sin(t + turn), z0 - h * k]
        p.add(np.vstack([dn, up]), [(i, i + 1, 10 + i, 9 + i) for i in range(8)], "glaze", LIPS, smooth=True)


def drinks(p: Mesh, spots: Sequence[Spot], seed: int, kissed: int = -1) -> None:
    own = np.random.default_rng(seed)
    for i, (x, y, z) in enumerate(spots):
        kind = ("rocks", "tall", "wine", "rocks", "coupe", "rocks", "tall", "sherry")[int(own.integers(8))]
        what = {"wine": "wine", "coupe": "ginger", "sherry": "sherry"}.get(kind) or ("nog", "punch", "cola", "nog", "whisky", "ginger")[int(own.integers(6))]
        with at(p, (x, y, z), float(own.uniform(-70, 70))):
            glass(p, kind, GUESTS[int(own.integers(len(GUESTS)))], (0.85, 0.5, 0.12, 0.65, 0.3, 0.02)[(i + seed) % 6], what, 16, seed=seed * 9 + i)
            if i == kissed:
                lipstick(p, kind, -1.2)


def tipped(p: Mesh, x: float, y: float, z: float, turn: float, dye: str = "#b01e24") -> None:
    """One went over; somebody threw a napkin on it and went to where the music was."""
    napkin(p, x, y, z, 0.24, dye, 5, turn)
    with at(p, (x, y, z + 0.052), turn), at(p, (0, 0, 0), pitch=91):
        glass(p, "rocks", "show", 0.02, "punch", 16, seed=3)


def hat(p: Mesh, house: str, lying: bool, seed: int = 0) -> None:
    """A cone of card with a tuft, in somebody's colour."""
    one, two = tints(house, "paper")
    gold = srgb("#c8a040", "paper")
    r, h, n = 0.056, 0.150, 28

    def cone() -> None:
        for z0, z1, t in ((0.0, 0.10, gold), (0.10, 0.40, one), (0.40, 0.55, two if two != one else gold), (0.55, 1.0, one)):
            p.lathe([(r * (1 - z0), h * z0), (max(r * (1 - z1), 0.002), h * z1)], "paper", n, tint=t)
            p.lathe([(r * (1 - z0) - 0.0008, h * z0), (max(r * (1 - z1) - 0.0008, 0.001), h * z1)][::-1], "paper", n, tint=dim(t, 0.8))
        for k in range(9):
            q = k * 2.4 + seed
            p.tube([(0, 0, h - 0.004), (0.010 * math.cos(q), 0.010 * math.sin(q), h + 0.014), (0.021 * math.cos(q), 0.021 * math.sin(q), h + 0.012 + 0.008 * math.sin(k))], 0.0011, "paper", 4, gold, caps=False)
    if lying:
        lean = math.degrees(math.atan2(r, h))
        with at(p, (0, 0, r * math.cos(math.radians(lean))), pitch=90 + lean):
            cone()
    else:
        cone()


def biscuit(p: Mesh, house: str, seed: int, more: int = 1) -> None:
    """A small plate; what is left of a round biscuit with sugar on it, crumbs, for one of them a fork's worth of cake."""
    own = np.random.default_rng(seed)
    white, rim = srgb("#e0dacb", "glaze"), srgb("#8e1f1c", "glaze")
    p.lathe([(0.0005, 0.0045), (0.050, 0.0045), (0.060, 0.008), (0.083, 0.0145)][::-1], "glaze", 32, tint=white)
    p.lathe([(0.083, 0.0145), (0.0855, 0.0150), (0.0850, 0.0128), (0.058, 0.003), (0.045, 0.0)][::-1], "glaze", 32, tint=rim)
    for k in range(more + 1):
        with at(p, (0.024 * (-1) ** k, 0.012 * k, 0.0048 + 0.004 * k), float(own.uniform(0, 360))):
            t = np.linspace(-0.2, math.pi + 0.1 if k == 0 else 1.7 * math.pi, 15)
            o = np.c_[0.029 * np.cos(t), 0.029 * np.sin(t)]
            bite = np.c_[np.linspace(o[-1][0], o[0][0], 5)[1:-1], np.linspace(o[-1][1], o[0][1], 5)[1:-1] + (0.006, -0.002, 0.005)]
            o = np.vstack([o, bite])
            m = len(o)
            v = np.vstack([np.c_[o, np.zeros(m)], np.c_[o, np.full(m, 0.0065)], np.c_[o * 0.94, np.full(m, 0.0085)]])
            p.add(v, [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(2) for i in range(m)] + [tuple(range(2 * m, 3 * m))], "paint", srgb(("#c08a48", "#7a4a26")[k % 2], "paint"))
    for _ in range(9):
        q, d = own.uniform(0, 6.28), own.uniform(0.02, 0.055)
        ball(p, (d * math.cos(q), d * math.sin(q), 0.0062), float(own.uniform(0.0010, 0.0021)), "paint", srgb("#b07c40", "paint"), 6, 3)


def spread(p: Mesh, free: Free, box: Box, top: float, seed: int, glasses: int, plates: int = 0, napkins: int = 0, hats: int = 0, crowns: int = 0, low: float = 0.0, kissed: int = -1) -> None:
    """A place where people put things down."""
    dyes = ("#b01e24", "#1f6a3a", "#d8b04a")
    for i, (x, y, z) in enumerate(free.find(box, top, plates, 0.088, 0.05, low)):
        with at(p, (x, y, z), 50 * i):
            biscuit(p, "", seed + i, i % 2)
    for i, (x, y, z) in enumerate(free.find(box, top, hats, 0.075, 0.12, low)):
        with at(p, (x, y, z), 77 * i + 30 * seed):
            hat(p, ("kids", "den", "party", "show", "blue", "couple")[(i + seed) % 6], bool((i + seed) % 2), i)
    for i, (x, y, z) in enumerate(free.find(box, top, crowns, 0.10, 0.09, low)):
        with at(p, (x, y, z), 40 * i):
            crown(p, ("icicles", "kids", "show")[(i + seed) % 3], seed=i + seed)
    drinks(p, free.find(box, top, glasses, 0.040, 0.15, low), seed, kissed)
    for i, (x, y, z) in enumerate(free.find(box, top, napkins, 0.065, 0.03, low, -0.03)):
        napkin(p, x, y, z, 0.17, dyes[(i + seed) % 3], i + seed, 70 * i)


def sideboard(a: Asset) -> None:
    """A board on two trestles along the hall's right wall, under the photographs, with a red paper cloth: for whoever is on their way from one room to the next."""
    p = a.near
    x0, x1, y0, y1, z = 0.640, 0.930, 3.05, 4.95, 0.80
    red = srgb("#a3262a", "paper")
    soft(p, (x0, y0, z - 0.022), (x1, y1, z), 0.004, "oak", (0.6, 0.55, 0.5, 0.05))
    n = 38
    t = np.linspace(0, 1, n + 1)
    wave = 0.007 * np.sin(np.arange(n + 1) * 1.1) + 0.004 * np.sin(np.arange(n + 1) * 2.3)
    top, edge = z + 0.0012, x0 - 0.004
    rows = [np.c_[np.full(n + 1, x1 - 0.002), y0 - 0.02 + t * (y1 - y0 + 0.04), np.full(n + 1, top)], np.c_[np.full(n + 1, x0 + 0.004), y0 - 0.02 + t * (y1 - y0 + 0.04), np.full(n + 1, top)], np.c_[np.full(n + 1, edge), y0 - 0.02 + t * (y1 - y0 + 0.04), np.full(n + 1, top - 0.006)],
            np.c_[edge - 0.006 - 0.5 * wave, y0 - 0.02 + t * (y1 - y0 + 0.04), np.full(n + 1, z - 0.10)], np.c_[edge - 0.012 - wave, y0 - 0.02 + t * (y1 - y0 + 0.04), z - 0.24 + 0.4 * wave]]
    v, m = np.vstack(rows), n + 1
    f = [t for j in range(4) for i in range(n) for a_, b, c, d in [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i)] for t in ((a_, b, c), (a_, c, d))]
    first = np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]])
    f = f if first[2] > 0 else [t[::-1] for t in f]
    p.add(v, f, "paper", red, smooth=True)
    hang = 2 * m  # from the edge down one sees its other side from below
    p.add(v[hang:] + (0.0025, 0, 0), [tuple(i - hang for i in t[::-1]) for t in f if min(t) >= hang], "paper", dim(red, 0.7), smooth=True)
    for y in (y0 + 0.28, y1 - 0.28):
        p.box((x0 + 0.03, y - 0.022, z - 0.066), (x1 - 0.02, y + 0.022, z - 0.022), "oak", (0.7, 0.62, 0.5, 0.05), skip="t")
        for x, out in ((x0 + 0.05, -0.02), (x1 - 0.045, 0.02)):
            for s in (-1, 1):
                p.tube([(x, y + s * 0.014, z - 0.06), (x + out * 0.8, y + s * 0.17, 0.004)], [0.016, 0.014], "oak", 10, (0.7, 0.62, 0.5, 0.05))
    a.solid_box(x0, y0, x1 + 0.02, y1)


def hall(a: Asset) -> None:
    p = a.near
    sideboard(a)
    free = Free(p, 11)
    with at(p, (0.80, 3.42, 0.8016), 88):
        wire_carrier(p, 3, 2)
        for i, (u, w) in enumerate(((-1, -0.5), (0, -0.5), (1, -0.5), (-1, 0.5), (1, 0.5))):
            with at(p, (0.098 * u, 0.098 * w, 0.0075)):
                milk_bottle(p, (0.85, 0.3, 0.85, 0.85, 0.05)[i], "nog", i != 1)
    free.taken.append((0.80, 3.36, 0.8, 0.13))
    free.taken.append((0.80, 3.50, 0.8, 0.13))
    spread(p, free, (0.68, 3.62, 0.89, 4.90), 1.1, 2, 11, 2, 2, 2, low=0.79, kissed=3)
    tipped(p, 0.775, 3.16, 0.8016, 110, "#e6dcc0")
    free.taken.append((0.78, 3.16, 0.8, 0.10))
    for box, n, s in (((-1.36, 2.75, -1.24, 3.7), 3, 3), ((-1.36, 4.2, -1.24, 5.0), 2, 4), ((0.72, 0.4, 0.86, 1.5), 2, 5)):  # on the floor, by the wall
        spread(p, free, box, 0.3, s, n, napkins=1)


def living(a: Asset) -> None:
    from paliving import torn_paper
    p = a.near
    free = Free(p, 12)
    z = CEIL - 0.03
    chain(p, (1.12, 2.90, z), (6.48, 1.20, z), 0.40, seed=5)
    streamer(p, (3.05, 0.30, z), (3.05, 4.02, z), 0.30, "#d8b04a", 0.062, seed=4)
    streamer(p, (4.90, 0.30, z), (4.86, 4.02, z), 0.30, "#a8222a", 0.062, seed=3)
    spread(p, free, (3.05, 3.80, 4.85, 4.00), 1.75, 21, 5, low=1.36)  # the mantel
    spread(p, free, (2.95, 3.55, 4.95, 3.85), 0.45, 22, 8, 1, 1, 1, low=0.28, kissed=1)  # the hearth
    spread(p, free, (1.10, 0.35, 1.50, 1.62), 1.0, 23, 5, 1, 1, low=0.70)  # the stereo
    spread(p, free, (2.65, 0.10, 5.25, 0.27), 0.9, 24, 5, low=0.45, kissed=0)  # the window's sill
    spread(p, free, (6.05, 0.9, 6.5, 3.3), 1.0, 25, 3, low=0.45)  # arms and table
    spread(p, free, (5.05, 0.70, 5.45, 2.9), 0.3, 26, 6, 2, 2, 1)  # before the sofa
    for i, (x, y, _z) in enumerate(free.find((1.45, 1.75, 3.35, 3.35), 0.25, 5, 0.16, 0.05)):  # what the silly presents came in
        with at(p, (x, y, 0.0008 * (i + 1)), 65 * i):
            torn_paper(p, 0.15 + 0.02 * (i % 3), ("#b0282c", "#d8b04a", "#1f6a3a", "#c8c4bc", "#2f5f8c")[i], 21 + i)


def picture(a: Asset) -> None:
    p = a.near
    free = Free(p, 13)
    free.taken.append((1.223, 7.19, 0.56, 0.08))  # where the new picture will lie
    spread(p, free, (2.45, 7.60, 4.35, 7.74), 0.85, 31, 5, low=0.45)
    spread(p, free, (1.10, 6.90, 1.75, 7.55), 0.9, 32, 2, 1, low=0.45)
    spread(p, free, (3.0, 7.0, 5.0, 7.45), 0.25, 33, 2, napkins=1, hats=1)


def kitchen(a: Asset) -> None:
    p = a.near
    free = Free(p, 14)
    z = CEIL - 0.03
    chain(p, (-6.44, 0.24, z), (-1.62, 2.52, z), 0.30, seed=8)
    chain(p, (-6.44, 3.70, z), (-1.62, 0.24, z), 0.26, seed=9)
    streamer(p, (-6.44, 1.90, z), (-1.62, 1.55, z), 0.20, "#a8222a", 0.062, seed=6)
    spread(p, free, (-6.40, 3.95, -4.35, 4.55), 1.2, 41, 9, 2, 2, 1, low=0.88, kissed=2)  # the counter between
    spread(p, free, (-6.40, 4.75, -5.95, 5.70), 1.2, 42, 3, 1, low=0.88)
    spread(p, free, (-6.40, 6.65, -4.55, 7.55), 1.2, 43, 6, 2, 1, low=0.88)
    spread(p, free, (-3.50, 7.05, -2.45, 7.55), 1.2, 44, 4, 1, low=0.88)
    spread(p, free, (-5.35, 0.09, -3.75, 0.24), 1.4, 45, 4, low=0.95)
    spread(p, free, (-5.10, 0.95, -3.60, 1.85), 1.05, 46, 3, 0, 1, 1, low=0.70)  # the great table
    spread(p, free, (-1.95, 0.3, -1.58, 1.4), 1.2, 47, 3, low=0.6)


def garage(a: Asset) -> None:
    p = a.near
    free = Free(p, 15)
    free.taken.append((-7.7716, 6.2904, 0.43, 0.09))  # where the sixth hand is dealt
    spread(p, free, (-9.92, 3.15, -9.30, 4.80), 0.9, 51, 5, 1, 1, 1, low=0.40)
    spread(p, free, (-7.20, 4.40, -6.65, 5.40), 1.0, 52, 3, low=0.45)
    spread(p, free, (-8.45, 5.70, -7.65, 6.40), 0.9, 53, 3, 1, low=0.35)
    spread(p, free, (-9.4, 2.4, -7.4, 2.9), 0.05, 54, 2, low=-0.28)
    for (x, y), hue in (((-9.35, 0.75), (0.20, 0.34, 1.0)), ((-8.35, 0.70), (1.0, 0.16, 0.10)), ((-7.65, 1.55), (0.16, 0.9, 0.22)), ((-9.45, 1.95), (1.0, 0.5, 0.12))):  # the band's string is one of large bulbs: four of them light it
        a.lamp("figure", (x, y, 1.98), 0.075, hue, 0.05, "garage")


MORE: dict[str, Callable[[Asset], None]] = {"hall": hall, "living": living, "picture": picture, "kitchen": kitchen, "garage": garage}
