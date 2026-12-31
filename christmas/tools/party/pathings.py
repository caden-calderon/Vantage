"""What there is forty of in this house, or what more than one room needs: glasses with somebody's ribbon on them, paper crowns, chains and streamers, crumbs. As in tools/rooms/things.py: on z 0, front toward -y, unless said otherwise.

    with at(p, (x, y, z), turn):
        glass(p, "rocks", "couple", 0.5, "milk")        # whose it is decides the ribbon; "" none
        crown(p, "dinner", seed=3)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from drape import curtain
from forms import bend
from kit import Mesh, Tint, srgb
from small import draped
from things import at, dim

RIBBONS: dict[str, tuple[str, str]] = {
    # Each house's colour, and a second one where it is striped
    "candles": ("#6e1428", ""), "dinner": ("#c79a34", ""), "grandmother": ("#a48ac4", ""), "dark": ("#1d5a36", ""), "couple": ("#e6c83c", ""), "show": ("#d8661e", ""), "engineer": ("#1c1c1e", "#d8b428"), "icicles": ("#b9bcc2", ""),
    "party": ("#b01e24", "#1f6a3a"), "kids": ("#b8202a", "#e8e2d4"), "den": ("#8cb832", "#efe8d4"), "blue": ("#2a56b4", ""), "ladder": ("#c4161c", ""), "": ("#e9e4d6", ""),
}
"""One colour for each house on its glasses, its coats, its seat and its crown. "": white, for whoever is still to come."""
GUESTS = ("candles", "candles", "dinner", "couple", "couple", "show", "show", "show", "engineer", "icicles", "icicles", "icicles", "kids", "kids", "kids", "kids", "den", "den", "blue", "ladder")
"""The twenty of tonight."""
DRINKS = {"punch": "#8e1626", "nog": "#e6d3a0", "whisky": "#b0641c", "cola": "#2c120a", "milk": "#e8e4d8", "wine": "#5a0f1c", "beer": "#c98a24", "sherry": "#9a4a18", "ginger": "#d0a860", "water": ""}
RIM = srgb("#dfeaee", "glaze")

KINDS: dict[str, tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...], float]] = {
    # The wall from the foot up, outside; the bowl from its deepest point up, inside; where a ribbon goes (height over the table)
    "rocks": (((0.030, 0.0), (0.0325, 0.002), (0.0345, 0.006), (0.0385, 0.085)), ((0.0005, 0.011), (0.030, 0.012), (0.0332, 0.018), (0.0370, 0.0845)), 0.034),
    "tall": (((0.025, 0.0), (0.0275, 0.002), (0.0290, 0.006), (0.0335, 0.142)), ((0.0005, 0.010), (0.025, 0.011), (0.0278, 0.018), (0.0320, 0.1415)), 0.050),
    "wine": (((0.034, 0.0), (0.0345, 0.0015), (0.030, 0.0035), (0.010, 0.008), (0.0042, 0.016), (0.0038, 0.060), (0.0060, 0.072), (0.0200, 0.082), (0.0320, 0.102), (0.0345, 0.122), (0.0315, 0.152)), ((0.0005, 0.079), (0.017, 0.0835), (0.0305, 0.1025), (0.0332, 0.122), (0.0304, 0.1515)), 0.044),
    "coupe": (((0.034, 0.0), (0.0345, 0.0015), (0.030, 0.0035), (0.010, 0.008), (0.0042, 0.016), (0.0038, 0.074), (0.0070, 0.084), (0.0280, 0.091), (0.0440, 0.106), (0.0475, 0.126)), ((0.0005, 0.089), (0.026, 0.093), (0.0425, 0.1075), (0.0462, 0.1255)), 0.050),
    "cup": (((0.022, 0.0), (0.0235, 0.002), (0.0225, 0.005), (0.0310, 0.016), (0.0385, 0.034), (0.0400, 0.056), (0.0410, 0.062)), ((0.0005, 0.010), (0.022, 0.0135), (0.0365, 0.034), (0.0382, 0.056), (0.0394, 0.0615)), 0.0),
    "sherry": (((0.025, 0.0), (0.0255, 0.0012), (0.021, 0.003), (0.006, 0.007), (0.0032, 0.014), (0.0030, 0.044), (0.0050, 0.052), (0.0170, 0.066), (0.0205, 0.084), (0.0210, 0.104)), ((0.0005, 0.057), (0.0150, 0.067), (0.0190, 0.084), (0.0197, 0.1035)), 0.030),
}


def tints(house: str, mat: str = "cloth_plain") -> tuple[Tint, Tint]:
    a, b = RIBBONS[house]
    return srgb(a, mat), srgb(b or a, mat)


def glass(p: Mesh, kind: str = "rocks", house: str | None = "", full: float = 0.4, drink: str = "punch", sides: int = 16, film: bool = True, ice: int = 0, seed: int = 0) -> None:
    """Something to drink out of, on z 0. house: whose ribbon is round it, None for none. full: how much of its bowl. film: what ran back down after the last mouthful. An empty one has a drop in it."""
    outer, inner, tie = KINDS[kind]
    p.clear([(0.0005, 0.0), *outer], sides)
    r, z = outer[-1]
    p.lathe([(r - 0.0002, z - 0.0012), (r + 0.0001, z + 0.0004), (r - 0.0019, z - 0.0004)], "glaze", sides, tint=RIM)  # a line of light where one drinks
    r0 = outer[0][0]
    p.lathe([(r0 - 0.0090, 0.0012), (r0 - 0.0010, 0.0006), (r0 + 0.0006, 0.0016), (r0 + 0.0012, 0.0040)], "glaze", sides, tint=RIM)  # and one where it stands
    if (dye := DRINKS[drink]) and full >= 0:
        q = np.array(inner)
        run = np.linspace(0, 1, 14)
        rr, zz = np.interp(run, np.linspace(0, 1, len(q)), q[:, 0]) - 0.0007, np.interp(run, np.linspace(0, 1, len(q)), q[:, 1]) + 0.0004
        top = zz[0] + max(full, 0.025) * (zz[-1] - zz[0])
        t = srgb(dye, "glaze")
        below = [(max(float(a), 0.0004), float(b)) for a, b in zip(rr, zz, strict=True) if b < top - 0.0006]
        edge = float(np.interp(top, zz, rr))
        p.lathe([*(below[:: max(1, len(below) // 2)][:3]), (edge, top), (edge - 0.0016, top - 0.0009), (0.0005, top - 0.0011)], "glaze", sides, tint=t)
        for i in range(ice):  # what is left of the ice, with round corners
            s, a = 0.0085, seed * 1.3 + i * 2.2
            with at(p, ((edge - 0.016) * math.cos(a) * 0.8, (edge - 0.016) * math.sin(a) * 0.8, top - 0.004), math.degrees(a) * 1.7, 14 - 9 * i, 11 * i):
                p.bevel_box((-s, -s, -s), (s, s, s), 0.003, "ice", (0.8, 0.82, 0.8, 0))
        if film and full > 0.1:
            a = np.arange(sides + 1) / sides * 2 * math.pi
            h = top + (zz[-1] - top) * (0.25 + 0.2 * np.sin(2 * a + seed) * np.sin(3 * a + seed * 2.1))
            v = np.vstack([np.c_[edge * np.cos(a), edge * np.sin(a), np.full(sides + 1, top)], np.c_[(np.interp(h, zz, rr)) * np.cos(a), np.interp(h, zz, rr) * np.sin(a), h]])
            f = [(i, i + 1, sides + 2 + i, sides + 1 + i)[::-1] for i in range(sides) if h[i] - top > 0.004]
            p.add(v, f, "glaze", dim(t, 0.85), smooth=True)
    if kind == "cup":  # an ear for one finger
        q = np.linspace(0, 1, 9)
        p.tube(np.c_[0.037 + 0.019 * np.sin(q * math.pi) ** 0.8, 0 * q, 0.052 - 0.032 * q], 0.0024, "glaze", 7, RIM, caps=False)
        return
    if house is not None:
        q = np.array(outer)
        tied(p, float(np.interp(tie, q[:, 1], q[:, 0])) + 0.0005, tie, house, seed)


def tied(p: Mesh, r: float, z: float, house: str, seed: int = 0, wide: float = 0.0085, size: float = 0.016) -> None:
    """A ribbon round something upright of radius r, tied in a bow toward -y, its two tails hanging as they please."""
    own = np.random.default_rng(seed * 7 + len(house))
    one, two = tints(house)
    n = 14 if r > 0.01 else 8
    a = np.arange(n) / n * 2 * math.pi
    ring = lambda q, h: np.c_[(r + q) * np.cos(a), (r + q) * np.sin(a), np.full(n, z + h)]
    rows = [ring(0.0004, -wide / 2), ring(0.0004, wide / 2)] if one == two else [ring(0.0002, -wide / 2), ring(0.0009, -wide * 0.17), ring(0.0009, wide * 0.17), ring(0.0002, wide / 2)]
    for j, t in enumerate((one,) if one == two else (one, two, one)):
        p.add(np.vstack(rows[j : j + 2]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "cloth_plain", t, smooth=True)
    turn = float(own.uniform(-25, 25))
    with at(p, (0, 0, z), turn), at(p, (0, -r - 0.0016, 0)):
        bow(p, size, one, two, wide, own)


def both_sides(p: Mesh, v: np.ndarray, f: Sequence[Sequence[int]], mat: str, t: Tint | np.ndarray, back: float = 0.8, gap: float = 0.0006) -> None:
    """Something as thin as paper, seen from both sides: its back a hair behind its front, or neither would let light to the other."""
    v = np.asarray(v, float)
    n = np.zeros_like(v)
    for q in f:
        k = np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[0]]) + (np.cross(v[q[2]] - v[q[0]], v[q[3]] - v[q[0]]) if len(q) > 3 else 0)
        n[list(q)] += k
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    p.add(v + n * gap / 2, f, mat, t, smooth=True)
    p.add(v - n * gap / 2, [q[::-1] for q in f], mat, dim(t, back) if np.ndim(t) == 1 else np.asarray(t) * (back, back, back, 1), smooth=True)


def band(p: Mesh, line: np.ndarray, across: np.ndarray, one: Tint, two: Tint, notch: float = 0.0) -> None:
    """A ribbon along a line, seen from both sides, its middle third in the second colour if it has one. across: half its width, one for each point."""
    n = len(line)
    marks = (-1.0, 1.0) if one == two else (-1.0, -0.34, 0.34, 1.0)
    rows = np.stack([line + across * m for m in marks])
    if notch:  # cut to a swallow's tail
        way = line[-1] - line[-2]
        way /= max(np.linalg.norm(way), 1e-9)
        for i, m in enumerate(marks):
            rows[i, -1] += way * notch * abs(m)
    v = rows.reshape(-1, 3)
    for j in range(len(marks) - 1):
        f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for i in range(n - 1)]
        t = two if j == 1 and len(marks) == 4 else one
        both_sides(p, v, f, "cloth_plain", t, 0.82, 0.0004)


def bow(p: Mesh, size: float, one: Tint, two: Tint, wide: float, own: np.random.Generator, tails: float = 1.7) -> None:
    """Two loops, a knot, two tails, in the plane of x and z, hanging before y 0. size: from the knot to a loop's end."""
    q = np.linspace(0, 1, 7 if size > 0.03 else 6)
    for s in (-1, 1):
        up, k = float(own.uniform(-0.1, 0.5)), size * float(own.uniform(0.9, 1.1))
        out = k * np.sin(math.pi * q) ** 0.75
        full = 0.34 * k * np.sin(2 * math.pi * q)
        line = np.c_[s * out * math.cos(up), -0.0015 - 0.18 * out - np.abs(full) * 0.15, out * math.sin(up) + full - 0.12 * out]
        grip = np.clip(np.minimum(q, 1 - q) / 0.25, 0.25, 1)
        band(p, line, np.outer(wide / 2 * grip, (0, -1, 0.35)) / 1.06, one, two)
        t = np.linspace(0, 1, 5 if size > 0.03 else 4)
        long, side = size * tails * float(own.uniform(0.8, 1.15)), s * size * float(own.uniform(0.35, 0.8))
        line = np.c_[side * t**0.8, -0.0022 - 0.003 * np.sin(t * 5 + s), -long * t]
        band(p, line, np.outer(wide / 2 * np.clip(t / 0.3, 0.3, 1), (0.94, -0.33 * s, 0.1 * s)), one, two, wide * 0.45)
    with at(p, (0, -0.0024, 0)):
        p.bevel_box((-wide * 0.33, -0.0022, -wide * 0.42), (wide * 0.33, 0.0016, wide * 0.42), wide * 0.2, "cloth_plain", one)


def crown(p: Mesh, house: str = "", r: float = 0.088, tall: float = 0.082, points: int = 11, seed: int = 0, squash: float = 0.88, sag: float = 0.18, fine: bool = False) -> None:
    """A paper crown out of a cracker, stood up on z 0 as one takes it off: tissue, thin enough to give, one point bent. One strip, glued at the back."""
    own = np.random.default_rng(seed + 31 * len(house))
    one, two = tints(house, "paper")
    n = points * 4 if fine else points * 2
    a = np.arange(n) / n * 2 * math.pi
    give = 1 + 0.045 * np.sin(2 * a + seed) + 0.03 * np.sin(5 * a + seed * 1.7)
    each = n // points
    saw = np.abs(((np.arange(n) / each) % 1) * 2 - 1)  # 1 at a point's tip, 0 between two
    high = tall * (0.56 + 0.44 * saw) * (1 - 0.06 * np.sin(a + seed))
    k = np.linspace(0, 1, 3)
    lean = own.normal(0, 0.35, points).repeat(each)[:n] * saw * sag + sag * 0.35 * np.sin(a * 2 + seed * 2)
    rows = []
    for q in k:
        rr = r * give * (1 + 0.05 * q + lean * q**2 * 0.55 + 0.012 * np.sin(a * points + q * 4))
        rows.append(np.c_[rr * np.cos(a), rr * squash * np.sin(a), high * q * (1 - 0.06 * np.abs(lean) * q)])
    v = np.vstack(rows)
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(2) for i in range(n)]
    shade = np.repeat(1 + 0.1 * np.sin(a * points * 0.5 + seed)[None, :], 3, 0).ravel() * np.repeat((0.86, 0.98, 1.08), n)
    dye = np.array([one if (i // each) % 2 == 0 or one == two else two for i in range(n)])[:, :3]
    ink = np.c_[np.clip(np.tile(dye, (3, 1)) * shade[:, None], 0, 1), np.zeros(3 * n)]
    p.add(v, f, "paper", ink, smooth=True)
    p.add(v * (0.992, 0.992, 1), [q[::-1] for q in f], "paper", ink * (0.8, 0.8, 0.8, 1), smooth=True)


CHAIN = ("#b01e24", "#1f6a3a", "#d8a42c", "#2a56b4", "#e4dcc8", "#c8602a", "#7a4a9a")


def hang_line(a: Sequence[float], b: Sequence[float], sag: float, n: int) -> np.ndarray:
    """Points of something that hangs from a to b, evenly along it."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, 97)
    q = a_ + (b_ - a_) * t[:, None] - np.c_[0 * t, 0 * t, 4 * sag * t * (1 - t)]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, run[-1], n)
    return np.stack([np.interp(s, run, q[:, k]) for k in range(3)], -1)


def chain(p: Mesh, a: Sequence[float], b: Sequence[float], sag: float = 0.3, step: float = 0.060, wide: float = 0.020, seed: int = 0, dyes: Sequence[str] = CHAIN) -> None:
    """Paper chain: rings of coloured strips, glued by small hands, each through the last and at right angles to it, no two the same size."""
    own = np.random.default_rng(seed)
    length = float(np.linalg.norm(np.diff(hang_line(a, b, sag, 97), axis=0), axis=1).sum())
    n = max(4, round(length / step))
    line = hang_line(a, b, sag, n + 1)
    m = 8
    t = np.arange(m) / m * 2 * math.pi
    for i in range(n):
        c, d = (line[i] + line[i + 1]) / 2, line[i + 1] - line[i]
        long = float(np.linalg.norm(d))
        d /= max(long, 1e-9)
        side = np.cross(d, (0, 0, 1.0))
        side /= max(np.linalg.norm(side), 1e-9)
        up = np.cross(side, d)
        roll = (math.pi / 2 if i % 2 else 0.0) + float(own.normal(0, 0.28))
        u, w = side * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - side * math.sin(roll)
        r = long * 0.78 * float(own.uniform(0.92, 1.1))
        ring = c + np.outer(r * np.cos(t), d) + np.outer(r * 0.72 * np.sin(t) * (1 + 0.08 * np.sin(2 * t + i)), u)
        v = np.vstack([ring - w * wide / 2, ring + w * wide / 2])
        f = [(j, (j + 1) % m, m + (j + 1) % m, m + j) for j in range(m)]
        dye = srgb(dyes[int(own.integers(len(dyes)))], "paper")
        both_sides(p, v, f, "paper", dye, 0.72)


def streamer(p: Mesh, a: Sequence[float], b: Sequence[float], sag: float, dye: str, wide: float = 0.045, twist: float = 1.1, seed: int = 0) -> None:
    """Crepe paper from a tack to a tack, twisted as it was pulled along; its edges a little drawn out."""
    n = max(12, round(float(np.linalg.norm(np.subtract(b, a))) / 0.075))
    q = hang_line(a, b, sag, n)
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.cross(d, (0, 0, 1.0))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, d)
    ang = seed + np.linspace(0, 1, n) * twist * math.pi * n * 0.075 / 0.5
    w = (side * np.cos(ang)[:, None] + up * np.sin(ang)[:, None]) * wide / 2
    v = np.vstack([q - w, q + w])
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    t = srgb(dye, "paper")
    both_sides(p, v, f, "paper", t, 0.8)


def drawn_back(p: Mesh, x0: float, x1: float, z0: float, z1: float, tint: Tint, *, tied: float | None = None, tie_to: float = 0.0, full: float = 2.0, folds: int = 6, seed: int = 0, mat: str = "curtain", mm: tuple[float, float] = (2.0, 4.0), lean: float = 0.0, back: bool = True) -> None:
    """drape.curtain with its folds round and no more flats down its length than it bends: a tenth of the triangles. The room lies toward -y."""
    x = curtain(Mesh(), x0, x1, z0, z1, mat, tint, full=full, seed=seed, folds=folds, tied=tied, tie_to=tie_to, lean=lean)
    nv, nu = x.shape[:2]
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    rest = np.stack([u * abs(x1 - x0) * full, v * (z1 - z0)], -1)
    draped(p, x, rest, mat, tint, mm=mm, back=back, thick=0.003)


def napkin(p: Mesh, x: float, y: float, z: float, size: float, dye: str, seed: int = 0, turn: float = 0) -> None:
    """Used, half crumpled, lying."""
    own = np.random.default_rng(seed)
    ph = own.uniform(0, 6, 5)

    def lie(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a, b = (u - 0.5) * size, (v - 0.5) * size
        fold = 0.35 * size * np.exp(-(((u - 0.45) / 0.24) ** 2 + ((v - 0.5) / 0.3) ** 2))
        h = 0.0012 + fold * (0.35 + 0.35 * np.sin(u * 17 + ph[0]) * np.sin(v * 13 + ph[1])) + 0.05 * size * np.clip(np.sin(u * 9 + ph[2]) * np.sin(v * 8 + ph[3]), 0, 1)
        return np.c_[a * (1 - 0.3 * np.exp(-(((v - 0.5) / 0.35) ** 2))), b * (1 - 0.25 * np.exp(-(((u - 0.5) / 0.35) ** 2))), h]

    with at(p, (x, y, z), turn):
        p.grid(lie, 9, 9, "paper", srgb(dye, "paper"))


def tag(p: Mesh, house: str, size: float = 0.026, wide: float = 0.012, seed: int = 0) -> None:
    """The same ribbon through a buttonhole: a bow against something at y 0, its knot at the origin."""
    one, two = tints(house)
    bow(p, size, one, two, wide, np.random.default_rng(seed + 5))


def wire_carrier(p: Mesh, across: int = 4, deep: int = 2, cell: float = 0.098, tall: float = 0.17) -> None:
    """A milkman's: galvanised wire, a cell for each bottle, a handle over its middle. Its middle at the origin."""
    w, d, r = across * cell, deep * cell, 0.0024
    tin = srgb("#9a9c98", "metal")
    corners = lambda z: [(-w / 2, -d / 2, z), (w / 2, -d / 2, z), (w / 2, d / 2, z), (-w / 2, d / 2, z), (-w / 2, -d / 2, z)]
    for z in (0.006, 0.075, tall):
        q = corners(z)
        for a, b in pairwise(q):
            p.tube([a, b], r, "metal", 6, tin, caps=False)
    for i in range(across + 1):
        x = -w / 2 + i * cell
        p.tube([(x, -d / 2, tall), (x, -d / 2, 0.006), (x, d / 2, 0.006), (x, d / 2, tall)], r, "metal", 6, tin, caps=False)
        if 0 < i < across:
            p.tube([(x, -d / 2, 0.12), (x, d / 2, 0.12)], r, "metal", 6, tin, caps=False)
    for j in range(1, deep):
        y = -d / 2 + j * cell
        p.tube([(-w / 2, y, 0.006), (-w / 2, y, tall)], r, "metal", 6, tin, caps=False)
        p.tube([(w / 2, y, 0.006), (w / 2, y, tall)], r, "metal", 6, tin, caps=False)
        p.tube([(-w / 2, y, 0.12), (w / 2, y, 0.12)], r, "metal", 6, tin, caps=False)
    p.tube(bend([(-w / 2, 0, tall), (-w / 2, 0, tall + 0.10), (-w * 0.32, 0, tall + 0.165), (w * 0.32, 0, tall + 0.165), (w / 2, 0, tall + 0.10), (w / 2, 0, tall)], 4), 0.0032, "metal", 8, tin, caps=False)
    p.tube([(-0.055, 0, tall + 0.1665), (0.055, 0, tall + 0.1665)], 0.0095, "oak", 12, (0.4, 0.4, 0.42, 0.1))


def milk_bottle(p: Mesh, full: float = 0.8, drink: str = "nog", cap: bool = True, sides: int = 22) -> None:
    """A quart, round shoulders, a lip as thick as a thumb, a disc of card in it."""
    wall = [(0.0005, 0.0), (0.040, 0.0), (0.0445, 0.004), (0.0455, 0.012), (0.0455, 0.125), (0.0430, 0.150), (0.0300, 0.182), (0.0225, 0.205), (0.0215, 0.215), (0.0245, 0.219), (0.0255, 0.228), (0.0240, 0.238), (0.0195, 0.239), (0.0185, 0.215)]
    p.clear(wall, sides)
    p.lathe([(0.0235, 0.2385), (0.0245, 0.2365), (0.0220, 0.2398), (0.0195, 0.2392)], "glaze", sides, tint=RIM)
    if full and DRINKS[drink]:
        t = srgb(DRINKS[drink], "glaze")
        inside = [(0.0005, 0.007), (0.0400, 0.008), (0.0430, 0.014), (0.0430, 0.124), (0.0405, 0.148), (0.0280, 0.180), (0.0195, 0.206)]
        top = 0.007 + full * 0.2
        r = float(np.interp(top, [z for _, z in inside], [q for q, _ in inside]))
        p.lathe([*(q for q in inside if q[1] < top - 0.001), (r, top), (0.0005, top)], "glaze", sides, tint=t)
    if cap:
        p.lathe([(0.0192, 0.2375), (0.0192, 0.2392), (0.0005, 0.2392)], "paper", sides, tint=srgb("#d8cba8", "paper"))


def scatter(p: Mesh, spots: Sequence[tuple[float, float]], z: float, seed: int = 0, houses: Sequence[str] = GUESTS, kinds: Sequence[str] = ("rocks", "tall", "rocks", "wine", "coupe", "rocks"), sides: int = 20) -> None:
    """Glasses where people put them down, everyone's with their ribbon on; no two filled alike."""
    own = np.random.default_rng(seed)
    for i, (x, y) in enumerate(spots):
        kind = kinds[int(own.integers(len(kinds)))]
        drink = {"wine": "wine", "coupe": "ginger"}.get(kind) or str(own.choice(["punch", "whisky", "cola", "punch", "nog", "ginger"]))
        with at(p, (x, y, z), float(own.uniform(-60, 60))):
            glass(p, kind, houses[int(own.integers(len(houses)))], float(own.choice([0.02, 0.15, 0.35, 0.6, 0.8])), drink, sides, ice=int(own.random() < 0.3 and kind in ("rocks", "tall")), seed=seed + i)


__all__ = ["CHAIN", "DRINKS", "GUESTS", "KINDS", "RIBBONS", "RIM", "band", "both_sides", "bow", "chain", "crown", "drawn_back", "glass", "hang_line", "milk_bottle", "napkin", "scatter", "streamer", "tag", "tied", "tints", "wire_carrier"]
