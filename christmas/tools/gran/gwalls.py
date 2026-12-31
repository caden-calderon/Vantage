"""What holds the grandmother's house up: walls with their paper and mouldings, floors laid strip by strip, ceilings, windows from within, doors. As tools/home/walls.py, for a house of 1948 that was looked after.
Everything stands on z 0 = the floor; gbuild.py lifts it. Built once for each room by `room`, so that no two need the same style."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from gplan import (
    CEIL,
    FACE,
    FOOT,
    HEAD,
    HOLES,
    LIP,
    PATHS,
    RIGHT,
    ROOMS,
    SHUT,
    SIDE,
    UP,
    WELL,
    X0,
    Y0,
    Hole,
    open_,
    rects,
    solid,
    way,
)
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import lay
from things import at, dim, patch, quad

TRIM: Tint = (0.47, 0.452, 0.40, 0.05)
"""Enamel, ivory by now, washed every spring."""
BRASS, BRASS_C = srgb("#a87c34", "metal"), srgb("#b08a40", "chrome")
CHINA = srgb("#e8e0cc", "glaze")
OAK: Tint = (0.37, 0.445, 0.62, 0.05)
WHITE: Tint = (0.47, 0.465, 0.44, 0)
"""Ceilings."""
CASING = 0.07
TALL = 2.14
"""Where the picture rail runs, just over the doors."""

# Mouldings: how far they stand out of the wall and how high, from the bottom up
SKIRT = ((0.019, 0.0), (0.019, 0.13), (0.009, 0.155), (0.0, 0.165))
RAIL = ((0.0, TALL - 0.018), (0.026, TALL + 0.006), (0.022, TALL + 0.018))
CAP = ((0.0, 0.885), (0.034, 0.912), (0.034, 0.93), (0.0, 0.932))
COVE = tuple((0.13 * (1 - math.cos(t)), CEIL - 0.13 + 0.13 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 5))
BEAD = ((0.0, 1.245), (0.012, 1.247), (0.014, 1.262), (0.006, 1.272), (0.0, 1.273))
TOP = 4.90
"""Ceiling of the upper hall, over the floor below."""
FLAT = 2.45
"""From here back it is flat, before it the roof comes down (gup.py reckons it out)."""
LOW = 0.15
"""Walls begin behind the skirting."""

Band = tuple[float, float, str, Tint]
STYLE: dict[str, dict] = {
    # bands: what covers the wall from where to where, the later over the earlier; mould: (profile, material, tint)
    "living": {"bands": [(0, 9, "wallpaper", (0.45, 0.415, 0.42, 0))], "mould": [(SKIRT, "trim", TRIM), (COVE, "plaster", WHITE)]},
    "dining": {"bands": [(0, 9, "wallpaper", (0.37, 0.435, 0.41, 0)), (0, 0.9, "trim", TRIM)], "mould": [(SKIRT, "trim", TRIM), (CAP, "trim", TRIM), (COVE, "plaster", WHITE)], "panels": 0.56},
    "hall": {"bands": [(0, 9, "wallpaper_small", (0.50, 0.468, 0.42, 0)), (TALL, 9, "plaster", (0.46, 0.44, 0.40, 0))], "mould": [(SKIRT, "trim", TRIM), (RAIL, "trim", TRIM)]},
    "bedroom": {"bands": [(0, 9, "wallpaper_small", (0.42, 0.425, 0.50, 0)), (TALL, 9, "plaster", (0.46, 0.45, 0.43, 0))], "mould": [(SKIRT, "trim", TRIM), (RAIL, "trim", TRIM)]},
    "sewing": {"bands": [(0, 9, "wallpaper_small", (0.43, 0.49, 0.42, 0)), (TALL, 9, "plaster", (0.46, 0.46, 0.42, 0))], "mould": [(SKIRT, "trim", TRIM), (RAIL, "trim", TRIM)]},
    "kitchen": {"bands": [(0, 9, "plaster", (0.52, 0.462, 0.32, 0)), (0, 0.9, "trim", (0.47, 0.44, 0.36, 0.05))], "mould": [(SKIRT, "trim", TRIM), (CAP, "trim", TRIM)], "boards": 0.135, "N": {"bands": [(0, 9, "plaster", (0.52, 0.462, 0.32, 0)), (0, 1.36, "tile", (0.52, 0.50, 0.43, 0))], "mould": [], "boards": 0}},
    "bath": {"bands": [(0, 9, "plaster", (0.45, 0.475, 0.45, 0)), (0, 1.25, "tile", (0.39, 0.50, 0.44, 0)), (0, 0.1, "glaze", srgb("#17191a", "glaze")), (1.19, 1.25, "glaze", srgb("#17191a", "glaze"))], "mould": [(BEAD, "glaze", srgb("#8fb09c", "glaze"))], "low": 0.0},
    "linen": {"bands": [(0, 9, "plaster", (0.42, 0.40, 0.36, 0))], "mould": []},
}
FINER = {"tile": 1.39}
"""Tiles are 108 mm here (four and a quarter inches) and not 150."""


@contextmanager
def along(p: Mesh, h: Hole) -> Iterator[Mesh]:
    """x along the hole's wall, y through it from its low face to its high one."""
    with at(p) if h.along == "x" else at(p, (0, 0, 0), 90, scale=(1, -1, 1)):
        yield p


def holes_in(ax: float, ay: float, bx: float, by: float) -> list[tuple[float, float, float, float]]:
    """The holes in a stretch of wall seen from its room, x from its left end; the room lies to the left of the way from a to b, so its left end is b."""
    out, axis = [], "x" if ay == by else "y"
    face, lo, hi = (ay, *sorted((ax, bx))) if axis == "x" else (ax, *sorted((ay, by)))
    start = bx if axis == "x" else by
    for h in HOLES.values():
        if h.along == axis and min(abs(h.lo - face), abs(h.hi - face)) < 1e-6 and h.a > lo - 1e-6 and h.b < hi + 1e-6:
            if h.kind == "shut" and abs((h.hi if h.into > 0 else h.lo) - face) > 1e-6:
                continue  # nothing to see from this side
            u, v = sorted((abs(h.a - start), abs(h.b - start)))
            out.append((u, h.z0, v, h.z1))
    return out


# --- Walls
def moulding(p: Mesh, x0: float, x1: float, prof: Sequence[tuple[float, float]], mat: str, tint: Tint, e0: int = 0, e1: int = 0) -> None:
    """A profile drawn along a wall. e0, e1: what happens at its ends: 1 mitred into a corner of the room, -1 round a corner that juts out, 0 sawn off."""
    n = len(prof)
    v = [(x0 + e0 * d, -d, z) for d, z in prof] + [(x1 - e1 * d, -d, z) for d, z in prof]
    f: list[Sequence[int]] = [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)]
    p.add(np.array(v), f, mat, tint, smooth=len(prof) == len(COVE) and prof is COVE)
    for e, turn, base in ((e0, 1, 0), (e1, -1, n)):
        if e == 0 and prof is not SKIRT and prof is not RAIL:  # those end against a casing as thick as they are
            p.poly([v[base + i] for i in range(n)][::turn], mat, tint) if prof[0][0] == 0 else p.poly([*[v[base + i] for i in range(n)], (v[base][0], 0, prof[0][1])][::turn], mat, tint)


def dress(p: Mesh, wide: float, style: dict, holes: Sequence[tuple[float, float, float, float]], e0: int = 1, e1: int = 1, side: str = "", top: float = CEIL) -> None:
    """One wall along x at y 0, seen from -y: what it is covered with, and the mouldings on it, which stop at the casings of doors and windows."""
    style = style | style.get(side, {})
    first = len(p.faces)
    skins = [(-1e9, a, 1e9, b, mat, tint) for a, b, mat, tint in style["bands"]]
    low = 0.0 if any(h[1] < 0.01 for h in holes) else style.get("low", LOW if style["mould"] else 0.0)
    lay(p, low, [(0, top), (wide, top)], holes, skins)
    for i in range(first, len(p.faces)):
        if k := FINER.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k
    w = CASING
    for prof, mat, tint in style["mould"]:
        z0, z1 = min(q[1] for q in prof), max(q[1] for q in prof)
        wide_ = lambda d: 0.28 if d < 0.8 else w  # the mantelpiece
        gaps = sorted((a - wide_(d), b + wide_(d)) for a, c, b, d in holes if c - (0.09 if c > 0 else 0) < z1 - 0.002 and d + w > z0 + 0.002)
        x, e = 0.0, e0
        for a, b in [*gaps, (wide, wide)]:
            last = a == wide
            if a - x > 0.012:
                moulding(p, x, a, prof, mat, tint, e, e1 if last else 0)
            x, e = b, 0
    clear = lambda x0, x1, z: not any(a - w < x1 and x0 < b + w and c - 0.09 < z for a, c, b, _ in holes)
    if step := style.get("panels"):  # panels framed in thin mouldings, as wide as they come out
        n = max(1, round(wide / step))
        for i in range(n):
            a, b = wide * i / n + 0.05, wide * (i + 1) / n - 0.05
            if b - a > 0.12 and clear(a, b, 0.86):
                frame(p, a, 0.235, b, 0.83, 0.022, 0.011)
    if step := style.get("boards"):  # beaded boards: a line of shadow between them
        n = round(wide / step)
        for i in range(1, n):
            x = wide * i / n
            if clear(x - 0.01, x + 0.01, 0.86):
                quad(p, x - 0.0022, 0.166, x + 0.0022, 0.886, "trim", dim(style["bands"][1][3], 0.45), -0.0012)


def frame(p: Mesh, x0: float, z0: float, x1: float, z1: float, w: float, out: float, mat: str = "trim", tint: Tint = TRIM) -> None:
    """A thin moulding laid as a frame: rises to its middle, falls again."""
    v = [(x, -d, z) for q, d in ((0, 0.0), (w * 0.45, out), (w, 0.0)) for x, z in ((x0 + q, z0 + q), (x1 - q, z0 + q), (x1 - q, z1 - q), (x0 + q, z1 - q))]
    p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in (0, 1) for i in range(4)], mat, tint)


def corner(poly: Sequence[tuple[float, float]], i: int) -> int:
    """1 where the walls meet in a corner of the room, -1 where they jut into it."""
    (ax, ay), (bx, by), (cx, cy) = (poly[(i + k) % len(poly)] for k in (-1, 0, 1))
    return 1 if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) > 0 else -1


def room(a: Asset, name: str) -> None:
    """Walls, ceiling, floor of one room, and the holes that belong to it."""
    p, q, style = a.near, ROOMS[name].poly, STYLE[name]
    n = len(q)
    for i in range(n):
        (ax, ay), (bx, by) = q[i], q[(i + 1) % n]
        if name == "hall" and ay == by == 4.45:
            continue  # under the stairs
        yaw = round(math.degrees(math.atan2(ay - by, ax - bx)))
        if name == "hall" and ax == bx == RIGHT and by == 4.45:
            beside_the_stairs(p, style, holes_in(ax, ay, bx, by), corner(q, i))
            continue
        with at(p, (bx, by, 0), yaw):
            dress(p, math.hypot(bx - ax, by - ay), style, holes_in(ax, ay, bx, by), corner(q, (i + 1) % n), corner(q, i), {0: "N", 90: "W", -90: "E"}.get(yaw, "S"))
    if name == "hall":  # the flight runs in between two walls: the passage's face of the left one, its end, and its return at the back
        with at(p, (FACE, 4.45, 0), -90):
            dress(p, 4.45 - SHUT, style, [], 0, 0)
        p.poly([(FACE, SHUT, 0), (SIDE, SHUT, 0), (SIDE, SHUT, CEIL), (FACE, SHUT, CEIL)], "trim", TRIM)
        p.poly([(SIDE, 4.45, 0), (FACE, 4.45, 0), (FACE, 4.45, CEIL), (SIDE, 4.45, CEIL)], "trim", TRIM)
    sheet(p, rects(q, [(SIDE, WELL, RIGHT, 4.45)] if name == "hall" else []), CEIL, "plaster", WHITE, down=True)
    under(p, name)
    a.floor(q if name != "hall" else [*q[:1], (0.95, Y0), (0.95, FOOT), (FACE, FOOT), (FACE, 4.45), *q[3:]], 0, ROOMS[name].floor)
    for h in HOLES.values():
        if mine(h) == name:
            hole(p, h)
            if h.kind in ("door", "front", "back"):  # an open leaf stops a body too
                with along(p, h), at(p, *hinge(h)):
                    a.solid_box(0.04, -0.02, h.b - h.a - 0.04, 0.02)
            if open_(h):
                x0, y0, x1, y1 = way(h)
                a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, "wood")


def beside_the_stairs(p: Mesh, style: dict, holes: Sequence[tuple[float, float, float, float]], e1: int) -> None:
    """The hall's right wall. As far as the ceiling goes it is dressed like the others; where that ends the picture rail turns up along its edge, and beyond it one sheet of paper goes from behind the steps to the ceiling
    of the floor above: nothing crosses it but the board over the steps (gstairs.py) and what hangs there."""
    past = 4.45 - WELL
    rail = next(m for m in style["mould"] if m[0] is RAIL)
    with at(p, (RIGHT, WELL, 0), -90):
        wide = WELL - Y0
        dress(p, wide, {**style, "mould": [m for m in style["mould"] if m is not rail]}, [(a - past, c, b - past, d) for a, c, b, d in holes], 0, e1)
        prof, mat, tint = rail
        z0, n = prof[0][1], len(prof)
        turn = [(z - z0, -d, z) for d, z in prof]
        v = np.array([*turn, *((wide - e1 * d, -d, z) for d, z in prof), *((x, y, CEIL) for x, y, _ in turn)])
        p.add(v, [f for i in range(n - 1) for f in ((i, n + i, n + i + 1, i + 1), (i, i + 1, 2 * n + i + 1, 2 * n + i))], mat, tint)
        # A step higher at the head than at the foot, always behind the treads
        p.poly([(WELL - HEAD, 0, UP - 0.25), (0, 0, 0.2), (0, 0, TOP - (FLAT - WELL) * 0.92), (WELL - FLAT, 0, TOP), (WELL - HEAD, 0, TOP)], *style["bands"][0][2:])


def mine(h: Hole) -> str:
    """The room a hole is built with."""
    own = {id(HOLES[k]): v for k, v in {"front": "hall", "to_living": "hall", "arch": "living", "to_kitchen": "kitchen", "pantry": "dining", "bedroom": "bedroom", "bath": "bath", "sewing": "sewing", "linen": "linen", "closet": "bedroom", "cellar": "kitchen",
                                    "back": "kitchen", "niche": "hall", "hearth": "living", "w_bedroom": "bedroom", "w_sewing": "sewing", "w_living": "living", "w_dining": "dining", "w_side": "dining", "w_sink": "kitchen", "w_bath": "bath"}.items()}
    return own[id(h)]


def walls(a: Asset) -> None:
    """What stops a body, all rooms together."""
    for b in solid():
        a.solid_box(*b)


# --- Floors
def sheet(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], z: float, mat: str, tint: Tint, down: bool = False) -> None:
    for x0, y0, x1, y1 in boxes:
        p.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)][:: -1 if down else 1], mat, tint)


def tread(x: float, y: float) -> float:
    """0 to 1: how worn the floor is there."""
    best = 9.0
    for road in PATHS:
        for (ax, ay), (bx, by) in pairwise(road):
            d = np.array([bx - ax, by - ay])
            s = float(np.clip(((x - ax) * d[0] + (y - ay) * d[1]) / (d @ d), 0, 1))
            best = min(best, math.hypot(x - ax - d[0] * s, y - ay - d[1] * s))
    return float(np.exp(-((best / 0.34) ** 2)))


def strips(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], seed: int, tint: Tint = OAK, wide: float = 0.0775) -> None:
    """Oak strip flooring along x: boards of all lengths, joints staggered, no two of one colour. They share their corners, so that the light on them has no seams."""
    rng = np.random.default_rng(seed)
    for x0, y0, x1, y1 in boxes:
        n = max(1, round((y1 - y0) / wide))
        rows: list[list[float]] = []
        for j in range(n):
            cuts, x = [x0], x0 + rng.uniform(0.3, 2.6)
            while x < x1 - 0.2:
                if not (rows and min(abs(x - c) for c in rows[-1]) < 0.14):
                    cuts.append(round(float(x), 4))
                x += rng.uniform(1.1, 3.1)
            rows.append([*cuts, x1])
        index: dict[tuple[float, int], int] = {}
        faces, tints, uvs = [], [], []
        for j, cuts in enumerate(rows):
            lines = [sorted({*(rows[k] if k >= 0 else []), *(rows[k + 1] if k + 1 < n else [])}) for k in (j - 1, j)]
            for a, b in pairwise(cuts):
                corners = [(x, j) for x in lines[0] if a <= x <= b] + [(x, j + 1) for x in lines[1][::-1] if a <= x <= b]
                faces.append([index.setdefault(c, len(index)) for c in corners])
                k, warm, du, dv = rng.normal(1, 0.13), rng.normal(0, 0.04), rng.uniform(0, 5), rng.uniform(0, 5)
                pos = [(x, y0 + (y1 - y0) * i / n) for x, i in corners]
                worn = [tread(*q) for q in pos]
                tints.append(np.array([(tint[0] * k * (1 + warm) * (1 + 0.09 * w), tint[1] * k * (1 + 0.07 * w), tint[2] * k * (1 - warm) * (1 + 0.04 * w), 0.05 + 0.2 * w) for w in worn]))
                uvs.append(np.array([(y + du, x + dv) for x, y in pos]))
        first = len(p.faces)
        patch(p, np.array([(x, y0 + (y1 - y0) * i / n, 0) for x, i in index]), faces, "oak", tints, smooth=False)
        p.uvs[first:] = uvs


def squares(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], size: float, hue: Callable[[int, int, float], Tint], mat: str = "linoleum") -> None:
    """Squares over the whole of a room, counted from one corner, cut at the walls."""
    ox, oy = min(b[0] for b in boxes), min(b[1] for b in boxes)
    for x0, y0, x1, y1 in boxes:
        lines = [[lo, *(o + size * k for k in range(1, 60) if lo + 0.004 < o + size * k < hi - 0.004), hi] for lo, hi, o in ((x0, x1, ox), (y0, y1, oy))]
        gx, gy = np.meshgrid(*lines)
        n = len(lines[0])
        cells = [(i, j) for j in range(len(lines[1]) - 1) for i in range(n - 1)]
        mid = lambda i, j, xs=lines[0], ys=lines[1]: ((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2)
        patch(p, np.c_[gx.ravel(), gy.ravel(), gx.ravel() * 0], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for i, j in cells], mat,
              [hue(int((mid(i, j)[0] - ox) / size), int((mid(i, j)[1] - oy) / size), tread(*mid(i, j))) for i, j in cells], smooth=False)


CREAM, MOSS = srgb("#cbbf9d", "linoleum"), srgb("#54604c", "linoleum")


def under(p: Mesh, name: str) -> None:
    """What the room stands on."""
    q = ROOMS[name].poly
    if name == "kitchen":  # nine-inch squares, waxed every Friday
        def lino(i: int, j: int, worn: float) -> Tint:
            k = (1 + 0.05 * math.sin(i * 7.1 + j * 3.3)) * (1 - 0.06 * worn)
            return (*dim(CREAM if (i + j) % 2 else MOSS, k)[:3], 0.05 + 0.2 * worn)

        squares(p, rects(q), 0.2286, lino)
    elif name == "bath":  # small white hexagons, every fifth one black
        hexagons(p, *q[0], *q[2])
    elif name == "hall":
        strips(p, rects([(-0.85, Y0), (0.95, Y0), (0.95, FOOT), (0.07, FOOT), (0.07, 4.45), (0.10, 4.45), (0.10, 4.82), (-2.95, 4.82), (-2.95, 3.87), (-0.85, 3.87)]), 5)
    else:
        strips(p, rects(q), len(name) * 7)


def hexagons(p: Mesh, x0: float, y0: float, x1: float, y1: float, r: float = 0.0165) -> None:
    """Inch hexagons. The field is the palette's tile, small enough to be only a grain; the black ones are true. Under the tub at the back there are none."""
    first = len(p.faces)
    p.poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], "tile", (0.50, 0.495, 0.46, 0.05))
    p.uvs[first] = p.uvs[first] * 5.9
    black = srgb("#1c1d1f", "tile")
    n, m = round((x1 - x0) / 0.225), round((y1 - y0) / 0.1125)
    for j in range(1, round(m * 0.7)):
        for i in range(n + j % 2):
            cx, cy = x0 + (x1 - x0) * (i + 0.5 * (1 - j % 2)) / n, y0 + (y1 - y0) * (j + 0.5) / m
            if x0 + 0.03 < cx < x1 - 0.03:
                p.poly([(cx + r * math.cos(t), cy + r * math.sin(t), 0.0008) for t in np.arange(6) * math.pi / 3 + math.pi / 6], "tile", black)


# --- Holes
def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a stool under a window, a leaf in a door."""
    out = 0 if h.kind not in ("window", "front", "back") else -1 if h.lo < Y0 and h.along == "x" or h.lo < X0 else 1
    """on which side the street is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "hearth":
            return
        if h.kind == "arch":
            arch(p, h)
            p.box((a, lo, 0), (b, hi, 0.005), "oak", dim(OAK, 0.86), skip="blr")
            return
        if h.kind == "niche":
            niche(p, h)
            return
        if h.kind == "window":
            lay4(p, a, lo, z0, b, hi, z1)
            sashes(p, h, out)
        else:
            t = 0.018
            deep = (lo, hi) if h.kind != "shut" else (hi - 0.075, hi) if h.into > 0 else (lo, lo + 0.075)
            lay4(p, a + t, deep[0], z0, b - t, deep[1], z1 - t, sill=False)
            for y, s in ((lo, 1), (hi, -1)):  # the edges a casing leaves in sight
                if (-s in seen) or h.kind in ("front", "back"):
                    for x0, x1, c0, c1 in ((a, a + t, 0, z1), (b - t, b, 0, z1), (a + t, b - t, z1 - t, z1)):
                        p.poly([(x0, y, c0), (x1, y, c0), (x1, y, c1), (x0, y, c1)][::s], "trim", TRIM)
            if h.kind == "door":
                m = hi - 0.055 if h.into > 0 else lo + 0.055
                for box in ((a + t, 0, a + t + 0.011, z1 - t), (b - t - 0.011, 0, b - t, z1 - t), (a + t, z1 - t - 0.011, b - t, z1 - t)):
                    p.box((box[0], m - 0.018, box[1]), (box[2], m + 0.018, box[3]), "trim", TRIM, skip="b")
        for y, s in ((lo, -1), (hi, 1)):
            if s in seen and not (h is HOLES["linen"] and s < 0):
                casing(p, h, y, s)
        if h.kind == "shut":  # it stands near the face it is seen from, a finger back
            face, s = (hi, -1) if h.into > 0 else (lo, 1)
            with at(p, ((a if s > 0 else b) - s * -0.018, face + s * 0.042, 0), 0 if s > 0 else 180):
                p.box((-0.018, -0.042, 0), (b - a - 0.018, 0.0, 0.0125), "oak", dim(OAK, 0.86), skip="blrk")  # a sill, or one sees out under it
                leaf(p, b - a - 0.036, z1 - 0.022, sides=(-1,), knob=h.hinge * s < 0)
        elif h.kind == "door":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03, plain=h.hinge)
                s = -1 if h.hinge > 0 else 1
                for z in (0.2, 1.72):
                    p.tube([(-0.002, h.into * s * 0.02, z), (-0.002, h.into * s * 0.02, z + 0.09)], 0.006, "metal", 5, BRASS)
        elif h.kind == "back":  # out to the birds, the sleds, the lanterns, and in again for the ash
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03, panes=True)
                for z in (0.2, 0.98, 1.72):
                    p.tube([(-0.002, 0.02, z), (-0.002, 0.02, z + 0.09)], 0.006, "metal", 8, BRASS)
        elif h.kind == "front":
            with at(p, *hinge(h)):
                front(p, b - a - 0.03, 2.03)
        if open_(h):  # the saddle between two floors, hollowed where one steps
            p.box((a, lo if h.kind != "front" else 0.09, 0), (b, hi, 0.007), "oak", dim(OAK, 0.86), skip="blr")


def lay4(p: Mesh, a: float, lo: float, z0: float, b: float, hi: float, z1: float, sill: bool = True) -> None:
    """The four inner faces of a hole."""
    for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)], [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)])[: 4 if sill else 3]:
        p.poly(v, "trim", TRIM)


def casing(p: Mesh, h: Hole, y: float, s: int) -> None:
    """Flat boards with a raised band round their outside; a head with a small cap; under a window a stool and an apron. s: which way the room lies."""
    w, a, b, z0, z1 = CASING, h.a, h.b, h.z0, h.z1
    skip = "k" if s < 0 else "f"
    board = lambda x0, x1, c0, c1, k, more="": p.box((x0, *sorted((y, y + s * k))[:1], c0), (x1, sorted((y, y + s * k))[1], c1), "trim", TRIM, skip=skip + more)
    foot = z0 if h.kind == "window" else 0
    for x0, x1, o0, o1 in ((a - w, a + 0.005, a - w, a - w + 0.016), (b - 0.005, b + w, b + w - 0.016, b + w)):
        board(x0, x1, foot, z1, 0.015, "bt" + ("l" if x0 < a - 0.01 else "r"))
        board(o0, o1, foot, z1 + w, 0.024, "bt" + ("r" if x0 < a - 0.01 else "l"))
    board(a - w + 0.016, b + w - 0.016, z1 - 0.005, z1 + w - 0.016, 0.015, "lrt")
    board(a - w + 0.016, b + w - 0.016, z1 + w - 0.016, z1 + w, 0.024, "lr")
    if h.kind == "window":
        y0, y1 = sorted((y - s * 0.02, y + s * 0.055))
        p.bevel_box((a - w - 0.025, y0, z0 - 0.022), (b + w + 0.025, y1, z0 + 0.003), 0.008, "trim", TRIM)
        board(a - w, b + w, z0 - 0.09, z0 - 0.022, 0.014, "t")


def sashes(p: Mesh, h: Hole, out: int) -> None:
    """A window's sashes as one sees them from within: `grandmother` only has their outsides. Upper sash behind the lower, small panes, a brass catch where they meet."""
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    y = lambda d: outer - out * d
    face = lambda x0, c0, x1, c1, d: p.poly([(x0, y(d), c0), (x1, y(d), c0), (x1, y(d), c1), (x0, y(d), c1)][:: 1 if out > 0 else -1], "trim", TRIM)
    pair = h is HOLES["w_living"]
    m = (h.a + h.b) / 2
    if pair:
        face(m - 0.02, h.z0, m + 0.02, h.z1, 0.0675)
    grid = (3, 1) if h is HOLES["w_sink"] else (3, 2)
    for x0, x1 in ((h.a, m - 0.02), (m + 0.02, h.b)) if pair else ((h.a, h.b),):
        mid = (h.z0 + h.z1) / 2
        for c0, c1, d, t in ((mid - 0.018, h.z1, 0.0445, 0.04), (h.z0, mid + 0.018, 0.0675, 0.045)):
            for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
                face(*q, d)
            for i in range(1, grid[0]):
                g = x0 + t + (x1 - x0 - 2 * t) * i / grid[0]
                face(g - 0.01, c0 + t, g + 0.01, c1 - t, d - 0.004)
            for j in range(1, grid[1]):
                g = c0 + t + (c1 - c0 - 2 * t) * j / grid[1]
                face(x0 + t, g - 0.01, x1 - t, g + 0.01, d - 0.0045)
        u, y0 = (x0 + x1) / 2, sorted((y(0.0675), y(0.092)))
        p.box((u - 0.025, y0[0], mid + 0.018), (u + 0.025, y0[1], mid + 0.027), "metal", BRASS, skip="b")


def arch(p: Mesh, h: Hole, rise: float = 0.42, n: int = 14) -> None:
    """A plaster arch as every builder made one that year: straight up, then round, no wood on it. Its corners are filled on both faces."""
    m, half, spring = (h.a + h.b) / 2, (h.b - h.a) / 2, h.z1 - rise
    t = np.linspace(math.pi, 0, n + 1)
    x, z = m + half * np.cos(t), spring + rise * np.abs(np.sin(t)) ** 0.8
    tint = (0.46, 0.43, 0.385, 0)
    ring = [(h.a, 0.0), *zip(x, z, strict=True), (h.b, 0.0)]
    v = np.array([(u, y, w) for y in (h.lo, h.hi) for u, w in ring])
    k = len(ring)
    p.add(v, [(i + 1, i, k + i, k + i + 1) for i in range(k - 1)], "plaster", tint, smooth=True)
    for y, s, name in ((h.lo, 1, "living"), (h.hi, -1, "dining")):
        _, _, mat, paper = STYLE[name]["bands"][0]
        for i in range(n):
            q = [(x[i], y, z[i]), (x[i + 1], y, z[i + 1]), (x[i + 1], y, h.z1), (x[i], y, h.z1)]
            q = [v_ for j, v_ in enumerate(q) if j < 2 or v_[2] - q[3 - j][2] > 1e-4]
            if len(q) > 2:
                p.poly(q[::s], mat, paper)


def niche(p: Mesh, h: Hole) -> None:
    """For a telephone, as the company and the plasterer agreed on in 1948: round at the top, a shelf, a slot for the book below it."""
    a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
    cream, m, half = (0.47, 0.45, 0.40, 0), (a + b) / 2, (b - a) / 2
    ring = [(a, z0), *((m + half * math.cos(t), z1 - 0.13 + 0.13 * math.sin(t)) for t in np.linspace(math.pi, 0, 9)), (b, z0)]
    k = len(ring)
    p.add(np.array([(u, y, w) for y in (lo, hi) for u, w in ring]), [(i + 1, i, k + i, k + i + 1) for i in range(k - 1)], "plaster", cream, smooth=True)
    p.poly([(u, lo, w) for u, w in ring], "plaster", dim(cream, 0.92))
    _, _, mat, paper = STYLE["hall"]["bands"][0]
    for (u0, w0), (u1, w1) in pairwise(ring[1:-1]):
        q = [(u1, hi, w1), (u0, hi, w0), (u0, hi, z1), (u1, hi, z1)]
        q = [v for i, v in enumerate(q) if i < 2 or z1 - q[3 - i][2] > 1e-4]
        if len(q) > 2:
            p.poly(q, mat, paper)
    p.poly([(b, lo, z0), (a, lo, z0), (a, hi, z0), (b, hi, z0)][::-1], "trim", TRIM)
    p.bevel_box((a - 0.03, hi - 0.01, z0 - 0.024), (b + 0.03, hi + 0.045, z0 + 0.002), 0.008, "trim", TRIM)
    p.box((a - 0.012, hi, z0 - 0.09), (b + 0.012, hi + 0.012, z0 - 0.024), "trim", TRIM, skip="ft")
    # The company's cover over the hole its wire came out of.
    with at(p, (m + 0.06, lo + 0.0005, z0 + 0.07), 180):
        p.box((-0.022, -0.008, -0.032), (0.022, 0, 0.032), "plastic", srgb("#5a3a20", "plastic"), skip="k")


def hinge(h: Hole) -> tuple[tuple[float, float, float], float]:
    """Where a leaf turns, and which way it points."""
    turn = {(-1, 1): h.swing, (-1, -1): -h.swing, (1, 1): 180 - h.swing, (1, -1): 180 + h.swing}[(h.hinge, h.into)]
    return (h.a + 0.022 if h.hinge < 0 else h.b - 0.022, (h.hi if h.into > 0 else h.lo) - h.into * 0.022, 0), turn


# --- Doors
def leaf(p: Mesh, w: float, h: float, tint: Tint = TRIM, mat: str = "trim", t: float = 0.0175, sides: Sequence[int] = (-1, 1), panes: bool = False, knob: bool = True, plain: int = 0) -> None:
    """Five panels one over the other, from the hinge along x; a china knob and a long brass plate. panes: the kitchen's outer door, three small lights stepping up over two panels. plain: the side
    that lies against a wall, where nobody looks."""
    for s in sides:
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            if s == plain:
                quad(p, 0, 0.012, w, h, mat, tint)
                continue
            if panes:
                holes = [(0.12, 0.2, w - 0.12, 0.62), (0.12, 0.74, w - 0.12, 1.12)]
                glass = [(w / 2 - 0.27 + 0.19 * k, 1.27 + 0.13 * (2 - k), w / 2 - 0.11 + 0.19 * k, 1.49 + 0.13 * (2 - k)) for k in range(3)]
            else:
                c, tall = 0.092, (h - 0.012 - 0.17 - 0.1 - 4 * 0.092) / 5
                holes, glass = [(0.108, 0.182 + i * (tall + c), w - 0.108, 0.182 + i * (tall + c) + tall) for i in range(5)], []
            if panes:
                lay(p, 0.012, [(0, h), (w, h)], [*holes, *glass], [(-1e9, -1e9, 1e9, 1e9, mat, tint)])
            else:  # two stiles, and rails between them
                a, b = holes[0][0], holes[0][2]
                for q in ((0, 0.012, a, h), (b, 0.012, w, h), *((a, lo, b, hi) for lo, hi in zip((0.012, *(o[3] for o in holes)), (*(o[1] for o in holes), h), strict=True))):
                    quad(p, *q, mat, tint)
            for x0, z0, x1, z1 in holes:
                sunk(p, x0, z0, x1, z1, mat, tint)
            for x0, z0, x1, z1 in glass:
                frame(p, x0 - 0.012, z0 - 0.012, x1 + 0.012, z1 + 0.012, 0.014, 0.008, mat, tint)
                if len(sides) == 1:
                    quad(p, x0, z0, x1, z1, "glass_dark", PLAIN, 0.008)
                    continue
                lay4(p, x0, 0, z0, x1, t, z1)
                if s < 0:
                    p.clear(points=[(x0, t, z0), (x1, t, z0), (x1, t, z1), (x0, t, z1)])
            at_ = (w - 0.058 if knob else 0.058) if s < 0 else 0.058
            with at(p, (at_, 0, 0.94)):
                quad(p, -0.02, -0.1, 0.02, 0.06, "chrome", BRASS_C, -0.003)
                quad(p, -0.004, -0.075, 0.004, -0.045, "rubber", y=-0.0045)
                china(p)
    p.poly([(0, -t, h), (w, -t, h), (w, t, h), (0, t, h)], mat, tint)
    if len(sides) > 1:
        p.poly([(w, -t, 0.012), (w, t, 0.012), (w, t, h), (w, -t, h)], mat, tint)
        p.poly([(0, t, 0.012), (0, -t, 0.012), (0, -t, h), (0, t, h)], mat, tint)


def sunk(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str, tint: Tint, deep: float = 0.011) -> None:
    """A panel let into its frame, its edges sloping down to it."""
    v = [(x, y, z) for q, y in ((0, 0.0), (0.013, deep)) for x, z in ((x0 + q, z0 + q), (x1 - q, z0 + q), (x1 - q, z1 - q), (x0 + q, z1 - q))]
    p.add(np.array(v), [*((i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)), (4, 5, 6, 7)], mat, tint)


def china(p: Mesh, mat: str = "glaze", tint: Tint = CHINA, k: float = 1.0) -> None:
    """A knob toward -y."""
    with at(p, pitch=90):
        p.lathe([(0.011 * k, 0), (0.012 * k, 0.022 * k), (0.028 * k, 0.041 * k), (0.0005, 0.062 * k)], mat, 7, tint=tint)


def front(p: Mesh, w: float, h: float, t: float = 0.022) -> None:
    """The front door, held open: dark red outside, ivory within; four panels and a fan of glass over them, as `House.door` draws it from the street."""
    m, red = w / 2, ("paint", srgb("#7c1a18"))
    spring, rx, rz, low = 1.62, 0.3, 0.24, 1.56
    c, g = 0.115, 0.055
    for s, (mat, tint) in ((-1, red), (1, ("trim", TRIM))):
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            holes = [(x0, z0, x1, z1) for x0, x1 in ((c, m - g), (m + g, w - c)) for z0, z1 in ((0.2, 0.75), (0.93, 1.5))]
            lay(p, 0.012, [(0, low), (w, low)], holes, [(-1e9, -1e9, 1e9, 1e9, mat, tint)])
            for q in holes:
                sunk(p, *q, mat, tint, 0.014)
            an = np.linspace(math.pi, 0, 11)
            x, z = m + rx * np.cos(an), spring + rz * np.sin(an)
            v = [(0, low), (m - rx, low), (m + rx, low), (w, low), (w, h), (0, h), *zip(x, z, strict=True), *((q, h) for q in x)]
            n = len(an)
            faces = [(0, 1, 6, 6 + n, 5), (2, 3, 4, 6 + 2 * n - 1, 6 + n - 1), (1, 2, 6 + n - 1, 6), *((6 + i, 6 + i + 1, 6 + n + i + 1, 6 + n + i) for i in range(n - 1))]
            p.add(np.array([(q, 0, r) for q, r in v]), faces, mat, tint)
            p.poly([(q, 0.012, r) for q, r in zip(x[::-1], z[::-1], strict=True)][::-1], "curtain", (0.6, 0.57, 0.48, 0))
            p.tube([(q, -0.002, r) for q, r in zip(x, z, strict=True)] + [(m - rx, -0.002, spring)], 0.009, mat, 4, tint, caps=False)
            for q in np.linspace(0, math.pi, 6)[1:-1]:
                p.tube([(m, 0.006, spring), (m + rx * math.cos(q), 0.006, spring + rz * math.sin(q))], 0.005, mat, 3, tint, caps=False)
            k = w - 0.065 if s < 0 else 0.065
            with at(p, (k, 0, 0.95)):
                p.box((-0.024, -0.005, -0.12), (0.024, 0, 0.24), "chrome", BRASS_C, skip="k")
                china(p, "chrome", BRASS_C)
                with at(p, (0, -0.005, 0.17), pitch=90):
                    p.lathe([(0.015, 0), (0.013, 0.01), (0.0005, 0.011)], "chrome", 8, tint=BRASS_C)
            if s < 0:
                p.box((0.04, -0.003, 0.03), (w - 0.04, 0, 0.17), "metal", (*BRASS[:3], 0.25), skip="k")
    p.box((0, -t, 0.012), (w, t, h), "trim", TRIM, skip="fkb")

