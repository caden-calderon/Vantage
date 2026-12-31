"""What holds the retired teachers' house up: walls, mouldings, floors laid strip by strip, ceilings, windows from within, doors. As tools/gran/gwalls.py, for a colonial of 1931 whose owners paint their woodwork themselves, every third summer:
broad flat casings with a raised band, doors of six panels with knobs of white china, a picture rail nowhere, a crown at the ceiling. Everything stands on z 0 = the floor of its storey; build_candles.py lifts it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from bwalls import along, corner, hinge, lay4
from caplan import (
    BREAST,
    CEIL,
    CEIL_UP,
    DOORWAY,
    FOOT,
    HEAD,
    HOLES,
    HOLES_UP,
    LEFT,
    LIP,
    PATHS,
    PATHS_UP,
    RISE,
    ROOMS,
    SIDE,
    TREAD,
    UP,
    UPPER,
    WELL,
    X0,
    X1,
    Y0,
    Y1,
    D,
    Hole,
    open_,
    rects,
    solid,
    within,
)
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import coat, lay
from things import at, dim, patch, quad

Box = tuple[float, float, float, float]
TRIM: Tint = (0.485, 0.47, 0.425, 0.05)
"""Enamel, warm white."""
CEILING: Tint = (0.47, 0.465, 0.44, 0)
OAK: Tint = (0.40, 0.44, 0.545, 0.05)
NIGHT = coat("#14202a")
"""As the front door is painted in `candles()`."""
BRASS, BRASS_C = srgb("#a87c34", "metal"), srgb("#b08a40", "chrome")
CHINA = srgb("#e8e2d2", "glaze")
SPARE = (0.52, 0.55, 0.60, 0.1)
"""On `trim`: the painted boards of the room without a candle, a grey blue worn through at the bed."""
SECRET = srgb("#a8946c", "trim")
"""The matchboard behind the shelves: cream once, and nobody has painted here since. Dark enough not to throw the lamp about."""

CASING = 0.09
CASE = ((0.0, 0.0), (0.0, 0.0125), (0.003, 0.0150), (0.010, 0.0150), (0.013, 0.0125), (0.066, 0.0125), (0.069, 0.0165), (0.074, 0.0215), (0.086, 0.0230), (0.090, 0.0205), (0.090, 0.0))
"""A casing across, from its edge at the opening outward, and how far it stands out: a bead, a flat, a raised band."""
SKIRT = ((0.018, 0.0), (0.018, 0.145), (0.015, 0.152), (0.008, 0.160), (0.006, 0.170), (0.0, 0.174))
CAP = ((0.0, 0.838), (0.010, 0.842), (0.013, 0.858), (0.026, 0.868), (0.034, 0.874), (0.034, 0.886), (0.0, 0.890))


def crown(top: float) -> tuple[tuple[float, float], ...]:
    return tuple((d, top - q) for d, q in ((0.0, 0.092), (0.010, 0.088), (0.012, 0.074), (0.020, 0.066), (0.034, 0.050), (0.056, 0.034), (0.070, 0.028), (0.074, 0.012), (0.074, 0.0)))


PAPER: dict[str, tuple[str, Tint]] = {
    "library": ("plaster", srgb("#d6c294", "plaster")), "hall": ("wallpaper_small", srgb("#d3c39e", "wallpaper_small")), "dining": ("wallpaper", srgb("#aeb294", "wallpaper")), "kitchen": ("plaster", srgb("#e2d6b4", "plaster")),
    "secret": ("trim", SECRET), "landing": ("wallpaper_small", srgb("#d3c39e", "wallpaper_small")), "spare": ("wallpaper_small", srgb("#b4bdc4", "wallpaper_small")), "bedroom": ("wallpaper", srgb("#c4aea2", "wallpaper")),
}
WAINSCOT = {"hall": 0.52, "dining": 0.60}
"""Rooms with panels up to CAP, and how wide one is."""
BARE = {"secret"}


# --- Walls
def moulding(p: Mesh, x0: float, x1: float, prof: Sequence[tuple[float, float]], mat: str, tint: Tint, e0: int = 0, e1: int = 0) -> None:
    """A profile drawn along a wall. e0, e1: what happens at its ends: 1 mitred into a corner of the room, -1 round a corner that juts out, 0 sawn off."""
    n = len(prof)
    v = [(x0 + e0 * d, -d, z) for d, z in prof] + [(x1 - e1 * d, -d, z) for d, z in prof]
    p.add(np.array(v), [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], mat, tint)
    for e, turn, base in ((e0, 1, 0), (e1, -1, n)):
        if e == 0 and prof is not SKIRT:  # that one ends against a casing as thick as it is
            q = v[base : base + n]
            p.poly((q if prof[0][0] == 0 else [*q, (q[0][0], 0, prof[0][1])])[::turn], mat, tint)


def holes_in(ax: float, ay: float, bx: float, by: float, holes: dict[str, Hole]) -> list[tuple[Box, Hole]]:
    """The holes in a stretch of wall seen from its room, x from its left end, which is b."""
    out, axis = [], "x" if ay == by else "y"
    face, lo, hi = (ay, *sorted((ax, bx))) if axis == "x" else (ax, *sorted((ay, by)))
    start = bx if axis == "x" else by
    for h in holes.values():
        if h.along == axis and min(abs(h.lo - face), abs(h.hi - face)) < 1e-6 and h.a > lo - 1e-6 and h.b < hi + 1e-6:
            if h.kind == "shut" and abs((h.hi if h.into > 0 else h.lo) - face) > 1e-6:
                continue
            u, v = sorted((abs(h.a - start), abs(h.b - start)))
            out.append(((u, h.z0, v, h.z1), h))
    return out


def facing(h: Hole, s: int, up: bool) -> str:
    """The room on one side of a hole, "" for the street and the voids."""
    m, q = (h.a + h.b) / 2, h.hi + 0.02 if s > 0 else h.lo - 0.02
    return next((n for n, r in (UPPER if up else ROOMS).items() if within(r.poly, *((m, q) if h.along == "x" else (q, m)))), "")


def mine(h: Hole, up: bool) -> str:
    """The room a hole is built with: the one its leaf opens into, else the one its high face looks into, else the other."""
    return facing(h, h.into, up) if h.kind in ("door", "shut", "front") else facing(h, 1, up) or facing(h, -1, up)


def panels(p: Mesh, wide: float, step: float, holes: Sequence[Box]) -> None:
    """A wainscot's fields, each framed by a bead that rises and falls, its middle a hair back."""
    cuts = sorted([(0.0, 0.0), (wide, wide), *((a - CASING, b + CASING) for a, c, b, _ in holes if c < 0.9)])
    for (_, x0), (x1, _) in pairwise(cuts):
        n = round((x1 - x0) / step)
        if x1 - x0 < 0.24:
            continue
        for i in range(max(1, n)):
            a, b = x0 + (x1 - x0) * i / max(1, n) + 0.045, x0 + (x1 - x0) * (i + 1) / max(1, n) - 0.045
            z0, z1 = 0.225, 0.79
            v = [(x, -d, z) for q, d in ((0.0, 0.0), (0.006, 0.0085), (0.014, 0.0095), (0.021, 0.003), (0.024, 0.0005)) for x, z in ((a + q, z0 + q), (b - q, z0 + q), (b - q, z1 - q), (a + q, z1 - q))]
            p.add(np.array(v), [(k * 4 + i_, k * 4 + (i_ + 1) % 4, k * 4 + 4 + (i_ + 1) % 4, k * 4 + 4 + i_) for k in range(4) for i_ in range(4)], "trim", TRIM)


def boards_up(p: Mesh, wide: float, top: float, holes: Sequence[Box], step: float = 0.118) -> None:
    """Matchboard: a line of shadow and a bead between each two."""
    n = max(1, round(wide / step))
    for i in range(1, n):
        x = wide * i / n
        z = 0.1
        stops = sorted((c - 0.02 if c > 0.1 else 0.1, d + 0.07) for a, c, b, d in holes if a - 0.07 < x < b + 0.07)
        for lo, hi in [*stops, (top - 0.01, top)]:
            if lo > z + 0.02:
                quad(p, x - 0.0024, z, x + 0.0024, lo, "trim", dim(SECRET, 0.42), -0.0008)
                quad(p, x + 0.0050, z, x + 0.0066, lo, "trim", dim(SECRET, 0.70), -0.0008)
            z = max(z, hi)


def dress(p: Mesh, wide: float, name: str, side: str, holes: Sequence[tuple[Box, Hole]], e0: int, e1: int, top: float) -> None:
    """One wall along x at y 0, seen from -y: what it is covered with and the mouldings on it, which stop at the casings."""
    mat, tint = PAPER[name]
    first, bands = len(p.faces), [(-1e9, -1e9, 1e9, 1e9, mat, tint)]
    boxes = [b for b, _ in holes]
    if name in WAINSCOT:
        bands.append((-1e9, -1e9, 1e9, 0.86, "trim", TRIM))
    if name == "kitchen" and side == "N":
        bands.append((-1e9, -1e9, 1e9, 1.42, "tile", srgb("#d8d2c0", "tile")))
    low = 0.0 if any(b[1] < 0.01 for b in boxes) else 0.0 if name in BARE or (name, side) == ("kitchen", "N") else 0.12
    lay(p, low, [(0, top), (wide, top)], boxes, bands)
    for i in range(first, len(p.faces)):
        if p.mats[i] == "tile":
            p.uvs[i] = p.uvs[i] * 1.39
    if name in BARE:
        boards_up(p, wide, top, boxes)
        moulding(p, 0, wide, ((0.012, 0.0), (0.012, 0.09), (0.0, 0.096)), "trim", dim(SECRET, 0.96), e0, e1) if not any(b[1] < 0.01 for b in boxes) else None
        return
    if name != "library":  # there the shelves have a cornice of their own, and bring the crown with them
        moulding(p, 0, wide, crown(top), "trim", TRIM, e0, e1)
    for prof in (SKIRT, *((CAP,) if name in WAINSCOT else ())):
        z = prof[0][1] if prof is SKIRT else 0.84
        x, e = 0.0, e0
        for (a, z0, b, z1), h in [*sorted((q for q in holes if q[0][1] - 0.13 < z + 0.04 and q[0][3] > z), key=lambda q: q[0][0]), ((wide, 0, wide, 0), None)]:
            w = CASING if h is not None else 0.0
            if a - w - x > 0.012:
                moulding(p, x, a - w, prof, "trim", TRIM, e, e1 if h is None else 0)
            x, e = max(x, b + w), 0
    if name in WAINSCOT:
        panels(p, wide, WAINSCOT[name], boxes)


def room(a: Asset, name: str) -> None:
    """Walls, ceiling, floor of one room, and the holes that belong to it."""
    up = name in UPPER
    rooms, holes, top = (UPPER, HOLES_UP, CEIL_UP) if up else (ROOMS, HOLES, CEIL)
    p, q = a.near, rooms[name].poly
    n = len(q)
    for i in range(n):
        (ax, ay), (bx, by) = q[i], q[(i + 1) % n]
        yaw = round(math.degrees(math.atan2(ay - by, ax - bx)))
        side = {0: "N", 90: "W", -90: "E"}.get(yaw, "S")
        if (name, side) in (("hall", "W"), ("landing", "W")):
            stair_wall(p, up)
            continue
        if (name, side) == ("hall", "N"):  # it stands beside the flight only
            bx = SIDE
        wide = math.hypot(bx - ax, by - ay)
        if name == "library" and ax == bx == BREAST[2]:
            continue  # cafire.py has it
        if name == "secret" and side == "S":  # the flight comes down over it
            secret_end(p)
            continue
        if name == "secret" and side == "W":
            secret_side(p, holes_in(ax, ay, bx, by, holes))
            continue
        with at(p, (bx, by, 0), yaw):
            dress(p, wide, name, side, holes_in(ax, ay, bx, by, holes), corner(q, (i + 1) % n) if (name, side) != ("hall", "N") else 0, corner(q, i), top)
    hole_in = {"landing": [(LEFT, WELL, SIDE, HEAD)], "hall": [(LEFT, WELL, SIDE, 4.0)], "secret": [(LEFT, 4.10, SIDE, HEAD)]}.get(name, [])
    first = len(p.faces)
    sheet(p, rects(q, hole_in if name != "landing" else []), top, "plaster", CEILING, down=True)
    if name == "secret":
        for i in range(first, len(p.faces)):
            p.mats[i], p.tints[i] = "trim", np.tile(np.array(dim(SECRET, 1.02)), (len(p.tints[i]), 1))
    under(p, name, hole_in if name == "landing" else [])
    walk = [(x0, y0, x1, y1) for x0, y0, x1, y1 in rects(q, [(LEFT, FOOT, SIDE, 4.0)] if name == "hall" else hole_in if name == "landing" else [])]
    if name == "secret":
        walk = [(LEFT, 4.40, 0.05, Y1)]
    for b in walk:
        a.floor([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])], 0, rooms[name].floor)
    for h in holes.values():
        if mine(h, up) == name:
            hole(a, h, up)


def stair_wall(p: Mesh, up: bool) -> None:
    """The wall with the forty photographs: papered in one go from the front door to the landing's far end. Below, as far as the ceiling goes, it is dressed like the others; over the flight it is one sheet up to the ceiling of the
    upper floor. Upstairs only what lies beyond the well, and before it."""
    mat, tint = PAPER["hall"]
    if up:
        hs = holes_in(LEFT, 6.10, LEFT, Y0, HOLES_UP)
        for y0, y1 in ((Y0, WELL), (HEAD, 6.10)):
            with at(p, (LEFT, y0, 0), 90):
                inside = [((u - y0 + Y0, c, v - y0 + Y0, d), h) for (u, c, v, d), h in hs if y0 < h.a < y1]
                dress(p, y1 - y0, "landing", "W", inside, 1 if y0 == Y0 else 0, 1 if y1 == 6.10 else 0, CEIL_UP)
        with at(p, (LEFT, WELL, 0), 90):  # its crown runs on over the flight
            moulding(p, 0, HEAD - WELL, crown(CEIL_UP), "trim", TRIM, 0, 0)
        return
    past = WELL - Y0
    with at(p, (LEFT, Y0, 0), 90):
        hs = holes_in(LEFT, 4.0, LEFT, Y0, HOLES)
        dress(p, FOOT - 0.02 - Y0, "hall", "W", hs, 1, 0, CEIL)
        a, b = FOOT - 0.02 - Y0, past
        p.poly([(a, 0, 0), (b, 0, 0), (b, 0, CEIL), (a, 0, CEIL)], mat, tint)
        moulding(p, a, b, crown(CEIL), "trim", TRIM, 0, 0)
        w = HEAD - Y0
        p.poly([(b, 0, 0.1), (w, 0, UP - 0.32), (w, 0, UP + CEIL_UP), (b, 0, UP + CEIL_UP)], mat, tint)


def secret_side(p: Mesh, holes: Sequence[tuple[Box, Hole]]) -> None:
    """Its long wall toward the library, from the far end under the stairs to the garden; over the first metre it is cut off by the flight's soffit."""
    y0 = 4.10
    boxes = [b for b, _ in holes]
    with at(p, (LEFT, y0, 0), 90):
        wide = Y1 - y0
        skin = [(-1e9, -1e9, 1e9, 1e9, *PAPER["secret"])]
        lay(p, 0, [(0, soffit(y0)), (HEAD - y0, soffit(HEAD))], [], skin)
        lay(p, 0, [(HEAD - y0, CEIL), (wide, CEIL)], boxes, skin)
        n = round(wide / 0.118)
        for i in range(1, n):
            x = wide * i / n
            top = min(CEIL, soffit(y0 + x)) - 0.004 if x < HEAD - y0 else CEIL
            z0 = 2.334 if DOORWAY[0] - 0.1 < x + y0 < DOORWAY[1] + 0.1 else 0.0
            quad(p, x - 0.0024, z0, x + 0.0024, top, "trim", dim(SECRET, 0.42), -0.0008)
            quad(p, x + 0.0050, z0, x + 0.0066, top, "trim", dim(SECRET, 0.70), -0.0008)


def slope(y: float) -> float:
    """Height of the line that touches all the nosings."""
    return RISE + (y - FOOT + 0.028) * RISE / TREAD


def soffit(y: float) -> float:
    """The underside of the flight, boarded in."""
    return min(CEIL, slope(y) - 0.30)


def secret_end(p: Mesh) -> None:
    """Under the stairs: the low end wall, the slope over it, and the cheek beside it."""
    y = 4.10
    z = soffit(y)
    m, t = PAPER["secret"]
    with at(p, (0.05, y, 0), 180):  # x from its left end, which is the kitchen's side
        wide = 0.05 - LEFT
        cut = 0.05 - SIDE
        p.poly([(0, 0, 0), (cut, 0, 0), (cut, 0, CEIL), (0, 0, CEIL)], m, t)
        p.poly([(cut, 0, 0), (wide, 0, 0), (wide, 0, z), (cut, 0, z)], m, t)
        for i in range(1, 14):
            x = wide * i / 14
            quad(p, x - 0.0024, 0, x + 0.0024, z if x > cut else CEIL, "trim", dim(SECRET, 0.42), -0.0008)
    e = HEAD
    p.poly([(LEFT, y, z), (LEFT, e, soffit(e)), (SIDE, e, soffit(e)), (SIDE, y, z)], m, dim(t, 0.98))
    p.poly([(SIDE, y, z), (SIDE, e, soffit(e)), (SIDE, e, CEIL), (SIDE, y, CEIL)], m, t)
    p.poly([(LEFT, e, soffit(e)), (LEFT, e, CEIL), (SIDE, e, CEIL), (SIDE, e, soffit(e))], m, t) if soffit(e) < CEIL - 0.002 else None
    for x in np.linspace(LEFT, SIDE, 9)[1:-1]:  # boards run up it
        p.poly([(x - 0.0024, y, z - 0.0008), (x - 0.0024, e, soffit(e) - 0.0008), (x + 0.0024, e, soffit(e) - 0.0008), (x + 0.0024, y, z - 0.0008)], m, dim(SECRET, 0.42))


def walls(a: Asset) -> None:
    """What stops a body below. Under and beside the flight nothing may count that reaches somebody on its steps: castairs.py has the rail, and what stands in the secret room under it begins further back."""
    for x0, y0, x1, y1 in solid():
        if x0 < SIDE and x1 > LEFT and y0 >= FOOT and y1 < 4.4:
            if x1 > SIDE:
                a.solid_box(max(x0, SIDE), y0, x1, y1)
            if x0 < LEFT:
                a.solid_box(x0, y0, LEFT, y1)
            continue
        a.solid_box(x0, y0, x1, y1)


def walls_up(a: Asset) -> None:
    for b in solid(True):
        a.solid_box(*b)


# --- Floors
def sheet(p: Mesh, boxes: Sequence[Box], z: float, mat: str, tint: Tint, down: bool = False) -> None:
    for x0, y0, x1, y1 in boxes:
        p.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)][:: -1 if down else 1], mat, tint)


def tread(x: float, y: float, up: bool = False) -> float:
    """0 to 1: how worn the floor is there."""
    best = 9.0
    for road in PATHS_UP if up else PATHS:
        for (ax, ay), (bx, by) in pairwise(road):
            d = np.array([bx - ax, by - ay])
            s = float(np.clip(((x - ax) * d[0] + (y - ay) * d[1]) / (d @ d), 0, 1))
            best = min(best, math.hypot(x - ax - d[0] * s, y - ay - d[1] * s))
    return float(np.exp(-((best / 0.32) ** 2)))


def boards(p: Mesh, boxes: Sequence[Box], seed: int, tint: Tint, up: bool = False, wide: float = 0.083, mat: str = "oak", gap: Tint = (0.10, 0.09, 0.08, 0.0), vary: float = 0.085) -> None:
    """Strip flooring along x: boards of all lengths, joints staggered, no two of one colour. They share their corners, so that the light on them has no seams; a dark hair of wax and dust between them."""
    rng = np.random.default_rng(seed)
    for x0, y0, x1, y1 in boxes:
        n = max(1, round((y1 - y0) / wide))
        line = lambda j, y0=y0, y1=y1, n=n: y0 + (y1 - y0) * j / n
        rows: list[list[float]] = []
        for j in range(n):
            cuts, x = [x0], x0 + rng.uniform(0.3, 2.6)
            while x < x1 - 0.2:
                if not (rows and min(abs(x - c) for c in rows[-1]) < 0.14):
                    cuts.append(round(float(x), 4))
                x += rng.uniform(1.1, 2.9)
            rows.append([*cuts, x1])
        # Between two rows runs a dark hair of wax and dust. It is a face of the same sheet: by itself each would want a place of its own on the map of the light, with a gap round it
        half = [0.0, *(0.0008 * rng.uniform(0.5, 1.25, n - 1)), 0.0]
        index: dict[tuple[float, int, int], int] = {}
        faces, tints, uvs = [], [], []
        place = lambda c: (c[0], line(c[1]) + c[2] * half[c[1]])  # noqa: B023
        lines = [sorted({*(rows[k - 1] if k > 0 else []), *(rows[k] if k < n else [])}) for k in range(n + 1)]
        for j, cuts in enumerate(rows):
            for a, b in pairwise(cuts):
                k, warm, du, dv = rng.normal(1, vary), rng.normal(0, vary * 0.35), rng.uniform(0, 5), rng.uniform(0, 5)
                low, high = [x for x in lines[j] if a <= x <= b], [x for x in lines[j + 1][::-1] if a <= x <= b]
                corners = [(x, j, 1) for x in low] + [(x, j + 1, -1) for x in high]
                faces.append([index.setdefault(c, len(index)) for c in corners])
                pos = [place(c) for c in corners]
                worn = [tread(*q, up) for q in pos]
                hue = np.array([tint[0] * (1 + warm), tint[1], tint[2] * (1 - warm)]) * k
                tints.append(np.array([(*(hue * (1 + np.array([0.10, 0.11, 0.13]) * w)), tint[3] + 0.2 * w) for w in worn]))
                uvs.append(np.array([(y + du, x + dv) for x, y in pos]))
        for j in range(1, n):
            corners = [(x, j, -1) for x in lines[j]] + [(x, j, 1) for x in lines[j][::-1]]
            faces.append([index.setdefault(c, len(index)) for c in corners])
            tints.append(np.tile(np.array(gap, float), (len(corners), 1)))
            uvs.append(np.array([(y, x) for x, y in map(place, corners)]))
        first = len(p.faces)
        patch(p, np.array([(*place(c), 0) for c in index]), faces, mat, tints, smooth=False)
        p.uvs[first:] = uvs
        ends = []
        for j, cuts in enumerate(rows):
            for x in cuts[1:-1]:
                k = 0.0008 * rng.uniform(0.5, 1.5)
                ends.append([(x - k, line(j)), (x + k, line(j)), (x + k, line(j + 1)), (x - k, line(j + 1))])
        p.add(np.array([(*q, 0.0005) for g in ends for q in g]), [range(4 * i, 4 * i + 4) for i in range(len(ends))], mat, gap)


def squares(p: Mesh, boxes: Sequence[Box], size: float = 0.2286) -> None:
    """Rubber tiles of 1950, brick red and cream, waxed; they have worn pale from the sink to the stove."""
    red, cream = srgb("#8c4a3a", "linoleum"), srgb("#cdbf9c", "linoleum")
    ox, oy = min(b[0] for b in boxes), min(b[1] for b in boxes)
    for x0, y0, x1, y1 in boxes:
        xs, ys = ([lo, *(o + size * k for k in range(1, 60) if lo + 0.004 < o + size * k < hi - 0.004), hi] for lo, hi, o in ((x0, x1, ox), (y0, y1, oy)))
        gx, gy = np.meshgrid(xs, ys)
        n = len(xs)
        faces, tints = [], []
        for j in range(len(ys) - 1):
            for i in range(n - 1):
                f = (j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
                k = 1 + 0.06 * math.sin(i * 7.1 + j * 3.3)
                c = red if (i + j) % 2 else cream
                pos = [(xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
                faces.append(f)
                tints.append(np.array([(*(s * k * (1 + (0.12 if c is red else -0.05) * tread(*w)) for s in c[:3]), 0.05 + 0.2 * tread(*w)) for w in pos]))
        patch(p, np.c_[gx.ravel(), gy.ravel(), gx.ravel() * 0], faces, "linoleum", tints, smooth=False)


def under(p: Mesh, name: str, out: Sequence[Box] = ()) -> None:
    """What the room stands on."""
    up = name in UPPER
    q = (UPPER if up else ROOMS)[name].poly
    if name == "kitchen":
        squares(p, rects(q))
    elif name == "spare":
        boards(p, rects(q), 41, SPARE, True, 0.135, "trim", (0.12, 0.12, 0.12, 0))
    elif name == "hall":
        boards(p, rects(q, [(LEFT, FOOT + 0.05, SIDE - 0.02, 4.0)]), 5, OAK)
    elif name == "secret":
        boards(p, rects(q), 9, dim(OAK, 0.92), wide=0.105)
    else:
        boards(p, rects(q, out), len(name) * 7, OAK, up)


# --- Holes
def hole(a: Asset, h: Hole, up: bool) -> None:
    """Jambs, casings on the sides one sees, a stool under a window, a leaf in a door."""
    p = a.near
    outer = h.kind in ("window", "front", "light", "round")
    out = 0 if not outer else -1 if h.along == "x" and h.lo < Y0 else 1
    """on which side the street is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    if h.kind == "round":
        porthole(p, h)
        return
    if h is HOLES["secret"]:  # bare jambs of the same boards; from the library's side it does not exist
        with along(p, h):
            lay4(p, h.a, h.lo, 0, h.b, h.hi, h.z1, dim(SECRET, 0.94), sill=False)
            for x0, x1, c0, c1 in ((h.a - 0.07, h.a, 0, h.z1 + 0.07), (h.b, h.b + 0.07, 0, h.z1 + 0.07), (h.a, h.b, h.z1, h.z1 + 0.07)):
                p.box((x0, h.hi, c0), (x1, h.hi + 0.014, c1), "trim", dim(SECRET, 0.97), skip="f")
            p.box((h.a, h.lo, 0), (h.b, h.hi, 0.001), "oak", dim(OAK, 0.8), skip="blr")
        x0, y0, x1, y1 = h.lo, h.a, h.hi, h.b
        a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, "wood")
        return
    with along(p, h):
        x0, x1, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "window":
            lay4(p, x0, lo, z0, x1, hi, z1, TRIM)
            sashes(p, h, out)
        elif h.kind == "light":  # a pane beside the front door, over a panel
            lay4(p, x0, lo - 0.03, z0, x1, hi, z1, TRIM)
            s = -out  # its bars from within
            for j in range(1, 4):
                g = z0 + (z1 - z0) * j / 4
                p.box((x0, 0.055, g - 0.009), (x1, 0.07, g + 0.009), "trim", TRIM, skip="flr" if s > 0 else "klr")
        else:
            t = 0.018
            deep = (lo, hi) if h.kind != "shut" else (hi - 0.075, hi) if h.into > 0 else (lo, lo + 0.075)
            lay4(p, x0 + t, deep[0], z0, x1 - t, deep[1], z1 - t, TRIM, sill=False)
            for y, s in ((lo, 1), (hi, -1)):  # the edges a casing leaves in sight
                if (-s in seen) or h.kind == "front":
                    for u0, u1, c0, c1 in ((x0, x0 + t, 0, z1), (x1 - t, x1, 0, z1), (x0 + t, x1 - t, z1 - t, z1)):
                        p.poly([(u0, y, c0), (u1, y, c0), (u1, y, c1), (u0, y, c1)][::s], "trim", TRIM)
            if h.kind == "door":
                m = hi - 0.055 if h.into > 0 else lo + 0.055
                for b in ((x0 + t, 0, x0 + t + 0.011, z1 - t), (x1 - t - 0.011, 0, x1 - t, z1 - t), (x0 + t, z1 - t - 0.011, x1 - t, z1 - t)):
                    p.box((b[0], m - 0.018, b[1]), (b[2], m + 0.018, b[3]), "trim", TRIM, skip="b")
        for y, s in ((lo, -1), (hi, 1)):
            if s in seen and h.kind != "light" and h is not HOLES["front"]:
                casing(p, h, y, s)
        if h is HOLES["front"]:
            entrance(p, h)
        if h.kind == "shut":  # it stands near the face it is seen from, a finger back
            face, s = (hi, -1) if h.into > 0 else (lo, 1)
            with at(p, ((x0 if s > 0 else x1) + s * 0.018, face + s * 0.042, 0), 0 if s > 0 else 180):
                p.box((-0.018, -0.042, 0), (x1 - x0 - 0.018, 0.0, 0.0125), "oak", dim(OAK, 0.86), skip="blrk")
                leaf(p, x1 - x0 - 0.036, z1 - 0.022, sides=(-1,), knob=h.hinge * s < 0)
        elif h.kind in ("door", "front"):
            with at(p, *hinge(h)):
                kind = "front" if h is HOLES["front"] else "back" if h is HOLES["back"] else ""
                leaf(p, x1 - x0 - 0.044, (2.03 if kind else z1 - 0.03), outer=h.hinge * h.into if kind else 0, kind=kind)
                for z in (0.18, 0.98, 1.76):
                    s = h.hinge * h.into
                    p.tube([(-0.003, -s * 0.021, z), (-0.003, -s * 0.021, z + 0.095)], 0.0062, "metal", 10, BRASS)
                    p.lathe([(0.0062, 0), (0.0045, 0.003), (0.0055, 0.006), (0.0003, 0.011)], "metal", 10, (-0.003, -s * 0.021, z + 0.095), BRASS)
                a.solid_box(0.04, -0.02, x1 - x0 - 0.04, 0.02)
        if open_(h):
            l0, l1 = (0.09, hi) if h is HOLES["front"] else (lo, D - 0.09) if h is HOLES["back"] else (lo, hi)
            p.box((x0, l0, 0), (x1, l1, 0.007), "oak", dim(OAK, 0.86), skip="blr")  # the saddle, hollowed where one steps
            f0, f1 = (0.0, hi) if h is HOLES["front"] else (lo, D) if h is HOLES["back"] else (lo, hi)
            a.floor([(x0, f0), (x1, f0), (x1, f1), (x0, f1)], 0, "wood")


def casing(p: Mesh, h: Hole, y: float, s: int, x: tuple[float, float] | None = None) -> None:
    """One board up, over and down again, its corners mitred, a raised band round its outside; under a window a stool with a round nose and an apron. s: which way the room lies."""
    (a, b), z0, z1, n = x or (h.a, h.b), h.z0, h.z1, len(CASE)
    foot = z0 if h.kind == "window" else 0.0
    ring = lambda x_, z, i, j: [(x_ + i * u, y + s * d, z + j * u) for u, d in CASE]
    v = np.array([*ring(a, foot, -1, 0), *ring(a, z1, -1, 1), *ring(b, z1, 1, 1), *ring(b, foot, 1, 0)])
    f = [(k * n + i, k * n + i + 1, k * n + n + i + 1, k * n + n + i) for k in range(3) for i in range(n - 1)]
    p.add(v, f if s > 0 else [q[::-1] for q in f], "trim", TRIM)
    if h.kind == "window":
        y0, y1 = sorted((y - s * 0.02, y + s * 0.062))
        p.bevel_box((a - CASING - 0.025, y0, z0 - 0.024), (b + CASING + 0.025, y1, z0 + 0.003), 0.009, "trim", TRIM)
        q = np.array([(x_, y + s * d, z0 - 0.024 - u) for x_ in (a - CASING, b + CASING) for u, d in ((0, 0.016), (0.07, 0.0145), (0.082, 0.008), (0.086, 0))])
        g = [(i, i + 1, 5 + i, 4 + i) for i in range(3)]
        p.add(q, g if s < 0 else [w[::-1] for w in g], "trim", TRIM)
        for k, turn in ((0, -1), (4, 1)):
            p.poly([*q[k : k + 4], (q[k][0], y, z0 - 0.024)][:: turn * (1 if s < 0 else -1)], "trim", TRIM)


def entrance(p: Mesh, h: Hole) -> None:
    """The front door from within: one casing round door and side lights, posts between them, a panel under each pane."""
    a, b = HOLES["side1"].a, HOLES["side2"].b
    casing(p, h, h.hi, 1, (a, b))
    z = HOLES["side1"].z0
    for u0, u1 in ((a, HOLES["side1"].b), (HOLES["side2"].a, b)):
        p.poly([(u1, h.hi, 0), (u0, h.hi, 0), (u0, h.hi, z), (u1, h.hi, z)], "trim", TRIM)
        q0, q1, c0, c1 = u0 + 0.045, u1 - 0.045, 0.23, z - 0.06
        v = [(x, h.hi + d, c) for g, d in ((0.0, 0.0), (0.006, 0.0085), (0.014, 0.0095), (0.022, 0.001)) for x, c in ((q0 + g, c0 + g), (q1 - g, c0 + g), (q1 - g, c1 - g), (q0 + g, c1 - g))]
        p.add(np.array(v), [(k * 4 + (i + 1) % 4, k * 4 + i, k * 4 + 4 + i, k * 4 + 4 + (i + 1) % 4) for k in range(3) for i in range(4)], "trim", TRIM)
    for u0, u1 in ((HOLES["side1"].b, h.a), (h.b, HOLES["side2"].a)):
        p.poly([(u1, h.hi, 0), (u0, h.hi, 0), (u0, h.hi, h.z1), (u1, h.hi, h.z1)], "trim", TRIM)


def sashes(p: Mesh, h: Hole, out: int) -> None:
    """Two sashes as one sees them from within, six panes each, the upper behind the lower; bars with a rounded back; stops, a catch, two lifts."""
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    turn = 1 if out < 0 else -1  # 1: one looks toward -y
    y = lambda d: outer - out * d
    pairs = ((h.a, (h.a + h.b) / 2 - 0.02), ((h.a + h.b) / 2 + 0.02, h.b)) if h is HOLES["w_seat"] else ((h.a, h.b),)
    face = lambda a, c, b, d, deep: p.poly([(a, y(deep), c), (b, y(deep), c), (b, y(deep), d), (a, y(deep), d)][::-turn], "trim", TRIM)
    grid = (3, 1) if h is HOLES["w_sink"] else (3, 2)
    if len(pairs) > 1:
        face(pairs[0][1], h.z0, pairs[1][0], h.z1, 0.09)
        for x, s in ((pairs[0][1], -1), (pairs[1][0], 1)):
            v = [(x, y(0.03), h.z0), (x, y(0.09), h.z0), (x, y(0.09), h.z1), (x, y(0.03), h.z1)]
            p.poly(v[:: s * -out], "trim", TRIM)
    for x0, x1 in pairs:
        z0, z1 = h.z0, h.z1
        mid = (z0 + z1) / 2
        for c0, c1, d, t in ((mid - 0.018, z1, 0.0445, 0.04), (z0, mid + 0.018, 0.0675, 0.045)):
            for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
                face(*q, d)
            a, b, c, e, g = x0 + t, c0 + t, x1 - t, c1 - t, 0.010
            v = [(x, y(q), z) for q, k in ((d, 0.0), (d - 0.012, g)) for x, z in ((a + k, b + k), (c - k, b + k), (c - k, e - k), (a + k, e - k))]
            p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i)[::-turn] for i in range(4)], "trim", dim(TRIM, 0.94))
            for i in range(1, grid[0]):  # bars: a flat back and two slopes toward the panes
                u = a + (c - a) * i / grid[0]
                v = [(u + k, y(d - w), z) for z in (b, e) for k, w in ((-0.010, 0.013), (-0.004, 0.003), (0.004, 0.003), (0.010, 0.013))]
                p.add(np.array(v), [(k, k + 1, 5 + k, 4 + k)[::-turn] for k in range(3)], "trim", TRIM)
            for j in range(1, grid[1]):
                u = b + (e - b) * j / grid[1]
                v = [(x, y(d - w - 0.0006), u + k) for x in (a, c) for k, w in ((-0.010, 0.013), (-0.004, 0.003), (0.004, 0.003), (0.010, 0.013))]
                p.add(np.array(v), [(k, 4 + k, 5 + k, k + 1)[::-turn] for k in range(3)], "trim", TRIM)
        near = 0.0705
        v = [(x, y(near + q), z) for k, q in ((0.0, 0.012), (0.009, 0.012), (0.012, 0.009), (0.012, 0.0)) for x, z in ((x0 + k, z0 + k), (x1 - k, z0 + k), (x1 - k, z1 - k), (x0 + k, z1 - k))]
        p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i)[::-turn] for k in range(3) for i in range(4)], "trim", TRIM)
        u, (y0, y1) = (x0 + x1) / 2, sorted((y(0.0675), y(0.092)))
        p.bevel_box((u - 0.024, y0, mid + 0.017), (u + 0.024, y1, mid + 0.028), 0.002, "metal", BRASS)
        p.tube([(u + 0.004, (y0 + y1) / 2, mid + 0.027), (u + 0.004, (y0 + y1) / 2, mid + 0.034), (u - 0.028, (y0 + y1) / 2 + 0.004, mid + 0.037)], 0.0045, "metal", 10, BRASS)
        for k in (-1, 1):
            q = sorted((y(0.0675), y(0.082)))
            p.bevel_box((u + k * (x1 - x0) * 0.25 - 0.022, q[0], z0 + 0.012), (u + k * (x1 - x0) * 0.25 + 0.022, q[1], z0 + 0.025), 0.004, "metal", BRASS)


def porthole(p: Mesh, h: Hole) -> None:
    """The round window from within: a square of boards with a round hole, a turned ring, one pane in four by two thin bars. It opens on a pivot, and is not latched."""
    c, r, z = (h.a + h.b) / 2, 0.19, (h.z0 + h.z1) / 2
    n = 40
    t = np.arange(n + 1) / n * 2 * math.pi
    ring = lambda q, y: np.c_[c + q * np.cos(t), np.full(n + 1, y), z + q * np.sin(t)]
    wall = h.lo
    # The square filled up to the ring: corners shared out among the segments
    half = (h.b - h.a) / 2 + 0.001
    sq = np.c_[c + half * np.clip(np.cos(t) * 1.4143, -1, 1), np.full(n + 1, wall - 0.001), z + half * np.clip(np.sin(t) * 1.4143, -1, 1)]
    p.add(np.vstack([sq, ring(r + 0.02, wall - 0.001)]), [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)], "trim", dim(SECRET, 1.0))
    prof = ((0.055, 0.0), (0.054, 0.012), (0.048, 0.020), (0.036, 0.024), (0.022, 0.021), (0.010, 0.014), (0.0, 0.010), (0.0, -0.118))  # how far out from the opening, how far into the room
    v = np.vstack([ring(r + q, wall - d) for q, d in prof])
    m = n + 1
    p.add(v, [(i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k) for i in range(len(prof) - 1) for k in range(n)], "trim", TRIM, smooth=True)
    y = h.hi - 0.004
    v = np.vstack([ring(r, y - 0.022), ring(r - 0.022, y - 0.020), ring(r - 0.026, y)])
    p.add(v, [(i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k) for i in range(2) for k in range(n)], "walnut", (0.62, 0.56, 0.5, 0.05), smooth=True)
    p.box((c - 0.007, y - 0.017, z - r + 0.02), (c + 0.007, y - 0.002, z + r - 0.02), "walnut", (0.62, 0.56, 0.5, 0.05), skip="kbt")
    p.box((c - r + 0.02, y - 0.0165, z - 0.007), (c + r - 0.02, y - 0.002, z + 0.007), "walnut", (0.62, 0.56, 0.5, 0.05), skip="klr")
    for s in (-1, 1):  # what it turns on
        p.tube([(c + s * (r - 0.012), y - 0.026, z), (c + s * (r + 0.004), y - 0.026, z)], 0.006, "metal", 12, BRASS)


# --- Doors
def leaf(p: Mesh, w: float, h: float, *, t: float = 0.0185, sides: Sequence[int] = (-1, 1), knob: bool = True, outer: int = 0, kind: str = "") -> None:
    """Six panels, raised in the middle, from the hinge along x; china knobs on a brass plate. kind: front (night blue outside, a letter flap), back (nine panes over two panels, cream outside). outer: the side to the street (-1 is -y)."""
    c, g, k = 0.112, 0.050, h / 2.02
    cols = ((c, w / 2 - g), (w / 2 + g, w - c))
    fields = [(x0, a * k, x1, b * k) for x0, x1 in cols for a, b in ((0.20, 0.78), (0.93, 1.56), (1.67, 1.90))]
    glass: list[Box] = []
    if kind == "back":
        fields = [(x0, 0.2, x1, 0.82) for x0, x1 in cols]
        x0, x1, z0, z1 = c, w - c, 0.98, 1.88
        glass = [(x0 + (x1 - x0) * i / 3 + 0.011, z0 + (z1 - z0) * j / 3 + 0.011, x0 + (x1 - x0) * (i + 1) / 3 - 0.011, z0 + (z1 - z0) * (j + 1) / 3 - 0.011) for i in range(3) for j in range(3)]
    for s in sides:
        mat, tint = (NIGHT if kind == "front" else coat("#e6e2d6")) if kind and s == outer else ("trim", TRIM)
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            lay(p, 0.012, [(0, h), (w, h)], [*fields, *glass], [(-1e9, -1e9, 1e9, 1e9, mat, tint)])
            for x0, z0, x1, z1 in fields:
                raised(p, x0, z0, x1, z1, mat, tint)
            for x0, z0, x1, z1 in glass:
                lay4(p, x0, 0, z0, x1, t, z1, tint)
            x = (w - 0.062 if (s < 0) == knob else 0.062) if len(sides) > 1 else (w - 0.062 if knob else 0.062)
            with at(p, (x, 0, 0.96)):
                p.bevel_box((-0.021, -0.0035, -0.11), (0.021, 0.001, 0.075), 0.0015, "chrome", BRASS_C)
                p.poly([(-0.0035, -0.0042, -0.078), (0.0035, -0.0042, -0.078), (0.0022, -0.0042, -0.05), (-0.0022, -0.0042, -0.05)], "rubber")
                p.poly([(0.0055 * math.cos(q), -0.0042, -0.05 + 0.0055 * math.sin(q)) for q in np.arange(12) / 12 * 2 * math.pi], "rubber")
                with at(p, pitch=90):
                    p.lathe([(0.0135, 0.003), (0.0125, 0.012), (0.0115, 0.020)], "chrome", 16, tint=BRASS_C)
                    p.lathe([(0.0115, 0.020), (0.017, 0.024), (0.0245, 0.032), (0.0275, 0.042), (0.0255, 0.052), (0.0185, 0.0595), (0.009, 0.063), (0.0004, 0.0638)], "glaze", 20, tint=CHINA)
            if kind == "front" and s == outer:
                with at(p, (w / 2, 0, 0.855)):
                    p.bevel_box((-0.125, -0.004, -0.032), (0.125, 0.001, 0.032), 0.002, "chrome", BRASS_C)
                    p.bevel_box((-0.105, -0.008, -0.018), (0.105, -0.003, 0.02), 0.002, "chrome", dim(BRASS_C, 0.92))
                p.box((0.04, -0.002, 0.03), (w - 0.04, 0, 0.15), "metal", (*BRASS[:3], 0.25), skip="k")
    for x0, z0, x1, z1 in glass:
        p.clear(points=[(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)])
    m, col = ("trim", TRIM)
    p.poly([(0, -t, h), (w, -t, h), (w, t, h), (0, t, h)], m, col)
    if len(sides) > 1:
        p.poly([(w, -t, 0.012), (w, t, 0.012), (w, t, h), (w, -t, h)], m, col)
        p.poly([(0, t, 0.012), (0, -t, 0.012), (0, -t, h), (0, t, h)], m, col)
        p.poly([(0, t, 0.012), (w, t, 0.012), (w, -t, 0.012), (0, -t, 0.012)], m, col)
        p.box((w - 0.0005, -0.011, 0.90), (w + 0.0012, 0.011, 1.02), "metal", BRASS, skip="l")


def raised(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str, tint: Tint) -> None:
    """A panel in its frame: a bead down to it, a slope up again to a flat field."""
    v = [(x, y, z) for q, y in ((0, 0.0), (0.006, 0.003), (0.012, 0.010), (0.016, 0.010), (0.046, 0.003)) for x, z in ((x0 + q, z0 + q), (x1 - q, z0 + q), (x1 - q, z1 - q), (x0 + q, z1 - q))]
    p.add(np.array(v), [*((k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(4) for i in range(4)), (16, 17, 18, 19)], mat, tint)


__all__ = ["BRASS", "BRASS_C", "CASING", "CHINA", "OAK", "PAPER", "PLAIN", "SECRET", "TRIM", "X0", "X1", "boards", "crown", "dress", "leaf", "moulding", "raised", "room", "slope", "soffit", "walls", "walls_up"]
