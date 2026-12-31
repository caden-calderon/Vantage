"""The floor plan of the house where the party is, in numbers alone, as tools/dark/daplan.py has the empty one's: every room as a polygon of its inner faces, every hole in a wall, how one walks. Kit axes of `party`: the street is at -y,
the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow; the garage's lies DROP under that. The openings in the outer walls are those of `party()` in tools/houses/homes.py.

One goes round in it three times: hall, kitchen, hall; hall, living room, behind the canvas, the room of the picture, hall; and behind the living room to the coats and the bath. From the front door one looks down the whole hall and out at the back."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

NAME, LOT = "party_in", "party"
FLOOR, CEIL, DROP = 0.35, 2.44, -0.28
L, R, D = -10.2, 9.4, 7.8
"""Outer faces: left gable, right gable, back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `party` reach."""
X0, X1, Y0, Y1 = -10.02, 9.22, 0.18, 7.62
G = -6.60
"""The garage's right wall."""
JOISTS = 2.44
"""Under edge of the garage's bare joists, over the house's floor."""

Point = tuple[float, float]
Box = tuple[float, float, float, float]


class Room(NamedTuple):
    poly: tuple[Point, ...]
    """counterclockwise from above"""
    floor: str
    """what is underfoot, as Asset.floor names it"""
    low: float = 0.0
    """how high its floor lies"""


def box(x0: float, y0: float, x1: float, y1: float) -> tuple[Point, ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


ROOMS: dict[str, Room] = {
    "hall": Room(box(-1.45, Y0, 0.95, Y1), "wood"),
    "living": Room(box(1.05, Y0, 6.55, 4.40), "wood"),
    # Where the seats stand; the canvas hangs at BACKDROP, and behind it one slips through from the living room.
    "picture": Room(box(1.05, 4.50, 6.30, Y1), "carpet"),
    # Round the furnace (its door to the front) and the larder (its door to the back).
    "kitchen": Room(((-6.50, Y0), (-1.55, Y0), (-1.55, 2.60), (-2.55, 2.60), (-2.55, 4.90), (-1.55, 4.90), (-1.55, Y1), (-6.50, Y1)), "lino"),
    "garage": Room(box(X0, Y0, G, Y1), "concrete", DROP),
    "wing": Room(box(6.65, 3.42, X1, 4.55), "wood"),
    "coats": Room(box(6.65, Y0, X1, 3.32), "carpet"),
    "bath": Room(box(6.40, 4.65, X1, Y1), "tile"),
}


class Hole(NamedTuple):
    along: str
    """the axis its wall runs along"""
    lo: float
    hi: float
    """the wall's two faces, on the other axis"""
    a: float
    b: float
    z0: float
    z1: float
    kind: str
    """window, front (the street's door and the garden's: a leaf hangs in it and stands open), door (a leaf hangs in it), cased (none), shut (closed for good, a leaf and nothing behind), garage"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`; for `shut` the side it is seen from"""


DOOR = 2.03
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "g_door": Hole("x", 0.12, Y0, -9.95, -6.85, -0.12 - FLOOR, 1.98 - FLOOR, "garage"),
    "w_kitchen": Hole("x", LIP, Y0, -5.425, -3.675, 1.00, 2.10, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", 1, 99),
    "w_side": Hole("x", LIP, Y0, 0.505, 0.825, 0.57, 2.05, "window"),
    "w_living": Hole("x", LIP, Y0, 2.60, 5.30, 0.50, 2.00, "window"),
    "w_coats": Hole("x", LIP, Y0, 7.30, 8.70, 1.00, 2.00, "window"),
    # Back
    "w_ice": Hole("x", Y1, D - LIP, -8.85, -7.95, 0.86, 1.76, "window"),
    "w_sink": Hole("x", Y1, D - LIP, -4.70, -3.30, 1.00, 2.00, "window"),
    "back": Hole("x", Y1, D - 0.09, -1.255, -0.345, 0.0, 2.05, "front", -1, 93, -1),
    "w_picture": Hole("x", Y1, D - LIP, 2.40, 4.40, 0.50, 1.95, "window"),
    "w_wash": Hole("x", Y1, D - LIP, 6.50, 7.90, 1.00, 2.00, "window"),
    # Right gable
    "w_tub": Hole("y", X1, R - LIP, 4.90, 5.90, 1.00, 2.00, "window"),
    # Inside
    "to_kitchen": Hole("y", -1.55, -1.45, 1.50, 2.50, 0, 2.10, "cased"),
    "kitchen_back": Hole("y", -1.55, -1.45, 5.25, 6.15, 0, 2.10, "cased"),
    "to_living": Hole("y", 0.95, 1.05, 1.80, 2.75, 0, 2.10, "cased"),
    "to_picture": Hole("y", 0.95, 1.05, 5.30, 6.90, 0, 2.10, "cased"),
    "behind": Hole("x", 4.40, 4.50, 5.36, 6.22, 0, 2.05, "cased"),
    "to_wing": Hole("y", 6.55, 6.65, 3.47, 4.35, 0, 2.05, "cased"),
    "coats": Hole("x", 3.32, 3.42, 6.72, 7.52, 0, DOOR, "door", -1, 88, -1),
    "bath": Hole("x", 4.55, 4.65, 6.80, 7.60, 0, DOOR, "door", -1, 90, 1),
    "garage": Hole("y", G, -6.50, 2.70, 3.56, 0, DOOR, "door", -1, 172, 1),
    "furnace": Hole("x", 2.60, 2.70, -2.44, -1.70, 0, DOOR, "shut", 1, 0, -1),
    "larder": Hole("x", 4.80, 4.90, -2.44, -1.70, 0, DOOR, "shut", -1, 0, 1),
    "linen": Hole("y", X1, X1 + 0.1, 3.60, 4.36, 0, DOOR, "shut", 1, 0, -1),
}

BACKDROP = 5.26
"""x of the painted canvas's face in `picture`; it hangs from y 4.52 to 6.70."""
FIRE = 3.95
"""x of the middle of the hearth, on the living room's back wall."""

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.0, 1.6), (-0.3, 3.6), (-0.6, 5.6), (-0.8, 7.6)), ((0.0, 1.8), (-1.5, 2.0), (-2.6, 2.1), (-4.0, 2.7), (-6.5, 3.1)), ((-0.6, 5.7), (-2.0, 5.7), (-3.3, 5.6), (-4.0, 6.7)), ((-3.2, 2.6), (-3.3, 4.2), (-3.3, 5.6)),
    ((0.1, 2.0), (1.0, 2.28), (2.4, 2.1), (4.0, 1.8)), ((4.0, 1.8), (5.2, 2.8), (5.8, 3.9), (5.8, 4.6), (5.8, 7.0), (4.6, 7.2), (2.6, 7.1), (1.4, 6.4), (0.0, 6.1)), ((5.6, 3.7), (7.1, 3.95), (7.1, 3.0)), ((7.1, 3.95), (7.2, 5.4)),
)
"""Where forty feet at a time went, nineteen evenings, and two pairs of them every day since 1959."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "hall": ((-1.45, Y0, 0.95, Y1), (-0.25, 3.6)), "living": ((1.05, Y0, 6.55, 4.40), (4.2, 1.9)), "picture": ((1.05, 4.50, BACKDROP, Y1), (2.7, 6.6)), "behind": ((BACKDROP, 4.50, 6.30, Y1), (5.8, 5.6)),
    "kitchen": ((-6.50, Y0, -1.55, 3.95), (-3.0, 2.2)), "stove": ((-6.50, 3.95, -1.55, Y1), (-3.6, 5.6)), "garage": ((X0, Y0, G, Y1), (-7.9, 3.9)), "wing": ((6.65, 3.42, X1, 4.55), (7.6, 4.0)), "coats": ((6.65, Y0, X1, 3.32), (7.1, 2.4)), "bath": ((6.40, 4.65, X1, Y1), (7.4, 5.7)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    low = lambda n: ROOMS[n].low if n in ROOMS else 0.0
    return [{"lo": [x0, FLOOR + low(n), -y1], "hi": [x1, FLOOR + CEIL, -y0], "at": [x, FLOOR + low(n) + 1.35, -y]} for n, ((x0, y0, x1, y1), (x, y)) in MIRRORS.items()]


def within(poly: Sequence[Point], x: float, y: float) -> bool:
    odd = False
    for (ax, ay), (bx, by) in zip(poly, (*poly[1:], poly[0]), strict=True):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            odd = not odd
    return odd


def rects(poly: Sequence[Point], out: Sequence[Box] = ()) -> list[Box]:
    """A shape with square corners in as few rectangles as come of themselves, without what lies in `out`."""
    return tiles([p[0] for p in poly] + [v for b in out for v in b[::2]], [p[1] for p in poly] + [v for b in out for v in b[1::2]], lambda x, y: within(poly, x, y) and not any(a < x < c and b < y < d for a, b, c, d in out))


def tiles(xs: Sequence[float], ys: Sequence[float], full: Callable[[float, float], bool]) -> list[Box]:
    """The cells of a grid for which full(x, y), joined into rectangles: first along x, then upward."""
    xs, ys = sorted(set(xs)), sorted(set(ys))
    rows: list[Box] = []
    for y0, y1 in pairwise(ys):
        run: list[float] | None = None
        for x0, x1 in pairwise(xs):
            if full((x0 + x1) / 2, (y0 + y1) / 2):
                run = [run[0] if run else x0, x1]
            elif run:
                rows.append((run[0], y0, run[1], y1))
                run = None
        if run:
            rows.append((run[0], y0, run[1], y1))
    done: list[Box] = []
    for r in rows:
        for i, q in enumerate(done):
            if (q[0], q[2], q[3]) == (r[0], r[2], r[1]):
                done[i] = (q[0], q[1], q[2], r[3])
                break
        else:
            done.append(r)
    return done


def way(h: Hole) -> Box:
    """The floor under a hole one can walk through."""
    lo, hi = h.lo, h.hi
    if h.kind == "front":  # out to the wall's outer face
        lo, hi = (0.0, h.hi) if h.lo < Y0 else (h.lo, D)
    return (h.a, lo, h.b, hi) if h.along == "x" else (lo, h.a, hi, h.b)


def open_(h: Hole) -> bool:
    return h.kind in ("front", "door", "cased", "arch")


def solid() -> list[Box]:
    """All that is not room or way, walls and the voids between them, as boxes."""
    ways = [way(h) for h in HOLES.values() if open_(h)]
    ways[:] = [(a, -0.02 if b == 0.0 else b, c, D + 0.02 if d == D else d) for a, b, c, d in ways]
    xs = [L, R, *(p[0] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[::2])]
    ys = [0.0, D, *(p[1] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[1::2] if 0 <= v <= D)]
    return tiles(xs, ys, lambda x, y: not any(within(r.poly, x, y) for r in ROOMS.values()) and not any(a < x < c and b < y < d for a, b, c, d in ways))
