"""The floor plan of the house whose people are away, in numbers alone, as tools/blue/bplan.py has the quiet man's: every room as a polygon of its inner faces, every hole in a wall, how one walks. Kit axes of `dark`: the street is at -y,
the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow; the garage's lies DROP under that. The openings in the outer walls are those of `dark()` in tools/houses/homes.py.

One goes round in it: living room, kitchen, back room, hall, living room. The hall runs on to the left gable and ends at a window; her room lies to the street, theirs and the bath to the garden, the boiler behind a shut door."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

NAME, LOT = "dark_in", "dark"
FLOOR, CEIL, DROP = 0.42, 2.40, -0.36
L, R, D = -7.0, 7.9, 7.4
"""Outer faces: left gable, right gable, back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `dark` reach."""
X0, X1, Y0, Y1 = -6.82, 7.72, 0.18, 7.22
EAST = 4.36
"""Where the kitchen and the back room end; the garage begins a wall further."""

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
    "living": Room(box(-4.0, Y0, 0.95, 3.55), "carpet"),
    "kitchen": Room(box(1.05, Y0, EAST, 3.55), "lino"),
    "back": Room(box(0.55, 3.65, EAST, Y1), "wood"),
    "hall": Room(box(X0, 3.65, 0.45, 4.72), "wood"),
    "hers": Room(box(X0, Y0, -4.1, 3.55), "carpet"),
    "bedroom": Room(box(X0, 4.82, -2.55, Y1), "wood"),
    "bath": Room(box(-2.45, 4.82, -0.65, Y1), "tile"),
    "garage": Room(box(EAST + 0.1, Y0, X1, Y1), "concrete", DROP),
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
    """window, front, back (both stand open on the snow), door (a leaf hangs in it), cased (none), shut (closed for good, a leaf and nothing behind), garage"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`; for `shut` the side it is seen from"""


DOOR = 2.02
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_hers": Hole("x", LIP, Y0, -6.125, -4.775, 0.95, 1.95, "window"),
    "w_living": Hole("x", LIP, Y0, -3.75, -1.55, 0.55, 1.95, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", 1, 99),
    "w_sink": Hole("x", LIP, Y0, 2.20, 3.30, 1.05, 2.00, "window"),
    "g_door": Hole("x", 0.12, Y0, 4.83, 7.57, DROP - 0.06, 1.59, "garage"),
    # Back
    "w_bed": Hole("x", Y1, D - LIP, -5.65, -4.55, 0.95, 1.95, "window"),
    "w_bath": Hole("x", Y1, D - LIP, -2.25, -1.15, 0.95, 1.95, "window"),
    "back": Hole("x", Y1, D - 0.09, 1.045, 1.955, 0.0, 2.05, "back", 1, 92, -1),
    "w_back": Hole("x", Y1, D - LIP, 3.15, 4.25, 0.95, 1.95, "window"),
    # Gables
    "w_hall": Hole("y", L + LIP, X0, 3.75, 4.65, 0.95, 2.15, "window"),
    "w_bench": Hole("y", X1, R - LIP, 5.10, 5.90, 0.98, 1.68, "window"),
    # Inside
    "to_kitchen": Hole("y", 0.95, 1.05, 1.35, 2.35, 0, 2.05, "cased"),
    "to_hall": Hole("x", 3.55, 3.65, -0.75, 0.35, 0, 2.05, "cased"),
    "to_back": Hole("x", 3.55, 3.65, 1.25, 2.15, 0, 2.05, "cased"),
    "back_hall": Hole("y", 0.45, 0.55, 3.75, 4.57, 0, 2.05, "cased"),
    "hers": Hole("x", 3.55, 3.65, -5.15, -4.35, 0, DOOR, "door", 1, 68, -1),
    "bedroom": Hole("x", 4.72, 4.82, -3.46, -2.66, 0, DOOR, "door", 1, 91, 1),
    "bath": Hole("x", 4.72, 4.82, -1.54, -0.76, 0, DOOR, "door", 1, 90, 1),
    "boiler": Hole("x", 4.72, 4.82, -0.43, 0.31, 0, DOOR, "shut", 1, 0, -1),
    "garage": Hole("y", EAST, EAST + 0.1, 4.10, 4.90, 0, DOOR, "door", -1, 91, -1),
}

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.2, 1.2), (0.9, 1.8), (1.9, 1.8), (2.7, 1.1)), ((0.1, 1.2), (-0.2, 2.6), (-0.2, 4.1), (0.6, 4.2), (1.4, 4.4), (3.4, 4.5), (4.4, 4.5)), ((1.7, 1.8), (1.7, 3.6), (1.6, 4.6), (1.5, 7.1)),
    ((-0.2, 4.15), (-3.0, 4.18), (-4.75, 4.15), (-4.75, 3.2)), ((-3.05, 4.2), (-3.05, 5.4), (-3.4, 6.0)), ((-1.15, 4.2), (-1.15, 6.0)), ((0.0, 1.4), (-1.6, 1.9), (-3.0, 1.6)),
)
"""Where the two of them went for thirty years."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "living": ((-4.0, Y0, 0.95, 3.55), (-0.6, 1.9)), "kitchen": ((1.05, Y0, EAST, 3.55), (2.4, 1.9)), "back": ((0.55, 3.65, EAST, Y1), (1.5, 5.0)), "hall": ((X0, 3.65, 0.45, 4.72), (-2.2, 4.2)), "hers": ((X0, Y0, -4.1, 3.55), (-5.4, 1.9)),
    "bedroom": ((X0, 4.82, -2.55, Y1), (-3.3, 5.8)), "bath": ((-2.45, 4.82, -0.65, Y1), (-1.3, 5.6)), "garage": ((EAST + 0.1, Y0, X1, Y1), (5.4, 4.4)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    low = lambda n: ROOMS[n].low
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
    lo, hi = {"front": (0.0, h.hi), "back": (h.lo, h.hi + 0.09)}.get(h.kind, (h.lo, h.hi))
    return (h.a, lo, h.b, hi) if h.along == "x" else (lo, h.a, hi, h.b)


def open_(h: Hole) -> bool:
    return h.kind in ("front", "back", "door", "cased", "arch")


def solid() -> list[Box]:
    """All that is not room or way, walls and the voids between them, as boxes."""
    ways = [way(h) for h in HOLES.values() if open_(h)]
    ways[:] = [(a, -0.02, c, d) if b == 0.0 else (a, b, c, d) for a, b, c, d in ways]
    xs = [L, R, *(p[0] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[::2])]
    ys = [0.0, D, *(p[1] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[1::2] if v >= 0)]
    return tiles(xs, ys, lambda x, y: not any(within(r.poly, x, y) for r in ROOMS.values()) and not any(a < x < c and b < y < d for a, b, c, d in ways))
