"""The floor plan of the signalman's house, in numbers alone, as tools/blue/bplan.py has the quiet man's: every room as a polygon of its inner faces, every hole in a wall, how one walks. Kit axes of `engineer`: the street is at -y,
the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow. The openings in the outer walls are those of `engineer()` in tools/houses/homes.py.

One goes round in it: hall, railway, kitchen, passage, hall. Left of the hall his workshop to the street, wash room to the garden; the stairs stand between the hall and the workshop's wall, and are shut."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

NAME, LOT = "engineer_in", "engineer"
FLOOR, CEIL, UP = 0.45, 2.44, 2.70
"""UP: how high the upper floor lies over this one."""
L, R, D = -3.9, 8.6, 8.2
"""Outer faces: left gable (the garage stands against it), right gable, back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `engineer` reach."""
X0, X1, Y0, Y1 = -3.72, 8.42, 0.18, 8.02

Point = tuple[float, float]
Box = tuple[float, float, float, float]


class Room(NamedTuple):
    poly: tuple[Point, ...]
    """counterclockwise from above"""
    floor: str
    """what is underfoot, as Asset.floor names it"""


def box(x0: float, y0: float, x1: float, y1: float) -> tuple[Point, ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


ROOMS: dict[str, Room] = {
    # The railway's room; two chairs by the fire have been let stay.
    "living": Room(box(1.35, Y0, X1, 5.2), "wood"),
    "kitchen": Room(((1.35, 5.3), (X1, 5.3), (X1, Y1), (-0.05, Y1), (-0.05, 6.25), (1.35, 6.25)), "lino"),
    "hall": Room(((-1.05, Y0), (1.25, Y0), (1.25, 6.15), (-0.05, 6.15), (-0.05, 3.0), (-1.05, 3.0)), "wood"),
    "bench": Room(box(X0, Y0, -1.15, 6.05), "lino"),
    "wash": Room(box(X0, 6.15, -0.15, Y1), "tile"),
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
    """window, front, door (a leaf hangs in it), cased (none), shut (closed for good, a leaf and nothing behind), hearth, port (for the trains: enline.py dresses it), well (the stairs' foot)"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`; for `shut` the side it is seen from"""


DOOR = 2.04
HIGH, LOW_ = 2.24, 1.10
"""The rails' top where the line runs over the doors, and in the street."""
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_bench": Hole("x", LIP, Y0, -3.0, -1.9, 0.62, 2.12, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", -1, 96),
    "w_side": Hole("x", 0.09, Y0, 0.505, 0.825, 0.57, 2.05, "window"),
    "w_living": Hole("x", LIP, Y0, 3.35, 6.05, 0.55, 2.10, "window"),
    # Back
    "back": Hole("x", Y1, D - 0.09, 1.745, 2.655, 0.0, 2.05, "front", 1, 94, -1),
    "w_sink": Hole("x", Y1, D - LIP, 5.5, 6.9, 1.0, 2.05, "window"),
    # Left gable, right gable
    "garage": Hole("y", L, X0, 4.65, 5.45, 0, DOOR, "shut", -1, 0, 1),
    "hearth": Hole("y", X1, 8.86, 3.95, 4.65, 0.0, 0.66, "hearth"),
    # Inside
    "to_trains": Hole("y", 1.25, 1.35, 0.55, 2.15, 0, 2.05, "cased"),
    "to_kitchen": Hole("x", 5.2, 5.3, 1.60, 2.50, 0, 2.05, "cased"),
    "passage": Hole("x", 6.15, 6.25, 0.15, 1.05, 0, 2.05, "cased"),
    "bench": Hole("y", -1.15, -1.05, 2.05, 2.85, 0, DOOR, "door", -1, 172, -1),
    "wash": Hole("y", -0.15, -0.05, 6.60, 7.36, 0, DOOR, "door", 1, 86, -1),
    "well": Hole("x", 3.0, 3.1, -1.05, -0.05, 0.0, CEIL, "well"),
    "flank": Hole("y", -0.15, -0.05, 3.0, 4.32, 0.0, CEIL, "well"),
    # For the trains
    "p_bench": Hole("y", -1.15, -1.05, 2.37, 2.53, 2.19, 2.375, "port"),
    "p_hall": Hole("y", 1.25, 1.35, 2.265, 2.475, 2.19, 2.375, "port"),
    "p_out": Hole("x", 5.2, 5.3, 2.755, 2.915, 1.04, 1.24, "port"),
    "p_pass": Hole("x", 6.15, 6.25, 0.955, 1.125, 2.19, 2.375, "port"),
    "p_yard": Hole("x", Y1, D - 0.09, 0.955, 1.125, 2.19, 2.375, "port"),
    "p_back": Hole("x", 5.2, 5.3, 4.73, 4.96, 1.04, 1.24, "port"),
}

TABLE: Box = (2.75, 2.30, 5.05, 5.2)
"""The street in small: its edges; the back one is the wall."""
SHELF: Box = (2.70, 5.3, 5.02, 5.76)
"""Where the wagons stop at the kitchen table."""

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.1, 1.2), (0.9, 1.5), (2.0, 1.7), (2.1, 3.6), (2.05, 5.3), (2.2, 6.6), (3.6, 6.8), (6.2, 7.0), (7.4, 6.6)), ((0.2, 1.2), (0.55, 2.6), (0.6, 5.0), (0.6, 6.3), (1.2, 7.0), (2.2, 7.4)),
    ((0.2, 1.7), (-0.6, 2.4), (-1.6, 2.4), (-2.6, 2.2)), ((2.0, 1.7), (4.0, 1.5), (5.6, 2.2), (6.3, 3.6)), ((1.2, 7.0), (-0.1, 6.98), (-1.4, 7.0)),
)
"""Where the two of them went for twenty-eight years, seldom at the same hour."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "railway": ((1.35, Y0, X1, 5.2), (2.1, 1.7)), "kitchen": ((1.35, 5.3, X1, Y1), (2.4, 6.7)), "back": ((-0.05, 6.25, 1.35, Y1), (0.6, 7.0)), "hall": ((-1.05, Y0, 1.25, 3.0), (0.4, 1.5)), "passage": ((-0.05, 3.0, 1.25, 6.15), (0.6, 4.5)),
    "bench": ((X0, Y0, -1.15, 6.05), (-2.0, 2.9)), "wash": ((X0, 6.15, -0.15, Y1), (-1.2, 7.0)),
}
"""For each reflection: the box it is taken in, and where one stands to look round."""


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    return [{"lo": [x0, FLOOR, -y1], "hi": [x1, FLOOR + CEIL, -y0], "at": [x, FLOOR + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS.values()]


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
    lo, hi = (h.lo, h.hi) if h.kind != "front" else (0.0, h.hi) if h.lo < Y0 else (h.lo, D)
    return (h.a, lo, h.b, hi) if h.along == "x" else (lo, h.a, hi, h.b)


def open_(h: Hole) -> bool:
    return h.kind in ("front", "door", "cased", "arch")


def solid() -> list[Box]:
    """All that is not room or way, walls and the voids between them, as boxes."""
    ways = [way(h) for h in HOLES.values() if open_(h)]
    ways[:] = [(a, -0.02, c, d) if b == 0.0 else (a, b, c, d) for a, b, c, d in ways]
    xs = [L, R, *(p[0] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[::2])]
    ys = [0.0, D, *(p[1] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[1::2] if v >= 0)]
    return tiles(xs, ys, lambda x, y: not any(within(r.poly, x, y) for r in ROOMS.values()) and not any(a < x < c and b < y < d for a, b, c, d in ways))
