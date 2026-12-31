"""The floor plan of the quiet man's cape, in numbers alone, as tools/gran/gplan.py has the grandmother's: every room as a polygon of its inner faces, every hole in a wall, how one walks. Kit axes of `blue`: the street is at -y,
the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow. The openings in the outer walls are those of `blue()` in tools/houses/homes.py.

One goes round in it: entry, living room, kitchen, back hall, passage, entry. The chimney and a closet are what one goes round. Left of the passage her room to the street, his (theirs) to the garden, and the stairs up between the two."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

NAME, LOT = "blue_in", "blue"
FLOOR, CEIL = 0.45, 2.44
L, R, D = -4.9, 4.8, 7.3
"""Outer faces: left gable, right gable (the garage stands a metre off it), back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `blue` reach."""
X0, X1, Y0, Y1 = -4.72, 4.62, 0.18, 7.12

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
    "living": Room(box(1.05, Y0, X1, 4.0), "carpet"),
    # With the corner by the back door; one eats at its right end, under the side window.
    "kitchen": Room(((0.05, 4.1), (X1, 4.1), (X1, Y1), (-0.35, Y1), (-0.35, 5.21), (0.05, 5.21)), "lino"),
    # The entry, the passage behind it, and the back hall that turns off to the left.
    "hall": Room(((-0.95, Y0), (0.95, Y0), (0.95, 2.0), (-0.05, 2.0), (-0.05, 5.11), (-1.90, 5.11), (-1.90, 4.0), (-0.95, 4.0)), "wood"),
    "music": Room(box(X0, Y0, -1.05, 3.05), "wood"),
    "bedroom": Room(box(X0, 4.0, -2.0, Y1), "carpet"),
    "bath": Room(box(-1.90, 5.21, -0.45, Y1), "tile"),
    "closet": Room(box(-4.64, 3.2, -3.5, 3.9), "wood"),
}
"""Behind the shut door in the passage's left wall the stairs go up toward the left gable, y 3.15..3.9, twelve steep risers; the bedroom's closet stands under their head. Behind the shut door in the entry's back wall hang the coats of
other seasons, and behind that is the chimney."""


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
    """window, front, back (both stand open on the snow), door (a leaf hangs in it), cased (none), shut (closed for good, a leaf and nothing behind), hearth"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`; for `shut` the side it is seen from"""


DOOR = 2.04
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_shade": Hole("x", LIP, Y0, -4.01, -3.09, 0.70, 2.10, "window"),
    "w_sheer": Hole("x", LIP, Y0, -2.11, -1.19, 0.70, 2.10, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", 1, 97),
    "w_living": Hole("x", LIP, Y0, 1.80, 3.50, 0.70, 2.10, "window"),
    # Back
    "w_bed": Hole("x", Y1, D - LIP, -3.25, -2.35, 0.80, 2.05, "window"),
    "w_bath": Hole("x", Y1, D - LIP, -1.48, -0.88, 1.30, 2.00, "window"),
    "back": Hole("x", Y1, D - 0.09, -0.255, 0.655, 0.0, 2.05, "back", -1, 91, -1),
    "w_sink": Hole("x", Y1, D - LIP, 1.55, 2.45, 1.05, 2.05, "window"),
    # Gables
    "w_side": Hole("y", L + LIP, X0, 1.85, 2.65, 0.80, 2.00, "window"),
    "w_eat": Hole("y", X1, R - LIP, 4.65, 5.45, 0.80, 2.00, "window"),
    "hearth": Hole("y", 0.60, 1.05, 2.75, 3.45, 0.0, 0.68, "hearth"),
    # Inside
    "to_living": Hole("y", 0.95, 1.05, 1.00, 1.86, 0, 2.05, "cased"),
    "to_table": Hole("x", 4.0, 4.1, 3.00, 4.40, 0, 2.12, "cased"),
    "to_kitchen": Hole("y", -0.05, 0.05, 4.175, 5.035, 0, 2.05, "cased"),
    "coats": Hole("x", 2.0, 2.1, 0.13, 0.82, 0, DOOR, "shut", 1, 0, -1),
    "music": Hole("y", -1.05, -0.95, 2.115, 2.975, 0, DOOR, "door", 1, 88, -1),
    "stairs": Hole("y", -1.05, -0.95, 3.19, 3.87, 0, DOOR, "shut", -1, 0, 1),
    "bedroom": Hole("y", -2.00, -1.90, 4.10, 4.96, 0, DOOR, "door", -1, 87, -1),
    "bath": Hole("x", 5.11, 5.21, -1.385, -0.525, 0, DOOR, "door", 1, 88, 1),
    "closet": Hole("x", 3.9, 4.0, -4.47, -3.71, 0, DOOR, "door", -1, 16, 1),
}

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (-0.2, 1.2), (-0.5, 2.2), (-0.5, 4.4), (-0.3, 4.6), (0.5, 4.62), (1.3, 5.4), (2.0, 6.1), (3.3, 5.0), (3.6, 4.0), (3.0, 2.6), (3.2, 1.6)), ((0.0, 1.2), (1.0, 1.43), (2.0, 1.9), (3.0, 2.2)),
    ((-0.5, 4.5), (-1.9, 4.53), (-2.4, 4.7), (-2.6, 5.4)), ((-0.95, 4.9), (-0.95, 6.1)), ((-0.6, 2.5), (-1.6, 2.4), (-3.1, 2.0)),
)
"""Where the two of them went for twenty-six years, and he has since."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "living": ((1.05, Y0, X1, 4.0), (2.7, 2.2)), "kitchen": ((0.05, 4.1, X1, Y1), (2.4, 5.5)), "entry": ((-0.95, Y0, 0.95, 2.0), (-0.3, 1.3)), "passage": ((-0.95, 2.0, -0.05, 5.11), (-0.5, 3.4)), "back hall": ((-1.90, 4.0, -0.95, 5.11), (-1.3, 4.55)),
    "music": ((X0, Y0, -1.05, 3.05), (-2.7, 1.5)), "bedroom": ((X0, 4.0, -2.0, Y1), (-2.4, 5.0)), "bath": ((-1.90, 5.21, -0.45, Y1), (-0.9, 5.9)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""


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
