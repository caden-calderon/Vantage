"""The floor plan of the grandmother's cape, in numbers alone, as tools/home/layout.py has the ranch: every room as a polygon of its inner faces, every hole in a wall, the stairs, how one walks. Kit axes of
`grandmother`: the street is at -y, the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow. The openings in the outer walls are those of `grandmother()` in tools/houses/homes.py."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

NAME, LOT = "grandmother_in", "grandmother"
FLOOR, CEIL = 0.48, 2.44
L, R, D = -4.7, 5.1, 7.3
"""Outer faces: left gable, right gable, back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `grandmother` reach."""
X0, X1, Y0, Y1 = -4.52, 4.92, 0.18, 7.12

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
    "living": Room(((1.05, Y0), (X1, Y0), (X1, 2.90), (4.72, 2.90), (4.72, 4.45), (1.05, 4.45)), "wood"),  # the chimney stands into it
    "dining": Room(box(1.90, 4.55, X1, Y1), "wood"),
    "kitchen": Room(((-2.95, 4.92), (0.20, 4.92), (0.20, 4.55), (1.80, 4.55), (1.80, Y1), (-2.95, Y1)), "lino"),
    # The entry with the stairs on its right, the passage beside them, and the back hall that turns off it to the left.
    "hall": Room(((-0.85, Y0), (0.95, Y0), (0.95, 4.45), (0.10, 4.45), (0.10, 4.82), (-2.95, 4.82), (-2.95, 3.87), (-0.85, 3.87)), "wood"),
    "bedroom": Room(((X0, Y0), (-2.30, Y0), (-2.30, 2.45), (-2.00, 2.45), (-2.00, 3.77), (X0, 3.77)), "wood"),
    "sewing": Room(box(-2.20, Y0, -0.95, 2.35), "wood"),
    "bath": Room(box(X0, 3.87, -3.05, Y1), "tile"),
    "linen": Room(box(-1.85, 3.17, -1.05, 3.77), "wood"),
}
"""Behind the shut door in the bedroom's right wall (x -1.9..-1.05, y 2.45..3.07) are her clothes; behind the one under the stairs, the cellar."""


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
    """window, front, back (both stand open on the snow), door (a leaf hangs in it), cased (none), arch (plaster, no casing), shut (closed for good, a leaf and nothing behind), hearth, niche"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`; for `shut` the side it is seen from"""


DOOR = 2.04
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_bedroom": Hole("x", LIP, Y0, -3.91, -2.99, 0.70, 2.10, "window"),
    "w_sewing": Hole("x", LIP, Y0, -1.96, -1.04, 0.70, 2.10, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", -1, 97),
    "w_living": Hole("x", LIP, Y0, 1.95, 3.85, 0.55, 2.05, "window"),
    # Back
    "w_dining": Hole("x", Y1, D - LIP, 2.65, 3.55, 0.80, 2.05, "window"),
    "back": Hole("x", Y1, D - 0.09, -0.155, 0.755, 0.0, 2.05, "back", 1, 100, -1),
    "w_sink": Hole("x", Y1, D - LIP, -2.80, -1.80, 1.05, 2.05, "window"),
    # Gables
    "w_bath": Hole("y", L + LIP, X0, 4.725, 5.575, 0.80, 2.05, "window"),
    "w_side": Hole("y", X1, R - LIP, 4.725, 5.575, 0.80, 2.05, "window"),
    "hearth": Hole("y", 4.72, R - 0.03, 3.25, 4.05, 0.0, 0.74, "hearth"),
    # Inside
    "niche": Hole("y", -1.02, -0.85, 2.95, 3.29, 0.98, 1.44, "niche"),  # where the telephone stood, before it went to the window
    "to_living": Hole("y", 0.95, 1.05, 0.40, 1.32, 0, 2.05, "cased"),
    "arch": Hole("x", 4.45, 4.55, 2.20, 3.80, 0, 2.20, "arch"),
    "to_kitchen": Hole("x", 4.82, 4.92, -0.775, 0.025, 0, 2.05, "cased"),
    "pantry": Hole("y", 1.80, 1.90, 5.30, 6.10, 0, 2.05, "cased"),
    "bedroom": Hole("x", 3.77, 3.87, -2.88, -2.08, 0, DOOR, "door", 1, 88, -1),
    "bath": Hole("y", -3.05, -2.95, 3.945, 4.745, 0, DOOR, "door", -1, 87, -1),
    "sewing": Hole("y", -0.95, -0.85, 1.45, 2.25, 0, DOOR, "door", 1, 88, -1),
    "linen": Hole("x", 3.77, 3.87, -1.78, -1.12, 0, DOOR, "door", -1, 14, 1),
    "closet": Hole("y", -2.00, -1.90, 2.52, 3.02, 0, DOOR, "shut", -1, 0, -1),
    "cellar": Hole("x", 4.45, 4.55, 0.28, 0.98, 0, DOOR, "shut", -1, 0, 1),
}

# --- The stairs, along the right wall of the hall: thirteen risers of 208 mm, as steep as they were allowed to be
STEP, TREAD, FOOT, UP = 13, 0.235, 1.45, 2.70
"""how many risers, how deep a tread, where the first riser stands (y), how high the floor above is"""
RISE = UP / STEP
SIDE, RIGHT, WELL, SHUT, HEAD = 0.10, 0.95, 1.95, 3.07, FOOT + TREAD * (STEP - 1)
"""left edge and right wall of the flight; where the ceiling opens over it; from where on it runs between two walls; the edge of the landing"""
GATE = FOOT + 2 * TREAD + 0.17
"""One can stand on the second step; here a ribbon hangs across."""
FACE = 0.04
"""the passage's face of the wall that shuts the flight in beyond SHUT"""

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (-0.1, 1.1), (-0.38, 2.4), (-0.38, 4.9), (0.2, 5.7), (1.9, 5.7), (2.5, 5.1), (3.0, 4.5), (2.9, 3.0), (2.4, 1.6)),
    ((0.0, 0.9), (1.0, 0.86), (2.0, 1.5), (2.6, 1.4)), ((-0.38, 4.35), (-3.0, 4.35), (-3.7, 4.8), (-3.8, 6.0)), ((-2.48, 4.3), (-2.5, 3.4), (-2.75, 2.2), (-3.0, 0.9)), ((-0.4, 1.85), (-1.5, 1.6)), ((-0.4, 5.1), (-2.3, 6.3), (-0.6, 6.2)),
)
"""Where forty years of slippers have gone."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "living": ((1.05, Y0, X1, 4.45), (2.9, 2.3)), "dining": ((1.90, 4.55, X1, Y1), (3.0, 5.0)), "passage": ((-0.85, Y0, 0.95, 4.82), (-0.38, 2.6)), "back hall": ((-2.95, 3.87, -0.85, 4.82), (-1.9, 4.35)),
    "kitchen": ((-2.95, 4.55, 1.80, Y1), (-0.4, 5.75)), "bedroom": ((X0, Y0, -2.00, 3.77), (-2.75, 1.9)), "sewing": ((-2.20, Y0, -0.95, 2.35), (-1.45, 1.45)), "bath": ((X0, 3.87, -3.05, Y1), (-3.7, 5.2)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""


MIRRORS_UP: dict[str, tuple[Box, Point]] = {"girls": ((X0, 1.25, 0.0, 6.05), (-1.4, 3.65)), "boys": ((1.05, 1.25, X1, 6.05), (2.1, 3.65)), "landing": ((SIDE, WELL, RIGHT, 5.25), (0.52, 4.6))}
"""The same upstairs."""


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    up = FLOOR + UP
    return [{"lo": [x0, up, -y1], "hi": [x1, up + 2.2, -y0], "at": [x, up + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS_UP.values()] + [{"lo": [x0, FLOOR, -y1], "hi": [x1, FLOOR + CEIL, -y0], "at": [x, FLOOR + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS.values()]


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
