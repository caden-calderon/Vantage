"""The floor plan of the retired teachers' colonial, in numbers alone, as tools/blue/bplan.py has the quiet man's (what is general there is used from there): two storeys. Kit axes of `candles`: the street is at -y,
the middle of the front door at x 0. Heights count from the lower floor, which lies FLOOR over the snow; the upper one lies UP over that. The openings in the outer walls are those of `candles()` in tools/houses/homes.py.

Below one goes round: hall, dining room, kitchen, hall; the library lies to the left, front to back through the whole house. Between library, hall and kitchen a room is missing (SECRET): two bays of the library's
shelves (BAYS 6 and 7) are its door. Above: a landing round the well of the stairs, their bedroom to the left, the room without a candle to the right; the rest is shut."""

from __future__ import annotations

from bplan import Box, Hole, Point, Room, box, open_, rects, tiles, way, within

NAME, LOT = "candles_in", "candles"
FLOOR, CEIL = 0.75, 2.44
UP, CEIL_UP = 2.70, 2.36
"""How high the upper floor lies over the lower one, and how high its ceiling over that."""
L, R, D = -6.4, 6.6, 8.0
"""Outer faces: left gable, right gable (the garage's side), back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `candles` reach."""
X0, X1, Y0, Y1 = -6.22, 6.42, 0.18, 7.82

# --- The stairs, along the hall's left wall: fourteen risers
STEP, TREAD, FOOT = 14, 0.25, 1.85
"""how many risers, how deep a tread, where the first riser stands (y)"""
RISE = UP / STEP
LEFT, SIDE = -1.65, -0.70
"""the flight's two edges: the wall with the photographs, the balusters"""
HEAD, WELL = FOOT + TREAD * (STEP - 1), 2.35
"""the edge of the landing; where the ceiling opens over the flight"""

BREAST: Box = (X0, 3.35, -5.80, 4.65)
"""The chimney, as far as it stands into the library."""
FLUE: Box = (X0, 3.42, -5.80, 4.00)
"""The same in the bedroom's corner over it."""
BAY0, BAY, BAYS, CASE = 1.80, 0.60, 10, 0.32
"""The shelves along the library's right wall: where they begin (y), how wide a bay is, how many, how deep."""
DOORWAY = (BAY0 + 6 * BAY, BAY0 + 8 * BAY)
"""Bays 6 and 7, counted from 0: what is behind them (y)."""

ROOMS: dict[str, Room] = {
    "library": Room(((X0, Y0), (-1.75, Y0), (-1.75, Y1), (X0, Y1), (X0, BREAST[3]), (BREAST[2], BREAST[3]), (BREAST[2], BREAST[1]), (X0, BREAST[1])), "wood"),
    "hall": Room(box(LEFT, Y0, 1.15, 4.0), "wood"),
    "dining": Room(box(1.25, Y0, X1, 4.0), "wood"),
    "kitchen": Room(box(0.15, 4.10, X1, Y1), "lino"),
    "secret": Room(box(LEFT, 4.10, 0.05, Y1), "wood"),
}
UPPER: dict[str, Room] = {
    "landing": Room(box(LEFT, Y0, 1.15, 6.10), "wood"),
    "spare": Room(box(1.25, Y0, 4.10, 4.0), "wood"),
    "bedroom": Room(((X0, Y0), (-1.75, Y0), (-1.75, 4.0), (FLUE[2], 4.0), (FLUE[2], FLUE[1]), (X0, FLUE[1])), "wood"),
}

DOOR = 2.04
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_lib1": Hole("x", LIP, Y0, -5.51, -4.59, 0.62, 2.14, "window"),
    "w_lib2": Hole("x", LIP, Y0, -3.01, -2.09, 0.62, 2.14, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", 1, 118),
    "side1": Hole("x", 0.09, Y0, -0.805, -0.505, 0.57, 2.05, "light"),
    "side2": Hole("x", 0.09, Y0, 0.505, 0.805, 0.57, 2.05, "light"),
    "w_din1": Hole("x", LIP, Y0, 2.29, 3.21, 0.62, 2.14, "window"),
    "w_din2": Hole("x", LIP, Y0, 4.79, 5.71, 0.62, 2.14, "window"),
    # Back
    "w_seat": Hole("x", Y1, D - LIP, -5.15, -3.25, 0.62, 2.12, "window"),
    "round": Hole("x", Y1, D - LIP, -1.02, -0.58, 1.42, 1.86, "round"),
    "back": Hole("x", Y1, D - 0.09, 1.145, 2.055, 0.0, 2.05, "front", 1, 84, -1),
    "w_sink": Hole("x", Y1, D - LIP, 4.05, 5.15, 1.05, 2.05, "window"),
    # Inside
    "to_library": Hole("y", -1.75, LEFT, 0.45, 1.65, 0, 2.10, "cased"),
    "to_dining": Hole("y", 1.15, 1.25, 1.05, 2.15, 0, 2.10, "cased"),
    "to_kitchen": Hole("x", 4.0, 4.10, 0.24, 1.08, 0, DOOR, "cased"),
    "pantry": Hole("x", 4.0, 4.10, 1.45, 2.35, 0, DOOR, "cased"),
    "secret": Hole("y", -1.75, LEFT, *DOORWAY, 0, 2.262, "cased"),
}
HOLES_UP: dict[str, Hole] = {
    "u_bed1": Hole("x", LIP, Y0, -5.48, -4.62, 0.77, 2.17, "window"),
    "u_bed2": Hole("x", LIP, Y0, -2.98, -2.12, 0.77, 2.17, "window"),
    "u_landing": Hole("x", LIP, Y0, -0.33, 0.53, 0.77, 2.17, "window"),
    "u_spare": Hole("x", LIP, Y0, 2.32, 3.18, 0.77, 2.17, "window"),
    "bedroom": Hole("y", -1.75, LEFT, 0.95, 1.77, 0, DOOR, "door", -1, 88, -1),
    "spare": Hole("y", 1.15, 1.25, 2.55, 3.45, 0, DOOR, "door", 1, 86, 1),
    "bath": Hole("y", 4.10, 4.20, 0.55, 1.31, 0, DOOR, "shut", 1, 0, -1),
    "his": Hole("y", -1.75, LEFT, 5.20, 5.98, 0, DOOR, "shut", -1, 0, 1),
    "hers": Hole("y", 1.15, 1.25, 4.90, 5.68, 0, DOOR, "shut", 1, 0, -1),
}

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.1, 1.0), (0.4, 1.5), (0.5, 3.0), (0.66, 4.3), (1.2, 5.6), (1.6, 7.8)), ((0.1, 1.0), (-1.0, 1.1), (-1.9, 1.05), (-2.55, 1.6), (-3.3, 3.6)), ((-2.55, 1.6), (-2.55, 5.4), (-3.3, 6.6)),
    ((-0.2, 1.1), (-1.1, 1.7)), ((0.4, 1.4), (1.3, 1.5), (2.0, 1.6), (2.0, 3.2), (1.9, 4.5), (2.6, 6.0), (4.5, 6.9)), ((-2.2, 6.0), (-0.9, 6.0), (-0.8, 6.9)),
)
"""Where the two of them have gone, thirty-odd winters."""
PATHS_UP: tuple[tuple[Point, ...], ...] = (((-1.1, 5.2), (0.1, 5.4), (0.3, 3.0), (0.1, 0.8)), ((0.1, 1.4), (-1.9, 1.4), (-2.9, 1.8)), ((0.3, 3.0), (1.4, 3.0), (2.4, 2.4)))

MIRRORS: dict[str, tuple[Box, Point]] = {
    "library": ((X0, Y0, -1.75, Y1), (-2.7, 3.0)), "hall": ((LEFT, Y0, 1.15, 4.0), (0.2, 2.0)), "dining": ((1.25, Y0, X1, 4.0), (2.0, 2.4)), "kitchen": ((0.15, 4.1, X1, Y1), (2.4, 5.7)), "secret": ((LEFT, 4.1, 0.05, Y1), (-0.9, 6.0)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""
MIRRORS_UP: dict[str, tuple[Box, Point]] = {"landing": ((LEFT, Y0, 1.15, 6.1), (0.3, 2.4)), "spare": ((1.25, Y0, 4.1, 4.0), (2.0, 2.4)), "bedroom": ((X0, Y0, -1.75, 4.0), (-2.6, 2.6))}


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    up = FLOOR + UP
    return [{"lo": [x0, up, -y1], "hi": [x1, up + CEIL_UP, -y0], "at": [x, up + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS_UP.values()] + [
        {"lo": [x0, FLOOR, -y1], "hi": [x1, FLOOR + CEIL, -y0], "at": [x, FLOOR + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS.values()]


def solid(up: bool = False) -> list[Box]:
    """All of a storey that is not room or way, walls and the voids between them, as boxes."""
    rooms, holes = (UPPER, HOLES_UP) if up else (ROOMS, HOLES)
    ways = [way(h) if h is not HOLES["back"] else (h.a, h.lo, h.b, D + 0.02) for h in holes.values() if open_(h)]
    ways[:] = [(a, -0.02, c, d) if b == 0.0 else (a, b, c, d) for a, b, c, d in ways]
    xs = [L, R, *(p[0] for r in rooms.values() for p in r.poly), *(v for w in ways for v in w[::2])]
    ys = [0.0, D, *(p[1] for r in rooms.values() for p in r.poly), *(v for w in ways for v in w[1::2] if v >= 0)]
    return tiles(xs, ys, lambda x, y: not any(within(r.poly, x, y) for r in rooms.values()) and not any(a < x < c and b < y < d for a, b, c, d in ways))


__all__ = ["BAY", "BAY0", "BAYS", "BREAST", "CASE", "CEIL", "CEIL_UP", "DOOR", "DOORWAY", "FLOOR", "FLUE", "FOOT", "HEAD", "HOLES", "HOLES_UP", "LEFT", "LIP", "NAME", "PATHS", "PATHS_UP", "RISE", "ROOMS", "SIDE", "SKIN", "STEP", "TREAD", "UP",
           "UPPER", "WELL", "X0", "X1", "Y0", "Y1", "Box", "D", "Hole", "L", "Point", "R", "Room", "mirrors", "open_", "rects", "solid", "way", "within"]
