"""The floor plan of the young couple's ranch, in numbers alone, as tools/blue/bplan.py has the quiet man's (what is general there is used from there). Kit axes of `couple`: the street is at -y, the middle of the front door
at x 0. Heights count from the floor, which lies FLOOR over the snow. The openings in the outer walls are those of `couple()` in tools/houses/homes.py.

One goes round in it: door and living room, kitchen, dining room, hall, living room. From the door one looks down the whole hall to the left and through the nursery's open door."""

from __future__ import annotations

from bplan import Box, Hole, Point, Room, box, open_, rects, tiles, way, within

NAME, LOT = "couple_in", "couple"
FLOOR, CEIL = 0.52, 2.44
L, R, D = -9.4, 6.9, 7.8
"""Outer faces: left gable, right gable (the carport's side), back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `couple` reach."""
X0, X1, Y0, Y1 = -9.22, 6.72, 0.18, 7.62
FRONT, BACK = 4.15, 4.25
"""The wall that runs the whole length of the house: its two faces."""

ROOMS: dict[str, Room] = {
    # The door opens into it; the hall goes off at its far left corner.
    "living": Room(box(-0.95, Y0, X1, FRONT), "wood"),
    "hall": Room(box(-5.45, 3.20, -1.05, FRONT), "wood"),
    "nursery": Room(box(X0, Y0, -5.55, FRONT), "wood"),
    "empty": Room(box(-4.75, Y0, -1.05, 3.10), "carpet"),
    # Round the flue of the furnace, which comes up through its front wall.
    "kitchen": Room(((0.60, BACK), (5.20, BACK), (5.20, 4.85), (6.20, 4.85), (6.20, BACK), (X1, BACK), (X1, Y1), (0.60, Y1)), "lino"),
    "dining": Room(box(-2.50, BACK, 0.50, Y1), "wood"),
    "bath": Room(box(-4.20, BACK, -2.60, Y1), "tile"),
    "bedroom": Room(box(-8.52, BACK, -4.30, Y1), "carpet"),
    "closet": Room(box(-5.45, Y0, -4.85, 3.10), "carpet"),
    "wardrobe": Room(box(X0, BACK, -8.62, Y1), "carpet"),
}

DOOR = 2.04
HOLES: dict[str, Hole] = {
    # Front, from left to right
    "w_nursery": Hole("x", LIP, Y0, -7.61, -6.49, 0.78, 2.13, "window"),
    "w_empty": Hole("x", LIP, Y0, -3.86, -2.74, 0.78, 2.13, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", -1, 97),
    "w_bay": Hole("x", 0.0, Y0, 2.6093, 5.4907, 0.55, 2.00, "bay"),
    # Gables
    "w_left": Hole("y", L + LIP, X0, 1.75, 2.65, 0.90, 2.10, "window"),
    "w_right": Hole("y", X1, R - LIP, 1.75, 2.65, 1.15, 2.00, "window"),
    "side": Hole("y", X1, R - 0.09, 4.945, 5.855, 0.0, 2.05, "shut", 1, 0, -1),
    # Back
    "w_bed": Hole("x", Y1, D - LIP, -6.45, -5.35, 0.90, 2.10, "window"),
    "w_dining": Hole("x", Y1, D - LIP, -2.25, -1.15, 0.90, 2.10, "window"),
    "back": Hole("x", Y1, D - 0.09, 0.845, 1.755, 0.0, 2.05, "back", -1, 100, -1),
    "w_sink": Hole("x", Y1, D - LIP, 3.15, 4.25, 1.10, 2.05, "window"),
    # Inside
    "to_hall": Hole("y", -1.05, -0.95, 3.20, FRONT, 0, 2.14, "arch"),
    "to_kitchen": Hole("x", FRONT, BACK, 0.75, 1.65, 0, 2.05, "cased"),
    "to_dining": Hole("y", 0.50, 0.60, 5.20, 6.10, 0, 2.05, "cased"),
    # Its leaf is gone: it lies on four boxes in the dining room.
    "dining": Hole("x", FRONT, BACK, -2.15, -1.29, 0, DOOR, "cased"),
    "bath": Hole("x", FRONT, BACK, -4.10, -3.34, 0, DOOR, "door", -1, 86, 1),
    "bedroom": Hole("x", FRONT, BACK, -5.30, -4.50, 0, DOOR, "door", 1, 88, 1),
    "nursery": Hole("y", -5.55, -5.45, 3.275, 4.075, 0, DOOR, "door", 1, 88, -1),
    "empty": Hole("x", 3.10, 3.20, -2.05, -1.25, 0, DOOR, "door", 1, 87, -1),
    "closet": Hole("y", -4.85, -4.75, 1.95, 2.71, 0, DOOR, "door", 1, 100, 1),
    "wardrobe": Hole("y", -8.62, -8.52, 5.05, 6.80, 0, DOOR, "cased"),
    "furnace": Hole("x", 4.75, 4.85, 5.35, 6.05, 0, DOOR, "shut", 1, 0, 1),
    "phone": Hole("x", FRONT, BACK, -3.20, -2.94, 1.02, 1.38, "niche", 0, 0, -1),
    "linen": Hole("x", 3.10, 3.20, -4.70, -4.10, 0, DOOR, "shut", -1, 0, 1),
}

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.0, 1.6), (-0.6, 3.2), (-1.4, 3.68), (-5.5, 3.68), (-6.6, 3.0)), ((0.0, 1.6), (0.9, 3.0), (1.2, 4.2), (1.3, 5.2), (1.3, 7.5)), ((1.3, 5.2), (3.7, 6.6), (5.4, 6.4), (6.6, 5.4)), ((1.3, 5.4), (0.5, 5.65), (-0.6, 5.4), (-1.7, 4.2)),
    ((-1.65, 3.6), (-1.65, 2.6)), ((-3.72, 3.6), (-3.6, 5.6)), ((-4.9, 3.6), (-5.0, 5.0), (-6.4, 5.2)), ((0.9, 3.0), (2.1, 2.9)),
)
"""Where four people went for thirty-eight years."""

MIRRORS: dict[str, tuple[Box, Point]] = {
    "living": ((-0.95, Y0, X1, FRONT), (3.0, 3.1)), "hall": ((-5.45, 3.2, -1.05, FRONT), (-3.0, 3.68)), "nursery": ((X0, Y0, -5.55, FRONT), (-6.3, 2.9)), "empty": ((-4.75, Y0, -1.05, 3.1), (-2.9, 1.6)), "kitchen": ((0.6, BACK, X1, Y1), (3.0, 5.7)),
    "dining": ((-2.5, BACK, 0.5, Y1), (-0.4, 5.2)), "bath": ((-4.2, BACK, -2.6, Y1), (-3.6, 5.6)), "bedroom": ((-8.52, BACK, -4.3, Y1), (-5.6, 5.4)),
}
"""For each reflection: the box it is taken in, and where one stands to look round, clear of what the furnishers put in."""


def mirrors() -> list[dict]:
    """The same in the page's axes (y up, the street at +z), as src/world/mirrors.ts wants them."""
    return [{"lo": [x0, FLOOR, -y1], "hi": [x1, FLOOR + CEIL, -y0], "at": [x, FLOOR + 1.35, -y]} for (x0, y0, x1, y1), (x, y) in MIRRORS.values()]


def solid() -> list[Box]:
    """All that is not room or way, walls and the voids between them, as boxes."""
    ways = [way(h) for h in HOLES.values() if open_(h)]
    ways[:] = [(a, -0.02, c, d) if b == 0.0 else (a, b, c, d) for a, b, c, d in ways]
    xs = [L, R, *(p[0] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[::2])]
    ys = [0.0, D, *(p[1] for r in ROOMS.values() for p in r.poly), *(v for w in ways for v in w[1::2] if v >= 0)]
    return tiles(xs, ys, lambda x, y: not any(within(r.poly, x, y) for r in ROOMS.values()) and not any(a < x < c and b < y < d for a, b, c, d in ways))


__all__ = ["BACK", "CEIL", "DOOR", "FLOOR", "FRONT", "HOLES", "LIP", "MIRRORS", "NAME", "PATHS", "ROOMS", "SKIN", "X0", "X1", "Y0", "Y1", "Box", "D", "Hole", "L", "Point", "R", "Room", "mirrors", "open_", "rects", "solid", "way", "within"]
