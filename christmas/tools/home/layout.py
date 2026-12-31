"""The floor plan of the ranch one can walk into, in numbers alone: every room as a polygon of its inner faces, every hole in a wall, and how one walks. Kit axes of `ladder`: the street is at -y,
the middle of the front door at x 0. Heights count from the floor, which lies FLOOR over the snow."""

from __future__ import annotations

from typing import NamedTuple

FLOOR, CEIL = 0.38, 2.44
L, S, D = -9.0, 3.9, 7.6
"""Outer faces: left gable, garage wall, back."""
SKIN, LIP = 0.18, 0.062
"""How thick an outer wall is, and how far into it the window casings of `ladder` reach."""

Point = tuple[float, float]


class Room(NamedTuple):
    poly: tuple[Point, ...]
    """counterclockwise from above"""
    floor: str
    """what is underfoot, as Asset.floor names it"""


X0, X1, Y0, Y1 = L + SKIN, S - SKIN, SKIN, D - SKIN


def box(x0: float, y0: float, x1: float, y1: float) -> tuple[Point, ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


ROOMS: dict[str, Room] = {
    "living": Room(box(-4.40, Y0, 0.95, 4.30), "carpet"),  # its right end, by the door, is the entry
    "dining": Room(((1.05, Y0), (X1, Y0), (X1, 4.30), (1.80, 4.30), (1.80, 3.40), (1.05, 3.40)), "lino"),
    "kitchen": Room(box(-1.80, 4.40, X1, Y1), "lino"),
    "hall": Room(box(X0, 3.35, -4.50, 4.30), "carpet"),
    "girl": Room(((X0, Y0), (-6.10, Y0), (-6.10, 3.25), (-7.45, 3.25), (-7.45, 2.55), (X0, 2.55)), "carpet"),
    "bath": Room(box(-6.00, Y0, -4.50, 3.25), "tile"),
    "baby": Room(box(X0, 4.40, -6.25, Y1), "carpet"),
    "parents": Room(box(-6.15, 4.40, -2.60, Y1), "carpet"),
    "girl_closet": Room(box(X0, 2.65, -7.55, 3.25), "carpet"),
    "parents_closet": Room(box(-2.50, 4.40, -1.90, 6.20), "carpet"),
}
"""The furnace stands between kitchen and bedroom (x -2.5..-1.9, y 6.3..7.42), behind a louvred door that is shut."""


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
    """window, front and back (they stand open on the snow), door (a leaf hangs in it), cased (none), shut (closed for good, a leaf and nothing behind)"""
    hinge: int = 0
    """-1: at `a`, 1: at `b`"""
    swing: float = 0
    """degrees it stands open"""
    into: int = 1
    """1: into the room at `hi`, -1: at `lo`"""


DOOR = 2.04
HOLES: dict[str, Hole] = {
    # Front, from left to right; sizes are those of `ladder` in tools/houses/homes.py
    "w_girl": Hole("x", LIP, Y0, -8.075, -6.725, 1.0, 2.0, "window"),
    "w_bath": Hole("x", LIP, Y0, -5.75, -4.75, 1.0, 2.0, "window"),
    "w_living": Hole("x", LIP, Y0, -3.65, -1.25, 0.55, 2.0, "window"),
    "front": Hole("x", 0.09, Y0, -0.455, 0.455, 0.0, 2.05, "front", 1, 97),
    "w_dining": Hole("x", LIP, Y0, 1.90, 3.10, 0.95, 2.05, "window"),
    # Back
    "w_sink": Hole("x", Y1, D - LIP, 1.15, 2.25, 1.05, 2.05, "window"),
    "back": Hole("x", Y1, D - 0.09, -1.355, -0.445, 0.0, 2.05, "back", 1, 97, -1),  # open on the yard: somebody carried two wet sheets out
    "w_parents": Hole("x", Y1, D - LIP, -4.10, -2.90, 1.0, 2.0, "window"),
    "w_baby": Hole("x", Y1, D - LIP, -8.10, -6.90, 1.0, 2.0, "window"),
    # Left gable: the end of the hall
    "w_hall": Hole("y", L + LIP, X0, 3.475, 4.175, 1.0, 2.0, "window"),
    # Inside
    "to_kitchen": Hole("x", 4.30, 4.40, -0.60, 0.30, 0, 2.1, "cased"),
    "to_dining": Hole("y", 0.95, 1.05, 2.45, 3.35, 0, 2.1, "cased"),
    "ell": Hole("x", 4.30, 4.40, 1.90, 3.62, 0, 2.14, "cased"),
    "to_hall": Hole("y", -4.50, -4.40, 3.40, 4.25, 0, 2.1, "cased"),
    "girl": Hole("x", 3.25, 3.35, -7.04, -6.24, 0, DOOR, "door", 1, 88, -1),
    "bath": Hole("x", 3.25, 3.35, -5.90, -5.10, 0, DOOR, "door", -1, 86, -1),
    "baby": Hole("x", 4.30, 4.40, -7.17, -6.37, 0, DOOR, "door", 1, 84, 1),
    "parents": Hole("x", 4.30, 4.40, -5.46, -4.66, 0, DOOR, "door", 1, 88, 1),
    "coats": Hole("y", 0.95, 1.05, 3.55, 4.25, 0, DOOR, "shut", 1),
    "girl_closet": Hole("x", 2.55, 2.65, -8.65, -7.72, 0, DOOR, "bifold", -1, 78, -1),
    "parents_closet": Hole("y", -2.60, -2.50, 4.55, 6.05, 0, DOOR, "sliding"),
    "furnace": Hole("y", -1.90, -1.80, 6.40, 7.10, 0, DOOR, "shut", 1),
    "garage": Hole("y", X1, S - 0.09, 4.50, 5.30, 0, DOOR, "shut", 1),
}
ENTRY = (-0.70, Y0, 0.95, 1.72)
"""The hard floor inside the front door."""

PATHS: tuple[tuple[Point, ...], ...] = (
    ((0.0, 0.2), (0.0, 1.8), (-0.15, 4.3), (0.3, 5.4)), ((-0.15, 4.3), (-0.5, 5.6), (-0.95, 7.3)),
    ((0.0, 1.8), (-1.6, 2.15), (-3.2, 2.2), (-3.9, 3.0), (-4.5, 3.8), (-6.4, 3.83), (-8.2, 3.83)),
    ((-5.5, 3.8), (-5.5, 2.6)), ((-6.64, 3.8), (-6.6, 2.4), (-7.3, 1.6)), ((-6.77, 3.8), (-6.9, 5.4), (-7.6, 6.2)), ((-5.06, 3.8), (-5.0, 4.8), (-3.9, 5.2), (-3.3, 5.8)),
)
"""Where thirty years of feet have gone: the carpet is flat and dark there."""


def bands() -> list[tuple[str, float, float, float, float]]:
    """Every wall that stops a body, as (axis it runs along, face, face, from, to), with the ways through taken out."""
    many: dict[tuple[str, float, float], list[tuple[float, float]]] = {}
    for r in ROOMS.values():
        n = len(r.poly)
        for i in range(n):
            (px, py), (ax, ay), (bx, by), (qx, qy) = (r.poly[(i + k) % n] for k in (-1, 0, 1, 2))
            # Round an outward corner the wall runs on to meet its neighbour; at a corner that juts into the room it ends.
            start, end = (0.1 if (vx - ux) * (wy - vy) - (vy - uy) * (wx - vx) > 0 else 0.0 for (ux, uy), (vx, vy), (wx, wy) in (((px, py), (ax, ay), (bx, by)), ((ax, ay), (bx, by), (qx, qy))))
            along = "x" if ay == by else "y"
            face = ay if along == "x" else ax
            inward = (1 if bx > ax else -1) if along == "x" else (-1 if by > ay else 1)
            outer = {("x", Y0): 0.0, ("x", Y1): D, ("y", X0): L, ("y", X1): S}.get((along, face))
            far = outer if outer is not None else round(face - inward * 0.10, 3)
            a, b = (ax, bx) if along == "x" else (ay, by)
            a, b = (a - start, b + end) if a < b else (b - end, a + start)
            many.setdefault((along, *sorted((face, far))), []).append((a, b))
    out = []
    for (along, lo, hi), spans in many.items():
        run: list[list[float]] = []
        for a, b in sorted(spans):
            if run and a <= run[-1][1]:
                run[-1][1] = max(run[-1][1], b)
            else:
                run.append([a, b])
        ways = sorted((h.a, h.b) for h in HOLES.values() if h.along == along and h.kind not in ("window", "shut") and h.lo < hi and h.hi > lo)
        for a, b in run:
            for u, v in ways:
                if a < u and v < b:
                    out.append((along, lo, hi, a, u))
                    a = v
            out.append((along, lo, hi, a, b))
    return out


def mirrors() -> list[dict]:
    """The boxes in which the page takes each room's reflections: corners, and the spot from which it looks round, in the page's axes (y up, the street at +z)."""
    out = []
    for name, room in ROOMS.items():
        if "closet" in name or name == "coats":
            continue
        xs, ys = [q[0] for q in room.poly], [q[1] for q in room.poly]
        x, y = MIDDLE.get(name, ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
        out.append({"lo": [min(xs), FLOOR, -max(ys)], "hi": [max(xs), FLOOR + CEIL, -min(ys)], "at": [round(x, 3), FLOOR + 1.35, round(-y, 3)]})
    return out


MIDDLE = {"girl": (-7.2, 1.4)}
"""Where the middle of a room is not a good place to stand."""
