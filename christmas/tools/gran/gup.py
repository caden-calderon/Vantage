"""Under the roof: a landing as wide as the flight, a door to each side, and the two rooms she keeps ready. Plan, walls, slopes, dormers from within, doors, floors, what stops a body.
All heights count from the upper floor, which lies UP over the lower one; kit axes of `grandmother`, whose roof (homes.py: eaves 3.05, slope 0.92, ridge over y 3.65) gives the slopes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from gplan import FLOOR, HEAD, LIP, RIGHT, SIDE, UP, X0, X1, Box, Hole, L, R
from gwalls import (
    BRASS_C,
    OAK,
    RAIL,
    SKIRT,
    STYLE,
    TOP,
    TRIM,
    WHITE,
    casing,
    frame,
    hinge,
    hole,
    lay4,
    leaf,
    moulding,
    sashes,
    strips,
)
from gwalls import along as in_wall
from kit import Asset, Mesh, Tint, srgb
from prints import framed
from shell import lay
from things import at, dim, patch, quad, shade
from walls import on

DEEP = 7.3
CEIL = TOP - UP
"""Flat, where the collar beams are: 2.2 m."""
LOWEST = 1.45
"""Headroom under which nobody walks."""
PITCH, THICK = 0.92, 0.2


def under(y: float) -> float:
    """How high the plaster is over the upper floor at a place y, slope or ceiling."""
    return min(CEIL, 3.05 + PITCH * (min(y, DEEP - y) + 0.3) - THICK - FLOOR - UP)


def meets(z: float) -> float:
    """Where the front slope is that high (y)."""
    return (z + THICK + FLOOR + UP - 3.05) / PITCH - 0.3


KNEE = 1.25
"""The low walls stand here, and as far from the back."""
FLAT = meets(CEIL)
STAND = meets(LOWEST)


class Attic(NamedTuple):
    x0: float
    x1: float
    dormer: float
    """the middle of its dormer"""
    door: Hole
    paper: tuple[str, Tint]
    slopes: tuple[str, Tint]
    boards: Tint
    floor: Tint


DORM, SILL, HEADS, IN = 0.55, 0.84, 1.86, 0.83
"""A dormer from within: half its width; its window from where to where; its front wall's inner face (y)."""
LID = 2.05
"""Its ceiling."""
ROOMS: dict[str, Attic] = {
    "girls": Attic(X0, 0.0, -2.35, Hole("y", 0.0, SIDE, 4.36, 5.06, 0, 1.86, "door", 1, 91, -1), ("wallpaper_small", (0.515, 0.455, 0.425, 0)), ("wallpaper_small", (0.515, 0.455, 0.425, 0)), (0.48, 0.462, 0.415, 0.05), (0.30, 0.335, 0.325, 0.05)),
    "boys": Attic(1.05, X1, 2.75, Hole("y", RIGHT, 1.05, 4.36, 5.06, 0, 1.86, "door", 1, 91, 1), ("panelling", (0.98, 1.0, 0.92, 0)), ("plaster", (0.47, 0.455, 0.41, 0)), (0.98, 1.0, 0.92, 0), (0.52, 0.56, 0.70, 0.05)),
}
GABLE = Hole("y", L + LIP, X0, 3.25, 4.05, 0.62, 1.72, "window")
"""Between the two beds on the left. On the right the chimney goes up."""
CHIMNEY: Box = (4.62, 3.12, X1, 4.18)
HATCH = (-1.72, -1.06, 0.08, 0.92)
"""The door to the eaves, in the back knee wall of the left room: x, z."""
BACK = 5.25
"""The landing's far wall."""
PAPER = STYLE["hall"]["bands"][0][3]


def walls_up(p: Mesh, name: str) -> None:
    """One room's skin."""
    r = ROOMS[name]
    x0, x1, d = r.x0, r.x1, r.dormer
    mat, tint = r.paper
    outline = [(KNEE, under(KNEE)), (FLAT, CEIL), (DEEP - FLAT, CEIL), (DEEP - KNEE, under(KNEE))]
    skin = [(-1e9, -1e9, 1e9, 1e9, mat, tint)]
    low = [(-1e9, -1e9, 1e9, 1e9, "trim", r.boards)] if name == "girls" else skin

    def end(side: str, x: float, holes: Sequence[tuple[float, float, float, float]]) -> None:
        """A wall across the house, up into the roof: y from hole to hole."""
        turn = side == "E"
        tops = [(-y, z) for y, z in outline[::-1]] if turn else outline
        cut = [(-b, c, -a, e) if turn else (a, c, b, e) for a, c, b, e in holes]
        with on(p, side, x, 0):
            lay(p, 0, tops, cut, skin)
            for u0, u1 in ((tops[0][0], tops[-1][0]),):
                gaps = sorted((a - 0.07, b + 0.07) for a, c, b, _ in cut if c < 0.1)
                e = 1
                for a, b in [*gaps, (u1, u1)]:
                    if a - u0 > 0.02:
                        moulding(p, u0, a, SKIRT, "trim", TRIM, e, 1 if a == u1 else 0)
                    u0, e = b, 0
    door = (r.door.a, 0, r.door.b, r.door.z1)
    glass = (GABLE.a, GABLE.z0, GABLE.b, GABLE.z1)
    end("W", x0, [glass] if name == "girls" else [door])
    end("E", x1, [door] if name == "girls" else [])
    # Knee walls, boarded; the front one stops at the dormer, the back one has a small door
    a, b = d - DORM, d + DORM
    h = under(KNEE)
    with on(p, "S", 0, KNEE):  # x runs the other way there
        for u0, u1 in ((-x1, -b), (-a, -x0)):
            lay(p, 0, [(u0, h), (u1, h)], [], low)
            moulding(p, u0, u1, SKIRT, "trim", TRIM, 1 if u0 == -x1 else -1, 1 if u1 == -x0 else -1)
            if name == "girls":
                grooves(p, u0, u1, 0.166, h, r.boards)
    with on(p, "N", 0, DEEP - KNEE):
        q = [(HATCH[0], HATCH[2], HATCH[1], HATCH[3])] if name == "girls" else []
        lay(p, 0, [(x0, h), (x1, h)], q, low)
        for u0, u1 in ((x0, HATCH[0] - 0.05), (HATCH[1] + 0.05, x1)) if q else ((x0, x1),):
            moulding(p, u0, u1, SKIRT, "trim", TRIM, int(u0 == x0), int(u1 == x1))
        if name == "girls":
            grooves(p, x0, x1, 0.166, h, r.boards, q)
    # The slopes: the back one whole, the front one round the dormer
    s_mat, s_tint = r.slopes
    top = meets(LID)
    down = lambda u0, u1, v0, v1: p.poly([(u0, v0, under(v0)), (u0, v1, under(v1)), (u1, v1, under(v1)), (u1, v0, under(v0))], s_mat, s_tint)
    down(x0, a, KNEE, FLAT)
    down(b, x1, KNEE, FLAT)
    down(a, b, top, FLAT)
    v0, v1 = DEEP - FLAT, DEEP - KNEE
    p.poly([(x0, v0, under(v0)), (x0, v1, under(v1)), (x1, v1, under(v1)), (x1, v0, under(v0))], s_mat, s_tint)
    p.poly([(x0, FLAT, CEIL), (x0, v0, CEIL), (x1, v0, CEIL), (x1, FLAT, CEIL)], "plaster", WHITE)
    for y, z, s in ((KNEE, h, 1), (DEEP - KNEE, h, -1)):  # a small moulding where slope and low wall meet
        for u0, u1 in ((x0, a), (b, x1)) if s > 0 else ((x0, x1),):
            p.poly([(u0, y + s * 0.002, z - 0.03), (u1, y + s * 0.002, z - 0.03), (u1, y + s * 0.016, z - 0.004), (u0, y + s * 0.016, z - 0.004)][:: -1 if s > 0 else 1], "trim", TRIM)
            p.poly([(u0, y + s * 0.016, z - 0.004), (u1, y + s * 0.016, z - 0.004), (u1, y + s * 0.03, z + 0.024), (u0, y + s * 0.03, z + 0.024)][:: -1 if s > 0 else 1], "trim", TRIM)
    # The dormer: cheeks, lid, the wall its window is in
    for x, s in ((a, 1), (b, -1)):
        cheek = [(x, IN, 0), (x, KNEE, 0), (x, KNEE, h), (x, top, LID), (x, IN, LID)]
        p.poly(cheek[::-1] if s < 0 else cheek, s_mat, s_tint)
    p.poly([(a, IN, LID), (a, top, LID), (b, top, LID), (b, IN, LID)], "plaster", WHITE)
    w = Hole("x", 0.7 + LIP, IN, d - 0.39, d + 0.39, SILL, HEADS, "window")
    with on(p, "S", 0, IN):
        lay(p, 0, [(-b, LID), (-a, LID)], [(-w.b, w.z0, -w.a, w.z1)], [(-1e9, -1e9, 1e9, 1e9, s_mat, s_tint)])
    lay4(p, w.a, w.lo, w.z0, w.b, w.hi, w.z1)
    sashes(p, w, -1)
    casing(p, w, w.hi, 1)
    if name == "girls":
        hole(p, GABLE)
    first = len(p.faces)
    strips(p, [(x0, KNEE, x1, DEEP - KNEE), (a, IN, b, KNEE)], 31 if name == "girls" else 32, r.floor, 0.135)
    if name == "girls":  # painted, the last time in 1970: worn to the wood where one walks
        for i in range(first, len(p.faces)):
            p.mats[i] = "trim"
    hole(p, r.door._replace(kind="cased"))
    with in_wall(p, r.door), at(p, *hinge(r.door)):  # one sees both its sides up here
        leaf(p, r.door.b - r.door.a - 0.04, r.door.z1 - 0.025)
        for z in (0.2, 1.55):
            p.tube([(-0.002, 0.02, z), (-0.002, 0.02, z + 0.09)], 0.006, "metal", 6, BRASS_C)
    if name == "boys":
        flue(p)
    else:
        eaves(p)


def grooves(p: Mesh, x0: float, x1: float, z0: float, z1: float, tint: Tint, holes: Sequence[tuple[float, float, float, float]] = (), step: float = 0.112) -> None:
    """Beaded boards: a line of shadow between each two."""
    for i in range(1, round((x1 - x0) / step)):
        x = x0 + i * step
        if not any(a - 0.07 < x < b + 0.07 for a, _, b, _ in holes):
            quad(p, x - 0.0021, z0, x + 0.0021, z1 - 0.03, "trim", dim(tint, 0.45), -0.0012)


def flue(p: Mesh) -> None:
    """The living room's chimney on its way up, plastered; warm on evenings when there is a fire."""
    x0, y0, _, y1 = CHIMNEY
    cream: Tint = (0.46, 0.44, 0.395, 0)
    p.poly([(x0, y1, 0), (x0, y0, 0), (x0, y0, CEIL), (x0, y1, CEIL)], "plaster", cream)
    p.poly([(x0, y0, 0), (X1, y0, 0), (X1, y0, CEIL), (x0, y0, CEIL)], "plaster", cream)
    p.poly([(X1, y1, 0), (x0, y1, 0), (x0, y1, CEIL), (X1, y1, CEIL)], "plaster", cream)
    with on(p, "E", x0, 0):
        moulding(p, -y1, -y0, SKIRT, "trim", TRIM, -1, -1)


def eaves(p: Mesh) -> None:
    """Behind the small door: rafters, rough boards, the cold side of the roof. It stands ajar."""
    a, b, z0, z1 = HATCH
    y0, y1 = DEEP - KNEE, DEEP - 0.12
    raw: Tint = (0.40, 0.37, 0.34, 0)
    roof = lambda y: max(0.02, 3.05 + PITCH * (DEEP - y + 0.3) - 0.03 - FLOOR - UP)
    x0, x1 = a - 0.75, b + 0.6
    p.poly([(x0, y0, -0.02), (x1, y0, -0.02), (x1, y1, -0.02), (x0, y1, -0.02)], "planks", raw)
    p.poly([(x0, y0, roof(y0)), (x0, y1, roof(y1)), (x1, y1, roof(y1)), (x1, y0, roof(y0))], "planks", dim(raw, 0.8))
    p.poly([(x0, y1, -0.02), (x1, y1, -0.02), (x1, y1, roof(y1)), (x0, y1, roof(y1))], "planks", dim(raw, 0.7))
    for x, s in ((x0, 1), (x1, -1)):
        p.poly([(x, y0, -0.02), (x, y1, -0.02), (x, y1, roof(y1)), (x, y0, roof(y0))][::-s], "planks", dim(raw, 0.7))
    with on(p, "S", 0, y0 + 0.02):  # the back of the boards
        lay(p, -0.02, [(-x1, roof(y0)), (-x0, roof(y0))], [(-b, z0, -a, z1)], [(-1e9, -1e9, 1e9, 1e9, "planks", dim(raw, 0.8))])
    for x in np.arange(x0 + 0.12, x1, 0.41):
        v = [(x + dx, y, roof(y) - drop) for y in (y0 + 0.02, y1) for dx, drop in ((0, 0.13), (0.045, 0.13), (0.045, 0), (0, 0))]
        p.add(np.array(v), [(0, 4, 5, 1), (1, 5, 6, 2), (3, 7, 4, 0)], "wood_raw", dim(raw, 1.3))
    with on(p, "N", 0, y0):  # its frame, its leaf on two strap hinges, a turn of wood to keep it shut
        frame_ = 0.05
        for q in ((a - frame_, z0 - 0.0, a, z1 + frame_), (b, z0 - 0.0, b + frame_, z1 + frame_), (a, z1, b, z1 + frame_), (a - frame_, z0 - 0.03, b + frame_, z0)):
            p.box((q[0], -0.014, q[1]), (q[2], 0, q[3]), "trim", TRIM, skip="k")
        for q, u in (((a, 0, z0), 0), ((b, 0, z0), 1)):
            p.poly([(q[0], 0.02, z0), (q[0], 0, z0), (q[0], 0, z1), (q[0], 0.02, z1)][:: 1 if u else -1], "trim", TRIM)
        p.poly([(a, 0, z0), (b, 0, z0), (b, 0.02, z0), (a, 0.02, z0)], "trim", TRIM)
        with at(p, (a + 0.004, -0.016, z0 + 0.006), -64):
            wide, tall = b - a - 0.008, z1 - z0 - 0.012
            p.box((0, -0.018, 0), (wide, 0, tall), "trim", (0.48, 0.462, 0.415, 0.05))
            grooves(p, 0, wide, 0.004, tall + 0.026, (0.48, 0.462, 0.415, 0.05))
            with at(p, (0, -0.0185, 0)):
                for i in range(1, 6):
                    quad(p, 0.112 * i - 0.0021, 0.004, 0.112 * i + 0.0021, tall - 0.004, "trim", (0.21, 0.2, 0.18, 0))
                for z in (0.1, tall - 0.14):
                    p.box((0.0, -0.003, z), (0.2, 0, z + 0.026), "metal", srgb("#2a2826", "metal"), skip="k")
                p.lathe([(0.0, 0)] and [(0.011, 0.0), (0.008, 0.0)], "trim", 8, (wide - 0.05, -0.02, tall / 2), TRIM)
            with at(p, (wide - 0.05, -0.018, tall * 0.52), pitch=90):
                p.lathe([(0.009, 0), (0.007, 0.012), (0.015, 0.022), (0.0135, 0.03), (0.0004, 0.034)], "walnut", 12, tint=(0.6, 0.5, 0.45, 0))


def landing(a: Asset) -> None:
    """As wide as the flight and hardly deeper: the hall's paper, a house in cross stitch, a bracket with a parchment shade."""
    p = a.near
    skin = [(-1e9, -1e9, 1e9, 1e9, "wallpaper_small", PAPER)]
    tops = [(HEAD, CEIL), (DEEP - FLAT, CEIL), (BACK, under(BACK))]
    for side, x, name in (("W", SIDE, "girls"), ("E", RIGHT, "boys")):
        h, turn = ROOMS[name].door, side == "E"
        cut = (-h.b, 0, -h.a, h.z1) if turn else (h.a, 0, h.b, h.z1)
        with on(p, side, x, 0):
            lay(p, 0, [(-y, z) for y, z in tops[::-1]] if turn else tops, [cut], skin)
            u0, u1 = (-BACK, cut[0] - 0.07) if turn else (cut[2] + 0.07, BACK)
            moulding(p, u0, u1, SKIRT, "trim", TRIM, int(turn), int(not turn))
    with on(p, "N", 0, BACK):
        lay(p, 0, [(SIDE, under(BACK)), (RIGHT, under(BACK))], [], skin)
        moulding(p, SIDE, RIGHT, SKIRT, "trim", TRIM, 1, 1)
        with at(p, (0.40, 0, 1.33), roll=0.5):
            framed(p, "prints", "stitch_house", 0.36, None, "walnut", (0.7, 0.6, 0.5, 0), 0.022, 0.03)
        # Ten watts: whoever comes down at night sees the steps, and the pictures along them
        with at(p, (0.77, 0, 1.30)):
            with at(p, pitch=90):
                p.lathe([(0.036, 0), (0.034, 0.005), (0.014, 0.009), (0.007, 0.014)], "chrome", 14, tint=BRASS_C)
            p.tube([(0, -0.01, 0), (0, -0.05, -0.018), (0, -0.085, -0.008), (0, -0.092, 0.03)], 0.0052, "chrome", 7, BRASS_C, caps=False)
            with at(p, (0, -0.092, 0)):
                p.lathe([(0.005, 0.02), (0.019, 0.026), (0.021, 0.031), (0.0105, 0.034), (0.0105, 0.062), (0.0004, 0.063)], "trim", 10, tint=TRIM)
                shade(p, 0.062, 0.062, 0.038, 0.088, "#ffc070", 1.1, pleats=12)
            a.lamp("table", (0, -0.092, 0.1), 0.14, size=0.03, room="landing")
    p.poly([(SIDE, HEAD, 0), (RIGHT, HEAD, 0), (RIGHT, BACK, 0), (SIDE, BACK, 0)], "oak", OAK)
    v = DEEP - FLAT
    p.poly([(SIDE, HEAD, CEIL), (SIDE, v, CEIL), (RIGHT, v, CEIL), (RIGHT, HEAD, CEIL)], "plaster", WHITE)
    p.poly([(SIDE, v, CEIL), (SIDE, BACK, under(BACK)), (RIGHT, BACK, under(BACK)), (RIGHT, v, CEIL)], "wallpaper_small", PAPER)


def shut(a: Asset) -> None:
    """What stops a body up there, and what it stands on."""
    a.floor([(SIDE, HEAD), (RIGHT, HEAD), (RIGHT, BACK), (SIDE, BACK)], 0, "wood")
    a.solid_box(SIDE, BACK, RIGHT, DEEP)
    a.solid_box(SIDE, 0, RIGHT, 1.95)
    for name, r in ROOMS.items():
        h = r.door
        a.floor([(r.x0, KNEE), (r.x1, KNEE), (r.x1, DEEP - KNEE), (r.x0, DEEP - KNEE)], 0, "wood")
        a.floor([(r.dormer - DORM, IN), (r.dormer + DORM, IN), (r.dormer + DORM, KNEE), (r.dormer - DORM, KNEE)], 0, "wood")
        a.floor([(h.lo, h.a), (h.hi, h.a), (h.hi, h.b), (h.lo, h.b)], 0, "wood")
        a.solid_box(h.lo, 0, h.hi, h.a)
        a.solid_box(h.lo, h.b, h.hi, DEEP)
        for x0, x1 in ((r.x0 - 0.3, r.dormer - DORM), (r.dormer + DORM, r.x1 + 0.3)):  # where one would bump one's head
            a.solid_box(max(x0, r.x0 if name == "boys" else x0), 0, min(x1, r.x1 if name == "girls" else x1), STAND)
        a.solid_box(r.x0 if name == "boys" else L, DEEP - STAND, r.x1 if name == "girls" else R, DEEP)
        with in_wall(a.near, h), at(a.near, *hinge(h)):
            a.solid_box(0.05, -0.02, h.b - h.a - 0.04, 0.02)
    a.solid_box(L - 0.3, 0, X0, DEEP)
    a.solid_box(X1, 0, R + 0.3, DEEP)
    a.solid_box(*CHIMNEY)


def upstairs(a: Asset) -> None:
    p = a.near
    with at(p, (0, 0, UP)):
        landing(a)
        for name in ROOMS:
            walls_up(p, name)
        shut(a)


__all__ = ["CEIL", "DORM", "HATCH", "IN", "KNEE", "RAIL", "ROOMS", "STAND", "frame", "leaf", "math", "patch", "under", "upstairs"]
