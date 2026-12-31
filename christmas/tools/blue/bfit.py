"""What belongs to the walls of the quiet man's house: the fire's opening, kitchen units, sink, stove and refrigerator, tub, basin and water closet, warm-water heaters along the skirting, switches, sockets, lamps on ceilings,
pegs by the door. A function for each room of bplan.ROOMS; bbuild.py calls each after the room's walls. Nothing here is anybody's: what tells of him and of her is the furnishers'."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from bplan import CEIL, HOLES, X0, X1, Y0, Y1
from bwalls import BRASS_C, COLONIAL, STEEL, STEEL_C, TRIM, raised
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import lay
from things import at, dim, disc, level, quad
from walls import on, outlet, switch

BLACK, DARK = srgb("#15151a", "plastic"), srgb("#1c1b1a", "metal")
MILK: Tint = (0.64, 0.63, 0.58, 0)
"""Opal glass with nothing on behind it."""
GOLD = srgb("#a8905a", "enamel")
"""Stove and refrigerator are of the year when every kitchen had one of three colours."""
POWDER, POWDER_D = srgb("#a4bccb", "enamel"), srgb("#8fa9ba", "enamel")
"""The bath's own blue: tub, basin and water closet came as a set."""
TOP: Tint = srgb("#d8d2c0", "trim")
HIGH, DEEP = 0.90, 0.61
"""The worktop: how high, how far out."""
EYE = 1.40
"""Where the cupboards over it begin."""


# --- Pieces
def heater(p: Mesh, side: str, x: float, y: float, w: float) -> None:
    """Warm water in a finned pipe behind a cover of folded steel, along the skirting: open below, a slot on top. x, y: its middle."""
    prof = [(0.004, 0.19), (0.036, 0.186), (0.0365, 0.176), (0.03, 0.172)], [(0.046, 0.162), (0.056, 0.15), (0.058, 0.142), (0.058, 0.05), (0.054, 0.045)]
    enamel = srgb("#cfcbbd", "enamel")
    with on(p, side, x, y):
        a, b = -w / 2, w / 2
        for line in prof:
            n = len(line)
            p.add(np.array([(u, -d, z) for u in (a, b) for d, z in line]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "enamel", enamel)
        for z0, z1, d in ((0.012, 0.05, 0.03), (0.16, 0.176, 0.028)):  # what one sees in there: black, and the fins
            quad(p, a, z0, b, z1, "metal", (0.05, 0.05, 0.055, 0.2), -d)
        p.tube([(a, -0.034, 0.075), (b, -0.034, 0.075)], 0.012, "metal", 9, srgb("#7a4a30", "metal"), caps=False)
        for s, u in ((-1, a), (1, b)):  # caps over its ends
            p.bevel_box((u - (0.03 if s < 0 else 0.012), -0.062, 0.008), (u + (0.03 if s > 0 else 0.012), -0.002, 0.194), 0.004, "enamel", enamel)


def drum(a: Asset, x: float, y: float, r: float = 0.14, much: float = 0.0, room: str = "") -> None:
    """A lamp close under the ceiling: a ring of brushed steel and a shallow bowl of opal glass."""
    p = a.near
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(r * 0.93, 0), (r * 0.93, 0.03), (r * 0.88, 0.034)], "metal", 44, tint=STEEL)
        prof = [(r * 0.9, 0.03), (r, 0.042), (r * 0.98, 0.062), (r * 0.8, 0.086), (r * 0.45, 0.1), (0.012, 0.104)]
        if much:
            hot = np.repeat(np.array([0.4, 0.6, 0.8, 0.95, 1.0, 1.0]) * min(0.9, 1.7 * much + 0.12), 25)
            p.lathe(prof, "lit", 24, tint=np.array([(1.0, 0.60 + 0.05 * k, 0.25 + 0.06 * k, k * 0.5) for k in hot]))  # type: ignore[arg-type]
        else:
            p.lathe(prof, "glaze", 44, tint=MILK)
        p.lathe([(0.011, 0.103), (0.012, 0.11), (0.0005, 0.118)], "metal", 10, tint=STEEL)
    if much:
        a.lamp("ceiling", (x, y, CEIL - 0.17), much, size=0.09, room=room)


def grip(p: Mesh, x: float, y: float, z: float, mat: str = "chrome", tint: Tint = BRASS_C, k: float = 1.0) -> None:
    """A small round knob toward -y."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(0.011 * k, 0), (0.0065 * k, 0.01 * k), (0.0145 * k, 0.019 * k), (0.0125 * k, 0.027 * k), (0.0005, 0.029 * k)], mat, 10, tint=tint)


def front(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, knob: float = 0, tint: Tint = COLONIAL) -> None:
    """A cupboard's door, or a drawer's front if it is low: a frame, a raised panel, a knob. y: the face it lies on. knob: -1 at its left edge, 1 at its right, 0 in the middle; doors over the worktop have it low, those under it high."""
    t, w = 0.018, 0.052 if z1 - z0 > 0.25 else 0.03
    g = 0.0025
    x0, x1, z0, z1 = x0 + g, x1 - g, z0 + g, z1 - g
    p.box((x0, y - t + 0.002, z0), (x1, y, z1), "trim", tint, skip="kf")
    v = [(x + i * 0.002, y - t + 0.002 * (1 - j), z + k * 0.002) for j, s in ((0, 0), (1, 1)) for x, z, i, k in ((x0, z0, s, s), (x1, z0, -s, s), (x1, z1, -s, -s), (x0, z1, s, -s))]
    p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "trim", tint)  # the edge every hand and cloth has rounded
    hole = (x0 + w, z0 + w, x1 - w, z1 - w)
    q0, r0, q1, r1 = x0 + 0.002, z0 + 0.002, x1 - 0.002, z1 - 0.002
    lay(p, r0, [(q0, r1), (q1, r1)], [hole], [(-1e9, -1e9, 1e9, 1e9, "trim", tint)], y=y - t)
    with at(p, (0, y - t, 0)):
        raised(p, *hole, "trim", tint, 0.007)
    if z1 - z0 < 0.25 or knob == 0:
        for u in ((x0 + x1) / 2,) if x1 - x0 < 0.5 else (x0 + (x1 - x0) * 0.27, x0 + (x1 - x0) * 0.73):
            grip(p, u, y - t, (z0 + z1) / 2)
    else:
        grip(p, x0 + 0.027 if knob < 0 else x1 - 0.027, y - t, z0 + 0.075 if z0 > 1 else z1 - 0.075)


def base(p: Mesh, x0: float, x1: float, fronts: Sequence[tuple[float, float, str]]) -> None:
    """Units under a worktop, against a wall at y 0. fronts: from where to where, and what: `d` a drawer over a door, `dd` over two, `4` four drawers, `s` two doors under a sink with a blind front over them."""
    f, top = -(DEEP - 0.05), HIGH - 0.04
    p.box((x0, f, 0.095), (x1, -0.002, top), "trim", COLONIAL, skip="kbt")
    p.box((x0, f + 0.065, 0), (x1, -0.002, 0.096), "rubber", (0.7, 0.7, 0.75, 0.2), skip="kbt")
    p.poly([(x0, f, 0.095), (x0, f + 0.065, 0.095), (x1, f + 0.065, 0.095), (x1, f, 0.095)], "trim", dim(COLONIAL, 0.6))
    for a, b, what in fronts:
        if what == "4":
            for z0, z1 in pairwise((0.105, 0.33, 0.52, 0.69, top - 0.01)):
                front(p, a, z0, b, z1, f)
            continue
        m = (a + b) / 2
        front(p, a, 0.70, b, top - 0.01, f)
        if what == "d":
            front(p, a, 0.105, b, 0.69, f, 1)
        else:
            front(p, a, 0.105, m, 0.69, f, 1)
            front(p, m, 0.105, b, 0.69, f, -1)


def worktop(p: Mesh, x0: float, x1: float, hole: tuple[float, float, float, float] | None = None) -> None:
    """Laminate, off-white, rolled over in front, with a strip as high as a hand up the wall."""
    u0, v0, u1, v1 = hole or (x1, -0.1, x1, -0.1)
    for a, b, c, d in ((x0, -DEEP + 0.012, u0, -0.018), (u0, -DEEP + 0.012, u1, v0), (u0, v1, u1, -0.018), (u1, -DEEP + 0.012, x1, -0.018)):
        if c - a > 1e-4:
            level(p, a, b, c, d, HIGH, "trim", TOP)
    line = [(-DEEP + 0.012, HIGH), (-DEEP + 0.004, HIGH - 0.003), (-DEEP, HIGH - 0.012), (-DEEP, HIGH - 0.032), (-DEEP + 0.004, HIGH - 0.038), (-DEEP + 0.05, HIGH - 0.038)]
    n = len(line)
    p.add(np.array([(x, y, z) for x in (x0, x1) for y, z in line]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "trim", TOP, smooth=True)
    for x, s in ((x0, -1), (x1, 1)):
        p.poly([(x, 0, HIGH), *((x, y, z) for y, z in line), (x, 0, HIGH - 0.038)][::s], "trim", dim(TOP, 0.92))
    p.box((x0, -0.018, HIGH), (x1, 0, HIGH + 0.095), "trim", TOP, skip="kb")


def splash(p: Mesh, x0: float, z0: float, x1: float, z1: float) -> None:
    """Tiles over the worktop, four and a quarter inches, a finger thick at their edge."""
    first = len(p.faces)
    p.box((x0, -0.007, z0), (x1, 0, z1), "tile", (0.52, 0.515, 0.49, 0), skip="kb")
    for i in range(first, len(p.faces)):
        p.uvs[i] = p.uvs[i] * 1.39


def upper(p: Mesh, x0: float, x1: float, z0: float, z1: float, doors: int, deep: float = 0.32) -> None:
    p.box((x0, -deep, z0), (x1, -0.002, z1), "trim", COLONIAL, skip="k")
    w = (x1 - x0) / doors
    for i in range(doors):
        front(p, x0 + i * w, z0 + 0.004, x0 + (i + 1) * w, z1 - 0.02, -deep, 1 if doors == 1 or i % 2 == 0 else -1)
    v = [(x, y, z) for x in (x0, x1) for y, z in ((-deep, z1 - 0.018), (-deep - 0.018, z1 - 0.012), (-deep - 0.03, z1 + 0.012), (-deep - 0.03, z1 + 0.02), (0, z1 + 0.02))]
    p.add(np.array(v), [*((i, 5 + i, 6 + i, i + 1) for i in range(4)), (0, 1, 2, 3, 4), (9, 8, 7, 6, 5)], "trim", COLONIAL)


# --- Rooms
def hall(a: Asset) -> None:
    p = a.near
    drum(a, 0.0, 1.32, 0.15)
    drum(a, -0.5, 3.6, 0.12)
    switch(p, "S", -0.62, Y0, 2, (-1, 1))
    switch(p, "W", -0.95, 1.985, 1, (-1,))
    switch(p, "S", -1.15, 4.0, 1, (-1,))
    switch(p, "N", -1.56, 5.11, 1, (-1,))  # the bath's
    for side, x, y in (("W", -0.95, 1.62), ("E", -0.05, 3.0), ("N", -1.76, 5.11)):
        outlet(p, side, x, y)
    heater(p, "E", 0.95, 0.56, 0.62)  # behind the open door
    pegs(p)
    with on(p, "E", -0.05, 2.42, 1.5), at(p, pitch=90):  # it is kept at sixty-four
        p.lathe([(0.052, 0), (0.05, 0.006), (0.042, 0.008), (0.041, 0.024), (0.036, 0.03), (0.0005, 0.032)], "plastic", 24, tint=srgb("#c9bd9c", "plastic"))
        p.lathe([(0.0425, 0.01), (0.0435, 0.0145), (0.0425, 0.019)], "chrome", 24, tint=BRASS_C)
    with on(p, "E", -0.05, 3.55, 2.06):  # the bell's box
        p.bevel_box((-0.11, -0.05, -0.065), (0.11, 0, 0.065), 0.008, "oak", (0.42, 0.42, 0.44, 0))
        quad(p, -0.085, -0.045, 0.085, 0.045, "cloth_plain", srgb("#a89c84", "cloth_plain"), -0.0505)
    with at(p, (-0.5, 2.62, CEIL), pitch=180):  # the smoke detector
        p.lathe([(0.066, 0), (0.066, 0.012), (0.058, 0.03), (0.04, 0.036), (0.0005, 0.037)], "plastic", 20, tint=srgb("#d4cfbe", "plastic"))


def pegs(p: Mesh) -> None:
    """A board with five turned pegs on the wall to the left as one comes in, at a hand's height."""
    with on(p, "W", -0.95, 0.994, 1.68):
        p.bevel_box((-0.64, -0.018, -0.045), (0.64, 0.001, 0.045), 0.006, "oak", (0.36, 0.36, 0.38, 0.05))
        for i in range(5):
            with at(p, (-0.554 + 0.277 * i, -0.018, 0.004), pitch=82):
                p.lathe([(0.0125, -0.004), (0.0085, 0.012), (0.0075, 0.045), (0.0125, 0.062), (0.0135, 0.07), (0.009, 0.078), (0.0005, 0.08)], "oak", 12, tint=(0.36, 0.36, 0.38, 0.05))


def living(a: Asset) -> None:
    p = a.near
    hearth(p)
    heater(p, "S", 2.65, Y0, 1.76)
    heater(p, "E", X1, 1.05, 0.9)
    switch(p, "W", 1.05, 0.87, 1, (-1,))
    switch(p, "N", 2.87, 4.0, 1, (-1,))
    for side, x, y in (("W", 1.05, 2.15), ("S", 4.1, Y0), ("E", X1, 3.1), ("N", 2.2, 4.0), ("S", 1.4, Y0)):
        outlet(p, side, x, y)


def hearth(p: Mesh) -> None:
    """Common brick, cleaned; a slab of slate before it; over it a board and a shelf in the room's blue. Swept, empty: there is a boiler for the warmth."""
    h = HOLES["hearth"]
    m, half, top, deep = (h.a + h.b) / 2, (h.b - h.a) / 2, h.z1, h.hi - h.lo
    soot = lambda k: (*(0.5 * k * v for v in (1.0, 0.95, 0.9)), 0.0)
    clean: Tint = (0.5, 0.485, 0.47, 0)
    with on(p, "W", h.hi, m):
        b, c = half - 0.12, 0.045  # it narrows toward the back; c: how far the bricks stand out of the plaster
        p.poly([(-b, deep, 0), (b, deep, 0), (b * 0.96, deep - 0.05, top + 0.06), (-b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.13))
        p.poly([(-half, -c, 0), (-b, deep, 0), (-b * 0.96, deep - 0.05, top + 0.06), (-half, -c, top + 0.06)], "brick_old", soot(0.26))
        p.poly([(b, deep, 0), (half, -c, 0), (half, -c, top + 0.06), (b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.26))
        p.poly([(-half, -c + 0.02, top + 0.05), (-b, deep, top + 0.05), (b, deep, top + 0.05), (half, -c + 0.02, top + 0.05)], "rubber", dim(PLAIN, 0.4))
        p.poly([(-half, 0, 0.013), (half, 0, 0.013), (b, deep, 0.013), (-b, deep, 0.013)], "brick_old", soot(0.34))
        w, high = half + 0.27, 0.925
        lay(p, 0.0, [(-w, high), (w, high)], [(-half, 0, half, top)], [(-1e9, -1e9, 1e9, 1e9, "brick_old", clean)], y=-c)
        p.poly([(-half, -c, top), (half, -c, top), (half, 0.05, top), (-half, 0.05, top)], "brick_old", soot(0.7))
        for x, s in ((-w, 1), (w, -1)):
            p.poly([(x, -c, 0), (x, 0, 0), (x, 0, high), (x, -c, high)][::-s], "brick_old", clean)
        p.poly([(-half, -c - 0.0015, top - 0.004), (half, -c - 0.0015, top - 0.004), (half, -c - 0.0015, top + 0.004), (-half, -c - 0.0015, top + 0.004)], "metal", DARK)  # the iron the bricks over it lie on
        soft(p, (-w - 0.05, -0.43, 0), (w + 0.05, 0.0, 0.016), 0.005, "concrete", (0.2, 0.215, 0.24, 0.1), "kb")
        p.box((-w - 0.02, -c - 0.012, high), (w + 0.02, 0, 1.12), "trim", COLONIAL, skip="kf")
        lay(p, high, [(-w - 0.02, 1.12), (w + 0.02, 1.12)], [(-w + 0.04, high + 0.028, w - 0.04, 1.07)], [(-1e9, -1e9, 1e9, 1e9, "trim", COLONIAL)], y=-c - 0.012)
        with at(p, (0, -c - 0.012, 0)):
            raised(p, -w + 0.04, high + 0.028, w - 0.04, 1.07, "trim", COLONIAL, 0.009)
        prof = ((-c - 0.012, 1.08), (-c - 0.02, 1.085), (-c - 0.03, 1.1), (-c - 0.055, 1.125), (-c - 0.075, 1.135), (-c - 0.08, 1.15))
        n, g = len(prof), [abs(q[0]) - c - 0.012 for q in prof]
        v = [(s * (w + 0.02 + g[i]), prof[i][0], prof[i][1]) for s in (-1, 1) for i in range(n)] + [(s * (w + 0.02 + g[i]), 0, prof[i][1]) for s in (-1, 1) for i in range(n)]
        p.add(np.array(v), [f for i in range(n - 1) for f in ((i, n + i, n + i + 1, i + 1), (2 * n + i, i, i + 1, 2 * n + i + 1), (n + i, 3 * n + i, 3 * n + i + 1, n + i + 1))], "trim", COLONIAL)
        soft(p, (-w - 0.13, -0.2, 1.15), (w + 0.13, 0, 1.185), 0.008, "trim", COLONIAL, "k")


def kitchen(a: Asset) -> None:
    p = a.near
    # The garden side: worktop from the back door's casing to where the table begins, the sink under the window
    with on(p, "N", 0, Y1):
        x0, x1, s0, s1 = 0.80, 3.20, 1.60, 2.40
        base(p, x0, x1, ((x0, 1.24, "d"), (1.24, 1.56, "4"), (1.56, 2.44, "s"), (2.44, x1, "dd")))
        worktop(p, x0 - 0.012, x1 + 0.012, (s0 + 0.012, -0.53, s1 - 0.012, -0.075))
        basins(p, s0, -0.54, s1, -0.065)
        w = HOLES["w_sink"]
        splash(p, x0 - 0.012, HIGH + 0.095, w.a - 0.093, EYE)
        splash(p, w.b + 0.093, HIGH + 0.095, x1 + 0.012, EYE)
        upper(p, x0, w.a - 0.1, EYE, 2.14, 1)
        upper(p, w.b + 0.1, x1, EYE, 2.14, 2)
        a.solid_box(x0 - 0.012, -DEEP, x1 + 0.012, 0)
    # The chimney's side: refrigerator, a hand's breadth of worktop, the stove with its hood
    with on(p, "S", 0, 4.1):
        refrigerator(p, -1.70, -0.98)
        a.solid_box(-1.70, -0.71, -0.98, 0)
        base(p, -2.06, -1.72, ((-2.06, -1.72, "d"),))
        worktop(p, -2.065, -1.715)
        splash(p, -2.065, HIGH + 0.095, -1.715, EYE)
        splash(p, -2.85, 0.92, -2.065, 1.52)
        upper(p, -2.06, -1.72, EYE, 2.14, 1)
        upper(p, -1.70, -0.98, 1.76, 2.14, 2)
        upper(p, -2.85, -2.07, 1.665, 2.14, 2)
        a.solid_box(-2.85, -0.655, -1.715, 0)
        with at(p, (-2.46, 0, 0)):
            stove(p)
            hood(a)
    with at(p, (1.9, 5.55, CEIL), pitch=180):  # a ring of cold light nobody has on in the evening
        p.lathe([(0.06, 0), (0.058, 0.02), (0.02, 0.035), (0.018, 0.06), (0.05, 0.066), (0.0005, 0.07)], "metal", 18, tint=STEEL)
        t = np.linspace(0, 2 * math.pi, 29)
        p.tube(np.c_[0.15 * np.cos(t), 0.15 * np.sin(t), np.full(29, 0.055)], 0.0145, "glaze", 8, MILK, caps=False)
        for q in (0.3, 0.3 + math.pi / 2, 0.3 + math.pi, 0.3 + 1.5 * math.pi):
            p.tube([(0.045 * math.cos(q), 0.045 * math.sin(q), 0.045), (0.14 * math.cos(q), 0.14 * math.sin(q), 0.045)], 0.004, "metal", 5, STEEL, caps=False)
    heater(p, "N", 3.95, Y1, 1.0)
    switch(p, "S", 0.24, 4.1, 2, (-1, -1))
    outlet(p, "E", X1, 6.35)
    outlet(p, "E", X1, 4.45)
    with at(p, (0, -0.007, 0)):
        outlet(p, "N", 1.18, Y1, 1.14)
        outlet(p, "N", 2.86, Y1, 1.14)


def basins(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """Two bowls pressed out of one sheet of steel, and a tap that swings over both."""
    steel, rim, m, n = srgb("#b4b4b0", "metal"), HIGH + 0.006, (x0 + x1) / 2, 4
    big = lambda g, r: oblong(x0 + g, y0 + g, x1 - g, y1 - g, r, n)
    loops(p, [raise_(big(0, 0.03), HIGH + 0.0004), raise_(big(0.002, 0.03), HIGH + 0.0045), raise_(big(0.009, 0.024), rim)], "metal", steel)
    for s in (-1, 1):
        a, b = (x0 + 0.009, m) if s < 0 else (m, x1 - 0.009)
        out = oblong(a, y0 + 0.009, b, y1 - 0.009, (0, 0, 0.024, 0.024) if s < 0 else (0.024, 0.024, 0, 0), n)
        q = (a + 0.022 if s < 0 else a + 0.012, y0 + 0.032, b - 0.012 if s < 0 else b - 0.022, y1 - 0.075)
        into = lambda g, z, r, q=q: raise_(oblong(q[0] + g, q[1] + g, q[2] - g, q[3] - g, r, n), z)
        loops(p, [raise_(out, rim), into(0, rim, 0.05)], "metal", steel, smooth=False)
        c = np.array([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2])
        d = into(0, 0, 0.05)[:, :2] - c
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        loops(p, [into(0, rim, 0.05), into(0.004, rim - 0.003, 0.05), into(0.009, rim - 0.015, 0.05), into(0.016, HIGH - 0.14, 0.05), into(0.0225, HIGH - 0.157, 0.05), into(0.04, HIGH - 0.165, 0.05), raise_(d * 0.045 + c, HIGH - 0.171)], "metal", dim(steel, 0.9))
        with at(p, (*c, HIGH - 0.1715)):
            p.lathe([(0.046, 0.0005), (0.042, 0.003), (0.032, 0.0), (0.0005, 0.001)], "chrome", 16)
            disc(p, (0, 0, 0.0014), 0.02, "metal", DARK, 12)
    y = y1 - 0.034
    soft(p, (m - 0.1, y - 0.024, rim - 0.001), (m + 0.1, y + 0.024, rim + 0.014), 0.006, "chrome", PLAIN, "b")
    p.lathe([(0.02, 0), (0.019, 0.02), (0.0145, 0.03)], "chrome", 16, (m, y, rim + 0.013))
    p.tube(bend([(m, y, rim + 0.03), (m, y - 0.004, rim + 0.12), (m, y - 0.03, rim + 0.155), (m, y - 0.1, rim + 0.165), (m, y - 0.165, rim + 0.15), (m, y - 0.178, rim + 0.122)], 3), 0.0098, "chrome", 10, caps=True)
    for s in (-1, 1):
        with at(p, (m + s * 0.075, y, rim + 0.013), 14 * s):
            p.lathe([(0.018, 0), (0.017, 0.014), (0.0235, 0.02), (0.0225, 0.036), (0.016, 0.041), (0.0005, 0.042)], "chrome", 14)


def refrigerator(p: Mesh, x0: float, x1: float) -> None:
    """Against a wall at y 0, a freezer over it; long handles where the two doors meet, hinged on the side of the stove."""
    f = -0.63
    soft(p, (x0 + 0.004, f, 0.07), (x1 - 0.004, -0.03, 1.665), 0.006, "enamel", GOLD, "kb")
    p.box((x0 + 0.02, f - 0.02, 0.012), (x1 - 0.02, -0.03, 0.074), "metal", DARK, skip="kb")
    for i in range(5):
        p.box((x0 + 0.03, f - 0.026, 0.018 + 0.011 * i), (x1 - 0.03, f - 0.02, 0.024 + 0.011 * i), "metal", srgb("#4a4640", "metal"), skip="k")
    p.box((x0 + 0.012, f - 0.008, 0.085), (x1 - 0.012, f, 1.66), "rubber", (0.9, 0.88, 0.8, 0), skip="k")  # the doors' seals
    for z0, z1 in ((0.082, 1.178), (1.186, 1.668)):
        soft(p, (x0, f - 0.065, z0), (x1, f - 0.008, z1), 0.011, "enamel", GOLD)
    x = x1 - 0.05
    for z0, z1 in ((0.80, 1.165), (1.2, 1.44)):
        soft(p, (x - 0.014, f - 0.108, z0), (x + 0.014, f - 0.092, z1), 0.006, "chrome", STEEL_C)
        quad(p, x - 0.008, z0 + 0.02, x + 0.008, z1 - 0.02, "oak", (0.3, 0.29, 0.29, 0), f - 0.1085)
        for z in (z0 + 0.012, z1 - 0.036):
            p.box((x - 0.011, f - 0.093, z), (x + 0.011, f - 0.064, z + 0.024), "chrome", STEEL_C, skip="kf")


def stove(p: Mesh, w: float = 0.76) -> None:
    """Electric, four rings, against a wall at y 0, its middle at x 0. The clock on its back is a plate with a hole for one: no hands in here but the furnisher's."""
    f, h = -0.625, w / 2
    soft(p, (-h + 0.002, f, 0.06), (h - 0.002, -0.02, HIGH - 0.03), 0.004, "enamel", GOLD, "kbt")
    p.box((-h + 0.02, f + 0.05, 0), (h - 0.02, -0.02, 0.065), "metal", DARK, skip="kbt")
    soft(p, (-h, f - 0.022, HIGH - 0.034), (h, -0.02, HIGH + 0.004), 0.008, "enamel", GOLD, "kb")
    soft(p, (-h + 0.006, f - 0.02, 0.075), (h - 0.006, f, 0.225), 0.006, "enamel", GOLD, "k")
    soft(p, (-h + 0.006, f - 0.032, 0.235), (h - 0.006, f, 0.845), 0.009, "enamel", GOLD, "k")
    soft(p, (-0.25, f - 0.0345, 0.40), (0.25, f - 0.031, 0.68), 0.0015, "chrome", STEEL_C, "k")
    quad(p, -0.238, 0.412, 0.238, 0.668, "glass_dark", PLAIN, f - 0.0352)
    for z, tall, out in ((0.775, 0.022, 0.04), (0.185, 0.016, 0.026)):
        soft(p, (-0.31, f - 0.032 - out, z), (0.31, f - 0.032 - out + 0.016, z + tall), 0.006, "chrome", STEEL_C)
        for x in (-0.28, 0.28):
            p.box((x - 0.011, f - 0.034 - out + 0.016, z + 0.002), (x + 0.011, f - 0.019, z + tall - 0.002), "chrome", STEEL_C, skip="kf")
    for x, y, r in ((-0.19, -0.46, 0.098), (0.19, -0.46, 0.078), (-0.19, -0.2, 0.078), (0.19, -0.2, 0.098)):
        with at(p, (x, y, HIGH + 0.004)):
            p.lathe([(r + 0.017, 0.0), (r + 0.013, 0.0045), (r + 0.006, 0.0022), (r * 0.6, 0.0014), (0.0005, 0.0012)], "chrome", 24, tint=(0.42, 0.42, 0.42, 0.15))
            turns = 4.2 if r > 0.09 else 3.3
            t = np.linspace(0, turns * 2 * math.pi, round(turns * 14) + 1)
            k = r - 0.0195 * t / (2 * math.pi)
            rows = [np.c_[(k + 0.0062 * math.cos(q)) * np.cos(t), (k + 0.0062 * math.cos(q)) * np.sin(t), np.full(len(t), 0.0095 + 0.0062 * math.sin(q))] for q in np.radians((-15, 50, 130, 195))]
            m = len(t)  # the upper half of it: nobody sees the other
            p.add(np.vstack(rows), [(j * m + i, j * m + i + 1, j * m + m + i + 1, j * m + m + i) for j in range(3) for i in range(m - 1)], "metal", (0.06, 0.055, 0.055, 0), smooth=True)
            p.poly([row[0] for row in rows], "metal", (0.05, 0.045, 0.045, 0))
    # Its back: a panel leaning a little, five knobs, a dark dial
    v = [(x, y, z) for x in (-h, h) for y, z in ((-0.085, HIGH + 0.002), (-0.078, HIGH + 0.02), (-0.056, HIGH + 0.158), (-0.045, HIGH + 0.17), (-0.02, HIGH + 0.17), (-0.02, HIGH))]
    p.add(np.array(v), [*((i, 6 + i, 7 + i, i + 1) for i in range(5)), (0, 1, 2, 3, 4, 5), (11, 10, 9, 8, 7, 6)], "enamel", GOLD)
    with at(p, (0, -0.0675, HIGH + 0.088), pitch=-9):
        quad(p, -0.36, -0.052, 0.36, 0.052, "metal", srgb("#2b2824", "metal"), -0.0006)
        quad(p, -0.062, -0.036, 0.062, 0.036, "glass_dark", PLAIN, -0.0022)
        for x in (-0.31, -0.22, 0.13, 0.22, 0.31):
            with at(p, (x, -0.0006, 0), pitch=90):
                p.lathe([(0.0225, 0), (0.021, 0.004), (0.0155, 0.006), (0.0145, 0.022), (0.0005, 0.024)], "plastic", 14, tint=BLACK)
            p.box((x - 0.002, -0.026, -0.013), (x + 0.002, -0.0235, 0.013), "chrome", skip="k")


def hood(a: Asset, w: float = 0.76) -> None:
    """Over the stove; the lamp in it is the one that is always left on."""
    p, h, z = a.near, w / 2, 1.52
    v = [(x, y, q) for x in (-h, h) for y, q in ((-0.46, z), (-0.462, z + 0.045), (-0.33, z + 0.143), (0, z + 0.143), (0, z))]
    p.add(np.array(v), [*((i, 5 + i, 6 + i, i + 1) for i in range(3)), (0, 1, 2, 3, 4), (9, 8, 7, 6, 5)], "enamel", GOLD)
    p.poly([(-h, 0, z + 0.012), (h, 0, z + 0.012), (h, -0.45, z + 0.012), (-h, -0.45, z + 0.012)], "enamel", dim(GOLD, 0.75))
    p.box((-h, -0.46, z), (h, -0.445, z + 0.013), "enamel", GOLD, skip="t")
    p.poly([(-0.16, -0.05, z + 0.0105), (0.16, -0.05, z + 0.0105), (0.16, -0.27, z + 0.0105), (-0.16, -0.27, z + 0.0105)], "metal", dim(STEEL, 0.8))
    p.poly([(-0.07, -0.31, z + 0.0095), (0.07, -0.31, z + 0.0095), (0.07, -0.41, z + 0.0095), (-0.07, -0.41, z + 0.0095)], "lit", (1.0, 0.63, 0.29, 0.28))
    for x in (0.24, 0.29):
        p.bevel_box((x - 0.012, -0.468, z + 0.014), (x + 0.012, -0.459, z + 0.03), 0.002, "plastic", BLACK)
    a.lamp("table", (0, -0.36, z - 0.02), 0.13, size=0.035, room="kitchen")


def music(a: Asset) -> None:
    p = a.near
    heater(p, "S", -3.55, Y0, 0.95)
    heater(p, "S", -1.65, Y0, 0.95)
    switch(p, "E", -1.05, 1.98, 1, (-1,))
    for side, x, y in (("N", -2.15, 3.05), ("N", -4.35, 3.05), ("W", X0, 1.2), ("S", -2.6, Y0), ("E", -1.05, 1.1)):
        outlet(p, side, x, y)


def bedroom(a: Asset) -> None:
    p = a.near
    heater(p, "N", -2.8, Y1, 1.1)
    switch(p, "E", -2.0, 5.1, 1, (-1,))
    for side, x, y in (("W", X0, 4.85), ("W", X0, 6.92), ("E", -2.0, 6.5), ("S", -3.25, 4.0)):
        outlet(p, side, x, y)


def closet(a: Asset) -> None:
    """A rod, a shelf over it; what hangs there is the bedroom's builder's."""
    p = a.near
    p.tube([(-4.64, 3.55, 1.68), (-3.5, 3.55, 1.68)], 0.0165, "oak", 12, (0.42, 0.42, 0.42, 0), caps=False)
    p.box((-4.64, 3.2, 1.78), (-3.5, 3.56, 1.8), "trim", TRIM, skip="klr")
    for x, s in ((-4.64, 1), (-3.5, -1)):
        p.box((x if s > 0 else x - 0.018, 3.2, 1.7), (x + 0.018 if s > 0 else x, 3.56, 1.78), "trim", TRIM, skip="kt")


def bath(a: Asset) -> None:
    p = a.near
    tub(a)
    with on(p, "W", -1.90, 5.475):
        basin(a)
    with on(p, "W", -1.90, 6.04):
        closet_(p)
        a.solid_box(-0.2, -0.65, 0.2, 0)
    with on(p, "E", -0.45, 6.2, 1.22):  # a bar for one towel, two brackets
        p.tube([(-0.13, -0.062, 0), (0.13, -0.062, 0)], 0.008, "chrome", 12, caps=False)
        for x in (-0.13, 0.13):
            p.bevel_box((x - 0.016, -0.074, -0.018), (x + 0.016, 0, 0.018), 0.005, "chrome")
    outlet(p, "S", -1.63, 5.21, 1.12)


def rings(p: Mesh, many: Sequence[np.ndarray], mat: str, tint: Tint, close: bool = False) -> None:
    loops(p, many, mat, tint, cap=close)


def oval(cx: float, cy: float, rx: float, ry: float, z: float, e: float = 2.0, t: np.ndarray | int = 28) -> np.ndarray:
    """A ring between an ellipse (e 2) and a box (e 6)."""
    t = np.arange(t) / t * 2 * math.pi if isinstance(t, int) else t
    c, s = np.cos(t), np.sin(t)
    r = ((np.abs(c) / rx) ** e + (np.abs(s) / ry) ** e) ** (-1 / e)
    return np.c_[cx + c * r, cy + s * r, np.full(len(t), z)]


def turns(rx: float, ry: float, e: float, n: int) -> np.ndarray:
    """n angles for `oval`: close together where it turns, far apart along its straight sides, and the same in all four quarters."""
    t = np.linspace(0, 2 * math.pi, 2881)
    way = np.diff(oval(0, 0, rx, ry, 0, e, t)[:, :2], axis=0)
    long = np.linalg.norm(way, axis=1)
    a = np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
    much = np.r_[0, np.cumsum(np.gradient(a) / (2 * math.pi) + 0.35 * long / long.sum())]
    return np.interp((np.arange(n) + 0.5) / n * much[-1], much, t)


def rim(x0: float, y0: float, x1: float, y1: float, cx: float, cy: float, z: float, n: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A rectangle's edge as rays from a middle meet it, its corners among them; and the rays' angles, for the rings inside it."""
    corner = [math.atan2(b - cy, a - cx) % (2 * math.pi) for a in (x0, x1) for b in (y0, y1)]
    even = [q for q in (np.arange(n) / n * 2 * math.pi if isinstance(n, int) else n) if min(abs((q - c + math.pi) % (2 * math.pi) - math.pi) for c in corner) > 0.45 * math.pi / (n if isinstance(n, int) else 2 * len(n))]
    t = np.array(sorted([*even, *corner]))
    c, s = np.cos(t), np.sin(t)
    k = np.minimum(np.where(c > 0, x1 - cx, cx - x0) / np.maximum(np.abs(c), 1e-9), np.where(s > 0, y1 - cy, cy - y0) / np.maximum(np.abs(s), 1e-9))
    return np.c_[cx + c * k, cy + s * k, np.full(len(t), z)], t


def tub(a: Asset) -> None:
    """Across the far end, four feet nine, its taps at the kitchen's wall; over it a rod for a curtain."""
    p = a.near
    x0, y0, x1, y1, z = -1.898, 6.40, -0.452, 7.118, 0.40
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.01
    edge, t = rim(x0, y0 + 0.008, x1, y1, cx, cy, z, turns(0.65, 0.28, 5, 88))
    inner = [oval(cx + s, cy, rx, ry, h, e, t) for s, rx, ry, h, e in ((0, 0.665, 0.297, z, 5.5), (0, 0.653, 0.285, z - 0.004, 5.2), (0, 0.643, 0.275, z - 0.016, 5), (0.002, 0.632, 0.265, z - 0.05, 4.6), (-0.012, 0.605, 0.246, 0.27, 4.2), (-0.02, 0.585, 0.232, 0.13, 3.8), (-0.02, 0.57, 0.22, 0.103, 3.6), (-0.02, 0.538, 0.198, 0.0845, 3.4), (-0.02, 0.48, 0.17, 0.0795, 3.1), (-0.02, 0.3, 0.1, 0.078, 2.6))]
    n = len(t)
    p.add(np.vstack([edge, inner[0]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "enamel", POWDER)
    rings(p, inner, "enamel", POWDER, close=True)
    way = [(y0 + 0.008, z), (y0 - 0.004, z - 0.003), (y0 - 0.011, z - 0.012), (y0 - 0.012, z - 0.026), (y0 - 0.008, z - 0.04), (y0, z - 0.05), (y0, 0.02), (y0 + 0.01, 0.0)]
    m = len(way)
    p.add(np.array([(x, y, q) for x in (x0, x1) for y, q in way]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "enamel", POWDER, smooth=True)
    with on(p, "E", -0.45, (y0 + y1) / 2 + 0.01):  # spout, two handles, the pipe up to the shower
        with at(p, (0, 0, 0.60), pitch=90):
            p.lathe([(0.03, 0), (0.026, 0.006), (0.021, 0.01)], "chrome", 16)
        p.tube([(0, -0.004, 0.60), (0, -0.09, 0.60), (0, -0.125, 0.592), (0, -0.135, 0.57)], [0.021, 0.021, 0.019, 0.016], "chrome", 14)
        for x in (-0.1, 0.1):
            with at(p, (x, 0, 0.80), pitch=90):
                p.lathe([(0.033, 0), (0.028, 0.01), (0.013, 0.014), (0.012, 0.034), (0.025, 0.04), (0.027, 0.056), (0.02, 0.063), (0.0005, 0.064)], "chrome", 14)
        with at(p, (0, 0, 1.93), pitch=90):
            p.lathe([(0.024, 0), (0.02, 0.005), (0.009, 0.007)], "chrome", 14)
        p.tube([(0, 0, 1.93), (0, -0.06, 1.935), (0, -0.115, 1.90)], 0.0085, "chrome", 10)
        with at(p, (0, -0.108, 1.905), pitch=-38):
            p.lathe([(0.036, -0.062), (0.037, -0.052), (0.02, -0.022), (0.011, 0.0)], "chrome", 16)
            p.poly([(0.036 * math.cos(q), 0.036 * math.sin(q), -0.062) for q in np.arange(16) * -math.pi / 8], "metal", dim(STEEL, 0.6))
    p.tube([(x0, y0 + 0.02, 1.96), (x1, y0 + 0.02, 1.96)], 0.0125, "chrome", 12, caps=False)
    for x, turn in ((x0, 90), (x1, -90)):
        with at(p, (x, y0 + 0.02, 1.96), turn), at(p, pitch=90):
            p.lathe([(0.03, 0), (0.027, 0.006), (0.016, 0.01)], "chrome", 14)
    a.solid_box(x0, y0 - 0.01, x1, y1, 0.42)


def basin(a: Asset) -> None:
    """A white cupboard, a top with the bowl pressed into it, a tap; over it a cabinet with a mirror and three globes, dark. Against a wall at y 0."""
    p, w, d, h = a.near, 0.245, 0.43, 0.80
    white = srgb("#d9d5c8", "trim")
    p.box((-w + 0.012, -d + 0.03, 0.08), (w - 0.012, -0.002, h - 0.03), "trim", white, skip="kbt")
    p.box((-w + 0.012, -d + 0.08, 0), (w - 0.012, -0.002, 0.081), "rubber", (0.8, 0.8, 0.8, 0.2), skip="kbt")
    p.poly([(-w + 0.012, -d + 0.03, 0.08), (-w + 0.012, -d + 0.08, 0.08), (w - 0.012, -d + 0.08, 0.08), (w - 0.012, -d + 0.03, 0.08)], "trim", dim(white, 0.6))
    for s in (-1, 1):
        x0, x1 = sorted((0, s * (w - 0.014)))
        front(p, x0, 0.09, x1, h - 0.05, -d + 0.03, -s, white)
    cx, cy = 0.0, -d / 2 - 0.02
    edge, t = rim(-w, -d + 0.01, w, 0, cx, cy, h, 56)
    n = len(t)
    bowl = [oval(cx, cy, rx, ry, z, e, t) for rx, ry, z, e in ((0.193, 0.142, h, 2.4), (0.186, 0.135, h - 0.004, 2.4), (0.178, 0.128, h - 0.02, 2.4), (0.15, 0.105, h - 0.085, 2.3), (0.1, 0.07, h - 0.12, 2.1), (0.024, 0.022, h - 0.13, 2.0))]
    p.add(np.vstack([edge, bowl[0]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "enamel", POWDER)
    rings(p, bowl, "enamel", POWDER, close=True)
    way = [(-d + 0.01, h), (-d + 0.002, h - 0.004), (-d, h - 0.012), (-d, h - 0.03), (-d + 0.03, h - 0.03)]
    p.add(np.array([(x, y, z) for x in (-w, w) for y, z in way]), [(i, i + 1, 6 + i, 5 + i) for i in range(4)], "enamel", POWDER, smooth=True)
    for x, s in ((-w, -1), (w, 1)):
        p.poly([(x, 0, h), *((x, y, z) for y, z in way[:4]), (x, 0, h - 0.03)][::s], "enamel", POWDER)
    soft(p, (-w, -0.016, h), (w, 0, h + 0.07), 0.005, "enamel", POWDER, "kb")
    disc(p, (cx, cy, h - 0.1292), 0.02, "chrome", PLAIN, 14)
    y = -0.045
    soft(p, (-0.075, y - 0.02, h), (0.075, y + 0.02, h + 0.013), 0.005, "chrome", PLAIN, "b")
    p.tube(bend([(0, y, h + 0.012), (0, y - 0.004, h + 0.05), (0, y - 0.04, h + 0.07), (0, y - 0.095, h + 0.055)], 3), [0.013, 0.013, 0.0125, 0.012, 0.0118, 0.0115, 0.011, 0.0105, 0.01, 0.0098], "chrome", 12)
    for x in (-0.055, 0.055):
        p.lathe([(0.013, 0.012), (0.012, 0.022), (0.0195, 0.027), (0.0185, 0.043), (0.0005, 0.047)], "chrome", 12, (x, y, h))
    # The cabinet: a frame of steel, a mirror that is a door
    x0, z0, x1, z1, out = -0.205, 1.30, 0.205, 1.80, 0.105
    soft(p, (x0, -out + 0.008, z0), (x1, 0, z1), 0.004, "enamel", srgb("#d6d4cc", "enamel"), "kf")
    soft(p, (x0 - 0.003, -out, z0 - 0.003), (x1 + 0.003, -out + 0.012, z1 + 0.003), 0.003, "chrome", STEEL_C)
    quad(p, x0 + 0.012, z0 + 0.012, x1 - 0.012, z1 - 0.012, "chrome", (0.62, 0.63, 0.64, 0), -out - 0.0006)
    soft(p, (-0.2, -0.05, 1.845), (0.2, 0, 1.93), 0.006, "chrome", STEEL_C, "k")
    for x in (-0.13, 0, 0.13):
        with at(p, (x, -0.05, 1.8875), pitch=90):
            p.lathe([(0.021, 0), (0.02, 0.012)], "chrome", 12)
            p.lathe([(0.017, 0.01), (0.036, 0.03), (0.042, 0.052), (0.036, 0.074), (0.018, 0.09), (0.0005, 0.094)], "glaze", 16, tint=MILK)
    a.solid_box(-w, -d, w, 0)


def closet_(p: Mesh) -> None:
    """The water closet, its tank at the wall on y 0; the lid is down."""
    t, box = np.arange(60) / 60 * 2 * math.pi, turns(0.21, 0.09, 7, 60)
    rings(p, [oval(0, -0.1, rx, ry, z, 7, box) for rx, ry, z in ((0.165, 0.064, 0.365), (0.187, 0.078, 0.375), (0.198, 0.084, 0.42), (0.205, 0.0885, 0.69))], "enamel", POWDER)
    rings(p, [oval(0, -0.1, rx, ry, z, 7, box) for rx, ry, z in ((0.208, 0.092, 0.691), (0.217, 0.0985, 0.697), (0.219, 0.0995, 0.717), (0.211, 0.0935, 0.728), (0.18, 0.066, 0.731))], "enamel", POWDER, close=True)
    with at(p, (-0.145, -0.1865, 0.635), pitch=90):
        p.lathe([(0.014, 0), (0.013, 0.007), (0.007, 0.01), (0.0065, 0.02)], "chrome", 12)
    p.tube([(-0.146, -0.206, 0.635), (-0.12, -0.21, 0.633), (-0.085, -0.212, 0.625)], [0.0065, 0.0055, 0.0085], "chrome", 10)
    prof = ((0.118, 0.225, 0.0, -0.27, 3.2), (0.116, 0.222, 0.018, -0.27, 3.2), (0.102, 0.205, 0.04, -0.272, 3), (0.092, 0.19, 0.11, -0.28, 2.8), (0.102, 0.2, 0.19, -0.305, 2.6), (0.138, 0.225, 0.27, -0.355, 2.4), (0.172, 0.242, 0.335, -0.39, 2.2), (0.181, 0.246, 0.372, -0.396, 2.15), (0.179, 0.244, 0.386, -0.396, 2.15))
    rings(p, [oval(0, cy, rx, ry, z, e, t) for rx, ry, z, cy, e in prof], "enamel", POWDER)
    soft(p, (-0.12, -0.24, 0.26), (0.12, -0.03, 0.372), 0.02, "enamel", POWDER, "tbk")
    for s in (-1, 1):
        p.lathe([(0.016, 0), (0.014, 0.012), (0.0004, 0.017)], "glaze", 10, (s * 0.108, -0.215, 0.03), POWDER)
        p.tube([(s * 0.075 - 0.018, -0.178, 0.402), (s * 0.075 + 0.018, -0.178, 0.402)], 0.0095, "plastic", 8, srgb("#a4bccb", "plastic"))
    seat = srgb("#a4bccb", "plastic")
    rings(p, [oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.239, 0.386), (0.186, 0.246, 0.391), (0.186, 0.246, 0.402), (0.18, 0.241, 0.405))], "plastic", seat)
    rings(p, [oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.238, 0.407), (0.185, 0.245, 0.411), (0.185, 0.245, 0.419), (0.172, 0.23, 0.427), (0.1, 0.14, 0.431))], "plastic", seat, close=True)
    p.tube([(-0.18, -0.008, 0.17), (-0.18, -0.05, 0.17)], [0.011, 0.009], "chrome", 10)
    with at(p, (-0.18, -0.05, 0.17), pitch=90):
        p.lathe([(0.006, 0), (0.017, 0.006), (0.017, 0.014), (0.004, 0.018)], "chrome", 12)
    p.tube([(-0.18, -0.042, 0.178), (-0.183, -0.05, 0.25), (-0.16, -0.075, 0.31), (-0.145, -0.09, 0.372)], 0.0045, "chrome", 6, caps=False)


def bare(a: Asset) -> None:
    """For looking at the empty house: a lamp where his chair will stand, one where her piano will."""
    a.lamp("table", (4.0, 0.8, 1.25), 0.34, size=0.05, room="living")
    a.lamp("table", (-3.9, 2.7, 1.3), 0.22, size=0.05, room="music")
