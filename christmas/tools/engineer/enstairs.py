"""The stairs, and why nobody goes up: a crossing arm, let down across the first step, and beside it a dwarf signal at red. He built both so that nobody has to whisper it: she is asleep up there until four.
The flight is a true one (thirteen risers, UP over the floor), so that it can be opened one day: the arm up, `SHUT` off the list of solids."""

from __future__ import annotations

import math

import numpy as np
from enline import GREEN, IRON, STEEL
from enplan import CEIL, UP
from enwalls import CREAM, OAK, STATION, TRIM, WHITE, leaf
from kit import Asset, Mesh, Tint, srgb
from shell import lay
from things import at, dim, quad

SIDE, WALL = -1.05, -0.15
"""The well's left face; the near face of the wall at its right, which begins at FLANK."""
FLANK = 4.32
STEP, TREAD, FOOT = 13, 0.238, 3.04
RISE = UP / STEP
HEAD = FOOT + (STEP - 1) * TREAD
TOP = UP + 2.3
NOSE = 0.026
VARNISH: Tint = (0.27, 0.26, 0.27, 0.06)


def slope(y: float) -> float:
    """Height of the line that touches all the nosings."""
    return RISE + (y - FOOT + NOSE) * RISE / TREAD


def stairs(a: Asset) -> None:
    p = a.near
    flight(p)
    rail(p)
    well(p)
    arm(a)


def flight(p: Mesh) -> None:
    out = -0.055
    """How far the open treads reach over the string toward the passage."""
    runner = srgb("#4d5a45", "carpet")
    p.poly([(SIDE, 2.99, -0.0004), (-0.05, 2.99, -0.0004), (-0.05, FOOT + 0.02, -0.0004), (SIDE, FOOT + 0.02, -0.0004)], "oak", OAK)
    p.poly([(-0.10, FOOT, -0.0004), (-0.049, FOOT, -0.0004), (-0.049, FLANK + 0.01, -0.0004), (-0.10, FLANK + 0.01, -0.0004)], "oak", OAK)  # and between the string and the passage
    for k in range(STEP):
        y, z = FOOT + k * TREAD, k * RISE
        x1 = WALL if y >= FLANK - 0.02 else out
        quad(p, SIDE, z, x1 - (0 if x1 == WALL else 0.024), z + RISE - 0.026, "trim", TRIM, y)
        if k == STEP - 1:
            p.box((SIDE, y - NOSE, UP - 0.026), (WALL, y + 0.9, UP), "oak", VARNISH, skip="klr")
            break
        p.box((SIDE, y - NOSE, z + RISE - 0.026), (x1, y + TREAD, z + RISE), "oak", VARNISH, skip="kl" + ("r" if x1 == WALL else ""))
        # A pad on every step, nailed: he puts new ones down in pairs, the lowest two are of another roll
        t = srgb("#6b5a44", "carpet") if k < 2 else dim(runner, 1.0 + 0.06 * math.sin(k * 2.3))
        w0, w1 = SIDE + 0.14, x1 - 0.15
        for q in ([(w0, y - NOSE - 0.006, z + RISE - 0.03), (w1, y - NOSE - 0.006, z + RISE - 0.03), (w1, y - NOSE - 0.006, z + RISE + 0.002), (w0, y - NOSE - 0.006, z + RISE + 0.002)],
                  [(w0, y - NOSE - 0.006, z + RISE + 0.002), (w1, y - NOSE - 0.006, z + RISE + 0.002), (w1, y - NOSE + 0.002, z + RISE + 0.007), (w0, y - NOSE + 0.002, z + RISE + 0.007)],
                  [(w0, y - NOSE + 0.002, z + RISE + 0.007), (w1, y - NOSE + 0.002, z + RISE + 0.007), (w1, y + TREAD - 0.03, z + RISE + 0.007), (w0, y + TREAD - 0.03, z + RISE + 0.007)]):
            p.poly(q, "carpet", t)
        p.poly([(w1, y - NOSE, z + RISE), (w1, y + TREAD - 0.03, z + RISE), (w1, y + TREAD - 0.03, z + RISE + 0.007), (w1, y - NOSE, z + RISE + 0.007)], "carpet", dim(t, 0.7))
    # The string beside the passage, boarded down to the floor in the hall's green
    x = out - 0.024
    for k in range(STEP):
        y0, y1, z = FOOT + k * TREAD, min(FOOT + (k + 1) * TREAD, FLANK), (k + 1) * RISE - 0.026
        if y0 < FLANK:
            p.poly([(x, y0, 0), (x, y1, 0), (x, y1, z), (x, y0, z)], "paint", STATION)
            p.box((x, y0, z - 0.028), (x + 0.007, y1, z), "paint", STATION, skip="lfk")
    n = round((FLANK - FOOT) / 0.09)
    for i in range(1, n):
        y = FOOT + (FLANK - FOOT) * i / n
        p.poly([(x + 0.0012, y - 0.0024, 0.147), (x + 0.0012, y + 0.0024, 0.147), (x + 0.0012, y + 0.0024, slope(y) - RISE - 0.03), (x + 0.0012, y - 0.0024, slope(y) - RISE - 0.03)] if slope(y) - RISE > 0.21 else [(x, y, 0), (x, y, 0.001), (x, y + 0.001, 0.001)], "paint", dim(STATION, 0.42))
    p.box((x, FOOT, 0), (x + 0.018, FLANK, 0.14), "paint", STATION, skip="blk")


def rail(p: Mesh) -> None:
    """Square balusters, two to a tread, a newel with a flat cap, a hand rail that ends in the wall; on the other side iron pipe on brackets."""
    x = -0.105
    for k in range(STEP):
        for d in (0.05, 0.168):
            y = FOOT + k * TREAD + d
            if y < FLANK - 0.05 and not (k == 0 and d < 0.1):
                z = (k + 1) * RISE
                p.box((x - 0.014, y - 0.014, z), (x + 0.014, y + 0.014, slope(y) + 0.75), "trim", TRIM, skip="bt")
    y0, y1 = FOOT + 0.03, FLANK
    t = np.arange(16) / 16 * 2 * math.pi
    prof = [(0.030 * math.copysign(abs(math.cos(q)) ** 0.8, math.cos(q)), 0.023 + 0.023 * math.copysign(abs(math.sin(q)) ** 0.8, math.sin(q))) for q in t]
    v = np.array([(x + u, y, slope(y) + 0.75 + w) for y in (y0, y1) for u, w in prof])
    p.add(v, [(16 + i, 16 + (i + 1) % 16, (i + 1) % 16, i) for i in range(16)], "oak", VARNISH, smooth=True)
    s, top = 0.05, slope(FOOT) + 0.90
    p.bevel_box((x - s, FOOT - 0.075, 0), (x + s, FOOT - 0.075 + 2 * s, top), 0.006, "oak", VARNISH)
    p.bevel_box((x - s - 0.014, FOOT - 0.089, top), (x + s + 0.014, FOOT - 0.061 + 2 * s, top + 0.026), 0.008, "oak", VARNISH)
    p.box((x - s - 0.008, FOOT - 0.083, 0), (x + s + 0.008, FOOT - 0.067 + 2 * s, 0.14), "oak", VARNISH, skip="b")
    q = [(SIDE + 0.062, y, slope(y) + 0.82) for y in (FOOT + 0.12, HEAD - 0.1)]
    p.tube([(SIDE + 0.002, q[0][1] - 0.03, q[0][2] - 0.025), (SIDE + 0.05, q[0][1] - 0.028, q[0][2] - 0.024), *q, (SIDE + 0.05, q[1][1] + 0.028, q[1][2] + 0.024), (SIDE + 0.002, q[1][1] + 0.03, q[1][2] + 0.025)], 0.0165, "paint", 12, GREEN, caps=False)
    for y in (FOOT + 0.5, FOOT + 1.5, HEAD - 0.5):
        z = slope(y) + 0.80
        p.tube([(SIDE, y, z - 0.07), (SIDE + 0.05, y, z - 0.055), (SIDE + 0.062, y, z)], 0.006, "paint", 7, GREEN, caps=False)


def well(p: Mesh) -> None:
    """What the flight goes up through: the hall's cream, the edge of the floor above, a landing with one door, and under it a line of light."""
    skin = [(-1e9, -1e9, 1e9, 1e9, "plaster", CREAM)]
    end = HEAD + 0.88
    low = lambda y: max(0.0, slope(y) - 0.34)
    # Left wall from the floor to the ceiling upstairs; its dado climbs with the steps
    p.poly([(SIDE, 3.0, 0), (SIDE, HEAD, low(HEAD)), (SIDE, end, UP), (SIDE, end, TOP), (SIDE, 3.0, TOP)][::1], "plaster", CREAM)
    p.poly([(SIDE + 0.0015, 3.0, 0), (SIDE + 0.0015, HEAD, UP - 0.3), (SIDE + 0.0015, HEAD, UP + 0.92), (SIDE + 0.0015, FOOT, slope(FOOT) + 0.70), (SIDE + 0.0015, 3.0, slope(FOOT) + 0.70)], "paint", STATION)
    p.poly([(SIDE + 0.0015, HEAD, UP), (SIDE + 0.0015, end, UP), (SIDE + 0.0015, end, UP + 0.92), (SIDE + 0.0015, HEAD, UP + 0.92)], "paint", STATION)
    v = [(SIDE + d, y, z + e) for y, z in ((3.0, slope(FOOT) + 0.70), (FOOT, slope(FOOT) + 0.70), (HEAD, UP + 0.92), (end, UP + 0.92)) for d, e in ((0.0015, 0.0), (0.016, 0.008), (0.026, 0.026), (0.022, 0.036), (0.0, 0.038))]
    p.add(np.array(v), [(5 * j + i, 5 * j + 5 + i, 5 * j + 6 + i, 5 * j + i + 1) for j in range(3) for i in range(4)], "paint", STATION)
    # Right: the wall that begins at FLANK; over the open part the floor above has its edge there
    p.poly([(WALL, HEAD, low(HEAD)), (WALL, FLANK, low(FLANK)), (WALL, FLANK, TOP), (WALL, end, TOP), (WALL, end, UP)], "plaster", CREAM)
    p.poly([(WALL, FLANK, CEIL), (WALL, 3.0, CEIL), (WALL, 3.0, TOP), (WALL, FLANK, TOP)], "plaster", CREAM)
    p.poly([(WALL, FLANK, 0), (-0.05, FLANK, 0), (-0.05, FLANK, CEIL), (WALL, FLANK, CEIL)], "trim", TRIM)
    p.poly([(WALL, 3.0, CEIL), (-0.05, 3.0, CEIL), (-0.05, FLANK, CEIL), (WALL, FLANK, CEIL)][::-1], "plaster", WHITE)
    p.poly([(-0.05, FLANK, CEIL - 0.0), (-0.05, 3.0, CEIL - 0.0), (-0.05, 3.0, CEIL + 0.1), (-0.05, FLANK, CEIL + 0.1)], "plaster", CREAM)
    # In front, over the hall's ceiling
    p.poly([(WALL, 3.0, CEIL), (SIDE, 3.0, CEIL), (SIDE, 3.0, TOP), (WALL, 3.0, TOP)], "plaster", CREAM)
    p.poly([(SIDE, 3.0, TOP), (SIDE, end, TOP), (WALL, end, TOP), (WALL, 3.0, TOP)], "plaster", WHITE)
    edge = ((0.0, CEIL - 0.012), (0.014, CEIL - 0.012), (0.018, CEIL), (0.012, CEIL + 0.02), (0.0, CEIL + 0.024))
    v = np.array([(x, 3.0 + d, z) for x in (SIDE, WALL) for d, z in edge])
    p.add(v, [(i, 5 + i, 6 + i, i + 1)[::-1] for i in range(4)], "trim", TRIM)
    # The landing: her door, shut, and a thread of light under it
    with at(p, (0, end, UP)):
        x0, x1 = SIDE + 0.09, WALL - 0.09
        lay(p, 0, [(SIDE, TOP - UP), (WALL, TOP - UP)], [(x0, 0, x1, 2.0)], skin)
        for u0, u1, c0, c1 in ((x0 - 0.06, x0, 0, 2.06), (x1, x1 + 0.06, 0, 2.06), (x0, x1, 2.0, 2.06)):
            p.box((u0, -0.016, c0), (u1, 0.05, c1), "trim", TRIM, skip="kb")
        with at(p, (x0 + 0.004, 0.032, 0)):
            leaf(p, x1 - x0 - 0.008, 1.992, sides=(-1,))
        quad(p, x0 + 0.01, 0.0015, x1 - 0.01, 0.0105, "lit", (1.0, 0.5, 0.16, 0.05), 0.012)


def arm(a: Asset) -> None:
    """At the foot: a stand of cast iron with a counterweight, a striped arm across the first step, its tip in a forked rest at the wall; a dwarf signal, red."""
    p = a.near
    y, z, x0, x1 = FOOT - 0.20, 0.93, 0.02, SIDE
    red, white = srgb("#9c2420", "paint"), (0.52, 0.51, 0.47, 0.04)
    with at(p, (x0, y, 0)):
        p.bevel_box((-0.075, -0.075, 0), (0.075, 0.075, 0.018), 0.004, "metal", IRON)
        for u in (-0.055, 0.055):
            for v in (-0.055, 0.055):
                p.lathe([(0.009, 0.018), (0.009, 0.025), (0.0004, 0.0255)], "metal", 6, (u, v, 0), STEEL)
        p.lathe([(0.05, 0.018), (0.046, 0.03), (0.03, 0.055), (0.024, 0.09), (0.0225, 0.80), (0.029, 0.815), (0.029, 0.835), (0.022, 0.845)], "paint", 18, tint=GREEN)
        p.bevel_box((-0.024, -0.03, 0.835), (0.024, 0.03, z + 0.05), 0.006, "paint", GREEN)
        with at(p, (0, -0.03, z), pitch=90):
            p.lathe([(0.019, 0), (0.019, 0.007), (0.013, 0.011), (0.0004, 0.012)], "metal", 16, tint=STEEL)
        # The lever it is let down with, and the weight behind
        p.tube([(0.02, 0, z), (0.16, 0, z)], 0.011, "metal", 10, IRON)
        with at(p, (0.155, 0, z), 0, roll=90):
            p.lathe([(0.0004, -0.028), (0.044, -0.028), (0.05, -0.022), (0.05, 0.022), (0.044, 0.028), (0.0004, 0.028)], "metal", 22, tint=IRON)
    n, long = 9, x0 - x1 - 0.045
    for i in range(n):  # painted by hand with tape: red, white, red
        u0, u1 = x0 - 0.024 - long * i / n, x0 - 0.024 - long * (i + 1) / n
        w0, w1 = (0.036 - 0.012 * k / n for k in (i, i + 1))
        v = np.array([(u, y + s * 0.009, z + w) for u, h in ((u0, w0), (u1, w1)) for s, w in ((-1, -h), (1, -h), (1, h), (-1, h))])
        p.add(v, [(0, 3, 7, 4), (3, 2, 6, 7), (2, 1, 5, 6), (1, 0, 4, 5), *(((4, 7, 6, 5),) if i == n - 1 else ())], "paint", red if i % 2 == 0 else white)
    for i, u in enumerate((0.30, 0.58, 0.86)):  # three lenses on it, dead: they only burn while it moves
        with at(p, (x0 - u, y - 0.009, z + 0.052), pitch=90):
            p.lathe([(0.021, -0.012), (0.021, 0.004), (0.0185, 0.004)], "metal", 16, tint=IRON)
            p.lathe([(0.0185, 0.003), (0.012, 0.008), (0.0004, 0.010)], "glass_dark", 14, tint=(1.0, 0.12, 0.08, 0))
        _ = i
    with at(p, (SIDE, y, z - 0.028)):  # the fork at the wall
        p.box((0, -0.03, -0.03), (0.006, 0.03, 0.07), "metal", IRON, skip="l")
        for s in (-1, 1):
            p.box((0.006, s * 0.017 - 0.0035, -0.012), (0.05, s * 0.017 + 0.0035, 0.05), "metal", IRON, skip="l")
        p.box((0.006, -0.017, -0.012), (0.05, 0.017, -0.004), "metal", IRON, skip="l")
    a.solid_box(SIDE, y - 0.03, x0 + 0.05, y + 0.03)
    dwarf(a, 0.30, FOOT - 0.36)


def dwarf(a: Asset, x: float, y: float, clear: bool = False, room: str = "hall", yaw: float = 0) -> None:
    """clear: at green, as the one in the garden (tools/backs/by_engineer.py). The small sister of the one in the lawn: the same black target and hoods, on a foot of cast iron a hand high; the upper lens dark, the lower one red. It looks at the front door."""
    p = a.near
    black, silver = srgb("#131315", "metal"), srgb("#8e9294", "metal")
    with at(p, (x, y, 0), yaw):
        p.bevel_box((-0.10, -0.08, 0), (0.10, 0.10, 0.022), 0.005, "metal", silver)
        p.bevel_box((-0.055, -0.04, 0.022), (0.055, 0.06, 0.10), 0.012, "metal", silver)
        for u in (-0.083, 0.083):
            for v in (-0.062, 0.082):
                p.lathe([(0.009, 0.022), (0.009, 0.03), (0.0004, 0.031)], "metal", 6, (u, v, 0), srgb("#6a4a30", "metal"))
        t = np.linspace(0, 2 * math.pi, 41)[:-1]
        o = np.stack([0.118 * np.cos(t), 0.245 + 0.118 * np.sin(t) + np.where(np.sin(t) > 0, 0.055, -0.055)], -1)
        k = len(o)
        for v, s in ((-0.062, 1), (-0.05, -1)):
            p.poly([(u, v, w) for u, w in o][::s], "metal", black)
        p.add(np.array([(u, v, w) for v in (-0.062, -0.05) for u, w in o]), [(i, k + i, k + (i + 1) % k, (i + 1) % k)[::-1] for i in range(k)], "metal", silver)
        p.bevel_box((-0.052, -0.05, 0.10), (0.052, 0.075, 0.40), 0.01, "metal", black)
        r = 0.041
        for z, on in ((0.312, clear), (0.182, not clear)):
            with at(p, (0, -0.062, z), pitch=90):
                p.lathe([(r * 1.16, 0.0), (r * 1.16, 0.006), (r, 0.007)], "metal", 24, tint=black)
                if on:
                    p.lathe([(r, 0.004), (r * 0.8, 0.010), (r * 0.45, 0.015), (0.0004, 0.017)], "lit", 24, tint=np.repeat([(0.02, 0.75, 0.16, 0.10), (0.04, 0.9, 0.24, 0.2), (0.10, 1.0, 0.34, 0.42), (0.2, 1.0, 0.45, 0.6)] if clear else [(0.75, 0.02, 0.008, 0.10), (0.9, 0.03, 0.01, 0.2), (1.0, 0.06, 0.02, 0.42), (1.0, 0.10, 0.03, 0.6)], 25, 0))  # type: ignore[arg-type]
                    for q in (0.84, 0.6, 0.38):  # the rings of its lens
                        p.lathe([(r * q + 0.0012, 0.004), (r * q, 0.0165 - 0.008 * q), (r * q - 0.0014, 0.010)], "glass_dark", 24, tint=srgb("#062a14" if clear else "#3a0806", "glass_dark"))
                else:
                    p.lathe([(r, 0.004), (r * 0.6, 0.011), (0.0004, 0.015)], "glass_dark", 24, tint=(0.5, 0.05, 0.03, 0) if clear else (0.12, 0.7, 0.3, 0))
                a0 = np.linspace(-0.5, math.pi + 0.5, 17)
                hood = np.array([(1.12 * r * math.cos(u) * (1 - 0.06 * f), 1.12 * r * math.sin(u) * (1 - 0.06 * f), 0.006 + 0.078 * (0.55 + 0.45 * float(np.clip(math.sin(u) + 0.5, 0, 1))) * f) for f in (0.0, 1.0) for u in a0])
                f = [(i, i + 1, 18 + i, 17 + i) for i in range(16)]
                p.add(hood, f, "metal", black, smooth=True)
                p.add(hood * (0.96, 0.96, 1), [q[::-1] for q in f], "metal", dim(black, 1.6), smooth=True)
        # Its flex, down behind it and along the skirting to a socket: `enhall.py` lays it
        a.lamp("figure", (0, -0.11, 0.312 if clear else 0.182), 0.030, (0.10, 1.0, 0.32) if clear else (1.0, 0.07, 0.02), 0.03, room=room)
    a.solid_circle((x, y), 0.10, 0.44)


__all__ = ["FLANK", "FOOT", "HEAD", "OAK", "arm", "dwarf", "slope", "stairs"]
