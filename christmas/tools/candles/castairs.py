"""The stairs along the hall's left wall, under the forty photographs: fourteen risers, a worn runner held by brass rods, turned balusters, a newel whose ball every hand has gone round. Over the hall the well with its rail; past the hall's end
wall the flight goes on over a room that nobody can see from here."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from caplan import (
    CEIL,
    FOOT,
    HEAD,
    LEFT,
    RISE,
    SIDE,
    STEP,
    TREAD,
    UP,
    WELL,
)
from cawalls import BRASS_C, PAPER, TRIM, slope
from kit import Asset, Mesh, Tint, srgb
from things import at, dim, lean, patch, rounded

DARK: Tint = (0.225, 0.215, 0.255, 0.05)
"""On `oak`: treads and handrail, ninety years of wax."""
NOSE, POST, GRIP = 0.028, SIDE - 0.035, 0.80
"""how far a tread stands over its riser; where the balusters stand (x); how high the rail is over the nosings"""
RUN = (LEFT + 0.14, SIDE - 0.13)
"""The runner's edges."""
END = 4.0
"""Where the hall's end wall stands: the balusters stop there."""
SPINDLE = ((0.0165, 0.0), (0.0165, 0.10), (0.0115, 0.112), (0.0170, 0.122), (0.0115, 0.134), (0.0100, 0.150), (0.0140, 0.20), (0.0178, 0.27), (0.0150, 0.36), (0.0105, 0.50), (0.0092, 0.585), (0.0140, 0.600), (0.0092, 0.614), (0.0125, 0.632), (0.0125, 0.80))


def spindle(p: Mesh, x: float, y: float, z: float, tall: float, sides: int = 10) -> None:
    """One baluster: square at its foot, a vase drawn out long, a ring near its head."""
    prof = [(r, h if h < 0.13 else 0.13 + (h - 0.13) * (tall - 0.13) / 0.67) for r, h in SPINDLE]
    p.box((x - 0.0165, y - 0.0165, z), (x + 0.0165, y + 0.0165, z + 0.095), "trim", TRIM, skip="bt")
    p.lathe(lean([(r, h) for r, h in prof if h >= 0.1], 0.0009), "trim", sides, (x, y, z), TRIM)


def newel(p: Mesh, x: float, y: float, z: float, tall: float, ball: bool = True) -> None:
    """A post: square, turned between, a cap, and on the lowest one a ball."""
    s = 0.047
    p.box((x - s - 0.010, y - s - 0.010, z), (x + s + 0.010, y + s + 0.010, z + 0.17), "oak", DARK, skip="b")
    p.bevel_box((x - s, y - s, z + 0.16), (x + s, y + s, z + 0.40), 0.004, "oak", DARK)
    mid = [(0.036, 0.395), (0.045, 0.415), (0.034, 0.435), (0.030, 0.46), (0.040, 0.53), (0.044, 0.60), (0.036, 0.72), (0.031, tall - 0.30), (0.042, tall - 0.28), (0.033, tall - 0.262), (0.033, tall - 0.24)]
    p.lathe(lean(rounded(mid, 3), 0.0007), "oak", 20, (x, y, z), DARK)
    p.bevel_box((x - s, y - s, z + tall - 0.25), (x + s, y + s, z + tall), 0.004, "oak", DARK)
    p.bevel_box((x - s - 0.012, y - s - 0.012, z + tall), (x + s + 0.012, y + s + 0.012, z + tall + 0.020), 0.007, "oak", DARK)
    if ball:
        q = [(0.026, 0.018), (0.020, 0.030), (0.034, 0.040), (0.046, 0.062), (0.049, 0.084), (0.043, 0.108), (0.028, 0.126), (0.010, 0.1335), (0.0004, 0.134)]
        p.lathe(lean(rounded(q, 3), 0.0006), "oak", 22, (x, y, z + tall), (DARK[0] * 1.15, DARK[1] * 1.15, DARK[2] * 1.15, 0.2))


RAIL_ACROSS = ((-0.030, 0.0), (-0.031, 0.012), (-0.024, 0.020), (-0.027, 0.030), (-0.027, 0.040), (-0.020, 0.051), (-0.008, 0.057), (0.008, 0.057), (0.020, 0.051), (0.027, 0.040), (0.027, 0.030), (0.024, 0.020), (0.031, 0.012), (0.030, 0.0))
"""A hand rail cut across: a groove for the fingers on each side."""


def handrail(p: Mesh, a: tuple[float, float, float], b: tuple[float, float, float]) -> None:
    """From a to b (its underside's middle), sawn off upright at both ends."""
    q, r = np.array(a), np.array(b)
    way = r - q
    side = np.array([way[1], -way[0], 0.0])
    side /= np.linalg.norm(side)
    n = len(RAIL_ACROSS)
    v = np.array([e + side * u + np.array([0, 0, w]) for e in (q, r) for u, w in RAIL_ACROSS])
    p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)] + [(n - 1, 0, n, 2 * n - 1)], "oak", (*DARK[:3], 0.12), smooth=True)
    p.poly(v[:n][::-1], "oak", DARK)
    p.poly(v[n:], "oak", DARK)


def stairs(a: Asset) -> None:
    p = a.near
    flight(p)
    side(p)
    rails(p)
    well(p)
    for k in range(STEP - 1):
        a.floor([(LEFT, FOOT + k * TREAD), (SIDE, FOOT + k * TREAD), (SIDE, FOOT + (k + 1) * TREAD), (LEFT, FOOT + (k + 1) * TREAD)], (k + 1) * RISE, "carpet")
    a.solid_box(SIDE - 0.07, FOOT - 0.09, SIDE, 4.0)  # the rail, and under it the side of the flight


def stairs_up(a: Asset) -> None:
    """In the frame of the upper floor: the rail round the well."""
    p = a.near
    x, y0, y1 = SIDE + 0.045, WELL - 0.045, HEAD - 0.04
    newel(p, x, y0, 0, 0.93)
    newel(p, x, y1, 0, 0.93)
    handrail(p, (x, y0 + 0.047, 0.845), (x, y1 - 0.047, 0.845))
    handrail(p, (LEFT, y0, 0.845), (x - 0.047, y0, 0.845))
    n = round((y1 - y0) / 0.135)
    for i in range(1, n):
        spindle(p, x, y0 + (y1 - y0) * i / n, 0.0, 0.845)
    n = round((x - LEFT) / 0.135)
    for i in range(1, n):
        spindle(p, LEFT + (x - LEFT) * i / n, y0, 0.0, 0.845)
    a.solid_box(SIDE, WELL - 0.09, SIDE + 0.09, HEAD - 0.0)
    a.solid_box(LEFT - 0.05, WELL - 0.09, SIDE + 0.09, WELL)


def flight(p: Mesh) -> None:
    for k in range(STEP):
        y, z = FOOT + k * TREAD, k * RISE
        right = SIDE if y >= END - 0.02 else SIDE + 0.0
        for u0, u1 in ((LEFT, RUN[0] + 0.01), (RUN[1] - 0.01, right)):
            p.poly([(u0, y, z), (u1, y, z), (u1, y, z + RISE - 0.026), (u0, y, z + RISE - 0.026)], "trim", TRIM)
        if k == STEP - 1:
            p.box((LEFT, y - NOSE, UP - 0.026), (SIDE, y + 0.06, UP + 0.001), "oak", DARK, skip="klr")
            break
        over = right if y >= END - 0.02 else right + 0.026  # an open tread stands out over the string as well
        lip = [(y - NOSE + 0.009, z + RISE - 0.026), (y - NOSE + 0.002, z + RISE - 0.022), (y - NOSE, z + RISE - 0.013), (y - NOSE + 0.002, z + RISE - 0.004), (y - NOSE + 0.009, z + RISE)]
        v = np.array([(x, *q) for x in (LEFT, over) for q in lip])
        p.add(v, [(i, 5 + i, 6 + i, i + 1) for i in range(4)], "oak", DARK, smooth=True)
        p.poly([(LEFT, y - NOSE + 0.009, z + RISE), (over, y - NOSE + 0.009, z + RISE), (over, y + TREAD, z + RISE), (LEFT, y + TREAD, z + RISE)], "oak", (DARK[0] * 1.1, DARK[1] * 1.1, DARK[2] * 1.12, 0.1))
        p.poly([(over, y - NOSE + 0.009, z + RISE - 0.026), (LEFT, y - NOSE + 0.009, z + RISE - 0.026), (LEFT, y, z + RISE - 0.026), (over, y, z + RISE - 0.026)], "oak", DARK)
        if over > right:
            p.poly([(over, y - NOSE, z + RISE - 0.026), (over, y + TREAD, z + RISE - 0.026), (over, y + TREAD, z + RISE), (over, y - NOSE, z + RISE)], "oak", DARK)
            p.poly([(right, y, z + RISE - 0.026), (right, y + TREAD, z + RISE - 0.026), (over, y + TREAD, z + RISE - 0.026), (over, y, z + RISE - 0.026)][::-1], "oak", DARK)
    runner(p)


def runner(p: Mesh) -> None:
    """One length of it over noses and into corners: wine red with a darker pattern gone pale in the middle, a band down each side, a brass rod in every corner."""
    way: list[tuple[float, float, float]] = []
    for k in range(STEP):
        y, z = FOOT + k * TREAD, k * RISE
        way += [(y - 0.007, z + (0.007 if k else 0), 0.0), (y - 0.007, z + RISE - 0.034, 0.1), (y - NOSE - 0.004, z + RISE - 0.026, 0.5), (y - NOSE - 0.0075, z + RISE - 0.012, 0.9), (y - NOSE - 0.003, z + RISE + 0.003, 1.0), (y - NOSE + 0.010, z + RISE + 0.0072, 1.0),
                (y + 0.10, z + RISE + 0.0072, 0.8), (y + 0.19, z + RISE + 0.0072, 0.25)]
    way = way[:-2]
    way.append((HEAD + 0.05, UP + 0.0072, 0.4))
    xs = np.array([RUN[0], RUN[0] + 0.045, RUN[0] + 0.062, RUN[0] + 0.18, (RUN[0] + RUN[1]) / 2, RUN[1] - 0.18, RUN[1] - 0.062, RUN[1] - 0.045, RUN[1]])
    n = len(xs)
    wine, band, gold = srgb("#5a2a2a", "carpet"), srgb("#3a2428", "carpet"), srgb("#9c8456", "carpet")
    v = np.array([(x, y, z) for y, z, _ in way for x in xs])
    faces, tints = [], []
    for j in range(len(way) - 1):
        for i in range(n - 1):
            faces.append((j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i))
            c = band if i in (0, 7) else gold if i in (1, 6) else wine
            q = []
            for jj, ii in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)):
                worn = way[jj][2] * (1.0 if ii == 4 else 0.45 if ii in (3, 5) else 0.0)
                q.append((*(c[m] * (1 + (0.55, 0.62, 0.60)[m] * worn) for m in range(3)), 0.3 * worn))
            tints.append(np.array(q))
    patch(p, v, faces, "carpet", tints, smooth=False)
    for x, turn in ((RUN[0], 1), (RUN[1], -1)):  # its edge, as thick as it is
        q = [(y, z) for y, z, _ in way]
        for (y0, z0), (y1, z1) in pairwise(q):
            d = np.array([z1 - z0, -(y1 - y0)]) / max(math.hypot(y1 - y0, z1 - z0), 1e-6) * -0.0065
            e = [(x, y0, z0), (x, y0 + d[0] * -1, z0 + d[1]), (x, y1 + d[0] * -1, z1 + d[1]), (x, y1, z1)]
            p.poly(e[::turn], "carpet", band)
    for k in range(1, STEP):
        y, z = FOOT + k * TREAD - 0.0135, k * RISE + 0.0125
        p.tube([(RUN[0] - 0.035, y, z), (RUN[1] + 0.035, y, z)], 0.0055, "chrome", 8, BRASS_C, caps=False)
        for x, s in ((RUN[0] - 0.035, -1), (RUN[1] + 0.035, 1)):
            p.tube([(x, y, z), (x + s * 0.004, y, z), (x + s * 0.009, y, z), (x + s * 0.013, y, z)], [0.0055, 0.0085, 0.0065, 0.0008], "chrome", 8, BRASS_C, caps=False)


def side(p: Mesh) -> None:
    """The flight's side toward the passage: an open string sawn to the steps, three panels under it, and low down a door for brooms."""
    x = SIDE
    for k in range(STEP):
        y0, y1, z = FOOT + k * TREAD, min(FOOT + (k + 1) * TREAD, END), (k + 1) * RISE - 0.026
        if y0 < END:
            p.poly([(x, y0, 0), (x, y1, 0), (x, y1, z), (x, y0, z)], "trim", TRIM)
            # The end of each tread carries a small sawn bracket
            q = [(y0 + 0.004, z - 0.002), (y0 + 0.004, z - 0.095), (y0 + 0.030, z - 0.088), (y0 + 0.052, z - 0.066), (y0 + 0.085, z - 0.052), (y0 + 0.120, z - 0.054), (y0 + 0.150, z - 0.040), (y0 + 0.185, z - 0.020), (y0 + 0.236, z - 0.014), (y0 + 0.240, z - 0.002)]
            if y1 - y0 > 0.2:
                p.poly([(x + 0.006, a, b) for a, b in q][::-1][::-1], "trim", dim(TRIM, 0.97))
                v = np.array([(x + d, a, b) for d in (0.0, 0.006) for a, b in q[1:-1]])
                m = len(q) - 2
                p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "trim", dim(TRIM, 0.9))
    low = -RISE * 1.55
    y0 = FOOT + TREAD * 1.35
    band = lambda lo, hi, d: p.poly([(x + d, y0, slope(y0) + lo), (x + d, END, slope(END) + lo), (x + d, END, slope(END) + hi), (x + d, y0, slope(y0) + hi)], "trim", TRIM)
    band(low, low + 0.05, 0.012)
    p.poly([(x + 0.012, y0, slope(y0) + low + 0.05), (x + 0.012, END, slope(END) + low + 0.05), (x, END, slope(END) + low + 0.062), (x, y0, slope(y0) + low + 0.062)], "trim", TRIM)
    p.poly([(x, y0, slope(y0) + low - 0.008), (x, END, slope(END) + low - 0.008), (x + 0.012, END, slope(END) + low), (x + 0.012, y0, slope(y0) + low)], "trim", TRIM)
    # Panels framed by a bead, their heads following the flight; the last one is a door
    for a, b in ((2.55, 2.93), (3.03, 3.40), (3.50, 3.94)):
        door = a > 3.4
        z0 = 0.10 if door else 0.225
        top = lambda y, most=1.62 if door else 9.0: min(slope(y) + low - 0.07, most)
        o = np.array([(a, z0), (b, z0), (b, top(b)), (a, top(a))])
        c = o.mean(0)
        rings = [o + np.sign(c - o) * g for g in (0.0, 0.006, 0.014, 0.022)] if not door else [o + np.sign(c - o) * g for g in (0.0, 0.0002, 0.0024, 0.0026)]
        ds = (0.0, 0.0085, 0.0095, 0.001) if not door else (0.0006, 0.0008, 0.0008, 0.0006)
        v = np.array([(x + d, *q) for r, d in zip(rings, ds, strict=True) for q in r])
        p.add(v, [(m * 4 + i, m * 4 + (i + 1) % 4, m * 4 + 4 + (i + 1) % 4, m * 4 + 4 + i) for m in range(3) for i in range(4)], "trim", TRIM if not door else dim(TRIM, 0.3))
        if door:
            with at(p, (x, a + 0.05, 0.82), 90), at(p, pitch=90):
                p.lathe(lean(rounded([(0.013, 0), (0.0075, 0.010), (0.0075, 0.014), (0.014, 0.022), (0.0155, 0.029), (0.011, 0.036), (0.0004, 0.038)], 2)), "glaze", 16, tint=srgb("#e8e2d2", "glaze"))
    # Skirting along it; a board up the wall over the steps on the other side
    for d0, d1, z0, z1 in ((0.018, 0.018, 0, 0.145), (0.018, 0.006, 0.145, 0.168)):
        p.poly([(x + d0, FOOT, z0), (x + d0, END, z0), (x + d1, END, z1), (x + d1, FOOT, z1)], "trim", TRIM)
    p.poly([(x, FOOT, 0), (x + 0.018, FOOT, 0), (x + 0.018, FOOT, 0.145), (x + 0.006, FOOT, 0.168), (x, FOOT, 0.168)], "trim", TRIM)
    w = LEFT
    a0, a1 = FOOT - 0.02, HEAD
    for d0, d1, lo, hi in ((0.014, 0.014, -0.25, 0.115), (0.014, 0.0, 0.115, 0.137)):
        p.poly([(w + d0, a1, slope(a1) + lo), (w + d0, a0, slope(a0) + lo), (w + d1, a0, slope(a0) + hi), (w + d1, a1, slope(a1) + hi)][::-1], "trim", TRIM)


def rails(p: Mesh) -> None:
    """Two balusters to a tread, the hand rail, the newel at the foot; past the end wall a second rail on brackets."""
    x = POST
    y0 = FOOT - 0.045
    tall = slope(FOOT) + GRIP + 0.02
    newel(p, x, y0, 0, tall)
    for k in range(STEP):
        for d in (0.05, 0.175):
            y = FOOT + k * TREAD + d
            if y < END - 0.03:
                z = (k + 1) * RISE
                spindle(p, x, y, z, slope(y) + GRIP + 0.004 - z)
    handrail(p, (x, y0 + 0.047, slope(y0 + 0.047) + GRIP), (x, END, slope(END) + GRIP))


def well(p: Mesh) -> None:
    """What the flight goes up through: the edge of the upper floor with its board, the slot past the hall's end wall."""
    paper = PAPER["hall"]
    edge = ((0.0, CEIL), (0.0, CEIL - 0.014), (0.015, CEIL - 0.014), (0.019, CEIL - 0.004), (0.012, CEIL + 0.014), (0.012, UP - 0.036), (0.028, UP - 0.030), (0.032, UP - 0.012), (0.028, UP + 0.002), (0.0, UP + 0.002))
    n = len(edge)
    path = ((LEFT, WELL, 0, 1), (SIDE, WELL, -1, 1), (SIDE, HEAD, -1, 0))  # and which way it stands out there
    v = np.array([(px + d * i, py + d * j, z) for px, py, i, j in path for d, z in edge])
    p.add(v, [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i) for k in (0, 1) for i in range(n - 1)], "trim", TRIM)
    # The slot: from the end wall to the landing the flight has a wall on this side too
    p.poly([(SIDE, HEAD, slope(HEAD) - 0.35), (SIDE, HEAD, CEIL), (SIDE, END, CEIL), (SIDE, END, slope(END) - 0.35)], *paper)
    z0 = slope(END) - 0.4
    p.poly([(SIDE, END, z0), (SIDE + 0.0, END, CEIL), (SIDE + 0.02, END - 0.012, CEIL), (SIDE + 0.02, END - 0.012, z0)], "trim", TRIM)
    q = [(HEAD, slope(HEAD) - 0.2), (END, slope(END) - 0.2), (END, slope(END) + 0.115), (HEAD, slope(HEAD) + 0.115)]
    p.poly([(SIDE - 0.014, y, z) for y, z in q], "trim", TRIM)
    # The landing's own edge under the last nose, from behind and below: closed
    p.poly([(LEFT, HEAD + 0.06, UP - 0.026), (SIDE, HEAD + 0.06, UP - 0.026), (SIDE, HEAD, UP - 0.2), (LEFT, HEAD, UP - 0.2)], "trim", TRIM)


__all__ = ["DARK", "GRIP", "NOSE", "POST", "handrail", "newel", "spindle", "stairs", "stairs_up"]
