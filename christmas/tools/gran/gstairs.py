"""The stairs of the grandmother's hall. They go up to the two rooms she keeps ready (gup.py); the ribbon that shut them off across the third step has been untied."""

from __future__ import annotations

import math

import numpy as np
from gplan import (
    CEIL,
    FACE,
    FOOT,
    GATE,
    HEAD,
    RIGHT,
    RISE,
    SHUT,
    SIDE,
    STEP,
    TREAD,
    UP,
    WELL,
)
from gup import FLAT, under
from gwalls import BRASS, BRASS_C, STYLE, TOP, TRIM, WHITE
from kit import Asset, Mesh, Tint, srgb
from things import at, dim, patch

VARNISH: Tint = (0.20, 0.205, 0.27, 0.05)
"""Handrail and treads: the same oak, seventy coats of wax darker."""
IRON: Tint = srgb("#2c2a28", "metal")
NOSE, POST, GRIP = 0.028, 0.075, 0.76
"""how far a tread stands over its riser; where the balusters stand (x); how high the rail is over the nosings"""
RUN = (0.235, 0.815)
"""The runner's edges."""
PAPER: Tint = STYLE["hall"]["bands"][0][3]
"""One paper from the front door to the bedrooms' doors: it was hung in one go."""


def slope(y: float) -> float:
    """Height of the line that touches all the nosings."""
    return RISE + (y - FOOT + NOSE) * RISE / TREAD


def stairs(a: Asset) -> None:
    p = a.near
    flight(p)
    balusters(p)
    well(p)
    ribbon(p)
    for k in range(STEP - 1):
        a.floor([(SIDE, FOOT + k * TREAD), (RIGHT, FOOT + k * TREAD), (RIGHT, FOOT + (k + 1) * TREAD), (SIDE, FOOT + (k + 1) * TREAD)], (k + 1) * RISE, "carpet")
    a.solid_box(FACE, FOOT - 0.08, 0.12, SHUT)  # the rail, and under it the side of the flight
    a.solid_box(FACE, SHUT, SIDE, 4.45)


def flight(p: Mesh) -> None:
    for k in range(STEP):
        y, z = FOOT + k * TREAD, k * RISE
        x0 = SIDE if y >= SHUT - 0.02 else POST - 0.015
        for u0, u1 in ((x0, RUN[0] + 0.01), (RUN[1] - 0.01, RIGHT)):
            p.poly([(u0, y, z), (u1, y, z), (u1, y, z + RISE - 0.026), (u0, y, z + RISE - 0.026)], "trim", TRIM)
        if k == STEP - 1:
            p.box((SIDE, y - NOSE, UP - 0.026), (RIGHT, y + 0.06, UP), "oak", VARNISH, skip="klr")
            break
        over = x0 if x0 == SIDE else x0 - 0.028  # an open tread stands out over the string as well
        p.box((over, y - NOSE, z + RISE - 0.026), (RIGHT, y + TREAD, z + RISE), "oak", VARNISH, skip="kr" + ("l" if x0 == SIDE else ""))
    # The runner, one length of it, laid over noses and into corners; a border on each side; a brass rod in every corner
    way: list[tuple[float, float]] = []
    for k in range(STEP):
        y, z = FOOT + k * TREAD, k * RISE
        way += [(y - 0.007, z + (0.007 if k else 0)), (y - 0.007, z + RISE - 0.03), (y - NOSE - 0.007, z + RISE - 0.02), (y - NOSE + 0.004, z + RISE + 0.007)]
    way.append((FOOT + (STEP - 1) * TREAD + 0.06, UP + 0.007))
    xs = (RUN[0], RUN[0] + 0.05, RUN[0] + 0.075, RUN[1] - 0.075, RUN[1] - 0.05, RUN[1])
    n = len(xs)
    wine, gold = srgb("#5c2226", "carpet"), srgb("#a88a58", "carpet")
    v = np.array([(x, y, z) for y, z in way for x in xs])
    faces, tints = [], []
    for j in range(len(way) - 1):
        for i in range(n - 1):
            faces.append((j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i))
            worn = 1.22 if j % 4 in (2, 3) and i == 2 else 1.0
            tints.append(dim(gold if i in (1, 3) else wine, worn))
    patch(p, v, faces, "carpet", tints, smooth=False)
    for k in range(1, STEP):
        y, z = FOOT + k * TREAD - 0.013, k * RISE + 0.012
        p.tube([(RUN[0] - 0.035, y, z), (RUN[1] + 0.035, y, z)], 0.0055, "chrome", 4, BRASS_C, caps=False)
    # The string beside the passage, closed down to the floor with beaded boards
    x = POST - 0.015
    boards = round((SHUT - FOOT) / 0.09)
    for k in range(STEP):
        y0, y1, z = FOOT + k * TREAD, min(FOOT + (k + 1) * TREAD, SHUT), (k + 1) * RISE - 0.026
        if y0 < SHUT:
            p.poly([(x, y1, 0), (x, y0, 0), (x, y0, z), (x, y1, z)], "trim", TRIM)
    for i in range(1, boards):
        y = FOOT + (SHUT - FOOT) * i / boards
        z = slope(y) - RISE * 1.55
        if z > 0.2:
            p.poly([(x - 0.0012, y + 0.0022, 0.14), (x - 0.0012, y - 0.0022, 0.14), (x - 0.0012, y - 0.0022, z), (x - 0.0012, y + 0.0022, z)], "trim", dim(TRIM, 0.45))
    rake = lambda d, y0, y1, lo, hi, s: p.poly([(d, y0, slope(y0) + lo), (d, y1, slope(y1) + lo), (d, y1, slope(y1) + hi), (d, y0, slope(y0) + hi)][::s], "trim", TRIM)
    low = -RISE * 1.55
    y0 = FOOT + TREAD * 0.75
    p.poly([(x - 0.012, SHUT, slope(SHUT) + low), (x - 0.012, y0, slope(y0) + low), (x - 0.012, y0, slope(y0) + low + 0.035), (x - 0.012, SHUT, slope(SHUT) + low + 0.035)], "trim", TRIM)
    p.poly([(x, SHUT, slope(SHUT) + low + 0.047), (x - 0.012, SHUT, slope(SHUT) + low + 0.035), (x - 0.012, y0, slope(y0) + low + 0.035), (x, y0, slope(y0) + low + 0.047)], "trim", TRIM)
    with at(p, (x, SHUT, 0), -90):  # skirting along it
        p.box((0, -0.015, 0), (SHUT - FOOT, 0, 0.14), "trim", TRIM, skip="kblr")
    # A board up the right wall over the steps, and the plaster's edge of the left one
    rake(RIGHT - 0.012, FOOT - 0.02, HEAD, -0.1, 0.12, -1)
    p.poly([(RIGHT - 0.012, HEAD, slope(HEAD) + 0.12), (RIGHT - 0.012, FOOT - 0.02, slope(FOOT - 0.02) + 0.12), (RIGHT, FOOT - 0.02, slope(FOOT - 0.02) + 0.128), (RIGHT, HEAD, slope(HEAD) + 0.128)], "trim", TRIM)
    p.poly([(RIGHT, FOOT - 0.02, 0.1), (RIGHT - 0.012, FOOT - 0.02, 0.1), (RIGHT - 0.012, FOOT - 0.02, slope(FOOT - 0.02) + 0.12), (RIGHT, FOOT - 0.02, slope(FOOT - 0.02) + 0.128)], "trim", TRIM)


def balusters(p: Mesh) -> None:
    """Two to a tread, turned; a rail between the newel and the wall; another, on brackets, put up later on the right."""
    prof = lambda t: [(0.0165, 0), (0.0165, 0.088), (0.0105, 0.105), (0.0187, 0.2), (0.0088, t - 0.135), (0.0135, t - 0.11), (0.0135, t)]
    for k in range(STEP):
        for d in (0.045, 0.16):
            y = FOOT + k * TREAD + d
            if y < SHUT - 0.03 and k + d > 0.1:
                z = (k + 1) * RISE
                tall = slope(y) + GRIP - 0.02 - z
                p.lathe(prof(tall), "trim", 8, (POST, y, z), TRIM)
    grip = [(POST, y, slope(y) + GRIP) for y in (FOOT + 0.0, FOOT + 0.8, SHUT)]
    p.tube(grip, 0.027, "oak", 14, VARNISH, caps=False)
    p.box((POST - 0.02, SHUT - 0.012, slope(SHUT) + GRIP - 0.05), (POST + 0.03, SHUT, min(CEIL, slope(SHUT) + GRIP + 0.05)), "oak", VARNISH, skip="k")
    # The newel: square below, turned above, a ball that every hand has gone round
    y, s, top = FOOT - 0.015, 0.045, slope(FOOT) + GRIP + 0.05
    p.box((POST - s - 0.008, y - s - 0.008, 0), (POST + s + 0.008, y + s + 0.008, 0.16), "oak", VARNISH, skip="b")
    p.box((POST - s, y - s, 0.16), (POST + s, y + s, 0.42), "oak", VARNISH, skip="b")
    p.lathe([(0.03, 0.42), (0.042, 0.45), (0.028, 0.48), (0.041, 0.6), (0.03, top - 0.2)], "oak", 16, (POST, y, 0), VARNISH)
    p.box((POST - s, y - s, top - 0.2), (POST + s, y + s, top - 0.04), "oak", VARNISH, skip="")
    p.lathe([(0.052, top - 0.04), (0.052, top - 0.022), (0.022, top - 0.01), (0.04, top + 0.015), (0.047, top + 0.045), (0.036, top + 0.075), (0.018, top + 0.087), (0.0005, top + 0.09)], "oak", 18, (POST, y, 0), VARNISH)
    x = RIGHT - 0.065
    a, b = FOOT + 0.05, HEAD - 0.1  # both its ends turn in to the wall, so that no sleeve catches on them
    p.tube([(RIGHT, a - 0.02, slope(a - 0.02) + 0.84), (x + 0.02, a - 0.018, slope(a - 0.018) + 0.84), (x + 0.004, a - 0.006, slope(a - 0.006) + 0.84), *((x, y_, slope(y_) + 0.84) for y_ in (a + 0.02, b - 0.02)), (x + 0.004, b + 0.006, slope(b + 0.006) + 0.84),
            (x + 0.02, b + 0.018, slope(b + 0.018) + 0.84), (RIGHT, b + 0.02, slope(b + 0.02) + 0.84)], 0.021, "oak", 12, VARNISH, caps=False)
    for y_ in (FOOT + 0.35, FOOT + 1.4, HEAD - 0.4):
        z = slope(y_) + 0.82
        # Cast iron, black: brass has the colour of this wallpaper, and only a notch in the rail was to be seen of it
        p.tube([(RIGHT - 0.004, y_, z - 0.085), (RIGHT - 0.030, y_, z - 0.090), (x + 0.012, y_, z - 0.070), (x, y_, z - 0.035), (x, y_, z)], [0.011, 0.0095, 0.009, 0.009, 0.010], "metal", 10, IRON, caps=False)
        t = np.linspace(-0.045, 0.045, 7)  # the saddle the rail is screwed down on
        p.tube([(x, y_ + d, slope(y_ + d) + 0.84 - 0.0185) for d in t], [0.004, 0.0095, 0.0115, 0.012, 0.0115, 0.0095, 0.004], "metal", 10, IRON)
        with at(p, (RIGHT, y_, z - 0.085), -90), at(p, pitch=90):
            p.lathe([(0.031, 0), (0.030, 0.005), (0.019, 0.008), (0.010, 0.012)], "metal", 18, tint=IRON)


def well(p: Mesh) -> None:
    """What the flight goes up through. Its right wall is the hall's own, one sheet from below (gwalls.beside_the_stairs). The left one: over the rail it stands on the floor above, whose edge has a board; from the rail's end on it goes down
    behind the steps. Over it the ceiling, and in front the slope of the roof."""
    low = lambda y: slope(y) - 0.3
    top = lambda y: UP + under(y)
    p.poly([(SIDE, SHUT, low(SHUT)), (SIDE, HEAD, low(HEAD)), (SIDE, HEAD, TOP), (SIDE, SHUT, TOP)], "wallpaper_small", PAPER)
    p.poly([(SIDE, WELL, CEIL), (SIDE, SHUT, CEIL), (SIDE, SHUT, TOP), (SIDE, FLAT, TOP), (SIDE, WELL, top(WELL))], "wallpaper_small", PAPER)
    p.poly([(RIGHT, WELL, CEIL), (SIDE, WELL, CEIL), (SIDE, WELL, top(WELL)), (RIGHT, WELL, top(WELL))], "wallpaper_small", PAPER)
    edge = ((0.0, CEIL), (0.0, CEIL - 0.012), (0.014, CEIL - 0.012), (0.018, CEIL - 0.004), (0.012, CEIL + 0.012), (0.012, UP + 0.02), (0.0, UP + 0.032))  # a lip that hangs a finger's breadth under the ceiling, a flat, a slant to throw off the dust
    path = ((RIGHT, WELL, 0, 1), (SIDE, WELL, 1, 1), (SIDE, SHUT, 1, 0))  # and which way it stands out there
    v = np.array([(x + d * i, y + d * j, z) for x, y, i, j in path for d, z in edge])
    n = len(edge)
    p.add(v, [(k * n + i, (k + 1) * n + i, (k + 1) * n + i + 1, k * n + i + 1) for k in (0, 1) for i in range(n - 1)], "trim", TRIM)
    p.poly(v[2 * n :], "trim", TRIM)
    p.poly([(SIDE, FLAT, TOP), (SIDE, HEAD, TOP), (RIGHT, HEAD, TOP), (RIGHT, FLAT, TOP)], "plaster", WHITE)
    p.poly([(SIDE, WELL, top(WELL)), (SIDE, FLAT, TOP), (RIGHT, FLAT, TOP), (RIGHT, WELL, top(WELL))], "wallpaper_small", PAPER)


def ribbon(p: Mesh) -> None:
    """Wide red satin that was tied across the third step, for the children not to go up and look for their presents. It is untied: one end still holds to the rail, the rest hangs down between the balusters and lies on the step,
    with the kinks the bow has left in it."""
    red = srgb("#8e1a1e", "cloth_plain")
    y = GATE - 0.09
    x = POST
    ring = [(x + 0.033 * math.cos(q), y + 0.012 * math.sin(q), slope(y) + GRIP - 0.002 + 0.034 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 13)]
    p.tube(ring, 0.0065, "cloth_plain", 5, red, caps=False)
    top, step = slope(y) + GRIP - 0.03, 2 * RISE + RISE * (y > FOOT + 2 * TREAD)
    q = np.linspace(0, 1, 26)
    fall = np.clip(q / 0.72, 0, 1)
    lies = np.clip((q - 0.72) / 0.28, 0, 1)
    way = np.c_[x + 0.037 + 0.012 * np.sin(q * 8) + 0.02 * fall + 0.15 * lies, y + 0.012 * np.sin(q * 11) + 0.03 * np.sin(lies * 4) - 0.02 * lies, top + (step + 0.012 - top) * fall + 0.006 * np.abs(np.sin(lies * 7))]
    way[:, 0] += 0.016 * np.exp(-(((q - 0.42) / 0.035) ** 2)) - 0.012 * np.exp(-(((q - 0.5) / 0.03) ** 2))  # where the bow was
    turn = 1.2 + 0.7 * np.sin(q * 6.2) + 0.5 * np.exp(-(((q - 0.45) / 0.06) ** 2))
    flat = np.clip(lies * 5, 0, 1)[:, None]
    across = 0.021 * ((1 - flat) * np.c_[np.cos(turn), np.sin(turn), 0 * q] + flat * np.c_[0 * q + 0.1, 0 * q + 0.99, 0.02 * np.sin(q * 30)])
    n = len(q)
    v = np.vstack([way - across, way + across])
    nrm = np.cross(np.gradient(way, axis=0), across)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    p.add(v + np.tile(nrm * 0.0012, (2, 1)), f, "cloth_plain", red, smooth=True)
    p.add(v - np.tile(nrm * 0.0012, (2, 1)), [g[::-1] for g in f], "cloth_plain", dim(red, 0.85), smooth=True)
    e = np.array((RIGHT - 0.022, y, 1.33))  # the hook in the wall, with nothing on it
    p.tube([(RIGHT, y, e[2] + 0.012), (RIGHT - 0.02, y, e[2] + 0.012), (RIGHT - 0.032, y, e[2] - 0.002), (RIGHT - 0.022, y, e[2] - 0.016)], 0.0022, "metal", 5, BRASS)
