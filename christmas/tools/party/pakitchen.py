"""The kitchen of the party: the most generous room of the house. In front the great table under its lamp, behind it a peninsula with cupboards hung over it, through which one looks from one half to the other; behind that sink, stove, refrigerator.
On the wall by the way between the two the telephone, its receiver laid down with care: the line is open for somebody who could not come. Axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from forms import age, bend, loops, mark, oblong, raise_, soft, sweep
from kit import PLAIN, Asset, Mesh, Tint, srgb
from kitchen import clock_face, coils, dinette, sink
from paplan import CEIL
from pathings import (
    RIM,
    bow,
    glass,
    milk_bottle,
    napkin,
    tied,
    tints,
    wire_carrier,
)
from prints import covered, framed, moulding
from small import aimed, blob, coil, flex, loft, plugged
from things import at, ball, dim, disc, doily, glow, level, patch, plate, quad, rounded
from walls import on, outlet, register, switch

L, R, B, F = -6.50, -1.55, 7.62, 0.18
HIGH, UNDER, OVER, DEEP, HUNG = 0.91, 1.50, 2.14, 0.59, 0.33
"""Worktop; underside and top of what hangs on the wall; how deep the cupboards are below and above."""
P0, P1, PX, PR = 3.85, 4.45, -3.95, 0.28
"""The peninsula's worktop: from y to y, its end, and how that is rounded."""
END = -4.25
"""Where its cupboards end and the round shelves begin."""
STOVE = (5.80, 6.56)
FRIDGE = -2.33
TX, TY, TZ, TA, TB = -4.35, 1.40, 0.755, 0.85, 0.55
"""The great table: its middle, the cloth's top, half its length and breadth."""
OAK: Tint = (0.47, 0.455, 0.43, 0.05)
COPPER = srgb("#b4693e", "chrome")
STEEL_C, STEEL = srgb("#b9b6ab", "chrome"), srgb("#a9a79f", "metal")
BRASS = srgb("#a88a4a", "chrome")
TOP = srgb("#cdc2a2", "enamel")
WALL = srgb("#e2cf96", "plaster")
WHITE = srgb("#dcd6c6", "enamel")
GOLD = srgb("#b98a30", "enamel")
BLACK = srgb("#17171a", "plastic")
RED = srgb("#8e1f1c", "plastic")
CREAM = srgb("#d8d0bc", "glaze")
GREEN_TILE = srgb("#8fa386", "tile")
STEAM: list[list[float]] = []
"""What steams, in the asset's axes."""


# --- Cupboards of 1959: slabs of oak with a line routed round them, copper on every one
def knob(p: Mesh, x: float, z: float, y: float) -> None:
    """Spun copper on a round plate, bright where thumbs go."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(0.0262, 0.0), (0.0080, 0.0045), (0.0162, 0.0190), (0.0125, 0.0250), (0.0005, 0.0252)], "chrome", 9, tint=COPPER)


def front(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, seed: int, lying: bool = False, tint: Tint = OAK) -> None:
    """One slab on a front at y, its face toward -y: rolled edges, a groove all round. lying: its grain runs across, as on a drawer."""
    t, e, g, w, deep = 0.019, 0.0045, 0.034 if not lying else 0.022, 0.0042, 0.0032
    k = len(p.faces)
    q = lambda s, yy: np.array([(x0 + s, yy, z0 + s), (x1 - s, yy, z0 + s), (x1 - s, yy, z1 - s), (x0 + s, yy, z1 - s)])
    tone = dim(tint, 0.95 + 0.05 * (seed * 7 % 3))
    loops(p, [q(0, y), q(0, y - t + e), q(e, y - t)], "oak", tone)
    loops(p, [q(e, y - t), q(g, y - t)], "oak", tone, smooth=False)
    loops(p, [q(g, y - t), q(g + w, y - t + deep), q(g + 2 * w, y - t)], "oak", dim(tone, 0.72), smooth=False)
    p.poly(q(g + 2 * w, y - t), "oak", tone)
    for i in range(k, len(p.faces)):
        p.uvs[i] = (p.uvs[i][:, ::-1] if lying else p.uvs[i]) + (seed * 0.137 % 0.9, seed * 0.311 % 0.9)


def door(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, side: int, seed: int, ajar: float = 0) -> None:
    """side: where its knob sits, 1 right, -1 left; ajar: degrees it stands open."""
    hinge = x0 if side > 0 else x1
    t = 0.0195 if ajar else 0.0  # it turns on its outer edge, or it would press into its neighbour
    with at(p, (hinge, y - t, 0), -ajar * side):
        a, b = x0 - hinge, x1 - hinge
        front(p, a, z0, b, z1, t, seed)
        knob(p, b - 0.030 if side > 0 else a + 0.030, z0 + 0.075 if z0 > 1 else z1 - 0.075, t - 0.019)
        if ajar:
            p.poly([(a, t, z0), (a, t, z1), (b, t, z1), (b, t, z0)], "oak", dim(OAK, 0.9))
    for z in (z0 + 0.05, z1 - 0.085) if z0 > 1 else ():
        p.box((hinge - 0.0055, y - 0.0125, z), (hinge + 0.0055, y, z + 0.035), "chrome", dim(COPPER, 0.8), skip="kbt")


def drawer(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, seed: int, out: float = 0) -> None:
    front(p, x0, z0, x1, z1, y - out, seed, True)
    knob(p, (x0 + x1) / 2, (z0 + z1) / 2, y - out - 0.019)
    if out:
        for lo, hi in (((x0 + 0.02, y - out, z0 + 0.012), (x0 + 0.032, y, z1 - 0.02)), ((x1 - 0.032, y - out, z0 + 0.012), (x1 - 0.02, y, z1 - 0.02))):
            p.box(lo, hi, "oak", dim(OAK, 0.85), skip="bfk")
        level(p, x0 + 0.032, y - out, x1 - 0.032, y, z0 + 0.03, "oak", dim(OAK, 0.6))
        quad(p, x0 + 0.02, z0 + 0.03, x1 - 0.02, z1 + 0.004, "paint", (0.03, 0.025, 0.02, 0), y - 0.0008)


def below(p: Mesh, x0: float, x1: float, units: Sequence[tuple[float, str]], ends: str = "", y: float = -DEEP, out: tuple[int, float] = (-1, 0)) -> None:
    """Cupboards on the floor, front at y toward -y. units: how wide, and what: `l`/`r` a door with its knob there and a drawer over it, `p` a pair of doors under a false front, `4` drawers, `b` blind. out: which unit's drawer nobody shut."""
    toe, low = 0.09, HIGH - 0.04
    quad(p, x0, toe, x1, low, "oak", dim(OAK, 0.72), y)
    quad(p, x0, 0, x1, toe, "paint", (0.09, 0.075, 0.06, 0), y + 0.06)
    p.poly([(x0, y, toe), (x0, y + 0.06, toe), (x1, y + 0.06, toe), (x1, y, toe)], "oak", dim(OAK, 0.4))
    for x, s, k in ((x0, 1, "l"), (x1, -1, "r")):
        if k in ends:
            p.poly([(x, 0, 0), (x, y + 0.06, 0), (x, y + 0.06, toe), (x, y, toe), (x, y, low), (x, 0, low)][::s], "oak", dim(OAK, 0.92))
    x, e = x0, 0.006
    for i, (w, kind) in enumerate(units):
        a, b, seed = x + e, x + w - e, round(abs(x) * 13) + i
        far = out[1] if i == out[0] else 0
        if kind in "lr":
            drawer(p, a, 0.722, b, 0.862, y, seed, far)
            door(p, a, 0.10, b, 0.710, y, 1 if kind == "r" else -1, seed + 3)
        elif kind == "p":
            m = (a + b) / 2
            front(p, a, 0.722, b, 0.862, y, seed, True)
            door(p, a, 0.10, m - e / 2, 0.710, y, 1, seed + 3)
            door(p, m + e / 2, 0.10, b, 0.710, y, -1, seed + 4)
        elif kind == "4":
            for j, (z0, z1) in enumerate(((0.10, 0.325), (0.337, 0.52), (0.532, 0.710), (0.722, 0.862))):
                drawer(p, a, z0, b, z1, y, seed + j, far if j == 3 else 0)
        x += w


def above(p: Mesh, x0: float, x1: float, n: int, z0: float = UNDER, ends: str = "", y: float = -HUNG, first: int = 1, ajar: tuple[int, float] = (-1, 0), back: float = 0.0) -> None:
    """Cupboards on the wall: n doors. ajar: which of them stands open and how far; then one looks into it (`inside` fills it)."""
    w = (x1 - x0) / n
    p.poly([(x0, y, z0), (x0, back, z0), (x1, back, z0), (x1, y, z0)], "oak", dim(OAK, 0.8))
    for x, s, k in ((x0, 1, "l"), (x1, -1, "r")):
        if k in ends:
            p.poly([(x, back, z0), (x, y, z0), (x, y, OVER), (x, back, OVER)][::s], "oak", dim(OAK, 0.95))
    for i in range(n):
        a, b = x0 + w * i, x0 + w * (i + 1)
        if i != ajar[0]:
            quad(p, a, z0, b, OVER, "oak", dim(OAK, 0.72), y)
        else:
            s = 0.025
            for q in ((a, z0, a + s, OVER), (b - s, z0, b, OVER), (a + s, z0, b - s, z0 + s), (a + s, OVER - s, b - s, OVER)):
                quad(p, *q, "oak", dim(OAK, 0.85), y)
            u, v, c, d, k = a + s, b - s, z0 + s, OVER - s, back - 0.012
            tone = dim(OAK, 0.8)
            for q in ([(u, k, c), (v, k, c), (v, k, d), (u, k, d)], [(u, y, c), (u, k, c), (u, k, d), (u, y, d)], [(v, k, c), (v, y, c), (v, y, d), (v, k, d)], [(u, y, c), (v, y, c), (v, k, c), (u, k, c)], [(u, k, d), (v, k, d), (v, y, d), (u, y, d)]):
                p.poly(q, "oak", tone)
            p.box((u, y + 0.02, (c + d) / 2), (v, k, (c + d) / 2 + 0.016), "oak", dim(OAK, 0.95), skip="klr")
        side = first if i % 2 == 0 else -first
        door(p, a + 0.006, z0 + 0.008, b - 0.006, OVER - 0.008, y, side, round(abs(a) * 11) + i * 3, ajar[1] if i == ajar[0] else 0)


def nose(x0: float, y0: float, y1: float, x1: float, r: float, n: int = 9) -> list[tuple[float, float]]:
    """Outline of a board from x0 to x1 whose end at x1 is round: counterclockwise from its corner x0, y0."""
    t = np.linspace(-math.pi / 2, 0, n)
    c = [(x1 - r + r * math.cos(q), y0 + r + r * math.sin(q)) for q in t]
    return [(x0, y0), *c, *((x, y0 + y1 - y) for x, y in c[::-1]), (x0, y1)]


def board(p: Mesh, line: Sequence[tuple[float, float]], z0: float, z1: float, mat: str, tint: Tint, under: bool = True) -> None:
    """A shelf of that outline: its top, its edge, what one sees of it from below."""
    q = np.array(line)
    k = len(p.faces)
    p.poly(raise_(q, z1), mat, tint)
    if under:
        p.poly(raise_(q, z0)[::-1], mat, dim(tint, 0.85))
    p.uvs[k:] = [u[:, ::-1] for u in p.uvs[k:]]
    loops(p, [raise_(q, z0), raise_(q, z1)], mat, dim(tint, 0.95))


def worktop(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """Laminate the colour of cream, paler where one has kneaded, browner along the wall."""
    nx, ny = max(1, round((x1 - x0) / 0.3)), max(1, round((y1 - y0) / 0.16))
    x, y = (q.ravel() for q in np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)))
    k = 1 + 0.03 * np.sin(x * 11 + 2 * np.sin(y * 9)) - 0.15 * np.exp(-(((B - y) / 0.06) ** 2)) - 0.15 * np.exp(-(((x - L) / 0.06) ** 2))
    p.add(np.c_[x, y, np.full(len(x), HIGH)], [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)], "enamel", np.c_[np.outer(k, TOP[:3]), 0 * k])


SINK = (-4.41, 7.10, -3.59, 7.50)


def cupboards(a: Asset) -> None:
    p, h = a.near, HIGH
    corner = L + DEEP + 0.03
    # Along the back wall, the sink in it
    with on(p, "N", 0, B):
        below(p, L + DEEP, FRIDGE - 0.02, ((0.05, "b"), (0.40, "l"), (0.44, "4"), (0.54, "r"), (0.96, "p"), (0.59, "r"), (0.58, "l")), "r")
    a.solid_box(L, B - DEEP - 0.03, FRIDGE - 0.02, B)
    # ...the left one, the stove between
    with on(p, "W", L, 0):
        below(p, P1 - 0.03, STOVE[0], ((0.08, "b"), (0.44, "r"), (0.44, "l"), (0.40, "4")), "r", out=(2, 0.0))
        below(p, STOVE[1], B - DEEP, ((0.40, "r"), (0.07, "b")), "l")
    a.solid_box(L, P1, L + DEEP + 0.03, B)
    # ...and out into the room
    with on(p, "S", 0, P1 - 0.03):
        below(p, -END, -L - DEEP, ((0.52, "l"), (0.52, "r"), (0.52, "l"), (0.10, "b")), y=0)
    n = 15
    for i in range(n):  # toward the table: boards with a gap between, scuffed by nineteen years of shoes on stools
        x0, x1 = L + (END - L) * i / n, L + (END - L) * (i + 1) / n
        z = np.array([0.10, 0.34, HIGH - 0.04])
        v = np.array([(x, P0 + 0.03, zz) for zz in z for x in (x0 + 0.0015, x1 - 0.0015)])
        tone = np.array(dim(OAK, 0.95 + 0.05 * math.sin(i * 2.3)))
        k = len(p.faces)
        p.add(v, [(0, 1, 3, 2), (2, 3, 5, 4)], "oak", np.array([tone * (q, q, q, 1) for q in (0.8, 0.8, 1, 1, 1.02, 1.02)]))
        p.uvs[k:] = [u + (i * 0.171, i * 0.37) for u in p.uvs[k:]]
    quad(p, L, 0.10, END, HIGH - 0.04, "oak", dim(OAK, 0.3), P0 + 0.0318)
    p.box((L, P0 + 0.018, 0), (END + 0.002, P0 + 0.03, 0.10), "oak", dim(OAK, 0.85), skip="blk")
    p.poly([(END, P0 + 0.03, 0.0), (END, P1 - 0.03, 0.0), (END, P1 - 0.03, h - 0.04), (END, P0 + 0.03, h - 0.04)], "oak", dim(OAK, 0.92))
    ledge = nose(END, P0 + 0.03, P1 - 0.03, PX - 0.03, PR - 0.02)
    foot = nose(END, P0 + 0.07, P1 - 0.07, PX - 0.07, PR - 0.06)
    loops(p, [raise_(np.array(foot), 0), raise_(np.array(foot), 0.08)], "paint", (0.09, 0.075, 0.06, 0))
    for z in (0.08, 0.35, 0.62):
        board(p, ledge, z, z + 0.018, "oak", OAK, z > 0.5)
    a.solid_poly([(L, P0 + 0.02), (PX - 0.24, P0 + 0.02), (PX - 0.03, P0 + 0.17), (PX - 0.03, P1 - 0.17), (PX - 0.24, P1 - 0.02), (L, P1 - 0.02)])
    # The top, a ribbed band of aluminium round its edge
    x0, y0, x1, y1 = SINK
    end = FRIDGE - 0.02
    f = B - DEEP - 0.03
    for q in ((L, f, x0, B), (x1, f, end, B), (x0, f, x1, y0), (x0, y1, x1, B), (L, STOVE[1], corner, f), (L, P1, corner, STOVE[0])):
        worktop(p, *q)
    p.poly(raise_(np.array(nose(L, P0, P1, PX, PR, 13)), h), "enamel", TOP)
    band = [(-0.006, h + 0.0004), (-0.003, h + 0.0014), (0.0018, h - 0.0012), (0.0032, h - 0.009), (0.0008, h - 0.0125), (0.0032, h - 0.016), (0.0032, h - 0.024), (0.0008, h - 0.0275), (0.0032, h - 0.031), (0.002, h - 0.040), (-0.034, h - 0.041)]
    for way in ([(corner, STOVE[1]), (corner, f), (end, f)], [*nose(L, P0, P1, PX, PR, 13)[:-1], (corner, P1), (corner, STOVE[0])]):
        sweep(p, way, band, "metal", srgb("#a8a294", "metal"))
    # Tiles
    s = 0.15 / 0.108
    for side, x, y, q in (("N", 0, B, ((L, h, -4.757, UNDER), (-3.243, h, end, UNDER), (-4.757, h, -3.243, 0.95))), ("W", L, 0, ((P0, h, STOVE[0], UNDER), (*STOVE[:1], h, STOVE[1], 1.72), (STOVE[1], h, B, UNDER)))):
        with on(p, side, x, y):
            for u0, v0, u1, v1 in q:
                c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                p.poly([(u, -0.004, v) for u, v in c], "tile", GREEN_TILE, np.array([(u * s, (v - h) * s) for u, v in c]))
    with on(p, "W", L, P0):
        p.box((-0.006, -0.0045, h), (0.0, 0, UNDER), "glaze", srgb("#8fa386", "glaze"), skip="kbt")
    with at(p, (0, 0, h - 0.9)):
        sink(p, *SINK)
    # What hangs
    with on(p, "N", 0, B):
        above(p, L + HUNG, -4.80, 3, ends="r")
        above(p, -3.20, end, 2, ends="lr", first=1)
        above(p, FRIDGE, R, 2, 1.80, ends="l")
    with on(p, "W", L, 0):
        above(p, P0 + 0.465, STOVE[0], 3, ends="r", first=1)
        above(p, *STOVE, 2, 1.72)
        above(p, STOVE[1], B - HUNG, 2, ends="l")
    y0, y1 = P0 + 0.135, P1 - 0.135
    n = 4
    with at(p, (0, y0, 0)):
        above(p, L, END, n, y=0, first=-1, ajar=(1, 102), back=y1 - y0)
    with on(p, "S", 0, y1):
        w = (END - L) / n
        for i in range(n):
            u = -END + w * i
            quad(p, u, UNDER, u + w, OVER, "oak", dim(OAK, 0.72), 0)
            if i < 3:
                door(p, u + 0.006, UNDER + 0.008, u + w - 0.006, OVER - 0.008, 0, 1 if i % 2 else -1, 40 + i)
    p.poly([(END, y0, UNDER), (END, y1, UNDER), (END, y1, OVER), (END, y0, OVER)], "oak", dim(OAK, 0.95))
    shelf = nose(END, y0, y1, END + 0.27, 0.155)
    for z in (UNDER, UNDER + 0.32):
        board(p, shelf, z, z + 0.018, "oak", OAK)
    # The soffit over them all
    q = nose(L + 0.35, y0 - 0.015, y1 + 0.015, END + 0.285, 0.16)
    path = [(L, y0 - 0.015), *q[1:-1], (L + 0.35, y1 + 0.015), (L + 0.35, B - 0.35), (R, B - 0.35)]
    v = np.array(path)
    m = len(path)
    p.add(np.vstack([raise_(v, OVER), raise_(v, CEIL)]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "plaster", WALL)
    p.poly([(x, y, OVER) for x, y in [(L, y1 + 0.015), *q[1:-1][::-1], (L, y0 - 0.015)]], "plaster", dim(WALL, 0.96))
    p.poly([(L, B, OVER), (L + 0.35, B, OVER), (L + 0.35, y1 + 0.015, OVER), (L, y1 + 0.015, OVER)], "plaster", dim(WALL, 0.96))
    p.poly([(L + 0.35, B, OVER), (R, B, OVER), (R, B - 0.35, OVER), (L + 0.35, B - 0.35, OVER)], "plaster", dim(WALL, 0.96))
    cove = [(0.0, OVER + 0.034), (0.008, OVER + 0.031), (0.011, OVER + 0.018), (0.019, OVER + 0.004), (0.019, OVER - 0.004), (0.0, OVER - 0.004)]
    sweep(p, path, cove, "oak", OAK)


# --- Stove, hood, refrigerator
def stove(a: Asset) -> None:
    """White, of the year of the house, chrome where it is touched; the hood over it is copper brown and its bulb is on."""
    p = a.near
    w, f, z = 0.374, -0.645, HIGH + 0.004
    with on(p, "W", L, sum(STOVE) / 2):
        first = mark(p)
        p.box((-w, f + 0.03, 0.07), (w, 0, z - 0.03), "enamel", dim(WHITE, 0.93), skip="kbt")
        p.box((-w + 0.004, f + 0.06, 0.0), (w - 0.004, -0.004, 0.084), "paint", (0.05, 0.045, 0.04, 0), skip="bk")
        soft(p, (-w - 0.003, f - 0.02, z - 0.034), (w + 0.003, -0.06, z), 0.011, "enamel", WHITE, "kb", {"t": (5, 3)})
        soft(p, (-w + 0.006, f - 0.028, 0.268), (w - 0.006, f + 0.026, 0.842), 0.014, "enamel", WHITE, "k", {"f": (2, 4)})
        soft(p, (-w + 0.006, f - 0.02, 0.085), (w - 0.006, f + 0.026, 0.256), 0.012, "enamel", WHITE, "k")
        age(p, first, lambda x, y, zz: 1 - np.outer(0.03 * np.sin(x * 17 + 3 * np.sin(y * 13)) + 0.16 * np.exp(-(((x + 0.05) / 0.3) ** 2 + ((y + 0.35) / 0.2) ** 2)) * (zz > z - 0.02) + 0.18 * np.clip(0.2 - zz, 0, 0.1) / 0.1, (0.7, 1, 1.3)))
        quad(p, -w, 0.08, w, z - 0.03, "rubber", (0.4, 0.38, 0.36, 0), f + 0.0295)
        face = f - 0.028
        q = lambda g, d: np.array([(x, d, zz) for x, zz in oblong(-0.20 + g, 0.40 + g, 0.20 - g, 0.63 - g, 0.045, 4)])
        loops(p, [q(0, face + 0.0002), q(0.002, face - 0.004), q(0.009, face - 0.004), q(0.012, face - 0.001)], "chrome", (0.46, 0.44, 0.41, 0))
        p.poly(q(0.012, face - 0.001), "glass_dark", (0.6, 0.5, 0.42, 0))
        for zz, x in ((0.755, 0.29), (0.205, 0.20)):  # two bars to pull at
            g = face if zz > 0.5 else f - 0.02
            p.tube(bend([(-x, g, zz), (-x + 0.004, g - 0.028, zz), (-x + 0.03, g - 0.042, zz), (x - 0.03, g - 0.042, zz), (x - 0.004, g - 0.028, zz), (x, g, zz)], 3), 0.0092, "chrome", 10, STEEL_C, caps=False)
            for s in (-1, 1):
                with at(p, (s * x, g, zz), pitch=90):
                    p.lathe([(0.019, 0), (0.017, 0.004), (0.010, 0.006)], "chrome", 14, tint=STEEL_C)
        for i, (bx, by, r) in enumerate(((-0.18, -0.48, 0.095), (0.18, -0.48, 0.074), (-0.18, -0.21, 0.074), (0.18, -0.21, 0.095))):
            with at(p, (bx, by, z), 50 * i):
                p.lathe([(r * 1.25, 0.0002), (r * 1.21, 0.0056), (r * 0.98, 0.0012), (0.0005, 0.0008)], "chrome", 28, tint=(0.36, 0.33, 0.29, 0))
                coils(p, r, 0.0118, 1.0 if i == 1 else 3.1)
        # Its back: a chrome panel with the clock, knobs of black with a white line
        soft(p, (-w, -0.082, z - 0.002), (w, -0.0045, z + 0.205), 0.018, "enamel", WHITE, "kb")
        q = lambda g, d: np.array([(x, d, zz) for x, zz in oblong(-w + 0.03 + g, z + 0.035 + g, w - 0.03 - g, z + 0.175 - g, 0.03, 4)])
        loops(p, [q(0, -0.0815), q(0.0015, -0.0855), q(0.006, -0.0855)], "chrome", STEEL_C)
        p.poly(q(0.006, -0.0855), "metal", srgb("#8f8d86", "metal"))
        with at(p, (0, -0.0855, z + 0.105)):
            clock_face(p, 0.048, 11, 58)
        for x in (-0.28, -0.20, -0.12, 0.12, 0.20, 0.28):
            with at(p, (x, -0.0855, z + 0.105), roll=(0, 0, 0, 0, 40, 0)[round((x + 0.28) / 0.08) % 6]), at(p, pitch=90):
                p.lathe([(0.0255, 0), (0.0245, 0.006), (0.0175, 0.009), (0.0165, 0.024), (0.0145, 0.0265), (0.0004, 0.0265)], "plastic", 16, tint=BLACK)
                p.box((-0.0011, 0.003, 0.0262), (0.0011, 0.015, 0.0270), "plastic", (0.7, 0.68, 0.62, 0), skip="b")
        # The hood
        z0, z1, h = 1.565, 1.718, -0.47
        brown = srgb("#8a5230", "metal")
        prof = [(-0.0045, z0), (h + 0.006, z0), (h, z0 + 0.006), (h, z0 + 0.050), (h + 0.006, z0 + 0.060), (h + 0.13, z1 - 0.004), (h + 0.138, z1), (-0.0045, z1)]
        v = np.array([(s * w, *q) for s in (-1, 1) for q in prof])
        n = len(prof)
        p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(1, n - 2)], "metal", brown, smooth=True)
        for s in (-1, 1):
            p.poly([(s * w, *q) for q in prof][::s], "metal", brown)
        for u0, u1, q0, q1 in ((-w, w, h + 0.006, h + 0.022), (-w, w, -0.02, -0.0045), (-w, -w + 0.015, h + 0.022, -0.02), (w - 0.015, w, h + 0.022, -0.02)):
            p.poly([(u0, q1, z0), (u1, q1, z0), (u1, q0, z0), (u0, q0, z0)], "metal", dim(brown, 0.8))
        p.poly([(-w + 0.015, -0.02, z0 + 0.02), (w - 0.015, -0.02, z0 + 0.02), (w - 0.015, h + 0.022, z0 + 0.02), (-w + 0.015, h + 0.022, z0 + 0.02)], "metal", (0.32, 0.28, 0.22, 0))
        with at(p, (0, h + 0.14, z0 + 0.02), roll=180):  # the glass over its bulb, a shallow dish
            p.lathe([(0.0005, 0.017), (0.045, 0.014), (0.072, 0.0)][::-1], "lit", 24, tint=glow("#ffc87a", 3.4))
        for x in (0.22, 0.262):
            soft(p, (x - 0.013, h - 0.006, z0 + 0.018), (x + 0.013, h, z0 + 0.036), 0.002, "plastic", BLACK, "k")
        a.lamp("ceiling", (0, h + 0.14, z0 - 0.02), 0.12, (1, 0.5, 0.17), 0.06, "kitchen")
    a.solid_box(L, STOVE[0], L + 0.68, STOVE[1])


def fridge(a: Asset) -> None:
    """Harvest gold, of 1974, and it hums."""
    p = a.near
    x0, x1, f = FRIDGE + 0.02, FRIDGE + 0.73, B - 0.75
    first = mark(p)
    soft(p, (x0 + 0.004, f + 0.082, 0.03), (x1 - 0.004, B - 0.03, 1.690), 0.012, "enamel", dim(GOLD, 0.95), "kb", {"l": (1, 3)})
    doors = ((0.088, 1.150), (1.164, 1.694))
    for z0, z1 in doors:
        soft(p, (x0, f, z0), (x1, f + 0.066, z1), 0.018, "enamel", GOLD, "k", {"f": (3, 4)})
    age(p, first, lambda x, y, z: 1 - np.outer(0.03 * np.sin(x * 9 + 4 * np.sin(z * 5)) + 0.10 * np.clip(0.5 - z, 0, 0.5) + 0.10 * np.exp(-(((x - x0 - 0.05) / 0.08) ** 2 + ((z - 1.05) / 0.2) ** 2)), (0.8, 1.0, 1.2)))
    for z0, z1 in doors:
        p.box((x0 + 0.010, f + 0.064, z0 + 0.01), (x1 - 0.010, f + 0.083, z1 - 0.01), "plastic", (0.3, 0.27, 0.2, 0), skip="fk")
    quad(p, x0 + 0.01, 0.0, x1 - 0.01, 0.09, "plastic", dim(BLACK, 0.6), f + 0.07)
    for i in range(4):
        p.box((x0 + 0.02, f + 0.05, 0.014 + 0.018 * i), (x1 - 0.02, f + 0.068, 0.024 + 0.018 * i), "plastic", srgb("#3a352c", "plastic"), skip="klr")
    for z0, z1 in ((0.70, 1.12), (1.195, 1.45)):  # handles of chrome with a strip of walnut
        x = x0 + 0.045
        soft(p, (x - 0.014, f - 0.040, z0), (x + 0.014, f - 0.024, z1), 0.006, "chrome", STEEL_C)
        quad(p, x - 0.0075, z0 + 0.02, x + 0.0075, z1 - 0.02, "walnut", PLAIN, f - 0.0403)
        for z in (z0 + 0.012, z1 - 0.032):
            p.box((x - 0.011, f - 0.026, z), (x + 0.011, f + 0.002, z + 0.02), "chrome", dim(STEEL_C, 0.8), skip="fk")
    a.solid_box(x0, f, x1, B)
    with on(p, "N", (x0 + x1) / 2, B, 0.3):
        a.sound("fridge", (0, -0.2, 0))


# --- The great table
def oval(a: float, b: float, n: int, off: float | np.ndarray = 0.0) -> np.ndarray:
    """Round the table: n points, `off` metres outside of its edge."""
    t = np.arange(n) / n * 2 * math.pi
    way = np.c_[np.cos(t) / a, np.sin(t) / b]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return np.c_[a * np.cos(t), b * np.sin(t)] + way * np.reshape(off, (-1, 1))


def cloth(p: Mesh) -> None:
    """Cream linen with a red line and a green one, ironed this morning. It hangs in flutes, for its edge is longer than the table's."""
    n, k = 136, 17
    linen, red, green = srgb("#d9cfb8", "curtain"), srgb("#a32622", "curtain"), srgb("#2f6a45", "curtain")
    t = np.arange(n) / n * 2 * math.pi
    ease = k * t + 0.9 * np.sin(2 * t + 0.6) + 0.7 * np.sin(5 * t + 1.0)
    wave = np.sin(ease) + 0.25 * np.sin(2 * ease + 0.8)
    how = 0.7 + 0.3 * np.sin(3 * t + 0.5) * np.sin(4 * t)
    drop = 0.28 + 0.012 * np.sin(2 * t + 1)

    def row(v: float) -> np.ndarray:
        off = 0.004 + 0.016 * v + 0.052 * v**0.85 * how * (wave + 0.40)
        return np.c_[oval(TA, TB, n, off), TZ - 0.010 - drop * v]

    vs = (0.0, 0.10, 0.26, 0.50, 0.76, 0.84, 0.865, 0.89, 1.0)
    rows = [raise_(oval(TA, TB, n, -0.030), TZ), raise_(oval(TA, TB, n, -0.012), TZ - 0.0012), raise_(oval(TA, TB, n, -0.002), TZ - 0.0050), *(row(v) for v in vs)]
    p.poly(rows[0], "curtain", linen)
    dyes = {7: red, 9: green}
    faces, tone = [], []
    for j in range(len(rows) - 1):
        for i in range(n):
            faces.append(((j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n, j * n + i))
            tone.append(dim(dyes.get(j, linen), float(np.clip(0.94 + 0.06 * wave[i] * min(1.0, j / 5), 0.8, 1.05)) if j > 1 else 1.0))
    patch(p, np.vstack(rows), faces, "curtain", tone)


def facets(p: Mesh, prof: Sequence[tuple[float, float]], n: int, k: float = 1.0) -> None:
    """Pressed glass where it is thick: it shows no longer what is behind it but the lamp, broken up, a light facet beside a dark one."""
    q = np.asarray(prof, float)
    v = np.vstack([np.c_[(t := (np.arange(n) + 0.5 * (j % 2)) / n * 2 * math.pi) * 0 + r * np.cos(t), r * np.sin(t), np.full(n, z)] for j, (r, z) in enumerate(q)])
    for j in range(len(q) - 1):
        for i in range(n):
            a, b, c, d = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            for tri, much in zip(((a, b, c), (b, d, c)) if j % 2 == 0 else ((a, b, d), (a, d, c)), (0.62, 0.30), strict=True):
                p.add(v, [tri], "glaze", dim(RIM, much * k * (1 + 0.25 * math.sin(i * 2.6 + j))))


def crystal(p: Mesh, prof: Sequence[tuple[float, float]], n: int) -> None:
    """Cut glass: rows of lozenges, each a facet turned a little otherwise, a scalloped rim that catches the lamp. prof: (radius, height) from the foot up."""
    q = np.asarray(prof, float)
    rows = []
    for j, (r, z) in enumerate(q):
        t = (np.arange(n) + 0.5 * (j % 2)) / n * 2 * math.pi
        rows.append(np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)])
    v, faces = np.vstack(rows), []
    for j in range(len(q) - 1):
        for i in range(n):
            a, b, c, d = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            faces += [(a, b, c), (b, d, c)] if j % 2 == 0 else [(a, b, d), (a, d, c)]
    if p.through is not None:
        g = p.through
        g.frames.append(p.frames[-1])
        g.add(v, faces, "glass_dark")
        g.frames.pop()
    line = dim(RIM, 0.62)
    for j in range(1, len(q) - 1):  # the cuts between them hold the light
        for i in range(n):
            a = v[j * n + i]
            for b in (v[(j + 1) * n + i], v[(j + 1) * n + (i + (1 if j % 2 else -1)) % n]):
                m = np.array([*((a + b) / 2)[:2], 0])
                m /= np.linalg.norm(m)
                w = np.cross(b - a, m)
                w *= 0.0007 / np.linalg.norm(w)
                p.add(np.array([a - w, a + w, b + w * 0.4, b - w * 0.4]) + m * 0.0004, [(0, 3, 2, 1)], "glaze", line)
    r, z = q[-1]
    facets(p, [(r - 0.0006, z - 0.012), (r + 0.0016, z - 0.004), (r + 0.0012, z + 0.0015)], n)
    m = n * 3
    t = np.arange(m + 1) / m * 2 * math.pi
    p.tube(np.c_[r * np.cos(t), r * np.sin(t), z + 0.0012 + 0.0022 * np.abs(np.sin(t * n / 2))], 0.0026, "glaze", 4, dim(RIM, 0.85), caps=False)


NOG, PUNCH = (0.17, 0.13), (-0.235, -0.125)
PUNCH_RIM = 0.240
"""How high over the cloth the ladle hangs."""


def nog(p: Mesh) -> None:
    """Stiff enough to hold a hill; nutmeg over it, just now: more on one side, where she held the grater."""
    prof = [(0.066, 0.0), (0.070, 0.010), (0.105, 0.030), (0.132, 0.062), (0.146, 0.098), (0.152, 0.128)]
    crystal(p, prof, 20)
    dye = srgb("#e2c67c", "enamel")
    p.lathe([(0.062, 0.010), (0.100, 0.032), (0.127, 0.063), (0.1395, 0.094)], "enamel", 30, tint=dim(dye, 0.95))
    own = np.random.default_rng(3)
    r = np.array([0.0, 0.03, 0.06, 0.09, 0.115, 0.132, 0.1395])
    a = np.arange(30) / 30 * 2 * math.pi
    lift = lambda x, y: 0.094 + 0.0055 * np.exp(-(((x + 0.03) / 0.05) ** 2 + ((y - 0.02) / 0.04) ** 2)) + 0.004 * np.exp(-(((x - 0.05) / 0.035) ** 2 + ((y + 0.04) / 0.05) ** 2)) + 0.0012 * np.sin(x * 60) * np.sin(y * 55)
    x, y = (np.outer(r, f(a)).ravel() for f in (np.cos, np.sin))
    z = lift(x, y)
    p.add(np.c_[x, y, z], [(j * 30 + i, j * 30 + (i + 1) % 30, (j + 1) * 30 + (i + 1) % 30, (j + 1) * 30 + i)[::-1] for j in range(len(r) - 1) for i in range(30)], "enamel", dim(dye, 1.12), smooth=True)
    nut = srgb("#5a3216", "paint")
    for _ in range(64):
        x, y = own.normal(0.02, 0.042), own.normal(-0.01, 0.040)
        if math.hypot(x, y) > 0.12:
            continue
        s, q = float(own.uniform(0.0012, 0.0028)), float(own.uniform(0, 6.28))
        c, d = s * math.cos(q), s * math.sin(q)
        zz = float(lift(x, y)) + 0.0006
        p.poly([(x - c, y - d, zz), (x + d * 0.5, y - c * 0.5, zz), (x + c, y + d, zz), (x - d * 0.5, y + c * 0.5, zz)], "paint", dim(nut, float(own.uniform(0.7, 1.3))))
    for _ in range(4):  # bubbles at the rim
        q = float(own.uniform(0, 6.28))
        ball(p, (0.128 * math.cos(q), 0.128 * math.sin(q), 0.0945), 0.0045, "enamel", dim(dye, 1.2), 8, 4, 0.6)


def punch(p: Mesh) -> None:
    """On a foot of its own, wide at the rim: slices of orange, a ring of ice with cherries frozen into it, half melted."""
    foot = [(0.088, 0.0), (0.084, 0.008), (0.060, 0.030), (0.046, 0.050), (0.052, 0.074)]
    facets(p, foot, 18, 0.9)
    bowl = [(0.052, 0.074), (0.096, 0.092), (0.128, 0.124), (0.146, 0.166), (0.158, 0.206), (0.166, PUNCH_RIM - 0.002)]
    crystal(p, bowl, 20)
    red, z = srgb("#5e0a14", "glaze"), 0.198
    p.lathe([(0.0005, 0.080), (0.050, 0.081), (0.092, 0.097), (0.123, 0.128), (0.140, 0.168), (0.1505, z)], "glaze", 32, tint=red)
    p.lathe([(0.1505, z), (0.147, z - 0.0012), (0.0005, z - 0.0014)], "glaze", 32, tint=dim(red, 0.95))
    peel, pith, pulp = srgb("#c05a12", "plastic"), srgb("#c8a060", "plastic"), srgb("#c06a14", "glaze")
    for x, y, q, k in ((0.075, 0.055, 7, 1.0), (-0.085, 0.045, -8, 0.95), (0.02, -0.105, 5, 1.0), (-0.055, -0.080, -5, 0.9), (0.105, -0.025, 9, 0.9)):
        with at(p, (x, y, z - 0.0005), 40 * k, pitch=q, roll=q * 0.6):
            r = 0.031 * k
            p.lathe([(r, -0.003), (r, 0.0030), (r * 0.94, 0.0038)], "plastic", 18, tint=peel)
            p.lathe([(r * 0.94, 0.0038), (r * 0.85, 0.0036)], "plastic", 18, tint=pith)
            disc(p, (0, 0, 0.0035), r * 0.85, "glaze", pulp, 18)
            for i in range(4):
                c, s = math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)
                p.poly([(r * 0.84 * c + 0.0006 * s, r * 0.84 * s - 0.0006 * c, 0.0038), (r * 0.84 * c - 0.0006 * s, r * 0.84 * s + 0.0006 * c, 0.0038), (-r * 0.84 * c - 0.0006 * s, -r * 0.84 * s + 0.0006 * c, 0.0038), (-r * 0.84 * c + 0.0006 * s, -r * 0.84 * s - 0.0006 * c, 0.0038)][::-1], "plastic", pith)
    n, m = 22, 8
    t, g = np.arange(n) / n * 2 * math.pi, np.arange(m) / m * 2 * math.pi
    rad = 0.046 + 0.004 * np.sin(3 * t)
    v = np.array([((q + (0.017 + 0.002 * math.sin(4 * u)) * math.cos(w)) * math.cos(u), (q + 0.017 * math.cos(w)) * math.sin(u), z + 0.002 + 0.012 * math.sin(w)) for u, q in zip(t, rad, strict=True) for w in g])
    p.add(v, [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(n) for j in range(m)], "ice", (0.34, 0.20, 0.20, 0), smooth=True)
    for i in range(5):
        q = i * 1.257 + 0.3
        ball(p, (0.047 * math.cos(q), 0.047 * math.sin(q), z + 0.0115), 0.0072, "glaze", srgb("#a01018", "glaze"), 10, 6)


def ladle(p: Mesh) -> None:
    """Hangs outside on the punch bowl's rim by the hook of its handle, its hook at the origin, the bowl behind it toward +y."""
    silver = srgb("#b7b2a6", "chrome")
    way = [(0, 0.0125, -0.016), (0, 0.0115, -0.002), (0, 0.003, 0.0055), (0, -0.0075, 0.001), (0, -0.0120, -0.020), (0, -0.0110, -0.070), (0, -0.0085, -0.130), (0, -0.0055, -0.172), (0, -0.0060, -0.186)]
    loft(p, way, [0.0035, 0.0042, 0.0050, 0.0050, 0.0055, 0.0042, 0.0036, 0.0048, 0.0075], [0.0026, 0.0028, 0.0030, 0.0030, 0.0030, 0.0032, 0.0034, 0.0026, 0.0018], "chrome", silver, (0, -1, 0.2), 10, 3)
    with at(p, (0, -0.040, -0.206)):
        p.lathe([(0.0005, 0.0), (0.015, 0.0015), (0.027, 0.009), (0.0335, 0.020), (0.0345, 0.0262)], "chrome", 24, tint=silver)
        p.lathe([(0.0345, 0.0262), (0.0352, 0.0274), (0.0338, 0.0270), (0.0322, 0.0195)], "chrome", 24, tint=silver)
        disc(p, (0, 0, 0.0195), 0.0322, "glaze", srgb("#8a1220", "glaze"), 24)


LADLE = (PUNCH[0], PUNCH[1] + 0.166, PUNCH_RIM + 0.0005)
"""Where its hook hangs, from the middle of the cloth."""


def china(p: Mesh, wide: float, deep: float, sides: int = 36) -> None:
    """The platter of the good set, gold round its rim, brought by the grandfather under a cloth."""
    white, gold = srgb("#ddd6c6", "glaze"), srgb("#b08a3a", "chrome")
    with at(p, scale=(wide / 2, deep / 2, 1)):
        p.lathe([(0.62, 0.0), (0.66, 0.004), (1.0, 0.020)], "glaze", sides, tint=dim(white, 0.85))
        p.lathe([(1.0, 0.020), (0.985, 0.0222), (0.955, 0.0214)], "chrome", sides, tint=gold)
        p.lathe([(0.955, 0.0214), (0.74, 0.0115), (0.70, 0.0072), (0.0005, 0.0068)], "glaze", sides, tint=white)
        p.lathe([(0.765, 0.0128), (0.750, 0.0121)], "chrome", sides, tint=gold)


def ham(p: Mesh) -> None:
    """Scored in lozenges, a clove in each crossing, glazed twice; the cut end shows it pink to the bone. Lies along x, its shank to -x, on z 0."""
    nu, nv = 22, 32
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.arange(nv) / nv)
    s = u.ravel()
    g = v.ravel() * 2 * math.pi
    x = -0.150 + 0.235 * s
    big = np.interp(s, (0, 0.05, 0.14, 0.3, 0.5, 0.72, 0.9, 1.0), (0.004, 0.018, 0.026, 0.048, 0.071, 0.084, 0.083, 0.077))
    k = 8
    a1, a2 = k * (g / (2 * math.pi)) + 5.2 * s, k * (g / (2 * math.pi)) - 5.2 * s
    cut = np.minimum(np.abs(a1 - np.round(a1)), np.abs(a2 - np.round(a2)))
    there = np.interp(s, (0.25, 0.4, 0.9, 0.97), (0, 1, 1, 0))
    r = big * (1 + 0.03 * np.sin(2 * g + 1)) + 0.0032 * there * (np.clip(cut / 0.22, 0, 1) - 0.6)
    pts = np.c_[x, r * np.cos(g) * 1.02, 0.076 + 0.014 * s + r * np.sin(g) * 0.93]
    pts[:, 2] = np.maximum(pts[:, 2], 0.0005)
    deep, lit = np.array(srgb("#4a1c0a", "glaze")[:3]), np.array(srgb("#a4501c", "glaze")[:3])
    e = np.clip(cut / 0.2, 0, 1) * there + 0.55 * (1 - there)
    ink = deep + (lit - deep) * e[:, None] * (0.85 + 0.25 * np.sin(g))[:, None]
    n = nu + 1
    p.add(pts, [(j * n + i, j * n + i + 1, ((j + 1) % nv) * n + i + 1, ((j + 1) % nv) * n + i)[::-1] for j in range(nv) for i in range(nu)], "glaze", np.c_[np.clip(ink, 0, 1), 0 * s], smooth=True)
    end = pts.reshape(nv, n, 3)[:, -1]
    slice_(p, end, (1, 0, 0))
    own = np.random.default_rng(8)
    for i in range(-14, 22):
        for j in range(-14, 22):  # where a1 = i and a2 = j
            q, ss = (i + j) / 2 / k, (i - j) / 10.4
            if not (0.36 < ss < 0.95 and 0 <= q < 1) or math.sin(q * 2 * math.pi) < -0.55:
                continue
            f = int(np.argmin(np.abs(s - ss) * 3 + np.abs((v.ravel() - q + 0.5) % 1 - 0.5)))
            way = np.array([0.0, math.cos(q * 2 * math.pi), math.sin(q * 2 * math.pi)])
            c = np.array([x[f], 0, 0.076 + 0.014 * s[f]]) + way * (r[f] + 0.0012) * (1, 1.02, 0.93)
            ball(p, c, 0.0032 * float(own.uniform(0.85, 1.15)), "paint", srgb("#1e0e06"), 5, 2)
    # Two slices have fallen, the second onto the first and that onto the rim
    for x, tilt, z, k_ in ((0.094, 79.5, 0.0065, 0.90), (0.131, 80.5, 0.0045, 0.86)):
        with at(p, (x, 0, z), 0, roll=tilt):
            o = (end - (end[:, 0].mean(), 0, end[:, 2].min())) * (0, k_, k_)
            o = o[::2]
            t = 0.006
            loops(p, [o - (t / 2, 0, 0), o + (t / 2, 0, 0)], "glaze", srgb("#8a4018", "glaze"))
            slice_(p, o + (t / 2, 0, 0), (1, 0, 0))
            slice_(p, o - (t / 2, 0, 0), (-1, 0, 0))


def slice_(p: Mesh, rim: np.ndarray, way: Sequence[float]) -> None:
    """What the knife laid bare: a line of fat, pink that is darker by the bone, the bone."""
    c = rim.mean(0)
    bone = c + (0, 0.012, 0.008)
    fat, pink, deep = srgb("#e6cfae", "glaze"), srgb("#d8887c", "glaze"), srgb("#c46c62", "glaze")
    rings = [rim, c + (rim - c) * 0.925, c + (rim - c) * 0.90, bone + (rim - c) * 0.36, bone + (rim - c) * 0.13]
    tone = [fat, fat, pink, deep, deep]
    turn = way[0] * np.cross(rim[1] - rim[0], c - rim[0])[0] > 0
    n = len(rim)
    v, t = np.vstack(rings), np.repeat(np.array(tone), n, 0)
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(4) for i in range(n)]
    p.add(v, f if turn else [q[::-1] for q in f], "glaze", t)
    q = rings[-1]
    p.poly(q if turn else q[::-1], "glaze", srgb("#e6dcc0", "glaze"))


CAKE = (-0.585, 0.085)


def wedge(p: Mesh, r0: float, r1: float, a0: float, a1: float, z0: float, arc: int, gap: float = 0.0011) -> None:
    """One piece of the cake: white outside, two layers of chocolate with cream between, cut with a wet knife."""
    white, dark, cream = srgb("#e6d6ac", "trim"), srgb("#3a1c0e", "paint"), srgb("#d8caa8", "trim")
    top, e = 0.082, 0.0045
    ring = lambda r, z, g=0.0: np.array([(r * math.cos(t), r * math.sin(t), z0 + z) for t in np.linspace(a0 + (gap + g) / r, a1 - (gap + g) / r, arc + 1)])
    rows = [ring(r1, 0.0), ring(r1, top * 0.34), ring(r1, top * 0.68), ring(r1, top - e), ring(r1 - e, top)]
    for q in rows[:4]:  # drawn round with a knife, in ridges
        q[:, :2] *= (1 + 0.010 * np.sin(np.arctan2(q[:, 1], q[:, 0]) * 23 + q[:, 2] * 90) * np.sin(q[:, 2] * 60 + a0 * 5))[:, None]
    m = arc + 1
    p.add(np.vstack(rows), [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(4) for i in range(arc)], "trim", white, smooth=True)
    inner = ring(r0, top)[::-1] if r0 > 0.01 else np.array([(gap * 2 * math.cos((a0 + a1) / 2), gap * 2 * math.sin((a0 + a1) / 2), z0 + top)])
    p.poly([*rows[-1], *inner], "trim", white)
    for s in (0, -1):
        o, i_ = ring(r1, 0)[s], (ring(r0, 0)[s] if r0 > 0.01 else np.array([*inner[0][:2], z0]))
        for h0, h1, mat, dye in ((0.0, 0.035, "paint", dark), (0.035, 0.041, "trim", cream), (0.041, 0.075, "paint", dark), (0.075, top, "trim", white)):
            q = [o + (0, 0, h0), i_ + (0, 0, h0), i_ + (0, 0, h1), o + (0, 0, h1)]
            p.poly(q[::-1] if s == 0 else q, mat, dye)


def cake(a: Asset) -> None:
    """Nineteen pieces round a heart nobody has touched, a candle on each, blown out this moment. One piece has been taken out."""
    p = a.near
    glassy = srgb("#d6d2c4", "glaze")
    p.lathe([(0.075, 0.0), (0.073, 0.006), (0.040, 0.020), (0.022, 0.040), (0.020, 0.062), (0.040, 0.078), (0.155, 0.084)], "glaze", 32, tint=dim(glassy, 0.9))
    p.lathe([(0.155, 0.084), (0.162, 0.092), (0.159, 0.0935), (0.150, 0.0885), (0.0005, 0.088)], "glaze", 32, tint=glassy)
    r1, r0, z, n = 0.137, 0.066, 0.088, 19
    own = np.random.default_rng(19)
    gone = 5
    for i in range(n):
        a0, a1 = i / n * 2 * math.pi, (i + 1) / n * 2 * math.pi
        if i != gone:
            piece_of_it(p, r0, r1, a0, a1, z, i, own)
    p.lathe([(r0 - 0.0008, z), (r0 - 0.0008, z + 0.079), (r0 - 0.0035, z + 0.082), (0.0005, z + 0.082)], "trim", 28, tint=srgb("#e6d6ac", "trim"))
    m = (gone + 0.5) / n * 2 * math.pi
    for k in range(5):  # what stayed on the stand where it was
        q, e = float(own.uniform(0.075, 0.13)), m + float(own.normal(0, 0.05))
        ball(p, (q * math.cos(e), q * math.sin(e), z + 0.002), float(own.uniform(0.0015, 0.0035)), "paint", srgb("#3a1c0e"), 6, 3, 0.7)
    with at(p, (0.020, -0.146, z + 0.0065), 97):  # the server laid across the rim
        silver = srgb("#b7b2a6", "chrome")
        blade = [(-0.016, -0.055, 0), (0.016, -0.055, 0), (0.021, 0.035, 0), (0.0, 0.05, 0), (-0.021, 0.035, 0)]
        p.poly(blade, "chrome", silver)
        loft(p, [(0, -0.050, 0), (0, -0.066, 0.006), (0, -0.085, 0.010), (0, -0.130, 0.008), (0, -0.172, 0.002)], [0.006, 0.005, 0.005, 0.009, 0.007], [0.003, 0.003, 0.003, 0.005, 0.004], "chrome", silver, (0, 0, 1), 8, 2)


WAX = ("#c8322c", "#e0d6c0", "#3a7a4c")
SERVED = (-0.505, 0.330)
"""The plate with the one piece somebody was about to have."""


def piece_of_it(p: Mesh, r0: float, r1: float, a0: float, a1: float, z: float, i: int, own: np.random.Generator) -> None:
    wedge(p, r0, r1, a0, a1, z, 3)
    m, q = (a0 + a1) / 2, 0.110
    c = np.array((q * math.cos(m), q * math.sin(m), z + 0.080))
    p.lathe([(0.0088, z + 0.0815), (0.0072, z + 0.0865), (0.0025, z + 0.0888)], "trim", 9, (*c[:2], 0), srgb("#ead9ae", "trim"))
    top = c + (*own.normal(0, 0.0016, 2), 0.044 + 0.004 * float(own.uniform(-1, 1)))
    p.tube([c, top], [0.0029, 0.0027], "plastic", 8, srgb(WAX[i % 3], "plastic"))
    p.tube([top, top + (0.0006, 0, 0.0045), top + (0.0022, 0.0004, 0.0068)], 0.0006, "plastic", 3, BLACK, caps=False)


def served(a: Asset) -> None:
    """One piece on a plate, its candle still in it, for somebody who was called away. Leave the room and come back: it has been eaten, the fork lies on the plate."""
    p, own = a.near, np.random.default_rng(5)
    plate(p, 0.078, dim(CREAM, 1 / 3), dim(RED, 1 / 3), 26)
    half = math.pi / 19
    with at(p, (-0.1015, 0, 0.0090)):
        piece_of_it(p, 0.066, 0.137, -half, half, 0.0, 0, own)
    for k in range(6):
        ball(p, (-0.022 + 0.009 * k, -0.031 + 0.0028 * math.sin(k * 2.2), 0.0088), 0.0013 + 0.0005 * (k % 3), "paint", srgb("#3a1c0e"), 6, 3, 0.8)
    with at(p, (0.004, 0.0455, 0.0212), -87):
        fork(p)
    a.deed("cake", (L, F, R, B), on="leave")
    for name, does, lo, hi in (("slice", "goes", (-0.0385, -0.0250, 0.0076), (0.0385, 0.0250, 0.150)), ("crumbs", "comes", (-0.0275, -0.0365, 0.0067), (0.0275, -0.0255, 0.0125)), ("cake_fork", "comes", (-0.100, 0.0300, 0.0199), (0.100, 0.0610, 0.0330))):
        a.piece(name, [round(float(q), 4) for q in p.world(lo)], [round(float(q), 4) for q in p.world(hi)], does, "cake")


def stack(p: Mesh, n: int, r: float = 0.105, step: float = 0.0085, tint: Tint = CREAM, rim: Tint | None = None, seed: int = 0, seen: int = 7) -> None:
    """Plates on one another, none quite over the last. Of those far down only the outline."""
    own = np.random.default_rng(seed)
    if n - 1 > seen:
        low = n - 1 - seen
        p.lathe([(r * 0.62, 0.0), (r * 0.96, 0.012), (r * 0.96, 0.012 + low * step)], "glaze", 20, tint=dim(tint, 0.7))
    for i in range(max(0, n - 1 - seen), n):
        with at(p, (*own.normal(0, 0.0016, 2), i * step), roll=float(own.normal(0, 0.4))):
            if i == n - 1:
                plate(p, r, dim(tint, 1 / 3), dim(rim, 1 / 3) if rim else None, 24)
            else:
                p.lathe([(r * 0.70, 0.004), (r * 1.004, 0.0172), (r * 0.985, 0.0195)], "glaze", 20, tint=tint)


def fork(p: Mesh, tint: Tint = STEEL_C) -> None:
    """Lying, its tines to +y, 0.17 long."""
    loft(p, [(0, -0.085, 0.002), (0, -0.050, 0.003), (0, 0.0, 0.0045), (0, 0.030, 0.006), (0, 0.050, 0.0035)], [0.006, 0.0065, 0.0028, 0.0032, 0.0098], [0.002, 0.0022, 0.0026, 0.0022, 0.0015], "chrome", tint, (0, 0, 1), 6, 1)
    for x in (-0.0078, -0.0026, 0.0026, 0.0078):
        p.tube([(x, 0.048, 0.0035), (x, 0.066, 0.0034), (x * 0.95, 0.085, 0.0068)], [0.0015, 0.0013, 0.0005], "chrome", 4, tint, caps=False)


def grater(p: Mesh) -> None:
    """For nutmeg: a half round of tin on a flat back, punched through from behind, and what is left of the nut."""
    tin, n = srgb("#a5a398", "metal"), 9
    t = np.linspace(0, math.pi, n)
    r, long = 0.021, 0.115
    lie = np.array([(-r * math.cos(q), y, 0.003 + r * 0.85 * math.sin(q)) for y in (-long / 2, long / 2) for q in t])
    p.add(lie, [(i, n + i, n + i + 1, i + 1)[::-1] for i in range(n - 1)], "metal", tin, smooth=True)
    p.poly([(-r - 0.004, -long / 2 - 0.004, 0.003), (r + 0.004, -long / 2 - 0.004, 0.003), (r + 0.004, long / 2 + 0.03, 0.003), (-r - 0.004, long / 2 + 0.03, 0.003)], "metal", dim(tin, 0.85))
    for j in range(9):
        for q in np.linspace(0.5, math.pi - 0.5, 5):
            q += 0.13 * (j % 2)
            c = np.array((-r * math.cos(q), -long / 2 + 0.012 + 0.0112 * j, 0.003 + r * 0.85 * math.sin(q)))
            way = np.array((-math.cos(q), 0, math.sin(q)))
            side = np.array((math.sin(q), 0, math.cos(q)))
            o = [c + way * 0.0003 + side * 0.0021 * math.cos(w) + np.array((0, 1, 0)) * 0.0021 * math.sin(w) for w in np.arange(5) * 1.257]
            p.add(np.array([*o, c + way * 0.0014]), [(i, (i + 1) % 5, 5) for i in range(5)], "metal", np.vstack([np.tile(dim(tin, 0.35), (5, 1)), [dim(tin, 1.3)]]))
    p.tube(bend([(-0.012, long / 2 + 0.026, 0.004), (-0.010, long / 2 + 0.05, 0.004), (0.010, long / 2 + 0.05, 0.004), (0.012, long / 2 + 0.026, 0.004)], 4), 0.0018, "metal", 6, tin, caps=False)


def nutmeg(p: Mesh, x: float, y: float, half: bool = False) -> None:
    brown = srgb("#7a5230")
    if half:
        p.lathe([(0.0006, 0.0), (0.008, 0.002), (0.0112, 0.008), (0.0108, 0.0125)], "paint", 14, (x, y, 0), brown)
        disc(p, (x, y, 0.0125), 0.0108, "paint", srgb("#b08a5c"), 14)
        for i in range(5):
            quad_ = [(x + 0.009 * math.cos(q), y + 0.009 * math.sin(q), 0.0128) for q in (i * 1.257, i * 1.257 + 0.25, i * 1.257 + 0.7)]
            p.poly([quad_[0], quad_[1], (x, y, 0.0128)], "paint", srgb("#5e3618"))
    else:
        with at(p, (x, y, 0.0105), 30, pitch=80):
            ball(p, (0, 0, 0), 0.0108, "paint", brown, 14, 8, 1.25)


MAN = [(0.0, 0.052), (0.011, 0.050), (0.0165, 0.040), (0.0155, 0.030), (0.0095, 0.0235), (0.020, 0.0195), (0.036, 0.0215), (0.0415, 0.0135), (0.0345, 0.0065), (0.0175, 0.0045), (0.0165, -0.010), (0.0245, -0.034), (0.0225, -0.0455), (0.012, -0.046), (0.0, -0.0225)]


def gingerbread(p: Mesh, seed: int, buttons: int) -> None:
    """One man lying on his back; the smaller the baker, the more buttons."""
    own = np.random.default_rng(seed)
    o = np.array([*MAN, *[(-x, y) for x, y in MAN[1:-1][::-1]]])[::-1]
    o = (np.roll(o, 1, 0) + 5 * o + np.roll(o, -1, 0)) / 7 * (1 + own.normal(0, 0.012))
    brown = srgb("#8a4a20")
    c = np.array((0, 0.005))
    edge = np.roll(o, -1, 0) - np.roll(o, 1, 0)
    way = np.c_[edge[:, 1], -edge[:, 0]]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    loops(p, [raise_(o - way * 0.0012, 0.0), raise_(o, 0.0035), raise_(o - way * 0.0022, 0.0068)], "paint", [dim(brown, 0.7), dim(brown, 0.85), brown], cap=True)
    ice = srgb("#e8e0d0", "plastic")
    line = o - way * 0.0048
    m = len(line)
    v = np.vstack([raise_(line + way * 0.0009, 0.0071), raise_(line - way * 0.0009, 0.0071)])
    p.add(v, [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "plastic", ice)
    dyes = ("#c02a24", "#e0b030", "#2f7a48", "#d8d0c0", "#c8642a")
    for i in range(buttons):
        x, y = (0.0, 0.019 - 0.0058 * i) if buttons < 6 else (0.006 * math.sin(i * 2.4) + float(own.normal(0, 0.0012)), 0.021 - 0.036 * (i / buttons))
        p.lathe([(0.0026, 0.0066), (0.0022, 0.0084), (0.0003, 0.0092)], "plastic", 6, (x, y, 0), srgb(dyes[int(own.integers(5))], "plastic"))
    for s in (-1, 1):
        p.lathe([(0.0019, 0.0066), (0.0004, 0.0082)], "plastic", 6, (s * 0.0055 + c[0], 0.0405, 0), BLACK)
    q = np.linspace(-0.9, 0.9, 6)
    p.tube(np.c_[0.0075 * np.sin(q), 0.0400 - 0.0075 * np.cos(q), np.full(6, 0.0072)], 0.0008, "plastic", 4, ice, caps=False)


def glasses_round(p: Mesh, taken: list[tuple[float, float, float]]) -> list[tuple[float, float]]:
    """Twenty glasses, whose they are by their ribbons, where there was room; under each a crocheted round."""
    own = np.random.default_rng(77)
    set_ = (("party", "rocks", 0.45, "nog"), ("party", "coupe", 0.55, "ginger"), ("show", "cup", 0.6, "punch"), ("show", "wine", 0.3, "punch"), ("show", "rocks", 0.5, "whisky"), ("engineer", "tall", 0.45, "ginger"), ("icicles", "wine", 0.4, "wine"), ("icicles", "coupe", 0.25, "ginger"),
            ("kids", "rocks", 0.7, "punch"), ("kids", "cup", 0.8, "punch"), ("kids", "coupe", 0.3, "punch"), ("den", "tall", 0.35, "beer"), ("den", "wine", 0.5, "nog"), ("blue", "wine", 0.05, "wine"), ("blue", "wine", -1, "water"), ("ladder", "tall", 0.6, "cola"), ("couple", "tall", 0.7, "milk"), ("couple", "coupe", 0.4, "ginger"))
    out = []
    for i, (house, kind, full, drink) in enumerate(set_):
        r = {"cup": 0.052, "coupe": 0.050, "wine": 0.044}.get(kind, 0.045)
        for _ in range(4000):
            q, k = float(own.uniform(0, 2 * math.pi)), math.sqrt(float(own.uniform(0.12, 1)))
            x, y = (TA - 0.062) * k * math.cos(q), (TB - 0.062) * k * math.sin(q)
            if all(math.hypot(x - a, y - b) > r + c for a, b, c in taken):
                break
        else:
            continue
        taken.append((x, y, r))
        out.append((x, y))
        doily(p, 0.043, 0.0012, 1.0, 16)
        p.verts[-1] += p.frames[-1][:3, :3] @ np.array((x, y, 0))
        with at(p, (x, y, 0.0016), float(own.uniform(-70, 70)) + 180 * (y > 0)):
            glass(p, kind, house, full, drink, 16, film=False, ice=int(i in (4, 11, 15)), seed=i)
    return out


def table(a: Asset) -> None:
    """Oval, chrome and laminate under the cloth, one leaf in: since 1959 it has been as large as this once a year."""
    p = a.near
    with at(p, (TX, TY, 0)):
        cloth(p)
        a.solid_poly([(q[0], q[1]) for q in oval(TA, TB, 16, -0.03)], TZ)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube(bend([(sx * 0.50, sy * 0.26, TZ - 0.03), (sx * 0.53, sy * 0.285, TZ - 0.16), (sx * 0.63, sy * 0.37, 0.014)], 3), 0.0155, "chrome", 12, STEEL_C, caps=False)
                p.lathe([(0.019, 0), (0.0195, 0.024), (0.0158, 0.029)], "rubber", 12, (sx * 0.63, sy * 0.37, 0))
        with at(p, (0, 0, TZ)):
            with at(p, (*NOG, 0.0)):
                nog(p)
            with at(p, (*PUNCH, 0.0)):
                punch(p)
            with at(p, LADLE, 180), at(p, roll=-8):  # at the end of a swing
                ladle(p)
            x, y = PUNCH
            for i, (u, v, r) in enumerate(((0.0, 0.20, 0.007), (0.022, 0.215, 0.0035), (-0.016, 0.228, 0.0025))):  # what has dripped from the ladle
                p.poly([(x + u + dx, y + v + dy, 0.0006) for dx, dy in blob(0, 0, r, i, 10)], "cloth_plain", srgb("#8a2430", "cloth_plain"))
            with at(p, (0.560, -0.070, 0.0), 125):  # its cut side to the lamp and to the room
                china(p, 0.43, 0.29)
                with at(p, (-0.045, 0.0, 0.0085)):
                    ham(p)
                with at(p, (0.02, 0.112, 0.0215), 84):  # the carving knife across the rim
                    silver = srgb("#c4c2ba", "chrome")
                    blade = [(-0.011, -0.03), (0.011, -0.03), (0.0115, 0.12), (0.004, 0.165), (-0.011, 0.19)]
                    p.poly([(u, v, 0.002) for u, v in blade], "chrome", silver)
                    p.poly([(u, v, 0.0004) for u, v in blade[::-1]], "chrome", dim(silver, 0.8))
                    loft(p, [(0, -0.03, 0.0012), (0, -0.045, 0.0012), (0, -0.09, 0.001), (0, -0.145, 0.0)], [0.009, 0.0105, 0.009, 0.012], [0.012, 0.014, 0.013, 0.016], "walnut", (0.35, 0.3, 0.27, 0), (0, 0, 1), 10, 3)
            with at(p, (*CAKE, 0)):
                cake(a)
            with at(p, (*SERVED, 0.0006)):
                served(a)
            for x, y, n, s in ((-0.045, 0.335, 9, 1), (0.415, 0.315, 5, 4)):
                with at(p, (x, y, 0.0005)):
                    stack(p, n, 0.092, rim=RED, seed=s)
            for i in range(4):
                with at(p, (0.145 + 0.021 * i, 0.375 - 0.002 * i, 0.001 + 0.0012 * i), -12 + 7 * i + (5 if i == 3 else 0)):
                    fork(p)
            with at(p, (0.205, -0.115, 0.0005), 62):
                grater(p)
            nutmeg(p, 0.150, -0.075)
            nutmeg(p, 0.262, -0.165, True)
            with at(p, (0.12, -0.335, 0.0005)):  # the children's plate
                plate(p, 0.105, dim(CREAM, 1 / 3), dim(srgb("#2f6a45", "glaze"), 1 / 3), 26)
                for i, (x, y, z, q, tilt, n) in enumerate(((-0.030, 0.012, 0.012, 15, 0, 9), (0.036, 0.004, 0.012, -20, 0, 14), (0.002, -0.012, 0.0195, 78, 3, 11))):
                    with at(p, (x, y, z), q, pitch=tilt):
                        gingerbread(p, i, n)
            napkin(p, -0.315, 0.300, 0.001, 0.14, "#a32622", 2, 20)
            napkin(p, 0.655, 0.165, 0.001, 0.13, "#2f6a45", 5, 60)
            taken = [(*NOG, 0.160), (*PUNCH, 0.172), (PUNCH[0], PUNCH[1] + 0.21, 0.055), (0.517, -0.009, 0.155), (0.603, -0.130, 0.155), (*CAKE, 0.168), (*SERVED, 0.082), (-0.045, 0.335, 0.097), (0.415, 0.315, 0.097), (0.175, 0.375, 0.07), (0.205, 0.32, 0.05),
                     (0.205, -0.115, 0.055), (0.155, -0.10, 0.03), (0.25, -0.16, 0.035), (0.12, -0.335, 0.112), (-0.315, 0.300, 0.070), (0.655, 0.165, 0.07)]
            for k, x in enumerate((-0.560, -0.602)):  # two sherry glasses that almost touch
                taken.append((x, -0.215, 0.027))
                with at(p, (x, -0.215, 0.0006), 20 - 40 * k):
                    glass(p, "sherry", "candles", 0.5 - 0.1 * k, "sherry", 14, film=False, seed=k)
            glasses_round(p, taken)


def pendant(a: Asset) -> None:
    """Spun copper, wide as a hat of straw, white inside; it can be drawn down on its cord, and was pushed up to pour. A bowl of milk glass under the bulb."""
    p = a.near
    z = 1.66
    with at(p, (TX, TY, z)):
        out = lean_(rounded([(0.232, 0.0), (0.229, 0.008), (0.205, 0.030), (0.155, 0.068), (0.100, 0.103), (0.055, 0.130), (0.040, 0.142), (0.038, 0.165)], 3))
        p.lathe(out, "chrome", 40, tint=COPPER)
        p.lathe([(r - 0.0022, h - 0.001) for r, h in out[::-1]][3::2], "enamel", 40, tint=(0.62, 0.60, 0.55, 0))
        p.lathe([(0.2298, -0.001), (0.2335, 0.0015), (0.232, 0.004)], "chrome", 44, tint=dim(COPPER, 1.1))
        p.lathe([(0.038, 0.165), (0.043, 0.168), (0.043, 0.176), (0.020, 0.190), (0.0085, 0.205), (0.0085, 0.216)], "chrome", 24, tint=BRASS)
        p.lathe([(0.0005, 0.004), (0.052, 0.010), (0.096, 0.026), (0.118, 0.050), (0.121, 0.066)], "lit", 36, tint=glow("#ffd090", 3.6))  # the bowl
        for i in range(3):  # held by three arms
            q = i * 2.094 + 0.5
            p.tube([(0.120 * math.cos(q), 0.120 * math.sin(q), 0.062), (0.134 * math.cos(q), 0.134 * math.sin(q), 0.068), (0.150 * math.cos(q), 0.150 * math.sin(q), 0.0675)], 0.0028, "chrome", 6, BRASS, caps=False)
        p.lathe([(0.0005, -0.014), (0.0062, -0.012), (0.0085, -0.004), (0.005, 0.004)], "chrome", 14, tint=BRASS)
        top = CEIL - z
        t = np.linspace(0, 1, 26)  # a cord of two strands, twisted, on a spring in its cap
        for s in (0, math.pi):
            p.tube(np.c_[0.0026 * np.cos(t * 26 + s), 0.0026 * np.sin(t * 26 + s), 0.212 + (top - 0.326) * t], 0.0027, "cloth_plain", 5, srgb("#6a4a2c", "cloth_plain"), caps=False)
        p.lathe([(0.012, top - 0.118), (0.034, top - 0.108), (0.042, top - 0.075), (0.042, top - 0.045), (0.034, top - 0.030), (0.062, top - 0.012), (0.066, top)], "chrome", 28, tint=COPPER)
        a.lamp("ceiling", (0, 0, 0.012), 0.42, size=0.06, room="kitchen")


def lean_(prof: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    from things import lean
    return lean(prof, 0.0011)


# --- The open line
PHONE = (-2.55, 3.62, 1.40)
SHELF = -0.235
"""Top of the small shelf beside it, against the telephone's middle."""


def receiver(p: Mesh) -> None:
    """On its side, along x, its two cups toward -y, ear at the left, mouthpiece at the right; it lies on their rims, z 0 under them."""
    r = 0.0305
    with at(p, (0, 0, r)):
        s = np.linspace(-1, 1, 11)
        loft(p, np.c_[s * 0.084, 0.014 + 0.017 * (1 - s**2) ** 0.8, 0 * s], np.interp(np.abs(s), (0, 0.6, 1), (0.0125, 0.0135, 0.019)), np.interp(np.abs(s), (0, 0.6, 1), (0.021, 0.022, 0.026)), "plastic", RED, (0, 0, 1), 12, 1)
        for k in (-1, 1):
            with at(p, (k * 0.0835, 0.0, 0), pitch=90, yaw=-6 * k):
                p.lathe([(0.013, -0.024), (0.0245, -0.017), (r, -0.004), (r, 0.0085), (0.0288, 0.0135), (0.0235, 0.0142 if k > 0 else 0.0110), (0.0005, 0.0150 if k > 0 else 0.0075)], "plastic", 22, tint=RED)
                for i in range(7):
                    q = i * 1.047
                    c = (0.0095 * math.cos(q), 0.0095 * math.sin(q)) if i < 6 else (0, 0)
                    disc(p, (*c, 0.0152 if k > 0 else 0.0104), 0.0017, "plastic", (0.02, 0.012, 0.012, 0), 6)
        lilac, _ = tints("grandmother")
        t = np.arange(14) / 14 * 2 * math.pi
        mid = np.array((0.012, 0.0305, 0))
        ring = lambda x: mid + np.c_[np.full(14, x), 0.0115 * np.cos(t), 0.0137 * np.sin(t)]
        p.add(np.vstack([ring(-0.005), ring(0.005)]), [(i, (i + 1) % 14, 14 + (i + 1) % 14, 14 + i) for i in range(14)], "cloth_plain", lilac, smooth=True)
        with at(p, (0.012, 0.0178, 0.004)):
            bow(p, 0.021, lilac, lilac, 0.010, np.random.default_rng(4), 1.0)


def telephone(a: Asset) -> None:
    """Red, with a dial, on the wall since 1968. Nobody has hung it up: the receiver lies by itself on a crocheted round, a guest like the others, with her ribbon."""
    p = a.near
    with on(p, "E", *PHONE):
        o = lambda g, y: np.c_[(q := oblong(-0.072 + g, -0.108 + g, 0.072 - g, 0.108 - g, 0.026 - g * 0.5, 4))[:, 0], np.full(len(q), y), q[:, 1]]
        loops(p, [o(0.0, 0.0), o(0.0, -0.038), o(0.0035, -0.052), o(0.012, -0.060), o(0.020, -0.062)], "plastic", RED, cap=True)
        with at(p, (0, -0.062, -0.030), pitch=90):  # numbers under a wheel with ten holes
            p.lathe([(0.0505, 0.0), (0.0490, 0.0035), (0.0455, 0.0040), (0.0005, 0.0040)], "plastic", 32, tint=srgb("#ada690", "plastic"))
            p.lathe([(0.0440, 0.0044), (0.0440, 0.0070), (0.0425, 0.0080), (0.0005, 0.0080)], "plastic", 32, tint=dim(RED, 1.25))
            for i in range(10):
                q = math.radians(118 + 27.5 * i)
                c, d = 0.0338 * math.cos(q), 0.0338 * math.sin(q)
                disc(p, (c, d, 0.0083), 0.0068, "plastic", srgb("#a8a18c", "plastic"), 12)
                level(p, c - 0.0011, d - 0.0026, c + 0.0011, d + 0.0026, 0.0086, "plastic", BLACK)
            disc(p, (0, 0, 0.0084), 0.0185, "paper", (0.92, 0.88, 0.76, 0), 20)
            q = math.radians(-52)
            p.tube([(0.050 * math.cos(q), 0.050 * math.sin(q), 0.002), (0.046 * math.cos(q), 0.046 * math.sin(q), 0.0115), (0.032 * math.cos(q), 0.032 * math.sin(q), 0.0112)], 0.0018, "chrome", 6, STEEL_C)
        for x in (-0.021, 0.021):  # the fork it used to hang in, risen
            p.tube(bend([(x, -0.052, 0.066), (x * 1.1, -0.078, 0.070), (x * 1.25, -0.092, 0.084), (x * 1.3, -0.090, 0.099)], 3), [0.0088, 0.0082, 0.0076, 0.007, 0.0066, 0.0062, 0.006, 0.0058, 0.0056, 0.0045], "plastic", 10, dim(RED, 1.1))
        # Its shelf, two brackets under it, on it the round
        wood = dim(OAK, 1.05)
        x0, x1, deep, z = -0.505, -0.135, 0.165, SHELF
        line = [(x0, 0.0), *[(x0 + 0.05 + 0.05 * math.cos(q), -deep + 0.05 + 0.05 * math.sin(q)) for q in np.linspace(math.pi, 1.5 * math.pi, 6)], *[(x1 - 0.05 + 0.05 * math.cos(q), -deep + 0.05 + 0.05 * math.sin(q)) for q in np.linspace(1.5 * math.pi, 2 * math.pi, 6)], (x1, 0.0)]
        board(p, line, z - 0.018, z, "oak", wood)
        for x in (x0 + 0.06, x1 - 0.06):
            q = np.array([(0, -0.018), (-0.115, -0.018), (-0.112, -0.030), (-0.060, -0.045), (-0.022, -0.080), (-0.012, -0.118), (0, -0.120)])
            for s in (-1, 1):
                p.poly([(x + s * 0.008, y, z + h) for y, h in q][::s], "oak", wood)
            p.add(np.array([(x + s * 0.008, y, z + h) for s in (-1, 1) for y, h in q[1:]]), [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "oak", dim(wood, 0.8), smooth=True)
        with at(p, (-0.315, -0.082, z)):
            doily(p, 0.074, 0.0015, 1.72, 40)
            with at(p, (0.004, 0.0, 0.002), 4):
                receiver(p)
                end = p.world((0.1125, 0.016, 0.0225))
                a.sound("line", (0.0835, -0.02, 0.03))
        e = (np.linalg.inv(p.frames[-1]) @ np.r_[end, 1])[:3]
        zz = z + 0.0095
        way = bend([(-0.036, -0.030, -0.106), (-0.037, -0.034, -0.160), (-0.046, -0.044, -0.330), (-0.078, -0.052, -0.395), (-0.112, -0.060, -0.340), (-0.124, -0.068, -0.262), (-0.138, -0.078, zz + 0.0035), (-0.168, -0.080, zz), (e[0] + 0.012, e[1] - 0.004, zz + 0.002), tuple(e)], 5)
        p.tube(coil(34, 0.0066, way, 6), 0.0021, "plastic", 3, dim(RED, 0.95), caps=False)
        for q, d in (((-0.036, -0.030, -0.100), (0, 0, -0.016)), (tuple(e - (0.004, 0, 0)), (0.013, 0, 0))):
            p.tube([q, np.array(q) + d], [0.0052, 0.0036], "plastic", 9, dim(RED, 0.8))
        # A pad on a nail, a pencil on a string; nineteen strokes on it
        with at(p, (0.165, 0, 0.01), roll=1.5):
            for i in range(3):
                p.grid(lambda u, v, i=i: np.c_[(u - 0.5) * 0.082, -0.0022 * (3 - i) - (0.012 - 0.003 * i) * (1 - v) ** 3 * (0.6 + 0.4 * u), (v - 0.93) * 0.125], 2, 5 if i == 0 else 2, "paper", (0.95, 0.91, 0.78, 0))
            soft(p, (-0.043, -0.011, 0.001), (0.043, 0, 0.012), 0.003, "metal", srgb("#6d6a62", "metal"), "k")
            pen = srgb("#2a2c40", "paper")
            for i in range(19):
                g, k = divmod(i, 5)
                x, h = -0.030 + 0.034 * (g % 2) + 0.0052 * k, -0.034 - 0.033 * (g // 2)
                y = -0.0072 - 0.012 * ((-h + 0.012) / 0.125) ** 3
                b = [(x, h - 0.010), (x + 0.0012, h - 0.010), (x + 0.0018, h + 0.010), (x + 0.0006, h + 0.010)] if k < 4 else [(x - 0.024, h - 0.008), (x - 0.0232, h - 0.0092), (x + 0.002, h + 0.008), (x + 0.0012, h + 0.0092)]
                p.poly([(u, y, v) for u, v in b], "paper", pen)
            with at(p, (0, -0.011, 0.006), pitch=90):
                p.lathe([(0.0035, 0), (0.0035, 0.002), (0.0005, 0.003)], "chrome", 9, tint=STEEL_C)
            p.tube(bend([(0.002, -0.013, 0.006), (0.030, -0.016, -0.03), (0.050, -0.012, -0.12), (0.052, -0.010, -0.170)], 4), 0.0009, "cloth_plain", 4, srgb("#a8a08a", "cloth_plain"), caps=False)
            p.tube([(0.052, -0.010, -0.168), (0.053, -0.008, -0.278), (0.0532, -0.0078, -0.292)], [0.0036, 0.0036, 0.0006], "plastic", 6, srgb("#b8902c", "plastic"))
        headset(p, -0.315, 0.225)


def headset(p: Mesh, x: float, z: float) -> None:
    """Behind glass, on green baize: what she wore for eleven years. A band of steel, one earpiece, the horn that hung before her mouth, the cord with its brass plug."""
    with at(p, (x, 0, z), roll=-0.7):
        w, h, d = 0.285, 0.330, 0.045
        moulding(p, w, h, 0.022, d, "walnut", (0.6, 0.55, 0.5, 0.05))
        quad(p, -w / 2 + 0.02, -h / 2 + 0.02, w / 2 - 0.02, h / 2 - 0.02, "wool", srgb("#2f4a38", "wool"), -0.002)
        black, y = srgb("#17130f", "plastic"), -0.020
        t = np.linspace(-0.55, math.pi + 0.35, 17)
        band = np.c_[-0.012 + 0.066 * np.cos(t), np.full(17, y + 0.006), 0.062 + 0.066 * np.sin(t)]
        loft(p, band, [0.0045] * 17, [0.0016] * 17, "chrome", STEEL_C, (0, -1, 0), 6, 1)
        with at(p, tuple(band[0]), pitch=90):  # over the ear
            p.lathe([(0.021, -0.006), (0.0245, 0.0), (0.0245, 0.009), (0.018, 0.0125), (0.0095, 0.0095), (0.0005, 0.0085)], "plastic", 22, tint=black)
        with at(p, tuple(band[-1]), 0, pitch=90):  # a pad on the other side
            p.lathe([(0.013, -0.002), (0.0135, 0.004), (0.0005, 0.0062)], "rubber", 14)
        chest = [(-0.032, y + 0.012, -0.088), (0.030, y + 0.012, -0.088), (0.022, y + 0.012, -0.122), (-0.024, y + 0.012, -0.122)]
        p.poly(chest[::-1], "chrome", dim(STEEL_C, 0.8))
        way = bend([(0.0, y + 0.004, -0.100), (-0.004, y - 0.004, -0.076), (-0.018, y - 0.007, -0.052), (-0.038, y - 0.008, -0.040)], 4)
        p.tube(way, np.interp(np.linspace(0, 1, len(way)), (0, 0.5, 0.75, 1), (0.0075, 0.0065, 0.0085, 0.0175)), "plastic", 14, black)
        cord = bend([(band[0][0], y, band[0][2] - 0.02), (0.062, y, 0.0), (0.058, y, -0.055), (0.036, y, -0.070), (0.060, y, -0.090), (0.078, y, -0.060), (0.092, y + 0.004, -0.030), (0.0945, y + 0.004, 0.010)], 4)
        p.tube(cord, 0.0024, "cloth_plain", 5, srgb("#5a3a24", "cloth_plain"), caps=False)
        with at(p, (0.0948, y + 0.004, 0.008)):
            p.lathe([(0.0045, 0.0), (0.0068, 0.004), (0.0068, 0.036), (0.0052, 0.040), (0.0032, 0.041), (0.0032, 0.062), (0.0024, 0.064), (0.0034, 0.068), (0.0005, 0.073)], "chrome", 12, tint=BRASS)


# --- Between the halves
def foiled(p: Mesh) -> None:
    """A dinner put by: a good plate, foil pinched down round it, a ribbon across and a bow. It is ready to be carried over."""
    plate(p, 0.128, dim(CREAM, 1 / 3), None, 28)
    prof = np.array([(0.126, 0.0140), (0.1375, 0.0140), (0.1405, 0.0195), (0.1345, 0.0235), (0.124, 0.0265), (0.113, 0.0345), (0.100, 0.0470), (0.085, 0.0560), (0.067, 0.0625), (0.047, 0.0670), (0.024, 0.0700)])
    own, k = np.random.default_rng(12), 54
    v = []
    for j, (r, z) in enumerate(prof):
        for i in range(k):
            q = (i + 0.5 * (j % 2) + 0.3 * float(own.uniform(-1, 1)) * (j > 3)) / k * 2 * math.pi
            hill = (0.007 * math.sin(q * 2 + 1) + 0.005 * math.sin(q * 3 + 2)) * (j > 4)
            ray = 0.0034 * (1 if i % 2 else -1) * math.exp(-((j - 3) ** 2) / 3) * (0.6 + 0.4 * math.sin(i * 1.7))  # pinched together under the rim: creases run in from there
            v.append(((r + ray + hill) * math.cos(q), (r + ray + hill) * math.sin(q), z + abs(ray) * 0.8 + float(own.uniform(-1, 1)) * 0.0015 * (j > 3) + hill * 0.7))
    f = []
    for j in range(len(prof) - 1):
        for i in range(k):
            a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i
            f += [(a, b, d), (b, c, d)] if j % 2 == 0 else [(a, b, c), (a, c, d)]
    f.append(tuple(range((len(prof) - 1) * k, len(prof) * k)))
    p.add(np.array(v), f, "chrome", (0.55, 0.55, 0.56, 0))
    lilac, _ = tints("grandmother")
    for turn in (25, 115):
        with at(p, (0, 0, 0), turn):
            s = np.r_[prof[:, 0], 0.0, -prof[::-1, 0]]
            z = np.r_[prof[:, 1], 0.071, prof[::-1, 1]] + 0.0055
            s = np.where(np.abs(s) > 0.12, s * 1.025, s)
            m = len(s)
            q = np.array([(x, y, h) for y in (-0.0075, 0.0075) for x, h in zip(s, z, strict=True)])
            p.add(q, [(i, i + 1, m + i + 1, m + i)[::-1] for i in range(m - 1)], "cloth_plain", lilac, smooth=True)
    with at(p, (0, 0, 0.079), 70, pitch=-78):
        bow(p, 0.042, lilac, lilac, 0.015, np.random.default_rng(9), 1.5)


def between(a: Asset) -> None:
    """On the peninsula: his carrier with the bottles of nog, an empty one beside it, a cork, a wet ring; the plate for next door; and under the cupboards the little lamp that was left on for whoever fetches it."""
    p = a.near
    h = HIGH
    with at(p, (-5.42, 4.17, h + 0.0006), 5):
        wire_carrier(p, 4, 2)
        for i, (x, y, full) in enumerate(((-1.5, -0.5, 0.86), (-0.5, -0.5, 0.86), (0.5, -0.5, 0.84), (1.5, -0.5, 0.86), (-1.5, 0.5, 0.86), (-0.5, 0.5, 0.85), (1.5, 0.5, 0.86))):
            with at(p, (x * 0.098, y * 0.098, 0.009)):
                milk_bottle(p, full, sides=10 if y > 0 else 16)
    with at(p, (-4.98, 4.02, h + 0.0006)):
        milk_bottle(p, 0.12, cap=False, sides=16)
    ring(p, -4.86, 4.27, h + 0.0006)
    with at(p, (-4.80, 4.05, h + 0.0118), 35, pitch=90):
        p.lathe([(0.0098, 0.0), (0.0112, 0.002), (0.0108, 0.038), (0.0098, 0.040), (0.0005, 0.040)], "wool", 12, tint=srgb("#a8825a", "wool"))
        disc(p, (0, 0, 0.0402), 0.0095, "cloth_plain", srgb("#6a2030", "cloth_plain"), 12)
    p.poly([(x, y, h + 0.0008) for x, y in blob(-4.815, 3.99, 0.006, 3, 10)], "glaze", srgb("#6a1420", "glaze"))
    with at(p, (-4.24, 4.155, h + 0.0006)):
        doily(p, 0.165, 0.0012, 1.0, 44)
        with at(p, (0, 0, 0.0018)):
            foiled(p)
    for i, (x, y, kind, house, full, drink) in enumerate(((-4.66, 4.20, "coupe", "icicles", 0.3, "ginger"), (-4.56, 4.03, "rocks", "show", 0.15, "whisky"), (-4.60, 4.33, "cup", "kids", 0.5, "punch"))):
        with at(p, (x, y, h + 0.0006), 50 * i + 20):
            glass(p, kind, house, full, drink, 16, film=False, seed=30 + i)
    # A lamp of tin under the cupboards, its tube warm
    y0, y1 = P0 + 0.135, P1 - 0.135
    with at(p, (-4.52, (y0 + y1) / 2 + 0.05, UNDER)):
        tin = srgb("#b8b2a0", "enamel")
        soft(p, (-0.165, -0.030, -0.022), (0.165, 0.030, 0.0), 0.005, "enamel", tin, "t")
        p.tube([(-0.135, 0, -0.030), (-0.128, 0, -0.0305), (0.128, 0, -0.0305), (0.135, 0, -0.030)], [0.004, 0.0105, 0.0105, 0.004], "lit", 14, glow("#ffcf90", 4.2), caps=False)
        for s in (-1, 1):
            p.box((s * 0.143 - 0.007, -0.012, -0.042), (s * 0.143 + 0.007, 0.012, -0.022), "plastic", srgb("#3a2c20", "plastic"), skip="t")
        a.lamp("ceiling", (0, 0, -0.048), 0.08, size=0.04, room="kitchen")
    # Alone on the round shelf at eye height, clean, upside down: it is kept for next door
    with at(p, (-4.105, 4.15, UNDER + 0.0186)):
        doily(p, 0.055, 0.0012, 1.0, 22)
        with at(p, (0, 0, 0.0850 + 0.002), 0, pitch=180):
            glass(p, "rocks", None, -1, "water", 22)
        with at(p, (0, 0, 0.002)):
            tied(p, 0.0376, 0.048, "dark", 3, size=0.021)


def ring(p: Mesh, x: float, y: float, z: float, r: float = 0.041) -> None:
    """Where something wet stood."""
    t = np.linspace(0.4, 6.1, 33)
    v = np.vstack([np.c_[x + q * np.cos(t), y + q * np.sin(t), np.full(33, z)] for q in (r - 0.0018, r + 0.0016)])
    p.add(v, [(i, 33 + i, 34 + i, 1 + i) for i in range(32)], "glaze", srgb("#94886c", "glaze"))


def dishes_up(p: Mesh) -> None:
    """In the cupboard nobody shut: plates in a pile with a hole in the row where the others stood, cups on hooks."""
    w = (END - L) / 4
    x0, y0 = L + w, P0 + 0.135
    with at(p, (x0 + 0.17, y0 + 0.17, UNDER + 0.026)):
        stack(p, 5, 0.105, rim=RED, seed=9)
    for i, x in enumerate((0.36, 0.45)):
        with at(p, (x0 + x, y0 + 0.13 + 0.07 * i, UNDER + 0.026), 40 * i):
            glass(p, "rocks", None, -1, "water", 14)
    for i in range(4):
        with at(p, (x0 + 0.10 + 0.115 * i, y0 + 0.14 + 0.02 * (i % 2), UNDER + 0.026 + 0.307), 50 + 25 * i):
            p.lathe([(0.027, 0.0), (0.040, 0.030), (0.0425, 0.066), (0.0400, 0.066), (0.034, 0.030)], "glaze", 14, tint=CREAM)


# --- The back half
PAN = (L + 0.48, sum(STOVE) / 2 + 0.18, HIGH + 0.004 + 0.0178)


def pan(a: Asset) -> None:
    """Cranberries, off the heat this second and still steaming; the lid was set down on its edge against it so quickly that it rings."""
    p = a.near
    with at(p, PAN):
        p.lathe([(0.0005, 0.0), (0.080, 0.0), (0.0865, 0.005), (0.0880, 0.020)], "chrome", 32, tint=COPPER)
        p.lathe([(0.0880, 0.020), (0.0880, 0.092), (0.0915, 0.0955), (0.0885, 0.0965), (0.0855, 0.092), (0.0855, 0.060)], "chrome", 32, tint=STEEL_C)
        red = srgb("#6e101a", "glaze")
        p.lathe([(0.0855, 0.0655), (0.0835, 0.0640), (0.0005, 0.0645)], "glaze", 32, tint=red)
        own = np.random.default_rng(14)
        for i in range(16):
            r, q = 0.076 * math.sqrt((i + 0.5) / 16), i * 2.4
            p.lathe([(0.0068, -0.001), (0.0055, 0.0036), (0.0005, 0.0058)], "glaze", 9, (r * math.cos(q), r * math.sin(q), 0.0640), dim(red, float(own.uniform(0.9, 1.7))))
        with at(p, (0, 0, 0), -38):
            loft(p, [(0.086, 0, 0.078), (0.105, 0, 0.082), (0.150, 0, 0.090), (0.215, 0, 0.096), (0.262, 0, 0.096)], [0.010, 0.008, 0.0095, 0.0125, 0.010], [0.004, 0.006, 0.014, 0.017, 0.014], "plastic", BLACK, (0, 0, 1), 10, 3)
        STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.0665))])
        lean_back = math.radians(15)
        with at(p, (0, 0, -0.0178), 34), aimed(p, (0.102 - 0.090 * math.sin(lean_back), 0, 0.0905 * math.cos(lean_back)), (math.cos(lean_back), 0, math.sin(lean_back))):
            lid(p)


def lid(p: Mesh) -> None:
    """Its foot on z 0, its knob toward +z."""
    p.lathe([(0.0850, 0.0010), (0.0900, 0.0), (0.0912, 0.0018), (0.0895, 0.0036), (0.0820, 0.0062), (0.060, 0.0165), (0.030, 0.0235), (0.012, 0.0250)], "chrome", 36, tint=STEEL_C)
    p.lathe([(0.0005, 0.0235), (0.030, 0.0222), (0.060, 0.0152), (0.0815, 0.0050), (0.0850, 0.0010)], "chrome", 36, tint=dim(STEEL_C, 0.85))
    p.lathe([(0.0085, 0.0245), (0.0070, 0.0300), (0.0105, 0.0350), (0.0185, 0.0400), (0.0190, 0.0450), (0.0150, 0.0480), (0.0005, 0.0490)], "plastic", 18, tint=BLACK)


def egg(p: Mesh, x: float, y: float, z: float, yaw: float = 0, lying: bool = False, tint: Tint = (0.86, 0.72, 0.58, 0)) -> None:
    with at(p, (x, y, z), yaw, pitch=82 if lying else 0):
        p.lathe([(0.0205, -0.010), (0.0218, 0.0), (0.0195, 0.013), (0.013, 0.0245), (0.006, 0.0305), (0.0005, 0.0325)], "trim", 14, tint=tint)


def shell(p: Mesh, seed: int, tint: Tint = (0.86, 0.72, 0.58, 0)) -> None:
    """Half an egg's shell, its edge as it broke."""
    own = np.random.default_rng(seed)
    n = 16
    t = np.arange(n) / n * 2 * math.pi
    jag = own.uniform(-0.003, 0.003, n)
    out = [np.c_[r * np.cos(t), r * np.sin(t), z + jag * e] for r, z, e in ((0.006, 0.0008, 0), (0.0145, 0.006, 0), (0.0202, 0.016, 0.3), (0.0216, 0.025, 1))]
    loops(p, out, "trim", tint, first=True)
    loops(p, [q * (0.95, 0.95, 1) + (0, 0, 0.0008) for q in out[::-1]], "trim", (0.95, 0.93, 0.88, 0), cap=True)


def eggs(p: Mesh) -> None:
    """One is broken into the bowl, for more nog; the half of its shell lies by it, the other in the sink."""
    with at(p, (-6.10, 5.18, HIGH + 0.0006)):
        jade = srgb("#7fa58c", "glaze")
        p.lathe([(0.045, 0.0), (0.050, 0.006), (0.078, 0.030), (0.099, 0.068), (0.110, 0.096), (0.1065, 0.0985), (0.101, 0.094)], "glaze", 30, tint=jade)
        p.lathe([(0.101, 0.094), (0.093, 0.068), (0.072, 0.030), (0.0005, 0.010)], "glaze", 30, tint=dim(jade, 1.15))
        p.poly([(x, y, 0.0165) for x, y in blob(0.004, 0.0, 0.048, 5, 22)], "glaze", srgb("#a8a07a", "glaze"))
        p.lathe([(0.0205, 0.0166), (0.0185, 0.0235), (0.0125, 0.0285), (0.0005, 0.0305)], "glaze", 20, (0.008, 0.006, 0), srgb("#d08a10", "glaze"))
        silver = STEEL_C  # a fork to beat it with, leaning
        with at(p, (-0.0225, -0.0176, 0.0635), -52, pitch=-30):  # tines beside the yolk, its handle on the rim; lower, or further out, it goes through the bowl
            fork(p, silver)
    with at(p, (-5.985, 5.36, HIGH + 0.0014), 20, roll=24):
        shell(p, 3)
    with at(p, (-6.20, 5.50, HIGH + 0.0006), 94):  # a carton for a dozen, seven left
        grey = srgb("#8f8a80", "wool")
        w, d = 0.30, 0.105
        o = lambda g, z: raise_(oblong(-w / 2 + g, -d / 2 + g, w / 2 - g, d / 2 - g, 0.012, 2), z)
        loops(p, [o(0.008, 0.0), o(0.0, 0.040), o(0.004, 0.042), o(0.006, 0.030)], "wool", [dim(grey, 0.8), grey, dim(grey, 1.1), dim(grey, 0.7)], cap=True)
        for i in range(12):
            x, y = -0.1225 + 0.049 * (i % 6), -0.024 + 0.048 * (i // 6)
            if i in (0, 1, 2, 6, 7, 3, 9):
                egg(p, x, y, 0.040, 30 * i, tint=(0.86, 0.72, 0.58, 0) if i % 3 else (0.9, 0.84, 0.76, 0))
            else:
                p.lathe([(0.0225, 0.0305), (0.0170, 0.0150), (0.0005, 0.0120)], "wool", 12, (x, y, 0), dim(grey, 0.7))
        p.grid(lambda u, v: np.c_[(u - 0.5) * w * (1 - 0.05 * v), d / 2 + 0.002 + 0.060 * v, 0.040 + 0.085 * v - 0.012 * np.cos(u * 2 * math.pi * 6) * np.sin(v * math.pi)], 12, 3, "wool", grey)
        p.grid(lambda u, v: np.c_[(0.5 - u) * w * (1 - 0.05 * v), d / 2 + 0.016 + 0.060 * v, 0.040 + 0.085 * v], 2, 1, "wool", dim(grey, 0.8))


def supper(p: Mesh) -> None:
    """Macaroni out of the oven, a third of it left, the spoon standing in it; a cloth under the dish. In the corner three tins with copper lids."""
    with at(p, (-6.13, 4.74, HIGH + 0.0006), 86):
        soft(p, (-0.19, -0.135, 0.0), (0.19, 0.135, 0.004), 0.002, "cloth_plain", srgb("#a83a2a", "cloth_plain"), "b")
        o = lambda g, z: raise_(oblong(-0.160 + g, -0.105 + g, 0.160 - g, 0.105 - g, max(0.055 - g, 0.01), 5), z)
        loops(p, [o(0.018, 0.0045), o(0.004, 0.020), o(0.0, 0.058), o(-0.006, 0.062), o(-0.004, 0.065), o(0.006, 0.063), o(0.010, 0.030), o(0.018, 0.0125)], "glaze", srgb("#c8602c", "glaze"), cap=True)
        for s in (-1, 1):
            soft(p, (s * 0.178 - 0.016, -0.034, 0.050), (s * 0.178 + 0.016, 0.034, 0.062), 0.005, "glaze", srgb("#c8602c", "glaze"))
        own = np.random.default_rng(6)
        nu, nv = 15, 10
        x, y = np.meshgrid(np.linspace(-0.147, 0.147, nu), np.linspace(-0.092, 0.092, nv))
        full = 1 / (1 + np.exp(-(x + 0.02 + 0.5 * y) / 0.012))
        z = 0.013 + 0.034 * full + own.uniform(-0.0035, 0.0035, x.shape) * (0.4 + full)
        ink = np.array(srgb("#d8912c", "glaze")[:3]) * (0.55 + 0.45 * full + own.uniform(-0.12, 0.12, x.shape))[..., None]
        p.add(np.c_[x.ravel(), y.ravel(), z.ravel()], [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)], "glaze", np.c_[np.clip(ink, 0, 1).reshape(-1, 3), 0 * x.ravel()], smooth=True)
        loft(p, [(-0.050, 0.02, 0.026), (-0.075, 0.015, 0.048), (-0.120, 0.0, 0.082), (-0.190, -0.020, 0.125)], [0.022, 0.012, 0.0055, 0.0085], [0.006, 0.006, 0.006, 0.007], "oak", (0.6, 0.6, 0.58, 0), (0, 0, 1), 10, 3)
    for i, (r_, h) in enumerate(((0.066, 0.165), (0.057, 0.140), (0.049, 0.115))):
        with at(p, (-5.62 + 0.145 * i, 7.505, HIGH + 0.0006)):
            p.lathe([(r_ - 0.002, 0.0), (r_, 0.003), (r_, h)], "enamel", 26, tint=srgb("#d8cfb4", "enamel"))
            p.lathe([(r_ + 0.0015, h - 0.010), (r_ + 0.0015, h + 0.008), (r_ - 0.004, h + 0.012), (0.0005, h + 0.013)], "chrome", 26, tint=COPPER)
            p.lathe([(0.006, h + 0.012), (0.013, h + 0.022), (0.0005, h + 0.026)], "chrome", 12, tint=COPPER)


def radio(a: Asset) -> None:
    """Cream and red, of the year of the house, warm at its dial. When the music is in here it comes out of this."""
    p = a.near
    ivory, d = srgb("#ada58c", "plastic"), 0.135
    with at(p, (-6.215, 6.815, HIGH + 0.0006), 48):
        o = lambda g, y: np.c_[(q := oblong(-0.150 + g, 0.008 + g, 0.150 - g, 0.170 - g, max(0.030 - g, 0.004), 4))[:, 0], np.full(len(q), y), q[:, 1]]
        loops(p, [o(0.012, d / 2), o(0, d / 2 - 0.012), o(0, -d / 2 + 0.012), o(0.004, -d / 2 + 0.003), o(0.013, -d / 2)], "plastic", RED, cap=True, first=True)
        for x in (-0.115, 0.115):
            p.box((x - 0.012, -0.05, 0), (x + 0.012, 0.05, 0.010), "rubber", skip="bt")
        y = -d / 2
        quad(p, -0.128, 0.034, 0.010, 0.146, "cloth_plain", srgb("#a08858", "cloth_plain"), y - 0.0006)
        for i in range(9):
            soft(p, (-0.130, y - 0.0050, 0.036 + 0.0132 * i), (0.012, y, 0.0415 + 0.0132 * i), 0.0024, "plastic", ivory, "k")
        with at(p, (0.076, y, 0.096), pitch=90):
            p.lathe([(0.0555, 0.0), (0.0555, 0.004), (0.0520, 0.0062), (0.0475, 0.0035)], "chrome", 32, tint=BRASS)
            disc(p, (0, 0, 0.0036), 0.0475, "lit", glow("#ffb860", 0.30), 32)
            for i in range(11):
                q = math.radians(-120 + 24 * i)
                c, s = math.sin(q), math.cos(q)
                g = 0.034 if i % 5 else 0.030
                p.poly([(g * c + 0.0008 * s, g * s - 0.0008 * c, 0.0041), (0.041 * c + 0.0008 * s, 0.041 * s - 0.0008 * c, 0.0041), (0.041 * c - 0.0008 * s, 0.041 * s + 0.0008 * c, 0.0041), (g * c - 0.0008 * s, g * s + 0.0008 * c, 0.0041)], "plastic", BLACK)
            p.lathe([(0.0165, 0.0036), (0.0155, 0.016), (0.0135, 0.018), (0.0005, 0.018)], "plastic", 20, tint=ivory)
            p.box((-0.0010, 0.004, 0.0045), (0.0010, 0.044, 0.0060), "plastic", RED, skip="b")
        for x in (0.050, 0.102):
            with at(p, (x, y, 0.026), pitch=90):
                p.lathe([(0.0115, 0), (0.0105, 0.011), (0.0005, 0.0125)], "plastic", 14, tint=ivory)
        back = p.world((-0.08, d / 2, 0.03))
        a.sound("radio", (0, y, 0.09))
    outlet(p, "N", -6.02, B, 1.13)
    with on(p, "N", -6.02, B, 1.13):
        q = plugged(p, hue="#5a3a24")
    flex(p, [q, (-6.03, 7.585, 1.05), (-6.05, 7.56, 0.935), (-6.10, 7.42, HIGH + 0.0055), (-6.24, 7.16, HIGH + 0.0055), (-6.31, 7.02, HIGH + 0.012), back], "#5a3a24", floor=HIGH)


def washing_up(p: Mesh) -> None:
    """There is no machine for it: two towers of plates, forks, half a shell."""
    for x, y, n, r_, rim, s in ((-4.215, 7.285, 20, 0.105, RED, 3), (-3.80, 7.300, 15, 0.105, RED, 5)):
        with at(p, (x, y, HIGH - 0.152), roll=1.2 * (1 if s == 3 else -1)):
            stack(p, n, r_, 0.0118, rim=rim, seed=s, seen=4)
    with at(p, (-3.685, 7.195, HIGH - 0.150), 30, roll=-32):
        shell(p, 7)
    for i in range(3):
        with at(p, (-3.80 + 0.012 * i, 7.302, HIGH - 0.152 + 15 * 0.0118 + 0.010 + 0.0015 * i), 100 + 14 * i):
            fork(p)


def percolator(a: Asset) -> None:
    """For whoever has to walk home later: chrome, a glass knob on its lid; cups upside down on a cloth."""
    p = a.near
    with at(p, (-2.60, 7.36, HIGH + 0.0006), 205):
        p.lathe([(0.066, 0.0), (0.068, 0.010), (0.060, 0.018)], "plastic", 28, tint=BLACK)
        p.lathe(lean_(rounded([(0.060, 0.018), (0.076, 0.045), (0.078, 0.090), (0.066, 0.165), (0.056, 0.215), (0.058, 0.222), (0.050, 0.232), (0.022, 0.244), (0.010, 0.246)], 3)), "chrome", 32, tint=STEEL_C)
        p.lathe([(0.011, 0.246), (0.0145, 0.254), (0.0140, 0.268), (0.0085, 0.274), (0.0005, 0.275)], "glaze", 14, tint=srgb("#8a7a5c", "glaze"))
        loft(p, [(0.060, 0, 0.205), (0.092, 0, 0.208), (0.112, 0, 0.180), (0.112, 0, 0.110), (0.098, 0, 0.070), (0.076, 0, 0.066)], [0.008, 0.010, 0.0115, 0.0115, 0.009, 0.008], [0.008, 0.011, 0.012, 0.012, 0.010, 0.008], "plastic", BLACK, (0, 1, 0), 10, 3)
        p.tube(bend([(-0.066, 0, 0.120), (-0.088, 0, 0.138), (-0.104, 0, 0.178), (-0.120, 0, 0.204)], 3), [0.017, 0.0155, 0.014, 0.012, 0.0108, 0.010, 0.0095, 0.009, 0.0085, 0.0085], "chrome", 14, STEEL_C, caps=False)
        STEAM.append([*(round(float(q), 3) for q in p.world((-0.121, 0, 0.214))), 0.05])
    with at(p, (-2.98, 7.28, HIGH + 0.0006), 3):
        green = srgb("#5c8468", "cloth_plain")
        p.grid(lambda u, v: np.c_[(u - 0.5) * 0.36, (v - 0.5) * 0.27, 0.003 + 0.0015 * np.sin(u * 15) * np.sin(v * 11)], 5, 4, "cloth_plain", green)
        for i, (x, y) in enumerate(((-0.12, 0.06), (-0.02, 0.07), (0.09, 0.05), (-0.07, -0.05))):
            with at(p, (x, y, 0.071), 50 * i, pitch=180):
                p.lathe([(0.0005, 0.004), (0.026, 0.0), (0.029, 0.003), (0.040, 0.030), (0.0425, 0.066)], "glaze", 18, tint=CREAM)
                q = np.linspace(-1.25, 1.25, 6)
                p.tube(np.c_[0.036 + 0.021 * np.cos(q), 0 * q, 0.036 + 0.018 * np.sin(q)], 0.0034, "glaze", 7, CREAM, caps=False)


def on_the_fridge(p: Mesh) -> None:
    """The party as four children saw it, the youngest lowest. Until our own are on a sheet (out/v5/party/kitchen/prints: party_dance, party_table, party_drums, party_fire, in this order) others hang there, of the same shapes."""
    x0, f = FRIDGE + 0.02, B - 0.75
    own = np.random.default_rng(4)
    for name, x, z, w, h, turn, dye in (("rainbow_crayon", 0.40, 1.43, 0.270, 0.208, -2.5, "#a32622"), ("cat_crayon", 0.30, 0.985, 0.270, 0.208, 3, "#2f6a45"), ("flowers_crayon", 0.565, 0.950, 0.185, 0.240, -4, "#c8902c"), ("sleigh_crayon", 0.42, 0.685, 0.255, 0.196, 2, "#2a56b4")):
        with at(p, (x0 + x, f - 0.0012, z), roll=turn):
            lift = float(own.uniform(0.008, 0.016))
            covered(p, "prints", name, w, h, lambda u, v, w=w, h=h, lift=lift: np.c_[(u - 0.5) * w, -0.0004 - lift * (1 - v) ** 3 * (0.5 + u * 0.5), (v - 0.5) * h], 3, 4)
            with at(p, (0.004, -0.0006, h / 2 - 0.014), pitch=90):
                p.lathe([(0.0125, 0), (0.0120, 0.004), (0.0075, 0.0068), (0.0005, 0.0072)], "plastic", 14, tint=srgb(dye, "plastic"))


# --- Along the walls of the front half
def creamer(p: Mesh, house: str) -> None:
    """Half a pint, as he brought it to the doors, under the coloured cap of that house: from these she took the colours of her ribbons."""
    one, two = tints(house, "chrome")
    p.clear([(0.0005, 0.0), (0.0235, 0.0), (0.0255, 0.003), (0.0260, 0.010), (0.0260, 0.062), (0.0225, 0.078), (0.0150, 0.096), (0.0148, 0.104), (0.0165, 0.107), (0.0160, 0.114), (0.0125, 0.115)], 16)
    p.lathe([(0.0262, 0.0008), (0.0268, 0.0034)], "glaze", 13, tint=dim(RIM, 0.7))
    p.lathe([(0.0182, 0.1045), (0.0178, 0.1130), (0.0162, 0.1165)], "chrome", 13, tint=one)
    p.lathe([(0.0162, 0.1165), (0.0005, 0.1160)], "chrome", 13, tint=two)


def sideboard(a: Asset) -> None:
    """Oak, low, on turned feet, against the wall by the way to the hall: spare forks in a drawer that stands open. Over it a shelf, on it fourteen bottles as small as a hand."""
    p = a.near
    y0, y1, d, h = 0.30, 1.28, 0.42, 0.84
    with on(p, "E", R, 0):
        u0, u1 = -y1, -y0
        a.solid_box(u0, -d, u1, 0)
        tint = dim(OAK, 0.92)
        for x in (u0 + 0.05, u1 - 0.05):
            for y in (-d + 0.05, -0.05):
                p.lathe([(0.016, 0.0), (0.022, 0.018), (0.017, 0.040), (0.027, 0.075), (0.027, 0.10)], "oak", 14, (x, y, 0), tint)
        soft(p, (u0, -d, 0.10), (u1, -0.004, h - 0.024), 0.004, "oak", dim(tint, 0.85), "kbt")
        soft(p, (u0 - 0.018, -d - 0.020, h - 0.024), (u1 + 0.018, -0.002, h), 0.008, "oak", OAK, "k")
        m = (u0 + u1) / 2
        drawer(p, u0 + 0.02, 0.655, m - 0.006, 0.800, -d, 3)
        drawer(p, m + 0.006, 0.655, u1 - 0.02, 0.800, -d, 5, 0.13)
        door(p, u0 + 0.02, 0.125, m - 0.006, 0.640, -d, 1, 6)
        door(p, m + 0.006, 0.125, u1 - 0.02, 0.640, -d, -1, 8)
        for i in range(4):
            with at(p, (m + 0.10 + 0.034 * i, -d - 0.050, 0.6865 + 0.001 * (i % 2)), 178 + 5 * math.sin(i * 2)):
                fork(p, dim(STEEL_C, 0.9))
        with at(p, (u0 + 0.20, -0.21, h + 0.0005)):
            stack(p, 8, 0.092, rim=RED, seed=11, seen=3)
        for i in range(3):  # napkins, ironed, fanned out by a hand in passing
            with at(p, (u0 + 0.50, -0.20, h + 0.003 + 0.0042 * i), 4 + 9 * i):
                soft(p, (-0.062, -0.062, -0.002), (0.062, 0.062, 0.002), 0.0019, "cloth_plain", srgb(("#a32622", "#a32622", "#2f6a45")[i], "cloth_plain"), "b")
        for i, (x, y, kind, house, full) in enumerate(((u0 + 0.72, -0.28, "rocks", "den", 0.02), (u0 + 0.80, -0.17, "wine", "party", 0.3))):
            with at(p, (x, y, h + 0.0005), 40 * i - 20):
                glass(p, kind, house, full, "wine" if i else "punch", 16, film=False, seed=60 + i)
        z = 1.42
        soft(p, (u0, -0.115, z - 0.020), (u1, -0.001, z), 0.005, "oak", OAK, "k")
        for x in (u0 + 0.12, u1 - 0.12):
            p.poly([(x, 0, z - 0.02), (x, -0.09, z - 0.02), (x, -0.03, z - 0.075), (x, 0, z - 0.11)], "oak", tint)
            p.poly([(x + 0.016, 0, z - 0.02), (x + 0.016, -0.09, z - 0.02), (x + 0.016, -0.03, z - 0.075), (x + 0.016, 0, z - 0.11)][::-1], "oak", tint)
            p.add(np.array([(x + s, y, z + q) for s in (0, 0.016) for y, q in ((-0.09, -0.02), (-0.03, -0.075), (0, -0.11))]), [(0, 3, 4, 1)[::-1], (1, 4, 5, 2)[::-1]], "oak", dim(tint, 0.8))
        for i, house in enumerate(("candles", "dinner", "grandmother", "dark", "couple", "show", "engineer", "icicles", "party", "kids", "den", "blue", "ladder", "")):
            with at(p, (u0 + 0.045 + (u1 - u0 - 0.09) * i / 13 + 0.003 * math.sin(i * 4), -0.055 + 0.005 * math.sin(i * 2.7), z + 0.0005)):
                creamer(p, house)
        with at(p, (m, 0, 1.80), roll=0.8):
            framed(p, "prints", "cows", 0.36, None, "oak", border=0.03, mount=0.02)


def star_clock(a: Asset) -> None:
    """Brass rays round a dial, the fashion of the year they moved in."""
    p = a.near
    with on(p, "W", L, 0.74, 1.72):
        for i in range(24):
            q = i * math.pi / 12
            long = 0.215 if i % 2 == 0 else 0.150
            c, s = math.cos(q), math.sin(q)
            w = 0.0042
            v = [(0.07 * c - w * s, -0.010, 0.07 * s + w * c), (0.07 * c + w * s, -0.010, 0.07 * s - w * c), (long * c + w * 0.4 * s, -0.010, long * s - w * 0.4 * c), (long * c - w * 0.4 * s, -0.010, long * s + w * 0.4 * c), (0.07 * c, -0.0165, 0.07 * s), (long * c, -0.0125, long * s)]
            p.add(np.array(v), [(4, 1, 2, 5), (0, 4, 5, 3), (3, 5, 2)], "chrome", BRASS)
        with at(p, (0, -0.012, 0)):
            clock_face(p, 0.078, 11, 58, "#d8ccaa")
        with at(p, (0, 0, 0), pitch=90):
            p.lathe([(0.086, 0.0), (0.087, 0.0125)], "chrome", 30, tint=dim(BRASS, 0.8))
        a.sound("clock", (0, 0, 0))


def towel(p: Mesh, wide: float, front_: float, rear: float, r: float, dyes: tuple[str, str], seed: int = 0) -> None:
    """Thrown over a bar along x at the origin, of radius r: checked at its ends."""
    n = 9
    s = np.r_[np.linspace(-front_, 0, 7), np.linspace(0, math.pi * r, 6)[1:-1], np.linspace(0, rear, 5) + math.pi * r]
    rows = []
    for d in s:
        if d <= 0:
            y, z = -r, d
        elif d < math.pi * r:
            y, z = -r * math.cos(d / r), r * math.sin(d / r)
        else:
            y, z = r, -(d - math.pi * r)
        u = np.linspace(-0.5, 0.5, n)
        low = np.clip(-z / 0.25, 0, 1)
        rows.append(np.c_[u * wide * (1 - 0.10 * low) + 0.018 * low, y + (-1 if d <= 0 else 1) * 0.010 * low * (1 + np.sin(u * 15 + seed)), z + 0.015 * u * (d <= 0)])
    a, b = (srgb(c, "cloth_plain") for c in dyes)
    m = len(rows)
    way = np.array(rows)
    out = np.cross(np.gradient(way, axis=1), np.gradient(way, axis=0))
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    for off, turn in ((0.0016, 1), (-0.0016, -1)):
        v = (way + out * off).reshape(-1, 3)
        for dye, pick in ((a, lambda j: j not in (1, 2, m - 3)), (b, lambda j: j in (1, 2, m - 3))):
            p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[::turn] for j in range(m - 1) if pick(j) for i in range(n - 1)], "cloth_plain", dye, smooth=True)


def chairs(a: Asset) -> None:
    """Two of six. The others were carried next door, and one sees on the floor by which way."""
    p = a.near
    for x, y, yaw in ((-5.47, 1.52, 78), (-4.62, 0.575, 171)):
        with at(p, (x, y, 0), yaw):
            dinette(p)
            a.solid_box(-0.20, -0.20, 0.20, 0.24, 0.85)
            if yaw == 78:
                with at(p, (0.015, 0.2520, 0.8535), 2):
                    towel(p, 0.24, 0.30, 0.20, 0.0135, ("#c8c0a8", "#a32622"))
    dark = (0.31, 0.27, 0.21, 0.05)
    for k, (x, y, bend_) in enumerate(((-3.40, 1.52, 0.05), (-4.20, 2.02, 0.14))):  # two hind feet each, dragged to the hall
        for s in (-1, 1):
            q = bend([(x, y + s * 0.16, 0), (x + 0.45, y + s * 0.17 + bend_, 0), ((x - 1.9) / 2 + 0.3, 2.10 + s * 0.17 + 0.05 * k, 0), (-1.75, 1.98 + s * 0.18 + 0.03 * k, 0)], 5)
            d = np.gradient(q, axis=0)
            w = np.c_[-d[:, 1], d[:, 0], 0 * d[:, 0]] / np.linalg.norm(d, axis=1, keepdims=True) * 0.0034
            m = len(q)
            v = np.vstack([q - w, q + w]) + (0, 0, 0.0009 + 0.0002 * k)
            p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "linoleum", dark)


def held_back(p: Mesh, out: float, side: int, z0: float, z1: float, at_z: float, hue: Tint, seed: int = 0) -> None:
    """One curtain that hangs from a rod at y 0 and is caught back toward `out`, its outer edge; side: which way it reaches from there. Seen from both sides: the street has the other one."""
    k, n = 4, 33
    u = np.linspace(0, 1, n)
    zs = np.array([z1, z1 - 0.05, z1 - 0.28, (z1 + at_z) / 2 - 0.05, at_z + 0.16, at_z + 0.05, at_z, at_z - 0.05, at_z - 0.17, (at_z + z0) / 2 - 0.06, z0])
    wide = np.interp(zs, (z0, at_z - 0.17, at_z - 0.05, at_z, at_z + 0.05, at_z + 0.16, (z1 + at_z) / 2 - 0.05, z1 - 0.28, z1), (0.27, 0.20, 0.118, 0.100, 0.122, 0.205, 0.325, 0.385, 0.40))
    deep = np.interp(zs, (z0, at_z - 0.10, at_z, at_z + 0.12, z1), (0.026, 0.020, 0.013, 0.020, 0.016))
    rows = []
    for z, w, d in zip(zs, wide, deep, strict=True):
        low = np.clip((z1 - z) / (z1 - at_z), 0, 1)
        wave = np.sin(2 * math.pi * k * u + 0.7 * math.sin(low * 2 + seed) + 0.5 * np.sin(u * 7 + seed))
        x = out + side * (0.03 * low**2 * (z > at_z) + 0.03 * (z <= at_z) + w * u)
        rows.append(np.c_[x, -d * wave - 0.012 * low, np.full(n, z) - (0.05 * u * low if z > at_z else 0) + (0.012 * np.sin(u * 4 + seed) if z == z0 else 0)])
    v = np.array(rows)
    way = np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0))
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    m = len(rows)
    face = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(m - 1) for i in range(n - 1)]
    rest = np.array([(q * 0.7, z) for z in zs for q in u])
    turn = 1 if side > 0 else -1
    p.add((v - way * 0.0012 * turn).reshape(-1, 3), [q[::turn] for q in face], "curtain", hue, rest, True)
    half = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 2, j * n + i + 2) for j in range(m - 1) for i in range(0, n - 1, 2)]  # for the street
    p.add((v + way * 0.0016 * turn).reshape(-1, 3), [q[::-turn] for q in half], "curtain", hue, rest, True)
    t = np.arange(15) / 14 * 2 * math.pi  # the band that holds it, to a hook in the wall
    c = out + side * 0.082
    q = np.c_[c + 0.060 * np.cos(t), -0.012 + 0.026 * np.sin(t), at_z + 0.004 - side * 0.020 * np.cos(t)]
    for a_, b_, s_ in ((0.0, 0.026, 1),):
        ring = np.vstack([q + (0, 0, a_ - 0.013), q + (0, 0, b_ - 0.013)])
        p.add(ring, [(i, i + 1, 16 + i, 15 + i)[::s_] for i in range(14)], "curtain", dim(hue, 0.8), smooth=True)


def windows(p: Mesh) -> None:
    """Red cotton she sewed herself, held back: the whole street may see that the lamp is on."""
    hue = srgb("#a83a2a", "curtain")
    with at(p, (-4.55, F + 0.075, 0), 180):
        for s in (-1, 1):
            held_back(p, s * 1.19, -s, 0.80, 2.193, 1.26, hue, seed=s + 2)
        p.tube([(-1.23, 0, 2.20), (1.23, 0, 2.20)], 0.0105, "chrome", 12, BRASS)
        for s in (-1, 1):
            ball(p, (s * 1.24, 0, 2.20), 0.019, "chrome", BRASS, 14, 8)
            p.tube([(s * 1.19, 0, 2.20), (s * 1.19, 0.074, 2.20)], 0.005, "chrome", 8, BRASS, caps=False)
    n = 100  # a frill over the sink
    u = np.linspace(0, 1, n)
    x = -4.80 + 1.60 * u
    rows = []
    for z, deep in ((2.085, 0.006), (2.050, 0.006), (2.040, 0.010), (1.93, 0.016), (1.835, 0.022)):
        rows.append(np.c_[x, B - 0.062 - deep * np.sin(u * 2 * math.pi * 12 + 0.9 * np.sin(u * 17)), np.full(n, z + (0.006 * np.sin(u * 2 * math.pi * 12) if z < 1.9 else 0))])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[::-1] for j in range(4) for i in range(n - 1)], "curtain", hue, smooth=True)
    p.tube([(-4.79, B - 0.062, 2.065), (-3.21, B - 0.062, 2.065)], 0.005, "chrome", 8, BRASS, caps=False)


def on_the_sill(p: Mesh) -> None:
    """Over the sink: a pint bottle with a spray of holly."""
    own = np.random.default_rng(2)
    with at(p, (-3.62, B - 0.045, 1.0)):
        with at(p, (0, 0, 0), 0, 0, 0, 0.62):
            milk_bottle(p, 0.35, "water", cap=False, sides=16)
        leaf = srgb("#2c5a34", "plastic")
        for k in range(3):
            q = k * 2.1 + 0.5
            stem = bend([(0, 0, 0.05), (0.004 * math.cos(q), 0.003 * math.sin(q), 0.13), (0.035 * math.cos(q), 0.014 * math.sin(q) - 0.005, 0.20 + 0.02 * k)], 3)
            p.tube(stem, 0.0015, "plastic", 5, srgb("#4a3a24", "plastic"), caps=False)
            for i in range(4):
                c = stem[3 + i] if i < 3 else stem[-1]
                w = i * 2.4 + k
                with at(p, tuple(c), math.degrees(w), pitch=float(own.uniform(-10, 40))):
                    o = [(0, 0), (0.007, 0.008), (0.006, 0.013), (0.0115, 0.019), (0.0085, 0.024), (0.0095, 0.031), (0.004, 0.034), (0, 0.044)]
                    v = np.array([*((x, y, 0.004 * (x > 0)) for x, y in o), *((-x, y, 0.004) for x, y in o[1:-1][::-1]), (0, 0.02, -0.001)])
                    m = len(v) - 1
                    p.add(v, [(j, (j + 1) % m, m) for j in range(m)], "plastic", leaf)
                    p.add(v - (0, 0, 0.0006), [((j + 1) % m, j, m) for j in range(m)], "plastic", dim(leaf, 1.4))
            for i in range(3):
                ball(p, stem[-3] + own.normal(0, 0.006, 3), 0.0045, "glaze", srgb("#b01a1c", "glaze"), 8, 5)


def fittings(p: Mesh) -> None:
    switch(p, "E", R, 1.385, 2, (1, -1))
    switch(p, "E", R, 5.09)
    outlet(p, "W", L, 0.85)
    outlet(p, "N", -2.78, B, 1.13)
    outlet(p, "E", -2.55, 2.95)
    register(p, "S", -4.4, F, 0.30)
    with on(p, "N", -2.78, B, 1.13):
        q = plugged(p, hue="#17171a")
    flex(p, [q, (-2.775, 7.585, 1.04), (-2.76, 7.56, 0.935), (-2.72, 7.48, HIGH + 0.0055), (-2.655, 7.42, HIGH + 0.0055), (-2.625, 7.405, HIGH + 0.007)], floor=HIGH)


def kitchen(a: Asset) -> None:
    p = a.near
    cupboards(a)
    stove(a)
    fridge(a)
    table(a)
    pendant(a)
    chairs(a)
    telephone(a)
    between(a)
    dishes_up(p)
    pan(a)
    eggs(p)
    supper(p)
    radio(a)
    washing_up(p)
    percolator(a)
    on_the_fridge(p)
    sideboard(a)
    star_clock(a)
    windows(p)
    on_the_sill(p)
    fittings(p)
