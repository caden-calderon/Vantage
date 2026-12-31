"""The library: front to back through the whole house, books to the ceiling, a fire. Two chairs turned to each other, almost touching; a book lies face down on the arm of one, two sherries on the table, one emptier. The yardstick for all other rooms.
Before two bays of the right wall a quarter of a circle is worn into the boards."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from cabooks import (
    HEAD,
    SHELVES,
    STILE,
    THICK,
    carcass,
    cornice,
    fill,
    lying,
)
from caplan import BAY, BAY0, BREAST, CASE, CEIL, DOORWAY, X0, Y0, Y1
from casmall import (
    BLUE_,
    CREAM_,
    LACE,
    PAGE,
    curtains,
    easy_chair,
    electric_candle,
    envelope,
    flowered,
    letter,
    table_lamp,
)
from cawalls import BRASS, BRASS_C, CASING, SKIRT, TRIM, crown, moulding, raised
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import woven
from prints import framed, hang
from rooms import burning
from small import aimed, cable, let_go, pad, pencil, plugged
from things import at, chair, dim, lean, level, light_bulb, pillow, quad, rounded
from trees import garland, tree
from walls import on, outlet

GABLE = (BREAST[1] - Y0) / 5
"""How wide the bays on the chimney's wall are, five on each side of it."""
EAST, WEST = -1.75, X0
FACE = EAST - CASE
HERS, HIS = (-4.62, 3.33, -145), (-4.62, 4.67, -35)
"""Where the two chairs stand and how they are turned."""
MID = (-3.98, 4.0)
"""The round table."""
PIVOT = (FACE + 0.012, DOORWAY[1] - 0.012)
"""About which the two bays swing."""
WINE, NAVY_, GOLD_ = srgb("#62302a", "carpet"), srgb("#2f3644", "carpet"), srgb("#8e7a56", "carpet")
OLDWOOD: Tint = (0.62, 0.55, 0.50, 0.12)


def library(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    shelves(a)
    crowns(p)
    breast(a)
    windows(a)
    rug(p)
    arc(p)
    chairs(a)
    round_table(a)
    letters(p)
    ladder(a)
    by_the_window(a)
    fir(a)
    woven(p, first)
    a.sound("fire", (-5.6, 4.0, 0.3))
    a.sound("page", (HERS[0], HERS[1], 0.7))


# --- Joinery
def shelves(a: Asset) -> None:
    p, rng = a.near, np.random.default_rng(1953)
    # The right wall: six bays, the two that are a door (cathings.py), two more
    for n, y in ((6, DOORWAY[0]), (2, BAY0 + 10 * BAY)):
        with at(p, (EAST, y, 0), -90):
            carcass(p, n, ends=(y < 6, y > 6))
            for i in range(n):
                bay = i if n == 6 else i + 6
                fill(p, i, rng, gaps=ODD.get(bay, {}), full=SHORT.get(bay, {}))
                oddments(p, i, bay, BAY)
    with at(p, (EAST, BAY0 + 10 * BAY, 0), -90):
        cornice(p, 10 * BAY, e0=1, e1=-1)
    with at(p, (FACE, BAY0, 0)):  # round the corner and back to the wall
        moulding(p, 0, CASE, [(d, z) for d, z in crown(CEIL)], "trim", TRIM, -1, 0)
        p.poly([(0, 0, HEAD), (CASE, 0, HEAD), (CASE, 0, CEIL), (0, 0, CEIL)], "trim", TRIM)
        p.poly([(0, 0, 0), (CASE, 0, 0), (CASE, 0, HEAD), (0, 0, HEAD)], "trim", TRIM)
        raised_flat(p, 0.05, 0.12, CASE - 0.05, 1.02)
        raised_flat(p, 0.05, 1.10, CASE - 0.05, HEAD - 0.08)
    p.box((FACE, 7.80, 0), (EAST, Y1, CEIL), "trim", TRIM, skip="rkbt")
    # The chimney's wall
    for y, k in ((Y0, 0), (BREAST[3], 5)):
        with at(p, (WEST, y, 0), 90):
            carcass(p, 5, GABLE)
            for i in range(5):
                bay = 20 + k + i
                fill(p, i, rng, wide=GABLE, gaps=ODD.get(bay, {}), full=SHORT.get(bay, {}))
                oddments(p, i, bay, GABLE)
            cornice(p, 5 * GABLE, e0=1, e1=1)
    a.solid_box(FACE, BAY0, EAST, DOORWAY[0])
    a.solid_box(FACE, DOORWAY[1], EAST, Y1)
    a.solid_box(WEST, Y0, WEST + CASE, BREAST[1])
    a.solid_box(WEST, BREAST[3], WEST + CASE, Y1)


ODD: dict[int, dict[int, tuple[float, float]]] = {
    # What stands between the books: bay (0 to 9 the right wall from the garden's end of each piece, 20 to 29 the chimney's wall from the street), shelf, from where to where
    0: {4: (0.16, 0.42)}, 1: {3: (0.0, 0.24)}, 2: {5: (0.30, 0.52)}, 3: {4: (0.05, 0.25)}, 5: {3: (0.20, 0.46)}, 6: {4: (0.10, 0.34)}, 21: {4: (0.18, 0.44)}, 23: {3: (0.12, 0.42)}, 24: {5: (0.28, 0.54)}, 25: {4: (0.05, 0.30)}, 27: {3: (0.22, 0.50)}, 28: {5: (0.10, 0.34)},
}
SHORT: dict[int, dict[int, float]] = {4: {4: 0.62}, 22: {2: 0.55}, 26: {4: 0.6}, 7: {3: 0.7}}
"""Shelves that are not full; a few books lie there instead."""


def oddments(p: Mesh, i: int, bay: int, wide: float) -> None:
    rng = np.random.default_rng(bay)
    for s, (x0, x1) in ODD.get(bay, {}).items():
        x = i * wide + STILE / 2 + (x0 + x1) / 2
        with at(p, (x, -CASE + 0.13, SHELVES[s] + 0.0005)):
            {0: scales, 1: apple, 2: chalk, 3: hourglass, 5: abacus, 6: bell_jar, 21: shell, 23: slate, 24: chalk, 25: hourglass, 27: shell, 28: bell_jar}[bay](p)
    for s, k in SHORT.get(bay, {}).items():
        x = i * wide + wide * (k + 1) / 2 - 0.005
        with at(p, (x, -CASE + 0.14, SHELVES[s] + 0.0005)):
            lying(p, rng, 4, wide * (1 - k) - 0.05, 0.16, 0.7)


def raised_flat(p: Mesh, x0: float, z0: float, x1: float, z1: float) -> None:
    """A panel set on a board: a bead laid as a frame."""
    v = [(x, -d, z) for q, d in ((0.0, 0.0), (0.006, 0.0085), (0.014, 0.0095), (0.021, 0.0005)) for x, z in ((x0 + q, z0 + q), (x1 - q, z0 + q), (x1 - q, z1 - q), (x0 + q, z1 - q))]
    p.add(np.array(v), [(k * 4 + j, k * 4 + (j + 1) % 4, k * 4 + 4 + (j + 1) % 4, k * 4 + 4 + j) for k in range(3) for j in range(4)], "trim", TRIM)


# --- What stands between the books
def abacus(p: Mesh) -> None:
    w, h, wood = 0.11, 0.17, (0.62, 0.55, 0.5, 0.1)
    for x in (-w, w):
        p.bevel_box((x - 0.008, -0.016, 0), (x + 0.008, 0.016, h), 0.003, "walnut", wood)
    for z in (0.008, h - 0.008):
        p.bevel_box((-w - 0.02, -0.018, z - 0.008), (w + 0.02, 0.018, z + 0.008), 0.003, "walnut", wood)
    dyes = ("#8a2a22", "#c49a3a", "#2f5a4a", "#2f4a70", "#8a2a22", "#c8b88e")
    for k in range(5):
        z = 0.030 + 0.026 * k
        p.tube([(-w, 0, z), (w, 0, z)], 0.0012, "metal", 6, srgb("#8a8478", "metal"), caps=False)
        for j in range(10):
            x = -w + 0.018 + 0.0145 * j + (0.055 if j >= (3, 7, 5, 9, 2, 6)[k] else 0)
            with aimed(p, (x - 0.0065, 0, z), (1, 0, 0)):
                p.lathe([(0.002, 0), (0.0092, 0.004), (0.0092, 0.009), (0.002, 0.013)], "plastic", 8, tint=srgb(dyes[k], "plastic"))


def apple(p: Mesh) -> None:
    """Of turned wood, painted, on a small plinth: a class gave it."""
    p.lathe(lean(rounded([(0.045, 0), (0.046, 0.006), (0.040, 0.014), (0.040, 0.020)], 2)), "walnut", 24, tint=(0.4, 0.34, 0.32, 0.1))
    with at(p, (0, 0, 0.020)):
        p.lathe(lean(rounded([(0.004, 0.004), (0.018, 0.0), (0.034, 0.012), (0.042, 0.034), (0.040, 0.054), (0.026, 0.068), (0.012, 0.067), (0.003, 0.060)], 3), 0.0003), "car", 26, tint=srgb("#a8241c", "car"))
        p.tube([(0, 0, 0.060), (0.002, 0, 0.072), (0.007, 0.001, 0.084)], [0.0020, 0.0017, 0.0024], "walnut", 8)


def chalk(p: Mesh) -> None:
    """A tin of it, a board rubber leaning."""
    p.box((-0.075, -0.035, 0), (0.0, 0.035, 0.05), "wood_raw", (0.8, 0.7, 0.5, 0), skip="bt")
    p.box((-0.071, -0.031, 0), (-0.004, 0.031, 0.02), "wood_raw", (0.5, 0.45, 0.35, 0), skip="blrfk")
    for k in range(9):
        c = (PLAIN, PLAIN, (0.62, 0.55, 0.3, 0), PLAIN, (0.45, 0.55, 0.65, 0), PLAIN, (0.65, 0.42, 0.42, 0), PLAIN, PLAIN)[k]
        x = -0.066 + 0.0125 * (k % 5)
        p.tube([(x, -0.018 + 0.028 * (k // 5), 0.02), (x + 0.001, -0.016 + 0.028 * (k // 5), 0.066 - 0.004 * (k % 3))], 0.005, "trim", 10, c)
    with at(p, (0.052, 0, 0.0), 12, roll=-16):
        p.bevel_box((-0.021, -0.045, 0.004), (0.004, 0.045, 0.118), 0.005, "walnut", (0.7, 0.6, 0.5, 0.1))
        p.box((-0.034, -0.043, 0.006), (-0.021, 0.043, 0.116), "wool", srgb("#4a4844", "wool"), skip="r")


def scales(p: Mesh) -> None:
    """Brass, for letters and for lessons."""
    p.bevel_box((-0.10, -0.045, 0), (0.10, 0.045, 0.016), 0.004, "walnut", (0.45, 0.38, 0.35, 0.1))
    p.lathe(lean(rounded([(0.020, 0.016), (0.012, 0.024), (0.006, 0.034), (0.006, 0.108), (0.009, 0.114), (0.004, 0.122), (0.0003, 0.126)], 2)), "chrome", 14, tint=BRASS_C)
    p.tube([(-0.075, 0, 0.106), (-0.04, 0, 0.113), (0, 0, 0.115), (0.04, 0, 0.120), (0.075, 0, 0.122)], [0.0016, 0.0026, 0.0034, 0.0026, 0.0016], "chrome", 8, BRASS_C)
    for s, z in ((-1, 0.106), (1, 0.122)):
        for q in (0.5, 2.6, 4.7):
            p.tube([(s * 0.075, 0, z), (s * 0.075 + 0.026 * math.cos(q), 0.026 * math.sin(q), z - 0.062)], 0.0005, "chrome", 4, BRASS_C, caps=False)
        with at(p, (s * 0.075, 0, z - 0.070)):
            p.lathe([(0.0003, 0.0), (0.016, 0.002), (0.028, 0.009), (0.029, 0.0095), (0.016, 0.0032), (0.0003, 0.0012)], "chrome", 20, tint=BRASS_C)


def slate(p: Mesh) -> None:
    """A child's, in its wooden frame, leaning: a sum worked out, and right."""
    with at(p, (0, 0.03, 0.0), pitch=-14):
        w, h, t = 0.125, 0.185, 0.014
        for b in ((-w, 0, -w + 0.017, h), (w - 0.017, 0, w, h), (-w + 0.017, 0, w - 0.017, 0.017), (-w + 0.017, h - 0.017, w - 0.017, h)):
            p.bevel_box((b[0], -t, b[1]), (b[2], 0, b[3]), 0.0022, "oak", (0.62, 0.6, 0.58, 0.1))
        quad(p, -w + 0.015, 0.015, w - 0.015, h - 0.015, "paint", (0.10, 0.11, 0.115, 0), -0.009)
        from small import write

        white = (0.95, 0.95, 0.92, 0)
        for text, x, z in (("7 x 8", -0.055, 0.115), ("56", -0.030, 0.055)):
            write(p, text, x, z, 0.034, white, -0.0096, 0.10, 0.05, np.random.default_rng(7), "trim")
        p.poly([(-0.06, -0.0096, 0.098), (0.05, -0.0096, 0.100), (0.05, -0.0096, 0.1025), (-0.06, -0.0096, 0.1005)], "trim", white)


def shell(p: Mesh) -> None:
    """From a beach none of them had seen: a boy sent it, the first summer he had a ship."""
    n, m = 34, 9
    t = np.linspace(0, 1, n)
    q = t * 2 * math.pi * 2.6
    big = 0.006 + 0.048 * t**1.7
    v, f = [], []
    for i in range(n):
        c = np.array([0.030 * t[i] ** 1.5 * math.cos(q[i]), 0.030 * t[i] ** 1.5 * math.sin(q[i]), 0.095 * (1 - t[i]) ** 1.2 + 0.0])
        for k in range(m):
            w = k / (m - 1) * math.pi * 1.55 - 0.9
            d = np.array([math.cos(q[i]), math.sin(q[i]), 0.0])
            v.append(c + big[i] * (d * math.cos(w) + np.array([0, 0, 1.0]) * math.sin(w)) * (1 + 0.05 * math.sin(i * 2.1)))
    v = np.array(v)
    v[:, 2] -= v[:, 2].min()
    f = [(i * m + k, (i + 1) * m + k, (i + 1) * m + k + 1, i * m + k + 1) for i in range(n - 1) for k in range(m - 1)]
    with at(p, (0, 0, 0.0), 40, scale=0.95):
        p.add(v, f, "glaze", srgb("#cfae8c", "glaze"), smooth=True)
        p.add(v * 0.985, [g[::-1] for g in f], "glaze", srgb("#d89a86", "glaze"), smooth=True)


def hourglass(p: Mesh) -> None:
    for z in (0, 0.142):
        p.lathe(lean(rounded([(0.036, z), (0.038, z + 0.004), (0.036, z + 0.010), (0.030, z + 0.012)], 2)), "walnut", 22, tint=OLDWOOD)
    for q in (0.4, 2.5, 4.6):
        p.lathe([(0.004, 0.012), (0.0028, 0.03), (0.0052, 0.077), (0.0028, 0.124), (0.004, 0.142)], "walnut", 8, (0.029 * math.cos(q), 0.029 * math.sin(q), 0), OLDWOOD)
    p.clear([(0.004, 0.013), (0.020, 0.020), (0.022, 0.040), (0.012, 0.064), (0.0022, 0.077), (0.012, 0.090), (0.022, 0.114), (0.020, 0.134), (0.004, 0.141)], 18)
    p.lathe([(0.018, 0.014), (0.0195, 0.022), (0.015, 0.029), (0.0003, 0.038)], "plaster", 16, tint=(0.7, 0.62, 0.5, 0))


def bell_jar(p: Mesh) -> None:
    """Pencils of forty years, in a stone jar."""
    p.lathe(lean(rounded([(0.034, 0), (0.037, 0.006), (0.038, 0.05), (0.034, 0.085), (0.036, 0.094), (0.0325, 0.095), (0.030, 0.085), (0.031, 0.05)], 2)), "glaze", 22, tint=srgb("#b8a684", "glaze"))
    rng = np.random.default_rng(8)
    dyes = ("#b8862a", "#b8862a", "#8a2420", "#2c4a34", "#b8862a", "#20304a", "#b8862a", "#a02a24")
    for k, c in enumerate(dyes):
        q = k * 0.8 + float(rng.uniform(-0.2, 0.2))
        x, y = 0.022 * math.cos(q), 0.022 * math.sin(q)
        h = float(rng.uniform(0.125, 0.165))
        p.tube([(x * 0.5, y * 0.5, 0.03), (x * 1.25, y * 1.25, h)], 0.0036, "paint", 6, srgb(c, "paint"))
        p.tube([(x * 1.25, y * 1.25, h), (x * 1.33, y * 1.33, h + 0.014)], [0.0034, 0.0006], "wood_raw", 6, (0.9, 0.75, 0.5, 0), caps=False)


# --- The room's own mouldings, the chimney
def crowns(p: Mesh) -> None:
    c = crown(CEIL)
    with at(p, (EAST, Y0, 0), 180):
        moulding(p, 0, EAST - WEST - CASE, c, "trim", TRIM, 1, 1)
    with at(p, (WEST + CASE, Y1, 0)):
        moulding(p, 0, FACE - WEST - CASE, c, "trim", TRIM, 1, 1)
    with at(p, (EAST, BAY0, 0), -90):
        moulding(p, 0, BAY0 - Y0, c, "trim", TRIM, 0, 1)
    x, y0, y1 = BREAST[2], BREAST[1], BREAST[3]
    with at(p, (x, y0, 0), 90):
        moulding(p, 0, y1 - y0, c, "trim", TRIM, -1, -1)
    d = x - WEST - CASE
    with at(p, (WEST + CASE, y0, 0)):
        moulding(p, 0, d, c, "trim", TRIM, 1, -1)
    with at(p, (x, y1, 0), 180):
        moulding(p, 0, d, c, "trim", TRIM, -1, 1)


def breast(a: Asset) -> None:
    """Brick within, a wooden surround, a shelf; over it the red school in the snow. The fire has been fed an hour ago."""
    p = a.near
    x, y0, wide = BREAST[2], BREAST[1], BREAST[3] - BREAST[1]
    m, half, high, deep = wide / 2, 0.40, 0.70, 0.40
    soot = lambda k: (0.5 * k, 0.47 * k, 0.45 * k, 0.0)
    for y, turn in ((y0, 1), (BREAST[3], -1)):  # its cheeks beside the shelves
        q = [(WEST + CASE - 0.02, y, 0), (x, y, 0), (x, y, CEIL), (WEST + CASE - 0.02, y, CEIL)]
        p.poly(q[::turn], "trim", TRIM)
    with at(p, (x, y0, 0), 90):
        # Brick round the opening, plastered wood over it
        from shell import lay

        lay(p, 0, [(0, CEIL), (wide, CEIL)], [(m - half, -0.01, m + half, high)], [(-1e9, -1e9, 1e9, 1e9, "trim", TRIM), (0.12, -1, wide - 0.12, 0.88, "brick_old", (0.50, 0.47, 0.45, 0))])
        back = 0.27
        inner = [[(m - half, 0, 0), (m - back, deep, 0), (m - back, deep, high), (m - half, 0, high)], [(m + back, deep, 0), (m + half, 0, 0), (m + half, 0, high), (m + back, deep, high)], [(m - back, deep, 0), (m + back, deep, 0), (m + back, deep, high), (m - back, deep, high)]]
        for q, k in zip(inner, (0.34, 0.34, 0.22), strict=True):
            p.poly(q, "brick_old", soot(k))
        p.poly([(m - half, 0, high), (m - back, deep, high), (m + back, deep, high), (m + half, 0, high)], "concrete", (0.03, 0.03, 0.03, 0))
        p.poly([(m - half, 0, 0.021), (m + half, 0, 0.021), (m + back, deep, 0.021), (m - back, deep, 0.021)], "brick_old", soot(0.42))
        p.tube([(m - half, 0.004, high - 0.004), (m + half, 0.004, high - 0.004)], 0.007, "metal", 6, (0.08, 0.08, 0.08, 0))
        with at(p, (m, 0, 0)):
            burning(p, 0.03, 0.022, "burning", 40)
            a.lamp("fire", (0, 0.13, 0.27), 0.24, (1, 0.3, 0.05), 0.12, "library")
        # The surround: pilasters on plinths, a frieze with a panel, a shelf on a bed of mouldings
        for u in (0.0, wide - 0.14):
            p.bevel_box((u - 0.008, -0.050, 0.02), (u + 0.148, 0.0, 0.16), 0.004, "trim", TRIM)
            p.box((u, -0.036, 0.16), (u + 0.14, 0, 0.88), "trim", TRIM, skip="kbt")
            for k in range(4):
                g = u + 0.030 + 0.0265 * k
                p.poly([(g - 0.0055, -0.0366, 0.21), (g + 0.0055, -0.0366, 0.21), (g + 0.0055, -0.0366, 0.83), (g - 0.0055, -0.0366, 0.83)], "trim", dim(TRIM, 0.66))
            p.bevel_box((u - 0.006, -0.046, 0.875), (u + 0.146, 0.0, 0.905), 0.004, "trim", TRIM)
        p.box((0, -0.036, 0.905), (wide, 0, 1.09), "trim", TRIM, skip="kbt")
        with at(p, (0, -0.036, 0)):
            raised_flat(p, 0.17, 0.935, wide - 0.17, 1.065)
        prof = ((0.036, 1.078), (0.044, 1.084), (0.048, 1.098), (0.070, 1.110), (0.100, 1.120), (0.108, 1.130), (0.180, 1.134), (0.186, 1.140), (0.188, 1.152), (0.184, 1.164), (0.174, 1.168), (0.0, 1.168))
        n = len(prof)
        o = [(-0.05 - 0.0, 1), (wide + 0.05, -1)]
        v = [(u - s * (d - 0.10) * 0.5, -d, z) for u, s in o for d, z in prof]
        p.add(np.array(v), [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], "trim", TRIM)
        for b, turn in ((0, 1), (n, -1)):
            p.poly([v[b + i] for i in range(n)][::turn] if turn > 0 else [v[b + i] for i in range(n)][::-1], "trim", TRIM)
            e = [v[b], (v[b][0], 0, prof[0][1]), (v[b + n - 1][0], 0, prof[-1][1])]
            p.poly([e[0], v[b + n - 1], e[1]][::turn], "trim", TRIM)
        # Over it: a wide panel, and the picture
        raised_flat(p, 0.08, 1.27, wide - 0.08, 2.28)
        with at(p, (m, -0.004, 1.78)):
            framed(p, "prints", "snow", 0.86, None, "walnut", (0.62, 0.52, 0.44, 0.1), 0.052, 0.0, glass=False)
        on_the_shelf(a, m, wide)
        # The hearth: slate, one step lower than a shoe is high
        p.bevel_box((-0.06, -0.46, 0.0), (wide + 0.06, 0.0, 0.021), 0.004, "concrete", (0.24, 0.25, 0.27, 0.25))
        a.solid_box(0.0, -0.10, wide, 0.1)
        fire_things(a, m)


def on_the_shelf(a: Asset, m: float, wide: float) -> None:
    """Greens along it, two brass sticks with candles that were never lit, a small globe that is a pencil sharpener, his pipe."""
    p, rng = a.near, np.random.default_rng(12)
    z = 1.168
    pts = [(0.02 + (wide - 0.04) * t, -0.075 - 0.02 * math.sin(t * 9), z + 0.030 + 0.012 * math.sin(t * 7)) for t in np.linspace(0, 1, 15)]
    pts = [(-0.045, -0.11, z - 0.16), (-0.035, -0.13, z - 0.04), *pts, (wide + 0.035, -0.13, z - 0.04), (wide + 0.045, -0.11, z - 0.19)]
    garland(a, rng, pts, "warm", 0.13, 0.060, (), 170, 0.075)
    for x in (m - 0.46, m + 0.46):
        with at(p, (x, -0.055, z)):
            p.lathe(lean(rounded([(0.042, 0), (0.043, 0.006), (0.030, 0.013), (0.013, 0.022), (0.011, 0.045), (0.018, 0.060), (0.010, 0.075), (0.010, 0.135), (0.017, 0.150), (0.026, 0.158), (0.026, 0.163), (0.0125, 0.166)], 3), 0.0004), "chrome", 22, tint=BRASS_C)
            p.tube([(0, 0, 0.16), (0.001, 0, 0.30), (0.002, 0, 0.415)], [0.0108, 0.0100, 0.0085], "plastic", 14, srgb("#d8ccb0", "plastic"))
            p.tube([(0.002, 0, 0.415), (0.003, 0, 0.427)], 0.0012, "trim", 5, caps=False)


def fire_things(a: Asset, m: float) -> None:
    """A fender of brass wire, tools on their stand, a copper with split logs, bellows."""
    p = a.near
    wire = [(m - 0.52, -0.02), (m - 0.52, -0.26), (m - 0.44, -0.33), (m + 0.44, -0.33), (m + 0.52, -0.26), (m + 0.52, -0.02)]
    for z, r in ((0.035, 0.006), (0.165, 0.007)):
        p.tube([(x, y, z) for x, y in wire], r, "chrome", 8, BRASS_C, caps=False)
    run = np.r_[0, np.cumsum([math.dist(b, c) for b, c in pairwise(wire)])]
    for s in np.arange(0.02, run[-1], 0.035):
        x, y = np.interp(s, run, [w[0] for w in wire]), np.interp(s, run, [w[1] for w in wire])
        p.tube([(x, y, 0.035), (x, y, 0.165)], 0.0017, "chrome", 4, BRASS_C, caps=False)
    for x in (m - 0.44, m + 0.44):
        p.lathe([(0.012, 0.021), (0.014, 0.028), (0.007, 0.035)], "chrome", 12, (x, -0.33, 0), BRASS_C)
        p.lathe(lean(rounded([(0.007, 0.165), (0.012, 0.175), (0.008, 0.184), (0.016, 0.198), (0.012, 0.212), (0.0004, 0.217)], 2)), "chrome", 14, (x, -0.33, 0), BRASS_C)
    with at(p, (m + 0.70, -0.22, 0)):  # tools
        p.lathe(lean(rounded([(0.085, 0.0), (0.086, 0.010), (0.060, 0.022), (0.014, 0.034), (0.010, 0.05), (0.009, 0.56), (0.013, 0.575), (0.009, 0.59), (0.018, 0.615), (0.012, 0.64), (0.0004, 0.648)], 3)), "metal", 20, tint=srgb("#2e2b28", "metal"))
        for k, q in enumerate((0.2, 1.8, 3.35, 4.9)):
            c, s = math.cos(q), math.sin(q)
            p.tube([(0.004 * c, 0.004 * s, 0.53), (0.055 * c, 0.055 * s, 0.53)], 0.004, "metal", 6, srgb("#2e2b28", "metal"))
            x, y = 0.052 * c, 0.052 * s
            p.tube([(x, y, 0.60), (x, y, 0.57), (x * 1.04, y * 1.04, 0.16), (x * 1.1, y * 1.1, 0.06)], [0.0055, 0.0048, 0.0042, 0.0048], "metal", 8, srgb("#383430", "metal"))
            p.lathe(lean(rounded([(0.005, 0.60), (0.011, 0.612), (0.0125, 0.63), (0.008, 0.648), (0.0004, 0.652)], 2)), "chrome", 12, (x, y, 0), BRASS_C)
            if k == 0:
                p.bevel_box((x - 0.045, y - 0.004, 0.028), (x + 0.045, y + 0.004, 0.15), 0.003, "metal", srgb("#383430", "metal"))
            elif k == 1:
                p.lathe([(0.012, 0.15), (0.034, 0.11), (0.042, 0.035), (0.0, 0.03)], "cloth_plain", 14, (x * 1.1, y * 1.1, 0), srgb("#6a5636", "cloth_plain"))
    a.solid_circle((m + 0.70, -0.22), 0.09, 0.65)
    with at(p, (m - 0.86, -0.27, 0)):  # the copper, and what is left to burn tonight
        prof = [(0.140, 0.0), (0.150, 0.012), (0.172, 0.12), (0.186, 0.25), (0.192, 0.262), (0.187, 0.272), (0.180, 0.262), (0.166, 0.12), (0.145, 0.02), (0.0004, 0.018)]
        p.lathe(lean(rounded(prof[:6], 2) + prof[6:]), "chrome", 30, tint=srgb("#9a5a34", "chrome"))
        for s in (-1, 1):
            q = np.linspace(0, math.pi, 9)
            p.tube(np.c_[np.full(9, s * 0.19) + s * 0.034 * np.sin(q), 0.05 * np.cos(q), 0.215 - 0.02 * np.sin(q)], 0.0055, "chrome", 8, srgb("#9a5a34", "chrome"), caps=False)
        rng = np.random.default_rng(5)
        for k, (x, y, yaw, tip) in enumerate(((-0.06, 0.03, 20, 24), (0.05, 0.05, 110, 20), (0.02, -0.05, 200, 27), (-0.04, -0.03, 300, 14), (0.08, -0.02, 60, 33))):
            with at(p, (x, y, 0.05), yaw, pitch=tip):
                r, h = float(rng.uniform(0.045, 0.06)), float(rng.uniform(0.34, 0.42))
                t = np.linspace(0, 1.75 if k % 2 else 2.4, 8)
                o = [(0.0, 0.0), *((r * math.cos(w), r * math.sin(w)) for w in t)]
                n = len(o)
                v = np.array([(u, w, z) for z in (0, h) for u, w in o])
                p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(1, n - 1)], "bark_maple", (0.55, 0.5, 0.45, 0), smooth=True)
                p.add(v, [(0, 1, n + 1, n), (n - 1, 0, n, 2 * n - 1)], "wood_raw", (0.95, 0.78, 0.55, 0))
                p.poly(v[n:], "wood_raw", (1.0, 0.85, 0.62, 0))
    a.solid_circle((m - 0.86, -0.27), 0.19, 0.5)


# --- Windows
def windows(a: Asset) -> None:
    p = a.near
    for k, x in enumerate((-5.05, -2.55)):
        curtains(p, "S", x, Y0, 0.46, 0.60, 2.27, "curtain", LACE, tied=1.18, seed=11 + k, reach=0.10 if k else 0.12, both=True, mm=2.2, full=1.45, cell=0.055)
        sx = x + 0.42
        with at(p):
            outlet(p, "S", sx + 0.13, Y0, 0.36)
            with on(p, "S", sx + 0.13, Y0, 0.36):
                end = plugged(p, hue="#d8cfb8")
            del end
        electric_candle(a, x, Y0 - 0.035 + 0.012, 0.623, [(x + 0.18, Y0 - 0.02, 0.628), (x + 0.40, Y0 + 0.045, 0.632), (x + 0.475, Y0 + 0.072, 0.60), (x + 0.50, Y0 + 0.03, 0.40), (x + 0.55, Y0 + 0.032, 0.315)], 171 + k)
    # To the garden: heavy flowered linen, drawn aside
    curtains(p, "N", -4.20, Y1, 0.95, 0.47, 2.27, "wallpaper", srgb("#8c9478", "wallpaper"), seed=21, reach=0.10, share=0.32, full=1.7, mm=3.0, cell=0.055)


# --- On the floor
def rug(p: Mesh) -> None:
    """From some great-aunt: wine and navy, its middle worn to the warp where four feet rest."""
    x0, y0, x1, y1, h = -5.22, 1.95, -2.78, 5.18, 0.0075
    seen = lambda x, y: float(np.clip(1.1 * math.exp(-(((x + 4.45) / 0.75) ** 2 + ((y - 4.0) / 0.42) ** 2)) + 0.5 * math.exp(-(((x + 2.9) / 0.3) ** 2)), 0, 0.8))

    def lay_(o: list[tuple[float, float]], z: float, c: Tint) -> None:
        g = np.array([(*(np.array(c[:3]) * (1 + 0.75 * seen(*q)) + np.array([0.05, 0.05, 0.045]) * seen(*q)), 0.0) for q in o])
        p.add(np.array([(x, y, z) for x, y in o]), [range(len(o))], "carpet", g)

    def frame(d0: float, d1: float, z: float, c: Tint, n: int = 6) -> None:
        a, b = (x0 + d0, y0 + d0, x1 - d0, y1 - d0), (x0 + d1, y0 + d1, x1 - d1, y1 - d1)
        o, i = [(a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])], [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        for k in range(4):
            for s in range(n):
                mix = lambda q, w, k=k: (q[k][0] + (q[(k + 1) % 4][0] - q[k][0]) * w, q[k][1] + (q[(k + 1) % 4][1] - q[k][1]) * w)
                lay_([mix(o, s / n), mix(o, (s + 1) / n), mix(i, (s + 1) / n), mix(i, s / n)], z, c)

    frame(0, 0.05, h, NAVY_)
    frame(0.05, 0.08, h, GOLD_)
    frame(0.08, 0.30, h, NAVY_)
    frame(0.30, 0.33, h, GOLD_)
    n, m = 8, 11  # the field in pieces, so that wear can show
    for j in range(m):
        for i in range(n):
            u = [x0 + 0.33 + (x1 - x0 - 0.66) * k / n for k in (i, i + 1)]
            w = [y0 + 0.33 + (y1 - y0 - 0.66) * k / m for k in (j, j + 1)]
            lay_([(u[0], w[0]), (u[1], w[0]), (u[1], w[1]), (u[0], w[1])], h, dim(WINE, 0.92 + 0.10 * ((i * 7 + j * 5) % 3)))
    e = 0.0004
    star = lambda cx, cy, r, s, k=4: [(cx + (r if i % 2 == 0 else r * s) * math.cos(i * math.pi / k), cy + (r if i % 2 == 0 else r * s) * math.sin(i * math.pi / k)) for i in range(2 * k)]
    mid = ((x0 + x1) / 2, (y0 + y1) / 2)
    def lozenge(cx: float, cy: float, wide: float, tall: float, steps: int = 5) -> list[tuple[float, float]]:
        """Its edge goes in steps, as a weaver's does."""
        one = []
        for k in range(steps):
            one += [(wide * (1 - k / steps), tall * k / steps), (wide * (1 - k / steps), tall * (k + 1) / steps)]
        return [(cx + x, cy + y) for x, y in [*one, *((-x, y) for x, y in one[::-1]), *((-x, -y) for x, y in one), *((x, -y) for x, y in one[::-1])]]

    for wide, tall, c, q in ((0.66, 1.00, GOLD_, 1), (0.63, 0.965, NAVY_, 2), (0.47, 0.72, dim(GOLD_, 0.9), 3), (0.445, 0.69, dim(WINE, 0.82), 4), (0.26, 0.40, dim(GOLD_, 0.9), 5), (0.24, 0.375, dim(NAVY_, 1.25), 6), (0.09, 0.14, GOLD_, 7)):
        o = lozenge(*mid, wide, tall)
        for i in range(len(o)):  # as a fan, for the wear
            lay_([mid, o[i], o[(i + 1) % len(o)]], h + e * q, c)
    for sx in (-1, 1):  # a quarter of the same in every corner of the field
        for sy in (-1, 1):
            c = (mid[0] + sx * ((x1 - x0) / 2 - 0.33), mid[1] + sy * ((y1 - y0) / 2 - 0.33))
            for wide, tall, dye, q in ((0.52, 0.66, GOLD_, 1), (0.495, 0.63, NAVY_, 2), (0.30, 0.38, dim(GOLD_, 0.9), 3), (0.28, 0.355, dim(WINE, 0.85), 4)):
                o = []
                for k in range(5):
                    o += [(c[0] - sx * wide * (1 - k / 5), c[1] - sy * tall * k / 5), (c[0] - sx * wide * (1 - k / 5), c[1] - sy * tall * (k + 1) / 5)]
                for i in range(len(o) - 1):
                    t = [c, o[i], o[i + 1]]
                    lay_(t if sx * sy > 0 else t[::-1], h + e * q, dye)
    for j in range(10):
        for i in range(6):
            cx, cy = x0 + 0.33 + 0.16 + (x1 - x0 - 0.66 - 0.32) * i / 5, y0 + 0.33 + 0.15 + (y1 - y0 - 0.66 - 0.30) * j / 9
            if abs(cx - mid[0]) / 0.74 + abs(cy - mid[1]) / 1.12 > 1 and abs(abs(cx - mid[0]) - (x1 - x0) / 2 + 0.33) / 0.58 + abs(abs(cy - mid[1]) - (y1 - y0) / 2 + 0.33) / 0.74 > 1:
                lay_(star(cx, cy, 0.058, 0.45), h + e, dim(GOLD_, 0.9))
                lay_(star(cx, cy, 0.036, 0.6), h + 2 * e, dim(NAVY_, 1.1))
    for k in range(26):  # along the broad border
        t = (k + 0.5) / 26
        per = 2 * (x1 - x0 + y1 - y0 - 0.76)
        s, d = t * per, 0.19
        w, l_ = x1 - x0 - 2 * d, y1 - y0 - 2 * d
        s = t * 2 * (w + l_)
        q = (x0 + d + s, y0 + d) if s < w else (x1 - d, y0 + d + s - w) if s < w + l_ else (x1 - d - (s - w - l_), y1 - d) if s < 2 * w + l_ else (x0 + d, y1 - d - (s - 2 * w - l_))
        lay_(star(*q, 0.075, 0.42), h + e, GOLD_)
        lay_(star(*q, 0.045, 0.6), h + 2 * e, WINE)
    p.box((x0, y0, 0.0005), (x1, y1, h), "carpet", dim(NAVY_, 0.8), skip="bt")
    rng = np.random.default_rng(3)
    v, f = [], []
    for y, s in ((y0, -1), (y1, 1)):  # its fringe
        for x in np.arange(x0 + 0.006, x1, 0.017):
            b, dx, long = len(v), float(rng.normal(0, 0.008)), float(rng.uniform(0.035, 0.052))
            v += [(x - 0.0035, y, 0.005), (x + 0.0035, y, 0.005), (x + dx + 0.003, y + s * long, 0.0016), (x + dx - 0.003, y + s * long, 0.0016)]
            f.append((b, b + 1, b + 2, b + 3) if s > 0 else (b + 3, b + 2, b + 1, b))
    p.add(np.array(v), f, "carpet", srgb("#b8a888", "carpet"))


def arc(p: Mesh) -> None:
    """Something heavy has swung here on one wheel, for years: a pale line, a quarter of a circle, and the wax gone on either side of it."""
    c, r = np.array(PIVOT), 1.119
    t = np.linspace(math.radians(-81), math.radians(-179), 30)
    pale = np.array((0.62, 0.64, 0.68))
    for w, k, z in ((0.045, 0.16, 0.0007), (0.014, 0.55, 0.0011), (0.005, 1.0, 0.0014)):
        ring = lambda q, z=z: np.c_[c[0] + q * np.cos(t), c[1] + q * np.sin(t), np.full(len(t), z)]
        n = len(t)
        base = np.array((0.40, 0.44, 0.545))
        ink = np.tile(np.r_[base + (pale - base) * k, 0.0], (2 * n, 1))
        ink[:, :3] *= np.r_[np.random.default_rng(4).uniform(0.93, 1.05, n), np.random.default_rng(5).uniform(0.93, 1.05, n)][:, None]
        p.add(np.vstack([ring(r - w), ring(r + w)]), [(i, i + 1, n + i + 1, n + i)[::1] for i in range(n - 1)], "oak", ink)


def chairs(a: Asset) -> None:
    p = a.near
    for (x, y, yaw), mine in ((HERS, True), (HIS, False)):
        with at(p, (x, y, 0), yaw):
            a.solid_poly([(-0.41, -0.36), (0.41, -0.36), (0.41, 0.33), (-0.41, 0.33)], 0.95)
            if mine:
                got = easy_chair(p, "cloth_plain", srgb("#b89a8c", "cloth_plain"), srgb("#7c3a32", "cloth_plain"), srgb("#c8b2a2", "cloth_plain"), 3, 0.8)
                flowered(p, got["all"], "cloth_plain", 130, 4, ("#7c2c2c", "#8a3a34", "#3f5a78"), 0.046)
                her_things(a, got)
            else:
                got = easy_chair(p, "cloth_plain", srgb("#5a6240", "cloth_plain"), srgb("#454c30", "cloth_plain"), srgb("#84865e", "cloth_plain"), 9, 1.15)
                his_things(p, got)


def her_things(a: Asset, got: dict[str, range]) -> None:
    """A plaid slipped off her knees; the book, face down on the arm, its place kept by the arm."""
    p = a.near
    dark, red, cream = srgb("#2c4438", "wool"), srgb("#8a2c26", "wool"), srgb("#c8bc9c", "wool")

    def plaid(i: int, j: int) -> Tint:
        s, t = i % 8, j % 8
        return cream if s == 3 or t == 3 else red if (s < 3) != (t < 3) else dark if s > 4 or t > 4 else dim(red, 0.7)

    first = len(p.faces)
    let_go(p, lambda u, v: np.c_[0.10 + 0.56 * u + 0.05 * v, -0.36 + 0.50 * v, 0.66 + 0.02 * np.sin(v * 9) - 0.30 * np.abs(u - 0.46) ** 1.4], 22, 18, "wool", plaid, onto=got["all"], thick=0.008, slack=1.10, mm=1.6, stiff=0.10, rub=0.95, floor=0.004, seconds=2.0)
    del first
    with at(p, (-0.352, -0.13, 0.0), 86):  # on the other arm
        open_book(p, 0.632)


def open_book(p: Mesh, z: float) -> None:
    """Lying on its face over something round: two halves that slope down, the spine up; wine-red cloth, rubbed at its corners."""
    w, d, t = 0.115, 0.185, 0.0125
    dye = srgb("#5c2226", "paper")
    for s in (-1, 1):
        with at(p, (0, 0, z + 0.052), roll=s * 17):
            x0, x1 = sorted((s * 0.004, s * w))
            p.bevel_box((x0, -d / 2, -0.0002), (x1, d / 2, 0.0030), 0.0011, "paper", dye)
            q0, q1 = sorted((s * 0.004, s * (w - 0.005)))
            v0 = len(p.faces)
            p.box((q0, -d / 2 + 0.004, -t), (q1, d / 2 - 0.004, 0.0), "trim", (0.82, 0.78, 0.66, 0), skip="t")
            for k in range(1, 5):  # leaves
                y = -t * k / 5
                p.box((q0, -d / 2 + 0.0036, y - 0.0003), (q1 + 0.0004 * s, d / 2 - 0.0036, y + 0.0003), "trim", (0.5, 0.46, 0.38, 0), skip="tb")
            del v0
    n = 7
    q = np.linspace(-1, 1, n)
    v = np.array([(0.012 * u, y, z + 0.052 + 0.0052 - 0.0040 * abs(u) ** 2.2) for y in (-d / 2, d / 2) for u in q])
    p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "paper", dye, smooth=True)
    for y in (-0.055, -0.049, 0.049, 0.055):
        v = np.array([(0.0105 * u, y + e, z + 0.052 + 0.0058 - 0.0040 * abs(u * 0.9) ** 2.2) for e in (-0.0008, 0.0008) for u in q])
        p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "metal", srgb("#b8923c", "metal"), smooth=True)


def his_things(p: Mesh, got: dict[str, range]) -> None:
    """A patch on the arm, nine stitches a side, even; his glasses laid on it; a cushion of her making."""
    del got
    s = -1
    tan = srgb("#8c6c44", "cloth_plain")
    u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 7))
    cx, cz, r = 0.352, 0.560, 0.0685
    ang = 0.42 * math.pi + 0.62 * u
    q = np.stack([s * (cx - r * np.cos(ang)), -0.19 + 0.052 * v, cz + r * np.sin(ang) - 0.010 * np.exp(-(((-0.19 + 0.052 * v + 0.18) / 0.16) ** 2))], -1)
    f = [(j * 9 + i, j * 9 + i + 1, (j + 1) * 9 + i + 1, (j + 1) * 9 + i) for j in range(6) for i in range(8)]
    p.add(q.reshape(-1, 3), [g[::s] for g in f], "cloth_plain", tan, smooth=True)
    thread = srgb("#d8cba6", "cloth_plain")
    n_ = np.stack([-s * np.cos(ang), 0 * ang, np.sin(ang)], -1)
    for k in range(9):
        for row_, sgn in ((0, -1), (6, 1)):
            c, w = q[row_, min(k, 8)], n_[row_, min(k, 8)]
            p.tube([c + w * 0.0004 + (0, sgn * 0.004, 0), c + w * 0.0020, c + w * 0.0016 - (0, sgn * 0.006, 0)], 0.0009, "cloth_plain", 5, thread)
    for k in range(7):
        for col, sgn in ((0, -1), (8, 1)):
            c, w = q[k, col], n_[k, col]
            t = q[k, 7 if col else 1] - c
            t /= np.linalg.norm(t)
            p.tube([c + w * 0.0004 - t * 0.004, c + w * 0.0020, c + w * 0.0016 + t * 0.006], 0.0009, "cloth_plain", 5, thread)
            del sgn
    with at(p, (0.36, -0.20, 0.632), 78, pitch=0):  # glasses on the other arm
        spectacles(p)
    with at(p, (0.05, 0.075, 0.452), 7, pitch=-17):
        pillow(p, 0.36, "wallpaper", srgb("#74382e", "wallpaper"), 4)


def spectacles(p: Mesh) -> None:
    """Round, of tortoiseshell, folded; resting on their rims."""
    shell: Tint = srgb("#4a2c18", "plastic")
    q = np.linspace(0, 2 * math.pi, 25)
    for s in (-1, 1):
        ring = np.c_[s * 0.033 + 0.0215 * np.cos(q), np.full(25, 0.0), 0.0235 + 0.0205 * np.sin(q)]
        p.tube(ring, 0.0021, "plastic", 8, shell, caps=False)
        p.clear(points=[tuple(w) for w in ring[:-1]])
        p.tube([(s * 0.0545, 0.0, 0.030), (s * 0.060, 0.004, 0.031), (s * 0.058, 0.012, 0.030), (s * 0.010, 0.017 + 0.004 * s, 0.027), (-s * 0.034, 0.018 + 0.004 * s, 0.018), (-s * 0.050, 0.019 + 0.004 * s, 0.008)], [0.0024, 0.0024, 0.0020, 0.0016, 0.0019, 0.0022], "plastic", 8, shell)
    p.tube([(-0.0125, 0, 0.028), (-0.006, 0, 0.034), (0.006, 0, 0.034), (0.0125, 0, 0.028)], 0.0021, "plastic", 8, shell, caps=False)


def round_table(a: Asset) -> None:
    """Within reach of both: the lamp, two sherries, walnuts and the cracker, matches."""
    p, h = a.near, 0.56
    with at(p, (*MID, 0)):
        a.solid_circle((0, 0), 0.26, 0.6)
        r = 0.31
        p.lathe([(0.0005, h - 0.022), (r - 0.02, h - 0.022), (r - 0.006, h - 0.018), (r, h - 0.010), (r - 0.003, h - 0.002), (r - 0.012, h), (0.0005, h)], "walnut", 44, tint=OLDWOOD)
        p.lathe(lean(rounded([(0.028, 0.10), (0.036, 0.13), (0.030, 0.165), (0.022, 0.19), (0.034, 0.24), (0.041, 0.30), (0.030, 0.37), (0.020, 0.42), (0.026, 0.45), (0.05, h - 0.022)], 3), 0.0005), "walnut", 24, tint=OLDWOOD)
        for k in range(3):  # three feet that curve out and end in a pad
            with at(p, yaw=k * 120 + 20):
                way = np.array([(0.02, 0, 0.145), (0.09, 0, 0.150), (0.16, 0, 0.105), (0.215, 0, 0.045), (0.250, 0, 0.016), (0.272, 0, 0.014)])
                p.tube(_curve(way, 3), np.interp(np.linspace(0, 1, 16), (0, 0.6, 0.85, 1), (0.026, 0.018, 0.017, 0.011)), "walnut", 12, OLDWOOD)
        with at(p, (0.10, 0.02, h)):
            table_lamp(a, "library", 0.30, body="brass", tall=0.60, r=0.185, bright=1.0)
        end = [(MID[0] + 0.10, MID[1] + 0.09, h + 0.004), (MID[0] + 0.24, MID[1] + 0.20, h + 0.003), (MID[0] + 0.265, MID[1] + 0.215, h - 0.05), (MID[0] + 0.24, MID[1] + 0.21, 0.25), (MID[0] + 0.25, MID[1] + 0.24, 0.011), (MID[0] + 0.5, MID[1] + 0.75, 0.011), (-3.35, 5.22, 0.006), (-3.0, 5.32, 0.004), (-2.32, 5.30, 0.004), (FACE - 0.012, 5.32, 0.02), (FACE - 0.014, 5.33, 0.045)]
        for x, y, full in ((-0.17, 0.13, 0.62), (-0.15, -0.15, 0.22)):
            with at(p, (x, y, h)):
                sherry(p, full)
        nuts(p, h)
    with at(p):
        cable(p, end, 0.0026, srgb("#5a4632", "plastic"), 6, 3)
    with at(p, (FACE - 0.004, 5.33, 0.062), -90):  # a socket let into the shelves' plinth
        p.bevel_box((-0.035, -0.006, -0.040), (0.035, 0.004, 0.040), 0.002, "plastic", srgb("#5a3a22", "plastic"))
        p.bevel_box((-0.012, -0.030, -0.014), (0.012, -0.004, 0.010), 0.003, "plastic", srgb("#3a2a1c", "plastic"))


def _curve(q: np.ndarray, k: int) -> np.ndarray:
    e = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    out = [0.5 * (2 * e[i] + (e[i + 1] - e[i - 1]) * t + (2 * e[i - 1] - 5 * e[i] + 4 * e[i + 1] - e[i + 2]) * t**2 + (3 * e[i] - e[i - 1] - 3 * e[i + 1] + e[i + 2]) * t**3) for i in range(1, len(e) - 2) for t in np.arange(k) / k]
    return np.array([*out, q[-1]])


def sherry(p: Mesh, full: float) -> None:
    """A small cut glass on a stem."""
    p.clear(lean(rounded([(0.0275, 0.0), (0.0275, 0.0015), (0.010, 0.004), (0.0038, 0.010), (0.0034, 0.036), (0.0060, 0.042), (0.017, 0.050), (0.0225, 0.066), (0.0215, 0.092), (0.0200, 0.098)], 2)), 24)
    z = 0.0445 + 0.042 * full
    p.lathe([(0.0005, 0.0445), (0.010, 0.0465), (0.0165, 0.052), (0.0205, min(z, 0.062)), (0.0208, z), (0.0003, z)], "glaze", 20, tint=srgb("#5e2a08", "glaze"))
    q = np.linspace(0, 2 * math.pi, 25)
    p.tube(np.c_[0.0200 * np.cos(q), 0.0200 * np.sin(q), np.full(25, 0.098)], 0.0006, "chrome", 5, (0.6, 0.6, 0.6, 0), caps=False)


def nuts(p: Mesh, h: float) -> None:
    with at(p, (-0.05, 0.24, h)):
        p.lathe(lean(rounded([(0.030, 0.0), (0.032, 0.004), (0.050, 0.018), (0.066, 0.040), (0.070, 0.050), (0.0675, 0.0505), (0.060, 0.036), (0.040, 0.016), (0.0004, 0.010)], 3), 0.0004), "glaze", 28, tint=srgb("#c8c6ba", "glaze"))
        rng = np.random.default_rng(6)
        for k in range(7):
            q, r = k * 2.4, 0.016 * math.sqrt(k)
            with at(p, (r * math.cos(q), r * math.sin(q), 0.026 + 0.018 * (k < 4) + 0.006 * math.sqrt(k) * 0.6), float(rng.uniform(0, 360)), pitch=float(rng.uniform(-40, 40))):
                p.lathe([(0.0004, -0.016), (0.008, -0.013), (0.0125, -0.005), (0.0130, 0.003), (0.0095, 0.011), (0.0004, 0.018)], "wood_raw", 9, tint=(0.72, 0.52, 0.32, 0))
    with at(p, (0.03, -0.24, h + 0.006), 200):
        for s in (-1, 1):
            p.tube(_curve(np.array([(0, s * 0.004, 0), (0.03, s * 0.010, 0), (0.07, s * 0.011, 0.0), (0.12, s * 0.017, 0), (0.135, s * 0.014, 0)]), 3), 0.0036, "chrome", 8, (0.5, 0.5, 0.5, 0.1))
        p.tube([(0, -0.007, 0), (0, 0.007, 0)], 0.0055, "chrome", 10)


# --- Letters
def letters(p: Mesh) -> None:
    """From old pupils, on string, with pegs: over the fire and along the shelves to the garden. No cards bought in a shop but three."""
    rng = np.random.default_rng(77)
    for (x0, y0, z0), (x1, y1, z1), sag, n, k0 in (((-5.88, 1.75, 2.13), (-5.72, 5.05, 2.12), 0.15, 12, 0), ((-5.72, 5.05, 2.12), (-5.88, 7.72, 2.16), 0.10, 8, 12)):
        q = np.linspace(0, 1, 26)
        line = np.c_[x0 + (x1 - x0) * q + 0.10 * np.exp(-(((y0 + (y1 - y0) * q - 4.0) / 0.9) ** 2)), y0 + (y1 - y0) * q, z0 + (z1 - z0) * q - sag * 4 * q * (1 - q)]
        p.tube(line, 0.0011, "cloth_plain", 5, srgb("#b8a884", "cloth_plain"), caps=False)
        for i in range(n):
            t = (i + 0.5 + float(rng.uniform(-0.12, 0.12))) / n
            c = np.array([np.interp(t, q, line[:, j]) for j in range(3)])
            with at(p, tuple(c), 90 + float(rng.normal(0, 5)), pitch=float(rng.normal(-2, 2)), roll=float(rng.normal(0, 3.5))):
                pinned(p, k0 + i, rng)
    for x, y, z in ((-5.88, 1.75, 2.13), (-5.72, 5.05, 2.12), (-5.88, 7.72, 2.16)):
        p.tube([(x - 0.03, y, z), (x, y, z), (x + 0.004, y, z + 0.008)], 0.0016, "metal", 6, BRASS)


def pinned(p: Mesh, k: int, rng: np.random.Generator) -> None:
    """One thing hanging from the line at the origin, facing -y."""
    kind = ("crayon_house", "", "env", "", "card_robin", "env", "rainbow_crayon", "", "", "env", "card", "", "flowers_crayon", "env", "", "", "train_crayon", "env", "card_church", "")[k % 20]
    if kind == "env":
        w, h = 0.165, 0.11
        with at(p, (0, 0, -h / 2 - 0.004)):
            envelope(p, w, h, (CREAM_, BLUE_, PAGE)[k % 3], back=k % 2 == 1, stamp="lighthouse" if k % 4 else "ducks", rng=rng)
    elif kind:
        sheet = "wares" if kind.startswith("card_") else "prints"
        from prints import SHEETS

        s = SHEETS[sheet][kind].aspect
        h = 0.155 if s < 1 else 0.135 if sheet == "wares" or kind == "card" else 0.17
        w = h * s
        with at(p, (0, 0, -h / 2 - 0.004)):
            quad(p, -w / 2 - 0.004, -h / 2 - 0.004, w / 2 + 0.004, h / 2 + 0.004, "trim", PAGE, -0.0006)
            quad_back(p, w / 2 + 0.004, h / 2 + 0.004)
            hang(p, sheet, kind, w, h, -0.0012)
    else:
        w, h = ((0.15, 0.20), (0.135, 0.18), (0.20, 0.145))[k % 3]
        with at(p, (0, 0, -h / 2 - 0.004)):
            letter(p, w, h, rng, (PAGE, BLUE_, CREAM_)[(k * 2) % 3], srgb(("#1c2a5a", "#2a2826", "#4a2a5a")[k % 3], "paper"))
    for s in (-1, 1):  # a wooden peg
        with at(p, (0.0 if kind != "env" else 0.02, 0, 0), roll=4):
            p.box((-0.0045, s * 0.0045 - 0.0035, -0.030), (0.0045, s * 0.0045 + 0.0035, 0.020), "wood_raw", (0.95, 0.80, 0.56, 0.05))


def quad_back(p: Mesh, a: float, c: float) -> None:
    p.poly([(a, 0.0004, -c), (-a, 0.0004, -c), (-a, 0.0004, c), (a, 0.0004, c)], "trim", dim(PAGE, 0.9))


# --- The ladder
def ladder(a: Asset) -> None:
    """Oak, on a black iron rail along the shelves, on two wheels. The rail ends at the sixth bay."""
    p = a.near
    iron = srgb("#2a2826", "metal")
    x, z = FACE - 0.055, 2.215
    y0, y1 = BAY0 + 0.05, DOORWAY[0] - 0.05
    p.tube([(x, y0, z), (x, y1, z)], 0.0115, "metal", 14, iron)
    for y in (y0, y1):
        p.tube([(x, y - 0.012, z), (x, y + 0.012, z)], 0.019, "metal", 14, iron)
    for y in np.linspace(y0 + 0.25, y1 - 0.25, 4):
        p.tube([(FACE - 0.002, y, z), (x, y, z)], 0.007, "metal", 10, iron)
        p.tube([(FACE - 0.008, y, z), (FACE - 0.0, y, z)], 0.021, "metal", 14, iron)
    ym, half, foot = 4.62, 0.21, x - 0.50
    wood: Tint = (0.60, 0.64, 0.72, 0.1)
    top = np.array([x - 0.012, 0, z + 0.05])
    low = np.array([foot, 0, 0.055])
    d = (top - low) / np.linalg.norm(top - low)
    nrm = np.array([-d[2], 0, d[0]])
    for s in (-1, 1):
        y = ym + s * half
        v = [low + e + nrm * n_ for e in (0 * d, top - low) for n_ in (-0.040, 0.040)]
        c = np.array([(q[0], y + s_ * 0.0125, q[2]) for s_ in (-1, 1) for q in v])
        c[:, 2] = np.maximum(c[:, 2], 0.02)
        p.add(c, [(0, 1, 3, 2), (6, 7, 5, 4), (1, 0, 4, 5), (2, 3, 7, 6), (0, 2, 6, 4), (3, 1, 5, 7)][:: 1], "oak", wood)
        fix(p, 6)
        # The wheel at its foot, the hook over the rail
        with aimed(p, (foot + 0.0, y + 0.017 * s, 0.045), (0, s, 0)):
            p.lathe([(0.010, -0.002), (0.040, -0.002), (0.045, 0.002), (0.045, 0.014), (0.040, 0.018), (0.012, 0.018), (0.010, 0.022), (0.0004, 0.022)], "rubber", 24, tint=(0.8, 0.8, 0.8, 0))
            p.lathe([(0.012, 0.0185), (0.010, 0.026), (0.0004, 0.027)], "metal", 12, tint=iron)
        p.bevel_box((foot - 0.022, min(y, y + 0.013 * s) - 0.002, 0.038), (foot + 0.022, max(y, y + 0.013 * s) + 0.002, 0.17), 0.003, "metal", iron)
        q = np.linspace(-0.3, math.pi + 0.5, 11)
        p.tube([*np.c_[x + 0.0165 * np.cos(q), np.full(11, y + 0.017 * s), z + 0.0165 * np.sin(q)], (x - 0.045, y + 0.017 * s, z - 0.05), (x - 0.060, y + 0.017 * s, z - 0.12)], 0.005, "metal", 8, iron)
    for k in range(8):
        c = low + (top - low) * (0.115 + 0.118 * k)
        p.bevel_box((c[0] - 0.048, ym - half + 0.012, c[2] - 0.011), (c[0] + 0.040, ym + half - 0.012, c[2] + 0.011), 0.004, "oak", (wood[0] * 1.06, wood[1] * 1.06, wood[2] * 1.06, 0.25))
    a.solid_box(foot - 0.03, ym - half, FACE, ym + half, 2.1)
    # A book left on a tread, half way down
    c = low + (top - low) * (0.115 + 0.118 * 3)
    with at(p, (c[0] - 0.01, ym + 0.05, c[2] + 0.0113), -78):
        lying(p, np.random.default_rng(2), 1, 0.20, 0.14)


def fix(p: Mesh, n: int) -> None:
    """Turns the last n faces outward from their common middle: for a box put together by hand."""
    faces = p.faces[-n:]
    every = p.verts[-1]
    base = p.count - len(every)
    mid = every.mean(0)
    for i in range(len(p.faces) - n, len(p.faces)):
        q = every[[k - base for k in p.faces[i]]]
        w = np.cross(q[1] - q[0], q[2] - q[0])
        if w @ (q.mean(0) - mid) < 0:
            p.faces[i], p.uvs[i], p.tints[i] = p.faces[i][::-1], p.uvs[i][::-1], p.tints[i][::-1]
    del faces


# --- The garden's end
def by_the_window(a: Asset) -> None:
    seat(a)
    card_file(a)
    chess(a)
    globe(a)


def seat(a: Asset) -> None:
    """Built in under the window: a chest one can sit on, a cushion as long as it is, a rug folded up, two books for whoever comes."""
    p = a.near
    x0, x1, y = -5.27, -3.13, Y1 - 0.46
    p.box((x0, y, 0), (x1, Y1, 0.40), "trim", TRIM, skip="kbt")
    p.bevel_box((x0 - 0.018, y - 0.020, 0.395), (x1 + 0.018, Y1, 0.425), 0.008, "trim", TRIM)
    with at(p, (x0, y, 0)):
        for k in range(3):
            w = (x1 - x0) / 3
            raised_flat(p, k * w + 0.05, 0.13, (k + 1) * w - 0.05, 0.36)
        moulding(p, 0, x1 - x0, SKIRT[:1] + ((0.018, 0.085), (0.008, 0.096), (0.0, 0.100)), "trim", TRIM, -1, -1)
    pad(p, (x0 + 0.01, y + 0.005, 0.425), (x1 - 0.01, Y1 - 0.012, 0.505), 0.034, "cloth_plain", srgb("#6f7a74", "cloth_plain"), 0.010, (10, 4, 1), k=2, wob=0.004, seed=2)
    a.solid_box(x0, y, x1, Y1, 0.5)
    for x, yaw, c in ((x0 + 0.20, 14, srgb("#a86a50", "wallpaper")), (x1 - 0.22, -16, srgb("#8a7a4a", "cloth_plain"))):
        with at(p, (x, Y1 - 0.12, 0.500), yaw, pitch=-14):
            pillow(p, 0.38, "wallpaper" if yaw > 0 else "cloth_plain", c, 5 if yaw > 0 else 8)
    from small import folded

    with at(p, (-4.15, Y1 - 0.23, 0.507), 3):
        folded(p, 0.44, 0.33, 0.085, srgb("#7a3a30", "wool"), "wool", 4)
    with at(p, (-3.72, Y1 - 0.25, 0.512), -24):
        lying(p, np.random.default_rng(14), 2, 0.25, 0.18)


def card_file(a: Asset) -> None:
    """Oak, fifteen drawers: everything they ever lent, to whom, and when it came back. One drawer is out; one card stands up in it."""
    p, rng = a.near, np.random.default_rng(15)
    x0, x1, y0, y1 = -3.02, -2.44, Y1 - 0.44, Y1 - 0.012
    oak: Tint = (0.50, 0.50, 0.55, 0.08)
    z0, dz, w = 0.34, 0.135, (x1 - x0 - 0.05) / 3
    for sx in (x0 + 0.03, x1 - 0.03):
        for sy in (y0 + 0.03, y1 - 0.03):
            p.tube([(sx, sy, 0), (sx, sy, 0.31)], [0.016, 0.023], "oak", 4, oak)
    p.bevel_box((x0 - 0.008, y0 - 0.008, 0.29), (x1 + 0.008, y1, z0), 0.006, "oak", oak)
    top = z0 + 5 * dz + 0.02
    p.box((x0, y0 + 0.012, z0), (x1, y1, top), "oak", oak, skip="fkbt")
    p.bevel_box((x0 - 0.014, y0 - 0.014, top), (x1 + 0.014, y1, top + 0.024), 0.007, "oak", (oak[0] * 1.05, oak[1] * 1.05, oak[2] * 1.05, 0.15))
    p.poly([(x0, y0 + 0.012, z0), (x1, y0 + 0.012, z0), (x1, y0 + 0.012, top), (x0, y0 + 0.012, top)], "oak", dim(oak, 0.35))
    for j in range(5):
        for i in range(3):
            a0, c0 = x0 + 0.025 + i * w, z0 + 0.012 + j * dz
            out = 0.26 if (i, j) == (1, 3) else 0.0
            with at(p, (a0 + w / 2, y0 - out, c0 + dz / 2 - 0.004)):
                hw, hh = w / 2 - 0.005, dz / 2 - 0.006
                p.bevel_box((-hw, -0.006, -hh), (hw, 0.014, hh), 0.004, "oak", dim(oak, float(rng.uniform(0.94, 1.1))))
                p.bevel_box((-0.032, -0.009, -0.004), (0.032, -0.005, 0.026), 0.0015, "chrome", BRASS_C)
                quad(p, -0.028, 0.0, 0.028, 0.022, "trim", PAGE, -0.0094)
                quad(p, -0.016, 0.008, 0.014, 0.0095, "paper", srgb("#2a2826", "paper"), -0.0097)
                q = np.linspace(math.pi, 2 * math.pi, 9)  # a pull like half a cup
                v = [(0.020 * math.cos(t) * k, -0.006 - d, -0.016 + 0.014 * math.sin(t) * k) for k, d in ((1.0, 0.0), (0.86, 0.010), (0.4, 0.014), (0.0, 0.014)) for t in q]
                p.add(np.array(v), [(r * 9 + s, r * 9 + s + 1, (r + 1) * 9 + s + 1, (r + 1) * 9 + s) for r in range(3) for s in range(8)], "chrome", BRASS_C, smooth=True)
                if out:
                    hh -= 0.008
                    for sx in (-1, 1):
                        p.box((sx * hw - (0.007 if sx > 0 else 0), 0.014, -hh), (sx * hw + (0.007 if sx < 0 else 0), out, hh), "oak", dim(oak, 1.1), skip="fk")
                    p.poly([(-hw, 0.014, -hh), (hw, 0.014, -hh), (hw, out, -hh), (-hw, out, -hh)], "oak", oak)
                    for k in range(34):  # its cards
                        y = 0.022 + 0.0068 * k
                        t = float(rng.normal(-6, 2.0))
                        with at(p, (float(rng.normal(0, 0.0015)), y, -hh), pitch=t):
                            up = 0.094 + (0.028 if k == 14 else float(rng.uniform(-0.001, 0.001)))
                            quad(p, -hw + 0.012, 0.0 if k == 14 else 0.05, hw - 0.012, up, "trim", dim(PAGE if k % 9 else BLUE_, float(rng.uniform(0.86, 1.02))))
                            if k == 14:
                                from casmall import lines

                                lines(p, -0.055, 0.055, 0.112, 5, 0.010, rng)
    a.solid_box(x0, y0, x1, y1, top)
    a.solid_box(x0 + 0.2, y0 - 0.26, x1 - 0.2, y0, 1.0)
    with at(p, (x0 + 0.17, (y0 + y1) / 2 + 0.03, top + 0.024)):  # on it: a spike with slips, a stamp and its pad, returned books
        p.lathe([(0.036, 0), (0.037, 0.004), (0.030, 0.010), (0.004, 0.012)], "metal", 20, tint=srgb("#2a2826", "metal"))
        p.tube([(0, 0, 0.010), (0, 0, 0.125), (0, 0, 0.138)], [0.0013, 0.0012, 0.0002], "metal", 6, srgb("#6a6660", "metal"))
        for k in range(12):
            with at(p, (0, 0, 0.014 + 0.0034 * k), float(rng.uniform(-40, 40))):
                level(p, -0.052, -0.030, 0.045, 0.030, 0, "trim", dim(PAGE if k % 4 else CREAM_, float(rng.uniform(0.88, 1.03))))
                level_down(p, -0.052, -0.030, 0.045, 0.030, -0.0002)
    with at(p, (x1 - 0.17, (y0 + y1) / 2, top + 0.024), 6):
        lying(p, np.random.default_rng(31), 5, 0.24, 0.17)


def level_down(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float) -> None:
    p.poly([(x0, y1, z), (x1, y1, z), (x1, y0, z), (x0, y0, z)], "trim", dim(PAGE, 0.8))


def chess(a: Asset) -> None:
    """A game that has been going on since the summer, a move an evening; two plain chairs."""
    p = a.near
    x, y, h = -4.55, 6.22, 0.73
    with at(p, (x, y, 0), 4):
        w, d = 0.42, 0.36
        p.bevel_box((-w, -d, h - 0.026), (w, d, h), 0.007, "walnut", OLDWOOD)
        p.box((-w + 0.05, -d + 0.05, h - 0.105), (w - 0.05, d - 0.05, h - 0.026), "walnut", OLDWOOD, skip="bt")
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.lathe(lean(rounded([(0.011, 0), (0.015, 0.01), (0.018, 0.20), (0.022, 0.42), (0.016, 0.47), (0.026, 0.50), (0.020, 0.53), (0.024, 0.56), (0.024, h - 0.03)], 2)), "walnut", 14, (sx * (w - 0.065), sy * (d - 0.065), 0), OLDWOOD)
        a.solid_box(-w, -d, w, d, h)
        s = 0.045
        with at(p, (-0.02, 0.0, h)):
            p.bevel_box((-4 * s - 0.022, -4 * s - 0.022, 0), (4 * s + 0.022, 4 * s + 0.022, 0.014), 0.004, "walnut", (0.42, 0.36, 0.34, 0.1))
            for i in range(8):
                for j in range(8):
                    level(p, (i - 4) * s, (j - 4) * s, (i - 3) * s, (j - 3) * s, 0.0143, "oak", (0.86, 0.80, 0.72, 0.1) if (i + j) % 2 else (0.24, 0.21, 0.22, 0.1))
            men = {(4, 0): "k", (3, 1): "q", (0, 0): "r", (5, 0): "r", (2, 2): "n", (3, 2): "b", (0, 1): "p", (1, 1): "p", (2, 3): "p", (4, 3): "p", (5, 1): "p", (6, 2): "p", (7, 1): "p"}
            foe = {(6, 7): "k", (3, 6): "q", (0, 7): "r", (5, 7): "r", (5, 5): "n", (6, 6): "b", (0, 6): "p", (1, 5): "p", (2, 6): "p", (4, 4): "p", (5, 6): "p", (6, 5): "p", (7, 6): "p"}
            for who, c in ((men, (0.92, 0.84, 0.70, 0.1)), (foe, (0.20, 0.17, 0.17, 0.1))):
                for (i, j), k in who.items():
                    with at(p, ((i - 3.5) * s, (j - 3.5) * s, 0.0145)):
                        man(p, k, c)
        for k in range(3):  # taken
            with at(p, (0.30 + 0.034 * (k % 2), -0.18 + 0.036 * k, h)):
                man(p, "pnp"[k], (0.92, 0.84, 0.70, 0.1) if k else (0.20, 0.17, 0.17, 0.1))
    for yaw, dy in ((184, -0.52), (4, 0.52)):
        with at(p, (x + (0.02 if yaw > 90 else 0.10), y + dy, 0), yaw + (0 if yaw > 90 else 14)):
            chair(p, "windsor", "walnut", (0.52, 0.44, 0.40, 0.1))
            a.solid_box(-0.20, -0.20, 0.20, 0.20, 0.9)


MEN = {
    "p": [(0.0125, 0), (0.0125, 0.003), (0.0095, 0.007), (0.0052, 0.012), (0.0045, 0.022), (0.0078, 0.0245), (0.0045, 0.026), (0.0072, 0.031), (0.0070, 0.035), (0.0040, 0.0385), (0.0003, 0.0395)],
    "r": [(0.0140, 0), (0.0140, 0.004), (0.0105, 0.008), (0.0070, 0.014), (0.0065, 0.030), (0.0100, 0.034), (0.0100, 0.044), (0.0068, 0.044), (0.0068, 0.039), (0.0003, 0.039)],
    "b": [(0.0140, 0), (0.0140, 0.004), (0.0100, 0.008), (0.0055, 0.016), (0.0045, 0.034), (0.0090, 0.037), (0.0050, 0.039), (0.0080, 0.046), (0.0070, 0.053), (0.0025, 0.060), (0.0032, 0.062), (0.0003, 0.065)],
    "q": [(0.0155, 0), (0.0155, 0.004), (0.0110, 0.009), (0.0060, 0.018), (0.0048, 0.044), (0.0100, 0.047), (0.0055, 0.050), (0.0105, 0.064), (0.0085, 0.064), (0.0050, 0.066), (0.0030, 0.069), (0.0003, 0.071)],
    "k": [(0.0160, 0), (0.0160, 0.004), (0.0115, 0.009), (0.0062, 0.018), (0.0050, 0.050), (0.0105, 0.053), (0.0058, 0.056), (0.0100, 0.071), (0.0070, 0.074), (0.0003, 0.076)],
}


def man(p: Mesh, kind: str, c: Tint) -> None:
    if kind != "n":
        p.lathe(lean(MEN[kind], 0.0009), "walnut" if c[0] < 0.4 else "oak", 9, tint=c)
        if kind == "k":
            mat = "walnut" if c[0] < 0.4 else "oak"
            p.box((-0.0014, -0.0012, 0.075), (0.0014, 0.0012, 0.086), mat, c)
            p.box((-0.0042, -0.0012, 0.0785), (0.0042, 0.0012, 0.0815), mat, c)
        return
    mat = "walnut" if c[0] < 0.4 else "oak"
    p.lathe([(0.0140, 0), (0.0140, 0.004), (0.0105, 0.008), (0.0080, 0.012)], mat, 12, tint=c)
    o = [(-0.008, 0.012), (0.009, 0.012), (0.0095, 0.024), (0.006, 0.036), (0.001, 0.046), (-0.002, 0.050), (-0.004, 0.044), (-0.0125, 0.036), (-0.0125, 0.031), (-0.006, 0.031), (-0.003, 0.028), (-0.008, 0.020)]
    n = len(o)
    v = np.array([(x, y, z) for y in (-0.0045, 0.0045) for x, z in o])
    p.add(v, [range(n)[::1], tuple(range(2 * n - 1, n - 1, -1)), *((i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n))], mat, c)


def globe(a: Asset) -> None:
    """On three legs, as high as a child of ten: seas gone green, every country as it was in 1953."""
    p = a.near
    with at(p, (-5.36, 5.42, 0), 30):
        wood = OLDWOOD
        for k in range(3):
            q = k * 2.0944
            p.tube(_curve(np.array([(0.21 * math.cos(q), 0.21 * math.sin(q), 0.0), (0.185 * math.cos(q), 0.185 * math.sin(q), 0.03), (0.12 * math.cos(q), 0.12 * math.sin(q), 0.30), (0.17 * math.cos(q), 0.17 * math.sin(q), 0.52), (0.245 * math.cos(q), 0.245 * math.sin(q), 0.625)]), 3), np.interp(np.linspace(0, 1, 13), (0, 0.15, 0.5, 1), (0.018, 0.012, 0.017, 0.013)), "walnut", 10, wood)
        p.lathe([(0.018, 0.27), (0.03, 0.285), (0.03, 0.30), (0.10, 0.305), (0.105, 0.315), (0.02, 0.325)], "walnut", 20, tint=wood)
        p.lathe([(0.222, 0.632), (0.262, 0.632), (0.266, 0.638), (0.262, 0.646), (0.222, 0.646), (0.222, 0.632)], "walnut", 44, tint=(0.75, 0.66, 0.58, 0.1))
        r = 0.205
        with at(p, (0, 0, 0.64), 0, roll=23):
            nu, nv = 40, 18
            u, v = np.meshgrid(np.linspace(0, 2 * math.pi, nu + 1), np.linspace(-math.pi / 2, math.pi / 2, nv + 1))
            q = np.stack([r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u), r * np.sin(v)], -1)
            sea, land = np.array((0.36, 0.46, 0.40)), [np.array(w) for w in ((0.62, 0.50, 0.28), (0.60, 0.42, 0.28), (0.50, 0.52, 0.28), (0.66, 0.56, 0.38))]
            f, t = [], []
            for j in range(nv):
                for i in range(nu):
                    lon, lat = (i + 0.5) / nu * 360 - 180, (j + 0.5) / nv * 180 - 90
                    k = continent(lon, lat)
                    f.append((j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i))
                    t.append((*(sea if k < 0 else land[k % 4]), 0.0))
            from things import patch

            patch(p, q.reshape(-1, 3), f, "paint", t, smooth=True)
            w = np.linspace(-math.pi / 2 - 0.1, math.pi / 2 + 0.1, 25)
            for y in (-0.004, 0.004):
                del y
            p.tube(np.c_[0.219 * np.cos(w), 0 * w, 0.219 * np.sin(w)], 0.0052, "chrome", 6, BRASS_C)
        a.solid_circle((0, 0), 0.24, 0.85)


def continent(lon: float, lat: float) -> int:
    """Roughly which land lies there, or -1: enough for a globe seen from two steps away."""
    for k, (x, y, a, b, turn) in enumerate(((-100, 48, 32, 17, -12), (-62, -14, 15, 26, 14), (18, 6, 19, 26, 0), (14, 52, 16, 11, 20), (88, 50, 52, 19, 0), (78, 22, 11, 13, 0), (108, 22, 16, 14, 0), (134, -25, 17, 11, 0), (-42, 72, 13, 9, 0), (0, -86, 400, 14, 0), (-104, 24, 9, 12, -30), (24, -24, 10, 11, 0), (48, 25, 9, 9, 0))):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        u, v = lon - x, lat - y
        u, v = u * c + v * s, -u * s + v * c
        if (u / a) ** 2 + (v / b) ** 2 < 1 + 0.18 * math.sin(lon * 0.31 + lat * 0.17) + 0.12 * math.sin(lon * 0.13 - lat * 0.4):
            return k
    return -1


# --- The tree
def fir(a: Asset) -> None:
    """Small, on a stool between the front windows: stars, snowflakes and chains cut out by forty years of children, a few white lights."""
    p, rng = a.near, np.random.default_rng(1992)
    x, y, h = -3.80, 0.66, 0.40
    with at(p, (x, y, 0)):
        a.solid_circle((0, 0), 0.32)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube([(sx * 0.16, sy * 0.16, 0), (sx * 0.125, sy * 0.125, h - 0.03)], [0.014, 0.017], "oak", 10, (0.55, 0.52, 0.5, 0.1))
        p.lathe([(0.0005, h - 0.032), (0.198, h - 0.032), (0.204, h - 0.026), (0.204, h - 0.008), (0.197, h), (0.0005, h)], "oak", 32, tint=(0.6, 0.58, 0.55, 0.12))
        with at(p, (0, 0, h)):
            began = len(p.faces)
            tree(a, "library", rng, h=1.42, r=0.46, lights="warm", minis=26, c7=0, balls=0, tinsel=0, fronds=74, seen=90, string=60, stand=0.13, skirt="", whole=True, lean=1.0, top="none")
            del began
            paper(p, rng)
        cable(p, [(0.03, -0.10, h + 0.012), (0.10, -0.19, h + 0.006), (0.12, -0.23, h - 0.08), (0.13, -0.26, 0.10), (0.16, -0.32, 0.006), (0.28, -0.42, 0.006), (0.42, -0.452, 0.16), (0.44, -0.452, 0.30)], 0.0022, srgb("#24402c", "plastic"), 5, 3)
    outlet(p, "S", x + 0.44, Y0, 0.34)


def paper(p: Mesh, rng: np.random.Generator) -> None:
    """Cut out and hung up: thirteen of them have a name pencilled on the back."""
    gold, red, white = srgb("#b8923c", "metal"), srgb("#8e2a24", "paper"), (0.95, 0.93, 0.88, 0)
    for k in range(22):
        t = 0.10 + 0.78 * ((k + 0.5) / 22)
        q = k * 2.39996
        r, z = 0.44 * (1.02 - t) ** 0.9 * 0.97, 0.20 + 1.12 * t
        c = (r * math.cos(q), r * math.sin(q), z)
        with at(p, c, math.degrees(q) + 90 + float(rng.normal(0, 12))):
            p.tube([(0, 0, 0.0), (0, 0, 0.035)], 0.0005, "cloth_plain", 4, (0.8, 0.75, 0.6, 0), caps=False)
            if k % 3 == 0:
                flake(p, 0.047, white, k)
            elif k % 3 == 1:
                for s in (-1, 1):
                    n, w = 10, 0.036
                    o = [((w if i % 2 == 0 else w * 0.42) * math.cos(math.pi / 2 + i * math.pi / 5), (w if i % 2 == 0 else w * 0.42) * math.sin(math.pi / 2 + i * math.pi / 5) - w) for i in range(n)]
                    v = np.array([(0, -s * 0.007, -w), *((x, 0, zz) for x, zz in o)])
                    p.add(v, [(0, 1 + i, 1 + (i + 1) % n)[::s] for i in range(n)], "metal" if k % 2 else "paper", gold if k % 2 else red)
            else:  # a short chain of paper rings
                for m in range(4):
                    ring = np.linspace(0, 2 * math.pi, 11)
                    e = np.c_[0.011 * np.cos(ring), 0.011 * np.sin(ring)]
                    for y0_, y1_, turn in ((-0.005, 0.005, 1),):
                        v = np.array([(u, yy, w - 0.012 - 0.0175 * m) if m % 2 else (yy, u, w - 0.012 - 0.0175 * m) for yy in (y0_, y1_) for u, w in e])
                        f = [(i, i + 1, 12 + i, 11 + i) for i in range(10)]
                        c_ = (red, srgb("#2f5a44", "paper"), srgb("#b08a3a", "paper"), white)[(k + m) % 4]
                        p.add(v, [g[::turn] for g in f], "paper", c_, smooth=True)
                        p.add(v, [g[:: -turn] for g in f], "paper", dim(c_, 0.8), smooth=True)
    with at(p, (0.012, 0, 1.425)):  # on top a star of straw
        straw = srgb("#c8a45a", "cloth_plain")
        for i in range(8):
            q = i * math.pi / 8
            p.tube([(-0.085 * math.cos(q), -0.004 + 0.001 * i, -0.085 * math.sin(q)), (0.085 * math.cos(q), -0.004 + 0.001 * i, 0.085 * math.sin(q))], 0.0021, "cloth_plain", 6, straw)
        p.tube([(-0.006, 0, 0), (0.006, 0, 0)], 0.011, "cloth_plain", 10, srgb("#8e2a24", "cloth_plain"))


def flake(p: Mesh, r: float, c: Tint, seed: int) -> None:
    """Folded six times and cut into with blunt scissors."""
    rng = np.random.default_rng(seed)
    a, b = float(rng.uniform(0.34, 0.5)), float(rng.uniform(0.62, 0.78))
    pts = []
    for i in range(6):
        for u, w in ((0.0, 1.0), (0.09, b), (0.20, b * 1.06), (0.16, a * 1.1), (0.5, a)):
            t = (i + u) * math.pi / 3
            pts.append((r * w * math.cos(t), r * w * math.sin(t) - r))
            if u not in (0.0, 0.5):
                pass
        for u, w in ((0.84, a * 1.1), (0.80, b * 1.06), (0.91, b)):
            t = (i + u) * math.pi / 3
            pts.append((r * w * math.cos(t), r * w * math.sin(t) - r))
    n = len(pts)
    v = np.array([(0, 0, -r), *((x, 0.0015 * math.sin(i * 2.0), z) for i, (x, z) in enumerate(pts))])
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    p.add(v, f, "trim", c)
    p.add(v + (0, 0.0006, 0), [g[::-1] for g in f], "trim", dim(c, 0.95))


__all__ = ["CASING", "FACE", "THICK", "library", "light_bulb", "pencil", "raised", "raised_flat", "spectacles"]
