"""The bath, where the drinks are: the washing machine stands open, full of ice and bottles, for the garage's tub ran out at nine. Somebody has just washed their hands. On the misted mirror a finger has drawn a crown. Axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from dafit import basin, tub, water_closet
from forms import hung, laundered, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, srgb
from pagarage import beer
from paseats import rounder
from pathings import crown, drawn_back, glass, milk_bottle
from things import at, ball, dim, disc, glow, quad
from walls import on, outlet, register, switch

BRASS = srgb("#a87c34", "chrome")
WHITE = srgb("#dcd8ca", "enamel")
STEAM: list[list[float]] = []


def cubes(p: Mesh, own: np.random.Generator, r: float, z: float, n: int) -> None:
    """Ice out of trays, heaped, higher in the middle; some wet and clear, most white at heart."""
    p.lathe([(0.0005, z + 0.035), (r * 0.5, z + 0.024), (r * 0.99, z - 0.01)][::-1], "ice", 24, tint=(0.62, 0.68, 0.72, 0))
    done: list[tuple[float, float]] = []
    for _ in range(n * 12):
        if len(done) >= n:
            break
        q, d = own.uniform(0, 6.28), r * 0.90 * math.sqrt(own.uniform(0, 1))
        x, y = d * math.cos(q), d * math.sin(q)
        if any(math.hypot(x - a, y - b) < 0.030 for a, b in done):
            continue
        done.append((x, y))
        s = 0.0145 + 0.002 * own.uniform(-1, 1)
        with at(p, (x, y, z + 0.034 - 0.030 * (d / r) ** 2 + own.uniform(0, 0.010)), float(own.uniform(0, 360)), float(own.uniform(-40, 40)), float(own.uniform(-40, 40))):
            p.bevel_box((-s, -s, -s * 0.8), (s, s, s * 0.8), 0.004, "ice", dim((0.86, 0.90, 0.93, 0), float(own.uniform(0.85, 1.1))))


def rounded_(t: np.ndarray, x0: float, y0: float, x1: float, y1: float, r: float) -> np.ndarray:
    """Where rays from the origin at angles t meet a rectangle with round corners."""
    o = oblong(x0, y0, x1, y1, r, 12)
    a = np.unwrap(np.arctan2(o[:, 1], o[:, 0]))
    k = np.argsort(a % (2 * math.pi))
    a, o = (a % (2 * math.pi))[k], o[k]
    a, o = np.r_[a[-1] - 2 * math.pi, a, a[0] + 2 * math.pi], np.vstack([o[-1], o, o[0]])
    j = np.clip(np.searchsorted(a, t, "right") - 1, 0, len(a) - 2)
    p0, e, d = o[j], o[j + 1] - o[j], np.c_[np.cos(t), np.sin(t)]
    s = (p0[:, 1] * d[:, 0] - p0[:, 0] * d[:, 1]) / (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0])
    return p0 + e * np.clip(s, 0, 1)[:, None]


def washer(a: Asset) -> None:
    """A top loader, its lid propped with a wooden spoon because it falls shut by itself; in its drum the ice, and in that what must be cold."""
    p = a.near
    own = np.random.default_rng(21)
    with on(p, "N", 7.16, 7.62):
        p.box((-0.32, -0.63, 0), (0.32, -0.03, 0.035), "rubber", (0.7, 0.7, 0.7, 0), skip="bt")
        cy, r = -0.355, 0.232
        t = np.unique(np.r_[np.arange(56) / 56 * 2 * math.pi, *(q + np.linspace(-0.16, 0.16, 9) for q in (0.732, 2.410, 3.873, 5.552))])  # closer at the corners
        m = len(t)
        shell = lambda d, z: np.c_[rounded_(t, -0.34 + d, -0.66 + d - cy, 0.34 - d, -0.02 - d - cy, 0.045 - d) + (0, cy), np.full(m, z)]
        bend_ = [(0.015 * (1 - math.cos(q)), 0.885 + 0.015 * math.sin(q)) for q in np.linspace(0, math.pi / 2, 6)]
        loops(p, [shell(0, 0.03), *(shell(d, z) for d, z in bend_)], "enamel", WHITE)
        out = shell(0.015, 0.9)
        hole = lambda q, z: np.c_[q * np.cos(t), cy + q * np.sin(t), np.full(m, z)]
        p.add(np.vstack([out, hole(r + 0.012, 0.9)]), [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], "enamel", WHITE)
        loops(p, [hole(r + 0.012, 0.9), hole(r + 0.004, 0.897), hole(r, 0.888), hole(r - 0.004, 0.74)], "enamel", srgb("#9aa6aa", "enamel"))
        with at(p, (0, cy, 0)):
            cubes(p, own, r - 0.004, 0.822, 46)
        for i, (x, y, dye, tall, lean, turn) in enumerate(((-0.10, -0.30, "#6a3a14", 0.23, 14, 20), (0.02, -0.43, "#1f4a2a", 0.24, 18, 130), (0.12, -0.34, "#6a3a14", 0.23, 12, 250), (-0.02, -0.24, "#1f4a2a", 0.24, 16, 310), (-0.13, -0.45, "#6a3a14", 0.23, 20, 80))):
            with at(p, (x, y, 0.755), turn, pitch=lean):
                beer(p, dye, tall)
        with at(p, (0.10, -0.47, 0.775), 40, pitch=16):
            milk_bottle(p, 0.85, "nog")
        with at(p, (0, -0.075, 0.905), pitch=-70):  # the lid
            o = lambda d, z: raise_(oblong(-0.28 + d, -0.52 + d, 0.28 - d, -d, 0.045 - d, 7), z)
            lid = [(0.013 * (1 - math.cos(q)), 0.013 + 0.013 * math.sin(q)) for q in np.linspace(-math.pi / 2, math.pi / 2, 11)]
            loops(p, [o(d, z) for d, z in lid], "enamel", WHITE, cap=True, first=True)
        # The spoon that holds it: from the rim up under the lid
        tip = np.array((0.262, -0.075 - 0.40 * math.cos(math.radians(70)), 0.905 + 0.40 * math.sin(math.radians(70))))
        foot = np.array((0.300, -0.50, 0.902))
        way = tip - foot
        p.tube([foot, foot + way * 0.6, foot + way * 0.80, foot + way * 0.9, tip], [0.006, 0.0065, 0.010, 0.019, 0.012], "wood_raw", 12, srgb("#a8804c", "wood_raw"))
        soft(p, (-0.34, -0.062, 0.90), (0.34, -0.004, 1.03), 0.015, "enamel", WHITE, "b")
        for x, q in ((-0.22, 0.026), (0.22, 0.020), (0.12, 0.012)):
            with at(p, (x, -0.0625, 0.972), pitch=90):
                p.lathe([(q, 0), (q, 0.014), (q * 0.85, 0.020), (0.0004, 0.021)], "chrome", 22)
        a.sound("ice", (0, -0.35, 0.86))
        a.solid_box(-0.34, -0.66, 0.34, 0)


def at_the_basin(a: Asset) -> None:
    p = a.near
    with on(p, "W", 6.40, 6.12):
        basin(p)
        for s in (-1, 1):
            p.lathe([(0.022, 0), (0.019, 0.006), (0.011, 0.012), (0.0105, 0.028), (0.021, 0.034), (0.022, 0.047), (0.016, 0.052), (0.0005, 0.053)], "chrome", 18, (s * 0.105, -0.052, 0.80))
        for i, r in enumerate((0.0036, 0.0052)):  # a drop at the spout, one on its way
            ball(p, (0.0, -0.1505, 0.842 - 0.055 * i), r, "ice", (0.8, 0.86, 0.9, 0), 10, 7, 1.3)
        a.sound("drip", (0, -0.17, 0.70))
        # The mirror: misted by the hot tap, wiped nowhere; a crown drawn on it
        soft(p, (-0.30, -0.020, 1.16), (0.30, 0, 1.86), 0.005, "oak", (0.5, 0.42, 0.36, 0.06), "k")
        quad(p, -0.265, 1.195, 0.265, 1.825, "chrome", (0.58, 0.60, 0.61, 0), -0.0206)
        mist = srgb("#a4acae", "glaze")
        rim = [(-0.265, 1.195), (0.265, 1.195), (0.265, 1.60), (0.18, 1.665), (0.06, 1.70), (-0.08, 1.695), (-0.20, 1.655), (-0.265, 1.59)]
        p.poly([(x, -0.0212, z) for x, z in rim], "paint", mist)
        line = np.array([(-0.105, 1.345), (-0.125, 1.505), (-0.060, 1.425), (-0.004, 1.545), (0.052, 1.428), (0.122, 1.512), (0.104, 1.340), (-0.105, 1.345)])
        wet = srgb("#39454a", "glaze")
        for j in range(len(line) - 1):
            u, v = line[j], line[j + 1]
            d = (v - u) / np.linalg.norm(v - u)
            n = np.array((-d[1], d[0])) * 0.0068
            q = [u - d * 0.004 - n, v + d * 0.004 - n, v + d * 0.004 + n, u - d * 0.004 + n]
            p.poly([(x, -0.0215 - 0.00012 * j, z) for x, z in (q if np.cross(q[1] - q[0], q[2] - q[1]) > 0 else q[::-1])], "chrome", wet)
        for x, z, long in ((-0.104, 1.343, 0.09), (0.052, 1.424, 0.13), (0.103, 1.339, 0.05)):  # it has run
            quad(p, x - 0.0022, z - long, x + 0.0022, z, "chrome", wet, -0.0226)
        # Three round bulbs over it
        soft(p, (-0.24, -0.030, 1.92), (0.24, 0, 1.985), 0.006, "chrome", PLAIN, "k")
        for x in (-0.16, 0.0, 0.16):
            with at(p, (x, -0.030, 1.952), pitch=90):
                p.lathe([(0.019, 0), (0.019, 0.016), (0.014, 0.020)], "chrome", 16)
            ball(p, (x, -0.082, 1.952), 0.036, "lit", glow("#ffd9a6", 1.25), 20, 12)
        a.lamp("ceiling", (0, -0.17, 1.952), 0.34, size=0.10, room="bath")
        with at(p, (0.20, -0.36, 0.803), 25):  # soap, worn, wet
            soft(p, (-0.036, -0.022, 0), (0.036, 0.022, 0.017), 0.010, "glaze", srgb("#d8b0a8", "glaze"))
    # One towel on its rail that has been used, a pile that nobody dares
    with on(p, "W", 6.40, 6.78, 1.12):
        p.tube([(-0.20, -0.055, 0), (0.20, -0.055, 0)], 0.008, "chrome", 14)
        for s in (-1, 1):
            p.tube([(s * 0.20, 0, 0), (s * 0.20, -0.055, 0)], 0.007, "chrome", 12)
        with at(p, (0.015, -0.045, 0.012)):
            hung(p, [(0, 0.155), (0.6, 0.15), (1, 0.165)], 0.52, "cloth_plain", srgb("#b23a3a", "cloth_plain"), full=1.12, nu=12, nv=12, deep=0.022, off=0.012, held=0.03, seed=3)


def corner(a: Asset) -> None:
    """The tub, with all that people leave on the edge of a tub at a party."""
    p = a.near
    with at(p, (9.22, 4.70, 0), 180):
        tub(a, 0.0, -1.52, 0.72, 0.0)
    with on(p, "E", 9.22, 6.02):
        with at(p, (0, 0, 0.62), pitch=90):
            p.lathe([(0.03, 0), (0.026, 0.006), (0.021, 0.01)], "chrome", 18)
        p.tube([(0, -0.004, 0.62), (0, -0.09, 0.62), (0, -0.125, 0.612), (0, -0.135, 0.59)], [0.021, 0.021, 0.019, 0.016], "chrome", 16)
        for x in (-0.1, 0.1):
            with at(p, (x, 0, 0.80), pitch=90):
                p.lathe([(0.033, 0), (0.028, 0.01), (0.013, 0.014), (0.012, 0.034), (0.025, 0.04), (0.027, 0.056), (0.02, 0.063), (0.0005, 0.064)], "chrome", 18)
        with at(p, (0.1, -0.085, 0.745), 12, pitch=-14):  # a crown hung over the tap
            crown(p, "show", seed=4)
    for i, (x, y, kind, who, much, what) in enumerate(((8.535, 5.05, "coupe", "icicles", 0.5, "ginger"), (8.54, 5.30, "rocks", "show", 0.25, "whisky"), (9.185, 5.55, "tall", "kids", 0.6, "cola"))):
        with at(p, (x, y, 0.422), 50 * i):
            glass(p, kind, who, much, what, 18, seed=80 + i)
    with on(p, "N", 8.36, 7.62):
        with rounder(p, 12):
            water_closet(p)
        a.solid_box(-0.22, -0.65, 0.22, 0)
        with at(p, (0.0, -0.10, 0.733)):  # on its tank a pile of guest towels, ironed, that nobody dares to touch
            laundered(p, 0.30, 0.15, 4, 0.016, "cloth_plain", srgb("#d8cfb4", "cloth_plain"), seed=4)
        roll(p)
    # A mat, wet feet were on it
    v = raise_(oblong(8.02, 4.95, 8.46, 5.75, 0.05, 5), 0.0)
    loops(p, [v, raise_(oblong(8.02, 4.95, 8.46, 5.75, 0.05, 5), 0.010), raise_(oblong(8.028, 4.958, 8.452, 5.742, 0.045, 5), 0.014)], "carpet", srgb("#8a3a34", "carpet"), cap=True)
    for x0, x1, tie, seed in ((-0.48, -0.20, -0.44, 3), (0.20, 0.48, 0.44, 6)):
        with at(p, (9.10, 5.40, 0), -90):
            drawn_back(p, x0, x1, 1.02, 2.10, srgb("#c8b878", "curtain"), seed=seed, tied=0.45, tie_to=tie, folds=3, mm=(2.0, 5.0))
    with at(p, (9.10, 5.40, 0), -90):
        p.tube([(-0.56, 0, 2.115), (0.56, 0, 2.115)], 0.0085, "chrome", 12, BRASS)


def roll(p: Mesh) -> None:
    """The paper's roll on the wall beside, its end hanging longer than it should."""
    with at(p, (-0.34, -0.055, 0.72)):
        p.tube([(-0.055, 0, 0), (0.055, 0, 0)], 0.050, "paper", 28, (0.9, 0.88, 0.84, 0))
        p.tube([(-0.066, 0, 0), (0.066, 0, 0)], 0.008, "chrome", 12)
        for s in (-1, 1):
            p.tube([(s * 0.064, 0, 0), (s * 0.064, 0.055, 0)], 0.006, "chrome", 10)
        q = [(-0.0502, 0.0), (-0.0506, -0.08), (-0.047, -0.17)]
        for turn in (1, -1):
            v = np.array([(x, y - 0.0003 * turn, z) for y, z in q for x in (-0.052, 0.052)])
            p.add(v, [(2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1)[::turn] for j in range(2)], "paper", (0.9, 0.88, 0.84, 0))


def bath(a: Asset) -> None:
    p = a.near
    washer(a)
    at_the_basin(a)
    corner(a)
    switch(p, "S", 7.78, 4.65, 1, (1,))
    outlet(p, "N", 7.68, 7.62)
    register(p, "S", 8.2, 4.65, 0.30)
    disc(p, (7.9, 6.3, 0.0012), 0.045, "chrome", PLAIN, 24)  # the drain in the floor, for the machine
