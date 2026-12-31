"""The hall, which he has made into something like the waiting room of a country station: hooks, a bench, his lunch pail; the plan of who works when; three photographs down the passage. One comes in under a bridge."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from boots import boot
from endeeds import piece
from enline import BRASS, GREEN, IRON, WOOD
from enplan import CEIL
from enstairs import FOOT, RISE
from forms import bend, cling, loops, mark, oblong, raise_, soft
from forms import hung as let_hang
from gcloth import hung_up
from kit import PLAIN, Asset, Mesh, Tint, srgb
from lying import stamp
from prints import framed
from small import cable, plugged
from things import at, ball, dim, grained, level, puff, quad, star
from walls import on, outlet

DENIM = srgb("#34435a", "cloth_plain")
STEAM: list[list[float]] = []


def toe(v: np.ndarray) -> np.ndarray:
    return v


# --- What hangs on the hooks
def coat(p: Mesh) -> None:
    """His: blanket-lined denim, long, corduroy at the collar, dark at the shoulders where the snow has melted on it. On the third trick there is no such thing as a new coat."""
    first = len(p.faces)
    hung_up(p, 0.88, 0.195, 0.265, "cloth_plain", DENIM, seed=7, lap=0.03, deep=0.07, stiff=0.55, arm=0.62, r=0.062, lapel=(0.13, 0.05), facing=srgb("#5a3d26", "cloth_plain"), lining=srgb("#6a5a4a", "wool"), buttons=(0.17, 0.32, 0.47, 0.62), bone=srgb("#8a7a50", "metal"), nu=26, nv=16)
    v, m = np.vstack(p.verts), np.linalg.inv(p.frames[-1])
    for i in range(first, len(p.faces)):  # wet
        q = v[list(p.faces[i])] @ m[:3, :3].T + m[:3, 3]
        k = 1 - 0.38 * np.clip((q[:, 2] + 0.26 + 0.03 * np.sin(q[:, 0] * 40)) / 0.12, 0, 1)
        t = np.array(np.broadcast_to(p.tints[i], (len(q), 4)), float)
        t[:, :3] *= k[:, None]
        p.tints[i] = t


def vest(p: Mesh) -> None:
    """Orange, with two bands that throw light back; every trackman's in the country. It is stiff with cold."""
    orange = srgb("#c2521a", "cloth_plain")
    start = mark(p)
    _ = start
    x = let_hang(p, ((0.0, 0.215), (0.45, 0.20), (0.80, 0.175), (0.93, 0.15), (1.0, 0.055)), 0.62, "cloth_plain", orange, full=1.12, nu=15, nv=13, deep=0.05, off=0.02, held=0.03, seed=5, folds=1.8)
    for u in (-0.095, 0.095):
        s = mark(p)
        p.add(np.array([(u + e, 0.0, z) for z in np.linspace(-0.60, -0.10, 9) for e in (-0.018, 0.018)]), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(8)], "chrome", (0.55, 0.56, 0.52, 0.1), smooth=True)
        cling(p, s, x, 0.006)
    s = mark(p)
    p.add(np.array([(u, 0.0, z) for z in (-0.44, -0.40) for u in np.linspace(-0.185, 0.185, 12)]), [(i, i + 1, 13 + i, 12 + i) for i in range(11)], "chrome", (0.55, 0.56, 0.52, 0.1), smooth=True)
    cling(p, s, x, 0.0075)


def cap(p: Mesh) -> None:
    """Hickory stripe, washed until it is soft, by its strap on the hook: crown toward the wall, the peak down."""
    n, blue, white = 28, srgb("#4a5a78", "cloth_plain"), srgb("#c8c6bc", "cloth_plain")
    a = np.arange(n) / n * 2 * math.pi
    rows = [np.c_[rx * np.cos(a), ry * np.sin(a), np.full(n, z) + 0.004 * np.sin(5 * a + k)] for k, (rx, ry, z) in enumerate(((0.083, 0.098, 0.0), (0.085, 0.100, 0.028), (0.096, 0.112, 0.046), (0.100, 0.116, 0.070), (0.088, 0.102, 0.088), (0.045, 0.055, 0.094), (0.004, 0.004, 0.092)))]
    v = np.vstack(rows)
    for i in range(n):
        for j in range(6):
            t = blue if i % 2 else white
            p.add(v[[j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i]], [(0, 1, 2, 3)], "cloth_plain", dim(t, 0.8 if j == 0 else 1.0), smooth=True)
    u = np.linspace(-1.05, 1.05, 11)
    rim = np.c_[0.084 * np.sin(u), -0.099 * np.cos(u), 0 * u + 0.006]
    out = np.c_[0.098 * np.sin(u), -0.099 * np.cos(u) - 0.058 * np.cos(u * 1.45).clip(0), 0 * u - 0.012 * np.cos(u)]
    for s, z in ((1, 0.0015), (-1, -0.0015)):
        p.add(np.vstack([rim, out]) + (0, 0, z), [(i, i + 1, 12 + i, 11 + i)[::-s] for i in range(10)], "cloth_plain", dim(blue, 0.9), smooth=True)


def pail(p: Mesh) -> None:
    """The lunch pail: black tin, a round lid with a clip for the flask, open as he set it down. In it a crust in waxed paper; the flask stands beside it, its cup wet."""
    tin = srgb("#1d1f22", "metal")
    o = lambda g, z: raise_(oblong(-0.125 + g, -0.058 + g, 0.125 - g, 0.058 - g, 0.012, 3), z)
    loops(p, [o(0.003, 0.0), o(0, 0.003), o(0, 0.115), o(0.002, 0.117)], "metal", tin, first=True)
    loops(p, [o(0.004, 0.117), o(0.004, 0.006)], "metal", dim(tin, 1.8), cap=True)
    puff(p, (-0.085, -0.035, 0.008), (0.01, 0.035, 0.045), 0.012, "paper", (0.92, 0.90, 0.82, 0), 0.004, skip="b", wob=0.006, seed=4)
    ball(p, (0.062, 0.0, 0.034), 0.029, "paint", srgb("#8a2a1c"), 16, 9, 0.95)
    p.tube([(0.062, 0, 0.060), (0.066, 0.002, 0.072)], 0.0014, "wood_raw", 5, srgb("#4a3626", "wood_raw"))
    with at(p, (0, 0.058, 0.118), pitch=-102):  # the lid, a half barrel, thrown back on its hinge
        t = np.linspace(0, math.pi, 13)
        arc = np.c_[0.058 - 0.058 * np.cos(t), 0.050 * np.sin(t)]
        n = len(arc)
        for g, turn, k in ((0.0, 1, 1.0), (0.0015, -1, 1.8)):
            q = arc * (1 - 2 * g / 0.116) + (g, 0)
            v = np.array([(x, -y, z) for x in (-0.125 + g, 0.125 - g) for y, z in q])
            p.add(v, [(i, i + 1, n + i + 1, n + i)[::turn] for i in range(n - 1)], "metal", dim(tin, k), smooth=True)
            p.poly(v[:n][::turn], "metal", dim(tin, k)), p.poly(v[n:][::-turn], "metal", dim(tin, k))
    p.tube(bend([(-0.045, -0.059, 0.085), (-0.043, -0.073, 0.080), (0, -0.079, 0.078), (0.043, -0.073, 0.080), (0.045, -0.059, 0.085)], 3), 0.004, "metal", 8, dim(tin, 1.5), caps=False)
    for x in (-0.08, 0.08):
        p.bevel_box((x - 0.011, -0.0635, 0.088), (x + 0.011, -0.058, 0.112), 0.002, "chrome")


def flask(p: Mesh) -> None:
    green = srgb("#2f5040", "metal")
    p.lathe([(0.034, 0), (0.036, 0.004), (0.036, 0.018)], "chrome", 22)
    p.lathe([(0.0362, 0.018), (0.0365, 0.020), (0.0365, 0.205), (0.0362, 0.207)], "metal", 22, tint=green)
    for z in (0.150, 0.158, 0.166):
        p.lathe([(0.0367, z), (0.0367, z + 0.0025)], "metal", 22, tint=srgb("#b8a878", "metal"))
    p.lathe([(0.0362, 0.207), (0.034, 0.214), (0.022, 0.232), (0.021, 0.246), (0.0195, 0.248), (0.0004, 0.248)], "chrome", 22)
    p.lathe([(0.0004, 0.240), (0.0185, 0.240), (0.0185, 0.262), (0.016, 0.265), (0.0004, 0.266)], "wood_raw", 16, tint=srgb("#a88a60", "wood_raw"))


def flask_cup(p: Mesh) -> None:
    p.lathe([(0.0275, 0), (0.0295, 0.003), (0.0345, 0.052), (0.0355, 0.053), (0.0335, 0.052), (0.029, 0.006), (0.0004, 0.005)], "chrome", 20)
    p.lathe([(0.0292, 0.008), (0.0004, 0.0082)], "glaze", 18, tint=srgb("#3a1d0c", "glaze"))


def seat(a: Asset) -> None:
    """A platform bench cut to the wall's length: three slats on iron feet."""
    p = a.near
    with on(p, "W", -1.05, 1.30):
        wood: Tint = (0.33, 0.31, 0.31, 0.06)
        for i in range(3):
            soft(p, (-0.40, -0.29 + 0.092 * i, 0.425), (0.40, -0.21 + 0.092 * i, 0.45), 0.006, "oak", dim(wood, 1 + 0.06 * (i - 1)))
        for x in (-0.32, 0.32):
            p.tube(bend([(x, -0.27, 0.0), (x, -0.255, 0.05), (x, -0.215, 0.25), (x, -0.255, 0.41), (x, -0.27, 0.424)], 3), 0.0095, "metal", 9, IRON, caps=False)
            p.tube(bend([(x, -0.035, 0.0), (x, -0.045, 0.05), (x, -0.085, 0.25), (x, -0.045, 0.41), (x, -0.035, 0.424)], 3), 0.0095, "metal", 9, IRON, caps=False)
            p.box((x - 0.012, -0.28, 0.416), (x + 0.012, -0.03, 0.425), "metal", IRON)
            t = np.linspace(0, 2 * math.pi, 15)
            p.tube(np.c_[np.full(15, x), -0.15 + 0.055 * np.cos(t), 0.25 + 0.055 * np.sin(t)], 0.006, "metal", 7, IRON, caps=False)
        with at(p, (-0.13, -0.155, 0.4505), 6):
            pail(p)
        with at(p, (0.10, -0.115, 0.4505)):
            flask(p)
        with at(p, (0.19, -0.175, 0.4505)):
            flask_cup(p)
        a.solid_box(-0.40, -0.28, 0.40, 0, 0.5)


# --- Whoever comes home at an odd hour
def case(p: Mesh) -> None:
    """The one that stood on the bench of the small platform, sixty-four times as large: brown fibre, corners of tin, two clasps, a strap; snow in the seams of its lid. It leans on the wall by a finger."""
    fibre, tin = srgb("#b87d4a", "plastic"), srgb("#8f8a7c", "metal")
    with at(p, (0, -0.045, 0.006), pitch=-3.5):  # on its long side, its handle up; x along the wall
        side = lambda g, y: np.c_[oblong(-0.28 + g, 0.0 + g, 0.28 - g, 0.40 - g, 0.026, 4)[:, 0], np.full(len(oblong(0, 0, 1, 1, 0.1, 4)), y), oblong(-0.28 + g, 0.0 + g, 0.28 - g, 0.40 - g, 0.026, 4)[:, 1]]
        loops(p, [side(0.012, 0.0), side(0.003, -0.004), side(0.0, -0.012), side(0.0, -0.118)], "plastic", fibre, first=True)
        loops(p, [side(-0.0015, -0.118), side(-0.0025, -0.121), side(-0.0025, -0.127), side(-0.0015, -0.130)], "metal", tin)
        loops(p, [side(0.0, -0.130), side(0.0, -0.166), side(0.003, -0.174), side(0.012, -0.178)], "plastic", dim(fibre, 1.08), cap=True)
        for s in (-1, 1):
            with at(p, (s * 0.17, -0.124, 0.402)):  # clasps, on top
                p.bevel_box((-0.018, -0.020, 0), (0.018, 0.016, 0.005), 0.0015, "chrome", BRASS)
                p.bevel_box((-0.010, -0.024, 0.004), (0.010, 0.004, 0.010), 0.0015, "chrome", dim(BRASS, 0.9))
            for z in (0.030, 0.370):  # tin on its corners, with three rivets each
                for k, (u, w) in enumerate(((0.0, 0.0), (-0.022 * s, 0.0), (0.0, 0.022 if z < 0.1 else -0.022))):
                    with at(p, (s * 0.250 + u, -0.178, z + w), pitch=90):
                        p.lathe([(0.0042, 0), (0.0032, 0.0018), (0.0004, 0.0024)], "chrome", 10, tint=BRASS)
                    _ = k
        p.tube(bend([(-0.070, -0.124, 0.404), (-0.064, -0.124, 0.428), (-0.03, -0.124, 0.438), (0.03, -0.124, 0.438), (0.064, -0.124, 0.428), (0.070, -0.124, 0.404)], 4), 0.0075, "plastic", 10, srgb("#3a2418", "plastic"))
        for x in (-0.112, 0.112):  # its straps, worn pale at the holes
            q = [(x, 0.0025, 0.03), (x, 0.0025, 0.38), (x, -0.006, 0.4035), (x, -0.170, 0.4035), (x, -0.1805, 0.39), (x, -0.1805, 0.03)]
            for (a0, b0, c0), (a1, b1, c1) in pairwise(q[1:]):
                p.add(np.array([(a0 - 0.012, b0, c0), (a0 + 0.012, b0, c0), (a1 + 0.012, b1, c1), (a1 - 0.012, b1, c1)]), [(3, 2, 1, 0)], "carpet", srgb("#6a4830", "carpet"))
            with at(p, (x, -0.1815, 0.30)):
                p.bevel_box((-0.016, -0.004, -0.013), (0.016, 0, 0.013), 0.0015, "chrome", BRASS)
        rng = np.random.default_rng(12)
        for _ in range(16):  # snow that has not melted yet
            u, y = float(rng.uniform(-0.26, 0.26)), float(rng.uniform(-0.165, -0.015))
            r = float(rng.uniform(0.003, 0.009))
            if abs(abs(u) - 0.112) > 0.02 and abs(u) > 0.09 and abs(abs(u) - 0.17) > 0.03:
                p.lathe([(r, 0.0), (r * 0.8, r * 0.35), (0.0004, r * 0.5)], "snow", 7, (u, y, 0.4004), SNOW)


SNOW = srgb("#e8edf2", "snow")


# --- Who works when
def shift_plan(p: Mesh) -> None:
    """He made it the first winter they lived by two clocks: a board of slate cloth, five weeks of seven, in every day a strip of twenty-four hours from the top down. Hers are red and begin at four, his are green and end at eleven; there is a day's width
    between them everywhere but in the last box but six, which has neither, and a star."""
    w, h = 0.66, 0.56
    p.bevel_box((-w / 2, -0.018, -h / 2), (w / 2, 0, h / 2), 0.004, "oak", WOOD)
    quad(p, -w / 2 + 0.022, -h / 2 + 0.022, w / 2 - 0.022, h / 2 - 0.022, "paint", (0.035, 0.042, 0.040, 0), -0.0184)
    red, green, chalk = srgb("#b8402c", "paint"), srgb("#3f8a5a", "paint"), (0.50, 0.50, 0.46, 0)
    x0, z0, cw, ch = -w / 2 + 0.045, h / 2 - 0.045, (w - 0.09) / 7, (h - 0.09) / 5
    for i in range(8):
        quad(p, x0 + cw * i - 0.0006, z0 - 5 * ch, x0 + cw * i + 0.0006, z0, "trim", dim(chalk, 0.55), -0.0188)
    for j in range(6):
        quad(p, x0, z0 - ch * j - 0.0006, x0 + 7 * cw, z0 - ch * j + 0.0006, "trim", dim(chalk, 0.55), -0.0189)
    for d in range(35):
        i, j = d % 7, d // 7
        x, z = x0 + cw * i, z0 - ch * j
        hour = lambda t, z=z: z - 0.008 - (ch - 0.016) * t / 24
        day = d + 1
        if day == 28:
            with at(p, (x + cw / 2, -0.0195, z - ch / 2)):
                star(p, 0.027, "chrome", srgb("#c8a040", "chrome"), 0.004)
            continue
        for t0, t1, u, c, off in ((4, 12, 0.012, red, i == 6 or (i == 3 and j % 2)), (15, 23, 0.047, green, i == (5 + j) % 7)):
            if off:
                continue
            p.box((x + u, -0.0262, hour(t1)), (x + u + 0.024, -0.0186, hour(t0)), "paint", dim(c, 1.0 + 0.10 * math.sin(d * 2.7 + u * 90)), skip="k")
    u, v = x0 + cw * (26 % 7), z0 - ch * (26 // 7)  # a ring of brass wire round today
    q = oblong(u + 0.003, v - ch + 0.003, u + cw - 0.003, v - 0.003, 0.012, 3)
    ring = np.array([(a_, -0.0225, b_) for a_, b_ in q])
    p.tube(np.vstack([ring, ring[:1]]), 0.0017, "chrome", 6, BRASS, caps=False)


def flags(a: Asset) -> None:
    """In the corner by the side light a length of drain pipe: two flags rolled on their sticks, one red, one green; an umbrella that is hers."""
    p = a.near
    with at(p, (1.13, 0.33, 0)):
        p.lathe([(0.072, 0), (0.078, 0.003), (0.078, 0.335), (0.092, 0.338), (0.092, 0.40), (0.082, 0.402), (0.078, 0.34), (0.070, 0.335), (0.070, 0.01), (0.0004, 0.009)], "concrete", 24, tint=srgb("#7a4c38", "concrete"))
        for x, y, lean, roll, c in ((-0.03, 0.02, 5, -6, "#a8241c"), (0.012, 0.036, 3, 3, "#2a6a40")):
            with at(p, (x, y, 0.012), 0, pitch=lean, roll=roll):
                p.tube([(0, 0, 0), (0, 0, 0.72)], 0.0065, "oak", 9, (0.5, 0.46, 0.42, 0.05))
                q = np.linspace(0, 1, 13)
                p.tube(np.c_[0.002 * np.sin(q * 20), 0.002 * np.cos(q * 17), 0.30 + 0.40 * q], 0.0125 + 0.0035 * np.sin(q * math.pi) + 0.0016 * np.sin(q * 31), "cloth_plain", 10, srgb(c, "cloth_plain"))
        with at(p, (0.030, -0.018, 0.012), 40, pitch=-6, roll=5):
            navy = srgb("#2a3350", "cloth_plain")
            p.tube([(0, 0, 0), (0, 0, 0.05)], 0.0035, "chrome", 8)
            q = np.linspace(0, 1, 9)
            p.tube(np.c_[0 * q, 0 * q, 0.05 + 0.52 * q], 0.010 + 0.017 * np.sin(np.clip(q * 1.15, 0, 1) * math.pi / 1.25) ** 1.2, "cloth_plain", 12, navy)
            p.tube(bend([(0, 0, 0.56), (0, 0, 0.74), (0.012, 0, 0.785), (0.042, 0, 0.80), (0.068, 0, 0.782), (0.074, 0, 0.75)], 3), 0.0085, "oak", 10, (0.30, 0.26, 0.24, 0.05))
    a.solid_circle((1.13, 0.33), 0.085, 0.5)


def hall(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    hook = lambda i: 1.02 - 0.62 + 0.225 * i
    with on(p, "W", -1.05, hook(4), 1.715), at(p, (0, -0.022, -0.012)):
        coat(p)
    with on(p, "W", -1.05, hook(2), 1.715), at(p, (0, -0.020, -0.012)):
        vest(p)
    with on(p, "W", -1.05, hook(5) + 0.015, 1.60), at(p, (0.0, -0.016, 0.0), 0, pitch=84), at(p, (0, 0, -0.092), 0):
        cap(p)
    with on(p, "W", -1.05, hook(1), 1.70):  # a trackman's lantern by its bail
        t = np.linspace(-0.1, math.pi + 0.1, 15)
        p.tube(np.c_[0.07 * np.cos(t), np.full(15, -0.056), -0.115 + 0.125 * np.sin(t)], 0.0024, "metal", 6, IRON, caps=False)
        with at(p, (0, -0.056, -0.31)):
            tin = srgb("#5a5e5a", "metal")
            p.lathe([(0.055, 0), (0.060, 0.004), (0.060, 0.035), (0.045, 0.045)], "metal", 20, tint=tin)
            p.lathe([(0.042, 0.044), (0.047, 0.07), (0.047, 0.10), (0.040, 0.125)], "glaze", 20, tint=srgb("#a03a2a", "glaze"))
            p.lathe([(0.041, 0.124), (0.050, 0.128), (0.050, 0.140), (0.030, 0.160), (0.028, 0.172), (0.0004, 0.178)], "metal", 20, tint=tin)
            for i in range(5):
                q = i * 2 * math.pi / 5
                p.tube([(0.058 * math.cos(q), 0.058 * math.sin(q), 0.036), (0.058 * math.cos(q), 0.058 * math.sin(q), 0.085), (0.049 * math.cos(q), 0.049 * math.sin(q), 0.134)], 0.0018, "metal", 5, tin, caps=False)
            q = np.linspace(0, 2 * math.pi, 21)
            p.tube(np.c_[0.0585 * np.cos(q), 0.0585 * np.sin(q), np.full(21, 0.085)], 0.0018, "metal", 5, tin, caps=False)
    seat(a)
    flags(a)
    with at(p, (0.02, 0.56, 0), -2):  # the mat
        p.bevel_box((-0.36, -0.22, 0), (0.36, 0.22, 0.012), 0.004, "carpet", srgb("#4a4238", "carpet"))
        for q in ((-0.33, -0.19, 0.33, -0.172), (-0.33, 0.172, 0.33, 0.19), (-0.33, -0.172, -0.312, 0.172), (0.312, -0.172, 0.33, 0.172)):
            level(p, *q, 0.0123, "carpet", srgb("#6a2a20", "carpet"))
    # His boots, off, on the lowest step: so that nobody hears him; one has fallen over
    his = boot("work", "#5a3a22", 0.20, near=210)
    with at(p, (-0.62, FOOT + 0.105, RISE + 0.0075), 84, scale=0.86):
        stamp(p, his, toe)
    with at(p, (-0.34, FOOT + 0.118, RISE + 0.052), 97, roll=88, scale=(-0.86, 0.86, 0.86)):
        stamp(p, his, toe)
    # The dwarf's flex: past the stand, along the boards of the stairs to its socket
    outlet(p, "W", -0.079, 3.55, 0.27)
    with on(p, "W", -0.079, 3.55, 0.27):
        end = plugged(p, turn=-1)
    cable(p, [(0.30, FOOT - 0.36 + 0.07, 0.05), (0.29, FOOT - 0.24, 0.012), (0.20, FOOT - 0.10, 0.0048), (0.06, FOOT + 0.10, 0.0048), (0.0, FOOT + 0.30, 0.0048), (-0.035, 3.50, 0.012), (-0.056, 3.548, 0.10), tuple(end - (0, 0, p.frames[1][2, 3]))], 0.0028, srgb("#1c1c1e", "plastic"), 6, 5)
    # The passage
    with on(p, "E", 1.25, 3.05, 1.52):
        shift_plan(p)
    with on(p, "W", -0.05, 4.92), piece(a, "case", "comes", "home"):
        case(p)
        a.solid_box(-0.29, -0.23, 0.29, 0, 0.44)
    for y, name, w, tilt in ((4.70, "tower", 0.30, 0.0), (5.16, "bakery", 0.27, 0.6), (5.62, "boy_stool", 0.34, -0.4)):
        with on(p, "W", -0.05, y, 1.56), at(p, roll=tilt):
            framed(p, "snaps", name, w, frame="oak", tint=(0.34, 0.31, 0.30, 0), border=0.018, mount=0.026)
    # At the ceiling the bell that rings when the outer line is taken: it has a switch key for a clapper
    with on(p, "E", 1.25, 5.55, 2.02):
        p.bevel_box((-0.06, -0.02, -0.09), (0.06, 0, 0.09), 0.004, "oak", WOOD)
        for z, r in ((0.035, 0.036),):
            with at(p, (0, -0.02, z), pitch=90):
                p.lathe([(0.006, 0), (0.006, 0.012), (r, 0.014), (r, 0.022), (r * 0.8, 0.034), (r * 0.4, 0.041), (0.0004, 0.042)], "chrome", 24, tint=BRASS)
        p.tube([(0.02, -0.024, -0.055), (0.03, -0.030, -0.01), (0.036, -0.034, 0.02)], 0.0022, "metal", 6, IRON, caps=False)
        ball(p, (0.0375, -0.034, 0.024), 0.0058, "chrome", BRASS, 10, 6)
        p.bevel_box((-0.035, -0.046, -0.078), (0.018, -0.02, -0.04), 0.003, "metal", IRON)
        cable(p, [(-0.03, -0.012, -0.092), (-0.032, -0.006, -0.2), (-0.032, -0.0045, -0.6), (-0.032, -0.0045, -0.90)], 0.0018, srgb("#8a7a50", "plastic"), 5, 3)
    grained(p, first)
    a.sound("hum", (0.30, 2.68, 0.2))


__all__ = ["CEIL", "GREEN", "PLAIN", "cap", "flask", "hall", "pail"]
