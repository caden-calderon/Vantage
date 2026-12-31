"""The kitchen: 1931, scrubbed, two of everything. On the worktop thirteen brown paper bags in a row, their tops folded over twice, before each an apple; the last one is still open, its apple half in. On the wall a duty rota for two, forty years old.
By the back door, which does not quite shut tonight, two pairs of rubber boots, wet, and a lantern. On the stove the milk is still warm."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from boots import boot
from cadining import SORTS, apple, lettered
from caplan import CEIL, X1, Y1
from casmall import BRASS, BRASS_C, PAGE, hers
from forms import soft
from gkitchen import bend, cup, flatwise, loops, oblong, plate, sink, upright
from kit import Asset, Mesh, Tint, srgb
from living import woven
from lying import stamp
from small import blob, cable
from things import at, chair, dim, glow, grained, lean, level, light_bulb, quad, rounded
from walls import on, outlet, switch

sys.path.append(str(Path(__file__).resolve().parents[1] / "dark"))  # its stove; build_candles.py does not know that house
from dafit import stove

STEAM: list[list[float]] = []
"""Where the milk steams."""
HIGH, DEEP = 0.90, 0.61
PAINT = srgb("#cfc49c", "trim")
"""Cupboards: butter, brushed on by hand, the ninth coat."""
SCRUBBED: Tint = (0.86, 0.80, 0.80, 0.02)
"""On `oak`: maple gone grey white from forty years of soda."""
KNOB: Tint = (0.40, 0.33, 0.30, 0.10)
KRAFT = srgb("#a5804f", "paper")
WHITE = srgb("#d2cfc2", "enamel")
STEEL = srgb("#8f8c84", "metal")
SLATE = srgb("#2e3a34", "paint")
WET: Tint = (0.20, 0.18, 0.15, 0.5)
RUN = (2.32, X1)
"""The worktop along the back wall."""
STOVE, COLD = 6.82, 5.46
"""On the right wall: middle of the stove, middle of the refrigerator."""
TABLE = (4.92, 4.50)


def kitchen(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    under_the_window(a)
    bags(p)
    shelf(p)
    stove_(a)
    refrigerator(a)
    for_two(a)
    rota(p)
    dresser(a)
    left_on(a)
    by_the_door(a)
    lamp(a)
    woven(p, first)


# --- Joinery
def leaf(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, side: int) -> None:
    """A door he made: a frame, matchboard in it, a turned knob. side: where that sits, -1 left, 1 right."""
    m, t = 0.052, 0.019
    ring = lambda g, yy: upright(oblong(x0 + g, z0 + g, x1 - g, z1 - g, 0.003, 1), yy)
    loops(p, [ring(0, y), ring(0, y - t + 0.003), ring(0.003, y - t)], "trim", PAINT)
    loops(p, [ring(0.003, y - t), ring(m, y - t), ring(m + 0.003, y - t + 0.010)], "trim", PAINT, smooth=False)
    a, b, c, d = x0 + m + 0.003, x1 - m - 0.003, z0 + m + 0.003, z1 - m - 0.003
    quad(p, a, c, b, d, "trim", dim(PAINT, 0.96), y - t + 0.010)
    n = max(2, round((b - a) / 0.075))
    for i in range(1, n):
        u = a + (b - a) * i / n
        quad(p, u - 0.0018, c, u + 0.0018, d, "trim", dim(PAINT, 0.45), y - t + 0.0094)
        quad(p, u + 0.0018, c, u + 0.0042, d, "trim", dim(PAINT, 1.10), y - t + 0.0092)
    knob(p, (x1 - m / 2 if side > 0 else x0 + m / 2), y - t, z1 - 0.10)
    s = x0 if side > 0 else x1
    for z in (z0 + 0.07, z1 - 0.10):
        p.tube([(s, y - t * 0.75, z), (s, y - t * 0.75, z + 0.036)], 0.0042, "metal", 6, BRASS, caps=False)


def knob(p: Mesh, x: float, y: float, z: float) -> None:
    with at(p, (x, y, z), pitch=90):
        p.lathe([(0.0068, 0.0), (0.0068, 0.007), (0.0148, 0.016), (0.0120, 0.0240), (0.0004, 0.0265)], "walnut", 11, tint=KNOB)


def drawer(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float) -> None:
    p.bevel_box((x0, y - 0.019, z0), (x1, y, z1), 0.004, "trim", PAINT)
    for x in ((x0 + x1) / 2,) if x1 - x0 < 0.5 else (x0 + (x1 - x0) * 0.24, x1 - (x1 - x0) * 0.24):
        knob(p, x, y - 0.019, (z0 + z1) / 2)


def base(p: Mesh, x0: float, x1: float, units: Sequence[tuple[float, float, str]], ends: str = "") -> None:
    """Cupboards on the floor against a wall at y 0. units: from, to, and l or r (a drawer over a door, its knob there), 4 (drawers), s (two doors under a blind front, for the sink)."""
    f, top = -(DEEP - 0.045), HIGH - 0.042
    quad(p, x0, 0.09, x1, top, "trim", dim(PAINT, 0.62), f)
    quad(p, x0, 0, x1, 0.09, "paint", (0.07, 0.06, 0.05, 0), f + 0.06)
    p.poly([(x0, f, 0.09), (x0, f + 0.06, 0.09), (x1, f + 0.06, 0.09), (x1, f, 0.09)], "trim", dim(PAINT, 0.3))
    for x, s, k in ((x0, 1, "l"), (x1, -1, "r")):
        if k in ends:
            p.poly([(x, 0, 0), (x, f + 0.06, 0), (x, f + 0.06, 0.09), (x, f, 0.09), (x, f, top), (x, 0, top)][::s], "trim", dim(PAINT, 0.97))
    e = 0.004
    for u0, u1, what in units:
        if what == "4":
            for z0, z1 in ((0.10, 0.33), (0.338, 0.53), (0.538, 0.695), (0.703, 0.848)):
                drawer(p, u0 + e, z0, u1 - e, z1, f)
            continue
        if what == "s":
            m = (u0 + u1) / 2
            p.bevel_box((u0 + e, f - 0.019, 0.703), (u1 - e, f, 0.848), 0.004, "trim", PAINT)
            leaf(p, u0 + e, 0.10, m - e / 2, 0.695, f, 1)
            leaf(p, m + e / 2, 0.10, u1 - e, 0.695, f, -1)
            continue
        drawer(p, u0 + e, 0.703, u1 - e, 0.848, f)
        leaf(p, u0 + e, 0.10, u1 - e, 0.695, f, 1 if what == "r" else -1)


def worktop(p: Mesh, x0: float, x1: float, hole: tuple[float, float, float, float] | None = None, seed: int = 3) -> None:
    """Maple planks along it, scrubbed along the grain, darker toward the wall; a round nose."""
    rng = np.random.default_rng(seed)
    z, front = HIGH, -DEEP - 0.018
    rows = np.linspace(front + 0.012, -0.002, 6)
    first = len(p.faces)
    for i in range(5):
        y0, y1 = rows[i], rows[i + 1]
        t = dim(SCRUBBED, float(rng.uniform(0.90, 1.06)) * (0.86 if i == 4 else 1.0))
        parts = [(x0, y0, x1, y1)]
        if hole and y1 > hole[1] and y0 < hole[3]:
            parts = [(x0, y0, hole[0], y1), (hole[2], y0, x1, y1)]
            if y0 < hole[1]:
                parts.append((hole[0], y0, hole[2], hole[1]))
            if y1 > hole[3]:
                parts.append((hole[0], hole[3], hole[2], y1))
        for q in parts:
            level(p, *q, z, "oak", t)
        if i:
            for q0, q1 in ((x0, hole[0]), (hole[2], x1)) if hole else ((x0, x1),):
                level(p, q0, y0 - 0.0008, q1, y0 + 0.0008, z + 0.0004, "oak", dim(SCRUBBED, 0.4))
    prof = [(0.012, z), (0.004, z - 0.003), (0.0, z - 0.011), (0.0, z - 0.030), (0.004, z - 0.038), (0.030, z - 0.041)]
    v = np.array([(x, front + d, h) for x in (x0, x1) for d, h in prof])
    p.add(v, [(i + 1, 7 + i, 6 + i, i) for i in range(5)], "oak", SCRUBBED, smooth=True)
    for x, s in ((x0, 1), (x1, -1)):
        p.poly([(x, front + 0.03, z - 0.041), *((x, front + d, h) for d, h in prof[::-1][1:]), (x, -0.002, z), (x, -0.002, z - 0.041)][::-s], "oak", dim(SCRUBBED, 0.85))
    grained(p, first)


def under_the_window(a: Asset) -> None:
    """The sink stands where one sees the garden from it."""
    p = a.near
    x0, x1 = RUN
    with on(p, "N", 0, Y1):
        base(p, x0, 5.80, ((x0, 2.86, "r"), (2.86, 3.40, "l"), (3.40, 3.96, "4"), (3.96, 5.22, "s"), (5.22, 5.80, "l")), "l")
        hole = (4.09, -0.56, 5.11, -0.045)
        worktop(p, x0 - 0.012, x1 - 0.002, hole)
        sink(p, *hole, 4.34, 4.68)
        a.solid_box(x0 - 0.012, -DEEP - 0.018, x1, 0, HIGH)
        by_the_sink(p)
    outlet(p, "N", 5.55, Y1 - 0.007, 1.14)
    switch(p, "N", 2.24, Y1, 1, (1,))
    twig(p)
    valance(p)


def by_the_sink(p: Mesh) -> None:
    """Washed and left to dry, two of each; soap, a brush, a cloth over the tap's side."""
    z = HIGH + 0.012
    blue = srgb("#3a5078", "glaze")
    for x, yaw in ((4.79, 150), (4.89, 30)):
        with at(p, (x, -0.43, z + 0.002), yaw):
            cup(p, r=0.041, h=0.060, line=blue, over=True, sides=18)
    for k in range(2):  # plates, on edge in the wire rack
        with at(p, (4.99 + 0.034 * k, -0.255, z + 0.128), roll=81):
            plate(p, 0.118, blue, sides=22)
    wire = srgb("#a5a29a", "chrome")
    for x in (4.965, 5.075):
        p.tube([(x, -0.355, z + 0.004), (x, -0.355, z + 0.075), (x, -0.155, z + 0.075), (x, -0.155, z + 0.004)], 0.0022, "chrome", 5, wire, caps=False)
    for y in (-0.355, -0.155):
        p.tube([(4.965, y, z + 0.075), (5.075, y, z + 0.075)], 0.0022, "chrome", 5, wire, caps=False)
    for k in range(2):  # the spoons
        with at(p, (4.80 + 0.028 * k, -0.225, z + 0.006), 86 + 5 * k):
            p.tube([(-0.075, 0, 0), (0.0, 0, 0.001), (0.05, 0, 0.0)], [0.0030, 0.0018, 0.0024], "chrome", 6, (0.5, 0.49, 0.46, 0))
            with at(p, (0.066, 0, 0), scale=(1.5, 1, 0.35)):
                p.lathe([(0.0004, -0.006), (0.010, -0.002), (0.0130, 0.004), (0.0004, 0.0045)], "chrome", 12, tint=(0.5, 0.49, 0.46, 0))
    with at(p, (4.155, -0.085, z)):  # soap on its dish, the brush on the ledge
        p.lathe([(0.030, 0), (0.048, 0.011), (0.045, 0.012), (0.030, 0.005), (0.0005, 0.005)], "glaze", 18, tint=srgb("#d8d4c8", "glaze"))
        with at(p, (0, 0, 0.005), 20):
            soft(p, (-0.030, -0.019, 0), (0.030, 0.019, 0.017), 0.007, "plastic", srgb("#c8b070", "plastic"))


def valance(p: Mesh) -> None:
    """A strip of plain linen with a green edge, so that nobody is dazzled in the morning."""
    from gkitchen import hanging

    with on(p, "N", 0, Y1):
        z0, z1 = 1.83, 2.115
        p.tube([(4.00, -0.052, z1 - 0.012), (5.20, -0.052, z1 - 0.012)], 0.0055, "metal", 8, BRASS)
        for x in (4.02, 5.18):
            p.tube([(x, 0.0, z1 - 0.012), (x, -0.052, z1 - 0.012)], 0.0045, "metal", 6, BRASS, caps=False)
        with at(p, (0, -0.052, 0)):
            hanging(p, 4.03, 5.17, z0 + 0.024, z1, "curtain", srgb("#cfc6aa", "curtain"), 1.35, 11, 0.016, 0.040, 4, 3)


def twig(p: Mesh) -> None:
    """Cut from one of the thirteen on the fourth of December and put in water: it flowers at Christmas, if all are well. It has."""
    rng = np.random.default_rng(4)
    bark, petal, leaf_ = (0.32, 0.26, 0.22, 0), srgb("#e8dcd8", "cloth_plain"), srgb("#5f7a3c", "cloth_plain")
    with at(p, (4.36, Y1 + 0.012, 1.0535)):
        p.clear(lean(rounded([(0.026, 0.0), (0.030, 0.003), (0.031, 0.05), (0.030, 0.115), (0.0305, 0.120)], 2)), 20)
        q = np.linspace(0, 2 * math.pi, 21)
        p.tube(np.c_[0.0305 * np.cos(q), 0.0305 * np.sin(q), np.full(21, 0.120)], 0.0010, "chrome", 5, (0.6, 0.62, 0.6, 0), caps=False)
        p.lathe([(0.0285, 0.070), (0.0004, 0.070)], "glass_dark", 18, tint=(1, 1, 1, 0))
        ways = [bend([(0.010, 0.004, 0.006), (-0.012, -0.004, 0.12), (-0.035, -0.012, 0.23), (-0.020, -0.018, 0.35), (-0.045, -0.024, 0.45)], 3), bend([(-0.036, -0.012, 0.23), (0.010, -0.022, 0.29), (0.045, -0.018, 0.37)], 3), bend([(-0.012, 0.004, 0.006), (0.020, 0.0, 0.12), (0.055, 0.0, 0.20), (0.095, -0.012, 0.31)], 3)]
        for w in ways:
            p.tube(w, np.linspace(0.0042, 0.0018, len(w)), "bark_birch", 6, bark, caps=False)
        for w, ts in ((ways[0], (0.55, 0.75, 0.88, 1.0)), (ways[1], (0.55, 1.0)), (ways[2], (0.62, 0.82, 1.0))):
            for t in ts:
                c = np.array([np.interp(t, np.linspace(0, 1, len(w)), w[:, j]) for j in range(3)])
                n = np.array([float(rng.normal(0, 1)), -1.2 + float(rng.normal(0, 0.5)), 0.6 + float(rng.normal(0, 0.4))])
                n /= np.linalg.norm(n)
                u = np.cross(n, (0.2, 0.1, 1.0))
                u /= np.linalg.norm(u)
                v_ = np.cross(n, u)
                o, r, pts = c + n * 0.010, 0.0165 * float(rng.uniform(0.8, 1.1)), []
                a0 = float(rng.uniform(0, 1.2))
                for k in range(5):
                    e = lambda s, d, h, k=k, o=o, u=u, v_=v_, n=n, a0=a0: o + (u * math.cos(a0 + (k + s) * 1.2566) + v_ * math.sin(a0 + (k + s) * 1.2566)) * d + n * h
                    pts += [o, e(-0.36, r * 0.62, 0.003), e(-0.18, r, 0.006), e(0.18, r, 0.006), e(0.36, r * 0.62, 0.003)]
                f = [tuple(5 * k + i for i in range(5)) for k in range(5)]
                p.add(np.array(pts), f, "cloth_plain", petal, smooth=True)
                p.add(np.array(pts), [g[::-1] for g in f], "cloth_plain", dim(petal, 0.85), smooth=True)
                p.add(np.array([o + n * 0.004, *(o + n * 0.0035 + (u * math.cos(k * 1.2566) + v_ * math.sin(k * 1.2566)) * 0.004 for k in range(5))]), [(0, 1 + k, 1 + (k + 1) % 5) for k in range(5)], "cloth_plain", srgb("#c8a040", "cloth_plain"))
                m = c + u * 0.012 - n * 0.002
                g = [c, m + v_ * 0.006, c + u * 0.030 + n * 0.004, m - v_ * 0.006]
                p.poly(g, "cloth_plain", leaf_)
                p.poly(g[::-1], "cloth_plain", dim(leaf_, 0.8))


# --- What is half done
BAG = (0.112, 0.074)


def bags(p: Mesh) -> None:
    """Thirteen, as for a class that goes on an outing in the morning."""
    rng = np.random.default_rng(12)
    with on(p, "N", 0, Y1):
        for k, (name, r, tall, ground, cheek, much) in enumerate(SORTS):
            x = 2.415 + 0.1285 * k
            del name
            with at(p, (x + float(rng.normal(0, 0.0015)), -0.245 + float(rng.normal(0, 0.003)), HIGH), float(rng.normal(0, 2.0))):
                bag(p, k, open_=k == 12)
                if k == 12:
                    with at(p, (0.004, -0.004, 0.150), 40, pitch=16, roll=-12):
                        apple(p, r, tall, ground, cheek, much, 200 + k)
            if k < 12:
                with at(p, (x + float(rng.normal(0, 0.003)), -0.365 + float(rng.normal(0, 0.004)), HIGH), k * 61.0):
                    apple(p, min(r, 0.044), tall, ground, cheek, much, 200 + k)
        # What is left of the pile, and the pencil with which he counted them
        with at(p, (3.985, -0.44, HIGH), -9):
            for i in range(5):
                with at(p, (0.0015 * i, 0.002 * i, 0.0016 * i), 0.8 * i - 1):
                    p.box((-0.055, -0.115, 0.0002), (0.055, 0.115, 0.0016), "paper", dim(KRAFT, 0.95 + 0.03 * i), skip="b" if i else "")
            level(p, -0.046, -0.112, 0.056, -0.060, 0.0085, "paper", dim(KRAFT, 1.12))


def bag(p: Mesh, seed: int, open_: bool = False) -> None:
    """Brown paper, full: its belly out, its sides creased in, its top folded over twice and pressed down with a thumb. open_: not yet."""
    rng = np.random.default_rng(700 + seed)
    w, d = BAG[0] / 2, BAG[1] / 2
    full = float(rng.uniform(0.9, 1.08))
    zs = (0.0, 0.006, 0.055, 0.115, 0.152, 0.176) if not open_ else (0.0, 0.006, 0.055, 0.115, 0.165, 0.212)
    ds = (0.96, 1.0, 1.05 * full, 0.98 * full, 0.52, 0.07) if not open_ else (0.96, 1.0, 1.05, 1.04, 1.03, 1.05)
    tuck = (0.0, 0.02, 0.05, 0.10, 0.20, 0.30) if not open_ else (0.0, 0.02, 0.04, 0.05, 0.05, 0.03)
    ws = (0.98, 1.0, 1.0, 1.0, 1.0, 1.0)
    rows = []
    for j, z in enumerate(zs):
        e, g, u = d * ds[j], tuck[j], w * ws[j]
        ring = np.array([(-u, -e), (-u * 0.34, -e * 1.05), (u * 0.38, -e * 1.05), (u, -e), (u * (1 - g), 0), (u, e), (u * 0.3, e * 1.05), (-u * 0.36, e * 1.05), (-u, e), (-u * (1 - g), 0)])
        if 1 < j:
            ring += rng.normal(0, 0.0016, ring.shape)
        rows.append(np.c_[ring, np.full(10, z) + (rng.normal(0, 0.0012, 10) if 1 < j else 0)])
    if open_:
        rows[-1][:, 2] += np.array([0.004, -0.006, 0.0, 0.006, -0.004, 0.004, 0.0, 0.005, 0.0, -0.006])
    n = 10
    t = dim(KRAFT, float(rng.uniform(0.92, 1.08)))
    shade = rng.uniform(0.90, 1.08, n * len(rows))
    tint = np.c_[np.outer(shade, t[:3]), np.zeros(len(shade))]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(rows) - 1) for i in range(n)]
    v = np.vstack(rows)
    p.add(v, f, "paper", tint, smooth=False)
    if open_:
        p.add((v - (0, 0, 0)) * (0.985, 0.98, 1.0), [q[::-1] for q in f[2 * n :]], "paper", tint * (0.8, 0.8, 0.8, 1), smooth=False)
        p.poly([(x * 0.98, y * 0.98, 0.128) for x, y, _ in rows[3]], "paper", dim(PAGE, 0.35))  # something wrapped, under the apple
        return
    # Folded over twice: a flat roll that leans forward and springs open a little at one end
    z, lift = 0.172, float(rng.uniform(0.0, 0.004))
    for k, (y0, y1, a, b) in enumerate(((-0.0105, 0.0035, z - 0.026, z + 0.0035), (-0.0150, -0.0105, z - 0.024 + lift, z + 0.0015))):
        c = np.array([(x, y, h) for x, s in ((-w * 0.995, 0.0), (w * 0.995, lift)) for y, h in ((y0 - s, a + s), (y1, a), (y1, b), (y0, b))])
        p.add(c, [(0, 4, 7, 3), (3, 7, 6, 2), (1, 0, 3, 2), (4, 5, 6, 7), (0, 1, 5, 4), (5, 1, 2, 6)], "paper", dim(t, 1.06 - 0.03 * k))


def shelf(p: Mesh) -> None:
    """One board on iron brackets over the bags: what the garden gave. Apple sauce, apple butter, jelly; under it two aprons on two hooks, two cups on two."""
    x0, x1, z, deep = 2.38, 3.88, 1.560, 0.185
    with on(p, "N", 0, Y1):
        first = len(p.faces)
        p.bevel_box((x0, -deep, z - 0.022), (x1, -0.012, z), 0.004, "trim", PAINT)
        p.box((x0, -0.014, z - 0.075), (x1, -0.001, z - 0.022), "trim", PAINT, skip="k")
        del first
        for x in (x0 + 0.14, x1 - 0.14):
            p.tube(bend([(x, -0.014, z - 0.150), (x, -0.030, z - 0.100), (x, -0.085, z - 0.050), (x, -deep + 0.020, z - 0.026)], 2), 0.0055, "metal", 8, srgb("#26282a", "metal"))
            p.box((x - 0.010, -0.018, z - 0.165), (x + 0.010, -0.012, z - 0.022), "metal", srgb("#26282a", "metal"), skip="k")
        rng = np.random.default_rng(6)
        stuff = ("#b87a2c", "#8a3a18", "#c8983c", "#a02c1c", "#b87a2c", "#6a2812", "#c08a34", "#a8321e", "#9a4a1c", "#c8983c")
        for k, dye in enumerate(stuff):
            tall = (0.128, 0.112, 0.150)[k % 3]
            with at(p, (x0 + 0.085 + 0.128 * k, -0.092 + float(rng.normal(0, 0.006)), z), float(rng.uniform(0, 360))):
                jar(p, tall, dye, k)
        for k, x in enumerate((3.02, 3.13)):  # two cups
            p.tube(bend([(x, -0.013, z - 0.048), (x, -0.040, z - 0.052), (x, -0.050, z - 0.066), (x, -0.040, z - 0.076), (x, -0.030, z - 0.070)], 2), 0.0022, "metal", 6, BRASS, caps=False)
            with at(p, (x, -0.044, z - 0.108), 90), at(p, (0, 0, 0), pitch=0, roll=82 + 4 * k), at(p, (-0.056, 0, -0.030)):
                cup(p, r=0.041, h=0.060, line=srgb("#3a5078", "glaze"), sides=16)


def jar(p: Mesh, tall: float, dye: str, k: int) -> None:
    """Clear glass, an inch of light at its shoulder, a zinc lid; a strip of paper with the year."""
    r = 0.040
    c = srgb(dye, "glaze")
    p.lathe([(r * 0.94, 0.002), (r * 0.97, tall * 0.80), (0.0004, tall * 0.88)], "glaze", 12, tint=c)
    p.clear([(r * 0.92, 0.0), (r, 0.006), (r, tall * 0.82), (r * 0.80, tall)], 12)
    p.lathe([(r * 0.84, tall - 0.012), (r * 0.86, tall + 0.004), (0.0004, tall + 0.007)], "metal", 12, tint=STEEL)
    del k


# --- Along the right wall
def stove_(a: Asset) -> None:
    """Gas, white, of 1950. In the small pan milk for two; two mugs wait, honey in them already."""
    p = a.near
    with on(p, "E", X1, STOVE):
        stove(p)
        a.solid_box(-0.38, -0.66, 0.38, 0, HIGH)
        with at(p, (0.185, -0.455, HIGH + 0.0325)):
            r, h, blue, w = 0.080, 0.078, srgb("#3f5a78", "enamel"), srgb("#dcd8cc", "enamel")
            p.lathe(lean(rounded([(r * 0.92, 0.0), (r * 0.99, 0.006), (r, 0.020), (r, h - 0.004), (r * 1.035, h), (r * 0.985, h - 0.001)], 2)), "enamel", 30, tint=blue)
            p.lathe([(r * 0.985, h - 0.001), (r * 0.975, 0.045)], "enamel", 30, tint=w)
            p.lathe([(r * 0.976, 0.0470), (r * 0.94, 0.0450), (r * 0.5, 0.0458), (0.0004, 0.0450)], "trim", 30, tint=srgb("#ece6d6", "trim"))
            p.tube(bend([(-r * 0.75, -r * 0.60, h - 0.014), (-0.105, -0.085, h - 0.004), (-0.175, -0.140, h + 0.002), (-0.215, -0.172, h - 0.002)], 3), [0.0065, 0.0070, 0.0075, 0.0080, 0.0082, 0.0085, 0.0088, 0.0088, 0.0085, 0.0070], "enamel", 10, blue)
            p.tube([(0.030, 0.045, 0.046), (0.075, 0.085, 0.094), (0.150, 0.150, 0.172)], [0.0050, 0.0045, 0.0052], "wood_raw", 8, (0.85, 0.65, 0.45, 0))
            STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.070))])
        p.tube(bend([(0.10, -0.022, HIGH - 0.35), (0.10, -0.012, 0.30), (0.14, -0.012, 0.05)], 2), 0.0085, "metal", 8, STEEL, caps=False)
    # Between stove and refrigerator a hand's breadth of worktop, two mugs on it
    y0, y1 = COLD + 0.375, STOVE - 0.385
    with on(p, "E", X1, (y0 + y1) / 2):
        w = (y1 - y0) / 2
        base(p, -w, w, ((-w, w, "r"),), "lr")
        worktop(p, -w, w, seed=8)
        a.solid_box(-w, -DEEP, w, 0, HIGH)
        for x, y, yaw, dye in ((-0.075, -0.36, 215, "#c8b890"), (0.060, -0.31, 250, "#c8b890")):
            with at(p, (x, y, HIGH), yaw):
                mug(p, srgb(dye, "glaze"))


def mug(p: Mesh, t: Tint) -> None:
    """Thick, a finger of honey in it."""
    r, h, n = 0.040, 0.088, 18
    p.lathe([(r * 0.80, 0.0), (r * 0.98, 0.012), (r, h - 0.004), (r * 0.97, h), (r * 0.90, h - 0.004), (r * 0.88, 0.016)], "glaze", n, tint=t)
    p.poly([(r * 0.88 * math.cos(q), r * 0.88 * math.sin(q), 0.016) for q in np.arange(n) / n * 2 * math.pi], "glaze", srgb("#a8701c", "glaze"))
    p.tube([(r * 0.97, 0, h * 0.80), (r + 0.020, 0, h * 0.84), (r + 0.031, 0, h * 0.62), (r + 0.024, 0, h * 0.34), (r * 0.95, 0, h * 0.22)], 0.0052, "glaze", 7, t, caps=False)


def refrigerator(a: Asset) -> None:
    """Small, round in the shoulders, of 1949; its door swings away from the table. One lever, one badge worn blank."""
    p = a.near
    w, deep, h, n, r = 0.345, 0.56, 1.38, 5, 0.085
    with on(p, "E", X1, COLD):
        ring = lambda g, y, rr=r: np.array([(q[0], y, q[1]) for q in oblong(-w + g, 0.06 + g, w - g, h - g, (0.03, max(rr - g * 0.6, 0.01), max(rr - g * 0.6, 0.01), 0.03), n)])
        loops(p, [ring(0, -0.03), ring(0, -deep + 0.012), ring(0.004, -deep + 0.003), ring(0.014, -deep)], "enamel", WHITE)
        p.box((-w + 0.04, -deep + 0.06, 0), (w - 0.04, -0.05, 0.064), "metal", srgb("#1c1b1a", "metal"), skip="tbk")
        arc = np.linspace(0, math.pi / 2, 5)
        loops(p, [ring(0.012, -deep), ring(0.012, -deep - 0.010)], "rubber", (0.7, 0.68, 0.62, 0))
        loops(p, [ring(0.0, -deep - 0.010), *(ring(0.045 * (1 - math.cos(q)), -deep - 0.026 - 0.045 * math.sin(q)) for q in arc), ring(0.13, -deep - 0.077)], "enamel", WHITE, cap=True)
        x = w - 0.075
        p.tube(bend([(x, -deep - 0.066, 0.86), (x, -deep - 0.094, 0.88), (x, -deep - 0.104, 0.96), (x, -deep - 0.096, 1.05), (x, -deep - 0.066, 1.08)], 2), [0.008, *[0.0115] * 7, 0.008], "chrome", 10)
        for z in (0.20, 1.22):
            p.tube([(-w + 0.004, -deep - 0.018, z), (-w + 0.004, -deep - 0.018, z + 0.07)], 0.0085, "chrome", 8)
        a.solid_box(-w, -deep - 0.07, w, 0, h)
        # On it an enamel basin turned over, and a crock for bread
        with at(p, (-0.05, -0.30, h - 0.004)):
            p.lathe(lean(rounded([(0.150, 0.0), (0.155, 0.006), (0.158, 0.10), (0.150, 0.150), (0.140, 0.155)], 2)), "enamel", 26, tint=srgb("#d2ccb8", "enamel"))
            p.lathe(lean(rounded([(0.152, 0.150), (0.160, 0.158), (0.150, 0.172), (0.060, 0.190), (0.014, 0.192), (0.012, 0.200), (0.022, 0.212), (0.012, 0.222), (0.0004, 0.223)], 2)), "enamel", 26, tint=srgb("#4a6a58", "enamel"))
        with at(p, (-0.115, -deep - 0.0775, 1.10)):  # one card, one magnet
            quad(p, -0.045, -0.064, 0.045, 0.064, "trim", PAGE)
            hers(p, "milk", -0.033, 0.030, 0.012, -0.0005, 2)
            hers(p, "string", -0.033, 0.006, 0.012, -0.0005, 3)
            hers(p, "oranges", -0.033, -0.018, 0.012, -0.0005, 4)
            with at(p, (0.0, -0.001, 0.055), pitch=90):
                p.lathe([(0.0085, 0.0), (0.0080, 0.0045), (0.0004, 0.0055)], "plastic", 12, tint=srgb("#8e2a24", "plastic"))
    outlet(p, "E", X1, COLD - 0.42, 0.30)


# --- For two
def for_two(a: Asset) -> None:
    """A table scrubbed white, two chairs, two places laid already: at eight they have their oatmeal, and at a quarter past the clock is wound."""
    p = a.near
    x, y = TABLE
    w, d, h = 0.42, 0.32, 0.74
    with at(p, (x, y, 0)):
        first = len(p.faces)
        ring = lambda g, z: flatwise(oblong(-w + g, -d + g, w - g, d - g, max(0.02 - g, 0.003), 2), z)
        loops(p, [ring(0.02, h - 0.028), ring(0.002, h - 0.024), ring(0.0, h - 0.012), ring(0.004, h - 0.002), ring(0.010, h)], "oak", SCRUBBED, cap=True)
        grained(p, first)
        for i in range(1, 5):
            v = -d + 2 * d * i / 5
            level(p, -w + 0.012, v - 0.0007, w - 0.012, v + 0.0007, h + 0.0004, "oak", dim(SCRUBBED, 0.45))
        p.box((-w + 0.05, -d + 0.045, h - 0.115), (w - 0.05, d - 0.045, h - 0.026), "trim", PAINT, skip="bt")
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.lathe([(0.013, 0.0), (0.017, 0.012), (0.018, 0.10), (0.025, 0.48), (0.019, 0.50), (0.028, 0.525), (0.028, h - 0.028)], "trim", 12, (sx * (w - 0.075), sy * (d - 0.07), 0), PAINT)
        a.solid_box(-w, -d, w, d, h)
        blue = srgb("#3a5078", "glaze")
        for s in (-1, 1):
            with at(p, (s * 0.250, 0.02, h), 90 * s):
                p.lathe(lean(rounded([(0.036, 0.0), (0.040, 0.004), (0.062, 0.022), (0.074, 0.046), (0.0755, 0.051), (0.0735, 0.051), (0.060, 0.024), (0.036, 0.009), (0.0004, 0.007)], 2), 0.0008), "glaze", 22, tint=srgb("#e0dbce", "glaze"))
                p.lathe([(0.0708, 0.0375), (0.0736, 0.0435)], "glaze", 22, tint=blue)
                with at(p, (0.108, 0.01, 0.004), 88):
                    p.tube([(-0.075, 0, 0), (0.0, 0, 0.003), (0.045, 0, 0.0)], [0.0030, 0.0018, 0.0024], "chrome", 6, (0.5, 0.49, 0.46, 0))
                    with at(p, (0.060, 0, 0), scale=(1.5, 1, 0.35)):
                        p.lathe([(0.0004, -0.006), (0.010, -0.002), (0.0130, 0.004), (0.0004, -0.001)], "chrome", 12, tint=(0.5, 0.49, 0.46, 0))
                with at(p, (-0.112, 0.0, 0.0)):  # napkins in rings of horn: one has a notch, one two
                    p.tube([(0, -0.055, 0.017), (0, -0.02, 0.0165), (0, 0.02, 0.0165), (0, 0.055, 0.017)], [0.018, 0.0155, 0.0155, 0.018], "cloth_plain", 10, srgb("#c8bfa4", "cloth_plain"))
                    p.tube([(0, -0.011, 0.0180), (0, 0.011, 0.0180)], 0.0180, "plastic", 16, srgb("#7a5a34", "plastic"), caps=False)
        with at(p, (0.0, 0.17, h)):  # salt and what else there is on every table
            for s, c in ((-1, "#d8d4c8"), (1, "#6a4a30")):
                p.lathe(lean(rounded([(0.018, 0.0), (0.021, 0.006), (0.017, 0.035), (0.0185, 0.048), (0.010, 0.060), (0.0004, 0.062)], 2)), "glaze" if s < 0 else "walnut", 14, (s * 0.028, 0, 0), srgb(c, "glaze") if s < 0 else KNOB)
    for sx, yaw in ((-1, 90), (1, -90)):
        with at(p, (x + sx * 0.55, y + 0.02 * sx, 0), yaw):
            chair(p, "ladder", "trim", dim(PAINT, 0.92))
            a.solid_box(-0.20, -0.20, 0.20, 0.22, 0.9)


DUTIES = ("COAL", "DISHES", "BREAD", "CLOCK", "LAMPS")


def rota(p: Mesh) -> None:
    """Who does what: a school slate in an oak frame, ruled with a nail, the figures painted on in 1954 and never changed. 1 is he, 2 is she, or the other way about. Turn and turn about; one of them must have been good at such things."""
    with on(p, "S", TABLE[0], 4.10, 1.46):
        w, h, b = 0.62, 0.44, 0.030
        first = len(p.faces)
        for q in ((-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
            p.bevel_box((q[0], -0.019, q[1]), (q[2], 0, q[3]), 0.003, "oak", (0.52, 0.50, 0.50, 0.1))
        grained(p, first)
        x0, x1, z0, z1, y = -w / 2 + b, w / 2 - b, -h / 2 + b, h / 2 - b, -0.010
        quad(p, x0, z0, x1, z1, "paint", SLATE, y)
        white, faint = srgb("#d8d4c4", "trim"), srgb("#8a938c", "trim")
        left, rows, cols = 0.150, len(DUTIES) + 1, 7
        dz, dx = (z1 - z0) / rows, (x1 - x0 - left) / cols
        for j in range(1, rows):
            quad(p, x0, z1 - dz * j - 0.0006, x1, z1 - dz * j + 0.0006, "trim", faint, y - 0.0005)
        for i in range(cols):
            quad(p, x0 + left + dx * i - 0.0006, z0, x0 + left + dx * i + 0.0006, z1, "trim", faint, y - 0.0006)

        def put(text: str, x: float, row: int, tall: float, seed: int, middle: bool = True) -> None:
            lettered(p, text, x, z1 - dz * (row + 0.5) - tall / 2, tall, white, y - 0.0010, 0.12, seed, middle, "trim")
        for i, day in enumerate("MTWTFSS"):
            put(day, x0 + left + dx * (i + 0.5), 0, 0.021, i)
        for j, what in enumerate(DUTIES):
            put(what, x0 + 0.010, j + 1, 0.0195, j, False)
            for i in range(cols):
                put(str(1 + (i + j) % 2), x0 + left + dx * (i + 0.5), j + 1, 0.024, i + 9 * j)
        for s in (-1, 1):  # it hangs from a cord over a nail
            p.tube([(s * w * 0.30, -0.008, h / 2 - 0.004), (0, -0.006, h / 2 + 0.075)], 0.0013, "cloth_plain", 5, srgb("#b8a884", "cloth_plain"), caps=False)
        with at(p, (0, 0.0, h / 2 + 0.076), pitch=90):
            p.lathe([(0.0022, 0.0), (0.0022, 0.012), (0.0055, 0.0125), (0.0004, 0.0145)], "metal", 10, tint=BRASS)


# --- By the back door
def dresser(a: Asset) -> None:
    """Against the wall behind which nobody expects anything: the good plates, thirteen of one set, stood up in two rows, and never one of them chipped. The two of every day hang below, with the cups; on the board a tureen and a bowl of russets."""
    p, wide, deep, board = a.near, 1.46, 0.43, 0.84
    with at(p, (0.104, 5.62, 0), 90):
        x0, x1, f = -wide / 2, wide / 2, -deep
        a.solid_box(x0 - 0.02, f - 0.02, x1 + 0.02, 0, 2.05)
        # below: three drawers over three doors
        quad(p, x0, 0.08, x1, board - 0.035, "trim", dim(PAINT, 0.62), f)
        quad(p, x0, 0, x1, 0.08, "paint", (0.07, 0.06, 0.05, 0), f + 0.05)
        p.poly([(x0, f, 0.08), (x0, f + 0.05, 0.08), (x1, f + 0.05, 0.08), (x1, f, 0.08)], "trim", dim(PAINT, 0.3))
        for x, s in ((x0, 1), (x1, -1)):
            p.poly([(x, 0, 0), (x, f + 0.05, 0), (x, f + 0.05, 0.08), (x, f, 0.08), (x, f, board - 0.03), (x, 0, board - 0.03)][::s], "trim", dim(PAINT, 0.97))
        for i in range(3):
            u0, u1 = x0 + wide * i / 3 + 0.004, x0 + wide * (i + 1) / 3 - 0.004
            drawer(p, u0, 0.655, u1, 0.80, f)
            leaf(p, u0, 0.09, u1, 0.647, f, 1 if i == 0 else -1)
        p.bevel_box((x0 - 0.016, f - 0.028, board - 0.034), (x1 + 0.016, 0, board), 0.006, "oak", SCRUBBED)
        # above: matchboard, two uprights, three shelves, a moulded top
        top, back, d = 2.02, -0.014, 0.19
        n = 13
        for i in range(n):
            u0, u1 = x0 + 0.02 + (wide - 0.04) * i / n, x0 + 0.02 + (wide - 0.04) * (i + 1) / n
            quad(p, u0, board, u1 - 0.004, top, "trim", dim(PAINT, 0.80 + 0.03 * (i % 3)), back)
            quad(p, u1 - 0.004, board, u1, top, "trim", dim(PAINT, 0.4), back)
        for x in (x0, x1 - 0.022):
            p.bevel_box((x, -d, board), (x + 0.022, 0, top), 0.003, "trim", PAINT)
        shelves = (1.24, 1.62)
        for z in shelves:
            p.bevel_box((x0 + 0.022, -d + 0.008, z - 0.018), (x1 - 0.022, back, z), 0.003, "trim", PAINT)
            p.bevel_box((x0 + 0.022, -0.082, z), (x1 - 0.022, -0.074, z + 0.007), 0.002, "trim", PAINT)  # keeps the plates from sliding
        for z0, z1, out in ((top - 0.05, top, 0.012), (top, top + 0.022, 0.028), (top + 0.022, top + 0.034, 0.040)):
            p.bevel_box((x0 - out, -d - out, z0), (x1 + out, 0, z1), 0.004, "trim", PAINT)
        ink = srgb("#33506e", "glaze")
        for z, many in ((shelves[1], 6), (shelves[0], 7)):
            for i in range(many):
                x = x0 + 0.115 + (wide - 0.23) * i / (many - 1)
                r = 0.114 if many == 6 else 0.098
                with at(p, (x, -0.071, z + r * 0.985), pitch=79):
                    plate(p, r, ink, 26, under=False)
        # under the lower shelf, on hooks: six cups; one hook has none
        for i in range(7):
            x = x0 + 0.14 + (wide - 0.28) * i / 6
            p.tube([(x, -0.11, shelves[0] - 0.017), (x, -0.11, shelves[0] - 0.032), (x, -0.120, shelves[0] - 0.040), (x, -0.130, shelves[0] - 0.034)], 0.0016, "metal", 5, BRASS)
            if i == 5:
                continue
            with at(p, (x, -0.12, shelves[0] - 0.108), 90 + (i * 37) % 23 - 11), at(p, (0, 0, 0), pitch=-66):
                cup(p, 0.040, 0.060, line=ink, sides=16)
        # the board
        with at(p, (-0.42, -0.21, board)):
            tureen(p, ink)
        with at(p, (0.40, -0.23, board)):
            p.lathe([(0.052, 0.0), (0.060, 0.006), (0.112, 0.045), (0.140, 0.082), (0.143, 0.086), (0.137, 0.085), (0.108, 0.048), (0.050, 0.014), (0.0005, 0.012)], "glaze", 28, tint=srgb("#8a6a3c", "glaze"))
            for i, (x, y, z) in enumerate(((0.050, 0.0, 0.066), (-0.026, 0.046, 0.066), (-0.028, -0.048, 0.066), (0.004, 0.002, 0.118))):
                with at(p, (x, y, z - 0.036), i * 71):
                    apple(p, *SORTS[3][1:], 460 + i)


def left_on(a: Asset) -> None:
    """Between dresser and back door a small bracket, a globe of milk glass: left on for whoever is still out. It is what one sees of the kitchen from the front door."""
    p = a.near
    with at(p, (0.104, 6.60, 1.80), 90):
        with at(p, (0, 0, 0), pitch=90):
            p.lathe([(0.040, 0.0), (0.041, 0.004), (0.030, 0.012), (0.012, 0.016), (0.0004, 0.017)], "chrome", 24, tint=BRASS_C)
        p.tube([(0, -0.012, 0), (0, -0.060, -0.022), (0, -0.105, -0.012), (0, -0.120, 0.020), (0, -0.120, 0.034)], 0.0055, "chrome", 12, BRASS_C)
        p.lathe([(0.012, 0.030), (0.031, 0.034), (0.033, 0.041), (0.029, 0.043)], "chrome", 24, (0, -0.120, 0), BRASS_C)
        q = np.linspace(-0.40 * math.pi, 0.5 * math.pi, 11)
        p.lathe([(max(0.0004, 0.052 * math.cos(k)), 0.090 + 0.052 * math.sin(k)) for k in q], "lit", 28, (0, -0.120, 0), glow("#ffd49a", 1.3))
        a.lamp("table", (0, -0.120, 0.090), 0.09, room="kitchen", size=0.05)


def tureen(p: Mesh, ink: Tint) -> None:
    """For soup, for more than two."""
    white = srgb("#d8d4c6", "enamel")
    p.lathe([(0.062, 0.0), (0.064, 0.008), (0.050, 0.018), (0.080, 0.034), (0.118, 0.070), (0.126, 0.104), (0.122, 0.126), (0.131, 0.130)], "enamel", 32, tint=white)
    p.lathe([(0.1265, 0.104), (0.1232, 0.120)], "glaze", 32, tint=ink)
    p.lathe([(0.131, 0.130), (0.128, 0.137), (0.104, 0.152), (0.062, 0.172), (0.022, 0.181), (0.012, 0.184), (0.010, 0.192), (0.019, 0.202), (0.015, 0.212), (0.0005, 0.216)], "enamel", 32, tint=white)
    for s in (-1, 1):
        p.tube([(s * 0.118, -0.030, 0.092), (s * 0.150, -0.026, 0.100), (s * 0.158, 0, 0.103), (s * 0.150, 0.026, 0.100), (s * 0.118, 0.030, 0.092)][::s], 0.0062, "enamel", 8, white)


def by_the_door(a: Asset) -> None:
    """Out and in again, not long ago: two pairs of rubber boots on newspaper, his and hers, a pool under each; a lantern, blown out; on pegs a hank of the string with which something was tied up in sacking, and the knife."""
    p = a.near
    from clutter import newspaper

    for x, y, yaw in ((0.42, 7.55, 92), (0.44, 7.18, 88)):
        with at(p, (x, y, 0.001), yaw):
            newspaper(p, 0.33, 0.42, 0.0022)
    for x, y, r, s in ((0.47, 7.56, 0.085, 5), (0.42, 7.17, 0.070, 8), (0.60, 7.42, 0.055, 3)):
        p.poly([(u, w, 0.0042 if s != 3 else 0.0012) for u, w in blob(x, y, r, s, 18, 1.2)], "linoleum" if s == 3 else "paper", WET)
    his_, hers_ = boot("rubber", "#2c3a30", 0.33, near=80), boot("rubber", "#5a2a24", 0.27, near=80)
    for y, b, k in ((7.55, his_, 1.0), (7.18, hers_, 0.9)):
        for s in (-1, 1):
            with at(p, (0.45 + 0.012 * s, y + 0.062 * s, 0.0036), 90 + 4 * s, scale=(-k * s, k, k)):
                stamp(p, b)
    with at(p, (0.40, 6.80, 0.0), 25):
        lantern(p)
    with on(p, "W", 0.15, 7.20, 1.62):
        p.bevel_box((-0.36, -0.018, -0.045), (0.36, 0, 0.045), 0.004, "trim", PAINT)
        for k in range(4):
            x = -0.27 + 0.18 * k
            p.tube([(x, -0.016, 0.0), (x, -0.050, 0.010), (x, -0.074, 0.020)], [0.0085, 0.0075, 0.0100], "walnut", 10, KNOB)
        string = srgb("#b89a68", "cloth_plain")
        for i in range(5):  # the hank
            t = np.linspace(-0.10, 1.10, 13) * math.pi
            q = np.c_[-0.27 + (0.030 + 0.004 * i) * np.cos(t) * np.sin(t) ** 0 * 1.0, np.full(13, -0.036 - 0.0045 * i), -0.13 - 0.008 * i + 0.0 * t]
            q[:, 2] = np.where(np.sin(t) > 0, -0.20 - 0.010 * i - 0.030 * np.sin(t), -0.20)
            ring = np.vstack([(-0.27 - 0.010, -0.040 - 0.0045 * i, 0.016), (-0.27 + (0.030 + 0.004 * i), -0.036 - 0.0045 * i, -0.10), q, (-0.27 - (0.030 + 0.004 * i), -0.036 - 0.0045 * i, -0.10), (-0.27 + 0.006, -0.040 - 0.0045 * i, 0.017)])
            p.tube(ring, 0.0026, "cloth_plain", 5, dim(string, 0.9 + 0.05 * i), caps=False)
        for s in (-1, 1):  # secateurs
            p.tube(bend([(-0.09 + s * 0.004, -0.052, 0.012), (-0.09 + s * 0.022, -0.046, -0.05), (-0.09 + s * 0.012, -0.040, -0.105), (-0.09 + s * 0.002, -0.036, -0.125)], 2), 0.0062, "paint", 8, srgb("#7a2a1e", "paint"))
        p.poly([(-0.104, -0.036, -0.120), (-0.080, -0.036, -0.120), (-0.086, -0.036, -0.188), (-0.098, -0.036, -0.170)], "metal", STEEL)
        p.poly([(-0.104, -0.034, -0.120), (-0.098, -0.034, -0.170), (-0.086, -0.034, -0.188), (-0.080, -0.034, -0.120)], "metal", STEEL)
    gloves(p)
    mat(p)
    switch(p, "W", 0.15, 6.62, 1, (-1,))
    a.solid_box(0.15, 6.98, 0.62, 7.78, 0.35)


def gloves(p: Mesh) -> None:
    """One on each of the two pegs that are left, his and hers, thumbs still where thumbs were; the others are in the pockets of the coats."""
    from wear import mitten

    with on(p, "W", 0.15, 7.20, 1.62):
        for x, dye, k in ((0.090, "#5a5048", 1.05), (0.270, "#3f5a78", 0.92)):
            with at(p, (x, -0.056, 0.004), roll=5 if x < 0.2 else -7, scale=(-1, 1, 1) if x < 0.2 else 1):
                mitten(p, srgb(dye, "wool"), k)


def lantern(p: Mesh) -> None:
    """For barns: tin, a globe, a wire bail. Out; its glass is black on one side."""
    tin = srgb("#5a6a5e", "paint")
    p.lathe(lean(rounded([(0.062, 0.0), (0.070, 0.005), (0.070, 0.036), (0.062, 0.046), (0.030, 0.054), (0.030, 0.068), (0.040, 0.074)], 1), 0.0010), "paint", 15, tint=tin)
    p.clear(lean(rounded([(0.036, 0.074), (0.049, 0.103), (0.046, 0.135), (0.034, 0.166)], 2)), 15)
    p.lathe([(0.012, 0.074), (0.010, 0.092), (0.0004, 0.093)], "metal", 10, tint=BRASS)
    p.lathe(lean(rounded([(0.038, 0.164), (0.044, 0.170), (0.040, 0.192), (0.026, 0.202), (0.026, 0.222), (0.036, 0.226), (0.026, 0.240), (0.0004, 0.244)], 1), 0.0010), "paint", 15, tint=tin)
    for s in (-1, 1):
        p.tube(bend([(s * 0.060, 0, 0.040), (s * 0.077, 0, 0.075), (s * 0.077, 0, 0.165), (s * 0.058, 0, 0.206), (s * 0.026, 0, 0.212)], 1), 0.0062, "paint", 7, tin, caps=False)
    for z in (0.100, 0.138):
        t = np.linspace(0, 2 * np.pi, 15)
        p.tube(np.c_[0.0535 * np.cos(t), 0.0535 * np.sin(t), np.full(15, z)], 0.0014, "metal", 3, STEEL, caps=False)
    t = np.linspace(0, np.pi, 9)
    p.tube(np.c_[0.078 * np.cos(t), 0.082 * np.sin(t), 0.186 - 0.040 * np.sin(t)], 0.0019, "metal", 4, STEEL, caps=False)


def mat(p: Mesh) -> None:
    """Rags woven on a frame, before the sink, where they stand side by side."""
    dyes = [srgb(c, "wool") for c in ("#7a7466", "#4e5a62", "#9a8a68", "#7a4238", "#a89a78", "#4e5a48")]
    x0, x1, y0, y1, n = 4.02, 5.12, 6.62, 7.12, 20
    rng = np.random.default_rng(2)
    for i in range(n):
        a_, b_ = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
        c = dim(dyes[int(rng.integers(6))], float(rng.uniform(0.85, 1.1)))
        e = float(rng.uniform(-0.006, 0.006))
        v = np.array([(u, y, z) for u, z in ((a_, 0.0055), ((a_ + b_) / 2, 0.0088), (b_, 0.0055)) for y in (y0 + e, y1 + e)])
        p.add(v, [(0, 2, 3, 1), (2, 4, 5, 3)], "wool", c, smooth=True)
        for y, s in ((y0 + e, 1), (y1 + e, -1)):
            p.poly([(a_, y, 0.0004), (b_, y, 0.0004), (b_, y, 0.0055), ((a_ + b_) / 2, y, 0.0088), (a_, y, 0.0055)][::s], "wool", dim(c, 0.8))
    for x, s in ((x0, -1), (x1, 1)):
        p.poly([(x, y0, 0.0004), (x, y1, 0.0004), (x, y1, 0.0055), (x, y0, 0.0055)][::s], "wool", dyes[0])


# --- Light
def lamp(a: Asset) -> None:
    """Over the window a bent arm, a green shade, white within: the one light that is on. It has a chain; the chain has a button on it."""
    p = a.near
    with on(p, "N", 4.60, Y1):
        z = 2.262
        with at(p, (0, 0, z), pitch=90):
            p.lathe(lean(rounded([(0.048, 0.0), (0.050, 0.008), (0.036, 0.020), (0.014, 0.026)], 2)), "enamel", 22, tint=srgb("#d8d2be", "enamel"))
        p.tube(bend([(0, -0.02, z), (0, -0.14, z + 0.028), (0, -0.255, z + 0.012), (0, -0.300, z - 0.055)], 3), 0.0072, "chrome", 12, BRASS_C, caps=False)
        with at(p, (0, -0.306, z - 0.148), pitch=-7):
            p.lathe([(0.016, 0.060), (0.021, 0.064), (0.021, 0.098), (0.0004, 0.104)], "chrome", 16, tint=BRASS_C)
            prof = lean(rounded([(0.020, 0.068), (0.040, 0.060), (0.080, 0.034), (0.112, 0.002), (0.120, -0.016)], 3), 0.0008)
            p.lathe(prof[::-1], "enamel", 28, tint=srgb("#2f5a44", "enamel"))
            n = 29
            t = np.arange(n) / 28 * 2 * math.pi
            v = np.vstack([np.c_[(r - 0.0022) * np.cos(t), (r - 0.0022) * np.sin(t), np.full(n, zz - 0.0012)] for r, zz in prof])
            hot = np.interp([q[0] for q in prof], (0.02, 0.05, 0.12), (2.0, 1.5, 0.55))
            p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(prof) - 1) for i in range(28)], "lit", np.vstack([np.tile(glow("#ffd9a0", float(m)), (n, 1)) for m in hot]), smooth=True)
            q = np.linspace(0, 2 * math.pi, 29)
            p.tube(np.c_[0.119 * np.cos(q), 0.119 * np.sin(q), np.full(29, -0.0165)], 0.0020, "enamel", 6, srgb("#26483a", "enamel"), caps=False)
            light_bulb(p, (0, 0, 0.014), 6.0, 0.028, True, 16)
            a.lamp("ceiling", (0, 0, -0.012), 0.14, room="kitchen", size=0.035)
            p.tube([(0.020, 0, 0.080), (0.030, 0, 0.076), (0.036, -0.004, 0.030), (0.036, -0.006, -0.105)], 0.0009, "metal", 4, BRASS, caps=False)
            p.lathe([(0.0055, -0.106), (0.0065, -0.111), (0.0004, -0.116)], "plastic", 10, (0.036, -0.006, 0), srgb("#ece2ca", "plastic"))
    cable(p, [(4.60, Y1 - 0.012, 2.285), (4.60, Y1 - 0.004, 2.32), (4.60, Y1 - 0.004, 2.352)], 0.0040, srgb("#c8bea0", "plastic"), 6, 2)
    from gfit import bowl

    bowl(a, 2.9, 5.75, 0.155, z=CEIL)


__all__ = ["STEAM", "kitchen"]
