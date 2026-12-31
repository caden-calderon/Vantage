"""The wash room behind the kitchen: where he takes the day's grease off and she the flour. Two towels, two mugs with a brush each; his shirt soaking; her whites on the line, for he hangs them out when he comes home. Axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from enline import BRASS, IRON
from enplan import X0, Y1
from forms import bend, hung, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, srgb
from things import at, ball, dim, disc, grained, level, quad
from walls import on, outlet

WHITE = srgb("#d2cfc4", "cloth_plain")
STEAM: list[list[float]] = []


def washer(a: Asset) -> None:
    """A top loader of the sixties, its lid up; on the lid of the drier side a box of soda and a row of clothes pins clipped to the edge."""
    p = a.near
    enamel = srgb("#dcd8ca", "enamel")
    with on(p, "N", -0.62, Y1):
        soft(p, (-0.34, -0.66, 0.03), (0.34, -0.02, 0.90), 0.016, "enamel", enamel, "kb")
        p.box((-0.32, -0.63, 0), (0.32, -0.03, 0.035), "rubber", (0.7, 0.7, 0.7, 0), skip="bt")
        o = lambda g, z: raise_(oblong(-0.25 + g, -0.52 + g, 0.25 - g, -0.13 - g, 0.05, 4), z)
        loops(p, [o(0, 0.9005), o(0.006, 0.903), o(0.012, 0.8985), o(0.016, 0.86)], "enamel", dim(enamel, 0.9))
        c = np.array((0.0, -0.325))
        t = np.arange(20) / 20 * 2 * math.pi + math.pi / 20
        tub = lambda r, z: np.c_[c[0] + r * np.cos(t), c[1] + r * 0.86 * np.sin(t), np.full(20, z)]
        loops(p, [tub(0.215, 0.875), tub(0.205, 0.80), tub(0.20, 0.62)], "enamel", srgb("#8d9aa0", "enamel"), cap=True)
        p.lathe([(0.030, 0.62), (0.026, 0.80), (0.018, 0.835), (0.0004, 0.84)], "plastic", 18, (float(c[0]), float(c[1]), 0), srgb("#c9c4b4", "plastic"))
        with at(p, (0, -0.125, 0.905), pitch=-78):
            soft(p, (-0.256, -0.40, 0.0), (0.256, 0.0, 0.016), 0.006, "enamel", enamel)
        soft(p, (-0.34, -0.075, 0.90), (0.34, -0.005, 1.075), 0.010, "enamel", enamel, "b")
        quad(p, -0.30, 0.935, 0.30, 1.045, "metal", srgb("#3a4a50", "metal"), -0.0756)
        for x, r in ((-0.18, 0.030), (0.18, 0.022)):
            with at(p, (x, -0.0758, 0.99), pitch=90):
                p.lathe([(r, 0), (r, 0.016), (r * 0.85, 0.022), (0.0004, 0.023)], "chrome", 24)
        a.solid_box(-0.34, -0.66, 0.34, 0)


def line(p: Mesh) -> None:
    """A cord from wall to wall, sagging; on it four aprons of hers and one pair of his socks that did not match when he took them off."""
    y, z = 7.90, 1.93
    x0, x1 = X0, -1.05
    sag = lambda x: z - 0.055 * (1 - ((x - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)
    q = np.linspace(x0, x1, 25)
    p.tube(np.c_[q, np.full(25, y), [sag(v) for v in q]], 0.0022, "wool", 5, srgb("#b8b0a0", "wool"), caps=False)
    for x in (x0, x1):  # hooks; the right one hangs from the ceiling on a bit of chain
        ball(p, (x + (0.012 if x < -3 else 0), y, sag(x)), 0.010, "metal", IRON, 10, 6)
    p.tube([(x1, y, z), (x1, y, 2.44)], 0.0022, "metal", 5, IRON, caps=False)
    for k, (x, w, long) in enumerate(((-3.30, 0.23, 0.74), (-2.72, 0.24, 0.72), (-2.14, 0.23, 0.75))):
        with at(p, (x, y + 0.002, sag(x) - 0.004), roll=0.4 * (k - 1)):
            hung(p, ((0.0, w * 1.02), (0.6, w), (1.0, w * 0.94)), long, "cloth_plain", dim(WHITE, 1.0 - 0.04 * k), full=1.10, nu=13, nv=8, deep=0.030, off=0.002, held=0.02, seed=20 + k, folds=1.6)
            for s in (-0.8, 0.8):
                pin(p, w * s)
    for k, (x, c) in enumerate(((-1.62, "#4a4c50"), (-1.42, "#3a4634"))):
        with at(p, (x, y, sag(x) - 0.004), 90 + 8 * k):
            t = srgb(c, "wool")
            p.tube(bend([(0, 0, 0.0), (0, 0.002, -0.10), (0, -0.002, -0.20), (0, 0.018, -0.262), (0, 0.072, -0.292), (0, 0.102, -0.290)], 3), [0.034, 0.034, 0.033, 0.032, 0.031, 0.030, 0.029, 0.030, 0.032, 0.034, 0.035, 0.034, 0.032, 0.030, 0.024, 0.010], "wool", 14, t)
            for z_ in (-0.012, -0.024):
                p.lathe([(0.0350, z_), (0.0350, z_ - 0.005)][::-1], "wool", 14, tint=dim(srgb("#c8c0ac", "wool"), 0.9))
            pin(p, 0.0)


def pin(p: Mesh, x: float) -> None:
    for s in (-1, 1):
        p.box((x - 0.005, s * 0.0055 - 0.003, -0.030), (x + 0.005, s * 0.0055 + 0.003, 0.034), "oak", srgb("#b89868", "oak"))


def at_the_basin(p: Mesh) -> None:
    """In the bowl a shirt of blue twill, sleeve over the edge, dripping no more; pumice, a brush with its bristles worn aslant; two towels on two hooks, one with a green loop, one with a red."""
    with on(p, "S", -2.30, 6.15):
        n = 30
        t = np.linspace(0, 2 * math.pi, n + 1)
        rows = []
        for r, h in ((0.0, 0.785), (0.35, 0.782), (0.62, 0.770), (0.84, 0.757), (1.0, 0.742)):
            w = 1 + 0.05 * np.sin(5 * t + 1)
            rows.append(np.c_[0.168 * r * w * np.cos(t), -0.235 + 0.118 * r * w * np.sin(t), h + 0.013 * r * (1.05 - r) * 3 * np.sin(4 * t + r * 5) + 0.006 * np.sin(9 * t + 3 * r) * r])
        v = np.vstack(rows)
        p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)[::-1] for j in range(4) for i in range(n)], "cloth_plain", srgb("#3a4c66", "cloth_plain"), smooth=True)
        disc(p, (0, -0.235, 0.757), 0.16, "ice", (0.30, 0.33, 0.36, 0), 28)
        q = bend([(0.06, -0.25, 0.775), (0.10, -0.33, 0.800), (0.115, -0.395, 0.815), (0.122, -0.446, 0.785), (0.125, -0.456, 0.70), (0.120, -0.452, 0.60)], 4)
        s = np.linspace(0, 1, len(q))
        d = np.gradient(q, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        across = np.array((1.0, 0, 0))
        nrm = np.cross(d, across)
        a_ = np.arange(13) / 12 * 2 * math.pi
        half = 0.040 - 0.006 * s
        tube_ = np.vstack([c + np.outer(np.cos(a_) * h, across) + np.outer(np.sin(a_) * 0.010 * (1 + 0.5 * math.sin(k * 1.7)), m) for k, (c, h, m) in enumerate(zip(q, half, nrm, strict=True))])
        m = len(q)
        f = [(j * 13 + i, j * 13 + i + 1, (j + 1) * 13 + i + 1, (j + 1) * 13 + i) for j in range(m - 1) for i in range(12)]
        p.add(tube_, f, "cloth_plain", srgb("#3a4c66", "cloth_plain"), smooth=True)
        with at(p, (-0.19, -0.06, 0.801), 14):
            soft(p, (-0.033, -0.020, 0), (0.033, 0.020, 0.024), 0.008, "concrete", srgb("#a8a498", "concrete"))
        with at(p, (0.19, -0.07, 0.801), -70):
            soft(p, (-0.045, -0.019, 0.012), (0.045, 0.019, 0.026), 0.006, "oak", srgb("#a87a48", "oak"))
            p.box((-0.040, -0.015, 0.0), (0.040, 0.015, 0.012), "wood_raw", srgb("#c8b890", "wood_raw"), skip="t")
    for x, c in ((-1.72, "#2f6a48"), (-1.40, "#9a342a")):
        with on(p, "S", x, 6.15, 1.52):
            with at(p, pitch=90):
                p.lathe([(0.016, 0), (0.014, 0.004), (0.006, 0.006), (0.0055, 0.040), (0.010, 0.046), (0.0004, 0.049)], "chrome", 16, tint=BRASS)
            with at(p, (0, -0.030, -0.035)):
                w = srgb("#c4beac", "cloth_plain")
                band = srgb(c, "cloth_plain")
                hung(p, ((0.0, 0.135), (0.5, 0.115), (0.85, 0.085), (1.0, 0.020)), 0.62, "cloth_plain", w, full=1.7, nu=16, nv=11, deep=0.045, off=0.004, held=0.02, seed=int(-x * 100), folds=3.0, hue=lambda i, j, band=band, w=w: band if j == 2 else w)
                p.tube(bend([(-0.018, -0.006, 0.0), (0, -0.004, 0.036), (0.018, -0.006, 0.0)], 5), 0.003, "cloth_plain", 7, band, caps=False)


def marker(a: Asset) -> None:
    """What burns here at night: the marker lamp off the end of a caboose, on its own bracket, wired: a white glass into the room, a red one and a green one to the sides."""
    p = a.near
    black = srgb("#23262a", "metal")
    with on(p, "S", -2.86, 6.15, 1.46):
        p.bevel_box((-0.030, -0.006, -0.085), (0.030, 0, 0.045), 0.002, "metal", black)
        p.bevel_box((-0.016, -0.150, -0.085), (0.016, -0.004, -0.077), 0.002, "metal", black)
        with at(p, (0, -0.095, -0.077)):
            p.lathe([(0.0, 0.0), (0.056, 0.0), (0.058, 0.004), (0.058, 0.016), (0.052, 0.020), (0.052, 0.150), (0.057, 0.154), (0.057, 0.160), (0.040, 0.176), (0.026, 0.182), (0.026, 0.196), (0.036, 0.199), (0.036, 0.204), (0.018, 0.214), (0.0, 0.216)], "metal", 24, tint=black)
            for turn, glass, glow in ((0, (1.0, 0.78, 0.48), 0.85), (90, (1.0, 0.10, 0.04), 0.42), (-90, (0.10, 0.85, 0.35), 0.30)):  # round glasses in brass rims
                with at(p, (0, 0, 0.086), turn), at(p, (0, -0.046, 0), pitch=90):
                    p.lathe([(0.042, 0.0), (0.042, 0.016), (0.039, 0.0185), (0.0355, 0.016)], "chrome", 24, tint=BRASS)
                    p.lathe([(0.0357, 0.0155), (0.028, 0.0205), (0.027, 0.0190), (0.018, 0.0225), (0.017, 0.0212), (0.0, 0.0235)], "lit", 20, tint=(*glass, glow))
            p.tube(bend([(-0.053, 0, 0.150), (-0.062, 0, 0.205), (0, 0, 0.262), (0.062, 0, 0.205), (0.053, 0, 0.150)], 4), 0.0022, "metal", 6, IRON)
        a.lamp("table", (0, -0.20, 0.010), 0.085, (1.0, 0.60, 0.28), 0.03, room="wash")
        p.tube(bend([(0.02, -0.055, -0.068), (0.034, -0.030, -0.10), (0.034, -0.034, -0.17), (0.034, -0.046, -0.235), (0.034, -0.044, -0.285)], 4), 0.0026, "plastic", 6, srgb("#3a2a1c", "plastic"), caps=False)
        p.bevel_box((0.022, -0.052, -0.314), (0.046, -0.018, -0.284), 0.004, "plastic", srgb("#3a2a1c", "plastic"))
    outlet(p, "S", -2.894, 6.15, 1.14)


def wash(a: Asset) -> None:
    p = a.near
    marker(a)
    first = len(p.faces)
    washer(a)
    line(p)
    a.solid_box(X0, 7.80, -1.25, Y1)  # nobody walks into wet cloth
    at_the_basin(p)
    with on(p, "W", X0, 6.62):  # something to read: a working time table, on a string
        p.tube([(0.30, 0, 0.98), (0.30, -0.012, 0.975)], 0.0022, "metal", 6, IRON)
        with at(p, (0.30, -0.006, 0.86), roll=3):
            p.bevel_box((-0.052, -0.007, -0.09), (0.052, 0, 0.09), 0.002, "paper", (0.90, 0.84, 0.62, 0))
            for i in range(5):
                quad(p, -0.036, 0.055 - 0.018 * i, 0.036 - 0.012 * (i % 3), 0.060 - 0.018 * i, "paper", srgb("#3a3a40", "paper"), -0.0076)
    with on(p, "W", X0, 7.16, 0.66), at(p, (0, -0.075, 0)):  # a roll on a carriage bolt
        with at(p, (-0.06, 0, 0), 90, pitch=90):
            p.lathe([(0.020, 0.0), (0.054, 0.0), (0.055, 0.002), (0.055, 0.098), (0.054, 0.10), (0.020, 0.10)], "trim", 28, tint=(0.60, 0.59, 0.57, 0))
        p.tube([(-0.075, 0, 0), (0.06, 0, 0)], 0.0045, "metal", 8, IRON)
        for x in (-0.072, 0.052):
            p.box((x - 0.002, -0.006, -0.006), (x + 0.002, 0.075, 0.006), "metal", IRON, skip="k")
    level(p, -2.62, 6.62, -1.98, 7.02, 0.0075, "carpet", srgb("#5a6a5c", "carpet"))
    p.box((-2.62, 6.62, 0), (-1.98, 7.02, 0.0074), "carpet", srgb("#46544a", "carpet"), skip="bt")
    grained(p, first)


__all__ = ["PLAIN", "wash"]
