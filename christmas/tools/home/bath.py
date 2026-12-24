"""The bathroom: pink tiles of 1965, and the baby's bath, with the water still in it. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL
from living import woven
from parents import mound
from sills import roller
from small import blob, ink
from things import at, ball, cells, dim, disc, glow, level, quad, star_points
from walls import BRASS, IVORY, on

WHITE: Tint = (0.62, 0.61, 0.57, 0)
"""Enamel, thirty years old, on `trim`."""
STEEL = (0.5, 0.5, 0.5, 0.0)


def bowl(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, rings: Sequence[tuple[float, float, float, float, float, float]], mats: Sequence[tuple[str, Tint]], n: int = 24, close: bool = True) -> None:
    """A level top from a rectangle in to a hole, and down into it. rings: middle, half axes, height, and how square (2 an ellipse, 6 nearly a box); mats: for the top, then for each step from ring to ring."""
    cx, cy = rings[0][0], rings[0][1]
    corner = [math.atan2(b - cy, a - cx) % (2 * math.pi) for a in (x0, x1) for b in (y0, y1)]
    base = [q for q in np.arange(n) / n * 2 * math.pi if min(abs((q - c + math.pi) % (2 * math.pi) - math.pi) for c in corner) > 0.45 * math.pi / n]
    t = np.array(sorted([*base, *corner]))
    c, s = np.cos(t), np.sin(t)
    k = np.minimum(np.where(c > 0, x1 - cx, cx - x0) / np.maximum(np.abs(c), 1e-9), np.where(s > 0, y1 - cy, cy - y0) / np.maximum(np.abs(s), 1e-9))
    loops = [np.c_[cx + c * k, cy + s * k, np.full(len(t), z)]]
    for mx, my, rx, ry, h, e in rings:
        r = ((np.abs(c) / rx) ** e + (np.abs(s) / ry) ** e) ** (-1 / e)
        loops.append(np.c_[mx + c * r, my + s * r, np.full(len(t), h)])
    m = len(t)
    for i, (mat, tint) in enumerate(mats):
        p.add(np.vstack(loops[i : i + 2]), [(q, (q + 1) % m, m + (q + 1) % m, m + q) for q in range(m)], mat, tint, smooth=i > 0)
    if close:
        p.poly(loops[len(mats)], *mats[-1])


def tub(a: Asset) -> None:
    """Across the far end, its taps at the right; half full."""
    p = a.near
    x0, y0, x1, y1, z = -5.995, 0.19, -4.505, 0.94, 0.42
    cx, cy = -5.25, 0.555
    bowl(p, x0, y0, x1, y1, z, [(cx, cy, 0.67, 0.30, z - 0.004, 5), (cx, cy, 0.645, 0.275, z - 0.05, 4.5), (cx - 0.0, cy, 0.61, 0.25, 0.225, 4)], [("trim", WHITE)] * 3, 24, close=False)
    p.add(np.array([(x0, y1, 0), (x1, y1, 0), (x1, y1, z - 0.03), (x0, y1, z - 0.03), (x0, y1 + 0.012, z - 0.03), (x1, y1 + 0.012, z - 0.03), (x1, y1 + 0.012, z), (x0, y1 + 0.012, z), (x0, y1, z), (x1, y1, z)]), [(1, 0, 3, 2), (2, 3, 4, 5), (5, 4, 7, 6), (6, 7, 8, 9)], "trim", dim(WHITE, 0.97))
    t = np.arange(28) / 28 * 2 * math.pi  # the water, gone grey with soap
    r = ((np.abs(np.cos(t)) / 0.612) ** 4 + (np.abs(np.sin(t)) / 0.252) ** 4) ** -0.25
    p.poly([(cx + q * math.cos(s), cy + q * math.sin(s), 0.23) for q, s in zip(r, t)], "ice", (0.78, 0.8, 0.72, 0))
    a.solid_box(-6.0, 0.18, -4.5, 0.95, 0.5)


def in_the_water(p: Mesh) -> None:
    """A duck, a boat, what is left of the foam."""
    z = 0.23
    for x, y, r, s in ((-5.55, 0.42, 0.085, 2), (-5.42, 0.47, 0.05, 7), (-4.90, 0.42, 0.075, 5), (-4.80, 0.50, 0.035, 1), (-5.20, 0.70, 0.045, 9), (-5.63, 0.62, 0.04, 4)):
        o = blob(x, y, r, s, 10, 0.7)
        p.add(np.array([(u, v, z + 0.001) for u, v in o] + [(x, y, z + 0.012)]), [(i, (i + 1) % 10, 10) for i in range(10)], "trim", (0.72, 0.72, 0.70, 0), smooth=True)
    yellow, beak = srgb("#e0b01c", "plastic"), srgb("#c8541a", "plastic")
    with at(p, (-4.98, 0.63, z - 0.012), -62, roll=-5):  # the duck, looking at the door; front to -y
        st = ((-0.062, 0.012, 0.018, 0.03), (-0.045, 0.036, 0.0, 0.052), (-0.01, 0.045, -0.004, 0.058), (0.03, 0.038, 0.0, 0.053), (0.058, 0.02, 0.022, 0.058), (0.075, 0.006, 0.05, 0.064))
        t = np.arange(10) / 9 * 2 * math.pi
        v = np.vstack([np.c_[w * np.cos(t), np.full(10, y), (lo + hi) / 2 + (hi - lo) / 2 * np.sin(t)] for y, w, lo, hi in st])
        p.add(v, [(k * 10 + i, (k + 1) * 10 + i, (k + 1) * 10 + i + 1, k * 10 + i + 1)[::-1] for k in range(len(st) - 1) for i in range(9)], "plastic", yellow, smooth=True)
        ball(p, (0, -0.032, 0.082), 0.033, "plastic", yellow, 9, 5)
        p.add(np.array([(-0.015, -0.060, 0.077), (0.015, -0.060, 0.077), (0.012, -0.084, 0.075), (-0.012, -0.084, 0.075), (0, -0.062, 0.088), (0, -0.063, 0.068)]), [(0, 3, 4), (3, 2, 4), (2, 1, 4), (3, 0, 5), (2, 3, 5), (1, 2, 5)], "plastic", beak)
        for s in (-1, 1):
            ball(p, (s * 0.021, -0.054, 0.092), 0.0048, "plastic", srgb("#141414", "plastic"), 5, 2)
            p.add(np.array([(s * 0.043, -0.02, 0.034), (s * 0.047, 0.012, 0.024), (s * 0.040, 0.05, 0.05), (s * 0.041, 0.0, 0.05)]), [(0, 1, 2, 3)[:: s]], "plastic", dim(yellow, 0.86), smooth=True)
    with at(p, (-5.27, 0.46, z - 0.014), 24, roll=7):  # his boat
        hull = [(-0.085, 0), (-0.06, -0.036), (0.045, -0.036), (0.098, 0), (0.045, 0.036), (-0.06, 0.036)]
        n = len(hull)
        v = np.array([(x * 0.86, y * 0.7, 0) for x, y in hull] + [(x, y, 0.042) for x, y in hull])
        p.add(v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "plastic", srgb("#a82420", "plastic"))
        p.poly([(*q, 0.042) for q in hull], "plastic", srgb("#ddd6c4", "plastic"))
        p.box((-0.045, -0.02, 0.042), (0.03, 0.02, 0.066), "plastic", srgb("#ddd6c4", "plastic"), skip="b")
        p.box((-0.018, -0.0205, 0.049), (-0.006, 0.0205, 0.059), "plastic", srgb("#24406e", "plastic"), skip="btlr")
        p.lathe([(0.012, 0.066), (0.012, 0.094), (0.008, 0.094)], "plastic", 8, (-0.012, 0, 0), srgb("#24406e", "plastic"))


def fittings_of_tub(p: Mesh) -> None:
    with on(p, "E", -4.5, 0.555):  # taps, spout, the pipe of the shower: at the right end
        with at(p, (0, -0.005, 0.56), pitch=90):
            p.lathe([(0.026, 0), (0.02, 0.012), (0.018, 0.02)], "chrome", 8, tint=STEEL)
        p.tube([(0, 0, 0.56), (0, -0.09, 0.56), (0, -0.125, 0.545), (0, -0.13, 0.52)], [0.016, 0.018, 0.018, 0.015], "chrome", 8, STEEL)
        for s in (-1, 1):
            with at(p, (s * 0.1, 0, 0.68), pitch=90):
                p.lathe([(0.032, 0), (0.026, 0.012), (0.01, 0.016), (0.024, 0.04), (0.02, 0.062), (0.0005, 0.065)], "chrome", 6, tint=STEEL)
        p.tube([(0, 0, 1.92), (0, -0.09, 1.93), (0, -0.14, 1.89)], 0.009, "chrome", 5, STEEL, caps=False)
        with at(p, (0, -0.135, 1.895), pitch=-38):
            p.lathe([(0.03, -0.05), (0.03, -0.035), (0.012, 0.0), (0.0005, 0.0)], "chrome", 9, tint=STEEL)
            p.poly([(0.03 * math.cos(q), 0.03 * math.sin(q), -0.05) for q in np.arange(9) * -0.698], "plastic", srgb("#6a6a6c", "plastic"))
    # On the rim: shampoo that does not sting, a flannel over the edge
    for x, y, r, h, c, cap in ((-4.58, 0.27, 0.028, 0.16, "#c9a032", "#e0dccc"), (-4.66, 0.255, 0.024, 0.19, "#3a6a74", "#d8d0bc")):
        p.lathe([(r, 0), (r, h * 0.72), (r * 0.42, h * 0.84)], "plastic", 6, (x, y, 0.42), srgb(c, "plastic"))
        p.lathe([(r * 0.5, h * 0.82), (r * 0.5, h), (0.0005, h)], "plastic", 6, (x, y, 0.42), srgb(cap, "plastic"))
    flannel = lambda u, v: np.c_[-5.13 + 0.17 * u + 0.012 * np.sin(v * 5), np.interp(v, [0, 0.38, 0.45, 0.62, 0.7, 1], [0.967, 0.965, 0.945, 0.865, 0.846, 0.832]) + 0.004 * np.sin(u * 11) * (v < 0.4), np.interp(v, [0, 0.38, 0.45, 0.62, 0.7, 1], [0.30, 0.418, 0.431, 0.430, 0.415, 0.33])]
    cells(p, lambda u, v: flannel(1 - u, v), 3, 10, "wool", lambda i, j: dim(srgb("#6f9a94", "wool"), 0.8 if j in (1,) else 1.0))


def ready(p: Mesh) -> None:
    """In front of the tub: the mat, the baby's towel spread on it with its hood; and he is off: two steps, some drops."""
    with at(p, (-5.455, 1.27, 0), 2):
        p.bevel_box((-0.33, -0.23, 0), (0.33, 0.23, 0.018), 0.008, "wool", srgb("#4f7a78", "wool"))
    with at(p, (-5.47, 1.29, 0.019), 11):
        cream, trim = srgb("#d6c48e", "wool"), srgb("#5f8f8a", "wool")
        f = lambda u, v: np.c_[(u - 0.5) * 0.56 + 0.012 * np.sin(v * 8), (v - 0.5) * 0.50 + 0.012 * np.sin(u * 7 + 1), 0.006 + 0.006 * np.sin(u * 17 + v * 4) * np.sin(v * 13 + 1) + 0.03 * np.exp(-((u - 0.96) ** 2 + (v - 0.1) ** 2) * 60)]
        cells(p, f, 9, 8, "wool", lambda i, j: trim if i in (0, 8) or j in (0, 7) else dim(cream, 1.0 if (i + j) % 2 else 0.95))
        with at(p, (-0.21, 0.18, 0.014), 45):  # the hood, a corner sewn double, with two round ears
            p.add(np.array([(-0.13, -0.11, 0.004), (0.13, -0.11, 0.004), (0.0, 0.02, 0.006), (0.0, -0.10, 0.026), (0, -0.05, 0.03)]), [(0, 3, 4), (3, 1, 4), (0, 4, 2), (4, 1, 2)], "wool", dim(cream, 1.08), smooth=True)
            for s in (-1, 1):
                p.lathe([(0.027, 0.0), (0.026, 0.014), (0.0005, 0.018)], "wool", 7, (s * 0.062, -0.052, 0.012), trim)
        for x, y, r, s in ((0.03, -0.03, 0.05, 1), (0.10, 0.05, 0.035, 6)):  # and it is wet already
            p.poly([(u, v, 0.0145) for u, v in blob(x, y, r, s, 8)], "wool", dim(cream, 0.55))
    wet: Tint = (0.20, 0.19, 0.18, 0)
    for x, y, yaw, left in ((-5.50, 1.71, 8, True), (-5.37, 1.90, -6, False)):  # his feet are eleven centimetres long
        with at(p, (x, y, 0.0022), yaw, scale=(-1 if left else 1, 1, 1)):
            p.poly([(-0.017, -0.05, 0), (0.0, -0.057, 0), (0.017, -0.05, 0), (0.02, -0.03, 0), (0.016, -0.005, 0), (0.026, 0.022, 0), (0.02, 0.036, 0), (-0.018, 0.04, 0), (-0.024, 0.025, 0), (-0.010, -0.005, 0), (-0.02, -0.032, 0)], "ice", wet)
            for k, r in enumerate((0.0085, 0.006, 0.0055, 0.005, 0.0045)):
                disc(p, (-0.018 + 0.0112 * k, 0.053 - 0.0024 * k * k * 0.7, 0), r, "ice", wet, 6)
    for x, y, r in ((-5.60, 1.60, 0.012), (-5.43, 1.62, 0.018), (-5.56, 1.83, 0.009), (-5.44, 1.99, 0.013), (-5.31, 1.80, 0.007), (-5.40, 2.12, 0.008), (-5.36, 2.26, 0.005)):
        p.poly([(u, v, 0.0022) for u, v in blob(x, y, r, round(r * 999), 7)], "ice", wet)


def basin_things(a: Asset) -> None:
    """In the frame of the cupboard's wall, z 0 its top; x to the right is toward the tub."""
    p = a.near
    for s in (-1, 1):
        with at(p, (s * 0.075, -0.045, 0.0)):
            p.lathe([(0.024, 0), (0.011, 0.014), (0.022, 0.035), (0.018, 0.052), (0.0005, 0.054)], "chrome", 6, tint=STEEL)
    p.tube([(0, -0.04, 0), (0, -0.042, 0.075), (0, -0.07, 0.10), (0, -0.13, 0.085), (0, -0.14, 0.066)], [0.014, 0.012, 0.012, 0.011, 0.011], "chrome", 7, STEEL)
    with at(p, (-0.33, -0.11, 0)):  # four brushes: one is very small, and has never been much use
        p.lathe([(0.027, 0), (0.032, 0.092), (0.026, 0.012), (0.0005, 0.012)], "ice", 9, tint=(0.78, 0.8, 0.76, 0))
        for q, lean, long, c in ((0.6, 14, 0.185, "#24508a"), (2.4, 16, 0.185, "#a82838"), (3.9, 15, 0.155, "#7a4a9a"), (5.3, 13, 0.125, "#d8a820")):
            with at(p, (-0.012 * math.cos(q), -0.012 * math.sin(q), 0.013), math.degrees(q), roll=lean):
                p.tube([(0, 0, 0), (0, 0, long * 0.6), (0, 0, long)], [0.0042, 0.003, 0.004], "plastic", 4, srgb(c, "plastic"))
                p.box((0.003, -0.0045, long - 0.026), (0.014, 0.0045, long - 0.002), "trim", (0.68, 0.67, 0.64, 0), skip="l")
    with at(p, (-0.33, -0.30, 0), 38):  # paste, and where is its cap
        p.tube([(0, -0.07, 0.014), (0.002, -0.02, 0.0145), (0, 0.02, 0.008), (0.003, 0.075, 0.003)], [0.0125, 0.017, 0.02, 0.024], "plastic", 8, (0.82, 0.82, 0.79, 0))
        p.poly([(-0.012, -0.045, 0.0305), (0.013, -0.045, 0.0305), (0.015, -0.005, 0.0275), (-0.014, -0.005, 0.0275)], "plastic", srgb("#b02828", "plastic"))
        p.tube([(0, -0.07, 0.014), (0, -0.081, 0.014)], 0.006, "plastic", 6, (0.7, 0.7, 0.68, 0))
        ball(p, (0.001, -0.089, 0.007), 0.0075, "trim", srgb("#8fc0b4", "trim"), 6, 3)
    with at(p, (0.335, -0.30, 0), 62):  # razor
        p.tube([(0, -0.055, 0.007), (0, 0.01, 0.007), (0, 0.04, 0.012)], [0.0055, 0.0045, 0.004], "chrome", 6, STEEL)
        p.box((-0.021, 0.034, 0.008), (0.021, 0.046, 0.016), "chrome", STEEL)
    p.lathe([(0.026, 0), (0.031, 0.10), (0.025, 0.035), (0.0005, 0.034)], "ice", 8, (0.33, -0.12, 0), (0.75, 0.78, 0.74, 0))
    with at(p, (0.30, -0.40, 0), -10):  # soap, worn thin, in its dish
        p.lathe([(0.03, 0), (0.05, 0.012), (0.046, 0.012), (0.03, 0.004)], "trim", 10, tint=srgb("#b88a88", "trim"))
        p.lathe([(0.03, 0.006), (0.031, 0.014), (0.018, 0.02), (0.0005, 0.021)], "trim", 8, tint=(0.62, 0.6, 0.46, 0))
    # Mirror cabinet: two doors, the one by the window ajar
    with at(p, (0, 0, 0.55)):
        w, h, d = 0.33, 0.56, 0.115
        white: Tint = (0.56, 0.55, 0.51, 0)
        for box in ((-w, -d, 0, -w + 0.015, 0, h), (w - 0.015, -d, 0, w, 0, h), (-w, -d, 0, w, 0, 0.015), (-w, -d, h - 0.015, w, 0, h)):
            p.box(box[:3], box[3:], "trim", white, skip="k")
        quad(p, -w, 0, w, h, "trim", dim(white, 0.8), -0.003)
        def pane(p: Mesh) -> None:  # from its hinge along x, its glass to -y
            p.box((0, -0.018, 0.002), (0.327, 0, h - 0.002), "chrome", STEEL)
            quad(p, 0.012, 0.014, 0.315, h - 0.014, "chrome", (0.66, 0.68, 0.68, 0), -0.0186)
        with at(p, (-w, -d, 0)):
            pane(p)
        with at(p, (w, -d, 0), 48, scale=(-1, 1, 1)):
            pane(p)
        for z in (0.19, 0.37):
            p.box((0.0, -d + 0.012, z), (w - 0.015, 0, z + 0.006), "ice", (0.8, 0.84, 0.8, 0), skip="klr")
        for x, z, r, t, c, cap in ((0.05, 0.015, 0.02, 0.10, "#8a4a18", "#e0dcd0"), (0.17, 0.015, 0.025, 0.085, "#3f6a50", "#d8d4c8"), (0.24, 0.015, 0.018, 0.12, "#c8bca4", "#a82838"), (0.06, 0.196, 0.02, 0.07, "#8a4a18", "#e0dcd0"), (0.2, 0.196, 0.028, 0.055, "#2a4a7a", "#c8c8c4"), (0.09, 0.376, 0.022, 0.11, "#c89088", "#e0dcd0"), (0.19, 0.376, 0.016, 0.08, "#c8c4b8", "#4a8a80")):
            p.lathe([(r, 0), (r, t * 0.74), (r * 0.66, t * 0.8)], "plastic", 5, (x, -0.055, z), srgb(c, "plastic"))
            p.lathe([(r * 0.72, t * 0.78), (r * 0.72, t), (0.0005, t)], "plastic", 5, (x, -0.055, z), srgb(cap, "plastic"))
    # A strip of round bulbs over it, off
    with at(p, (0, 0, 1.2)):
        p.box((-0.3, -0.03, -0.035), (0.3, 0, 0.035), "chrome", STEEL, skip="k")
        for x in (-0.2, 0.0, 0.2):
            ball(p, (x, -0.066, 0), 0.038, "trim", (0.6, 0.58, 0.52, 0), 6, 4)
    # The night light, a shell in the socket beside the cabinet
    with at(p, (0.44, 0, 0.36)):
        p.box((-0.035, -0.006, -0.075), (0.035, 0, 0.04), "plastic", IVORY, skip="k")
        p.box((-0.016, -0.034, -0.03), (0.016, -0.006, 0.0), "plastic", (0.85, 0.83, 0.76, 0), skip="k")
        n = 9
        rim = [(0.052 * math.cos(q) * (1 if i % 2 == 0 else 0.93), -0.046 + 0.014 * abs(math.cos(q)), 0.004 + 0.064 * math.sin(q) * (1 if i % 2 == 0 else 0.94)) for i, q in enumerate(np.linspace(-0.25, math.pi + 0.25, n))]
        v = np.array([(0, -0.03, -0.012), *[(x * 0.55, y - 0.012, z * 0.55) for x, y, z in rim], *rim])
        e = np.array([glow("#ff9a48", 6), *[glow("#ffa050", 5.5 if i % 2 == 0 else 3.4) for i in range(n)], *[glow("#ffb070", 3.2 if i % 2 == 0 else 1.9) for i in range(n)]])
        f = [(0, 1 + i, 2 + i) for i in range(n - 1)] + [(1 + i, 1 + n + i, 2 + n + i, 2 + i) for i in range(n - 1)]
        p.add(v, f, "lit", e, smooth=True)
        p.add(v + (0, 0.001, 0), [q[::-1] for q in f], "lit", e, smooth=True)
        a.lamp("table", (0, -0.12, 0.04), 0.12, (1, 0.5, 0.18), 0.03, "bath")


def walls_and_corners(a: Asset) -> None:
    p = a.near
    # Towels on the left wall
    with on(p, "W", -6.0, 1.62, 1.18):
        p.tube([(-0.42, 0, 0), (-0.42, -0.06, 0), (0.42, -0.06, 0), (0.42, 0, 0)], 0.008, "chrome", 5, STEEL, caps=False)
        for x0, x1, long, back, c, band in ((-0.38, -0.01, 0.62, 0.5, "#3f6f74", "#d0c4a8"), (0.04, 0.36, 0.44, 0.36, "#c9b08a", "#8a4a50")):
            def towel(u: np.ndarray, v: np.ndarray, x0: float = x0, x1: float = x1, long: float = long, back: float = back) -> np.ndarray:
                s = v * (long + back)
                front = s < long
                z = np.where(front, s - long, long - s)
                return np.c_[x0 + (x1 - x0) * u + 0.006 * np.sin(v * 9), np.where(front, -0.077, -0.047) - 0.007 * np.sin(u * 12 + v * 3) * np.where(front, 1, 0) * np.clip(-z * 5, 0, 1) + 0.03 * 0, 0.013 * (np.abs(z) < 0.02) + z]
            cells(p, towel, 4, 9, "wool", lambda i, j, c=c, band=band: srgb(band, "wool") if j == 1 else dim(srgb(c, "wool"), 1.0 if i % 2 else 0.93))
    with at(p, (-5.80, 1.93, 0), 84):  # scales
        p.bevel_box((-0.14, -0.13, 0.008), (0.14, 0.13, 0.045), 0.012, "paint", srgb("#b8b2a0"))
        level(p, -0.115, -0.115, 0.115, 0.06, 0.0456, "rubber", (0.9, 0.9, 0.9, 0))
        p.poly([(0.055 * math.cos(q), 0.072 + 0.04 * math.sin(q), 0.0458) for q in np.linspace(0, math.pi, 7)], "paper", ink("#e0dcd0"))
        p.poly([(-0.002, 0.072, 0.0464), (0.002, 0.072, 0.0464), (0.002, 0.105, 0.0464), (-0.002, 0.105, 0.0464)], "paper", ink("#a82020"))
    # The step she needs for the basin, painted by her father, trodden bare
    with at(p, (-5.09, 2.12, 0), 91):
        t = srgb("#3f6a86")
        p.bevel_box((-0.17, -0.10, 0.175), (0.17, 0.10, 0.197), 0.007, "paint", t)
        for s in (-1, 1):
            p.box((s * 0.145 - 0.009, -0.085, 0), (s * 0.145 + 0.009, 0.085, 0.176), "paint", dim(t, 0.8), skip="bt")
        p.box((-0.136, 0.05, 0.05), (0.136, 0.065, 0.176), "paint", dim(t, 0.7), skip="bt")
        p.poly([(x, y, 0.1974) for x, y in star_points(0.055)], "paint", srgb("#d8b448"))
    a.solid_box(-5.19, 1.95, -4.98, 2.29, 0.2)
    # Hamper
    with on(p, "E", -4.5, 2.80):
        cane = srgb("#b08a58", "oak")
        w, d, h = 0.17, 0.29, 0.56
        for yaw, wide, off in ((0, w, d), (90, d / 2, w), (-90, d / 2, w)):
            with at(p, (0, -d / 2 if yaw else 0, 0), yaw):
                cells(p, lambda u, v, wide=wide, off=off, yaw=yaw: np.c_[(u * 2 - 1) * (wide if yaw else w), np.full(len(u), -off) - 0.006 * np.sin(v * math.pi), v * h], 3 if yaw else 4, 6, "oak", lambda i, j: dim(cane, 1.12 if (i + j) % 2 else 0.78), smooth=False)
        level(p, -w, -d, w, 0, h - 0.03, "cloth_plain", (0.12, 0.1, 0.08, 0))
        mound(p, -w + 0.01, -d + 0.005, 0.05, -0.02, h - 0.05, 0.10, srgb("#4a5a78", "cloth_plain"), 3)
        mound(p, -0.02, -d + 0.01, w - 0.01, -0.03, h - 0.05, 0.075, srgb("#c4b8a4", "cloth_plain"), 5)
        with at(p, (0, 0.0, h + 0.005), pitch=-15):
            p.bevel_box((-w - 0.012, -d - 0.012, 0), (w + 0.012, 0, 0.022), 0.008, "oak", cane)
        p.tube([(-0.06, -d + 0.05, h + 0.02), (-0.065, -d - 0.022, h + 0.028), (-0.075, -d - 0.045, h - 0.05), (-0.07, -d - 0.036, h - 0.24), (-0.055, -d - 0.04, h - 0.34)], [0.045, 0.03, 0.034, 0.036, 0.028], "plaid", 7, (0.75, 0.42, 0.36, 0), caps=False)
        p.tube([(-0.055, -d - 0.04, h - 0.33), (-0.054, -d - 0.04, h - 0.38)], 0.031, "plaid", 7, (0.5, 0.28, 0.25, 0))
        a.solid_box(-w, -d, w, 0, 0.6)
    # Her robe, on a hook that hangs over the door's edge
    with at(p, (-5.88, 3.272, 0), -86), at(p, (0.38, 0.0175, 1.70), 180):
        p.tube([(0, 0.036, 0.29), (0, 0.036, 0.322), (0, -0.004, 0.322), (0, -0.004, 0.03), (0, -0.03, 0.02), (0, -0.04, 0.045)], 0.004, "chrome", 4, STEEL, caps=False)
        with at(p, (0, -0.006, 0.0)):
            robe = srgb("#8a6a86", "cloth_plain")
            def fall(u: np.ndarray, v: np.ndarray) -> np.ndarray:
                half = 0.19 * np.interp(v, [0, 0.45, 0.56, 0.9, 1], [1.12, 0.96, 0.9, 0.95, 0.25])
                return np.c_[(u * 2 - 1) * half, -(0.045 + 0.09 * np.sin(u * math.pi)) * np.interp(v, [0, 0.9, 1], [1, 0.9, 0.4]) - 0.016 * np.sin(u * 17 + 2) * (1 - v), -1.12 * (1 - v)]
            cells(p, fall, 8, 5, "cloth_plain", lambda i, j: dim(robe, 0.6 if i == 4 else 1.0 if i % 2 else 0.88))
            for s in (-1, 1):
                p.tube([(s * 0.14, -0.055, -0.10), (s * 0.215, -0.065, -0.34), (s * 0.205, -0.085, -0.6)], [0.05, 0.056, 0.05], "cloth_plain", 5, dim(robe, 0.92), caps=False)
            p.tube([(-0.05, -0.05, -0.02), (-0.045, -0.115, -0.1), (0.02, -0.15, -0.34), (0.055, -0.11, -0.1), (0.05, -0.05, -0.02)], 0.02, "wool", 4, dim(robe, 1.25), caps=False)
            p.tube([(-0.19, -0.06, -0.52), (-0.09, -0.135, -0.53), (0.04, -0.155, -0.54), (0.1, -0.135, -0.53), (0.19, -0.06, -0.52)], 0.014, "cloth_plain", 4, dim(robe, 0.75), caps=False)
            p.tube([(0.03, -0.165, -0.54), (0.04, -0.17, -0.7), (0.035, -0.165, -0.88)], [0.014, 0.011, 0.012], "cloth_plain", 4, dim(robe, 0.75))
    with at(p, (-5.25, 1.9, CEIL), pitch=180):
        p.lathe([(0.13, 0), (0.13, 0.03), (0.0005, 0.085)], "trim", 12, tint=(0.56, 0.54, 0.48, 0))


def curtain_and_blind(a: Asset) -> None:
    p = a.near
    p.tube([(-6.0, 0.985, 1.98), (-4.5, 0.985, 1.98)], 0.0125, "chrome", 6, STEEL, caps=False)
    x0, x1, k = -5.975, -5.42, 7
    aqua, pale = srgb("#8fb4aa", "curtain"), (0.52, 0.52, 0.48, 0)
    f = lambda u, v: np.c_[x0 + (x1 - x0) * u ** (0.9 + 0.1 * v) + 0.03 * (1 - v) * u, 0.985 + (0.042 - 0.014 * v) * np.sin(u * k * 6.283 + 0.7 * np.sin(v * 3 + u * 4)), 0.17 + 1.77 * v + 0.006 * np.sin(u * 13) * (1 - v)]
    cells(p, lambda u, v: f(1 - u, v), k * 4, 3, "curtain", lambda i, j: dim(aqua if (i // 4) % 2 else pale, (0.80, 1.0, 1.05, 0.93)[i % 4]))
    for i in range(k):
        x = x0 + (x1 - x0) * (i + 0.25) / k
        p.tube([(x, 0.985 + 0.018 * math.cos(q), 1.968 + 0.03 * math.sin(q)) for q in (-0.9, 1.2, 3.3)], 0.0028, "plastic", 3, (0.8, 0.8, 0.77, 0), caps=False)
    with on(p, "S", -5.25, 0.18):
        roller(p, True, -0.54, 0.54, 1.42, 2.08, -0.075, (0.42, 0.40, 0.33, 0), 0.012)
    a.lamp("window", (-5.25, -0.35, 1.7), 0.03, (1, 0.5, 0.18), 0.3)


def bath(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    tub(a)
    in_the_water(p)
    fittings_of_tub(p)
    ready(p)
    walls_and_corners(a)
    curtain_and_blind(a)
    # Basin in its cupboard, on the right
    y0, y1, d, h = 1.72, 2.52, 0.47, 0.8
    with on(p, "E", -4.5, (y0 + y1) / 2):
        w = y1 - y0
        body: Tint = (0.5, 0.47, 0.40, 0)
        p.box((-w / 2, -d + 0.05, 0), (w / 2, 0, 0.09), "trim", dim(body, 0.4), skip="kbt")
        p.box((-w / 2, -d + 0.02, 0.09), (w / 2, 0, h - 0.03), "trim", body, skip="kbt")
        for s in (-1, 1):
            p.box((s * w / 4 - w / 4 + 0.015, -d, 0.12), (s * w / 4 + w / 4 - 0.015, -d + 0.018, h - 0.06), "trim", dim(body, 1.06), skip="k")
            ball(p, (s * 0.05, -d - 0.014, h - 0.14), 0.014, "chrome", BRASS, 6, 3)
        p.box((-w / 2 - 0.01, -d - 0.02, h - 0.03), (w / 2 + 0.01, 0, h), "linoleum", (0.62, 0.6, 0.54, 0), skip="kbt")
        bowl(p, -w / 2 - 0.01, -d - 0.02, w / 2 + 0.01, 0, h, [(0, -0.25, 0.235, 0.18, h, 2.2), (0, -0.25, 0.222, 0.168, h + 0.012, 2.2), (0, -0.25, 0.205, 0.152, h + 0.002, 2.2), (0, -0.25, 0.15, 0.105, h - 0.09, 2.2), (0, -0.25, 0.03, 0.03, h - 0.125, 2)],
             [("linoleum", (0.62, 0.6, 0.54, 0)), *[("trim", WHITE)] * 4], 19)
        with at(p, (0, 0, h)):
            basin_things(a)
        with at(p, (w / 2 + 0.002, -0.33, 0.60), 90):  # the roll in use, on the cupboard's side
            p.tube([(-0.065, 0, 0), (-0.065, -0.055, 0), (0.065, -0.055, 0), (0.065, 0, 0)], 0.005, "chrome", 4, STEEL, caps=False)
            p.tube([(-0.052, -0.06, 0), (0.052, -0.06, 0)], 0.042, "paper", 9, (0.95, 0.93, 0.88, 0))
            quad(p, -0.052, -0.13, 0.052, -0.005, "paper", (0.98, 0.95, 0.9, 0), -0.102)
    a.solid_box(-4.99, y0, -4.5, y1, 0.85)
    toilet(p)
    a.solid_box(-5.16, 1.13, -4.5, 1.57, 0.75)
    woven(p, first)


def toilet(p: Mesh) -> None:
    """Its tank at the wall on y 0; a cover of long pile, and the spare roll in its hat."""
    pile = srgb("#4f7a78", "wool")
    with on(p, "E", -4.5, 1.35):
        p.bevel_box((-0.225, -0.185, 0.37), (0.225, -0.012, 0.70), 0.02, "trim", WHITE)
        p.bevel_box((-0.235, -0.198, 0.70), (0.235, -0.006, 0.732), 0.012, "trim", dim(WHITE, 1.03))
        p.box((-0.11, -0.3, 0.25), (0.11, -0.03, 0.372), "trim", WHITE, skip="t")
        p.tube([(-0.17, -0.186, 0.645), (-0.17, -0.205, 0.645), (-0.115, -0.212, 0.635)], [0.012, 0.008, 0.007], "chrome", 6, STEEL)
        n = 14
        t = np.arange(n + 1) / n * 2 * math.pi
        def loft(prof: Sequence[tuple[float, float, float, float]], mat: str, tint: Tint, rough: float = 0) -> None:
            v = np.vstack([np.c_[rx * np.cos(t) * (1 + rough * np.sin(t * 7 + j)), cy + ry * np.sin(t) * (1 + rough * np.sin(t * 7 + j)), np.full(n + 1, z) + rough * 0.05 * np.sin(t * 6 + j)] for j, (rx, ry, z, cy) in enumerate(prof)])
            p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(len(prof) - 1) for i in range(n)], mat, tint, smooth=True)
        loft([(0.13, 0.23, 0.0, -0.29), (0.10, 0.19, 0.10, -0.29), (0.125, 0.195, 0.22, -0.35), (0.18, 0.232, 0.345, -0.41), (0.185, 0.237, 0.385, -0.412)], "trim", WHITE)
        loft([(0.19, 0.24, 0.385, -0.41), (0.192, 0.242, 0.405, -0.41), (0.182, 0.232, 0.408, -0.41)], "trim", dim(WHITE, 1.05))
        loft([(0.178, 0.226, 0.405, -0.41), (0.192, 0.238, 0.42, -0.41), (0.165, 0.21, 0.447, -0.41), (0.09, 0.12, 0.455, -0.41), (0.001, 0.001, 0.457, -0.41)], "wool", pile, 0.035)
        with at(p, (0.06, -0.10, 0.732)):  # crocheted by somebody's mother
            pink, cream = srgb("#b87a80", "wool"), srgb("#d8ccb0", "wool")
            for prof, c in (([(0.098, 0.004), (0.10, 0.012), (0.062, 0.02)], pink), ([(0.062, 0.02), (0.0625, 0.045)], cream), ([(0.0625, 0.045), (0.063, 0.095), (0.045, 0.118)], pink), ([(0.045, 0.118), (0.012, 0.128), (0.0005, 0.129)], dim(pink, 0.85))):
                p.lathe(prof, "wool", 9, tint=c)
            ball(p, (0.0, -0.068, 0.034), 0.014, "wool", cream, 6, 3)
        with at(p, (0.275, -0.12, 0)):  # the plunger, where it is hoped nobody looks
            p.lathe([(0.055, 0), (0.06, 0.02), (0.05, 0.055), (0.02, 0.08), (0.015, 0.1)], "rubber", 9, tint=srgb("#6a2018", "rubber"))
            p.tube([(0, 0, 0.09), (-0.012, 0.045, 0.52)], 0.009, "oak", 6, (0.5, 0.42, 0.32, 0))
