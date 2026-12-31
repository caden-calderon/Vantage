"""The grandmother's bath: a tub on claw feet, a basin on a column, towels nobody was ever allowed to use, and one that is. World axes of the plan, floor at 0. Its shapes come from gkitchen.py's helpers."""

from __future__ import annotations

import math

import numpy as np
from gcloth import hung_up
from gkitchen import (
    CHROME,
    GILT,
    WHITE,
    age,
    bend,
    cross,
    flatwise,
    hanging,
    loops,
    mark,
    oblong,
    over_rail,
    rod,
    soft,
    turned,
    upright,
    woven,
)
from gplan import X0, Y1
from kit import Asset, Mesh, Tint, srgb
from prints import framed
from things import at, dim, disc, quad
from walls import on

RIGHT, BASIN = -3.05, 5.35
PORCELAIN: Tint = (0.565, 0.555, 0.515, 0)
"""On `enamel`: basin, closet, tank."""
ROSE, LINEN = srgb("#b07a78", "wool"), srgb("#d2cab4", "cloth_plain")


def tub(a: Asset) -> None:
    """Older than the house: iron on four claws, a rim one can hold on to. Its taps come out of the wall at the right."""
    p = a.near
    x0, x1, y0, y1 = -4.485, -3.095, 6.375, 7.085
    first = mark(p)
    o = lambda g, z: flatwise(oblong(x0 + g, y0 + g, x1 - g, y1 - g, [max(r - g, 0.03) for r in (0.15, 0.15, 0.34, 0.34)], (4, 4, 8, 8)), z)
    loops(p, [o(0.19, 0.125), o(0.15, 0.13), o(0.116, 0.145), o(0.088, 0.172), o(0.066, 0.212), o(0.036, 0.33), o(0.026, 0.52), o(0.012, 0.553), o(-0.006, 0.562), o(-0.012, 0.576), o(-0.004, 0.59), o(0.014, 0.594)], "enamel", dim(WHITE, 0.98))
    loops(p, [o(0.014, 0.594), o(0.032, 0.587), o(0.042, 0.565), o(0.052, 0.42), o(0.074, 0.27), o(0.09, 0.224), o(0.116, 0.19), o(0.152, 0.173), o(0.2, 0.168)], "enamel", dim(WHITE, 1.04), cap=True)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    age(p, first, lambda x, y, z: 1 - np.outer(0.09 * np.exp(-((x - x1 + 0.22) ** 2 + (y - cy) ** 2) / 0.012) * (z < 0.5) + 0.12 * np.clip(0.2 - z, 0, 0.1) / 0.1 * (z < 0.165), (0.5, 0.9, 2.0)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            with at(p, (cx + sx * 0.46, cy + sy * 0.22, 0), math.degrees(math.atan2(sy, sx * 0.55))):  # a knee, an ankle, a ball in a claw
                rod(p, [(-0.05, 0, 0.19), (0.03, 0, 0.185), (0.052, 0, 0.13), (0.03, 0, 0.07), (0.036, 0, 0.035)], [0.012, 0.04, 0.032, 0.017, 0.02], "metal", 10, srgb("#a8a294", "metal"), caps=False)
                turned(p, [(0.0005, 0.0), (0.02, 0.004), (0.028, 0.024), (0.02, 0.045), (0.0005, 0.05)], "metal", 8, (0.04, 0, 0), srgb("#a8a294", "metal"))
    with at(p, (x1 - 0.27, cy, 0.1685)):  # the drain, its plug beside it on a chain
        turned(p, [(0.034, 0), (0.03, 0.003), (0.0005, 0.0005)], "chrome", 10, tint=dim(CHROME, 0.8))
        turned(p, [(0.021, 0), (0.024, 0.012), (0.018, 0.015), (0.0005, 0.016)], "rubber", 9, (-0.07, 0.05, 0.001))
    rod(p, bend([(x1 - 0.34, cy + 0.05, 0.186), (x1 - 0.22, cy + 0.075, 0.18), (x1 - 0.118, cy + 0.066, 0.25), (x1 - 0.05, cy + 0.06, 0.47)], 2), 0.0016, "chrome", 3, CHROME, caps=False)
    with on(p, "E", x1 - 0.048, cy, 0.47), at(p, pitch=86):
        turned(p, [(0.034, 0), (0.03, 0.005), (0.0005, 0.006)], "chrome", 11, tint=CHROME)
    a.solid_box(x0 - 0.03, y0 - 0.02, RIGHT, Y1, 0.6)
    # Two taps on one pipe, a spout between them that reaches over the rim
    with on(p, "E", RIGHT, cy, 0.715):
        for s in (-1, 1):
            with at(p, (s * 0.085, 0, 0), pitch=90):
                turned(p, [(0.031, 0), (0.027, 0.007), (0.015, 0.012), (0.014, 0.05)], "chrome", 10, tint=CHROME)
            with at(p, (s * 0.085, -0.052, 0.014), 20 * s + 10):
                cross(p, "#a02420" if s < 0 else "#24407a", 1.05)
        rod(p, [(-0.105, -0.052, 0), (0.105, -0.052, 0)], [0.0165, 0.0165], "chrome", 9, CHROME)
        rod(p, bend([(0, -0.05, 0.0), (0, -0.1, 0.004), (0, -0.145, -0.012), (0, -0.152, -0.05)], 2), [0.017, 0.0165, 0.016, 0.0155, 0.015, 0.0145, 0.0145], "chrome", 9, CHROME, caps=False)
        turned(p, [(0.0005, 0.004), (0.0125, 0.003), (0.017, 0), (0.017, 0.012), (0.0145, 0.014)], "chrome", 9, (0, -0.152, -0.06), CHROME)
    grab(p, cx + 0.1, cy)
    tray(p, cx - 0.12, y0, y1)


def grab(p: Mesh, x: float, y: float) -> None:
    """The newest thing in the room: her son screwed it on last spring."""
    with on(p, "N", x, Y1, 0.95):
        rod(p, [(-0.24, 0, 0), (-0.24, -0.035, 0), (-0.215, -0.052, 0), (0.215, -0.052, 0), (0.24, -0.035, 0), (0.24, 0, 0)], 0.0135, "chrome", 8, CHROME, caps=False)
        for s in (-1, 1):
            with at(p, (s * 0.24, 0, 0), pitch=90):
                turned(p, [(0.036, 0), (0.033, 0.005), (0.0135, 0.007)], "chrome", 11, tint=CHROME)


def tray(p: Mesh, x: float, y0: float, y1: float) -> None:
    """A rack of wire across the tub: a sponge, soap worn to a pebble, a long brush for a back nobody else washes."""
    z = 0.597
    for s in (-1, 1):
        rod(p, [(x + s * 0.075, y0 - 0.022, z - 0.022), (x + s * 0.075, y0 - 0.012, z + 0.002), (x + s * 0.075, y0 + 0.05, z + 0.003), (x + s * 0.075, y0 + 0.08, z - 0.03), (x + s * 0.075, y1 - 0.08, z - 0.03), (x + s * 0.075, y1 - 0.05, z + 0.003), (x + s * 0.075, y1 + 0.005, z + 0.002)], 0.0034, "chrome", 5, CHROME)
    for i in range(11):
        y = y0 + 0.1 + (y1 - y0 - 0.2) * i / 10
        rod(p, [(x - 0.075, y, z - 0.03), (x + 0.075, y, z - 0.03)], 0.002, "chrome", 3, CHROME, caps=False)
    with at(p, (x + 0.005, y0 + 0.215, z - 0.03), 25, scale=(1.15, 0.9, 1)):
        rng = np.random.default_rng(3)
        n, t = 9, np.arange(9) / 9 * 2 * math.pi
        rings = [np.c_[r * k * np.cos(t), r * k * np.sin(t), np.full(n, h) + rng.normal(0, 0.003, n)] for r, h in ((0.036, 0.002), (0.055, 0.022), (0.05, 0.048), (0.026, 0.064)) for k in [1 + rng.normal(0, 0.07, n)]]
        loops(p, rings, "wool", srgb("#b8944e", "wool"), cap=True)
    with at(p, (x + 0.01, y1 - 0.25, z - 0.028), 65):
        turned(p, [(0.03, 0), (0.036, 0.007), (0.028, 0.016), (0.0005, 0.019)], "trim", 11, tint=srgb("#d6c0b4", "trim"))
    rod(p, [(x - 0.045, y0 + 0.12, z - 0.02), (x - 0.055, y0 + 0.36, z - 0.017), (x - 0.048, y0 + 0.44, z - 0.018), (x - 0.045, y0 + 0.55, z - 0.018)], [0.006, 0.0065, 0.017, 0.012], "oak", 7, (0.5, 0.44, 0.38, 0))


def basin(a: Asset) -> None:
    """China, on a column; a tap for hot, a tap for cold. The cold one does not quite shut."""
    p = a.near
    with on(p, "E", RIGHT, BASIN):
        w, d, z = 0.285, 0.465, 0.825
        cy, n = -0.275, 40
        q = np.arange(n) / n * 2 * math.pi + math.pi / n
        for s in (1, -1):  # its two sharp corners, at the wall, get a point each
            corner = math.atan2(-0.006 - cy, s * w)
            q[np.argmin(np.abs(q - corner))] = corner

        def o(g: float, h: float) -> np.ndarray:
            """The outline drawn in by g, in points that lie evenly round the bowl, so that both run into each other without corners."""
            e = oblong(-w + g, -d + g, w - g, -0.006, (max(0.13 - g, 0.03), 0.004, 0.004, max(0.13 - g, 0.03)), 6)
            e = np.vstack([e, e[:1]]) - (0, cy)
            a, b = e[:-1], np.diff(e, axis=0)
            way = np.c_[np.cos(q), np.sin(q)]
            r = []
            for c, s_ in way:  # how far out along each way one meets the outline
                den = b[:, 0] * s_ - b[:, 1] * c
                den = np.where(np.abs(den) < 1e-12, 1e-12, den)
                t = (a[:, 1] * c - a[:, 0] * s_) / den
                far = (a[:, 0] + t * b[:, 0]) * c + (a[:, 1] + t * b[:, 1]) * s_
                r.append(far[(t > -1e-6) & (t < 1 + 1e-6) & (far > 0)].max())
            return np.c_[way * np.array(r)[:, None] + (0, cy), np.full(n, h)]

        def oval(k: float, h: float, shift: float = 0.0) -> np.ndarray:
            """The bowl's outline, each corner straight inward from the rim's."""
            r = ((np.abs(np.cos(q)) / 0.208) ** 2.5 + (np.abs(np.sin(q)) / 0.142) ** 2.5) ** (-1 / 2.5)
            return np.c_[r * k * np.cos(q), cy + shift + r * k * np.sin(q), np.full(n, h)]
        first = mark(p)
        loops(p, [o(0.17, z - 0.17), o(0.10, z - 0.135), o(0.03, z - 0.07), o(0.004, z - 0.045), o(-0.002, z - 0.022), o(0.002, z - 0.006), o(0.012, z - 0.0005)], "enamel", PORCELAIN)
        loops(p, [o(0.012, z - 0.0005), o(0.03, z), oval(1.09, z), oval(1.03, z - 0.0025), oval(0.985, z - 0.012), oval(0.95, z - 0.03), oval(0.82, z - 0.085), oval(0.55, z - 0.122), oval(0.17, z - 0.135)], "enamel", PORCELAIN, cap=True)
        age(p, first, lambda x, y, h: 1 - np.outer(0.16 * np.exp(-((x - 0.05) ** 2 / 0.0012 + (y - cy - 0.06) ** 2 / 0.006)) * (h < z - 0.05), (0.5, 0.9, 1.8)))
        turned(p, [(0.026, 0), (0.022, 0.003), (0.0005, 0.0005)], "chrome", 9, (0, cy, z - 0.1345), dim(CHROME, 0.8))
        with at(p, (0, -0.19, 0), scale=(1, 0.86, 1)):
            turned(p, [(0.135, 0), (0.135, 0.028), (0.118, 0.045), (0.09, 0.075), (0.078, 0.16), (0.074, 0.38), (0.084, 0.58), (0.115, 0.665), (0.13, 0.70)], "enamel", 20, tint=PORCELAIN)
        for s in (-1, 1):
            with at(p, (s * 0.165, -0.075, z), -14 * s):
                turned(p, [(0.026, 0), (0.022, 0.006), (0.015, 0.014), (0.0145, 0.05), (0.018, 0.054)], "chrome", 10, tint=CHROME)
                rod(p, [(0, 0, 0.032), (0, -0.045, 0.036), (0, -0.082, 0.028), (0, -0.09, 0.012)], [0.012, 0.0115, 0.0105, 0.01], "chrome", 8, CHROME)
                with at(p, (0, 0, 0.044), 25 * s + (14 if s > 0 else 0)):
                    cross(p, "#a02420" if s < 0 else "#24407a", 0.95)
        with at(p, (0.142, -0.162, z + 0.0005)):  # a drop that hangs there
            turned(p, [(0.0005, 0.0), (0.0028, 0.004), (0.0004, 0.0105)], "ice", 6, tint=(0.9, 0.9, 0.9, 0))
        with at(p, (0.0, -0.062, z + 0.0005), 5, scale=(1.3, 0.85, 1)):  # her soap
            turned(p, [(0.032, 0), (0.046, 0.013), (0.043, 0.014), (0.03, 0.005), (0.0005, 0.005)], "glaze", 12, tint=srgb("#86a894", "glaze"))
            turned(p, [(0.024, 0.005), (0.027, 0.013), (0.02, 0.02), (0.0005, 0.0225)], "trim", 10, tint=srgb("#cfa9a4", "trim"))
        a.solid_box(-w, -d, w, 0, 0.9)
        shelf(p)
        cabinet(p)


def shelf(p: Mesh) -> None:
    """Glass on two brackets, green at its edge: her brush in a tumbler, talcum, lavender water, and her night cream, open."""
    z = 1.105
    p.box((-0.25, -0.125, z - 0.007), (0.25, -0.004, z), "glaze", srgb("#9fb8a8", "glaze"), skip="k")
    for s in (-1, 1):
        rod(p, [(s * 0.215, 0, z - 0.03), (s * 0.215, -0.05, z - 0.022), (s * 0.215, -0.115, z - 0.0105)], [0.007, 0.0045, 0.0045], "chrome", 6, CHROME)
    rod(p, [(-0.25, -0.128, z + 0.016), (0.25, -0.128, z + 0.016)], 0.0028, "chrome", 5, CHROME)
    with at(p, (0, 0, z + 0.0005)):
        with at(p, (-0.185, -0.066, 0), 20):  # the glass, its brush
            turned(p, [(0.026, 0), (0.033, 0.095), (0.0305, 0.095), (0.025, 0.012), (0.0005, 0.011)], "glaze", 12, tint=srgb("#a3b8ac", "glaze"))
            with at(p, (0.008, 0, 0.013), roll=-13):
                rod(p, [(0, 0, 0), (0, 0, 0.11), (0, 0, 0.185)], [0.0042, 0.0032, 0.0045], "plastic", 6, srgb("#b85a58", "plastic"))
                p.box((0.003, -0.0045, 0.158), (0.0135, 0.0045, 0.184), "trim", (0.62, 0.61, 0.56, 0), skip="l")
        with at(p, (-0.07, -0.072, 0)):  # cream: a jar of milk glass, a hollow where two fingers have been, the lid beside it
            turned(p, [(0.031, 0), (0.036, 0.004), (0.036, 0.03), (0.031, 0.034), (0.031, 0.042), (0.028, 0.042), (0.027, 0.032)], "enamel", 14, tint=(0.60, 0.60, 0.57, 0))
            t = np.arange(12) / 12 * 2 * math.pi
            v = np.vstack([np.c_[0.0275 * np.cos(t), 0.0275 * np.sin(t), 0.033 + 0.0015 * np.sin(2 * t)], np.c_[0.013 * np.cos(t) + 0.004, 0.009 * np.sin(t) - 0.003, 0.034 + 0.004 * np.sin(t + 2)], [(0.005, -0.004, 0.022)]])
            p.add(v, [*((i, (i + 1) % 12, 12 + (i + 1) % 12, 12 + i) for i in range(12)), *((12 + i, 12 + (i + 1) % 12, 24) for i in range(12))], "trim", (0.60, 0.575, 0.52, 0), smooth=True)
        with at(p, (0.012, -0.082, 0.0005)):
            turned(p, [(0.033, 0.0), (0.034, 0.003), (0.034, 0.011), (0.03, 0.014), (0.0005, 0.0145)], "plastic", 14, tint=srgb("#b07a80", "plastic"))
        with at(p, (0.095, -0.06, 0), 14, scale=(1.25, 0.8, 1)):  # talcum
            turned(p, [(0.029, 0), (0.03, 0.003), (0.03, 0.125), (0.026, 0.132), (0.013, 0.136), (0.013, 0.15), (0.0005, 0.151)], "paint", 12, tint=srgb("#7f8f78"))
            turned(p, [(0.0312, 0.04), (0.0312, 0.09)], "paint", 12, tint=srgb("#b0a688"))
        with at(p, (0.185, -0.062, 0)):  # lavender water
            soft(p, (-0.024, -0.016, 0), (0.024, 0.016, 0.085), 0.008, "glaze", srgb("#77708e", "glaze"), 2)
            turned(p, [(0.009, 0.082), (0.009, 0.098), (0.013, 0.1), (0.012, 0.116), (0.0005, 0.12)], "chrome", 8, tint=GILT)
            quad(p, -0.017, 0.022, 0.017, 0.06, "paper", (0.95, 0.9, 0.76, 0), -0.0165)


def cabinet(p: Mesh) -> None:
    """Behind the mirror are the medicines. The mirror shows the room, and nobody in it."""
    w, z0, z1, d = 0.205, 1.325, 1.79, 0.105
    p.box((-w + 0.006, -d, z0 + 0.006), (w - 0.006, 0, z1 - 0.006), "enamel", dim(WHITE, 0.95), skip="kf")
    out = lambda g, y: upright(oblong(-w + g, z0 + g, w - g, z1 - g, max(0.022 - g, 0.004), 3), y)
    loops(p, [out(0.004, -d), out(0, -d - 0.004), out(0, -d - 0.012), out(0.004, -d - 0.0165), out(0.012, -d - 0.0165), out(0.016, -d - 0.013)], "chrome", CHROME)
    loops(p, [out(0.016, -d - 0.013), out(0.030, -d - 0.0155)], "chrome", (0.60, 0.605, 0.60, 0), smooth=False)  # cut on the slant all round
    p.poly(out(0.030, -d - 0.0155), "chrome", (0.655, 0.66, 0.65, 0))
    with at(p, (-w + 0.008, -d - 0.016, (z0 + z1) / 2), pitch=90):
        turned(p, [(0.006, 0), (0.0095, 0.009), (0.0005, 0.013)], "chrome", 8, tint=CHROME)


def night_light(a: Asset) -> None:
    """In the socket by the mirror: a seven-watt bulb under a bell of pressed milk glass. It is always on."""
    p = a.near
    with on(p, "E", RIGHT, 5.72, 1.38):
        soft_plate = upright(oblong(-0.034, -0.057, 0.034, 0.057, 0.006, 1), -0.005)
        loops(p, [upright(oblong(-0.036, -0.059, 0.036, 0.059, 0.007, 1), 0), soft_plate], "plastic", srgb("#d6cba8", "plastic"), cap=True)
        p.box((-0.015, -0.03, -0.04), (0.015, -0.005, -0.012), "plastic", srgb("#d6cba8", "plastic"), skip="k")
        n, prof = 14, ((0.030, -0.018, 0.62), (0.0325, -0.006, 0.8), (0.029, 0.014, 1.0), (0.020, 0.032, 0.72), (0.009, 0.041, 0.42))
        t = np.arange(n + 1) / n * 2 * math.pi
        flute = 1 + 0.05 * np.where(np.arange(n + 1) % 2, 1, -1)
        v = np.vstack([np.c_[r * flute * np.cos(t), r * flute * np.sin(t) - 0.04, np.full(n + 1, z)] for r, z, _ in prof])
        k = np.repeat([q for *_, q in prof], n + 1) * np.tile(np.where(np.arange(n + 1) % 2, 1.0, 0.82), len(prof))
        e = np.c_[np.ones(len(k)), 0.42 + 0.2 * k, 0.13 + 0.2 * k, 2.3 * k / 8]
        p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(len(prof) - 1) for i in range(n)], "lit", e, smooth=True)
        disc(p, (0, -0.04, 0.041), 0.009, "chrome", GILT, 8)
        a.lamp("table", (0, -0.115, 0.0), 0.05, (1, 0.47, 0.14), 0.04, "bath")


def closet(a: Asset) -> None:
    """The tank on the wall, the bowl below, a seat of varnished wood. On the tank stands the spare roll in its crinoline."""
    p = a.near
    with on(p, "W", X0, 6.0):
        k = PORCELAIN
        o = lambda g, z, hw=0.225: flatwise(oblong(-hw + g, -0.205 + g, hw - g, -0.012, (0.035, 0.008, 0.008, 0.035), (4, 1, 1, 4)), z)
        loops(p, [o(0.05, 0.395), o(0.018, 0.40), o(0.012, 0.43), o(0, 0.735)], "enamel", k)
        loops(p, [o(-0.004, 0.735), o(-0.012, 0.738), o(-0.012, 0.756), o(-0.004, 0.768), o(0.02, 0.771)], "enamel", dim(k, 1.03), cap=True, first=True)
        with at(p, (-0.155, -0.205, 0.685), pitch=90):
            turned(p, [(0.014, 0), (0.011, 0.012)], "chrome", 8, tint=CHROME)
        rod(p, [(-0.155, -0.219, 0.685), (-0.125, -0.226, 0.681), (-0.085, -0.224, 0.672)], [0.007, 0.006, 0.0085], "chrome", 6, CHROME)
        n = 24
        t = np.arange(n) / n * 2 * math.pi
        ring = lambda rx, ry, z, cy, e=2.0: np.c_[np.sign(np.cos(t)) * rx * np.abs(np.cos(t)) ** (2 / e), cy + np.sign(np.sin(t)) * ry * np.abs(np.sin(t)) ** (2 / e), np.full(n, z)]
        loops(p, [ring(0.125, 0.235, 0.0, -0.31, 2.6), ring(0.12, 0.225, 0.03, -0.31, 2.6), ring(0.098, 0.185, 0.07, -0.30), ring(0.10, 0.18, 0.17, -0.31), ring(0.14, 0.20, 0.27, -0.37), ring(0.18, 0.235, 0.35, -0.425), ring(0.186, 0.24, 0.375, -0.43), ring(0.176, 0.23, 0.385, -0.43)], "enamel", k, cap=True)
        p.box((-0.12, -0.30, 0.22), (0.12, -0.03, 0.392), "enamel", dim(k, 0.96), skip="kb")
        seat: Tint = (0.86, 0.78, 0.70, 0)
        loops(p, [ring(0.18, 0.232, 0.388, -0.435), ring(0.192, 0.244, 0.393, -0.435), ring(0.192, 0.244, 0.405, -0.435), ring(0.186, 0.238, 0.4095, -0.435)], "walnut", dim(seat, 0.8))
        loops(p, [ring(0.184, 0.236, 0.411, -0.435), ring(0.192, 0.244, 0.415, -0.435), ring(0.19, 0.242, 0.425, -0.435), ring(0.17, 0.222, 0.4305, -0.435)], "walnut", seat, cap=True)
        for s in (-1, 1):
            rod(p, [(s * 0.075, -0.212, 0.40), (s * 0.075, -0.212, 0.432)], 0.012, "chrome", 7, CHROME)
        a.solid_box(-0.235, -0.69, 0.235, 0, 0.8)
        with at(p, (0.075, -0.108, 0.7715)):
            crinoline(p)
        with at(p, (-0.105, -0.108, 0.7715), 12):  # a bowl of dried petals
            turned(p, [(0.026, 0), (0.05, 0.022), (0.056, 0.036), (0.052, 0.036), (0.045, 0.026)], "glaze", 13, tint=srgb("#7f9c9c", "glaze"))
            rng = np.random.default_rng(8)
            t9 = np.arange(9) / 9 * 2 * math.pi
            loops(p, [np.c_[0.046 * np.cos(t9), 0.046 * np.sin(t9), np.full(9, 0.027)], np.c_[0.026 * np.cos(t9), 0.026 * np.sin(t9), 0.036 + rng.uniform(-0.004, 0.004, 9)]], "wool", [srgb("#7c4a48", "wool"), srgb("#a8807a", "wool")], cap=True)
    with on(p, "W", X0, 5.605, 0.66):  # the roll in use
        rod(p, [(-0.068, 0, 0.02), (-0.068, -0.05, 0.004), (-0.068, -0.062, 0), (0.068, -0.062, 0), (0.068, -0.05, 0.004), (0.068, 0, 0.02)], 0.005, "chrome", 5, CHROME, caps=False)
        with at(p, (-0.054, -0.062, 0), roll=90):
            turned(p, [(0.02, 0), (0.047, 0.0), (0.047, 0.108), (0.02, 0.108)], "paper", 13, tint=(1.0, 0.98, 0.93, 0))
        quad(p, -0.054, -0.125, 0.054, 0.0, "paper", (1.0, 0.98, 0.93, 0), -0.1093)
    with on(p, "W", X0, 6.0, 1.62, -0.6):
        framed(p, "prints", "botanical", 0.27, None, "oak", (0.5, 0.44, 0.36, 0), 0.02, 0.03)


def crinoline(p: Mesh) -> None:
    """Crocheted: a skirt in tiers over the roll, a rose on top."""
    pink, cream = srgb("#b58a86", "wool"), srgb("#d8ccb0", "wool")
    n = 16
    t = np.arange(n) / n * 2 * math.pi
    wave = lambda r, z, m: np.c_[r * (1 + m * np.where(np.arange(n) % 2, 1, -1)) * np.cos(t), r * (1 + m * np.where(np.arange(n) % 2, 1, -1)) * np.sin(t), np.full(n, z)]
    for r0, z0, r1, z1, dye in ((0.084, 0.0, 0.064, 0.042, pink), (0.076, 0.036, 0.062, 0.078, cream), (0.071, 0.072, 0.058, 0.108, pink)):
        loops(p, [wave(r0, z0, 0.055), wave((r0 + r1) / 2 - 0.002, (z0 + z1) / 2, 0.02), wave(r1, z1, 0.0)], "wool", [dim(dye, 1.05), dye, dim(dye, 0.75)])
    loops(p, [wave(0.058, 0.108, 0), wave(0.04, 0.119, 0), wave(0.014, 0.123, 0)], "wool", cream, cap=True)
    for i, (r, z) in enumerate(((0.024, 0.122), (0.016, 0.13), (0.008, 0.136))):
        turned(p, [(r * 0.6, z - 0.004), (r, z + 0.004), (r * 0.7, z + 0.009), (0.0005, z + 0.006)], "wool", 7, (0.002 * i, 0.001, 0), srgb(("#8f4a4c", "#a45c5c", "#8a4446")[i], "wool"))


def linen(a: Asset) -> None:
    """On the rail between basin and tub two towels with lace and roses on them, ironed at Easter 1961. On the ring by the door the one she dries her hands on."""
    p = a.near
    with on(p, "E", RIGHT, 6.03, 1.165):
        rod(p, [(-0.255, 0, 0), (-0.255, -0.06, 0), (0.255, -0.06, 0), (0.255, 0, 0)], 0.0075, "chrome", 7, CHROME, caps=False)
        for s in (-1, 1):
            with at(p, (s * 0.255, 0, 0), pitch=90):
                turned(p, [(0.02, 0), (0.017, 0.006), (0.0075, 0.009)], "chrome", 9, tint=CHROME)
        for i, (x, dye) in enumerate(((-0.118, LINEN), (0.118, srgb("#c4cbb8", "cloth_plain")))):
            with at(p, (x, -0.06, 0)):
                q = over_rail(p, 0.205, 0.39, 0.3, 0.0075, "cloth_plain", lambda i, j, dye=dye: dye, 4, 9, i, 0.0, 0.003, 1.0, wall=0.055)
                front, hem = float(q[-1, :, 1].min()) - 0.0032, float(q[-1, :, 2].max())
                first = len(p.faces)
                p.poly([(-0.1035, front + 0.001, hem - 0.05), (0.1035, front + 0.001, hem - 0.05), (0.1035, front + 0.001, hem + 0.014), (-0.1035, front + 0.001, hem + 0.014)], "lace", (0.62, 0.60, 0.54, 0))
                p.uvs[first] = p.uvs[first] * 1.8
                with at(p, (0, front, hem + 0.075)):
                    roses(p, i)
    with on(p, "E", RIGHT, 4.965, 1.14):
        with at(p, (0, 0, 0.0), pitch=90):
            turned(p, [(0.022, 0), (0.018, 0.007), (0.006, 0.012), (0.006, 0.035), (0.01, 0.042), (0.0005, 0.044)], "chrome", 9, tint=CHROME)
        t = np.linspace(0, 2 * math.pi, 17)
        rod(p, np.c_[0.075 * np.sin(t), np.full(17, -0.036), -0.076 + 0.075 * np.cos(t)], 0.0042, "chrome", 5, CHROME, caps=False)
        with at(p, (0.008, -0.036, -0.148)):  # pulled through anyhow
            stripe = srgb("#8a4a4c", "wool")
            over_rail(p, 0.15, 0.33, 0.16, 0.009, "wool", lambda i, j: stripe if j in (11,) else dim(ROSE, 1.0 if (i + j) % 2 else 0.95), 6, 14, 7, 0.045, 0.006, 1.12, wall=0.032)


def roses(p: Mesh, seed: int) -> None:
    """Satin stitch: three roses and their leaves, a hair above the linen."""
    leaf = srgb("#5f7a58", "cloth_plain")
    for i, (x, z, r) in enumerate(((0, 0, 0.0135), (-0.033, -0.008, 0.0095), (0.033, -0.008, 0.0095))):
        for k, (q, dye) in enumerate(((1.0, "#a8605e"), (0.62, "#c08a84"), (0.28, "#8a3e40"))):
            t = np.arange(8) / 8 * 2 * math.pi + k * 0.4 + seed
            p.poly([(x + r * q * math.cos(s) * (1 + 0.1 * math.cos(3 * s)), -0.0006 * (k + 1), z + r * q * math.sin(s)) for s in t], "cloth_plain", srgb(dye, "cloth_plain"))
        for s in (-1, 1):
            c = np.array([x + s * r * 1.35, z - r * 0.75])
            o = [(c[0] + 0.011 * math.cos(u) * 0.9, -0.0003, c[1] + 0.0045 * math.sin(u) - 0.35 * s * 0.011 * math.cos(u)) for u in np.arange(6) / 6 * 2 * math.pi]
            p.poly(o, "cloth_plain", leaf)


def robe(p: Mesh) -> None:
    """On the back of the door: quilted, the blue gone grey at the elbows, tied in a bow that comes undone by itself; a handkerchief in its pocket."""
    blue, pale = srgb("#84879a", "cloth_plain"), srgb("#a9b0b8", "cloth_plain")
    with on(p, "S", -3.40, 4.035, 1.76):
        rod(p, [(0, 0.004, 0.0), (0, -0.03, -0.006), (0, -0.042, 0.018)], 0.0055, "chrome", 8, GILT)
        with at(p, (0, -0.012, -0.012)):
            front = hung_up(p, 1.2, 0.152, 0.225, "cloth_plain", blue, seed=3, deep=0.06, belt=(0.52, 0.82), sewn=2, nu=24, nv=18, lapel=(0.44, 0.07), facing=pale, arm=0.56, r=0.056)
            z = -0.52
            way = [front(x, z + 0.004 * math.sin(x * 30), 0.011) for x in np.linspace(-0.165, 0.165, 13)]
            rod(p, way, 0.0125, "cloth_plain", 7, dim(blue, 0.8), caps=False)
            knot = front(0.03, z, 0.026)
            with at(p, knot):
                soft(p, (-0.017, -0.014, -0.015), (0.017, 0.014, 0.017), 0.011, "cloth_plain", dim(blue, 0.8), 2)
            for dx, long, r in ((-0.03, 0.27, 0.014), (0.035, 0.21, 0.013)):
                pts = [knot, *(front(0.03 + dx * k, z - long * k, 0.017 + 0.004 * math.sin(k * 7)) for k in (0.25, 0.5, 0.75, 1.0))]
                rod(p, bend(pts, 2), r * 0.8, "cloth_plain", 7, dim(blue, 0.82))
            for dx, dz in ((-0.05, 0.028), (0.052, 0.022)):  # its two loops, hanging
                t = np.linspace(0, 1, 9)
                loop = np.c_[knot[0] + dx * np.sin(t * math.pi) * (1 + 0.3 * t), np.full(9, knot[1] - 0.004), knot[2] + dz * np.sin(t * 2 * math.pi) - 0.03 * np.sin(t * math.pi)]
                rod(p, loop, 0.0085, "cloth_plain", 7, dim(blue, 0.82), caps=False)
            x0, x1, z0, z1 = 0.055, 0.155, -0.79, -0.665  # a pocket, sewn on
            g = np.array([front(x, z_, 0.0095) for z_ in np.linspace(z0, z1, 4) for x in np.linspace(x0, x1, 4)])
            p.add(g, [(4 * j + i, 4 * j + i + 1, 4 * j + 5 + i, 4 * j + 4 + i) for j in range(3) for i in range(3)], "cloth_plain", dim(blue, 0.94), smooth=True)
            rod(p, [front(x, z1, 0.0115) for x in np.linspace(x0, x1, 4)], 0.005, "cloth_plain", 5, pale)
            rod(p, [front(x, z_, 0.007) for x, z_ in ((x0, z1), (x0, z0), (x1, z0), (x1, z1))], 0.003, "cloth_plain", 4, dim(blue, 0.7), caps=False)
            c = [front(x, z_, off) for x, z_, off in ((0.075, z1 - 0.005, 0.008), (0.128, z1 - 0.005, 0.008), (0.135, z1 + 0.026, 0.017), (0.112, z1 + 0.016, 0.014), (0.098, z1 + 0.036, 0.016), (0.082, z1 + 0.014, 0.013))]
            p.poly(c, "cloth_plain", (0.95, 0.92, 0.86, 0))


def hamper(a: Asset) -> None:
    """Of cane, its rim and lid painted, in the corner behind the door's end. On its lid the hot-water bottle in its knitted coat, the stopper out: the kettle has just boiled."""
    p = a.near
    with at(p, (-4.255, 4.135, 0), 6):
        w, d, h = 0.215, 0.17, 0.54
        cane, reed = srgb("#b9ae92", "trim"), srgb("#a5895c", "oak")
        edge = oblong(-w, -d, w, d, 0.05, 4)
        edge = np.vstack([edge, edge[:1]])
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(edge, axis=0).T))]
        n, nz = 40, 11  # a stake at every other place
        even = np.linspace(0, run[-1], n, endpoint=False)
        o = lambda z, k: flatwise(np.c_[np.interp(even, run, edge[:, 0]), np.interp(even, run, edge[:, 1])] * k, z)
        out = np.c_[o(0, 1.03)[:, :2] - o(0, 0.97)[:, :2], np.zeros(n)]
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        c = np.arange(n)
        loops(p, [o(0.012, 0.93) - out * 0.0075, o(h, 1.0) - out * 0.0075], "oak", dim(reed, 0.3))  # dark between the reeds
        for j in range(nz):  # each row a reed of its own: before one stake, behind the next, and the other way in the row above
            z0, z1 = (0.012 + (h - 0.012) * (j + q) / nz for q in (0.0, 1.0))
            way = np.sin((c + 2 * (j % 2)) * math.pi / 2)
            row = [o(z, 0.93 + 0.07 * z / h) + out * (0.0062 * way + lift)[:, None] for z, lift in ((z0, -0.001), (z1, 0.001))]
            tone = np.tile(0.86 + 0.42 * way, 2) * np.repeat((0.72, 1.12), n) * (0.94 + 0.12 * math.sin(j * 2.3) ** 2)
            p.add(np.vstack(row), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "oak", np.c_[np.clip(np.outer(tone, reed[:3]), 0, 1), np.zeros(2 * n)], smooth=True)
        for z, k in ((0.014, 0.935), (h * 0.5, 0.968)):  # a plaited border at its foot, another round its middle
            q = o(z, k) + out * 0.007
            loop = np.vstack([q, q[:1]])
            p.tube(loop, 0.0085, "oak", 5, dim(reed, 0.95), caps=False)
        loops(p, [o(h + 0.001, 1.0), o(h + 0.001, 1.045), o(h + 0.014, 1.055), o(h + 0.027, 1.03), o(h + 0.029, 0.97)], "trim", cane, cap=True)
        a.solid_box(-w - 0.01, -d - 0.01, w + 0.01, d + 0.01, 0.6)
        with at(p, (-0.02, 0.0, h + 0.0295), 62):
            bottle(p)


def bottle(p: Mesh) -> None:
    """A hot-water bottle on its back, its neck toward -y. Flat still: there is nothing in it yet."""
    red, coat = srgb("#7c3228", "rubber"), srgb("#6f7f92", "wool")
    st = ((0.150, 0.06, 0.010), (0.145, 0.085, 0.022), (0.10, 0.098, 0.030), (0.0, 0.098, 0.031), (-0.07, 0.092, 0.029), (-0.10, 0.07, 0.027), (-0.122, 0.036, 0.024))
    n = 12
    t = np.arange(n) / n * 2 * math.pi
    rings = [np.c_[w * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.7, np.full(n, y), h / 2 + 0.001 + h / 2 * np.sin(t)] for y, w, h in st]
    f = [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n)[::-1] for j in range(len(st) - 1) for i in range(n)]
    p.add(np.vstack(rings), f, "wool", np.repeat([dim(coat, 1.0 if j % 2 else 0.88) for j in range(len(st))], n, 0), smooth=True)
    p.poly(rings[0][::-1], "wool", coat)
    rod(p, [(0, -0.118, 0.013), (0, -0.142, 0.014), (0, -0.158, 0.017), (0, -0.172, 0.019)], [0.03, 0.0165, 0.018, 0.031], "rubber", 10, red, caps=False)  # its neck and the funnel
    with at(p, (0, -0.172, 0.019), pitch=90):
        turned(p, [(0.031, 0.0), (0.028, 0.0), (0.012, -0.018), (0.0005, -0.018)], "rubber", 10, tint=dim(red, 0.6))
    with at(p, (0.062, -0.165, 0.009), 30, pitch=86):
        turned(p, [(0.0005, -0.017), (0.0085, -0.016), (0.0085, 0.0), (0.0165, 0.002), (0.0165, 0.006), (0.006, 0.008), (0.0005, 0.009)], "rubber", 9, tint=dim(red, 0.9))


def window(p: Mesh) -> None:
    """Crochet across the lower half, for decency; three small bottles that catch what light there is."""
    with on(p, "W", X0, 5.15):
        with at(p, (0, 0.045, 0)):
            rod(p, [(-0.42, 0, 1.49), (0.42, 0, 1.49)], 0.0055, "chrome", 6, GILT, caps=False)
            first = len(p.faces)
            for q0, q1, s in ((-0.415, -0.02, 11), (0.02, 0.415, 14)):  # before their rod, not through it
                with at(p, (0, -0.0225, 0)):
                    hanging(p, q0, q1, 0.835, 1.495, "lace", (0.62, 0.60, 0.54, 0), 1.35, 4, 0.015, 0.05, s, 5)
            for i in range(first, len(p.faces)):
                p.uvs[i] = p.uvs[i] * 1.6
            rod(p, [(-0.42, 0, 2.0), (0.42, 0, 2.0)], 0.0055, "chrome", 6, GILT, caps=False)
            with at(p, (0, -0.0225, 0)):
                hanging(p, -0.415, 0.415, 1.80, 2.004, "curtain", srgb("#c3cdb8", "curtain"), 1.7, 9, 0.016, 0.036, 4, 3)
        for x, r, h, dye in ((-0.26, 0.022, 0.11, "#46607e"), (-0.195, 0.028, 0.07, "#6f8a4e"), (-0.13, 0.018, 0.09, "#9a6a34")):
            turned(p, [(r, 0), (r, h * 0.55), (r * 0.4, h * 0.74), (r * 0.36, h * 0.93), (r * 0.52, h), (0.0005, h)], "glaze", 9, (x, -0.012, 0.8035), srgb(dye, "glaze"))


def mat(p: Mesh) -> None:
    """Chenille, thick as a lawn, before the tub; and a second one hung over the tub's edge to dry."""
    rose, pale = srgb("#a4716e", "wool"), srgb("#cdc0a6", "wool")
    with at(p, (-3.455, 6.115, 0), -2):
        o = lambda gx, z: flatwise(oblong(-0.31 + gx, -0.205 + gx, 0.31 - gx, 0.205 - gx, max(0.05 - gx, 0.006), 3), z)
        for g0, g1, dye in ((0.0, 0.035, rose), (0.035, 0.065, pale), (0.065, 0.10, rose)):
            loops(p, [o(g0, 0.001 if g0 == 0 else 0.009), o((g0 + g1) / 2, 0.0165), o(g1, 0.009)], "wool", [dim(dye, 0.62), dim(dye, 1.05), dim(dye, 0.7)])
        loops(p, [o(0.10, 0.009), o(0.12, 0.016)], "wool", [dim(rose, 0.7), dim(rose, 1.05)], cap=True)


def bath(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    tub(a)
    basin(a)
    night_light(a)
    closet(a)
    linen(a)
    robe(p)
    hamper(a)
    window(p)
    mat(p)
    woven(p, first)
