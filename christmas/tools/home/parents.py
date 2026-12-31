"""The parents' bedroom: she slept here by day and has gone to work, he was wrapping. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
from forms import (
    beads,
    bend,
    bent,
    flattened,
    laundered,
    loops,
    mark,
    newspaper,
    oblong,
    raise_,
    shoe,
    soft,
    wad,
)
from girl import (
    body,
    bulk,
    buttoned,
    collar,
    front,
    garment,
    give,
    height,
    in_sight,
    knob,
    lamp,
    lay,
    mattress,
    over_chair,
    pair_of,
    piped,
    pleated,
    plump,
    pressed,
    seen_only,
    show,
    sleeve,
    slipper,
    wired,
)
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import woven
from prints import covered
from rooms import digits
from small import PAPER, blob, cable, ink, photo, write
from things import (
    at,
    ball,
    cells,
    dim,
    disc,
    glow,
    level,
    picture,
    present,
    puff,
    quad,
    rod,
)
from walls import DOORS, TRIM, on, outlet

Rng = np.random.Generator
Fn = Callable[[np.ndarray, np.ndarray], np.ndarray]
WOOD: Tint = (0.44, 0.33, 0.25, 0)
LINEN: Tint = (0.55, 0.52, 0.45, 0)

BED = 6.435
DARK = (2, 7)
"""The patch of the quilt that was mended with navy: there a parcel lies later (tonight.py), whose shadow is baked before it comes."""
LIES: list[np.ndarray] = []
"""Its quilt as it fell, for what tonight.py puts down on it."""
"""Middle of the bed. The door's leaf stands into the room up to y 5.12, so the bed keeps to the window side of the wall: 0.64 m are left between the two."""
WIDE, LONG, TOP = 1.35, 1.93, 0.52


def cloth2(p: Mesh, fn: Fn, nu: int, nv: int, mat: str, tint: Callable[[int, int], Tint], lining: Callable[[int, int], Tint] | None = None, smooth: bool = True) -> None:
    """A sheet seen from both sides, the second a hair under the first: the page draws only the front of a face, and two in one place would bake black."""
    cells(p, fn, nu, nv, mat, tint, smooth)
    cells(p, lambda u, v: fn(1 - u, v) - (0, 0, 0.0016), nu, nv, mat, lambda i, j: (lining or tint)(nu - 1 - i, j), smooth)


QUILT = ("#2f4a3c", "#c9bc9a", "#7c2a2c", "#40586e", "#b98a3c", "#c9bc9a", "#5e6f4c")


def bed(p: Mesh) -> np.ndarray:
    """Head at the wall on y 0, foot toward -y; x < 0 is her side, by the door: two halves, one slept in. Gives how the quilt lies."""
    x, rail = WIDE / 2, Mesh()
    for s in (-1, 1):
        a, b = sorted((s * (x - 0.014), s * (x + 0.014)))
        p.bevel_box((a, -LONG, 0.12), (b, -0.03, 0.3), 0.005, "walnut", WOOD)
        p.lathe([(0.02, 0), (0.03, 0.025), (0.034, 0.1), (0.034, 0.325), (0.026, 0.345), (0.0005, 0.35)], "walnut", 14, (s * x, -LONG + 0.01, 0), WOOD)
        p.lathe([(0.024, 0), (0.033, 0.03), (0.034, 1.0), (0.021, 1.025), (0.02, 1.04), (0.037, 1.075), (0.028, 1.108), (0.0005, 1.12)], "walnut", 14, (s * (x + 0.035), -0.036, 0), WOOD)
        rail.box((a - 0.004, -LONG, 0.1), (b + 0.004, 0, 0.32), "walnut")
    p.bevel_box((-x, -LONG - 0.014, 0.12), (x, -LONG + 0.014, 0.3), 0.005, "walnut", WOOD)
    rail.box((-x, -LONG - 0.018, 0.1), (x, -LONG + 0.018, 0.32), "walnut")
    # The headboard: rails with a moulded cap, two fields between them
    for z0, z1 in ((0.46, 0.56), (0.93, 1.0)):
        p.bevel_box((-x - 0.01, -0.052, z0), (x + 0.01, -0.012, z1), 0.006, "walnut", WOOD)
    p.bevel_box((-x - 0.012, -0.062, 0.995), (x + 0.012, -0.002, 1.022), 0.009, "walnut", dim(WOOD, 1.1))
    p.bevel_box((-0.045, -0.05, 0.555), (0.045, -0.012, 0.935), 0.005, "walnut", WOOD)
    for x0, x1 in ((-x, -0.045), (0.045, x)):
        front(p, x0, 0.56, x1, 0.93, -0.032, "walnut", dim(WOOD, 1.05), field=True)
    soft = mattress(WIDE, LONG, 0.27, TOP - 0.012, dim(LINEN, 0.92))
    give(p, soft, lambda c: c[1] > -1.0 or c[2] < 0.36)
    # The bottom sheet, creased on her side by one who slept badly, by day
    under, rest = lay(lambda u, v: np.c_[-x - 0.09 + (WIDE + 0.18) * u, -1.36 + 1.28 * v, TOP + 0.03 + 0.025 * np.sin(u * 14 + v * 6) - 0.02 * np.exp(-(((u - 0.25) / 0.1) ** 2))], 26, 24, bulk(soft), 1.045, seconds=1.6, stiff=0.25, rub=0.7, seed=6)
    show(p, under, rest, "trim", LINEN, thick=0.003, back=False, rim=False)
    # The quilt, pulled straight on his side; it falls first as it lies, and then its corner on her side is thrown back over it
    nu, nv, over = 24, 24, 0.27
    edge = lambda u: -0.575 + 0.02 * np.sin(u * 8 + 1) - 0.03 * (1 - u)
    start = lambda u, v: np.c_[-x - over + (WIDE + 2 * over) * u, (-LONG - over) * (1 - v) + edge(u) * v, TOP + 0.075 + 0.02 * np.sin(u * 9 + v * 7) * np.sin(v * 6)]
    lies, rest = lay(start, nu, nv, bulk(soft, rail, body(under)), 1.04, floor=0.0, seconds=2.0, stiff=0.3, rub=0.74, thick=0.011, seed=8)
    dyes = [srgb(k, "cloth_plain") for k in QUILT]
    line = srgb("#b7a98c", "cloth_plain")

    def tone(i: int, j: int) -> Tint:  # squares in rows along the slant, a bound edge
        if j == nv - 1 or i in (0, nu - 1):
            return dim(dyes[2], 1.05)
        a, b = i // 2, j // 2
        if (a, b) == DARK:
            return srgb("#1c2236", "cloth_plain")
        return dim(dyes[(a + 2 * b) % len(dyes)], 1.05 if (a * 3 + b * 5) % 4 else 0.88)
    show(p, lies, rest, "cloth_plain", hue=tone, thick=0.013, sewn=2, puffed=0.0045, back=False, off=0.0018)
    lip, t_ = lies[-1], np.linspace(0, 1, nu + 1)
    far_ = 0.09 + 0.50 * np.clip(1 - t_ * 1.55, 0, 1) ** 0.85

    def turned(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q = np.stack([np.interp(u, t_, lip[:, k]) for k in range(3)], -1)
        t = (1 - v) * np.interp(u, t_, far_)
        q[:, 1] -= np.maximum(t - 0.035, 0) - 0.02 * np.sin(np.clip(t / 0.035, 0, 1) * math.pi)
        q[:, 0] += np.clip(0.45 - u, 0, 1) * t * 0.8
        q[:, 2] = np.maximum(q[:, 2], TOP - 0.02 + 0 * t) * np.clip(t / 0.05, 0, 1) + q[:, 2] * (1 - np.clip(t / 0.05, 0, 1)) + 0.05 * np.clip(t / 0.03, 0, 1) + 0.004
        return q
    back_, rest = lay(turned, nu, 9, bulk(soft, rail, body(lies)), 1.03, lambda u, v: v > 1 - 1e-6, floor=0.0, seconds=1.5, stiff=0.35, rub=0.72, thick=0.013, seed=9)
    show(p, back_, rest, "cloth_plain", hue=lambda i, j: dim(dyes[2], 1.05) if j == 0 or i == 0 else dim(line, (1.0, 0.95)[(i // 2 + j // 2) % 2]), lining=lambda i, j: tone(i, nv - 1 - j // 2), thick=0.013, off=0.002)
    # Pillows: his plumped up, hers with the hollow of a head, a mask against the daylight on it
    with at(p, (0.34, -0.285, TOP + 0.016), 2, pitch=3):
        piped(p, plump(p, 0.62, 0.42, LINEN, 0.125, 18, 12, None, 1, "trim", hem=dim(LINEN, 0.85)), "trim", dim(LINEN, 0.88))
    with at(p, (-0.335, -0.31, TOP + 0.016), -11, pitch=3):
        lie = plump(p, 0.62, 0.43, dim(LINEN, 0.97), 0.125, 18, 12, (0.02, -0.03, 0.31, 0.235), 4, "trim", hem=dim(LINEN, 0.84))
        piped(p, lie, "trim", dim(LINEN, 0.86))
        silk = srgb("#2a2c4a", "cloth_plain")
        rim = np.array(bend([(0.0, -0.015), (0.022, -0.031), (0.055, -0.039), (0.085, -0.030), (0.100, -0.004), (0.090, 0.024), (0.060, 0.036), (0.028, 0.032), (0.0, 0.026), (-0.028, 0.032), (-0.060, 0.036), (-0.090, 0.024), (-0.100, -0.004), (-0.085, -0.030), (-0.055, -0.039), (-0.022, -0.031), (0.0, -0.015)], 2))[:-1]
        c, s = math.cos(0.42), math.sin(0.42)
        ground = lambda u, v: np.array((0.10 + u * c - v * s, -0.09 + u * s + v * c, height(lie, 0.10 + u * c - v * s, -0.09 + u * s + v * c)))
        loops(p, [np.array([ground(u * k, v * k) for u, v in rim]) + (0, 0, up) for k, up in ((0.99, 0.0015), (1.0, 0.0045), (0.95, 0.0085), (0.78, 0.0115), (0.40, 0.0125))], "cloth_plain", [dim(silk, 0.6), dim(silk, 0.7), silk, dim(silk, 1.15), dim(silk, 1.15)], cap=True, round_=True)
        edge = np.array([ground(u, v) for u, v in rim]) + (0, 0, 0.0052)
        p.tube(np.vstack([edge, edge[:1]]), 0.0016, "cloth_plain", 5, srgb("#17171f", "cloth_plain"), caps=False)  # bound
        band = bend([(-0.098, 0.002), (-0.121, 0.030), (-0.105, 0.072), (-0.050, 0.098), (0.020, 0.092), (0.078, 0.100), (0.122, 0.064), (0.099, 0.002)], 3)
        flattened(p, np.array([ground(u, v) for u, v in band]) + (0, 0, 0.0038), (c * 0.2, 0.3, 1.0), 0.0042, 0.0009, "cloth_plain", srgb("#17171f", "cloth_plain"), n=6, creased=0)
    return lies


def curtains(p: Mesh) -> None:
    """Half drawn: she sleeps by day."""
    y, tint = 7.42 - 0.10, srgb("#8f9a7e", "curtain")
    with at(p, (0, y, 0)):
        rod(p, -4.24, -2.76, 2.14, srgb("#8a6a34", "metal"))
        for a, b, k, seed, lean in ((-4.25, -3.62, 7, 4, 0.02), (-3.04, -2.74, 4, 9, -0.008)):
            pleated(p, a, b, 0.80, 2.14, tint, folds=k, deep=0.055, seed=seed, lean=lean)


ROSE = ((0.07, 0), (0.062, 0.026), (0.1, 0.11), (0.104, 0.18), (0.055, 0.275), (0.014, 0.315), (0.012, 0.42))
"""The foot of the pair of lamps from her mother: rose-coloured china under a pleated shade."""


def stand(p: Mesh, w: float, d: float = 0.42, h: float = 0.54) -> None:
    """A night table of two drawers, its back at y 0."""
    x = w / 2
    p.box((-x, -d + 0.004, 0.03), (x, 0, h - 0.022), "walnut", WOOD, skip="kbtf")
    p.bevel_box((-x - 0.012, -d - 0.014, h - 0.022), (x + 0.012, 0, h), 0.007, "walnut", dim(WOOD, 1.08))
    for s in (-1, 1):
        a, b = sorted((s * x, s * (x - 0.02)))
        p.box((a, -d, 0.0), (b, -d + 0.03, h - 0.022), "walnut", WOOD, skip="bt")
    p.box((-x + 0.02, -d + 0.02, 0.0), (x - 0.02, -d + 0.03, 0.05), "walnut", dim(WOOD, 0.4), skip="bktlr")
    for z0, z1 in ((0.04, 0.062), (0.272, 0.286), (0.5, h - 0.022)):
        quad(p, -x + 0.02, z0, x - 0.02, z1, "walnut", dim(WOOD, 0.95), -d)
    for z0, z1 in ((0.062, 0.272), (0.286, 0.5)):
        front(p, -x + 0.02, z0, x - 0.02, z1, -d, "walnut", dim(WOOD, 1.1), field=w > 0.3)
        knob(p, 0, -d - 0.0125, (z0 + z1) / 2, 0.0155)


def chair_(p: Mesh) -> None:
    """From the dining room set, one that wobbles; front to -y, its seat at 0.485."""
    for s in (-1, 1):
        p.tube([(s * 0.195, -0.18, 0.43), (s * 0.197, -0.19, 0.22), (s * 0.20, -0.20, 0)], [0.021, 0.017, 0.012], "walnut", 14, WOOD, caps=False)
        p.tube([(s * 0.185, 0.24, 0), (s * 0.185, 0.2, 0.45), (s * 0.183, 0.225, 0.74), (s * 0.18, 0.268, 1.0), (s * 0.18, 0.27, 1.012)], [0.014, 0.019, 0.017, 0.014, 0.006], "walnut", 14, WOOD)
        p.tube([(s * 0.197, -0.19, 0.2), (s * 0.185, 0.22, 0.2)], 0.0085, "walnut", 9, WOOD, caps=False)
    p.box((-0.2, -0.2, 0.375), (0.2, 0.2, 0.44), "walnut", WOOD, skip="bt")
    puff(p, (-0.225, -0.22, 0.43), (0.225, 0.2, 0.485), 0.025, "cloth_plain", srgb("#6a4a48", "cloth_plain"), 0.006, 2, skip="b")
    for z in (0.6, 0.76, 0.92):
        y = 0.213 + 0.2 * max(0.0, z - 0.72) * 0.75
        bow = lambda u, v, z=z, y=y, k=1: np.c_[(u - 0.5) * 0.36, y + 0.022 * np.sin(u * math.pi) + 0.012 * v, z + 0.07 * v + 0.008 * np.sin(u * math.pi) * v]
        p.grid(bow, 5, 1, "walnut", WOOD)
        p.grid(lambda u, v, bow=bow: bow(1 - u, v) + (0, 0.014, 0), 5, 1, "walnut", WOOD)
        p.grid(lambda u, v, bow=bow: bow(u, 1 + 0 * v) + np.c_[0 * u, 0.014 * v, 0 * u], 5, 1, "walnut", dim(WOOD, 1.1))


def closet(a: Asset, rng: Rng) -> None:
    """Opening y 4.55..6.05 at x -2.6; its leaves run on a rail between x -2.6 and -2.5, both pushed to the street side."""
    p = a.near
    for x, y0, y1 in ((-2.577, 4.555, 5.325), (-2.537, 4.60, 5.37)):
        p.box((x - 0.014, y0, 0.012), (x + 0.014, y1, 2.02), "oak", dim(DOORS, 1.0 if x < -2.55 else 0.9))
        with at(p, (x - 0.0145, y1 - 0.06, 0.98), -90):  # a sunk pull of brass
            disc_ring(p, 0.026)
    p.box((-2.6, 4.55, 0.0), (-2.5, 6.05, 0.008), "metal", srgb("#8a7650", "metal"), skip="b")
    p.box((-2.6, 4.55, 2.0), (-2.59, 6.05, 2.04), "trim", TRIM)
    a.solid_box(-2.59, 4.55, -2.5, 5.37)
    a.solid_box(-2.42, 4.40, -1.9, 6.2)
    # A bare bulb on its flex, before the shelf, its chain beside it: he forgot to pull it. It lights the chest as well, which the door keeps from her lamp
    with at(p, (-2.43, 5.63, 1.97)):
        p.tube([(0.03, 0, CEIL - 1.97), (0.004, 0, 0.22), (0, 0, 0.055)], 0.003, "plastic", 3, srgb("#cfc4a4", "plastic"), caps=False)
        p.lathe([(0.017, 0.012), (0.019, 0.05), (0.004, 0.064)], "plastic", 7, tint=srgb("#1c1814", "plastic"))
        ball(p, (0, 0, -0.018), 0.031, "lit", glow("#ffc070", 4.0), 8, 5)
        p.tube([(0.018, 0.0, 0.03), (0.024, 0.004, -0.17)], 0.0014, "metal", 3, srgb("#a89050", "metal"), caps=False)
        a.lamp("ceiling", (0, 0, -0.02), 0.16, (1, 0.45, 0.14), 0.03, "parents")
    # Shelf and rail
    p.box((-2.33, 4.40, 1.74), (-1.90, 6.20, 1.76), "trim", TRIM, skip="kr")
    p.tube([(-2.2, 4.40, 1.68), (-2.2, 6.20, 1.68)], 0.014, "metal", 14, srgb("#9a9488", "metal"), caps=False)


def disc_ring(p: Mesh, r: float) -> None:
    """Upright, facing -y."""
    t = np.arange(10) * math.pi / 5
    p.poly([(r * math.cos(q), 0, r * math.sin(q)) for q in t], "chrome", srgb("#b08a40", "chrome"))
    p.poly([(r * 0.75 * math.cos(q), -0.0006, r * 0.75 * math.sin(q)) for q in t], "chrome", srgb("#4a3818", "chrome"))


# --- The thing half done
RED, GOLD = "#8a1a22", "#c39a48"


def dollhouse(p: Mesh) -> None:
    """Her present, front to -y: he built it himself. Paper is up over its right half; there he stopped."""
    w, d, h, r = 0.21, 0.115, 0.23, 0.135
    wall, white, roof = srgb("#d9c9a0", "paint"), srgb("#eee8d8", "paint"), srgb("#5c3428", "paint")
    p.box((-w - 0.035, -d - 0.05, 0), (w + 0.02, d + 0.02, 0.012), "paint", srgb("#3f5a34"), skip="b")
    p.box((-w, -d, 0.012), (w, d, h), "paint", wall, skip="bt")
    for x, s in ((-w, 1), (w, -1)):
        p.poly([(x, d, h), (x, -d, h), (x, 0, h + r)][::s], "paint", wall)
    q = lambda x0, z0, x1, z1, c, y: quad(p, x0, z0, x1, z1, "paint", c, -d - y)
    for x, z in ((-0.145, 0.045), (-0.145, 0.145), (-0.01, 0.145), (0.12, 0.145), (0.12, 0.045)):
        q(x - 0.031, z - 0.006, x + 0.031, z + 0.064, white, 0.001)
        q(x - 0.025, z, x + 0.025, z + 0.058, srgb("#26303c"), 0.002)
        q(x - 0.002, z, x + 0.002, z + 0.058, white, 0.003)
        q(x - 0.025, z + 0.027, x + 0.025, z + 0.031, white, 0.003)
        for s in (-1, 1):
            q(x + s * 0.043 - 0.011, z - 0.004, x + s * 0.043 + 0.011, z + 0.062, srgb("#2f5a48"), 0.0025)
    p.box((-0.045, -d - 0.006, 0.012), (0.025, -d, 0.112), "paint", white, skip="kb")
    q(-0.036, 0.012, 0.016, 0.102, srgb("#8a2a28"), 0.0065)
    p.box((-0.05, -d - 0.035, 0.012), (0.03, -d, 0.02), "paint", srgb("#8a8478"), skip="kb")
    for x, z in ((-w, 0.05), (-w, 0.15)):  # the gable has its windows too
        with at(p, (x, 0, z), -90):
            quad(p, -0.036, -0.006, 0.036, 0.064, "paint", white, -0.001)
            quad(p, -0.03, 0, 0.03, 0.058, "paint", srgb("#26303c"), -0.002)
            quad(p, -0.002, 0, 0.002, 0.058, "paint", white, -0.003)
    o, n = 0.02, 6
    for s in (-1, 1):  # shingles in rows, cut from cedar, each row over the next, no two of one colour
        slope = np.array([-s * (d + o), r + o * r / d]) / math.hypot(d + o, r + o * r / d)
        nrm = np.array([s * slope[1], abs(slope[0])])
        foot = np.array([s * (d + o), h - o * r / d])
        long = math.hypot(d + o, r + o * r / d)
        for k in range(n):
            a, b = foot + slope * long * k / n, foot + slope * long * min(1.0, (k + 1.12) / n)
            low, low_, high = a + nrm * 0.0088, a + nrm * 0.0012, b + nrm * 0.0034
            xs = np.r_[-w - o, np.linspace(-w - o, w + o, 15)[1:-1] + (0.008 if k % 2 else -0.008) + 0.003 * np.sin(np.arange(13) * 2.3 + k), w + o]
            for i, (x0, x1) in enumerate(pairwise(xs)):
                hue = dim(roof, 1.0 + 0.24 * math.sin(i * 2.7 + k * 1.9 + s))
                q_ = [(x0 + 0.0005, *low), (x1 - 0.0005, *low), (x1 - 0.0005, *high), (x0 + 0.0005, *high)]
                p.poly(q_[:: -s], "paint", hue)
                p.poly([(x0 + 0.0005, *low_), (x1 - 0.0005, *low_), (x1 - 0.0005, *low), (x0 + 0.0005, *low)][:: -s], "paint", dim(hue, 0.55))
        p.poly([(-w - o, *(foot + nrm * 0.001)), (w + o, *(foot + nrm * 0.001)), (w + o, *(foot + slope * long + nrm * 0.001)), (-w - o, *(foot + slope * long + nrm * 0.001))][:: -s], "paint", dim(roof, 0.35))
        g = [(-w - o, s * (d + o), h - o * r / d - 0.004), (-w - o, 0, h + r - 0.004), (-w - o, 0, h + r + 0.008), (-w - o, s * (d + o), h - o * r / d + 0.008)]
        p.poly(g[::s], "paint", white)
    p.box((-0.13, 0.02, h + 0.05), (-0.085, 0.065, h + r + 0.05), "brick", skip="b")
    # The paper: up the front, over the ridge, down the back
    path = np.array([(-d - 0.054, 0.0), (-d - 0.05, 0.016), (-d - 0.036, h * 0.55), (-d - o - 0.014, h - 0.012), (-d * 0.5, h + r * 0.5 + 0.026), (0, h + r + 0.024), (d * 0.5, h + r * 0.5 + 0.026), (d + o + 0.014, h - 0.012), (d + 0.026, 0.0)])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    out = np.array([(-1, 0), (-1, 0.2), (-1, 0.1), (-0.8, 0.5), (-0.6, 0.8), (0, 1), (0.6, 0.8), (0.8, 0.5), (1, 0)], float)

    m = 14
    knots = np.sort(np.r_[run, [(a + b) / 2 for a, b in sorted(pairwise(run), key=lambda q: q[0] - q[1])[:6]]]) / run[-1]  # it is creased where the house has its edges
    crease = lambda v: np.interp(v, np.linspace(0, 1, m + 1), knots)

    def over(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        v = crease(v)
        s = v * run[-1]
        lift = 0.045 * np.clip(1 - u * 1.15, 0, 1) ** 3 * np.sin(np.clip(v, 0, 1) * math.pi) ** 0.5 + 0.0012 * np.sin(u * 7 + v * 11) * (v > 0.02)
        x = 0.035 + 0.03 * np.sin(v * 9 + 1) * (1 - u) + u * (0.205 - 0.03 * np.sin(v * 9 + 1) * (1 - u))
        return np.c_[x, np.interp(s, run, path[:, 0]) + lift * np.interp(s, run, out[:, 0]), np.interp(s, run, path[:, 1]) + lift * np.interp(s, run, out[:, 1])]

    red, gold = ink(RED), ink(GOLD)
    cells(p, over, 7, m, "paper", lambda i, j: gold if i in (2, 5) else dim(red, 1.06 if (i + j) % 2 else 0.95), smooth=False)

    def inner(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # its white side, where it stands off
        s, q = crease(v) * run[-1], over((1 - u) / 7, v)
        q[:, 1:] -= 0.009 * np.c_[np.interp(s, run, out[:, 0]), np.interp(s, run, out[:, 1])]
        return q
    cells(p, inner, 1, m, "paper", lambda i, j: PAPER, smooth=False)
    # Its end, folded as a parcel's is: the sides in, the foot up over them, taped
    x = 0.2395
    end = np.array([(x, y, z) for y, z in path])
    p.add(end, [(0, 8, 1), (1, 8, 2), (2, 8, 7), (2, 7, 3), (3, 7, 6), (3, 6, 4), (4, 6, 5)], "paper", dim(red, 0.86))
    mid, tip = (0.0, h * 0.60), (0.004, h * 0.74)
    for k, (flap, hue) in enumerate((((path[0], path[3], mid), 0.96), ((path[8], path[7], mid), 1.04), (((path[0][0] + 0.004, 0.0), (path[8][0] - 0.004, 0.0), tip), 1.10))):
        low = np.array([(x + 0.0016 * (k + 1) + 0.0004 * (c == 2) * (k < 2), *q) for c, q in enumerate(flap)])
        order = (0, 1, 2) if k else (0, 2, 1)
        p.add(low, [order], "paper", dim(red, hue))
        if k == 2:  # the white edge of a cut that was not straight
            p.add(np.array([low[0], low[2], low[2] + (0.0004, 0.0, 0.0034), low[0] + (0.0004, -0.0030, 0.0022)]), [(0, 1, 2, 3)], "paper", PAPER)
            p.add(np.array([low[2], low[1], low[1] + (0.0004, 0.0030, 0.0022), low[2] + (0.0004, 0.0, 0.0034)]), [(0, 1, 2, 3)], "paper", PAPER)
    for y, z, turn in ((0.002, h * 0.735, 6), (-0.052, h * 0.43, -28)):
        with at(p, (x + 0.0072, y, z), 90), at(p, roll=turn):
            p.poly([(-0.024, 0, -0.0085), (0.024, 0, -0.0085), (0.024, 0, 0.0085), (-0.024, 0, 0.0085)], "plastic", srgb("#d8ccaa", "plastic"))


def wrapping(p: Mesh, rng: Rng, lies: np.ndarray) -> None:
    """On his half of the quilt: the roll, the paper run out from it under the house, scissors, tape, a card with nothing on it yet."""
    red, gold = ink(RED), ink(GOLD)
    up = lambda x, y: height(lies, y - BED, -6.15 - x) + 0.011
    with at(p, (-4.80, 6.705, max(up(-4.80 + a, 6.705 + b) for a in np.linspace(-0.36, 0.26, 7) for b in np.linspace(-0.3, 0.3, 7)) + 0.006), 24):
        dollhouse(p)
        x0, x1 = -0.37, 0.27
        def run(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            y = 0.27 - 0.57 * v
            return np.c_[x0 + (x1 - x0) * u, y + 0.05 * np.clip((v - 0.9) / 0.1, 0, 1) ** 2, -0.004 + 0.075 * np.clip((v - 0.78) / 0.22, 0, 1) ** 2 * (0.5 + 0.5 * np.cos(u * 5)) + 0.006 * np.sin(u * 9 + v * 6) * (v > 0.6)]
        cells(p, lambda u, v: run(1 - u, v), 9, 7, "paper", lambda i, j: PAPER)
        cells(p, lambda u, v: run(u, 0.72 + 0.28 * v) - (0, 0.002, 0.002), 9, 3, "paper", lambda i, j: gold if i % 3 == 2 else red)
        p.tube([(x0, 0.297, 0.028), (x1, 0.297, 0.028)], 0.029, "paper", 10, red, caps=False)
        for k in range(3):
            q = x0 + (x1 - x0) * (0.25 + 0.3 * k)
            p.tube([(q - 0.03, 0.297, 0.028), (q + 0.03, 0.297, 0.028)], 0.0295, "paper", 10, gold, caps=False)
        for x, s in ((x0 - 0.002, 1), (x1 + 0.002, -1)):
            t = np.arange(10) * 0.6283 * s
            p.poly([(x, 0.297 - 0.029 * math.cos(k), 0.028 + 0.029 * math.sin(k)) for k in t][::-1], "paper", PAPER)
            p.poly([(x - s * 0.001, 0.297 - 0.018 * math.cos(k), 0.028 + 0.018 * math.sin(k)) for k in t][::-1], "paper", ink("#3a2a1c"))
    with at(p, (-4.455, 6.50, up(-4.455, 6.50)), 118):
        scissors(p)
    with at(p, (-4.43, 6.70, up(-4.43, 6.70) - 0.002), -52):
        dispenser(p)
    with at(p, (-4.40, 6.89, up(-4.40, 6.89)), 14):  # the card, and a pen across it
        p.box((-0.045, -0.03, 0), (0.045, 0.03, 0.002), "paper", PAPER, skip="b")
        p.poly([(0.038 * math.cos(q) - 0.024, 0.013 * math.sin(q) + 0.012, 0.0028) for q in np.arange(6)], "paper", ink("#2c5a34"))
        p.tube([(-0.06, -0.018, 0.007), (0.05, 0.012, 0.007), (0.066, 0.0165, 0.006)], [0.004, 0.004, 0.001], "plastic", 5, srgb("#1c3a7a", "plastic"))
    for k, (x, y, yaw) in enumerate(((-4.62, 6.36, 34), (-4.50, 6.30, -12))):  # off-cuts, curling
        with at(p, (x, y, up(x, y) - 0.004), yaw):
            cloth2(p, lambda u, v, k=k: np.c_[(u - 0.5) * 0.2, (v - 0.5) * 0.035, 0.003 + 0.032 * (2 * u - 1) ** 2 * (1 + 0.5 * k)], 5, 1, "paper", lambda i, j: red, lambda i, j: PAPER)
    with at(p, (-3.93, 6.44, 0)):
        wad(p, 0.05, red, 9)
    with at(p, (-4.02, 6.85, 0.004), 40):
        cloth2(p, lambda u, v: np.c_[(u - 0.5) * 0.34, (v - 0.5) * 0.04, 0.003 + 0.045 * np.abs(np.sin(u * 5))], 7, 1, "paper", lambda i, j: red, lambda i, j: PAPER)


def scissors(p: Mesh) -> None:
    """Open, on a flat place."""
    for s in (-1, 1):
        with at(p, (0, 0, 0.004 + 0.002 * s), s * 13):
            p.poly([(-0.008, 0, 0.002), (0.0, -0.004, 0.002), (0.009, 0.0, 0.002), (0.004, 0.09, 0.002), (0.0, 0.115, 0.002)], "chrome", (0.55, 0.55, 0.56, 0))
            orange = srgb("#c4541c", "plastic")
            k = 1.0 if s > 0 else 0.86  # one bow for three fingers, one for the thumb
            c, t = np.array([-s * 0.024, -0.070 - 0.004 * s, 0.002]), np.arange(26) / 26 * 2 * math.pi
            rim = lambda g, z, c=c, k=k, t=t: np.c_[c[0] + (0.0195 * k + g) * np.cos(t) * (1 + 0.10 * np.sin(t)), c[1] + (0.033 * k + g) * np.sin(t), np.full(26, c[2] + z)]
            loops(p, [rim(g, z) for g, z in ((0.0052, 0.0), (0.0040, 0.0034), (0.0, 0.0044), (-0.0042, 0.0032), (-0.0054, 0.0), (-0.0042, -0.0030), (0.0040, -0.0030), (0.0052, 0.0))], "plastic", orange)
            p.tube(bend([(0.0, 0.004, 0.002), (-s * 0.003, -0.012, 0.002), (-s * 0.011, -0.030, 0.002), (-s * 0.019, -0.042 - 0.002 * s, 0.002)], 2), [0.0062, 0.0066, 0.0064, 0.0060, 0.0056, 0.0052, 0.0048], "plastic", 12, orange)
    p.lathe([(0.0062, 0.0075), (0.0058, 0.0096), (0.0040, 0.0108), (0.0005, 0.0112)], "chrome", 16)


def dispenser(p: Mesh) -> None:
    """Sticky tape in its green holder: a heavy foot, two cheeks, the roll on its hub, a tongue of tape over the teeth."""
    green, amber = srgb("#2c5a40", "plastic"), srgb("#cdbf98", "plastic")
    foot = lambda e, z: raise_(oblong(-0.052 + e, -0.0135 + e, 0.070 - e, 0.0135 - e, max(0.006 - e, 0.001), 3), z)
    loops(p, [foot(0.001, 0), foot(0, 0.0012), foot(0, 0.0125), foot(0.0015, 0.0145)], "plastic", green, cap=True)
    side_ = bend([(-0.046, 0.012), (-0.040, 0.030), (-0.024, 0.044), (-0.006, 0.047), (0.012, 0.041), (0.028, 0.028), (0.050, 0.026), (0.066, 0.030)], 2)
    for y in (-0.0128, 0.0106):  # cheeks
        n = len(side_)
        for yy, turn in ((y, 1), (y + 0.0022, -1)):
            p.add(np.vstack([np.c_[side_[:, 0], np.full(n, yy), np.full(n, 0.012)], np.c_[side_[:, 0], np.full(n, yy), side_[:, 1]]]), [(i, i + 1, n + i + 1, n + i)[::turn] for i in range(n - 1)], "plastic", green)
        p.add(np.vstack([np.c_[side_[:, 0], np.full(n, y), side_[:, 1]], np.c_[side_[:, 0], np.full(n, y + 0.0022), side_[:, 1]]]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "plastic", dim(green, 1.2), smooth=True)
    with at(p, (-0.010, 0, 0.041), pitch=90):
        p.lathe([(0.0125, -0.0095), (0.0290, -0.0095), (0.0296, -0.0088), (0.0296, 0.0088), (0.0290, 0.0095), (0.0125, 0.0095)], "plastic", 28, tint=amber)
        p.lathe([(0.0125, 0.0095), (0.0125, -0.0095)], "paper", 20, tint=ink("#c8c0a8"))
        p.lathe([(0.0004, -0.0125), (0.0085, -0.0125), (0.0095, -0.0115), (0.0095, 0.0115), (0.0085, 0.0125), (0.0004, 0.0125)], "plastic", 18, tint=dim(green, 1.15))
    way = bend([(0.012, 0.0610), (0.034, 0.0475), (0.056, 0.0345), (0.0675, 0.0312), (0.078, 0.0300)], 2)  # the end of the tape
    for turn in (1, -1):
        p.add(np.vstack([np.c_[way[:, 0], np.full(len(way), y), way[:, 1] - 0.0003 * (turn < 0)] for y in (-0.0088, 0.0088)]), [(i, i + 1, len(way) + i + 1, len(way) + i)[::turn] for i in range(len(way) - 1)], "plastic", amber, smooth=True)
    for k in range(9):  # teeth
        y = -0.0108 + 0.0024 * k
        p.poly([(0.0685, y, 0.0290), (0.0712, y + 0.0012, 0.0318), (0.0685, y + 0.0024, 0.0290)], "chrome", (0.6, 0.6, 0.6, 0))


# --- What is on the tables
def hers(p: Mesh) -> None:
    """Front of the table is -y, the bed at its right; z 0 its top."""
    with at(p, (0.115, -0.13, 0), 16):  # the alarm clock
        p.bevel_box((-0.085, -0.05, 0), (0.085, 0.05, 0.062), 0.007, "walnut", (0.42, 0.34, 0.28, 0))
        quad(p, -0.07, 0.009, 0.07, 0.054, "plastic", srgb("#0c0a0a", "plastic"), -0.0505)
        with at(p, (-0.048, -0.0515, 0.018)):
            digits(p, "11:52", 0.027, "#ff1808", 3)
    with at(p, (-0.11, -0.325, 0), 24):  # her book, on its face
        for s in (-1, 1):
            p.poly([(0, -0.085, 0.034), (s * 0.112, -0.085, 0.003), (s * 0.112, 0.085, 0.003), (0, 0.085, 0.034)][::s], "paper", ink("#3a5a78"))
            p.poly([(0, -0.084, 0.030), (s * 0.106, -0.084, 0.0), (s * 0.106, -0.0841, 0.0045), (0, -0.0841, 0.034)][::s], "paper", PAPER)
        covered(p, "wares", "cover_love", 0.112, 0.17, lambda u, v: np.c_[0.112 * u, -0.085 + 0.17 * v, 0.0348 - 0.031 * u], 1, 1)
    with at(p, (0.075, -0.285, 0), -28):  # hand cream, squeezed from the middle, crimped at its end
        t = np.arange(14) / 14 * 2 * math.pi
        v = ((-0.047, 0.0128, 0.0118, 0.0128), (-0.044, 0.0142, 0.0128, 0.0135), (-0.02, 0.0165, 0.0112, 0.0120), (0.004, 0.0178, 0.0072, 0.0082), (0.024, 0.0192, 0.0088, 0.0094), (0.05, 0.0208, 0.0042, 0.0048), (0.060, 0.0212, 0.0010, 0.0016), (0.069, 0.0212, 0.0008, 0.0014))
        loops(p, [np.c_[w * np.cos(t), np.full(14, y), z + k * np.sin(t) * (1 + 0.1 * np.sin(t * 2 + y * 60))] for y, w, k, z in v][::-1], "plastic", [srgb("#c9b2a4", "plastic")] * 8, cap=True)
        with at(p, (0, -0.046, 0.0128), pitch=90):
            p.lathe([(0.0135, 0), (0.0138, 0.003), (0.0126, 0.017), (0.0112, 0.0185), (0.0004, 0.0187)], "plastic", 16, tint=srgb("#3a6a74", "plastic"))
        level(p, -0.013, 0.008, 0.013, 0.012, 0.0165, "paper", ink("#a8645c"))
    with at(p, (0.14, -0.345, 0.0005), 12):  # the watch that is pinned on, hanging by its bow
        p.lathe([(0.0150, 0), (0.0178, 0.0012), (0.0186, 0.0034), (0.0180, 0.0056), (0.0160, 0.0068), (0.0153, 0.0062)], "chrome", 24, tint=(0.62, 0.56, 0.42, 0))
        disc(p, (0, 0, 0.0061), 0.0156, "paper", PAPER, 24)
        for k in range(12):
            q = k * math.pi / 6
            p.poly([(0.0136 * math.cos(q + e) * r, 0.0136 * math.sin(q + e) * r, 0.00625) for e, r in ((-0.03, 0.86), (-0.03, 1.0), (0.03, 1.0), (0.03, 0.86))], "paper", ink("#141414"))
        for q, k in ((1.62, 0.0072), (2.25, 0.0112)):
            p.poly([(0.0006 * math.sin(q), -0.0006 * math.cos(q), 0.0064), (0.0006 * math.sin(q) + k * math.cos(q), -0.0006 * math.cos(q) + k * math.sin(q), 0.0064), (-0.0006 * math.sin(q) + k * math.cos(q), 0.0006 * math.cos(q) + k * math.sin(q), 0.0064), (-0.0006 * math.sin(q), 0.0006 * math.cos(q), 0.0064)], "paper", ink("#141414"))
        for k in range(3):  # three links up to its bow
            t = np.linspace(0, 2 * math.pi, 9)
            up = k % 2
            p.tube([(0.0024 * math.cos(q) * (1 - 0.6 * up), 0.0205 + 0.0042 * k + 0.0032 * math.sin(q), 0.003 + 0.0018 * math.cos(q) * up) for q in t], 0.0006, "chrome", 4, (0.62, 0.56, 0.42, 0), caps=False)
        p.bevel_box((-0.0165, 0.0322, 0.0002), (0.0165, 0.0384, 0.0044), 0.0018, "chrome", (0.62, 0.56, 0.42, 0))
    with at(p, (-0.165, -0.13, 0)):  # water, half drunk
        p.lathe([(0.0225, 0.008), (0.0262, 0.047), (0.0258, 0.0478), (0.0004, 0.0475)], "ice", 20, tint=(0.5, 0.53, 0.52, 0))
        if p.clear([(0.0225, 0.0), (0.0245, 0.002), (0.0305, 0.088), (0.0298, 0.0895), (0.0288, 0.0885), (0.0232, 0.009)], 20):
            p.lathe([(0.0303, 0.0872), (0.0305, 0.0886), (0.0298, 0.0896), (0.0290, 0.0886)], "ice", 20, tint=(0.8, 0.82, 0.8, 0))
            p.lathe([(0.0225, 0.0), (0.0243, 0.0015), (0.0246, 0.004)], "ice", 20, tint=(0.7, 0.72, 0.7, 0))
        else:
            p.lathe([(0.024, 0), (0.0305, 0.088), (0.0288, 0.0885)], "ice", 20, tint=(0.75, 0.78, 0.74, 0))


def his(p: Mesh) -> None:
    """A paper for people who mend things, its corner turned up, his torch on it, and what was in his pockets."""
    with at(p, (0.0, -0.315, 0), 7):
        w, h = 0.19, 0.247
        lies = lambda x, y: 0.0066 + 0.012 * np.clip((x / w * 2 - y / h * 2 - 1.2) / 0.8, 0, 1) ** 1.6 + 0.0011 * np.sin(x * 40 + y * 12) * (np.abs(x) > 0.05)
        p.box((-w / 2, -h / 2, 0), (w / 2, h / 2, 0.0048), "paper", (0.62, 0.6, 0.54, 0), skip="b")
        covered(p, "wares", "mag_radio", w, h, lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * h, lies((u - 0.5) * w, (v - 0.5) * h)], 7, 7)
        with at(p, (0.028, -0.02, 0.0070), 58):
            black, steel = srgb("#23262c", "metal"), (0.7, 0.7, 0.66, 0)
            with at(p, (0, -0.075, 0.0172), pitch=-90):  # along y, its lens away from the bed
                p.lathe([(0.0004, -0.0052), (0.0105, -0.0048), (0.0132, -0.003), (0.0140, 0.0), (0.0140, 0.012), (0.0134, 0.014)], "metal", 18, tint=black)
                a, k = np.arange(36) / 36 * 2 * math.pi, np.arange(36) % 2
                loops(p, [np.c_[(0.0142 - 0.0007 * k) * np.cos(a), (0.0142 - 0.0007 * k) * np.sin(a), np.full(36, z)] for z in (0.014, 0.078)], "metal", black, smooth=False)  # its grip, ribbed
                p.lathe([(0.0136, 0.078), (0.0140, 0.080), (0.0142, 0.096), (0.0168, 0.112), (0.0172, 0.136), (0.0166, 0.139), (0.0150, 0.139), (0.0145, 0.1365)], "metal", 18, tint=black)
                p.lathe([(0.0147, 0.1366), (0.0095, 0.1300), (0.0040, 0.1270), (0.0004, 0.1268)], "chrome", 18, tint=steel)
                p.lathe([(0.0022, 0.1268), (0.0024, 0.131), (0.0004, 0.1332)], "ice", 8)
            p.bevel_box((-0.0032, 0.014, 0.0305), (0.0032, 0.028, 0.0338), 0.0014, "rubber", srgb("#7a2018", "rubber"))
    for x, y, z, c, r in ((-0.094, -0.165, 0, 0, 0.0121), (-0.067, -0.172, 0, 1, 0.0095), (-0.082, -0.160, 0.0018, 0, 0.0106), (0.094, -0.158, 0, 1, 0.0095)):
        tint = srgb(("#a8a8a4", "#8a4a28")[c], "metal")
        p.lathe([(r, 0.0002), (r, 0.0016), (r * 0.94, 0.0019), (r * 0.90, 0.00165), (0.0003, 0.00165)], "metal", 20, (x, y, z), tint)
        with at(p, (x, y, z + 0.0017), x * 900):  # somebody's head on it
            p.poly([(r * a, r * b, 0) for a, b in ((-0.42, -0.6), (0.38, -0.6), (0.18, -0.25), (0.36, -0.05), (0.42, 0.12), (0.34, 0.45), (0.05, 0.62), (-0.3, 0.5), (-0.42, 0.15), (-0.25, -0.2))], "metal", dim(tint, 1.35))


def chest(p: Mesh) -> None:
    """Back at y 0, 1.04 wide, 0.84 high, six drawers; one was left in a hurry."""
    w, d, h = 0.52, 0.42, 0.84
    p.box((-w, -d + 0.004, 0.05), (w, 0, h - 0.026), "walnut", WOOD, skip="kbtf")
    p.bevel_box((-w - 0.02, -d - 0.022, h - 0.026), (w + 0.02, 0, h), 0.008, "walnut", dim(WOOD, 1.08))
    for x_, long, z_, y_ in ((-0.30, 0.17, h - 0.0036, -d - 0.0187), (0.12, 0.10, h - 0.0036, -d - 0.0187), (0.41, 0.06, h - 0.0036, -d - 0.0187)):  # rubbed bare along its front edge, where one leans
        t = np.linspace(-1, 1, 9)
        k = 0.0032 * np.sqrt(np.clip(1 - t**2, 0, 1)) * (0.75 + 0.25 * np.sin(t * 9 + x_ * 20))
        p.add(np.vstack([np.c_[x_ + t * long / 2, y_ - s * k * 0.707 - 0.0004, z_ + s * k * 0.707 + 0.0004] for s in (1, -1)]), [(9 + i, 10 + i, i + 1, i) for i in range(8)], "walnut", dim(WOOD, 2.1), smooth=True)
    p.bevel_box((-w - 0.008, -d - 0.01, 0.045), (w + 0.008, 0, 0.075), 0.005, "walnut", dim(WOOD, 1.02))
    for s in (-1, 1):  # bracket feet
        a, b = sorted((s * (w + 0.004), s * (w - 0.07)))
        p.box((a, -d - 0.006, 0), (b, -d + 0.02, 0.046), "walnut", dim(WOOD, 0.85), skip="bt")
    p.box((-w + 0.07, -d + 0.03, 0), (w - 0.07, -d + 0.04, 0.05), "walnut", dim(WOOD, 0.2), skip="bktlr")
    cols, rows = (-w, -w + 0.022, -0.011, 0.011, w - 0.022, w), (0.075, 0.095, 0.325, 0.341, 0.571, 0.587, 0.806, h - 0.026)
    for k in (0, 2, 4):
        quad(p, cols[k], rows[0], cols[k + 1], rows[-1], "walnut", WOOD, -d)
    for i in (1, 3):
        for k in (0, 2, 4, 6):
            quad(p, cols[i], rows[k], cols[i + 1], rows[k + 1], "walnut", WOOD, -d)
    for j in range(3):
        for i in (0, 1):
            x0, x1, z0, z1 = cols[1 + 2 * i], cols[2 + 2 * i], rows[1 + 2 * j], rows[2 + 2 * j]
            pull = 0.135 if (i, j) == (0, 2) else 0.012 if (i, j) == (1, 1) else 0
            y = -d - pull
            if pull:
                quad(p, x0, z0, x1, z1, "walnut", (0.02, 0.015, 0.01, 0), -d - 0.0004)
            front(p, x0, z0, x1, z1, y, "walnut", dim(WOOD, 1.1), field=True) if not pull else open_front(p, x0, z0, x1, z1, y)
            for x in (x0 + 0.13, x1 - 0.13):
                knob(p, x, y - 0.0125, (z0 + z1) / 2, 0.0165)
            if pull > 0.1:
                for x in (x0 + 0.008, x1 - 0.016):
                    p.box((x, y + 0.008, z0 + 0.012), (x + 0.008, -d, z1 - 0.03), "oak", (0.4, 0.32, 0.25, 0), skip="kb")
                in_drawer(p, x0, x1, y, -d, z1)


def in_drawer(p: Mesh, x0: float, x1: float, y: float, back: float, top: float) -> None:
    """Hers, folded in piles as she was taught, and dug through on her way out: one stocking still hangs over the front. y: the front's middle, back: where the chest begins, top: the opening's upper edge."""
    y0, y1, z = y + 0.014, back + 0.05, top - 0.092
    level(p, x0 + 0.012, y0 - 0.002, x1 - 0.012, back, z, "oak", (0.2, 0.16, 0.12, 0))
    far = y1 - y0
    for x, wide, pile in ((x0 + 0.090, 0.142, ((4, 0.0072, "#a9b7c4", -2.0), (4, 0.0080, "#d2ccbf", 1.5))), (x1 - 0.088, 0.138, ((4, 0.0070, "#d8d3c6", -1.0), (3, 0.0076, "#8d9a86", 3.0)))):
        up = z + 0.0005
        for k, (leaves, thick, hue, yaw) in enumerate(pile):  # each with its round fold to the front
            deep = far - 0.010 - 0.005 * k
            with at(p, (x + 0.003 * (-1) ** k, y0 + 0.006 + deep / 2 + 0.002 * k, up), yaw):
                up += laundered(p, wide - 0.004 * k, deep, leaves, thick, "cloth_plain", srgb(hue, "cloth_plain"), seed=k + round((x + 1) * 90), hem=k == 1, buried=k == 0) * 0.97
        if x > (x0 + x1) / 2:  # and on the right the stockings and socks, each pair rolled into itself
            for dx, dy, hue, yaw, r in ((-0.036, 0.034, "#a07c64", 14, 0.0235), (0.030, 0.030, "#33363f", -24, 0.0255), (0.012, 0.083, "#c9bfae", 62, 0.025)):
                with at(p, (x + dx, y0 + dy, up + r * 0.8), yaw):
                    rolled_pair(p, r, srgb(hue, "wool" if r > 0.024 else "cloth_plain"), "wool" if r > 0.024 else "cloth_plain")
    # Between them the slip she did not take, in a heap, one strap over the edge
    silk, mid = srgb("#c3a18f", "cloth_plain"), (x0 + x1) / 2 - 0.002
    u, v = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(0, 1, 13))
    turn = np.arctan2(v * 0.13 + 0.03, u * 0.083 + 0.055)  # folds that run together where the strap pulls
    heap = 0.047 * (1 - np.abs(u) ** 3) * (0.72 + 0.28 * np.sin(v * 3.0)) + (0.0085 * (1 - np.abs(np.sin(turn * 5.2 + 0.6)) ** 0.7) + 0.0042 * np.sin(turn * 17 + v * 3) + 0.004 * np.sin(u * 7 + v * 5)) * (1 - u**4)
    p.add(np.stack([mid + u * 0.083 + 0.006 * np.sin(v * 9), y0 + 0.004 + v * (far + 0.02), z + 0.002 + heap], -1).reshape(-1, 3), [(j * 21 + i, j * 21 + i + 1, (j + 1) * 21 + i + 1, (j + 1) * 21 + i) for j in range(12) for i in range(20)], "cloth_plain", silk, np.stack([u * 0.1, v * 0.13], -1).reshape(-1, 2), True)
    front_, edge = y - 0.0065, top - 0.003  # the drawer's front: its outer face, its upper edge
    x = mid - 0.052
    way = bend([(x + 0.03, y0 + 0.045, z + 0.055), (x + 0.012, y0 + 0.018, edge - 0.004), (x + 0.004, y + 0.008, edge + 0.0028), (x, front_ - 0.0022, edge + 0.0012), (x - 0.002, front_ - 0.004, edge - 0.020), (x - 0.004, front_ - 0.0028, edge - 0.055), (x + 0.004, front_ - 0.0026, edge - 0.076), (x + 0.014, front_ - 0.0030, edge - 0.060), (x + 0.017, front_ - 0.0042, edge - 0.022), (x + 0.018, front_ - 0.0024, edge + 0.0012), (x + 0.020, y + 0.008, edge + 0.0030), (x + 0.028, y0 + 0.020, edge - 0.006), (x + 0.045, y0 + 0.04, z + 0.056)], 3)
    flattened(p, way, (1.0, 0, 0), 0.0042, 0.0007, "cloth_plain", dim(silk, 1.15), n=6, creased=0)
    p.box((x - 0.0085, front_ - 0.0052, edge - 0.036), (x + 0.0035, front_ - 0.0034, edge - 0.031), "chrome", srgb("#b08a50", "chrome"))
    # The stocking: over the edge in one soft bend, clear of the wood, down its face to the darker heel and toe
    x = mid + 0.020
    pts = [(x - 0.045, y0 + 0.075, z + 0.058, 0.030, 0.0040), (x - 0.026, y0 + 0.040, z + 0.066, 0.031, 0.0040), (x - 0.010, y0 + 0.010, edge + 0.0070, 0.0235, 0.0042), (x - 0.002, y + 0.004, edge + 0.0118, 0.0200, 0.0042), (x + 0.001, front_ - 0.0075, edge + 0.0060, 0.0190, 0.0040), (x + 0.003, front_ - 0.0110, edge - 0.014, 0.0215, 0.0036),
           (x + 0.007, front_ - 0.0080, edge - 0.050, 0.0265, 0.0027), (x + 0.004, front_ - 0.0064, edge - 0.095, 0.0285, 0.0024), (x - 0.001, front_ - 0.0062, edge - 0.140, 0.0225, 0.0024), (x + 0.001, front_ - 0.0066, edge - 0.170, 0.0185, 0.0028), (x + 0.003, front_ - 0.0072, edge - 0.192, 0.0245, 0.0030), (x + 0.013, front_ - 0.0074, edge - 0.210, 0.0260, 0.0030),
           (x + 0.031, front_ - 0.0078, edge - 0.229, 0.0205, 0.0028), (x + 0.050, front_ - 0.0082, edge - 0.249, 0.0225, 0.0028), (x + 0.064, front_ - 0.0086, edge - 0.268, 0.0185, 0.0028), (x + 0.072, front_ - 0.0088, edge - 0.279, 0.0100, 0.0022)]
    q = bend(pts, 3)
    tan, worked, s = srgb("#b98d72", "cloth_plain"), srgb("#8a5f48", "cloth_plain"), np.linspace(0, len(pts) - 1, len(q))
    dark = np.clip((s - 13.2) / 0.5, 0, 1) + np.exp(-(((s - 10.4) / 0.75) ** 4))
    tint = np.c_[np.array(tan[:3]) * (1 - dark[:, None]) + np.array(worked[:3]) * dark[:, None], 0 * s]
    flattened(p, q[:, :3], (1.0, 0, 0), q[:, 3], q[:, 4], "cloth_plain", tint, n=20, creased=1.15, seed=1.3)


def rolled_pair(p: Mesh, r: float, tint: Tint, mat: str) -> None:
    """A pair of socks, one rolled up in the other's cuff: longer (x) than thick, the cuff's edge round one end and the roll's turns to be seen in it. Middle at the origin."""
    a = np.arange(14) / 14 * 2 * math.pi
    ring = lambda x, k, dz=0.0: np.c_[np.full(14, x * r), k * r * np.cos(a) * (1 + 0.05 * np.sin(a * 3 + x)), k * r * 0.86 * np.sin(a) + dz * r]
    loops(p, [ring(x, k) for x, k in ((1.42, 0.22), (1.36, 0.55), (1.15, 0.86), (0.7, 1.0), (-0.15, 1.02), (-0.22, 1.06), (-0.85, 1.0), (-1.2, 0.86), (-1.33, 0.7), (-1.08, 0.5), (-1.2, 0.34), (-1.1, 0.2))][::-1], mat, [dim(tint, k) for k in (0.45, 0.8, 0.5, 0.95, 1, 1, 1.02, 0.6, 1, 1, 0.97, 0.9)], cap=True, round_=True)


def open_front(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float) -> None:
    """A drawer's front that has come out of its opening: one sees its edges."""
    p.bevel_box((x0 + 0.003, y - 0.0065, z0 + 0.003), (x1 - 0.003, y + 0.012, z1 - 0.003), 0.0025, "walnut", dim(WOOD, 1.1))
    m, t = 0.036, dim(WOOD, 1.1)
    for g, h, k in ((0.0, 0.0069, 0.42), (0.005, 0.0072, 1.0)):
        quad(p, x0 + m + g, z0 + m + g, x1 - m - g, z1 - m - g, "walnut", dim(t, k), y - h)
    quad(p, x0 + m + 0.019, z0 + m + 0.019, x1 - m - 0.019, z1 - m - 0.019, "walnut", dim(t, 1.05), y - 0.0076)


def mirror(p: Mesh, w: float, h: float) -> None:
    """Arched, in a gilt frame, its foot on z 0 and its back at y 0."""
    arch = lambda q: [(q, q), (w - q, q), *[(w / 2 + (w / 2 - q) * math.cos(t), h - w * 0.28 + (w * 0.28 - q) * math.sin(t)) for t in np.linspace(0, math.pi, 27)]]
    gilt = srgb("#9a7a3c", "metal")
    loops = [np.array([(x - w / 2, y, z) for x, z in arch(q)]) for q, y in ((0, 0.0), (0.004, -0.024), (0.018, -0.03), (0.036, -0.014))]
    n = len(loops[0])
    for k, m in ((0, 0.8), (1, 1.25), (2, 0.85)):
        p.add(np.vstack(loops[k : k + 2]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "metal", dim(gilt, m), smooth=True)
    mid = loops[3].mean(0)
    p.add(np.vstack([loops[3], mid + (loops[3] - mid) * 0.9]), [*[(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], tuple(range(n, 2 * n))], "chrome", np.array([(0.62, 0.58, 0.5, 0)] * n + [(0.94, 0.95, 0.95, 0)] * n))


GOLD_: Tint = srgb("#b08a40", "chrome")


def on_chest(p: Mesh) -> None:
    """z 0 its top, front -y; mirror behind."""
    # A runner of crochet, three rounds deep and six long, so that no round is cut through; it has crept into two low waves
    wave = lambda x: 0.0016 + 0.0022 * np.exp(-(((x + 0.118) / 0.012) ** 2)) + 0.0018 * np.exp(-(((x - 0.13) / 0.014) ** 2))
    xs = np.array([-0.36, -0.142, -0.130, -0.118, -0.106, 0.1, 0.116, 0.13, 0.144, 0.16, 0.36])
    q = np.array([(x, y, float(wave(x))) for y in (-0.36, -0.12) for x in xs])
    p.add(q, [(i, i + 1, 12 + i, 11 + i) for i in range(10)], "lace", PLAIN, q[:, :2])
    with at(p, (-0.265, -0.185, 0.0022), 14):
        jewels(p)
    with at(p, (0.035, -0.305, 0.0028), 66):
        hairbrush(p)
    with at(p, (0.275, -0.322, 0.0028), -11):
        comb(p)
    with at(p, (-0.055, -0.165, 0.0022), -18):
        atomizer(p)
    with at(p, (0.065, -0.185, 0.0022)):  # cold cream, its lid ribbed for wet hands
        pot, cap = (0.62, 0.59, 0.55, 0), srgb("#b98a84", "plastic")
        p.lathe([(0.027, 0), (0.0295, 0.002), (0.0305, 0.006), (0.0305, 0.026), (0.029, 0.031), (0.0262, 0.0335)], "enamel", 24, tint=pot)
        a = np.arange(48) / 48 * 2 * math.pi
        rib = lambda r, z, k: np.c_[(r - k * (np.arange(48) % 2)) * np.cos(a), (r - k * (np.arange(48) % 2)) * np.sin(a), np.full(48, z)]
        loops(p, [rib(0.0305, 0.0335, 0.0007), rib(0.0312, 0.0350, 0.0009), rib(0.0312, 0.0465, 0.0009), rib(0.0300, 0.0485, 0.0)], "plastic", cap, smooth=False)
        p.lathe([(0.0300, 0.0485), (0.0285, 0.0494), (0.0272, 0.0488), (0.0262, 0.0492), (0.0004, 0.0496)], "plastic", 24, tint=dim(cap, 1.1))
    for x, y, yaw, w, h, kind, frame in ((0.40, -0.13, -20, 0.16, 0.2, "four", 0), (0.25, -0.10, -8, 0.12, 0.16, "nurse", 1), (0.33, -0.25, -24, 0.09, 0.11, "school2", 1)):
        with at(p, (x, y, 0.0022), yaw):
            photo(p, w, h, kind, "metal" if frame else "walnut", srgb("#a8843c", "metal") if frame else PLAIN, 0.012, 0.0 if w < 0.1 else 0.008, stand=True)


def jewels(p: Mesh) -> None:
    """The jewellery box, open: a mirror in its lid, a roll of velvet for rings, two fields, and her pearls put down in haste, half in and half out."""
    a, b, c, t = 0.108, 0.072, 0.056, 0.006
    wood, velvet = (0.42, 0.24, 0.19, 0), srgb("#6a1c2a", "cloth_plain")
    ring = lambda s, z, r=0.007: raise_(oblong(-a + s, -b + s, a - s, b - s, max(r - s, 0.0015), 3), z)
    loops(p, [ring(-0.003, 0), ring(-0.004, 0.002), ring(-0.004, 0.006), ring(-0.001, 0.009), ring(0, 0.011), ring(0, c - 0.0015), ring(0.0012, c), ring(t - 0.0008, c), ring(t, c - 0.001)], "walnut", [dim(wood, k) for k in (0.7, 0.9, 1.0, 0.9, 1, 1.05, 1.25, 1.2, 1.0)])
    floor = c - 0.024
    loops(p, [ring(t, c - 0.001), ring(t + 0.0004, floor + 0.004), ring(t + 0.004, floor)], "cloth_plain", [dim(velvet, 0.8), dim(velvet, 0.7), velvet], cap=True)
    for (x0, y0), (x1, y1) in (((0.012, -b + t), (0.012, b - t)), ((-a + t, 0.018), (0.009, 0.018))):  # partitions, covered in the same stuff
        q = np.array([(x0, y0), (x1, y1)])
        d = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0]) * 0.0022
        n = np.array([-d[1], d[0]])
        prof = ((1, 0.0), (1, 0.0165), (0.6, 0.0182), (-0.6, 0.0182), (-1, 0.0165), (-1, 0.0))
        p.add(np.array([(*(e + n * k), floor + z) for e in q for k, z in prof]), [(i, 6 + i, 7 + i, i + 1) for i in range(5)], "cloth_plain", dim(velvet, 1.15), smooth=True)
    for k in range(5):  # rolls for rings, and three rings between them
        y = -b + 0.0165 + 0.0125 * k
        p.tube([(-a + t + 0.001, y, floor + 0.0055), (0.0095, y, floor + 0.0055)], 0.0061, "cloth_plain", 10, dim(velvet, 1.1), caps=False)
    for x, k, stone in ((-0.078, 1, "#d8dce0"), (-0.045, 2, "#2f5a4a"), (-0.020, 0, "#b08a40")):
        with at(p, (x, -b + 0.0228 + 0.0125 * k, floor + 0.0085)):
            t_ = np.linspace(-0.4, math.pi + 0.4, 13)
            p.tube([(0.0088 * math.cos(q), 0, 0.0088 * math.sin(q)) for q in t_], 0.0009, "chrome", 6, GOLD_, caps=False)
            p.lathe([(0.0016, 0.0088), (0.0030, 0.0112), (0.0021, 0.0126), (0.0003, 0.0128)], "glaze", 8, tint=srgb(stone, "glaze"))
    for x, y, yaw in ((-0.082, 0.042, 10), (-0.058, 0.050, 60)):  # clips for the ears
        with at(p, (x, y, floor + 0.0026), yaw):
            p.lathe([(0.0082, -0.002), (0.0088, 0.0), (0.0075, 0.0026), (0.0052, 0.0030), (0.0046, 0.0052), (0.0004, 0.0066)], "chrome", 16, tint=GOLD_)
    links = [(-0.02, 0.03, floor + 0.002), (-0.028, 0.045, floor + 0.002), (-0.012, 0.055, floor + 0.0022), (0.001, 0.045, floor + 0.002), (-0.006, 0.033, floor + 0.0024), (-0.022, 0.052, floor + 0.0036)]
    p.tube(bend(links, 5), 0.0009, "chrome", 5, GOLD_, caps=False)
    with at(p, (0, b, c), pitch=-103):  # the lid, open against its two hinges
        lid = lambda s, z: raise_(oblong(-a + s, -2 * b + s, a - s, -s, max(0.007 - s, 0.0015), 3), z)
        loops(p, [lid(t, 0.004), lid(t, 0.0), lid(0.0012, 0), lid(0, 0.0012), lid(0, 0.0135), lid(0.002, 0.0165), lid(0.006, 0.0180)], "walnut", [dim(wood, k) for k in (0.8, 1.1, 1.25, 1.05, 1, 1.1, 1.15)], cap=True)
        loops(p, [lid(t, 0.004), lid(t + 0.010, 0.0034)][::-1], "cloth_plain", [velvet, dim(velvet, 0.8)])
        loops(p, [lid(t + 0.0095, 0.0031), lid(t + 0.0118, 0.0025), lid(t + 0.05, 0.0025)][::-1], "chrome", [(0.88, 0.89, 0.89, 0), (0.88, 0.89, 0.89, 0), (0.5, 0.5, 0.5, 0)], smooth=False)
        q = lid(t + 0.049, 0.0025)
        p.poly([tuple(v) for v in q[::-1]], "chrome", (0.88, 0.89, 0.89, 0))
    for s in (-1, 1):
        p.tube([(s * 0.062 - 0.011, b + 0.0016, c + 0.0006), (s * 0.062 + 0.011, b + 0.0016, c + 0.0006)], 0.0024, "chrome", 8, GOLD_)
    p.box((-0.007, -b - 0.0016, c - 0.016), (0.007, -b, c - 0.004), "chrome", GOLD_, skip="k")
    # Pearls: out of the right hand field, over the rim, down the front, and in a loop on the crochet
    r = 0.0040
    way = bend([(0.036, 0.040, floor + r), (0.070, 0.044, floor + r), (0.086, 0.016, floor + r), (0.062, -0.012, floor + r), (0.044, -0.040, floor + 0.007), (0.043, -0.058, floor + 0.017), (0.042, -b + 0.003, c + r + 0.0004), (0.041, -b - 0.0045, c - 0.0030), (0.040, -b - 0.0052, 0.030), (0.039, -b - 0.0085, 0.010), (0.036, -b - 0.017, r + 0.0006), (0.022, -b - 0.036, r), (0.034, -b - 0.054, r), (0.060, -b - 0.050, r), (0.072, -b - 0.030, r), (0.090, -b - 0.022, r)], 4)
    beads(p, way, r, "enamel", (0.70, 0.66, 0.58, 0), 7, 4)


def hairbrush(p: Mesh) -> None:
    """On its back, its handle to -y: a paddle of cherry wood, a red rubber cushion, bristles in rows, a few worn away."""
    wood = (0.46, 0.27, 0.20, 0)
    rows = ((0.052, 0.006), (0.048, 0.017), (0.036, 0.0265), (0.016, 0.0315), (-0.006, 0.030), (-0.024, 0.021), (-0.038, 0.0115), (-0.056, 0.0085), (-0.085, 0.0092), (-0.115, 0.0106), (-0.138, 0.0100), (-0.150, 0.0062), (-0.153, 0.0018))
    q = bend([(y, w, 0.0105 - 0.004 * (y < -0.03), 0.0052 if y > -0.03 else 0.0058) for y, w in rows], 2)
    a = np.arange(14) / 14 * 2 * math.pi
    loops(p, [np.c_[w * np.cos(a), np.full(14, y), h + e * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7 - 0.0004] for y, w, h, e in q[::-1]][::-1], "walnut", wood, cap=True, first=True, round_=True)
    oval = lambda k, z: np.c_[0.0245 * k * np.cos(a), 0.010 + 0.0335 * k * np.sin(a), np.full(14, z)]
    loops(p, [oval(1, 0.0148), oval(0.97, 0.0168), oval(0.8, 0.0186), oval(0.4, 0.0196)], "rubber", srgb("#8a3a34", "rubber"), cap=True)
    rng = np.random.default_rng(4)
    for i in range(-4, 5):
        for j in range(-6, 7):
            x, y = i * 0.0049 + 0.00245 * (j % 2), j * 0.0046
            if (x / 0.0215) ** 2 + (y / 0.0295) ** 2 < 1 and rng.random() < 0.93:
                z = 0.0194 - 5.5 * (x * x + y * y * 0.5)
                p.tube([(x, 0.010 + y, z), (x * 1.18 + float(rng.uniform(-0.0006, 0.0006)), 0.010 + y * 1.16, z + 0.0135)], [0.0006, 0.0004], "plastic", 3, srgb("#1a1614", "plastic"), caps=False)


def comb(p: Mesh) -> None:
    """Of tortoiseshell, lying flat: a spine that is higher in its middle, two end teeth, fine teeth to the left and wide ones to the right."""
    horn, long, th = srgb("#5a3018", "plastic"), 0.155, 0.0032
    n = 15
    x = np.linspace(-long / 2, long / 2, n)
    back, low = 0.0135 + 0.0035 * np.cos(x / long * math.pi) - 0.006 * (np.abs(x) > long * 0.499), np.full(n, 0.0)
    rows = [np.c_[x, y, np.full(n, z)] for y, z in ((low, 0.0), (low, th), (back - 0.0014, th), (back, th * 0.7), (back, th * 0.3), (back - 0.0014, 0))]
    p.add(np.vstack(rows), [(r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i)[:: 1] for r in range(5) for i in range(n - 1)], "plastic", horn, smooth=True)
    for e, s in ((0, 1), (n - 1, -1)):
        p.poly([tuple(r[e]) for r in rows][::s], "plastic", horn)
    at_ = -long / 2 + 0.0022
    k = 0
    while at_ < long / 2 - 0.001:
        fine = at_ < 0.0
        w, gap = (0.0011, 0.0012) if fine else (0.0017, 0.0021)
        if k == 0 or at_ + 2 * w + gap > long / 2 - 0.001:
            w *= 1.7
        if k != 17:  # one is gone
            tip = -0.0235 + 0.0015 * (abs(at_) > long * 0.45)
            v = np.array([(at_ - w, 0.001, 0.0002), (at_ + w, 0.001, 0.0002), (at_ + w, 0.001, th - 0.0002), (at_ - w, 0.001, th - 0.0002), (at_ - w * 0.35, tip, th * 0.35), (at_ + w * 0.35, tip, th * 0.35), (at_ + w * 0.35, tip, th * 0.65), (at_ - w * 0.35, tip, th * 0.65)])
            p.add(v, [(3, 7, 6, 2), (0, 3, 7, 4)[::-1], (1, 5, 6, 2), (4, 5, 6, 7)[::-1]], "plastic", horn)
        at_ += w + gap + (0.0011 if fine else 0.0017)
        k += 1


def atomizer(p: Mesh) -> None:
    """Scent: a cut bottle with some left in it, a gilt collar, a tube to a bulb in a net of silk with its tassel."""
    n = 16
    a = np.arange(n) / n * 2 * math.pi
    ring = lambda r, z: np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]
    juice, body_ = (1.0, 0.55, 0.16, 0), ((0.022, 0.0), (0.0245, 0.002), (0.031, 0.013), (0.031, 0.027), (0.022, 0.040), (0.0105, 0.0465), (0.0095, 0.052))
    loops(p, [ring(r - 0.0022, z + 0.003) for r, z in body_[:4]], "glaze", [dim(juice, 0.5), dim(juice, 0.6), juice, dim(juice, 1.1)], smooth=False, cap=True)
    if not p.clear([(r, z) for r, z in body_], n):
        loops(p, [ring(r, z) for r, z in body_], "ice", (0.6, 0.6, 0.6, 0), smooth=False)
    p.lathe([(0.0105, 0.0515), (0.0112, 0.0525), (0.0112, 0.0600), (0.0098, 0.0612), (0.0070, 0.0625), (0.0066, 0.0700), (0.0080, 0.0715), (0.0074, 0.0760), (0.0004, 0.0775)], "chrome", 16, tint=GOLD_)
    p.tube([(-0.006, 0, 0.0712), (-0.0135, 0, 0.0712)], [0.0030, 0.0022], "chrome", 10, GOLD_)
    rose = srgb("#8a3040", "cloth_plain")
    p.tube(bend([(0.006, 0, 0.0708), (0.018, 0.001, 0.0718), (0.032, 0.004, 0.064), (0.040, 0.008, 0.044), (0.047, 0.012, 0.0265)], 3), 0.0026, "cloth_plain", 8, dim(rose, 0.8), caps=False)
    with at(p, (0.056, 0.0165, 0.0150), 26, roll=62):  # it lies on the crochet
        p.lathe([(0.0032, 0.0245), (0.0058, 0.0205), (0.0115, 0.0135), (0.0148, 0.0030), (0.0142, -0.0060), (0.0095, -0.0130), (0.0030, -0.0155)][::-1], "cloth_plain", 16, tint=rose)
        for k in range(8):  # the net
            q = k * math.pi / 4
            p.tube([((r + 0.0003) * math.cos(q + z * 28), (r + 0.0003) * math.sin(q + z * 28), z) for r, z in ((0.0058, 0.0205), (0.0115, 0.0135), (0.0148, 0.0030), (0.0142, -0.0060), (0.0095, -0.0130))], 0.0006, "cloth_plain", 3, dim(rose, 1.7), caps=False)
        for k in range(9):
            q = k * 0.698
            p.tube([(0.0012 * math.cos(q), 0.0012 * math.sin(q), -0.0150), (0.0030 * math.cos(q), 0.0030 * math.sin(q), -0.0215), (0.0046 * math.cos(q), 0.0046 * math.sin(q), -0.0310)], [0.0012, 0.0010, 0.0007], "cloth_plain", 4, dim(rose, 1.5), caps=False)


def yesterday(p: Mesh) -> None:
    """On the chair: his flannel shirt over its back, work trousers, the belt with his tools, where the seat is at 0.485."""
    check = lambda i, j: srgb(("#a02422", "#5a1a1a", "#1a1516")[i % 2 + j % 2], "cloth_plain")
    red = srgb("#6a1c1c", "cloth_plain")
    skin = over_chair(p, "cloth_plain", red, half=0.212, top=1.03, low=0.555, y=0.247, lean=0.15, thick=0.056, tone=check, n=24, even=14, seed=5, sleeves=0.44, cuff=dim(red, 0.8), checked=True)
    collar(p, skin, "cloth_plain", dim(red, 1.15))
    buttoned(p, skin, "cloth_plain", dim(red, 1.1), 2, 14)
    with at(p, (0.01, -0.02, 0.485), 6):  # work trousers folded in four, one leg slid off in front
        jeans = srgb("#34435a", "cloth_plain")
        pressed(p, 0.35, 0.28, 4, 0.0145, "cloth_plain", jeans, seed=3, wob=0.006, hem=dim(jeans, 0.85))
        seat = Mesh()
        puff(seat, (-0.24, -0.205, -0.06), (0.24, 0.2, 0.001), 0.022, "cloth_plain", PLAIN, 0.004, 2)
        x, rest = lay(lambda u, v: np.c_[-0.155 + 0.15 * u, -0.10 - 0.44 * (1 - v), 0.011 + 0.002 * np.sin(u * 7)], 5, 11, bulk(seat), 1.0, lambda u, v: v > 0.92, floor=-0.48, seconds=1.2, stiff=0.3, thick=0.011, seed=2)
        show(p, x, rest, "cloth_plain", dim(jeans, 0.95), thick=0.012)
    with at(p, (0.06, -0.05, 0.545)):
        toolbelt(p)


def toolbelt(p: Mesh) -> None:
    """Of thick saddle leather, coiled on the folded trousers, z 0 what it lies on; along the front it runs over the seat's edge, and there its two pouches hang."""
    hide, thread = srgb("#7a4a26", "plastic"), srgb("#c9a878", "plastic")
    way = bend([(0.098, 0.052, 0.024), (0.045, 0.098, 0.024), (-0.040, 0.112, 0.024), (-0.125, 0.085, 0.024), (-0.170, 0.012, 0.024), (-0.140, -0.070, 0.022), (-0.075, -0.128, 0.008), (0.0, -0.166, -0.028), (0.065, -0.172, -0.038), (0.130, -0.171, -0.039), (0.166, -0.150, -0.036), (0.168, -0.104, -0.030), (0.150, -0.066, -0.018)], 3)
    d = np.gradient(way, axis=0)
    out = np.c_[-d[:, 1], d[:, 0], 0 * d[:, 0]] * -1
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    prof = ((-0.0225, 0.0014), (-0.0215, 0.0022), (0.0215, 0.0022), (0.0225, 0.0014), (0.0225, -0.0014), (0.0215, -0.0022), (-0.0215, -0.0022), (-0.0225, -0.0014))
    m = len(way)
    v = np.vstack([way + out * b + (0, 0, a) for a, b in prof])
    p.add(v, [(((k + 1) % 8) * m + i, k * m + i, k * m + i + 1, ((k + 1) % 8) * m + i + 1)[::-1] for k in range(8) for i in range(m - 1)], "plastic", np.repeat(np.array([dim(hide, k) for k in (0.95, 1.1, 1.1, 0.95, 0.75, 0.62, 0.62, 0.75)]), m, 0), smooth=True)
    for z in (-0.018, 0.018):  # sewn along both edges
        p.tube(way + out * 0.0024 + (0, 0, z), 0.0006, "plastic", 3, thread, caps=False)
    e, o = way[-1], out[-1]
    d = way[-1] - way[-2]
    d /= np.linalg.norm(d)
    q = [e + d * a + (0, 0, b) for a, b in ((0.002, -0.027), (0.036, -0.027), (0.036, 0.027), (0.002, 0.027), (0.002, -0.027))]  # the buckle, its tongue out
    p.tube(bend(q, 1), 0.0024, "chrome", 8, (0.5, 0.47, 0.4, 0), caps=False)
    p.tube([e + (0, 0, 0), e + d * 0.02 + o * 0.004, e + d * 0.041 + o * 0.007], 0.0017, "chrome", 6, (0.5, 0.47, 0.4, 0))
    for k, (x, yaw, wide, deep) in enumerate(((0.008, -3, 0.112, 0.052), (0.126, 4, 0.096, 0.046))):
        with at(p, (x, -0.1755, -0.016), yaw, pitch=-2):
            bag = lambda z, f, g, wide=wide, deep=deep: raise_(oblong(-wide / 2 * f, -deep * g, wide / 2 * f, 0.0, [0.018 * g, 0.004, 0.004, 0.018 * g], 4), z)
            loops(p, [bag(-0.138, 0.72, 0.42), bag(-0.134, 0.84, 0.66), bag(-0.12, 0.95, 0.88), bag(-0.075, 1.02, 1.04), bag(-0.03, 1.02, 1.03), bag(-0.004, 1.04, 1.10), bag(0.0, 1.03, 1.08), bag(-0.003, 0.97, 1.0), bag(-0.05, 0.94, 0.94)], "plastic", [dim(hide, q_) for q_ in (0.5, 0.7, 0.9, 1.05, 1.0, 1.1, 1.3, 0.55, 0.12)], cap=True, first=True)
            loops(p, [bag(-0.0405, 1.036, 1.055) + (0, -0.0006, 0), bag(-0.039, 1.05, 1.09) + (0, -0.0008, 0), bag(-0.028, 1.05, 1.09) + (0, -0.0008, 0), bag(-0.0265, 1.036, 1.055) + (0, -0.0006, 0)], "plastic", dim(hide, 0.72))
            for s in (-1, 1):
                with at(p, (s * wide * 0.36, -deep * 1.095, -0.0335), pitch=90):
                    p.lathe([(0.0052, 0), (0.0046, 0.0016), (0.0004, 0.0024)], "chrome", 12, tint=(0.52, 0.42, 0.28, 0))
            if k == 0:
                with at(p, (0.03, -0.024, -0.055), roll=13, pitch=6):  # hammer, head up
                    p.lathe([(0.0105, 0), (0.0115, 0.03), (0.0095, 0.09), (0.0085, 0.118)], "oak", 14, tint=(0.62, 0.5, 0.34, 0))
                    with at(p, (0, 0, 0.128), pitch=90):  # its axis along -y
                        p.lathe([(0.0004, 0.0405), (0.0112, 0.0402), (0.0122, 0.0385), (0.0122, 0.030), (0.0088, 0.025), (0.0092, 0.014)], "metal", 16, tint=(0.30, 0.30, 0.31, 0))
                    p.bevel_box((-0.0105, -0.016, 0.114), (0.0105, 0.016, 0.142), 0.004, "metal", (0.28, 0.28, 0.29, 0))
                    for s in (-1, 1):
                        p.tube(bend([(s * 0.005, 0.012, 0.13), (s * 0.0068, 0.030, 0.128), (s * 0.0085, 0.047, 0.118), (s * 0.0095, 0.058, 0.101)], 2), [0.0062, 0.0062, 0.0058, 0.0052, 0.0044, 0.0034, 0.002], "metal", 8, (0.28, 0.28, 0.29, 0))
                for x_, hue, tall, lean in ((-0.032, "#c04a18", 0.058, -6), (-0.008, "#d8b030", 0.046, 5)):
                    driver(p, x_, tall, lean, hue)
            else:
                for s in (-1, 1):  # pliers, handles up
                    p.tube(bend([(-0.012 + s * 0.004, -0.024, -0.05), (-0.012 + s * 0.012, -0.025, -0.01), (-0.012 + s * 0.0155, -0.027, 0.03), (-0.012 + s * 0.0115, -0.029, 0.066)], 3), [0.0052, 0.0056, 0.006, 0.0063, 0.0066, 0.0066, 0.0064, 0.0062, 0.006, 0.0052], "plastic", 10, srgb("#a81c1c", "plastic"))
                driver(p, 0.028, 0.05, 9, "#1c3a7a")
    with at(p, (-0.042, 0.005, -0.0005), 28):  # his rule, on the trousers within the belt
        case = srgb("#c9a020", "plastic")
        loops(p, [raise_(oblong(-0.034, -0.032, 0.034, 0.032, [0.006, 0.02, 0.02, 0.02], 4) * k, z) for k, z in ((0.95, 0), (1, 0.002), (1, 0.030), (0.96, 0.033))], "plastic", case, cap=True)
        p.lathe([(0.0165, 0.0330), (0.0165, 0.0338), (0.0150, 0.0342), (0.0004, 0.0342)], "chrome", 20, tint=(0.5, 0.5, 0.5, 0))
        p.box((0.030, -0.0395, 0.006), (0.0335, -0.0315, 0.028), "metal", srgb("#d8c040", "metal"))


def driver(p: Mesh, x: float, tall: float, lean: float, hue: str) -> None:
    """A screwdriver's handle looking out of a pouch: six flutes, a round end."""
    with at(p, (x, -0.024, -0.03), roll=lean):
        a = np.arange(18) / 18 * 2 * math.pi
        r = 0.0098 * (1 - 0.13 * np.cos(a * 6))
        ring = lambda k, z, f=1.0: np.c_[(r * f + 0.0098 * (1 - f)) * k * np.cos(a), (r * f + 0.0098 * (1 - f)) * k * np.sin(a), np.full(18, z)]
        loops(p, [ring(0.72, 0), ring(0.98, 0.012), ring(1.0, 0.03 + tall * 0.8), ring(0.98, 0.03 + tall * 0.93, 0.4), ring(0.7, 0.03 + tall * 0.99, 0), ring(0.3, 0.03 + tall * 1.02, 0)], "plastic", srgb(hue, "plastic"), cap=True)


def spirit_level(p: Mesh, long: float = 0.62) -> None:
    """Standing on its end, its face to -y."""
    p.box((-0.028, -0.024, 0), (0.028, 0, long), "paint", srgb("#c0941c"), skip="b")
    for z in (0.09, long / 2, long - 0.09):
        quad(p, -0.017, z - 0.022, 0.017, z + 0.022, "plastic", srgb("#22241c", "plastic"), -0.0245)
        quad(p, -0.006, z - 0.017, 0.006, z + 0.017, "plastic", srgb("#9ab820", "plastic"), -0.025)


def fill(p: Mesh, rng: Rng) -> None:
    """The closet: her dresses, his few shirts, and what the children must not find."""
    rail = -2.2
    hers_, his_ = ("#7a2a3a", "#3a5a6a", "#c9b48c", "#2c3a34", "#8a5a6a"), ("#c8c4b8", "#6a7a90", "#8a7a5a", "#3a3a44")
    y = 5.36
    for k, (long, arm, hue) in enumerate(zip((1.02, 0.86, 1.08), (0.5, 0.0, 0.2), hers_)):
        y += 0.155
        with at(p, (rail, y, 1.68), (-14, 10, -7, 13, -4)[k]):
            pair_of(p, 0.39, long, 0.07, "floral" if k == 2 else "cloth_plain", srgb(hue, "cloth_plain"), wide=0.80, seed=k + 11, nu=10, fine=1, waist=0.36, kind="dress", sleeves=((0.05, -0.02, arm + 0.06), (0.05, 0.02, arm + 0.04)) if arm else (), round_=0.044)
    for k, hue in enumerate(his_[:1]):  # his few, pushed to the dark end
        with at(p, (rail, 4.85 + 0.25 * k, 1.68), 7 * (-1) ** k):
            pair_of(p, 0.42, 0.62, 0.07, "cloth_plain", srgb(hue, "cloth_plain"), wide=0.70, seed=k + 21, nu=10, fine=1, kind="shirt", sleeves=((0.05, -0.02, 0.5),))
    with at(p, (rail - 0.01, 5.33, 1.605), -76):  # ties over one hanger, knotted for good
        p.tube([(-0.115, 0, 0), (0.135, 0, 0)], 0.003, "metal", 10)
        p.tube(bend([(-0.006, 0, 0.078), (0.01, 0, 0.094), (0.026, 0, 0.078), (0.012, 0, 0.05), (0.01, 0, 0.0)], 3), 0.0021, "metal", 6, caps=False)
        for k, hue in enumerate(("#7a1c22", "#2a3e6a", "#8a7a34")):
            x, low, dye = -0.075 + 0.062 * k, 0.62 - 0.06 * k, srgb(hue, "cloth_plain")
            z = np.array([-0.05, -0.02, 0.004, 0.0075, 0.004, -0.02, -0.055, -0.075, -0.16, -0.30, -low * 0.82, -low * 0.93, -low])
            y = np.array([0.012, 0.0085, 0.006, 0.0, -0.006, -0.0085, -0.010, -0.0105, -0.009, -0.0085, -0.008, -0.008, -0.008]) - 0.002 * k
            w = np.array([0.012, 0.012, 0.012, 0.0125, 0.013, 0.0125, 0.0115, 0.0165, 0.021, 0.0275, 0.0385, 0.0405, 0.0015])
            stripe = np.array([dim(dye, 1.3 if i_ % 2 == k % 2 else 0.95) for i_ in range(len(z))])
            flattened(p, np.c_[np.full(len(z), x), y, z], (1.0, 0.0, 0), w, 0.0022, "cloth_plain", stripe, n=8, creased=0.1, seed=k)
            p.lathe([(0.0085, -0.074), (0.0125, -0.066), (0.0150, -0.048), (0.0120, -0.043)], "cloth_plain", 10, (x, -0.0095 - 0.002 * k, 0), dim(dye, 1.05))
    # On the shelf
    with at(p, (-2.11, 5.90, 1.76), 8):
        p.lathe([(0.15, 0), (0.15, 0.13)], "paper", 32, tint=ink("#8a9a9c"))
        p.lathe([(0.156, 0.10), (0.156, 0.15), (0.0005, 0.151)], "paper", 32, tint=ink("#c8b8a0"))
        p.box((-0.158, -0.012, 0.10), (0.158, 0.012, 0.1525), "cloth_plain", srgb("#7a2a3a", "cloth_plain"), skip="b")
        with at(p, (0.01, 0.0, 0.153), -14):
            p.lathe([(0.115, 0), (0.12, 0.086), (0.12, 0.115), (0.0005, 0.116)], "paper", 28, tint=ink("#9a5a5e"))
    with at(p, (-2.1, 5.45, 1.76), 90):  # a suitcase nobody has used this year
        soft(p, (-0.24, -0.18, 0), (0.24, 0.18, 0.15), 0.02, "plastic", srgb("#5a4630", "plastic"), "b")
        p.tube([(-0.05, 0.18, 0.075), (-0.04, 0.205, 0.075), (0.04, 0.205, 0.075), (0.05, 0.18, 0.075)], 0.007, "plastic", 4, srgb("#2a1c12", "plastic"), caps=False)
        for s in (-1, 1):
            p.box((s * 0.16 - 0.015, 0.178, 0.06), (s * 0.16 + 0.015, 0.186, 0.1), "chrome", srgb("#b08a40", "chrome"), skip="f")
    # Shoes
    for z in (0.10, 0.27):
        for x in (-2.44, -2.26):
            p.tube([(x, 4.72, z + 0.03 * (x > -2.4)), (x, 5.43, z + 0.03 * (x > -2.4))], 0.0055, "metal", 10, srgb("#8a8a88", "metal"), caps=False)
    for y in (4.72, 5.43):
        p.tube([(-2.46, y, 0), (-2.42, y, 0.33), (-2.24, y, 0.36), (-2.22, y, 0)], 0.007, "metal", 10, srgb("#8a8a88", "metal"), caps=False)
    for y, z, hue, heel in ((5.36, 0.28, "#5a2430", 0.09), (5.26, 0.28, "#5a2430", 0.09), (5.35, 0.108, "#17171a", 0.02), (5.23, 0.108, "#17171a", 0.02)):
        with at(p, (-2.35, y, z), -90, pitch=-8):
            shoe(p, "pump" if heel > 0.05 else "loafer", srgb(hue, "plastic"), y < 5.3, 0.235, mat="plastic", lining=(0.55, 0.45, 0.32, 0), fine=0.18)
    # Hidden badly: four boxes under a sheet that is too short
    boxes = ((-2.25, 5.645, 0.24, 0.34, 0.27, 2), (-2.27, 5.90, 0.2, 0.30, 0.42, 1), (-2.24, 6.09, 0.14, 0.36, 0.24, 4))
    for x, y, w, d, h, k in boxes:
        with at(p, (x, y, 0), -90):
            present(p, w, d, h, rng, k, bow=False, pattern="plain" if k == 2 else "stripes")
    hard = Mesh()
    for x, y, w, d, h, _ in boxes:
        hard.box((x - d / 2 - 0.016, y - w / 2 - 0.016, 0), (x + d / 2, y + w / 2 + 0.016, h + 0.012), "paper")
    hard.box((-1.96, 5.3, 0), (-1.80, 6.4, 1.0), "paper")  # the closet's back, or it slides down behind them
    x, rest = lay(lambda u, v: np.c_[-2.53 + 0.52 * u, 5.50 + 0.70 * v, 0.47 + 0.015 * np.sin(u * 7 + v * 9)], 22, 30, bulk(hard), 1.03, floor=0.0, seconds=2.0, stiff=0.12, rub=0.9, seed=5)
    show(p, x, rest, "trim", (0.5, 0.5, 0.485, 0), thick=0.004, back=False, off=0.003)


def corner(p: Mesh) -> None:
    """Behind the door on her side: the other uniform, ironed, and the shoes she has just whitened."""
    with on(p, "W", -6.15, 4.83, 1.80):
        ball(p, (0, -0.012, 0.018), 0.014, "metal", srgb("#8a7650", "metal"), 6, 3)
        white: Tint = (0.58, 0.58, 0.56, 0)
        with at(p, (0, -0.075, 0)):
            p.tube([(0.016, 0, -0.004), (0.002, 0, 0.018), (0, 0, -0.07)], 0.002, "metal", 4, caps=False)
            rows = ((-0.07, 0.058, 0.02, 0.0), (-0.082, 0.105, 0.028, 0.0), (-0.115, 0.182, 0.036, 0.002), (-0.2, 0.196, 0.042, 0.004), (-0.3, 0.186, 0.046, 0.005), (-0.43, 0.152, 0.036, 0.006), (-0.48, 0.152, 0.036, 0.008), (-0.6, 0.198, 0.044, 0.012), (-0.8, 0.224, 0.046, 0.020), (-1.03, 0.244, 0.048, 0.026))
            skin = garment(p, [(*q, 0.012) for q in rows], "trim", white, n=26, fine=2, seed=3, drapes=4, wall=0.07)
            for s in (-1, 1):  # short sleeves, turned up once
                sleeve(p, [(s * 0.13, 0.012, -0.112), (s * 0.196, 0.01, -0.15), (s * 0.226, 0.006, -0.22), (s * 0.236, 0.002, -0.29)], [0.03, 0.058, 0.06, 0.057], "trim", dim(white, 0.97), 3 + s, 16, 4, 0.6)
                sleeve(p, [(s * 0.232, 0.003, -0.262), (s * 0.237, 0.002, -0.294)], [0.0605, 0.0615], "trim", white, 0, 16, 1, 0.6, shut=True)
            collar(p, skin, "trim", white, 0.026, 1.7)
            buttoned(p, skin, "trim", dim(white, 1.06), 3, 17, 0.032, 7, (0.4, 0.39, 0.36, 0))
            belt = [np.c_[skin[r_, :, 0] * 1.03, 0.012 + (skin[r_, :, 1] - 0.012) * 1.08, np.full(27, z)] for r_, z in ((12, -0.482), (10, -0.436))]
            p.add(np.vstack(belt), [(q, q + 1, 28 + q, 27 + q) for q in range(26)], "trim", dim(white, 0.86), smooth=True)
            chest_y = float(skin[7, 9, 1]) - 0.004
            p.box((-0.125, chest_y, -0.262), (-0.063, chest_y + 0.004, -0.232), "plastic", (0.9, 0.9, 0.88, 0), skip="k")  # her badge
            quad(p, -0.123, -0.246, -0.065, -0.235, "plastic", srgb("#2a4a7a", "plastic"), chest_y - 0.0006)
    whitened(p)


def whitened(p: Mesh) -> None:
    """The shoes she has just whitened for tonight's other pair, on last week's paper; toes to the wall."""
    with at(p, (-5.83, 4.86, 0.0006), -80):
        stand_ = ((0.058, 0.005, 3, True), (-0.062, -0.012, -4, False))
        under = [(x + dx, y + dy, 0.045) for x, y, _, _ in stand_ for dx, dy in ((0, 0.07), (0, 0), (0, -0.07))]
        with at(p, (0.035, 0.03, 0), 101):
            newspaper(p, 0.38, 0.56, curls=(0.002, 0.004, 0.002, 0.004), seed=2.0, tint=(0.46, 0.45, 0.42, 0), flip=True, leaves=1)
        turn = math.radians(-92)
        back_ = [(x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn), r) for x, y, r in [*under, (0.175, 0.055, 0.03), (0.19, -0.075, 0.03), (0.20, -0.145, 0.045)]]
        with at(p, (0, 0, 0.0075), 92):
            newspaper(p, 0.37, 0.545, heavy=back_, curls=(0.02, 0.006, 0.013, 0.005), seed=0.6)
        z = 0.0088
        hide, chalk = (0.63, 0.625, 0.6, 0), (0.78, 0.77, 0.74, 0)
        for x, y, yaw, left in stand_:
            with at(p, (x, y, z), yaw):
                q = shoe(p, "nurse", hide, left, 0.25, sole=(0.54, 0.52, 0.46, 0), laces=chalk, seams=(0.47, 0.46, 0.43, 0), lining=(0.6, 0.55, 0.45, 0), seed=3 * left, fine=0.42)
                for e in (0, 1):  # holes punched in rows, for air
                    for k in range(7):
                        t, w = 0.735 + 0.006 * k, 58 + 9 * k
                        c, n = q.on(t, w if e == 0 else 180 - w, 0.0004), q.out(t, w if e == 0 else 180 - w)
                        u = np.cross(n, (0, 1.0, 0))
                        u /= np.linalg.norm(u)
                        p.poly([tuple(c + 0.0011 * (math.cos(g) * u + math.sin(g) * np.cross(n, u))) for g in np.arange(6) * 1.047], "trim", (0.16, 0.15, 0.13, 0))
        # The whitening: a flat bottle with shoulders, a sponge for its head, the cap off beside it
        with at(p, (0.19, 0.055, z), 24):
            body_ = [oval_ring(0.0235 * k, 0.0155 * k, h) for k, h in ((0.86, 0.0), (0.97, 0.002), (1, 0.006), (1, 0.062), (0.97, 0.070), (0.84, 0.077), (0.66, 0.081), (0.6, 0.0845))]
            loops(p, body_, "plastic", (0.86, 0.85, 0.8, 0))
            loops(p, [oval_ring(0.0238, 0.0158, h) for h in (0.012, 0.056)], "paper", ink("#28527e"))
            loops(p, [oval_ring(0.0240, 0.0160, h) for h in (0.022, 0.030)], "paper", ink("#e8e2d0"))
            start = mark(p)
            write(p, "WHITE", 0, 0.040, 0.0085, ink("#f0ece0"), 0, 0.2, middle=True)
            bent(p, start, lambda x, _: 0.0162 * np.sqrt(np.clip(1 - (x / 0.0242) ** 2, 0, 1)) + 0.0002)
            p.lathe([(0.0135, 0.083), (0.0142, 0.085), (0.0142, 0.0905), (0.0128, 0.092)], "plastic", 16, tint=srgb("#28527e", "plastic"))
            loops(p, [oval_ring(0.0125 * k, 0.0122 * k, h) + (0.0012 * math.sin(h * 900), 0, 0) for k, h in ((0.96, 0.091), (1.02, 0.095), (1.03, 0.101), (0.96, 0.1065), (0.74, 0.1105), (0.4, 0.1122))], "wool", (0.9, 0.89, 0.85, 0), cap=True)
        with at(p, (0.185, -0.07, z + 0.0155), 52), at(p, pitch=90):
            p.lathe([(0.0148, 0.0), (0.0155, 0.001), (0.0155, 0.026), (0.0148, 0.0295), (0.0125, 0.031), (0.0004, 0.0312)], "plastic", 16, tint=srgb("#28527e", "plastic"))
            p.lathe([(0.0125, 0.024), (0.0135, 0.0), (0.0148, 0.0)], "plastic", 16, tint=srgb("#16304c", "plastic"))
            p.lathe([(0.0004, 0.022), (0.0128, 0.022)][::-1], "plastic", 16, tint=srgb("#101f30", "plastic"))
        for x, y, r, k in ((0.158, 0.012, 0.007, 1), (0.146, -0.004, 0.0032, 4), (-0.128, -0.075, 0.009, 2), (0.122, 0.098, 0.005, 5), (0.0, 0.118, 0.006, 7)):  # and what went beside
            p.poly([(u, v, z + 0.0022) for u, v in blob(x, y, r, k, 14)], "trim", (0.6, 0.6, 0.57, 0))
        with at(p, (0.20, -0.145, 0.0085), 30):
            wad(p, 0.036, (0.95, 0.94, 0.9, 0), 5)


def oval_ring(rx: float, ry: float, z: float, n: int = 20) -> np.ndarray:
    t = np.arange(n) / n * 2 * math.pi
    return np.c_[rx * np.cos(t), ry * np.sin(t), np.full(n, z)]


def parents(a: Asset) -> None:
    p, rng, first = a.near, np.random.default_rng(64), len(a.near.faces)
    with on(p, "W", -6.15, BED):
        lies = bed(p)
    LIES[:] = [lies]
    a.solid_box(-6.15, BED - WIDE / 2 - 0.03, -4.2, BED + WIDE / 2 + 0.03, 0.6)
    # Her table, and his, which has only what room there was
    with on(p, "W", -6.15, 5.49):
        stand(p, 0.44)
        with at(p, (-0.03, -0.15, 0.54)):
            lamp(a, "parents", srgb("#b07a78", "glaze"), 0.5, 0.24, foot=ROSE, pleats=20)
        with at(p, (0, 0, 0.541)):
            hers(p)
    outlet(p, "W", -6.15, 5.13)
    wired(p, "W", -6.15, 5.13, [(-6.07, 5.44, 0.55), (-6.115, 5.35, 0.5435), (-6.138, 5.262, 0.5425), (-6.14, 5.247, 0.52), (-6.14, 5.235, 0.38), (-6.132, 5.18, 0.25)])
    cable(p, [(-6.07, 5.60, 0.56), (-6.115, 5.61, 0.5435), (-6.14, 5.60, 0.5435), (-6.147, 5.60, 0.52)], 0.0028, srgb("#2a2018", "plastic"))
    a.solid_box(-6.15, 5.25, -5.72, 5.73, 0.6)
    with on(p, "W", -6.15, 7.27):
        stand(p, 0.25)
        with at(p, (0.0, -0.14, 0.54)):
            lamp(a, "parents", srgb("#b07a78", "glaze"), 0.42, foot=ROSE, pleats=20, on_=False)
        with at(p, (0, 0, 0.541)):
            his(p)
    wired(p, "N", -5.5, 7.42, [(-6.05, 7.325, 0.55), (-5.98, 7.385, 0.5435), (-5.93, 7.411, 0.538), (-5.88, 7.413, 0.4), (-5.74, 7.41, 0.16), (-5.58, 7.405, 0.2)])
    a.solid_box(-6.15, 7.13, -5.72, 7.42, 0.6)
    # Chest and mirror on the hall wall
    with on(p, "S", -3.82, 4.40):
        chest(p)
        with at(p, (0, 0, 0.84)):
            on_chest(p)
        with at(p, (0, 0, 1.02)):
            mirror(p, 0.60, 0.82)
    a.solid_box(-4.36, 4.40, -3.28, 4.84, 0.9)
    a.solid_box(-4.72, 4.40, -4.36, 5.14)  # between the open door and the dresser: exactly as wide as a body, which would not come out again
    with at(p, (-3.04, 6.82, 0), -37):
        chair_(p)
        a.solid_box(-0.22, -0.22, 0.22, 0.28, 1.0)
        yesterday(p)
    with on(p, "E", -2.6, 6.42, 0.0), at(p, (0, -0.075, 0), pitch=-6):
        spirit_level(p)
    curtains(p)
    closet(a, rng)
    fill(p, rng)
    wrapping(p, rng, lies)
    corner(p)
    for x, y, yaw, left in ((-5.30, 5.60, 97, True), (-5.23, 5.45, 74, False)):  # hers, as she stepped out of them
        with at(p, (x, y, 0), yaw):
            slipper(p, srgb("#a8707a", "wool"), left)
    # On the walls
    with on(p, "W", -6.15, BED - 0.02, 1.60, roll=-0.8):
        picture(p, 0.74, 0.5, "boats", rng, "metal", srgb("#8a6a30", "metal"), 0.045)
    with on(p, "S", -3.02, 4.40, 1.56, roll=1.0):
        photo(p, 0.24, 0.31, "wedding", "walnut", border=0.02, mount=0.02)
    with on(p, "E", -2.6, 6.72, 1.55, roll=-0.6):
        photo(p, 0.28, 0.22, "camp", "walnut", border=0.018, mount=0.015)
    with at(p, (-4.4, 5.9, CEIL), pitch=180):  # the light in the ceiling, off
        p.lathe([(0.178, 0), (0.18, 0.01), (0.17, 0.016)], "chrome", 30, tint=srgb("#b08a40", "chrome"))
        p.lathe([(0.168, 0.014), (0.158, 0.045), (0.12, 0.076), (0.06, 0.095), (0.0005, 0.1)], "enamel", 28, tint=(0.82, 0.78, 0.68, 0))
        ball(p, (0, 0, 0.104), 0.012, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    woven(p, first)
    seen_only(p, first, (-6.1, 4.45, FLOOR + 1.0, -2.65, 7.38, FLOOR + 1.9), (-6.0, 3.35, FLOOR + 1.2, -4.5, 4.4, FLOOR + 1.9), (-8, 7.6, 1.2, 1, 14, 2.1))
    in_sight(p, first, (-5.95, 4.6, FLOOR + 1.0, -2.8, 7.2, FLOOR + 1.8), (-5.5, 3.45, FLOOR + 1.2, -4.6, 4.3, FLOOR + 1.8), (-5, 7.9, 1.3, -2, 11, 2.1), lamps=[k for k in a.lamps if k["room"] == "parents"])
