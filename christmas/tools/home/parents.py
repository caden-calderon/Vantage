"""The parents' bedroom: she slept here by day and has gone to work, he was wrapping. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL
from living import woven
from rooms import digits
from small import PAPER, flatly, ink, photo, write
from things import (
    at,
    ball,
    cells,
    crumple,
    dim,
    disc,
    glow,
    level,
    picture,
    present,
    quad,
    rod,
)
from walls import DOORS, TRIM, on

Rng = np.random.Generator
Fn = Callable[[np.ndarray, np.ndarray], np.ndarray]
WOOD: Tint = (0.44, 0.33, 0.25, 0)
LINEN: Tint = (0.98, 0.92, 0.8, 0)

BED = 6.435
"""Middle of the bed. The door's leaf stands into the room up to y 5.12, so the bed keeps to the window side of the wall: 0.64 m are left between the two."""
WIDE, LONG, TOP = 1.35, 1.93, 0.52


def cloth2(p: Mesh, fn: Fn, nu: int, nv: int, mat: str, tint: Callable[[int, int], Tint], lining: Callable[[int, int], Tint] | None = None, smooth: bool = True) -> None:
    """A sheet seen from both sides, the second a hair under the first: the page draws only the front of a face, and two in one place would bake black."""
    cells(p, fn, nu, nv, mat, tint, smooth)
    cells(p, lambda u, v: fn(1 - u, v) - (0, 0, 0.0016), nu, nv, mat, lambda i, j: (lining or tint)(nu - 1 - i, j), smooth)


def pillow_flat(p: Mesh, w: float, d: float, h: float, tint: Tint, dent: float = 0, seed: int = 0) -> None:
    """Lying on z 0, its opening to the right. dent: how deep the head has left its place."""
    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a, b = np.sin((u - 0.5) * math.pi), np.sin((v - 0.5) * math.pi)
        fat = ((1 - a**2) * (1 - b**2)).clip(0) ** 0.27
        pinch = 1 - 0.07 * (1 - np.abs(a) ** 2) * np.abs(b) ** 6 - 0.0 * u
        z = h * fat - dent * np.exp(-(((a - 0.08) / 0.42) ** 2) - (((b + 0.1) / 0.45) ** 2)) + 0.006 * np.sin(a * 9 + seed) * np.sin(b * 7 + seed * 2) * fat
        return np.c_[a * w / 2 * (1 - 0.05 * (1 - b**2) * np.abs(a) ** 6), b * d / 2 * pinch, z]
    cells(p, f, 8, 6, "cloth_plain", lambda i, j: dim(tint, 0.93 if i == 7 else 1.0))


def mound(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, tall: float, tint: Tint, seed: int = 0) -> None:
    """Folded linen seen from above: a low swelling, steep at its edges."""
    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a, b = np.sin((u - 0.5) * math.pi), np.sin((v - 0.5) * math.pi)
        fat = ((1 - a**4) * (1 - b**4)).clip(0) ** 0.4
        return np.c_[x0 + (x1 - x0) * (a + 1) / 2, y0 + (y1 - y0) * (b + 1) / 2, z + tall * fat * (1 + 0.07 * np.sin(a * 3 + b * 4 + seed))]
    cells(p, f, 4, 4, "cloth_plain", lambda i, j: tint)


def slipper(p: Mesh, tint: Tint, left: bool) -> None:
    """Open at the heel, toe to -y, trodden flat."""
    s = -1 if left else 1
    st = ((0.13, 0.036), (0.06, 0.04), (-0.03, 0.045), (-0.09, 0.043), (-0.125, 0.025))
    edge = [(w, y) for y, w in st] + [(-w, y) for y, w in st[::-1]]
    n = len(edge)
    o = np.array(edge) + np.c_[s * 0.01 * np.clip(-np.array(edge)[:, 1] * 6, 0, 1), np.zeros(n)]
    p.add(np.vstack([np.c_[o, np.zeros(n)], np.c_[o, np.full(n, 0.018)]]), [*[((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)], [n + i for i in range(n)][::-1]], "wool", dim(tint, 0.7))
    a = np.linspace(0, math.pi, 6)
    v = np.vstack([np.c_[w * 1.05 * np.cos(a) + s * 0.01 * min(1, max(0, -y * 6)), np.full(6, y) - 0.008 * np.sin(a) * (k == 0), 0.014 + h * np.sin(a) ** 0.7] for k, (y, w, h) in enumerate(((0.0, 0.043, 0.058), (-0.05, 0.047, 0.05), (-0.1, 0.041, 0.034), (-0.132, 0.02, 0.01)))])
    p.add(v, [(k * 6 + i, k * 6 + i + 1, (k + 1) * 6 + i + 1, (k + 1) * 6 + i) for k in range(3) for i in range(5)], "wool", tint, smooth=True)
    p.tube([(0.045 * math.cos(q), 0.003, 0.014 + 0.056 * math.sin(q) ** 0.7) for q in np.linspace(0.02, math.pi - 0.02, 6)], 0.009, "wool", 3, (0.85, 0.82, 0.75, 0), caps=False)


QUILT = ("#2f4a3c", "#c9bc9a", "#7c2a2c", "#40586e", "#b98a3c", "#c9bc9a", "#5e6f4c")


def bed(p: Mesh) -> None:
    """Head at the wall on y 0, foot toward -y; x < 0 is her side, by the door. Better than the one in rooms.py: two halves, one slept in."""
    x = WIDE / 2
    p.box((-x, -LONG, 0.1), (x, 0, 0.3), "walnut", WOOD, skip="btk")
    for s in (-1, 1):
        p.box((s * x - 0.03, -LONG - 0.03, 0), (s * x + 0.03, -LONG + 0.03, 0.34), "walnut", WOOD, skip="b")
    p.bevel_box((-x + 0.01, -LONG + 0.015, 0.27), (x - 0.01, -0.01, TOP - 0.012), 0.045, "cloth_plain", dim(LINEN, 0.9))
    # The bottom sheet on her side, creased from one who slept badly, by day
    def sheet_(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s, t = -x + 0.01 + u * (x + 0.12), 0.05 + v * 1.25
        body = np.exp(-(((s + 0.36) / 0.2) ** 2)) * np.exp(-(((t - 0.8) / 0.5) ** 2))
        return np.c_[s, -t, TOP + 0.004 - 0.012 * body + 0.006 * np.sin(s * 23 + t * 9 + 2 * np.sin(t * 7)) * np.sin(t * 11 + s * 4) + 0.006]
    cells(p, lambda u, v: sheet_(1 - u, v), 8, 8, "cloth_plain", lambda i, j: LINEN)
    dyes = [srgb(k, "cloth_plain") for k in QUILT]
    over, z = 0.27, TOP + 0.012

    def ridge(s: np.ndarray) -> np.ndarray:
        """How far down the quilt is thrown back, across the bed."""
        q = np.clip((0.12 - s) / 0.42, 0, 1)
        return 0.62 * q * q * (3 - 2 * q) + 0.05 * np.clip(-s - 0.3, 0, 1)

    def lie(s: np.ndarray, run: np.ndarray, up: np.ndarray) -> np.ndarray:
        """A place on the quilt, from its middle and from its head end, laid over the mattress."""
        flat_ = np.clip(s, -x - 0.012, x + 0.012)
        side = np.abs(s) - np.abs(flat_)
        end = LONG - 0.40 + 0.012
        r = np.minimum(run, end)
        foot = np.maximum(run - r, 0)
        hang = np.maximum(side, foot)
        wave = 0.018 * np.sin((s * 11 if True else s) + run * 9) * np.clip(hang * 6, 0, 1)
        swell = 0.007 * np.sin(s * 42) * np.sin(run * 42) + 0.008 * np.sin(s * 6 + run * 4)
        return np.c_[flat_ + np.sign(s) * np.where(side > 0, 0.012 + np.abs(wave), 0), -0.40 - r - np.where(foot > 0, 0.012 + np.abs(wave), 0), z + 0.022 + swell - hang + up]

    nu, na, nb = 13, 3, 11
    long = LONG - 0.40 + over
    def main(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # what lies the right way up, from the fold to the foot
        s = (u * 2 - 1) * (x + over)
        t0 = ridge(s)
        return lie(s, t0 + v * (long - t0), 0.014 * np.clip(1 - v * 6, 0, 1) * (t0 > 0.05))
    def tone(i: int, j: int) -> Tint:  # squares in rows along the slant
        k = (i + 2 * j) % len(dyes)
        return dim(dyes[k], 1.05 if (i * 3 + j * 5) % 4 else 0.88)
    cells(p, lambda u, v: main(1 - u, v), nu, nb, "cloth_plain", lambda i, j: tone(nu - 1 - i, j + 3))
    # and the part that was thrown back, showing its lining
    m = 7
    def back(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = -(x + over) + u * (x + over + 0.10)
        t0 = ridge(s)
        run = t0 + v * t0 * 0.86
        puffed = 0.05 * np.sin(np.clip(v * 1.05, 0, 1) * math.pi) ** 0.6 + 0.012 * np.sin(s * 14 + v * 5) * v
        s2 = s + 0.10 * v * (s < 0.1)
        return lie(np.where(s2 < -x, -x - (np.abs(s2) - x) * 0.92, s2), run, 0.012 + puffed)
    line: Tint = srgb("#b7a98c", "cloth_plain")
    cells(p, lambda u, v: back(1 - u, v), m, na + 2, "cloth_plain", lambda i, j: dim(dyes[2], 1.1) if j == na + 1 else dim(line, 0.94 if (i + j) % 2 else 1.03))
    # Pillows
    with at(p, (0.34, -0.235, TOP + 0.015), 2):
        pillow_flat(p, 0.6, 0.39, 0.15, LINEN, 0, 1)
    with at(p, (-0.33, -0.25, TOP + 0.018), -11):
        pillow_flat(p, 0.6, 0.4, 0.13, dim(LINEN, 0.97), 0.055, 4)
        with at(p, (0.15, -0.11, 0.105), 24, pitch=-20, roll=8):  # against the daylight
            for s in (-1, 1):
                p.poly([(s * 0.004, -0.02, 0.004), (s * 0.05, -0.042, 0.002), (s * 0.095, -0.012, -0.004), (s * 0.095, 0.024, -0.004), (s * 0.05, 0.036, 0.002), (s * 0.004, 0.024, 0.004)][::s], "cloth_plain", srgb("#2a2c4a", "cloth_plain"))
            p.tube([(-0.095, 0.0, -0.002), (-0.11, 0.07, 0.0), (0.0, 0.1, 0.002), (0.11, 0.06, 0.0), (0.095, 0.0, -0.002)], 0.003, "cloth_plain", 3, srgb("#17171f", "cloth_plain"), caps=False)
    # The headboard: posts, two fields
    p.box((-x - 0.02, -0.045, 0.3), (x + 0.02, 0, 1.0), "walnut", WOOD, skip="kb")
    p.bevel_box((-x - 0.05, -0.06, 0.985), (x + 0.05, 0.0, 1.025), 0.012, "walnut", dim(WOOD, 1.1))
    for i in (0, 1):
        a = -x + 0.05 + (x - 0.02) * i
        quad(p, a, 0.66, a + x - 0.08, 0.95, "walnut", dim(WOOD, 0.5), -0.0455)
        quad(p, a + 0.012, 0.672, a + x - 0.092, 0.938, "walnut", dim(WOOD, 1.15), -0.047)
    for s in (-1, 1):
        p.lathe([(0.032, 0), (0.032, 1.03), (0.018, 1.05), (0.036, 1.09), (0.001, 1.12)], "walnut", 6, (s * (x + 0.035), -0.035, 0), WOOD)


def curtains(p: Mesh) -> None:
    """Half drawn: she sleeps by day."""
    y, tint = 7.42 - 0.10, srgb("#8f9a7e", "curtain")
    with at(p, (0, y, 0)):
        rod(p, -4.24, -2.76, 2.14, srgb("#8a6a34", "metal"))
        for a, b, k in ((-4.27, -3.60, 6), (-3.03, -2.74, 4)):
            cells(p, lambda u, v, a=a, b=b, k=k: np.c_[a + (b - a) * u + 0.012 * np.sin(u * 11 + v * 4), (0.036 - 0.014 * v) * np.sin(u * k * 6.283 + 0.5 * np.sin(v * 4)), 0.66 + 1.49 * v + 0.008 * np.sin(u * 6) * (1 - v)],
                  k * 4, 2, "curtain", lambda i, j: dim(tint, (0.72, 1.0, 1.08, 0.9)[i % 4]), True)


def lamp(a: Asset, k: float, much: float) -> None:
    """The pair from her mother: rose-coloured china under a pleated shade. much 0: off."""
    p = a.near
    p.lathe([(r * k, z * k) for r, z in ((0.07, 0), (0.062, 0.026), (0.1, 0.11), (0.104, 0.18), (0.055, 0.275), (0.012, 0.315), (0.012, 0.42))], "plastic", 8, tint=srgb("#b07a78", "plastic"))
    if much:
        n = 28  # fourteen pleats, each with a bright and a dim side
        t, odd = np.arange(n + 1) / n * 2 * math.pi, np.arange(n + 1) % 2
        rings = [np.c_[(x * k - 0.004 + 0.008 * odd) * np.cos(t), (x * k - 0.004 + 0.008 * odd) * np.sin(t), np.full(n + 1, z * k)] for x, z in ((0.205, 0.38), (0.167, 0.50), (0.12, 0.64))]
        light = [np.array([glow(c, 1.7 * m * (1.12 if q else 0.74)) for q in odd]) for c, m in (("#ffb45c", 0.6), ("#ffc070", 1.0), ("#ffb45c", 0.5))]
        p.add(np.vstack(rings), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(2) for i in range(n)], "lit", np.vstack(light), smooth=True)
        a.lamp("table", (0, 0, 0.5 * k), much, room="parents", size=0.03)
        return
    prof = ((0.205, 0.38), (0.12, 0.64))
    p.lathe([(r * k, z * k) for r, z in prof], "curtain", 14, tint=PLAIN)


def stand(p: Mesh, w: float, d: float = 0.42, h: float = 0.54) -> None:
    """A night table of two drawers, its back at y 0."""
    p.box((-w / 2, -d, 0.04), (w / 2, 0, h - 0.025), "walnut", WOOD, skip="kbt")
    p.bevel_box((-w / 2 - 0.012, -d - 0.016, h - 0.025), (w / 2 + 0.012, 0, h), 0.008, "walnut", dim(WOOD, 1.08))
    for z0, z1 in ((0.07, 0.275), (0.29, 0.495)):
        p.box((-w / 2 + 0.018, -d - 0.016, z0), (w / 2 - 0.018, -d, z1), "walnut", dim(WOOD, 1.05), skip="k")
        quad(p, -w / 2 + 0.04, z0 + 0.024, w / 2 - 0.04, z1 - 0.024, "walnut", dim(WOOD, 0.45), -d - 0.0165)
        quad(p, -w / 2 + 0.047, z0 + 0.031, w / 2 - 0.047, z1 - 0.031, "walnut", dim(WOOD, 1.18), -d - 0.0175)
        ball(p, (0, -d - 0.03, (z0 + z1) / 2), 0.0155, "chrome", srgb("#b08a40", "chrome"), 6, 2)


def chair_(p: Mesh) -> None:
    """From the dining room set, one that wobbles; front to -y, its seat at 0.485."""
    for s in (-1, 1):
        p.tube([(s * 0.195, -0.18, 0.43), (s * 0.20, -0.20, 0)], [0.022, 0.014], "walnut", 4, WOOD, caps=False)
        p.tube([(s * 0.185, 0.24, 0), (s * 0.185, 0.2, 0.45), (s * 0.18, 0.265, 1.0)], [0.015, 0.02, 0.015], "walnut", 4, WOOD, caps=False)
        p.tube([(s * 0.197, -0.19, 0.2), (s * 0.185, 0.22, 0.2)], 0.009, "walnut", 3, WOOD, caps=False)
    p.box((-0.2, -0.2, 0.375), (0.2, 0.2, 0.44), "walnut", WOOD, skip="bt")
    p.bevel_box((-0.225, -0.22, 0.43), (0.225, 0.2, 0.485), 0.02, "cloth_plain", srgb("#6a4a48", "cloth_plain"))
    for z in (0.6, 0.76, 0.92):
        p.box((-0.18, 0.215 + 0.07 * (z - 0.6), z), (0.18, 0.232 + 0.07 * (z - 0.6), z + 0.075), "walnut", WOOD)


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
        a.lamp("ceiling", (0, 0, -0.02), 0.26, (1, 0.45, 0.14), 0.03, "parents")
    # Shelf and rail
    p.box((-2.33, 4.40, 1.74), (-1.90, 6.20, 1.76), "trim", TRIM, skip="kr")
    p.tube([(-2.2, 4.40, 1.68), (-2.2, 6.20, 1.68)], 0.014, "metal", 6, srgb("#9a9488", "metal"), caps=False)


def disc_ring(p: Mesh, r: float) -> None:
    """Upright, facing -y."""
    t = np.arange(10) * math.pi / 5
    p.poly([(r * math.cos(q), 0, r * math.sin(q)) for q in t], "chrome", srgb("#b08a40", "chrome"))
    p.poly([(r * 0.75 * math.cos(q), -0.0006, r * 0.75 * math.sin(q)) for q in t], "chrome", srgb("#4a3818", "chrome"))


# --- Cloth and shoes
def hung(p: Mesh, w: float, long: float, tint: Tint, seed: int = 0, mat: str = "cloth_plain", sleeves: float = 0.5, deep: float = 0.045, flare: float = 1.0, n: int = 8, sides: tuple[int, ...] = (-1, 1), waist: float = 0) -> None:
    """On a wire hanger, its hook over the origin, seen from -y: a closed sleeve of cloth from neck to hem, in few faces, for a rail full of them."""
    p.tube([(0.016, 0, -0.004), (0.002, 0, 0.018), (0, 0, -0.07)], 0.002, "metal", 3, caps=False)
    t = np.arange(n + 1) / n * 2 * math.pi
    rows = ((-0.075, 0.10, 0.5), (-0.10, 0.40, 0.55), (-0.145, 1.0, 0.75), (-0.145 - long * 0.38, 0.90, 1.0), (-0.1 - long, 1.02 * flare, 1.15))
    if waist:  # belted: drawn in, and in pleats below
        rows = (*rows[:3], (-0.1 - long * 0.40, waist, 0.8), (-0.1 - long * 0.47, waist * 1.12, 0.95), (-0.1 - long, 1.08 * flare, 1.5))
    v, e = [], []
    for k, (z, a, b) in enumerate(rows):
        fold = 1 + ((0.17 if not waist else 0.3 * (k > 3)) * np.sin(t * (n // 2) + seed + 0.4 * k) if k > 2 else 0 * t)
        v.append(np.c_[a * w / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.75, b * deep * np.sin(t) * fold, np.full(n + 1, z) + 0.012 * np.sin(t * 2 + seed) * (k > 3)])
        e.append(np.c_[np.outer(np.where(np.sin(t * (n // 2) + seed) < -0.3, 0.8, 1.0) if k > 2 else 0 * t + 1, tint[:3]), 0 * t])
    m = n + 1
    p.add(np.vstack(v), [(k * m + i + 1, k * m + i, (k + 1) * m + i, (k + 1) * m + i + 1) for k in range(len(rows) - 1) for i in range(n)], mat, np.clip(np.vstack(e), 0, 1), smooth=True)
    if sleeves:
        for s in sides:
            p.tube([(s * w * 0.42, 0, -0.145), (s * w * 0.55, 0, -0.17 - sleeves * 0.45), (s * w * 0.53, -0.012, -0.16 - sleeves)], [0.05, 0.05, 0.038], mat, 5, dim(tint, 0.9), caps=False)


def shoe(p: Mesh, tint: Tint, left: bool, long: float = 0.26, sole: Tint | None = None, heel: float = 0.0, plain: bool = False, mat: str = "plastic") -> None:
    """Low, laced, its toe to -y."""
    s = -1 if left else 1
    st = ((0.5, 0.030, 0.052), (0.40, 0.035, 0.074), (0.0, 0.039, 0.076), (-0.26, 0.046, 0.050), (-0.42, 0.036, 0.040), (-0.5, 0.012, 0.022))
    a = np.linspace(0, math.pi, 5)
    v = np.vstack([np.c_[w * np.cos(a) + s * 0.012 * math.sin(max(0, -y) * 5), np.full(5, y * long), 0.02 + heel * max(0, y + 0.1) + (h - 0.02) * np.sin(a) ** 0.6] for y, w, h in st])
    p.add(v, [(k * 5 + i, k * 5 + i + 1, (k + 1) * 5 + i + 1, (k + 1) * 5 + i) for k in range(len(st) - 1) for i in range(4)], mat, tint, smooth=True)
    if plain:
        p.poly([(0.02 * math.cos(q), long * 0.29 + 0.042 * math.sin(q), 0.0785 + heel * 0.35 + 0.004 * math.sin(q)) for q in np.arange(6) * math.pi / 3], "cloth_plain", srgb("#2a2420", "cloth_plain"))
        return
    edge = [(w * 1.08, y) for y, w, _ in st]
    ring = [(x + s * 0.012 * math.sin(max(0, -y) * 5), y * long) for x, y in edge] + [(-x + s * 0.012 * math.sin(max(0, -y) * 5), y * long) for x, y in edge[::-1]]
    n = len(ring)
    o = np.array(ring)
    low = sole or dim(tint, 0.85)
    up = 0.02 + heel * np.maximum(0, o[:, 1] / long + 0.1)
    p.add(np.vstack([np.c_[o, 0 * up], np.c_[o, up + 0.002]]), [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)], "rubber" if sole is None and tint[0] < 0.1 else mat, low)
    p.poly([(0.022 * math.cos(q) , long * 0.29 + 0.044 * math.sin(q), 0.0785 + 0.004 * math.sin(q)) for q in np.arange(8) * math.pi / 4], "cloth_plain", srgb("#2a2420", "cloth_plain"))
    for k in range(3):
        y = long * (0.06 - 0.055 * k)
        p.poly([(-0.02, y, 0.0815 - 0.0025 * k), (0.02, y - 0.004, 0.0815 - 0.0025 * k), (0.02, y + 0.002, 0.0825 - 0.0025 * k), (-0.02, y + 0.006, 0.0825 - 0.0025 * k)], "cloth_plain", dim(tint, 1.15))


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
    o, n = 0.02, 5
    for s in (-1, 1):  # shingles in rows, cut from cedar
        for k in range(n):
            a, b = k / n, (k + 1) / n
            y0, y1 = s * (d + o) * (1 - a), s * (d + o) * (1 - b)
            z0, z1 = h - o * r / d + (r + o * r / d) * a, h - o * r / d + (r + o * r / d) * b
            f = [(-w - o, y0, z0 + 0.008), (w + o, y0, z0 + 0.008), (w + o, y1, z1 + 0.004), (-w - o, y1, z1 + 0.004)]
            p.poly(f[:: -s], "paint", dim(roof, 1.12 if k % 2 else 0.9))
        g = [(-w - o, s * (d + o), h - o * r / d - 0.004), (-w - o, 0, h + r - 0.004), (-w - o, 0, h + r + 0.008), (-w - o, s * (d + o), h - o * r / d + 0.008)]
        p.poly(g[::s], "paint", white)
    p.box((-0.13, 0.02, h + 0.05), (-0.085, 0.065, h + r + 0.05), "brick", skip="b")
    # The paper: up the front, over the ridge, down the back
    path = np.array([(-d - 0.054, 0.0), (-d - 0.05, 0.016), (-d - 0.036, h * 0.55), (-d - o - 0.014, h - 0.012), (-d * 0.5, h + r * 0.5 + 0.026), (0, h + r + 0.024), (d * 0.5, h + r * 0.5 + 0.026), (d + o + 0.014, h - 0.012), (d + 0.026, 0.0)])
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    out = np.array([(-1, 0), (-1, 0.2), (-1, 0.1), (-0.8, 0.5), (-0.6, 0.8), (0, 1), (0.6, 0.8), (0.8, 0.5), (1, 0)], float)

    def over(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = v * run[-1]
        lift = 0.05 * (1 - u) ** 4 * np.sin(np.clip(v, 0, 1) * math.pi) ** 0.5 + 0.004 * np.sin(u * 19 + v * 31) * (v > 0.02)
        x = 0.035 + 0.03 * np.sin(v * 9 + 1) * (1 - u) + u * (0.205 - 0.03 * np.sin(v * 9 + 1) * (1 - u))
        return np.c_[x, np.interp(s, run, path[:, 0]) + lift * np.interp(s, run, out[:, 0]), np.interp(s, run, path[:, 1]) + lift * np.interp(s, run, out[:, 1])]

    red, gold = ink(RED), ink(GOLD)
    m = 14
    cells(p, over, 7, m, "paper", lambda i, j: gold if i in (2, 5) else dim(red, 1.06 if (i + j) % 2 else 0.95), smooth=False)

    def inner(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # its white side, where it stands off
        s, q = v * run[-1], over((1 - u) / 7, v)
        q[:, 1:] -= 0.009 * np.c_[np.interp(s, run, out[:, 0]), np.interp(s, run, out[:, 1])]
        return q
    cells(p, inner, 1, m, "paper", lambda i, j: PAPER, smooth=False)
    x = 0.241
    end = [(x, y, z) for y, z in path]
    p.poly(end, "paper", dim(red, 0.86))
    p.poly([(x + 0.003, -d - 0.045, 0.0), (x + 0.003, d + 0.024, 0.0), (x + 0.01, 0.01, h * 0.82)], "paper", dim(red, 1.1))
    p.poly([(x + 0.004, -d - 0.03, h - 0.03), (x + 0.012, 0.0, h * 0.5), (x + 0.004, d + 0.02, h - 0.03), (x + 0.004, 0, h + r)], "paper", dim(red, 1.0))
    for a, b, c in ((0.19, -0.075, 0.2), (0.12, 0.0, 0.14)):  # tape
        p.poly([(x + 0.0125, b - 0.006, c), (x + 0.0125, b + 0.05, c + 0.012), (x + 0.0125, b + 0.05, c + 0.03), (x + 0.0125, b - 0.006, c + 0.018)], "plastic", srgb("#d8ccaa", "plastic"))
        del a


def wrapping(p: Mesh, rng: Rng) -> None:
    """On his half of the quilt: the roll, the paper run out from it under the house, scissors, tape, a card with nothing on it yet."""
    red, gold = ink(RED), ink(GOLD)
    with at(p, (-4.80, 6.705, TOP + 0.052), 24):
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
    z = TOP + 0.052
    with at(p, (-4.455, 6.50, z), 118):
        scissors(p)
    with at(p, (-4.43, 6.70, z - 0.002), -52):
        dispenser(p)
    with at(p, (-4.40, 6.89, z), 14):  # the card, and a pen across it
        p.box((-0.045, -0.03, 0), (0.045, 0.03, 0.002), "paper", PAPER, skip="b")
        p.poly([(0.038 * math.cos(q) - 0.024, 0.013 * math.sin(q) + 0.012, 0.0028) for q in np.arange(6)], "paper", ink("#2c5a34"))
        p.tube([(-0.06, -0.018, 0.007), (0.05, 0.012, 0.007), (0.066, 0.0165, 0.006)], [0.004, 0.004, 0.001], "plastic", 5, srgb("#1c3a7a", "plastic"))
    for k, (x, y, yaw) in enumerate(((-4.62, 6.36, 34), (-4.50, 6.30, -12))):  # off-cuts, curling
        with at(p, (x, y, z - 0.004), yaw):
            cloth2(p, lambda u, v, k=k: np.c_[(u - 0.5) * 0.2, (v - 0.5) * 0.035, 0.003 + 0.032 * (2 * u - 1) ** 2 * (1 + 0.5 * k)], 5, 1, "paper", lambda i, j: red, lambda i, j: PAPER)
    with at(p, (-3.93, 6.44, 0)):
        crumple(p, 0.05, red, 9)
    with at(p, (-4.02, 6.85, 0.004), 40):
        cloth2(p, lambda u, v: np.c_[(u - 0.5) * 0.34, (v - 0.5) * 0.04, 0.003 + 0.045 * np.abs(np.sin(u * 5))], 7, 1, "paper", lambda i, j: red, lambda i, j: PAPER)


def scissors(p: Mesh) -> None:
    """Open, on a flat place."""
    for s in (-1, 1):
        with at(p, (0, 0, 0.004 + 0.002 * s), s * 13):
            p.poly([(-0.008, 0, 0.002), (0.0, -0.004, 0.002), (0.009, 0.0, 0.002), (0.004, 0.09, 0.002), (0.0, 0.115, 0.002)], "chrome", (0.55, 0.55, 0.56, 0))
            c = np.array([-s * 0.022, -0.068, 0.002])
            p.tube([c + (0.019 * math.cos(q), 0.032 * math.sin(q), 0) for q in np.linspace(0, 6.283, 8)], 0.006, "plastic", 3, srgb("#c4541c", "plastic"), caps=False)
            p.tube([(0, 0, 0.002), (-s * 0.012, -0.04, 0.002)], [0.007, 0.006], "plastic", 4, srgb("#c4541c", "plastic"), caps=False)
    p.lathe([(0.005, 0.008), (0.0005, 0.011)], "chrome", 6)


def dispenser(p: Mesh) -> None:
    """Sticky tape in its green holder."""
    green = srgb("#2c5a40", "plastic")
    p.box((-0.05, -0.0125, 0), (0.07, 0.0125, 0.02), "plastic", green, skip="b")
    p.poly([(0.07, -0.0125, 0.02), (0.07, 0.0125, 0.02), (0.05, 0.0125, 0.034), (0.05, -0.0125, 0.034)], "plastic", green)
    p.box((0.066, -0.0125, 0.02), (0.071, 0.0125, 0.026), "chrome", skip="b")
    with at(p, (-0.008, 0, 0.036), pitch=90):
        p.lathe([(0.013, -0.009), (0.032, -0.009), (0.032, 0.009), (0.013, 0.009)], "plastic", 10, tint=srgb("#cdbf98", "plastic"))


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
        n = np.array([0.031, 0, 0.112]) / math.hypot(0.031, 0.112)
        lay = lambda x, y: (0.112 * x, y, 0.034 - 0.031 * x + 0.001 * n[2])
        p.poly([lay(0.12, -0.05), lay(0.88, -0.05), lay(0.88, 0.02), lay(0.12, 0.02)], "paper", ink("#c8a860"))
        p.poly([lay(0.2, 0.04), lay(0.8, 0.04), lay(0.8, 0.055), lay(0.2, 0.055)], "paper", ink("#e0d8c0"))
    with at(p, (0.075, -0.285, 0), -28):  # hand cream, squeezed from the middle
        v = [(0.0125, -0.045, 0.012), (0.016, -0.01, 0.010), (0.021, 0.055, 0.003)]
        p.tube([(0, y, z) for _, y, z in v], [r for r, _, _ in v], "plastic", 8, srgb("#c9b2a4", "plastic"))
        p.tube([(0, -0.045, 0.012), (0, -0.062, 0.012)], 0.0105, "plastic", 8, srgb("#3a6a74", "plastic"))
    with at(p, (0.14, -0.345, 0.0015), 12):  # the watch that is pinned on, hanging by its bow
        p.lathe([(0.017, 0), (0.0185, 0.003), (0.0165, 0.007)], "chrome", 10)
        disc(p, (0, 0, 0.0072), 0.0165, "paper", PAPER, 10)
        for q, k in ((0.75, 0.007), (2.25, 0.011)):
            p.poly([(-0.0008, 0, 0.0078), (0.0008, 0, 0.0078), (0.0008 + k * math.cos(q), k * math.sin(q), 0.0078), (-0.0008 + k * math.cos(q), k * math.sin(q), 0.0078)], "paper", ink("#141414"))
        p.box((-0.003, 0.018, 0.001), (0.003, 0.034, 0.003), "chrome", skip="b")
        p.bevel_box((-0.016, 0.032, 0), (0.016, 0.040, 0.005), 0.002, "chrome")
    p.lathe([(0.024, 0), (0.03, 0.088), (0.025, 0.05), (0.0005, 0.049)], "ice", 8, (-0.165, -0.13, 0), (0.75, 0.78, 0.74, 0))


def his(p: Mesh) -> None:
    with at(p, (0.0, -0.315, 0), 7):  # a paper on mending things, folded open
        p.box((-0.095, -0.125, 0), (0.095, 0.125, 0.007), "paper", ink("#c9a63c"), skip="b")
        with flatly(p, 0, 0, 0.0075):
            write(p, "FIX IT", 0, 0.065, 0.032, ink("#7a1a18"), pen=0.22, middle=True)
            quad(p, -0.075, -0.105, 0.075, 0.048, "paper", ink("#dcd6c4"), -0.0004)
            p.tube([(-0.03, -0.001, -0.09), (-0.03, -0.001, -0.01), (0.0, -0.001, 0.025), (0.03, -0.001, 0.01), (0.03, -0.001, -0.02)], 0.004, "paper", 3, ink("#33475a"), caps=False)
            quad(p, -0.05, -0.006, -0.01, 0.002, "paper", ink("#33475a"), -0.0052)
        with at(p, (0.03, -0.055, 0.0075), 52):  # his torch
            p.tube([(0, -0.085, 0.015), (0, 0.04, 0.015), (0, 0.055, 0.02), (0, 0.082, 0.02)], [0.0145, 0.0145, 0.02, 0.0205], "metal", 6, srgb("#23262c", "metal"))
            with at(p, (0, 0.0825, 0.02), pitch=-90):
                p.lathe([(0.0205, 0.0), (0.016, 0.003), (0.0005, 0.001)], "chrome", 6, tint=(0.7, 0.7, 0.66, 0))
    for x, y, z, c in ((-0.092, -0.165, 0, 0), (-0.062, -0.176, 0, 1), (-0.078, -0.17, 0.0018, 0), (0.092, -0.16, 0, 1)):
        p.lathe([(0.011, 0), (0.011, 0.0018), (0.0003, 0.0019)], "metal", 6, (x, y, z), srgb(("#a8a8a4", "#8a4a28")[c], "metal"))


def chest(p: Mesh) -> None:
    """Back at y 0, 1.04 wide, 0.84 high, six drawers; one was left in a hurry."""
    w, d, h = 0.52, 0.42, 0.84
    p.box((-w, -d, 0.05), (w, 0, h - 0.03), "walnut", WOOD, skip="kbt")
    p.bevel_box((-w - 0.02, -d - 0.022, h - 0.03), (w + 0.02, 0, h), 0.009, "walnut", dim(WOOD, 1.08))
    for s in (-1, 1):
        p.box((s * w - 0.03 * (s > 0), -d - 0.004, 0), (s * w + 0.03 * (s < 0), -d + 0.05, 0.05), "walnut", dim(WOOD, 0.8), skip="bt")
    for j in range(3):
        for i in (0, 1):
            x0, x1 = -w + 0.02 + 0.5 * i, -w + 0.51 + 0.5 * i
            z0, z1 = 0.08 + 0.24 * j, 0.306 + 0.24 * j
            pull = 0.105 if (i, j) == (0, 2) else 0
            y = -d - pull
            if pull:
                p.box((x0 + 0.01, y, z0 + 0.012), (x1 - 0.01, -d, z1 - 0.022), "walnut", dim(WOOD, 0.8), skip="ktf")
                level(p, x0 + 0.01, y, x1 - 0.01, -d + 0.001, z1 - 0.07, "oak", (0.2, 0.16, 0.12, 0))
                for a, b, q, c in ((0.03, 0.2, 0.012, "#c9b6ae"), (0.19, 0.33, -0.004, "#6a7a94"), (0.32, 0.44, 0.006, "#d8d0bc")):
                    mound(p, x0 + a, y + 0.004, x0 + b, -d + 0.03, z1 - 0.07, 0.056 + q, srgb(c, "cloth_plain"), round(a * 100))
                cells(p, lambda u, v, x0=x0, y=y, z1=z1: np.c_[x0 + 0.24 + 0.035 * (0.5 - u) * (1 + 0.6 * np.sin(v * 5)) + 0.02 * v * v, np.where(v < 0.25, y + 0.03 - 0.16 * v, y - 0.027 + 0.004 * np.sin(v * 13)), np.where(v < 0.25, z1 + 0.004, z1 + 0.004 - (v - 0.25) * 0.36)],
                       2, 6, "cloth_plain", lambda i, j: srgb("#b08a74", "cloth_plain"))
            p.box((x0 + 0.004, y - 0.018, z0), (x1 - 0.004, y, z1), "walnut", dim(WOOD, 1.05), skip="k" if not pull else "")
            quad(p, x0 + 0.03, z0 + 0.026, x1 - 0.03, z1 - 0.026, "walnut", dim(WOOD, 0.45), y - 0.0185)
            quad(p, x0 + 0.038, z0 + 0.034, x1 - 0.038, z1 - 0.034, "walnut", dim(WOOD, 1.18), y - 0.0195)
            for x in ((x0 + x1) / 2 - 0.11, (x0 + x1) / 2 + 0.11):
                ball(p, (x, y - 0.032, (z0 + z1) / 2), 0.016, "chrome", srgb("#b08a40", "chrome"), 4, 2)


def mirror(p: Mesh, w: float, h: float) -> None:
    """Arched, in a gilt frame, its foot on z 0 and its back at y 0."""
    arch = lambda q: [(q, q), (w - q, q), *[(w / 2 + (w / 2 - q) * math.cos(t), h - w * 0.28 + (w * 0.28 - q) * math.sin(t)) for t in np.linspace(0, math.pi, 9)]]
    gilt = srgb("#9a7a3c", "metal")
    loops = [np.array([(x - w / 2, y, z) for x, z in arch(q)]) for q, y in ((0, 0.0), (0.004, -0.024), (0.018, -0.03), (0.036, -0.014))]
    n = len(loops[0])
    for k, m in ((0, 0.8), (1, 1.25), (2, 0.85)):
        p.add(np.vstack(loops[k : k + 2]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "metal", dim(gilt, m), smooth=True)
    p.poly(loops[3], "chrome", (0.6, 0.61, 0.61, 0))


def on_chest(p: Mesh) -> None:
    """z 0 its top, front -y; mirror behind."""
    n = 18
    t = np.arange(n) / n * 2 * math.pi  # a runner of lace
    p.poly([(0.30 * math.cos(q) * (1 if i % 2 else 0.95), -0.2 + 0.135 * math.sin(q) * (1 if i % 2 else 0.93), 0.0015) for i, q in enumerate(t)], "cloth_plain", (1.0, 0.94, 0.8, 0))
    with at(p, (-0.27, -0.15, 0.002), 14):  # the jewellery box, open
        a, b, c = 0.105, 0.07, 0.06
        box, velvet = (0.36, 0.2, 0.16, 0), srgb("#6a1c2a", "cloth_plain")
        p.box((-a, -b, 0), (a, b, c), "walnut", box, skip="bt")
        p.box((a - 0.006, b - 0.006, 0.0), (-a + 0.006, -b + 0.006, c), "walnut", dim(box, 0.6), skip="bt")
        level(p, -a + 0.006, -b + 0.006, a - 0.006, b - 0.006, c - 0.018, "cloth_plain", velvet)
        for x0, y0, x1, y1 in ((-a, -b, a, -b + 0.006), (-a, b - 0.006, a, b), (-a, -b, -a + 0.006, b), (a - 0.006, -b, a, b), (-0.003, -b, 0.003, b)):
            level(p, x0, y0, x1, y1, c, "walnut", dim(box, 1.2))
        with at(p, (0, b, c), pitch=-104):
            p.box((-a, -2 * b, 0), (a, 0, 0.012), "walnut", box)
            p.poly([(a - 0.01, -2 * b + 0.01, -0.0006), (-a + 0.01, -2 * b + 0.01, -0.0006), (-a + 0.01, -0.012, -0.0006), (a - 0.01, -0.012, -0.0006)], "chrome", (0.62, 0.62, 0.62, 0))
        beads = [(0.05, 0.0, c - 0.012), (0.045, -0.04, c - 0.01), (0.03, -b - 0.003, c + 0.002), (0.02, -b - 0.012, 0.03), (0.012, -b - 0.02, 0.005), (-0.02, -b - 0.045, 0.004), (0.012, -b - 0.065, 0.004), (0.045, -b - 0.045, 0.004)]
        run = np.array(beads)
        q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
        t = np.linspace(0, q[-1], 25)  # pearls: one string, light and dark by turns
        p.tube(np.stack([np.interp(t, q, run[:, k]) for k in range(3)], -1), np.where(np.arange(25) % 2, 0.0056, 0.0026), "trim", 3, (0.66, 0.62, 0.55, 0), caps=False)
        for x, y in ((-0.06, -0.02), (-0.035, 0.02)):
            ball(p, (x, y, c - 0.013), 0.007, "chrome", srgb("#c09a40", "chrome"), 5, 3)
    with at(p, (0.02, -0.30, 0.004), 68):  # brush, comb
        p.lathe([(0.03, 0.006), (0.034, 0.014), (0.028, 0.022), (0.0005, 0.024)], "walnut", 10, tint=(0.4, 0.26, 0.2, 0))
        p.lathe([(0.024, -0.004), (0.026, 0.007)], "rubber", 8)
        p.tube([(0, -0.03, 0.013), (0, -0.075, 0.01), (0, -0.14, 0.01)], [0.012, 0.008, 0.011], "walnut", 6, (0.4, 0.26, 0.2, 0))
    with at(p, (0.235, -0.34, 0.002), -14):
        p.box((-0.075, 0.006, 0), (0.075, 0.016, 0.004), "plastic", srgb("#4a2a18", "plastic"), skip="b")
        for k in range(14):
            x = -0.07 + 0.0105 * k
            level(p, x, -0.014, x + 0.005, 0.006, 0.003, "plastic", srgb("#4a2a18", "plastic"))
    p.lathe([(0.02, 0), (0.03, 0.012), (0.03, 0.035), (0.01, 0.05), (0.01, 0.058)], "glass_dark", 8, (-0.06, -0.13, 0.002), (1, 0.62, 0.28, 0))  # scent, and its bulb
    p.lathe([(0.012, 0.058), (0.012, 0.074), (0.0005, 0.076)], "chrome", 6, (-0.06, -0.13, 0.002), srgb("#b08a40", "chrome"))
    ball(p, (-0.02, -0.135, 0.068), 0.015, "cloth_plain", srgb("#8a3040", "cloth_plain"), 6, 4)
    p.lathe([(0.026, 0), (0.028, 0.034), (0.03, 0.036), (0.03, 0.05), (0.0005, 0.052)], "plastic", 9, (0.065, -0.16, 0.002), srgb("#c8a6a0", "plastic"))
    for x, y, yaw, w, h, kind, frame in ((0.40, -0.13, -20, 0.16, 0.2, "four", 0), (0.25, -0.10, -8, 0.12, 0.16, "nurse", 1), (0.33, -0.25, -24, 0.09, 0.11, "school2", 1)):
        with at(p, (x, y, 0), yaw):
            photo(p, w, h, kind, "metal" if frame else "walnut", srgb("#a8843c", "metal") if frame else PLAIN, 0.012, 0.0 if w < 0.1 else 0.008, stand=True)


def yesterday(p: Mesh) -> None:
    """On the chair: his flannel shirt over its back, work trousers, the belt with his tools, where the seat is at 0.485."""
    def shirt(u: np.ndarray, v: np.ndarray) -> np.ndarray:  # over the top slat, longer behind
        s = (v - 0.42) * 0.92
        x = (u - 0.5) * (0.43 + 0.05 * np.cos(v * 7)) + 0.012 * np.sin(v * 9)
        y = np.where(s < 0, 0.203, np.where(s < 0.05, 0.203 + s * 1.5, 0.283)) + 0.012 * np.sin(u * 17 + v * 3) * (np.abs(s - 0.02) > 0.06) - np.where(s < 0, 0.05 * np.clip(-s, 0, 1), 0)
        z = 1.012 - np.where(s < 0, -s, np.where(s < 0.05, 0, s - 0.05)) + 0.012 * np.sin(u * math.pi)
        return np.c_[x, y, z]
    cells(p, shirt, 8, 10, "cloth_plain", lambda i, j: srgb(("#a02422", "#5a1a1a", "#1a1516")[i % 2 + j % 2], "cloth_plain"))
    p.tube([(-0.2, 0.185, 0.97), (-0.245, 0.165, 0.80), (-0.225, 0.14, 0.60)], [0.045, 0.045, 0.034], "cloth_plain", 6, srgb("#6a1c1c", "cloth_plain"))
    with at(p, (0.01, -0.02, 0.485), 6):
        p.bevel_box((-0.175, -0.15, 0), (0.175, 0.15, 0.05), 0.022, "cloth_plain", srgb("#34435a", "cloth_plain"))
        p.grid(lambda u, v: np.c_[-0.13 + 0.15 * (1 - u), -0.145 - 0.035 * np.sin(np.clip(v * 3, 0, 1.57)), 0.045 - 0.36 * v + 0.004 * np.sin(u * 9)], 3, 5, "cloth_plain", srgb("#2e3c52", "cloth_plain"))
    hide = srgb("#7a4a26", "plastic")
    with at(p, (0.06, -0.05, 0.54), -14):  # the belt
        t = np.linspace(-0.6, 3.9, 13)
        for a, b in pairwise(t):
            q, o = ([(m * math.cos(k), (m - 0.05) * math.sin(k)) for k in (a, b)] for m in (0.15, 0.147))
            p.poly([(*q[0], 0.0), (*q[1], 0.0), (*q[1], 0.045), (*q[0], 0.045)], "plastic", hide)
            p.poly([(*o[1], 0.0), (*o[0], 0.0), (*o[0], 0.045), (*o[1], 0.045)], "plastic", dim(hide, 0.7))
        for x, yaw, wide in ((0.075, 8, 0.12), (-0.07, -12, 0.1)):  # pouches, falling over the edge of the seat
            with at(p, (x, -0.115, 0.045), yaw):
                p.box((-wide / 2, -0.055, -0.14), (wide / 2, 0.0, 0.0), "plastic", dim(hide, 1.1), skip="t")
                level(p, -wide / 2, -0.055, wide / 2, 0, -0.02, "plastic", dim(hide, 0.25))
                p.box((-wide / 2 - 0.002, -0.058, -0.05), (wide / 2 + 0.002, -0.054, -0.035), "plastic", dim(hide, 0.7), skip="k")
        p.tube([(0.10, -0.14, -0.04), (0.13, -0.135, 0.12)], 0.011, "oak", 6, (0.5, 0.42, 0.3, 0))
        p.tube([(0.05, -0.14, -0.02), (0.045, -0.14, 0.07)], [0.012, 0.013], "plastic", 6, srgb("#c04a18", "plastic"))
        for x in (-0.085, -0.055):
            p.tube([(x, -0.145, -0.03), (x * 1.15, -0.15, 0.055)], 0.0075, "plastic", 5, srgb("#a81c1c", "plastic"))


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
    y = 4.62
    for k in range(3):  # most of these hang behind the leaves: only the near sleeve of each is made
        y += 0.2 + 0.012 * (k % 3)
        with at(p, (rail, y, 1.68), 7 * (-1) ** k):
            hung(p, 0.42, 0.62, srgb(his_[k % 4], "cloth_plain"), k, sleeves=0.5, deep=0.06, n=4, sides=(-1,))
    y = 5.36
    for k, (long, sl, hue) in enumerate(zip((1.02, 0.86, 1.08, 0.9, 1.0), (0.5, 0.0, 0.2, 0.46, 0.0), hers_)):
        y += 0.128
        with at(p, (rail, y, 1.68), (-14, 10, -7, 13, -4)[k]):
            hung(p, 0.39, long, srgb(hue, "cloth_plain"), k * 2 + 1, "floral" if k == 2 else "cloth_plain", sl, 0.052, 1.12, 6, (-1,))
    with at(p, (rail - 0.17, 5.435, 1.655)):  # ties over one hanger, knotted for good
        p.tube([(-0.1, 0, 0), (0.12, 0, 0)], 0.003, "metal", 3, caps=False)
        for k, hue in enumerate(("#7a1c22", "#2a3e6a", "#8a7a34")):
            x = -0.075 + 0.055 * k
            cells(p, lambda u, v, x=x, k=k: np.c_[x + (u - 0.5) * np.interp(v, [0, 0.06, 0.6, 1], [0.0, 0.07, 0.045, 0.034]), -0.012 - 0.006 * k + 0 * u, 0.004 - (0.66 - 0.05 * k) * (1 - v)], 1, 4, "cloth_plain", lambda i, j, k=k, hue=hue: dim(srgb(hue, "cloth_plain"), 1.25 if j % 2 == k % 2 else 0.95))
    # On the shelf
    with at(p, (-2.11, 5.90, 1.76), 8):
        p.lathe([(0.15, 0), (0.15, 0.13)], "paper", 12, tint=ink("#8a9a9c"))
        p.lathe([(0.156, 0.10), (0.156, 0.15), (0.0005, 0.151)], "paper", 12, tint=ink("#c8b8a0"))
        p.box((-0.158, -0.012, 0.10), (0.158, 0.012, 0.1525), "cloth_plain", srgb("#7a2a3a", "cloth_plain"), skip="b")
        with at(p, (0.01, 0.0, 0.153), -14):
            p.lathe([(0.115, 0), (0.12, 0.086), (0.12, 0.115), (0.0005, 0.116)], "paper", 10, tint=ink("#9a5a5e"))
    with at(p, (-2.1, 5.45, 1.76), 90):  # a suitcase nobody has used this year
        p.bevel_box((-0.24, -0.18, 0), (0.24, 0.18, 0.15), 0.02, "plastic", srgb("#5a4630", "plastic"))
        p.tube([(-0.05, 0.18, 0.075), (-0.04, 0.205, 0.075), (0.04, 0.205, 0.075), (0.05, 0.18, 0.075)], 0.007, "plastic", 4, srgb("#2a1c12", "plastic"), caps=False)
        for s in (-1, 1):
            p.box((s * 0.16 - 0.015, 0.178, 0.06), (s * 0.16 + 0.015, 0.186, 0.1), "chrome", srgb("#b08a40", "chrome"), skip="f")
    # Shoes
    for z in (0.10, 0.27):
        for x in (-2.44, -2.26):
            p.tube([(x, 4.72, z + 0.03 * (x > -2.4)), (x, 5.43, z + 0.03 * (x > -2.4))], 0.006, "metal", 4, srgb("#8a8a88", "metal"), caps=False)
    for y in (4.72, 5.43):
        p.tube([(-2.46, y, 0), (-2.42, y, 0.33), (-2.24, y, 0.36), (-2.22, y, 0)], 0.007, "metal", 4, srgb("#8a8a88", "metal"), caps=False)
    for y, z, hue, heel in ((5.36, 0.28, "#5a2430", 0.09), (5.26, 0.28, "#5a2430", 0.09), (5.35, 0.108, "#17171a", 0.02), (5.23, 0.108, "#17171a", 0.02)):
        with at(p, (-2.35, y, z), -90, pitch=-8):
            shoe(p, srgb(hue, "plastic"), y < 5.3, 0.23, heel=heel, plain=True)
    # Hidden badly: four boxes under a sheet that is too short
    boxes = ((-2.25, 5.645, 0.24, 0.34, 0.27, 2), (-2.27, 5.90, 0.2, 0.30, 0.42, 1), (-2.24, 6.09, 0.14, 0.36, 0.24, 4))
    for x, y, w, d, h, k in boxes:
        with at(p, (x, y, 0), -90):
            present(p, w, d, h, rng, k, bow=False, pattern="plain" if k == 2 else "stripes")
    def cover(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = np.where(v < 0.01, -2.402, -2.402 + 0.45 * (v - 1 / 7)), 6.185 - 0.68 * u
        z = np.full(len(u), 0.02)
        for bx, by, w, d, h, _ in boxes:
            out = np.maximum(np.abs(x - bx) - d / 2, 0) + np.maximum(np.abs(y - by) - w / 2, 0)
            z = np.maximum(z, h + 0.014 - out * 3.2)
        front = v < 0.01  # it hangs a hand down over their fronts and no further
        z = z - front * (0.075 + 0.03 * np.sin(y * 21) + 0.02 * np.sin(y * 47))
        return np.c_[x - front * (0.034 + 0.006 * np.sin(y * 40)), y, np.maximum(z, 0.012) + 0.005 * np.sin(x * 30 + y * 17)]
    cells(p, lambda u, v: cover(np.interp(u, np.linspace(0, 1, 13), CUTS), v), 12, 7, "cloth_plain", lambda i, j: dim((0.8, 0.8, 0.78, 0), 1.0 if (i + j) % 3 else 0.93))


CUTS = np.array([0, 0.03, 0.16, 0.24, 0.265, 0.29, 0.42, 0.55, 0.585, 0.62, 0.78, 0.94, 1.0])
"""Where the cloth over the presents is folded across: at the edges of the boxes under it."""


def corner(p: Mesh) -> None:
    """Behind the door on her side: the other uniform, ironed, and the shoes she has just whitened."""
    with on(p, "W", -6.15, 4.83, 1.80):
        ball(p, (0, -0.012, 0.018), 0.014, "metal", srgb("#8a7650", "metal"), 6, 3)
        white: Tint = (0.60, 0.60, 0.58, 0)
        with at(p, (0, -0.075, 0)):
            hung(p, 0.43, 0.92, white, 3, "trim", sleeves=0.17, deep=0.055, flare=1.1, n=12, waist=0.72)
            for s in (-1, 1):  # collar, open at the throat
                p.poly([(s * 0.004, -0.044, -0.20), (s * 0.075, -0.046, -0.155), (s * 0.07, -0.034, -0.10), (s * 0.022, -0.030, -0.082)][::s], "trim", dim(white, 1.12))
            t = np.linspace(math.pi, 2 * math.pi, 9)
            belt = [np.c_[0.159 * np.cos(t), 0.050 * np.sin(t), np.full(9, -0.465 - q)] for q in (0.034, 0.0)]
            p.add(np.vstack(belt), [(q, q + 1, 10 + q, 9 + q) for q in range(8)], "trim", dim(white, 0.8), smooth=True)
            for k in range(3):
                quad(p, -0.006, -0.226 - 0.075 * k, 0.006, -0.214 - 0.075 * k, "trim", (0.36, 0.35, 0.32, 0), -0.0465 - 0.001 * k)
            quad(p, -0.13, -0.27, -0.07, -0.262, "plastic", srgb("#2a4a7a", "plastic"), -0.048)
            quad(p, -0.13, -0.262, -0.07, -0.245, "plastic", (0.9, 0.9, 0.88, 0), -0.048)
    with at(p, (-5.86, 4.86, 0.001), -78):
        for k, (dx, yaw) in enumerate(((0, 0), (0.05, 9))):
            with at(p, (dx, 0.02 * k, 0.002 * k), yaw):
                p.box((-0.27, -0.19, 0), (0.27, 0.19, 0.002), "paper", ink("#b8b4a6"), skip="b")
        with at(p, (0.05, 0.02, 0.0046), 9):
            for i, (x0, y0, x1, y1, c) in enumerate(((-0.25, 0.13, 0.25, 0.17, "#3a3a3c"), (-0.25, -0.02, -0.02, 0.11, "#77767a"), (0.01, 0.06, 0.25, 0.11, "#96948e"), (0.01, -0.02, 0.25, 0.03, "#96948e"), (-0.25, -0.17, -0.1, -0.05, "#96948e"), (-0.08, -0.17, 0.08, -0.05, "#96948e"), (0.1, -0.17, 0.25, -0.05, "#8a8884"))):
                level(p, x0, y0, x1, y1, 0.0004 + 0.0001 * i, "paper", ink(c))
        for x, yaw, left in ((-0.075, 5, True), (0.045, -4, False)):
            with at(p, (x, 0.0, 0.006), yaw):
                shoe(p, (0.62, 0.61, 0.58, 0), left, 0.25, (0.44, 0.42, 0.38, 0), mat="trim")
        p.lathe([(0.02, 0), (0.021, 0.075), (0.012, 0.088)], "plastic", 9, (0.17, 0.07, 0.006), (0.85, 0.84, 0.8, 0))  # the whitening, its sponge beside it
        p.lathe([(0.0212, 0.02), (0.0214, 0.058)], "paper", 9, (0.17, 0.07, 0.006), ink("#2a5a8a"))
        p.tube([(0.2, -0.03, 0.018), (0.215, -0.075, 0.018)], [0.013, 0.013], "plastic", 7, srgb("#2a5a8a", "plastic"))
        with at(p, (0.17, -0.12, 0.006), 30):
            crumple(p, 0.03, (0.95, 0.93, 0.86, 0), 5)


def parents(a: Asset) -> None:
    p, rng, first = a.near, np.random.default_rng(64), len(a.near.faces)
    with on(p, "W", -6.15, BED):
        bed(p)
    a.solid_box(-6.15, BED - WIDE / 2 - 0.03, -4.2, BED + WIDE / 2 + 0.03, 0.6)
    # Her table, and his, which has only what room there was
    with on(p, "W", -6.15, 5.49):
        stand(p, 0.44)
        with at(p, (-0.03, -0.15, 0.54)):
            lamp(a, 0.76, 0.4)
        with at(p, (0, 0, 0.541)):
            hers(p)
    a.solid_box(-6.15, 5.25, -5.70, 5.73, 0.6)
    with on(p, "W", -6.15, 7.27):
        stand(p, 0.25)
        with at(p, (0.0, -0.14, 0.54)):
            lamp(a, 0.63, 0)
        with at(p, (0, 0, 0.541)):
            his(p)
    a.solid_box(-6.15, 7.13, -5.70, 7.42, 0.6)
    # Chest and mirror on the hall wall
    with on(p, "S", -3.82, 4.40):
        chest(p)
        with at(p, (0, 0, 0.84)):
            on_chest(p)
        with at(p, (0, 0, 1.02)):
            mirror(p, 0.60, 0.82)
    a.solid_box(-4.36, 4.40, -3.28, 4.84, 0.9)
    with at(p, (-2.97, 6.95, 0), -37):
        chair_(p)
        a.solid_box(-0.22, -0.22, 0.22, 0.28, 1.0)
        yesterday(p)
    with on(p, "E", -2.6, 6.42, 0.0), at(p, (0, -0.075, 0), pitch=-6):
        spirit_level(p)
    curtains(p)
    closet(a, rng)
    fill(p, rng)
    wrapping(p, rng)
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
        p.lathe([(0.17, 0), (0.16, 0.035), (0.10, 0.082), (0.0005, 0.098)], "trim", 12, tint=(0.56, 0.54, 0.48, 0))
        ball(p, (0, 0, 0.104), 0.012, "chrome", srgb("#b08a40", "chrome"), 6, 3)
    woven(p, first)
