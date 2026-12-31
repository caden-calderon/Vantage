"""The lawn chair of the man with the plastic figures. It stands in the room of the picture and twice by the fire, so it needs nothing but the kit: tools/backs/by_party.py cannot have what tools/rooms has."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from kit import Mesh, Tint, srgb

ALU = srgb("#b4b6b6", "metal")


def dim(t: Sequence[float], k: float) -> Tint:
    return (*(min(1.0, c * k) for c in t[:3]), t[3])


def bend(points: Sequence[Sequence[float]], fine: int = 4) -> np.ndarray:
    """An easy curve through the points (Catmull and Rom)."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)


def lawn_chair(p: Mesh, sides: int = 12, fine: int = 4) -> None:
    """The man with the plastic figures sits on this in his yard in June and in December: bent tube, webbing in orange and white, one strap replaced."""
    r = 0.0125
    for s in (-1, 1):
        x = s * 0.262
        p.tube(bend([(x, 0.27, 0.0), (x, 0.262, 0.03), (x, 0.02, 0.30), (x, -0.235, 0.575), (x, -0.265, 0.622), (x, -0.235, 0.645), (x, 0.17, 0.645)], fine), r, "metal", sides, ALU)
        p.tube(bend([(x * 0.93, -0.255, 0.0), (x * 0.93, -0.245, 0.03), (x * 0.93, 0.06, 0.335), (x * 0.93, 0.235, 0.66), (x * 0.93, 0.33, 0.90), (x * 0.86, 0.345, 0.925), (0, 0.348, 0.93)], fine), r, "metal", sides, ALU)
        p.bevel_box((x - 0.026, -0.215, 0.655), (x + 0.026, 0.125, 0.674), 0.007, "plastic", srgb("#e6e2d8", "plastic"))
        p.tube([(x * 0.86, -0.215, 0.405), (x * 0.86, 0.165, 0.375)], r, "metal", sides, ALU)
    for y, z in ((0.27, 0.012), (-0.255, 0.012)):
        p.tube([(-0.262, y, z), (0.262, y, z)], r * 0.95, "metal", sides, ALU, caps=False)
    for y, z in ((-0.215, 0.405), (0.165, 0.375)):
        p.tube([(-0.226, y, z), (0.226, y, z)], r, "metal", sides, ALU, caps=False)
    one, two, new = srgb("#d8661e", "plastic"), srgb("#e6e0d2", "plastic"), srgb("#3a6a48", "plastic")

    def web(a: np.ndarray, b: np.ndarray, side: np.ndarray, up: np.ndarray, wide: float, phase: int, n: int, t: Tint) -> None:
        s = np.linspace(0, 1, n * 2 + 1)
        over = 0.0022 * np.cos(s * n * math.pi + phase * math.pi)
        sag = -0.016 * np.sin(s * math.pi)
        c = a + np.outer(s, b - a) + np.outer(over + sag, up)
        v = np.vstack([c - side * wide / 2, c + side * wide / 2])
        m = len(s)
        f = [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)]
        if np.cross(b - a, side) @ up < 0:
            f = [q[::-1] for q in f]
        p.add(v, f, "plastic", t, smooth=True)
        p.add(v - up * 0.0012, [q[::-1] for q in f], "plastic", dim(t, 0.75), smooth=True)

    ex = np.array((1.0, 0, 0))
    for lo, hi in ((np.array((0, -0.222, 0.417)), np.array((0, 0.172, 0.387))), (np.array((0, 0.128, 0.468)), np.array((0, 0.332, 0.905)))):  # seat, back
        way = hi - lo
        long = float(np.linalg.norm(way))
        way /= long
        up = np.cross(ex, way)
        rows = 6
        for i in range(rows):
            c = lo + way * long * (i + 0.5) / rows
            web(c - ex * 0.236, c + ex * 0.236, way, up, 0.052, i, 5, two if i % 2 else one)
        for i in range(5):
            c = ex * (-0.18 + 0.09 * i)
            web(lo + c, hi + c, -ex, up, 0.052, i + 1, rows, new if i == 3 and lo[1] < 0 else one if i % 2 else two)
