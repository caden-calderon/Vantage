"""What stands and hangs behind a house: things put out in October and not thought of since. x runs along the wall being built, z0 is the ground. Pale, for nothing lights them but the snow."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from kit import PLAIN
from shell import House, Tint, hue

ZINC, STRAW, STICK = hue("#c2c6c6", "metal"), hue("#cdb273", "cloth_plain"), hue("#c0a276", "paint")


def cap(h: House, points: Sequence[Sequence[float]], w: float, tall: float, tag: str) -> None:
    if h.fine:
        h.snow_bar(points, w, tall, 0.07, tag)


def pressed(h: House, profile: Sequence[tuple[float, float]], mat: str, sides: int, tint: Tint) -> None:
    """Turned, but with a crease wherever the profile bends: sheet, not dough."""
    for a, b in itertools.pairwise(profile):
        h.m.lathe([a, b], mat, sides, tint=tint)


def broom(h: House, x: float, z0: float, out: float = 0.34, tall: float = 1.42) -> None:
    """A corn broom, leaning."""
    m = h.m
    with h.at((x, -out, z0), 0, -math.degrees(math.asin((out - 0.014) / tall))):
        m.tube([(0, 0, 0.3), (0, 0, tall)], 0.0125, "paint", 8 if h.fine else 3, STICK)
        rows = ((0.0, 0.17, 0.035), (0.12, 0.155, 0.04), (0.24, 0.1, 0.036), (0.31, 0.035, 0.028), (0.37, 0.017, 0.017))
        v = [(s * a, t * b, z) for z, a, b in rows for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        m.add(np.array(v), [(4 * k + i, 4 * k + (i + 1) % 4, 4 * k + 4 + (i + 1) % 4, 4 * k + 4 + i) for k in range(len(rows) - 1) for i in range(4)], "cloth_plain", STRAW)
        if h.fine:
            for z, a in ((0.2, 0.123), (0.25, 0.098)):  # sewn twice across
                m.box((-a, -0.043, z), (a, 0.043, z + 0.008), "cloth_plain", hue("#a8483a", "cloth_plain"), skip="lr")
    cap(h, [(x - 0.09, -out + 0.07, z0 + 0.25), (x, -out + 0.085, z0 + 0.32), (x + 0.09, -out + 0.07, z0 + 0.25)], 0.07, 0.022, f"broom{x:.1f}")


def hose(h: House, x: float, z: float) -> None:
    """The garden hose, coiled on its bracket."""
    if not h.fine:
        return
    m, green = h.m, hue("#8fae7c", "plastic")
    m.box((x - 0.11, -0.012, z + 0.09), (x + 0.11, 0, z + 0.17), "metal", ZINC, skip="k")
    m.box((x - 0.09, -0.15, z + 0.125), (x + 0.09, -0.01, z + 0.14), "metal", ZINC, skip="k")
    m.box((x - 0.09, -0.156, z + 0.125), (x + 0.09, -0.15, z + 0.185), "metal", ZINC)
    t = np.linspace(0, 1, 78)
    a = t * 2 * math.pi * 4.3 + math.pi / 2
    r = 0.185 + 0.018 * np.sin(t * 23) + 0.02 * t
    line = np.stack([x + r * np.cos(a), -0.03 - 0.1 * t, z - 0.045 + r * 1.18 * np.sin(a) * np.where(np.sin(a) < 0, 1.12, 0.9)], -1)
    end = line[-1]
    tail = [end + (0.02, -0.01, -0.12), end + (0.05, -0.006, -0.3), end + (0.03, 0.0, -0.42)]
    m.tube(np.vstack([line, tail]), 0.0105, "plastic", 6, green)
    m.tube([tail[-1], tail[-1] - (0.004, 0, 0.07)], [0.013, 0.008], "metal", 10, hue("#b08c45", "metal"))
    arc = np.linspace(0.75 * math.pi, 0.25 * math.pi, 5)
    cap(h, [(x + 0.195 * math.cos(q), -0.085, z - 0.035 + 0.207 * math.sin(q)) for q in arc], 0.12, 0.05, "hose")


def pool(h: House, x: float, z0: float, r: float = 0.6) -> None:
    """The children's paddling pool, stood against the wall with its bottom to us."""
    lean, blue = math.radians(76), hue("#a9cbd8", "plastic")
    y, z = -r * math.cos(lean) - 0.012, z0 + r * math.sin(lean)
    n = 36 if h.fine else 12
    with h.at((x, y, z), 0, math.degrees(lean)):
        pressed(h, [(r - 0.02, -0.004), (r + 0.012, 0.0), (r + 0.012, 0.014), (r - 0.012, 0.022), (r - 0.05, 0.19), (r - 0.064, 0.204), (r * 0.66, 0.204), (r * 0.64, 0.19), (r * 0.44, 0.19), (r * 0.42, 0.204), (0, 0.204)], "plastic", n, blue)
    arc = np.linspace(0.79 * math.pi, 0.21 * math.pi, 11)
    cap(h, [(x + (r - 0.02) * math.cos(q), y + (r - 0.02) * math.sin(q) * math.cos(lean) - 0.085, z + (r - 0.018) * math.sin(q) * math.sin(lean) + 0.018) for q in arc], 0.18, 0.07, "pool")
    if h.fine:
        h.a.solid_box(x - r * 0.8, 2 * y - 0.15, x + r * 0.8, 0)


def tub(h: House, x: float, z: float, r: float = 0.27) -> None:
    """A zinc wash tub on its nail."""
    n = 28 if h.fine else 10
    with h.at((x, 0, z), 0, 90):
        pressed(h, [(r + 0.012, 0.004), (r + 0.02, 0.012), (r + 0.012, 0.022), (r, 0.024), (r - 0.012, 0.09), (r - 0.007, 0.1), (r - 0.014, 0.11), (r - 0.034, 0.215), (r - 0.046, 0.225), (r - 0.06, 0.212), (0, 0.212)], "metal", n, ZINC)
    if h.fine:
        a = np.linspace(0, math.pi, 9)
        h.m.tube(np.stack([x + 0.05 * np.cos(a), 0 * a - 0.02, z + r + 0.008 + 0.045 * np.sin(a)], -1), 0.005, "metal", 6, ZINC, caps=False)
        h.m.tube([(x, 0, z + r + 0.044), (x, -0.035, z + r + 0.05)], 0.004, "metal", 6, hue("#8d8f90", "metal"))
    arc = np.linspace(0.72 * math.pi, 0.28 * math.pi, 7)
    cap(h, [(x + (r - 0.012) * math.cos(q), -0.1, z + (r - 0.014) * math.sin(q)) for q in arc], 0.17, 0.05, "tub")


def dishes(h: House, x: float, y: float, z: float) -> None:
    """Two bowls for a cat that is not hers."""
    if not h.fine:
        return
    for dx, r, tint in ((0, 0.085, hue("#e6e3da", "enamel")), (0.2, 0.07, hue("#a9c0cf", "enamel"))):
        h.m.lathe([(r * 0.7, 0), (r, 0.045), (r * 1.06, 0.05), (r * 0.97, 0.048), (r * 0.9, 0.034)], "enamel", 20, (x + dx, y + dx * 0.3, z - 0.004), tint)
        h.m.lathe([(r * 0.93, 0.032), (r * 0.6, 0.046), (0, 0.05)], "snow", 14, (x + dx, y + dx * 0.3, z - 0.004))


def dial(h: House, x: float, z: float, r: float = 0.1) -> None:
    """A round thermometer where one sees it from the sink."""
    if not h.fine:
        return
    dark = hue("#3a3c3e", "paint")
    with h.at((x, 0, z), 0, 90):
        h.m.lathe([(r, 0), (r, 0.02), (r * 0.94, 0.026), (r * 0.9, 0.02)], "metal", 24, tint=ZINC)
        h.m.lathe([(r * 0.9, 0.02), (0, 0.0201)], "enamel", 24, tint=hue("#efece2", "enamel"))
        for q in np.linspace(-0.75, 0.75, 9) * math.pi:
            u = np.array([math.sin(q), math.cos(q), 0]) * r
            h.m.tube([u * 0.7 + (0, 0, 0.0215), u * 0.84 + (0, 0, 0.0215)], 0.0018, "paint", 4, dark, caps=False)
        q = -0.42 * math.pi
        h.m.tube([(0, 0, 0.023), (0.68 * r * math.sin(q), 0.68 * r * math.cos(q), 0.023)], [0.004, 0.0012], "paint", 5, hue("#a8382c", "paint"))


def trellis(h: House, x: float, z0: float, w: float = 0.96, tall: float = 1.95) -> None:
    """Hers: a white trellis with the canes of a rose, tied up in some other autumn."""
    m, white = h.m, hue("#d3d0c5", "trim", 0.3)
    for k in range(4):
        c = x - w / 2 + w * k / 3
        m.box((c - 0.017, -0.052, z0), (c + 0.017, -0.036, z0 + tall), "trim", white)
    for k in range(6):
        c = z0 + 0.22 + (tall - 0.34) * k / 5
        m.box((x - w / 2 - 0.05, -0.066, c - 0.015), (x + w / 2 + 0.05, -0.052, c + 0.015), "trim", white)
        cap(h, [(x - w / 2 - 0.045, -0.058, c + 0.015), (x + w / 2 + 0.045, -0.058, c + 0.015)], 0.02, 0.016, f"trellis{k}")
    if not h.fine:
        return
    for s in (-1, 1):  # blocks that hold it off the wall
        for c in (z0 + 0.4, z0 + tall - 0.25):
            m.box((x + s * w / 2 - 0.02, -0.04, c), (x + s * w / 2 + 0.02, 0, c + 0.04), "trim", white, skip="k")
    rng, cane = h.rand("rose"), hue("#8c7560", "paint")
    for k, (a, b, up) in enumerate(((-0.12, -0.42, 1.0), (0.0, 0.12, 1.06), (0.1, 0.46, 0.86), (0.04, -0.12, 0.6))):
        t = np.linspace(0, 1, 13)
        line = np.stack([x + a + (b - a) * t**0.8 + 0.045 * np.sin(t * 9 + k * 2), -0.078 - 0.02 * np.sin(t * 7 + k), z0 - 0.1 + tall * up * t], -1)
        line[-1] += (0.05 * np.sign(b), -0.03, -0.04)
        m.tube(line, np.linspace(0.011, 0.004, 13), "paint", 6, cane)
        for q in rng.integers(4, 12, 3):  # side shoots, hips left on some
            p = line[q]
            e = p + (rng.choice((-1, 1)) * rng.uniform(0.07, 0.16), -rng.uniform(0.01, 0.05), rng.uniform(0.02, 0.09))
            m.tube([p, (p + e) / 2 + (0, 0, 0.015), e], [0.0045, 0.0035, 0.0025], "paint", 4, cane)
            if rng.random() < 0.6:
                m.lathe([(0, -0.014), (0.0095, -0.004), (0.008, 0.008), (0.003, 0.014)], "plastic", 8, tuple(e), hue("#a83a24", "plastic"))


def pots(h: House, x: float, z0: float) -> None:
    """Flower pots turned over for the winter, and her watering can."""
    m, n = h.m, 20 if h.fine else 7
    clay = hue("#c08262", "paint")
    pot = [(0.128, 0), (0.13, 0.045), (0.116, 0.047), (0.086, 0.2), (0.0, 0.201)]
    m.lathe(pot, "paint", n, (x, -0.24, z0), clay)
    m.lathe([(r * 1.02, z) for r, z in pot], "paint", n, (x + 0.004, -0.242, z0 + 0.052), hue("#b27557", "paint"))
    m.lathe([(r * 0.8, z * 0.8) for r, z in pot], "paint", n, (x - 0.23, -0.17, z0), hue("#c98e6c", "paint"))
    c = np.array([x + 0.36, -0.22, z0])
    m.lathe([(0.105, 0), (0.108, 0.01), (0.1, 0.02), (0.1, 0.2), (0.106, 0.206), (0.09, 0.225)], "metal", n, tuple(c), ZINC)
    m.tube([c + (0.09, -0.01, 0.05), c + (0.2, -0.03, 0.15), c + (0.28, -0.045, 0.27)], [0.02, 0.014, 0.012], "metal", 10 if h.fine else 4, ZINC)
    m.lathe([(0.012, 0), (0.04, 0.03), (0.0, 0.036)], "metal", 14 if h.fine else 5, tuple(c + (0.28, -0.045, 0.262)), ZINC)
    if h.fine:
        a = np.linspace(-0.35, math.pi * 0.95, 11)
        m.tube(np.stack([c[0] - 0.07 - 0.11 * np.sin(a) * 0.9, 0 * a + c[1], c[2] + 0.17 - 0.11 * np.cos(a)], -1), 0.007, "metal", 7, ZINC)
        for p, r, thick in (((x + 0.004, -0.242, z0 + 0.25), 0.088, 0.055), ((x - 0.23, -0.17, z0 + 0.159), 0.071, 0.05), (tuple(c + (0, 0, 0.215)), 0.098, 0.06)):
            first = len(m.faces)
            m.lathe([(r * 0.96, -0.004), (r * 1.06, 0.012), (r * 0.94, thick * 0.7), (r * 0.5, thick), (0, thick * 1.04)], "snow", 16, p, PLAIN)
            from shell import rimmed

            rimmed(m, first, wide=0.012)


__all__ = ["Tint", "broom", "dial", "dishes", "hose", "pool", "pots", "trellis", "tub"]
