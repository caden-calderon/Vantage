"""Steps, rails, posts, ironwork, and the small boxes screwed to a house."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from kit import PLAIN
from roof import heap
from shell import BLACK, WHITE, House, Tint, hue


def stoop(h: House, x0: float, x1: float, back: float, deep: float, z: float, risers: int, tread: float = 0.28, steps: tuple[float, float] | None = None, mat: str = "brick", tint: Tint = PLAIN, top: str = "concrete",
          top_tint: Tint = PLAIN, snow: float = 0.055, solid: bool = True, closed: bool = False) -> list[tuple[float, float]]:
    """A platform against the wall at y = back and steps down from its front. Gives the (y, z) of every nosing, from the platform down."""
    m, front = h.m, back - deep
    a, b = steps or (x0, x1)
    m.box((x0, front, -0.3), (x1, back, z - 0.06), mat, tint, skip="bt" if closed else "kbt")
    m.box((x0 - 0.02, front - 0.025, z - 0.06), (x1 + 0.02, back, z), top, top_tint, skip="k" if h.fine else "kb")
    heap(h, x0 - 0.02, x1 + 0.02, front - 0.025, back - 0.01, z, snow, 0.012, 0.45, coarse=True, seed=1.1)
    if solid and h.fine:
        h.a.solid_box(x0, front, x1, back, z + snow * 0.6)
    noses = [(front, z)]
    for k in range(1, risers):
        t, y = z * (risers - k) / risers, front - k * tread
        m.box((a, y, -0.3), (b, y + tread, t - 0.04), mat, tint, skip="kbt")
        m.box((a - 0.015, y - 0.02, t - 0.04), (b + 0.015, y + tread, t), top, top_tint, skip="kb")
        # The middle has been walked on since: thinner there.
        heap(h, a - 0.01, b + 0.01, y - 0.02, y + tread, t, snow * 0.9, 0.01, 0.5, coarse=True, seed=k * 0.7)
        if solid and h.fine:
            h.a.solid_box(a, y, b, y + tread, t + snow * 0.6)
        noses.append((y, t))
    return noses


def back_stoop(h: House, x0: float, x1: float, wall: float, z: float, risers: int, snow: float = 0.1) -> None:
    """The kitchen door's step, behind the house: nobody has been out there today."""
    with h.at((0, wall, 0), 180):
        stoop(h, -x1, -x0, 0, 1.0, z, risers, mat="concrete", snow=snow)


def bar(h: House, a: Sequence[float], b: Sequence[float], w: float, mat: str, tint: Tint) -> None:
    """A thin square bar."""
    h.m.tube([a, b], w * 0.72, mat, 4 if h.fine else 3, tint, caps=False)


def rail(h: House, path: Sequence[Sequence[float]], tall: float = 0.86, kind: str = "iron", snow: float = 0.05, tint: Tint | None = None, posts: bool = True, solid: bool = True) -> None:
    """Along the floor line `path`: posts at its corners, balusters between, a snowed-over hand rail."""
    m = h.m
    wood = kind == "wood"
    t = tint or (WHITE if wood else BLACK)
    mat = "trim" if wood else "metal"
    p = [np.asarray(q, float) for q in path]
    for a, b in itertools.pairwise(p):
        long = float(np.linalg.norm(b - a))
        up = np.array([0, 0, 1.0])
        if wood:
            m.tube([a + up * tall, b + up * tall], [0.045, 0.045], mat, 4, t, caps=False)
            m.tube([a + up * 0.1, b + up * 0.1], [0.035, 0.035], mat, 4, t, caps=False)
        else:
            m.tube([a + up * tall, b + up * tall], 0.021, mat, 5 if h.fine else 3, t, caps=False)
            m.tube([a + up * 0.1, b + up * 0.1], 0.013, mat, 4 if h.fine else 3, t, caps=False)
        n = max(2, round(long / ((0.125 if wood else 0.115) * (1 if h.fine else 2.2))))
        for k in range(1, n):
            q = a + (b - a) * k / n
            w = 0.032 if wood else 0.013
            m.tube([q + up * 0.1, q + up * tall], w * (0.72 if h.fine else 1.2), mat, 4 if wood and h.fine else 3, t, caps=False)
        if snow:
            top = tall + (0.03 if wood else 0.018)
            h.snow_bar([a + up * top, b + up * top], 0.075 if wood else 0.046, snow, 0.16, f"rail{a[0]:.2f}{a[1]:.2f}", gaps=0.1 if not wood else 0)
        if solid and h.fine:
            d = (b - a)[:2]
            n2 = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6) * 0.05
            h.a.solid_poly([tuple(a[:2] - n2), tuple(b[:2] - n2), tuple(b[:2] + n2), tuple(a[:2] + n2)])
    if posts:
        for q in p:
            if wood:
                m.box((q[0] - 0.05, q[1] - 0.05, q[2] - 0.1), (q[0] + 0.05, q[1] + 0.05, q[2] + tall + 0.12), mat, t, skip="b")
                if h.fine:
                    heap(h, q[0] - 0.055, q[0] + 0.055, q[1] - 0.055, q[1] + 0.055, q[2] + tall + 0.12, 0.07, 0.01, 0.1, coarse=True)
            else:
                m.tube([q - (0, 0, 0.1), q + (0, 0, tall + 0.03)], 0.019, mat, 5 if h.fine else 3, t)


def iron_post(h: House, x: float, y: float, z0: float, z1: float, w: float = 0.26, turn: float = 0, tint: Tint = BLACK) -> None:
    """The wrought-iron column of a 1960s porch: two bars and scrolls between."""
    m = h.m
    with h.at((x, y, z0), turn):
        tall = z1 - z0
        for s in (-1, 1):
            bar(h, (s * w / 2, 0, 0), (s * w / 2, 0, tall), 0.022, "metal", tint)
        n = max(2, round(tall / 0.52))
        for k in range(n + 1):
            bar(h, (-w / 2, 0, 0.04 + (tall - 0.08) * k / n), (w / 2, 0, 0.04 + (tall - 0.08) * k / n), 0.014, "metal", tint)
        for k in range(n):
            c, step = 0.04 + (tall - 0.08) * (k + 0.5) / n, (tall - 0.08) / n
            s = 1 if k % 2 else -1
            t = np.linspace(-1, 1, 15 if h.fine else 5)
            # An S whose ends curl in.
            bend = np.sign(t) * np.abs(t) ** 1.0
            px = s * w * 0.3 * np.sin(bend * 4.3) * (1 - 0.35 * np.abs(t))
            pz = c + step * 0.40 * np.sin(bend * 2.0) / np.sin(2.0) * (1 - 0.0 * t)
            m.tube(np.stack([px, 0 * t, pz], -1), 0.0085, "metal", 3, tint, caps=False)
            if h.fine:
                m.tube(np.stack([-px * 0.55, 0 * t + 0.004, c + (pz - c) * 0.55], -1), 0.007, "metal", 3, tint, caps=False)


def post(h: House, x: float, y: float, z0: float, z1: float, w: float = 0.11, round_: bool = False, tint: Tint = WHITE) -> None:
    """A white porch post with a base and a cap."""
    m = h.m
    b = w * 1.35
    m.box((x - b / 2, y - b / 2, z0), (x + b / 2, y + b / 2, z0 + 0.12), "trim", tint, skip="b")
    m.box((x - b / 2, y - b / 2, z1 - 0.1), (x + b / 2, y + b / 2, z1), "trim", tint, skip="t")
    if round_:
        m.lathe([(w * 0.56, z0 + 0.12), (w * 0.5, z0 + 0.17), (w * 0.5, z0 + (z1 - z0) * 0.4), (w * 0.42, z1 - 0.16), (w * 0.52, z1 - 0.1)], "trim", 14 if h.fine else 6, (x, y, 0), tint)
    else:
        m.box((x - w / 2, y - w / 2, z0 + 0.12), (x + w / 2, y + w / 2, z1 - 0.1), "trim", tint, skip="bt")
    if h.fine:
        h.a.solid_circle((x, y), w * 0.7)


DIGITS = {
    "0": [[(0.5, 1), (0.15, 0.85), (0, 0.5), (0.15, 0.15), (0.5, 0), (0.85, 0.15), (1, 0.5), (0.85, 0.85), (0.5, 1)]],
    "1": [[(0.2, 0.8), (0.55, 1), (0.55, 0)]],
    "2": [[(0.05, 0.8), (0.3, 1), (0.75, 0.97), (0.92, 0.72), (0.6, 0.4), (0.05, 0), (1, 0)]],
    "3": [[(0.05, 0.9), (0.5, 1), (0.9, 0.78), (0.45, 0.54), (0.95, 0.28), (0.5, 0), (0.03, 0.12)]],
    "4": [[(0.75, 0), (0.75, 1), (0.02, 0.32), (1, 0.32)]],
    "5": [[(0.9, 1), (0.2, 1), (0.1, 0.55), (0.55, 0.62), (0.95, 0.35), (0.6, 0.02), (0.05, 0.1)]],
    "6": [[(0.8, 0.97), (0.25, 0.7), (0.04, 0.3), (0.3, 0.02), (0.75, 0.04), (0.95, 0.3), (0.7, 0.55), (0.1, 0.42)]],
    "7": [[(0, 1), (1, 1), (0.35, 0)]],
    "8": [[(0.5, 0.54), (0.12, 0.78), (0.5, 1), (0.88, 0.78), (0.5, 0.54), (0.04, 0.26), (0.5, 0), (0.96, 0.26), (0.5, 0.54)]],
}


def number(h: House, text: str, x: float, z: float, tall: float = 0.1, y: float = -0.012, tint: Tint | None = None, down: bool = False) -> None:
    """House number, screwed on one digit at a time and not quite level."""
    if not h.fine:
        return
    rng = h.rand("number")
    t = tint or hue("#b98a35", "metal")
    for k, c in enumerate(text):
        ox, oz = (x + k * tall * 0.78, z + rng.uniform(-0.004, 0.004)) if not down else (x, z - k * tall * 1.25)
        for line in DIGITS[c]:
            h.m.tube([(ox + a * tall * 0.52, y, oz + b * tall) for a, b in line], tall * 0.075, "metal", 4, t)


def meter(h: House, x: float, z: float = 1.5) -> None:
    """Electricity: a pipe down the wall, a grey box, a glass jar."""
    m, g = h.m, hue("#8f9496", "metal")
    m.box((x - 0.14, -0.1, z - 0.24), (x + 0.14, 0, z + 0.22), "metal", g, skip="k")
    m.tube([(x, -0.05, z + 0.22), (x, -0.05, z + 1.6)], 0.028, "metal", 6 if h.fine else 3, g)
    if h.fine:
        m.tube([(x, -0.05, z - 0.24), (x, -0.05, -0.1)], 0.02, "metal", 5, g)
        with h.at((x, -0.1, z), 0, 90):
            m.lathe([(0.09, 0), (0.09, 0.02), (0.08, 0.075), (0.05, 0.095), (0, 0.1)], "glass_dark", 12)
        h.snow_bar([(x - 0.13, -0.05, z + 0.22), (x + 0.13, -0.05, z + 0.22)], 0.1, 0.05, 0.06, "meter")


def vents(h: House, x: float, z: float = 0.55, sound: bool = True) -> None:
    """Two white plastic pipes of a furnace, and the dryer's flap: warm, so the snow stays off."""
    m, w = h.m, hue("#d9d8d2", "plastic")
    n = 8 if h.fine else 3
    for k, dx in enumerate((0, 0.22)):
        m.tube([(x + dx, 0.0, z), (x + dx, -0.14, z), (x + dx, -0.19, z - 0.05 if k else z + 0.01), (x + dx, -0.19 if k else -0.24, z - 0.12 if k else z + 0.02)], 0.031, "plastic", n, w)
    m.box((x + 0.62, -0.06, z - 0.06), (x + 0.76, 0, z + 0.08), "plastic", w, skip="k")
    if sound and h.fine:
        h.a.sound("furnace", (x, -0.25, z))


def cooler(h: House, x: float, y: float, w: float = 0.72) -> None:
    """The air conditioner, asleep till May under its own loaf of snow."""
    m, g = h.m, hue("#b7b19f", "metal")
    m.box((x - w / 2 - 0.08, y - w / 2 - 0.08, -0.2), (x + w / 2 + 0.08, y + w / 2 + 0.08, 0.05), "concrete", skip="b")
    m.box((x - w / 2, y - w / 2, 0.05), (x + w / 2, y + w / 2, 0.72), "metal", g, skip="b")
    if h.fine:
        for k in range(9):
            z = 0.12 + k * 0.06
            m.box((x - w / 2 - 0.006, y - w / 2 - 0.006, z), (x + w / 2 + 0.006, y + w / 2 + 0.006, z + 0.022), "metal", hue("#8f8a7a", "metal"), skip="bt")
        h.a.solid_box(x - w / 2, y - w / 2, x + w / 2, y + w / 2, 0.8)
    heap(h, x - w / 2, x + w / 2, y - w / 2, y + w / 2, 0.72, 0.15, 0.03, 0.25)


def tap(h: House, x: float, z: float = 0.6) -> None:
    if not h.fine:
        return
    h.m.tube([(x, 0, z), (x, -0.07, z), (x, -0.09, z - 0.05)], 0.011, "metal", 5, hue("#a08040", "metal"))
    with h.at((x, -0.05, z + 0.035)):
        h.m.lathe([(0.026, 0), (0.026, 0.008), (0, 0.009)], "metal", 8, tint=hue("#7a2018", "metal"))


def mat(h: House, x: float, y: float, z: float, w: float = 0.7, d: float = 0.42, tint: Tint | None = None, under: bool = False) -> None:
    """A door mat, swept once. under: snowed over again; half through the snow it would look like a hole in it."""
    if h.fine:
        h.m.box((x - w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z + 0.02), *(("snow", PLAIN) if under else ("wool", tint or hue("#5a4028", "wool"))), skip="b")


def newspaper_box(h: House, x: float, z: float) -> None:
    """A letter box by the door: black tin with a lid and hooks for the paper."""
    m = h.m
    m.box((x - 0.18, -0.09, z), (x + 0.18, 0, z + 0.2), "metal", BLACK, skip="k")
    if h.fine:
        m.poly([(x - 0.19, -0.11, z + 0.17), (x + 0.19, -0.11, z + 0.17), (x + 0.19, 0, z + 0.25), (x - 0.19, 0, z + 0.25)], "metal", BLACK)
        for s in (-0.12, 0.12):
            t = np.linspace(0, math.pi * 1.2, 6)
            m.tube(np.stack([0 * t + x + s, -0.04 - 0.035 * np.cos(t), z - 0.02 - 0.05 * np.sin(t)], -1), 0.005, "metal", 3, BLACK)
        h.snow_bar([(x - 0.17, -0.05, z + 0.215), (x + 0.17, -0.05, z + 0.215)], 0.09, 0.05, 0.07, "box")
