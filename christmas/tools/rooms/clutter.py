"""What people leave lying about when they get up for a moment: the things the houses tell their stories with (docs/STORIES.md). As in things.py each stands on z 0 at the origin with its front toward -y."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from kit import PLAIN, Mesh, Tint, srgb
from pictures import paint
from things import at, ball, dim, disc, glow, level, puff, quad, slab

Rng = np.random.Generator
CARTON = srgb("#a88454", "paper")


def plank(p: Mesh, a: Sequence[float], b: Sequence[float], w: float, t: float, mat: str, tint: Tint = PLAIN) -> None:
    """A board from a to b, w wide in the plane it stands in, t thick."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    d = (b_ - a_) / np.linalg.norm(b_ - a_)
    side = np.cross(d, (0, 1, 0)) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
    side /= np.linalg.norm(side)
    n = np.cross(side, d)
    s, q = side * w / 2, n * t / 2
    v = np.array([a_ - s - q, a_ + s - q, a_ + s + q, a_ - s + q, b_ - s - q, b_ + s - q, b_ + s + q, b_ - s + q])
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    mid = v.mean(0)
    faces = [f if np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]]) @ (v[list(f)].mean(0) - mid) > 0 else f[::-1] for f in faces]
    p.add(v, faces, mat, tint)


def carton(p: Mesh, w: float, d: float, h: float, rng: Rng, open_: bool = False, word: str = "#1c1c20") -> None:
    """A moving box: tape down its middle, a word in thick pen, its flaps up if it is open."""
    t = dim(CARTON, float(rng.uniform(0.85, 1.12)))
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", t, skip="bt" if open_ else "b")
    x = float(rng.uniform(-0.1, 0.1)) * w
    for i in range(5):  # a word, not to be read
        u = x - w * 0.2 + i * w * 0.09
        z = h * 0.55 + 0.012 * math.sin(i * 2.7)
        p.poly([(u, -d / 2 - 0.0015, z - h * 0.07), (u + 0.012, -d / 2 - 0.0015, z - h * 0.07), (u + 0.03, -d / 2 - 0.0015, z + h * 0.06), (u + 0.018, -d / 2 - 0.0015, z + h * 0.06)], "paper", srgb(word, "paper"))
    if open_:
        p.poly([(-w / 2, -d / 2, h * 0.6), (w / 2, -d / 2, h * 0.6), (w / 2, d / 2, h * 0.6), (-w / 2, d / 2, h * 0.6)], "paper", dim(t, 0.4))
        for a, b in (((w / 2, -d / 2), (-w / 2, -d / 2)), ((w / 2, d / 2), (w / 2, -d / 2)), ((-w / 2, d / 2), (w / 2, d / 2)), ((-w / 2, -d / 2), (-w / 2, d / 2))):  # its inside
            p.poly([(*a, h * 0.6), (*b, h * 0.6), (*b, h), (*a, h)], "paper", dim(t, 0.6))
        for s, long in ((-1, w), (1, w)):
            y = s * d / 2
            q = [(-long / 2, y, h), (long / 2, y, h), (long / 2, y + s * d * 0.3, h + d * 0.24), (-long / 2, y + s * d * 0.3, h + d * 0.24)]
            p.poly(q, "paper", dim(t, 0.8)), p.poly(q[::-1], "paper", t)
    else:
        level(p, -w / 2, -0.03, w / 2, 0.03, h + 0.001, "paper", srgb("#c8b080", "paper"))
        quad(p, -0.03, h * 0.72, 0.03, h, "paper", srgb("#c8b080", "paper"), -d / 2 - 0.001)


def cot(p: Mesh, wood: Tint = (0.62, 0.52, 0.42, 0)) -> None:
    """Half put together: both ends and one side stand, the other side leans, and its last bars lie on the floor."""
    w, d, h = 1.25, 0.66, 0.92
    for s in (-1, 1):
        x = s * w / 2
        for y in (-d / 2, d / 2):
            p.box((x - 0.02, y - 0.02, 0), (x + 0.02, y + 0.02, h), "oak", wood, skip="b")
        for z in (0.2, h - 0.05):
            p.box((x - 0.014, -d / 2, z), (x + 0.014, d / 2, z + 0.045), "oak", wood, skip="fk")
        for i in range(6):
            y = -d / 2 + d * (i + 0.7) / 6.4
            p.box((x - 0.007, y - 0.009, 0.24), (x + 0.007, y + 0.009, h - 0.05), "oak", wood, skip="bt")
    for z in (0.28, h - 0.1):  # the far side is on
        p.box((-w / 2, d / 2 - 0.015, z), (w / 2, d / 2 + 0.015, z + 0.045), "oak", wood, skip="lr")
    for i in range(11):
        x = -w / 2 + w * (i + 0.7) / 11.4
        p.box((x - 0.009, d / 2 - 0.007, 0.32), (x + 0.009, d / 2 + 0.007, h - 0.1), "oak", wood, skip="bt")
    level(p, -w / 2 + 0.03, -d / 2 + 0.03, w / 2 - 0.03, d / 2 - 0.03, 0.34, "oak", dim(wood, 0.8))
    with at(p, (0.06, -d / 2 - 0.14, 0.035), pitch=-12, roll=3):  # the near one leans, two bars in
        for z in (0.0, 0.58):
            p.box((-w / 2, -0.015, z), (w / 2, 0.015, z + 0.045), "oak", wood)
        for i in (0, 1, 2, 4):
            x = -w / 2 + w * (i + 0.7) / 11.4
            p.box((x - 0.009, -0.007, 0.045), (x + 0.009, 0.007, 0.58), "oak", wood, skip="bt")
    for i in range(6):  # the rest
        with at(p, (0.2 + 0.05 * i, -d / 2 - 0.5 - 0.035 * (i % 3), 0.006 + 0.004 * i), 78 + 9 * math.sin(i * 2.3)):
            p.box((-0.27, -0.009, 0), (0.27, 0.009, 0.016), "oak", wood, skip="b")


def tin(p: Mesh, rng: Rng) -> None:
    """A muffin tin with screws sorted in it, by somebody who does this for the first time."""
    grey = (0.42, 0.42, 0.44, 0)
    p.box((-0.17, -0.12, 0.0), (0.17, 0.12, 0.028), "metal", grey, skip="b")
    for i in range(6):
        x, y = -0.11 + 0.11 * (i % 3), -0.055 + 0.11 * (i // 3)
        disc(p, (x, y, 0.029), 0.043, "metal", (0.13, 0.13, 0.14, 0), 9)
        for _ in range((5, 3, 6, 2, 4, 0)[i]):
            a, r = float(rng.uniform(0, 6.28)), 0.02
            cx, cy = x + float(rng.uniform(-0.017, 0.017)), y + float(rng.uniform(-0.017, 0.017))
            p.poly([(cx + r * math.cos(a), cy + r * math.sin(a), 0.032), (cx + 0.004 * math.sin(a), cy - 0.004 * math.cos(a), 0.032), (cx - r * math.cos(a), cy - r * math.sin(a), 0.032), (cx - 0.004 * math.sin(a), cy + 0.004 * math.cos(a), 0.032)][::-1], "chrome",
                   srgb("#c8a860", "chrome") if i % 2 else PLAIN)


def sheet_of_steps(p: Mesh) -> None:
    """The instructions, folded out flat: six drawings, no words that help."""
    level(p, -0.21, -0.15, 0.21, 0.15, 0.003, "paper", (1, 0.98, 0.92, 0))
    for i in range(6):
        x, y = -0.14 + 0.14 * (i % 3), -0.072 + 0.144 * (i // 3)
        for a, b, c, e in ((-0.055, -0.055, 0.055, -0.051), (-0.055, 0.051, 0.055, 0.055), (-0.055, -0.051, -0.051, 0.051), (0.051, -0.051, 0.055, 0.051)):
            level(p, x + a, y + b, x + c, y + e, 0.004, "paper", srgb("#55555c", "paper"))
        for k in range(1 + i % 3):
            level(p, x - 0.03 + 0.02 * k, y - 0.03, x - 0.024 + 0.02 * k, y + 0.028, 0.0045, "paper", srgb("#33343c", "paper"))
        level(p, x - 0.035, y + 0.008 * (i % 2), x + 0.035, y + 0.006 + 0.008 * (i % 2), 0.0046, "paper", srgb("#33343c", "paper"))


def screwdriver(p: Mesh, dye: str = "#c8501c") -> None:
    p.tube([(-0.1, 0, 0.014), (0.0, 0, 0.012)], [0.014, 0.011], "plastic", 6, srgb(dye, "plastic"))
    p.tube([(0.0, 0, 0.011), (0.12, 0, 0.004)], 0.0032, "chrome", 4)


def folding_chair(p: Mesh, tint: Tint) -> None:
    """Sheet metal and tube, from the church hall."""
    for s in (-1, 1):
        p.tube([(s * 0.2, 0.2, 0), (s * 0.205, -0.02, 0.44), (s * 0.2, 0.17, 0.8)][::1], 0.011, "metal", 5, tint, caps=False)
        p.tube([(s * 0.18, -0.24, 0), (s * 0.18, 0.12, 0.43)], 0.011, "metal", 5, tint, caps=False)
    puff(p, (-0.19, -0.2, 0.43), (0.19, 0.17, 0.455), 0.012, "metal", tint, 0.004, skip="b")
    with at(p, (0, 0.165, 0.62), pitch=-10):
        puff(p, (-0.2, -0.012, 0), (0.2, 0.012, 0.19), 0.011, "metal", tint, 0.004)


def tumbler(p: Mesh, rng: Rng, full: float = 0.4, drink: str = "#a84a18", tall: float = 0.1) -> None:
    """A glass, cheaply: what is in it, its rim, two bright lines down its side."""
    r = 0.028
    if full > 0.05:
        p.lathe([(r * 0.8, 0.004), (r * (0.8 + 0.2 * full), tall * full)], "plastic", 6, tint=srgb(drink, "plastic"))
        disc(p, (0, 0, tall * full), r * (0.8 + 0.2 * full), "plastic", dim(srgb(drink, "plastic"), 1.4), 6)
    p.lathe([(r, tall - 0.005), (r * 1.02, tall)], "chrome", 7, tint=(0.6, 0.61, 0.64, 0))
    for q in (-1.2, -2.3):
        x, y = r * math.cos(q), r * math.sin(q)
        p.poly([(x - 0.002, y, 0.003), (x + 0.002, y, 0.003), (x * 1.05 + 0.002, y * 1.05, tall), (x * 1.05 - 0.002, y * 1.05, tall)], "chrome", (0.62, 0.63, 0.66, 0))


def bottle(p: Mesh, dye: str = "#2c4a2c", tall: float = 0.3, label: str = "#d8ccb0") -> None:
    r = 0.036
    p.lathe([(r, 0), (r, tall * 0.6), (0.013, tall * 0.76), (0.013, tall * 0.97), (0.001, tall)], "plastic", 8, tint=srgb(dye, "plastic"))
    p.lathe([(r + 0.001, tall * 0.18), (r + 0.001, tall * 0.46)], "paper", 8, tint=srgb(label, "paper"))


def cake(p: Mesh, slices: int = 10, gone: int = 0) -> None:
    """Cut for everybody, eaten by nobody."""
    p.lathe([(0.17, 0), (0.18, 0.012), (0.05, 0.012)], "chrome", 16)
    n = slices * 3
    a = np.arange(n + 1) / n * 2 * math.pi
    r, z0, z1 = 0.135, 0.014, 0.105
    for i in range(slices - gone):
        q = a[i * 3 : i * 3 + 4] + (0.0, 0.012, -0.012, 0.0)
        top = [(0.004 * math.cos(q.mean()), 0.004 * math.sin(q.mean()), z1), *[(r * math.cos(t), r * math.sin(t), z1) for t in q]]
        p.poly(top, "trim", (0.62, 0.6, 0.56, 0))
        v = np.array([(r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in q])
        p.add(v, [(k, k + 1, 5 + k, 4 + k) for k in range(3)], "trim", (0.6, 0.58, 0.54, 0), smooth=True)
        m = q.mean()
        ball(p, (0.1 * math.cos(m), 0.1 * math.sin(m), z1 + 0.008), 0.012, "plastic", srgb("#a81418", "plastic"), 5, 3)
        t = q[0]
        p.poly([(0, 0, z1 + 0.0008), (r * math.cos(t - 0.012), r * math.sin(t - 0.012), z1 + 0.0008), (r * math.cos(t + 0.012), r * math.sin(t + 0.012), z1 + 0.0008)], "paint", srgb("#4a2a18"))


def turntable(p: Mesh, on: bool = True) -> None:
    """A record player with its lid up. The record has run out; the arm lies in the last groove."""
    p.box((-0.22, -0.18, 0), (0.22, 0.18, 0.09), "walnut", (0.8, 0.7, 0.6, 0), skip="b")
    level(p, -0.21, -0.17, 0.21, 0.17, 0.0915, "metal", (0.35, 0.35, 0.36, 0))
    k = 22
    disc(p, (-0.04, 0.0, 0.1), 0.148, "plastic", srgb("#0c0c0e", "plastic"), k)
    p.lathe([(0.152, 0.092), (0.15, 0.1)], "rubber", k, (-0.04, 0, 0))
    for r in (0.135, 0.112, 0.088):
        p.lathe([(r, 0.1008), (r - 0.0022, 0.1008)], "chrome", k, (-0.04, 0, 0), (0.2, 0.2, 0.21, 0))
    disc(p, (-0.04, 0.0, 0.1015), 0.05, "paper", srgb("#2a4a8a", "paper"), 12)
    disc(p, (-0.04, 0.0, 0.103), 0.004, "chrome", PLAIN, 5)
    p.tube([(0.17, 0.13, 0.12), (0.155, 0.02, 0.118), (0.03, -0.045, 0.106)], [0.005, 0.0045, 0.0045], "chrome", 5)
    p.lathe([(0.026, 0.09), (0.024, 0.125), (0.001, 0.127)], "chrome", 9, (0.17, 0.13, 0))
    p.box((0.012, -0.056, 0.1015), (0.036, -0.034, 0.112), "plastic", srgb("#17171a", "plastic"))
    if on:
        ball(p, (0.18, -0.15, 0.094), 0.006, "lit", glow("#ff3010", 3), 5, 3)
    with at(p, (0, 0.18, 0.09), pitch=-14):  # the lid
        p.box((-0.22, -0.012, 0), (0.22, 0.0, 0.33), "glass_dark", (0.9, 0.8, 0.7, 0))


def sleeve(p: Mesh, rng: Rng, dye: str) -> None:
    """A record's cover, flat."""
    s = 0.155
    p.box((-s, -s, 0), (s, s, 0.004), "paper", srgb(dye, "paper"), skip="b")
    disc(p, (0.03, 0.02, 0.0048), 0.075, "paper", dim(srgb(dye, "paper"), float(rng.uniform(1.8, 2.6))), 12)
    level(p, -s + 0.02, -s + 0.02, 0.04, -s + 0.045, 0.0048, "paper", (0.9, 0.86, 0.74, 0))


def desk(p: Mesh, w: float = 1.2, d: float = 0.6, h: float = 0.74, mat: str = "oak", tint: Tint = PLAIN) -> None:
    """Drawers at its right, back at y 0."""
    p.bevel_box((-w / 2, -d, h - 0.03), (w / 2, 0, h), 0.008, mat, tint)
    p.box((w / 2 - 0.4, -d + 0.03, 0.05), (w / 2 - 0.02, -0.02, h - 0.03), mat, dim(tint, 0.9), skip="bt")
    for i in range(3):
        quad(p, w / 2 - 0.385, 0.08 + 0.21 * i, w / 2 - 0.035, 0.27 + 0.21 * i, mat, dim(tint, 1.12), -d + 0.027)
        ball(p, (w / 2 - 0.21, -d + 0.015, 0.18 + 0.21 * i), 0.013, "chrome", srgb("#b08a40", "chrome"), 5, 3)
    p.box((-w / 2 + 0.02, -d + 0.03, 0), (-w / 2 + 0.05, -0.02, h - 0.03), mat, tint, skip="bt")


def monitor(p: Mesh, show: str = "stars") -> None:
    """Beige, deep as a crate. show: stars (flying toward one), text (green, waiting for an answer)."""
    beige = srgb("#c4b89c", "plastic")
    p.lathe([(0.13, 0), (0.1, 0.03), (0.06, 0.05)], "plastic", 9, tint=beige)
    with at(p, (0, 0, 0.05), pitch=-5):
        p.bevel_box((-0.2, -0.16, 0), (0.2, -0.02, 0.35), 0.014, "plastic", beige)
        p.box((-0.15, -0.03, 0.03), (0.15, 0.2, 0.31), "plastic", dim(beige, 0.85), skip="f")
        quad(p, -0.17, 0.045, 0.17, 0.325, "plastic", dim(beige, 0.45), -0.161)
        quad(p, -0.155, 0.06, 0.155, 0.312, "lit", glow("#0c1c60" if show == "stars" else "#04140a", 0.5), -0.1625)
        rng = np.random.default_rng(9)
        if show == "stars":
            for _ in range(34):
                a, r = float(rng.uniform(0, 6.28)), float(rng.uniform(0.02, 0.145))
                x, z, s = r * math.cos(a), 0.186 + r * 0.8 * math.sin(a), 0.0012 + 0.016 * r
                quad(p, x - s, z - s, x + s, z + s, "lit", glow("#d0e0ff", 2.4), -0.1632)
        else:
            for i in range(8):
                z = 0.29 - 0.024 * i
                quad(p, -0.145, z, -0.145 + (0.2, 0.26, 0.12, 0.24, 0.05, 0.22, 0.17, 0.012)[i], z + 0.011, "lit", glow("#50ff80", 1.3), -0.1632)
        quad(p, 0.13, 0.02, 0.14, 0.028, "lit", glow("#40ff60", 2.5), -0.1625)


def keyboard(p: Mesh) -> None:
    beige = srgb("#c4b89c", "plastic")
    p.poly([(-0.22, -0.08, 0.012), (0.22, -0.08, 0.012), (0.22, 0.07, 0.034), (-0.22, 0.07, 0.034)], "plastic", beige)
    p.poly([(-0.22, -0.08, 0), (0.22, -0.08, 0), (0.22, -0.08, 0.012), (-0.22, -0.08, 0.012)], "plastic", dim(beige, 0.8))
    for j in range(4):
        y = -0.066 + 0.031 * j
        for x0, x1 in ((-0.205, 0.075), (0.09, 0.205)):
            z = 0.0125 + (y + 0.08) * 0.147
            p.poly([(x0, y, z + 0.004), (x1, y, z + 0.004), (x1, y + 0.024, z + 0.0076), (x0, y + 0.024, z + 0.0076)], "plastic", dim(beige, 1.25 if j else 1.1))


def guitar(p: Mesh, dye: str = "#8a1c18") -> None:
    """Electric, leaning against whatever is behind it: foot at the origin, back at y 0."""
    with at(p, (0, -0.2, 0), pitch=-11):
        body = [(-0.05, 0.02), (0.1, 0.0), (0.17, 0.08), (0.12, 0.2), (0.16, 0.36), (0.09, 0.42), (0.03, 0.34), (-0.04, 0.33), (-0.13, 0.45), (-0.17, 0.36), (-0.12, 0.2), (-0.15, 0.08)]
        slab(p, body, 0.04, "car", srgb(dye, "car"))
        with at(p, (0, -0.003, 0)):
            slab(p, [(-0.03, 0.12), (0.09, 0.1), (0.1, 0.2), (0.05, 0.31), (-0.03, 0.3)], 0.002, "plastic", srgb("#d8d4c8", "plastic"))
        p.box((-0.022, -0.014, 0.28), (0.022, 0.01, 0.93), "oak", (0.4, 0.28, 0.2, 0))
        slab(p, [(-0.03, 0.93), (0.03, 0.93), (0.06, 1.08), (0.0, 1.12), (-0.03, 1.06)], 0.014, "oak", (0.6, 0.45, 0.3, 0))
        for z in (0.17, 0.25):
            p.box((-0.03, -0.01, z), (0.05, 0, z + 0.022), "plastic", srgb("#17171a", "plastic"), skip="k")
        for k in range(3):
            quad(p, -0.012 + 0.01 * k, 0.12, -0.011 + 0.01 * k, 1.0, "chrome", PLAIN, -0.0165)


def heap(p: Mesh, rng: Rng, r: float, dyes: Sequence[str], n: int = 4) -> None:
    """Clothes where they fell."""
    for i in range(n):
        x, y = float(rng.uniform(-0.6, 0.6)) * r, float(rng.uniform(-0.6, 0.6)) * r
        with at(p, (x, y, 0.02 * i), float(rng.uniform(0, 180))):
            puff(p, (-r * 0.62, -r * 0.45, 0), (r * 0.62, r * 0.45, 0.07 + 0.03 * (i % 2)), 0.032, "cloth_plain", srgb(dyes[i % len(dyes)], "cloth_plain"), 0.02, 2, skip="b", wob=0.03, seed=i)


def lava(p: Mesh) -> None:
    """The lamp with the slow red lumps in it."""
    p.lathe([(0.055, 0), (0.035, 0.06), (0.05, 0.1)], "chrome", 9, tint=srgb("#b08a40", "chrome"))
    p.lathe([(0.05, 0.1), (0.056, 0.13), (0.028, 0.31)], "lit", 10, tint=glow("#7a1c50", 0.9))
    for x, z, r in ((0.0, 0.135, 0.03), (0.008, 0.2, 0.02), (-0.004, 0.255, 0.013)):
        ball(p, (x, -0.022, z), r, "lit", glow("#ff4a18", 2.2), 7, 4)
    p.lathe([(0.03, 0.31), (0.018, 0.37), (0.001, 0.372)], "chrome", 9, tint=srgb("#b08a40", "chrome"))


def loco(p: Mesh, done: float = 1.0, dye: str = "#1f4a34", k: float = 1.0) -> None:
    """A steam locomotive a hand and a half long, on its rails along x. done below 1: no cab yet, its wheels beside it, copper wire hanging out."""
    black, brass, red = srgb("#141416"), srgb("#b08a40", "chrome"), srgb("#8a1c18")
    with at(p, scale=k):
        p.box((-0.13, -0.022, 0.028), (0.13, 0.022, 0.036), "paint", red if done >= 1 else dim(PLAIN, 0.7))
        with at(p, (-0.115, 0, 0.066), 90, pitch=90):
            p.lathe([(0.001, 0), (0.026, 0.002), (0.028, 0.012), (0.027, 0.165)], "paint", 10, tint=srgb(dye) if done >= 1 else srgb("#8a7a50"))
        for z in (0.03, 0.08, 0.13):
            with at(p, (-0.115 + z, 0, 0.066), 90, pitch=90):
                p.lathe([(0.0286, 0), (0.0286, 0.005)], "chrome", 10, tint=brass)
        p.lathe([(0.009, 0.09), (0.0085, 0.115), (0.013, 0.122)], "paint", 7, (-0.09, 0, 0), black)
        p.lathe([(0.012, 0.09), (0.013, 0.1), (0.001, 0.109)], "chrome", 7, (-0.03, 0, 0), brass)
        if done >= 1:
            p.box((0.05, -0.028, 0.036), (0.125, 0.028, 0.102), "paint", srgb(dye), skip="b")
            p.box((0.042, -0.034, 0.102), (0.133, 0.034, 0.108), "paint", black)
            quad(p, 0.066, 0.07, 0.105, 0.094, "glass_dark", PLAIN, -0.0285)
        else:
            for i in range(4):
                p.tube([(0.06, -0.01 + 0.006 * i, 0.05), (0.1, -0.02 + 0.012 * i, 0.09 - 0.012 * i), (0.14 + 0.01 * i, -0.03 + 0.02 * i, 0.05)], 0.0012, "metal", 3, srgb(("#c05a20", "#a82020", "#2050a0", "#c8a020")[i], "metal"), caps=False)
        for i, x in enumerate((-0.085, -0.035, 0.015, 0.075)):
            r = 0.026 if i in (1, 2) else 0.017
            if done >= 1 or i < 2:
                for y in (-0.0255, 0.0255):
                    p.poly([(x + r * math.cos(t), y, r + r * math.sin(t)) for t in (np.arange(9) / 9 * 6.283)[:: 1 if y < 0 else -1]], "paint", red)
            else:
                with at(p, (0.06 + 0.06 * i, -0.09, 0.003)):
                    p.lathe([(r, 0), (r, 0.006), (0.004, 0.007)], "paint", 9, tint=red)
        if done >= 1:
            p.box((-0.04, -0.03, 0.024), (0.02, -0.0275, 0.029), "chrome")


def wagon(p: Mesh, dye: str, k: float = 1.0) -> None:
    with at(p, scale=k):
        p.box((-0.12, -0.026, 0.02), (0.12, 0.026, 0.082), "paint", srgb(dye), skip="b")
        p.box((-0.124, -0.029, 0.082), (0.124, 0.029, 0.09), "paint", srgb("#3a3a3e"), skip="b")
        for i in range(5):
            quad(p, -0.105 + 0.044 * i, 0.05, -0.075 + 0.044 * i, 0.072, "paint", srgb("#d8b060"), -0.0265)
        for x in (-0.09, -0.06, 0.06, 0.09):
            p.poly([(x + 0.013 * math.cos(t), -0.027, 0.013 + 0.013 * math.sin(t)) for t in np.arange(7) / 7 * 6.283], "metal", (0.12, 0.12, 0.12, 0))


def rails(p: Mesh, long: float) -> None:
    for y in (-0.018, 0.018):
        p.box((-long / 2, y - 0.0025, 0), (long / 2, y + 0.0025, 0.006), "metal", skip="bk")
    for x in np.arange(-long / 2 + 0.02, long / 2, 0.05):
        level(p, x - 0.008, -0.034, x + 0.008, 0.034, 0.0015, "walnut")


def wall_clock(p: Mesh, r: float, hour: float, minute: float, rim: str = "#8a7a60", dial: str = "#e0dccc") -> None:
    """On a wall at y 0. hour, minute: where its hands stand."""
    n = 16
    q = np.arange(n) / n * 2 * math.pi
    p.poly([(r * math.cos(t), -0.02, r * math.sin(t)) for t in q], "trim", srgb(dial, "trim"))
    ring = np.array([(r * k * math.cos(t), y, r * k * math.sin(t)) for k, y in ((1.12, 0.0), (1.1, -0.026), (0.99, -0.026)) for t in q])
    p.add(ring, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(2) for i in range(n)], "paint", srgb(rim))
    for i in range(12):
        t = i * math.pi / 6
        x, z = r * 0.84 * math.sin(t), r * 0.84 * math.cos(t)
        s = 0.045 * r * (1.6 if i % 3 == 0 else 1)
        quad(p, x - s, z - s, x + s, z + s, "plastic", (0.02, 0.02, 0.02, 0), -0.0205)
    for turn, long, w in ((hour / 12 + minute / 720, 0.52, 0.055), (minute / 60, 0.78, 0.035)):
        t = turn * 2 * math.pi
        d, s = np.array([math.sin(t), math.cos(t)]) * r, np.array([math.cos(t), -math.sin(t)]) * r * w
        p.poly([(-d[0] * 0.12 - s[0], -0.0215 - w * 0.02, -d[1] * 0.12 - s[1]), (-d[0] * 0.12 + s[0], -0.0215 - w * 0.02, -d[1] * 0.12 + s[1]), (d[0] * long, -0.0215 - w * 0.02, d[1] * long)][::-1], "plastic", (0.02, 0.02, 0.02, 0))


def bicycle(p: Mesh, dye: str = "#b01c1c", k: float = 0.72, wrapped: bool = True, rng: Rng | None = None) -> None:
    """A child's, along x, on its stand; the front wheel is wrapped already, the paper hangs from the frame and the roll lies on the floor."""
    red, r = srgb(dye, "car"), 0.29
    with at(p, scale=k, roll=0, pitch=5):
        for x in (-0.5, 0.5):
            t = np.linspace(0, 2 * math.pi, 19)
            p.tube(np.c_[x + r * np.cos(t), np.zeros(19), r + r * np.sin(t)], 0.021, "rubber", 5, caps=False)
            p.tube(np.c_[x + r * 0.88 * np.cos(t), np.zeros(19), r + r * 0.88 * np.sin(t)], 0.008, "chrome", 3, caps=False)
            for i in range(6):
                a = i * math.pi / 6
                quad(p, x - 0.0015, 0, x + 0.0015, 0.001, "chrome")
                p.tube([(x + r * 0.88 * math.cos(a), 0, r + r * 0.88 * math.sin(a)), (x - r * 0.88 * math.cos(a), 0, r - r * 0.88 * math.sin(a))], 0.0016, "chrome", 3, caps=False)
        for a, b, w in (((-0.5, 0, r), (-0.1, 0, r - 0.02), 0.011), ((-0.1, 0, r - 0.02), (0.36, 0, 0.68), 0.017), ((-0.1, 0, r - 0.02), (-0.24, 0, 0.72), 0.014), ((-0.2, 0, 0.62), (0.34, 0, 0.73), 0.015), ((-0.5, 0, r), (-0.2, 0, 0.62), 0.01),
                        ((0.5, 0, r), (0.33, 0, 0.78), 0.014)):
            p.tube([a, b], w, "car", 6, red, caps=False)
        p.tube([(0.33, 0, 0.78), (0.31, 0, 0.86), (0.33, -0.2, 0.93), (0.24, -0.27, 0.92)], 0.01, "chrome", 5, caps=False)
        p.tube([(0.31, 0, 0.86), (0.33, 0.2, 0.93), (0.24, 0.27, 0.92)], 0.01, "chrome", 5, caps=False)
        for s in (-1, 1):
            p.tube([(0.3, s * 0.23, 0.925), (0.19, s * 0.28, 0.915)], 0.016, "rubber", 5)
            for i in range(4):  # streamers
                p.tube([(0.19, s * 0.28, 0.915), (0.14 - 0.01 * i, s * (0.29 + 0.02 * i), 0.8 - 0.02 * i)], 0.003, "plastic", 3, srgb(("#c8a020", "#d8d4c8")[i % 2], "plastic"), caps=False)
        puff(p, (-0.38, -0.07, 0.74), (-0.12, 0.07, 0.81), 0.035, "plastic", srgb("#d8d4c8", "plastic"), 0.01)
        p.lathe([(0.05, -0.01), (0.05, 0.01)], "chrome", 10, (-0.1, 0, r - 0.02))
        if wrapped:
            paper, back = srgb("#c9b88c", "paper"), (0.8, 0.78, 0.72, 0)
            for s in (-1, 1):  # two sheets taped round the wheel, creased
                n = 9
                q = np.arange(n) / n * 2 * math.pi
                rr = 0.36 + 0.03 * np.sin(q * 3 + s)
                v = np.vstack([[(0.5, s * 0.07, r)], np.c_[0.5 + rr * np.cos(q), np.full(n, s * 0.03) + 0.02 * s * np.cos(q * 4), np.maximum(r + rr * np.sin(q), 0.004)]])
                p.add(v, [(0, 1 + i, 1 + (i + 1) % n) if s < 0 else (0, 1 + (i + 1) % n, 1 + i) for i in range(n)], "paper", np.array([dim(paper, 1.1), *[dim(paper, 0.75 + 0.35 * (i % 2)) for i in range(n)]]))
            for i in range(6):
                quad(p, 0.42 + 0.03 * (i % 3) * 2, 0.16 + 0.09 * i, 0.44 + 0.03 * (i % 3) * 2, 0.18 + 0.09 * i, "paper", srgb("#8c1a1c", "paper"), -0.074)
            f = lambda u, v: np.c_[0.02 - 0.34 * u + 0.05 * v, -0.03 - 0.35 * v * v - 0.02 * np.sin(u * 9), 0.7 - 0.68 * np.sin(np.clip(v * 1.4, 0, 1) * math.pi / 2)]
            p.grid(f, 5, 6, "paper", paper)
            p.grid(lambda u, v: f(1 - u, v), 5, 6, "paper", back)
    if wrapped:
        p.tube([(-0.32, -0.55, 0.035), (0.2, -0.5, 0.035)], 0.034, "paper", 8, srgb("#c9b88c", "paper"))
        with at(p, (0.42, -0.42, 0.012), 30):  # tape
            p.lathe([(0.042, 0), (0.042, 0.018), (0.03, 0.018), (0.03, 0)], "plastic", 10, tint=srgb("#b8a878", "plastic"))


def pizza(p: Mesh, rng: Rng, left: int = 3) -> None:
    """In its box, lid up; what is left of it."""
    s = 0.19
    p.box((-s, -s, 0), (s, s, 0.03), "paper", CARTON, skip="bt")
    level(p, -s, -s, s, s, 0.008, "paper", dim(CARTON, 0.8))
    with at(p, (0, s, 0.03), pitch=-20):
        quad(p, -s, 0, s, 2 * s, "paper", dim(CARTON, 0.95), 0)
        disc_ = [(0.13 * math.cos(t), -0.001, s + 0.13 * math.sin(t)) for t in np.arange(12) / 12 * 6.283]
        p.poly(disc_, "paper", srgb("#a82820", "paper"))
    for i in range(left):
        a = i * math.pi / 4 + 0.3
        q = [(0, 0, 0.02), *[(0.165 * math.cos(a + t), 0.165 * math.sin(a + t), 0.02) for t in (0, 0.26, 0.52, 0.76)]]
        p.poly(q, "paint", srgb("#c88a30"))
        for k in range(3):
            r = 0.06 + 0.04 * k
            disc(p, (r * math.cos(a + 0.2 + 0.17 * k), r * math.sin(a + 0.2 + 0.17 * k), 0.022), 0.015, "paint", srgb("#8a2018"), 6)


def machine(p: Mesh) -> None:
    """The answering machine: one red light and a figure."""
    t = srgb("#1c1c20", "plastic")
    p.poly([(-0.1, -0.08, 0.02), (0.1, -0.08, 0.02), (0.1, 0.07, 0.05), (-0.1, 0.07, 0.05)], "plastic", t)
    p.box((-0.1, -0.08, 0), (0.1, 0.07, 0.02), "plastic", t, skip="bt")
    ball(p, (0.07, -0.055, 0.028), 0.007, "lit", glow("#ff2010", 6), 6, 3)
    p.poly([(-0.06, -0.03, 0.0315), (0.03, -0.03, 0.0315), (0.03, 0.04, 0.0455), (-0.06, 0.04, 0.0455)], "glass_dark")


def boots(p: Mesh, boot: Callable[[Mesh, Tint], None], dyes: Sequence[tuple[str, float]], missing: int = -1, gap: float = 0.3) -> None:
    """Pairs in a row on newspaper; one of them has lost its fellow (its number is `missing`)."""
    n = len(dyes)
    level(p, -n * gap / 2 - 0.05, -0.2, n * gap / 2 + 0.05, 0.2, 0.003, "paper", (0.75, 0.73, 0.68, 0))
    k = 0
    for i, (dye, s) in enumerate(dyes):
        for q in (-1, 1):
            if k != missing:
                with at(p, (-n * gap / 2 + gap * (i + 0.5) + q * 0.065 * s, 0.01 * q, 0.003), 4 * q, scale=s):
                    boot(p, srgb(dye, "plastic"))
            else:
                disc(p, (-n * gap / 2 + gap * (i + 0.5) + q * 0.065 * s, 0, 0.004), 0.06, "paper", (0.35, 0.34, 0.32, 0), 9)  # the wet place where it stood
            k += 1


def tangle(p: Mesh, rng: Rng, a: object, r: float = 0.22, string: int = 71, n: int = 260) -> None:
    """The last string of lights, in the knot in which it came out of the attic. Some of it burns."""
    t = np.linspace(0, 1, n)
    f = rng.uniform(0, 6.28, 6)
    q = np.c_[r * np.sin(t * 61 + f[0]) * (0.55 + 0.45 * np.sin(t * 17 + f[1])), r * 0.8 * np.sin(t * 47 + f[2]) * (0.55 + 0.45 * np.cos(t * 23 + f[3])), 0.015 + 0.085 * (1 + np.sin(t * 71 + f[4])) * np.exp(-((t - 0.45) ** 2) / 0.12)]
    tail = np.clip((t - 0.9) / 0.1, 0, 1)
    q[:, 0] += tail * 0.6
    q[:, 2] *= 1 - 0.8 * tail
    p.tube(q[::1], 0.0032, "rubber", 3, srgb("#24402a", "rubber"), caps=False)
    for i in range(20):
        k = int((i + 0.5) / 20 * n)
        d = rng.normal(0, 1, 3) * (1, 1, 0.5)
        a.bulb("c7", ("red", "green", "amber", "blue", "orange")[i % 5], q[k] + (0, 0, 0.004), d / np.linalg.norm(d) + (0, 0, 0.35), string=string, dead=bool(i % 3 == 0))  # type: ignore[attr-defined]


def newspaper(p: Mesh, w: float = 0.3, d: float = 0.38, thick: float = 0.012, date: bool = False) -> None:
    grey = (0.78, 0.76, 0.7, 0)
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, thick), "paper", grey, skip="b")
    z = thick + 0.0008
    level(p, -w * 0.42, d * 0.34, w * 0.42, d * 0.43, z, "paper", srgb("#2a2a2e", "paper"))
    level(p, -w * 0.42, d * 0.02, w * 0.06, d * 0.28, z, "paper", srgb("#6a6a6c", "paper"))
    for i in range(6):
        y = d * (0.24 - 0.1 * i) if i < 3 else d * (-0.06 - 0.09 * (i - 3))
        for x0, x1 in (((0.1, 0.42),) if i < 3 else ((-0.42, -0.04), (0.02, 0.42))):
            level(p, w * x0, y - d * 0.03, w * x1, y, z, "paper", srgb("#8a8884", "paper"))


def gift_in_newspaper(p: Mesh, w: float, d: float, h: float) -> None:
    """The one that does not match."""
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", (0.78, 0.76, 0.7, 0), skip="b")
    for i in range(5):
        z = h * (0.86 - 0.17 * i)
        for x0, x1 in ((-0.46, -0.05), (0.03, 0.46)):
            quad(p, w * x0, z - h * 0.09, w * x1, z, "paper", srgb("#8a8884" if i else "#2a2a2e", "paper"), -d / 2 - 0.001)
    p.box((-w / 2 - 0.002, -0.006, 0), (w / 2 + 0.002, 0.006, h + 0.002), "cloth_plain", srgb("#8a6a3a", "cloth_plain"), skip="b")  # with parcel string
    p.box((-0.006, -d / 2 - 0.002, 0), (0.006, d / 2 + 0.002, h + 0.002), "cloth_plain", srgb("#8a6a3a", "cloth_plain"), skip="b")


def sleeping_cat(p: Mesh, tint: Tint) -> None:
    """Curled up, one ear listening. 0.36 long."""
    ball(p, (0, 0, 0.055), 0.15, "wool", tint, 11, 5, 0.52)
    ball(p, (0.105, -0.06, 0.065), 0.058, "wool", tint, 8, 5, 0.85)
    for s in (-1, 1):
        p.poly([(0.09 + s * 0.028, -0.065, 0.1), (0.12 + s * 0.028, -0.065, 0.1), (0.108 + s * 0.034, -0.06, 0.142)], "wool", tint)
        p.poly([(0.12 + s * 0.028, -0.065, 0.1), (0.09 + s * 0.028, -0.065, 0.1), (0.108 + s * 0.034, -0.06, 0.142)], "wool", tint)
    ball(p, (0.13, -0.112, 0.055), 0.014, "wool", dim(tint, 2.2), 5, 3)
    t = np.linspace(-0.4, 2.9, 8)
    p.tube(np.c_[-0.15 * np.cos(t), -0.13 * np.sin(t) - 0.01, np.full(8, 0.03)], np.linspace(0.028, 0.016, 8), "wool", 6, dim(tint, 0.85))


def frames(p: Mesh, rng: Rng, spots: Sequence[tuple[float, float, float]], kinds: Sequence[str] = ("boy", "girl", "baby", "sisters", "graduate", "boy", "wedding", "girl")) -> None:
    """Small photographs on a wall at y 0: (x, z, width) of each. Two thirds of them in walnut, the rest gilt."""
    for i, (x, z, w) in enumerate(spots):
        h = w * float(rng.choice([1.25, 1.25, 0.8]))
        b = 0.012 + 0.05 * w
        gilt = rng.random() < 0.35
        with at(p, (x, 0, z), roll=float(rng.normal(0, 1.2))):
            quad(p, -w / 2, -h / 2, w / 2, h / 2, "metal" if gilt else "walnut", srgb("#a8843c", "metal") if gilt else dim(PLAIN, float(rng.uniform(0.6, 1.1))), -0.014)
            quad(p, -w / 2 + b * 0.8, -h / 2 + b * 0.8, w / 2 - b * 0.8, h / 2 - b * 0.8, "paper", (0.85, 0.82, 0.74, 0), -0.0152)
            paint(p, w / 2 - b * 1.6, h / 2 - b * 1.6, kinds[int(rng.integers(len(kinds)))], rng, -0.016)


def telephone(p: Mesh, dye: str = "#b8a478", cord: Sequence[Sequence[float]] = ()) -> None:
    """With a dial. cord: where it runs."""
    t = srgb(dye, "plastic")
    p.poly([(-0.1, -0.08, 0.0), (0.1, -0.08, 0.0), (0.075, 0.04, 0.085), (-0.075, 0.04, 0.085)], "plastic", t)
    for s in (-1, 1):
        p.poly([(s * 0.1, -0.08, 0), (s * 0.1, 0.08, 0), (s * 0.075, 0.06, 0.085), (s * 0.075, 0.04, 0.085)][::s], "plastic", dim(t, 0.8))
    level(p, -0.075, 0.04, 0.075, 0.06, 0.085, "plastic", t)
    with at(p, (0, -0.025, 0.041), pitch=35):
        disc(p, (0, 0, 0.004), 0.047, "plastic", dim(t, 1.5), 12)
        for i in range(10):
            disc(p, (0.034 * math.cos(i * 0.55), 0.034 * math.sin(i * 0.55), 0.0055), 0.0065, "plastic", (0.05, 0.05, 0.05, 0), 5)
    p.tube([(-0.115, 0.05, 0.1), (-0.09, 0.05, 0.122), (0.09, 0.05, 0.122), (0.115, 0.05, 0.1)], [0.028, 0.016, 0.016, 0.028], "plastic", 7, t)
    if len(cord):
        p.tube(cord, 0.004, "plastic", 3, dim(t, 0.7), caps=False)


def doily(p: Mesh, r: float, z: float = 0.002) -> None:
    n = 20
    a = np.arange(n) / n * 2 * math.pi
    p.poly([((r if i % 2 else r * 0.88) * math.cos(t), (r if i % 2 else r * 0.88) * math.sin(t), z) for i, t in enumerate(a)], "cloth_plain", (1.0, 0.95, 0.84, 0))
    for i in range(n // 2):
        t = i * 4 * math.pi / n
        disc(p, (r * 0.7 * math.cos(t), r * 0.7 * math.sin(t), z + 0.0008), r * 0.07, "cloth_plain", (0.4, 0.36, 0.3, 0), 5)


def steam_iron_lamp(p: Mesh, reach: float = 0.42, up: float = 0.5, dye: str = "#2f5a44") -> tuple[float, float, float]:
    """A jointed lamp screwed to a bench at the origin, its head forward. Gives where its bulb is."""
    t = srgb(dye)
    p.box((-0.03, -0.03, 0), (0.03, 0.03, 0.03), "paint", t)
    knee, head = (0.0, 0.08, up * 0.62), (0.0, -reach * 0.55, up)
    for s in (-0.012, 0.012):
        p.tube([(s, 0, 0.03), (s, knee[1], knee[2])], 0.0045, "chrome", 4, caps=False)
        p.tube([(s, knee[1], knee[2]), (s, head[1], head[2])], 0.0045, "chrome", 4, caps=False)
    with at(p, (head[0], head[1] - 0.03, head[2] - 0.07), pitch=-18):
        p.lathe([(0.085, -0.03), (0.07, 0.03), (0.03, 0.07), (0.022, 0.1), (0.001, 0.102)], "paint", 12, tint=t)
        p.lathe([(0.068, 0.028), (0.083, -0.03)], "trim", 12, tint=(0.62, 0.6, 0.54, 0))
        ball(p, (0, 0, -0.005), 0.026, "lit", glow("#ffd9a0", 7), 7, 4)
    return head[0], head[1] - 0.03, head[2] - 0.085


def string_of_letters(p: Mesh, rng: Rng, wide: float, n: int) -> None:
    """Letters and drawings from thirty years of pupils, pegged to a string on a wall at y 0."""
    sag = lambda x: -0.1 * (1 - (2 * x / wide) ** 2)
    p.tube([(x, -0.008, sag(x)) for x in np.linspace(-wide / 2, wide / 2, 8)], 0.002, "cloth_plain", 3, srgb("#c8bca0", "cloth_plain"), caps=False)
    for i in range(n):
        x = -wide / 2 + wide * (i + 0.5) / n
        w, h = (0.15, 0.2) if i % 3 else (0.2, 0.14)
        with at(p, (x, -0.012, sag(x)), roll=float(rng.uniform(-4, 4)), pitch=-4):
            quad(p, -w / 2, -h, w / 2, 0, "paper", ((1, 0.97, 0.9, 0), (0.85, 0.9, 0.98, 0), (0.98, 0.9, 0.7, 0))[i % 3])
            for k in range(int(h / 0.022) - 1):
                quad(p, -w * 0.4, -0.032 - 0.022 * k, w * (0.4 - 0.2 * float(rng.random())), -0.026 - 0.022 * k, "paper", srgb(("#3a4a7a", "#4a4448")[i % 2], "paper"), -0.001)
            p.box((-0.006, -0.008, -0.02), (0.006, 0.004, 0.02), "wood_raw", (0.6, 0.5, 0.36, 0), skip="k")


def ribbon(p: Mesh, points: Sequence[Sequence[float]], w: float, dye: str) -> None:
    """Gift ribbon lying in curls, seen from above."""
    q = np.asarray(points, float)
    d = np.gradient(q, axis=0)
    s = np.c_[-d[:, 1], d[:, 0], np.zeros(len(q))]
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    t = srgb(dye, "paper")
    for a, b in pairwise(range(len(q))):
        p.poly([q[a] - s[a] * w / 2, q[b] - s[b] * w / 2, q[b] + s[b] * w / 2, q[a] + s[a] * w / 2], "paper", dim(t, 1.1 if a % 2 else 0.8))
