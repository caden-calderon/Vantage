"""What people leave lying about when they get up for a moment: the things the houses tell their stories with (docs/STORIES.md). As in things.py each stands on z 0 at the origin with its front toward -y."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
import things
from kit import PLAIN, Mesh, Tint, srgb
from pictures import paint
from prints import hang, material, where
from things import (
    at,
    ball,
    dim,
    disc,
    glassware,
    glow,
    level,
    puff,
    quad,
    rounded,
    slab,
)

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


def scrawl(p: Mesh, wide: float, tall: float, tint: Tint, seed: int, y: float = -0.0015) -> None:
    """A word in thick pen on something upright, middle at the origin: loops and strokes that nobody can read, though one sees it is a word."""
    own = np.random.default_rng(seed)
    n = int(own.integers(4, 7))
    pts: list[tuple[float, float]] = []
    for i in range(n):
        x = -wide / 2 + wide * (i + 0.5) / n
        w, up = wide / n * 0.42, tall * (1.0 if i == 0 or own.random() < 0.3 else 0.5)
        kind = int(own.integers(3))
        shape = {0: [(-1, 0), (-0.8, 1), (0.1, 1), (0.6, 0.6), (-0.6, 0.5), (0.9, 0)], 1: [(-1, 0), (0.7, 0.8), (0, 1.05), (-0.9, 0.5), (0, -0.05), (1, 0.15)], 2: [(-1, 0), (-0.7, 1), (-0.4, 0.05), (0.1, 0.9), (0.4, 0.0), (1, 0.1)]}[kind]
        pts += [(x + a * w, b * up) for a, b in shape]
    q = np.array(pts) - (0, tall * 0.4)
    d = np.gradient(q, axis=0)
    s = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * max(0.0026, tall * 0.045)
    m = len(q)
    v = np.vstack([np.c_[(q + k * s)[:, 0], np.full(m, y - 0.0002 * (k > 0)), (q + k * s)[:, 1]] for k in (-1, 1)])
    for i in range(m - 1):
        f = (i, i + 1, m + i + 1, m + i)
        c = v[list(f)]
        p.add(c, [(0, 1, 2, 3) if np.cross(c[1] - c[0], c[2] - c[0])[1] < 0 else (3, 2, 1, 0)], "paper", tint)


def carton(p: Mesh, w: float, d: float, h: float, rng: Rng, open_: bool = False, word: str = "#1c1c20") -> None:
    """A moving box: tape down its middle, a word in thick pen, its flaps up if it is open."""
    t = dim(CARTON, float(rng.uniform(0.85, 1.12)))
    p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", t, skip="bt" if open_ else "b")
    x = float(rng.uniform(-0.1, 0.1)) * w
    with at(p, (x * 0.4, -d / 2, h * 0.42), roll=float(3 * math.sin(x * 90))):
        scrawl(p, w * 0.5, h * 0.17, srgb(word, "paper"), int(abs(x) * 1e4) + round(w * 100))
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
    """Lying along x, its blade to the right: the one from the workshop (tools/props/handtools.py)."""
    from handtools import screwdriver as made
    with at(p, (-0.1, 0.0165, 0.0141), roll=-90):
        made(p, dye, 0.1, 0.12, cross=True)


def folding_chair(p: Mesh, tint: Tint) -> None:
    """Sheet metal and tube, from the church hall."""
    for s in (-1, 1):
        p.tube([(s * 0.2, 0.2, 0), (s * 0.205, -0.02, 0.44), (s * 0.2, 0.17, 0.8)][::1], 0.011, "metal", 5, tint, caps=False)
        p.tube([(s * 0.18, -0.24, 0), (s * 0.18, 0.12, 0.43)], 0.011, "metal", 5, tint, caps=False)
    puff(p, (-0.19, -0.2, 0.43), (0.19, 0.17, 0.455), 0.012, "metal", tint, 0.004, skip="b")
    with at(p, (0, 0.165, 0.62), pitch=-10):
        puff(p, (-0.2, -0.012, 0), (0.2, 0.012, 0.19), 0.011, "metal", tint, 0.004)


def tumbler(p: Mesh, rng: Rng, full: float = 0.4, drink: str = "#a84a18", tall: float = 0.1) -> None:
    """A glass: what is in it, its lip, its thick foot, light running down its side."""
    r = 0.028
    n = 10
    if full > 0.05:
        t = srgb(drink, "glaze")
        z = tall * full
        k = r * (0.8 + 0.2 * full) - 0.001
        p.lathe([(r * 0.76, 0.0085), (k, z)], "glaze", n, tint=t)
        disc(p, (0, 0, z), k, "glaze", dim(t, 1.4), n)
    if p.through is not None:  # indoors there is clear glass: a thin wall and a thick foot, no drawn lines
        p.clear([(0.0005, 0.0), (r * 0.8, 0.0005), (r, tall), (r * 0.95, tall), (r * 0.76, 0.01), (0.0005, 0.009)])
        return
    p.lathe([(r * 0.79, 0.0005), (r * 0.8, 0.0075)], "chrome", n, tint=(0.36, 0.37, 0.39, 0))
    glassware(p, [(r * 0.8, 0.006), (r, tall)], n, (-1.15, -2.3))


def bottle(p: Mesh, dye: str = "#2c4a2c", tall: float = 0.3, label: str = "#d8ccb0") -> None:
    """Glass, dark and wet with light; its shoulders round, a paper label with a line or two, foil round its neck, a cork."""
    r, h = 0.036, tall
    p.lathe([(r * 0.9, 0.0), (r, 0.005), (r, h * 0.56), (r * 0.965, h * 0.61), (r * 0.8, h * 0.665), (0.0165, h * 0.73), (0.0135, h * 0.78)], "glaze", 14, tint=srgb(dye, "glaze"))
    p.lathe([(0.0145, h * 0.77), (0.014, h * 0.955), (0.0158, h * 0.96), (0.0158, h * 0.985), (0.0135, h), (0.0005, h)], "chrome", 10, tint=srgb(label, "chrome"))
    q = np.linspace(-2.75, -0.4, 9)  # the label goes round its front only
    for lo, hi, k, tone in ((0.17, 0.46, 0.0009, srgb(label, "paper")), (0.37, 0.4, 0.0015, srgb("#6a2018", "paper")), (0.25, 0.32, 0.0015, dim(srgb(label, "paper"), 0.62))):
        e = q if k < 0.001 else q[2:-2]
        m = len(e)
        v = np.vstack([np.c_[(r + k) * np.cos(e), (r + k) * np.sin(e), np.full(m, h * z)] for z in (lo, hi)])
        p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "paper", tone, smooth=True)


def cake(p: Mesh, slices: int = 10, gone: int = 0) -> None:
    """White, on a glass foot: cut for everybody, eaten by nobody. Piped shells along its rims, a cherry on every slice, the knife beside it with crumbs on it."""
    p.lathe(rounded([(0.09, 0.0), (0.085, 0.006), (0.03, 0.02), (0.028, 0.045), (0.06, 0.055), (0.185, 0.058), (0.192, 0.064), (0.185, 0.066), (0.0005, 0.064)], 1), "chrome", 26, tint=(0.52, 0.53, 0.56, 0))
    r, z0, z1 = 0.138, 0.066, 0.168
    cream, ice = (0.62, 0.6, 0.56, 0), (0.6, 0.58, 0.54, 0)
    each = 2 * math.pi / slices
    for i in range(slices - gone):
        q = np.linspace(i * each + 0.018, (i + 1) * each - 0.018, 5)
        m = q.mean()
        off = 0.0035 * np.array([math.cos(m), math.sin(m)])  # each drawn a little out of the middle
        top = [(off[0], off[1], z1), *[(off[0] + (r - 0.008) * math.cos(t), off[1] + (r - 0.008) * math.sin(t), z1) for t in q]]
        p.poly(top, "trim", cream)
        rows = np.vstack([np.c_[off[0] + k * np.cos(q), off[1] + k * np.sin(q), np.full(5, z)] for k, z in ((r, z0), (r, z1 - 0.008), (r - 0.008, z1))])
        p.add(rows, [(j * 5 + k, j * 5 + k + 1, (j + 1) * 5 + k + 1, (j + 1) * 5 + k) for j in range(2) for k in range(4)], "trim", ice, smooth=True)
        for t, turn in ((q[0], 1), (q[-1], -1)):  # its cut sides: two layers of sponge, jam between
            way = np.array([math.cos(t), math.sin(t)])
            for lo, hi, dye in ((z0, 0.108, "#b88a48"), (0.108, 0.116, "#7a1420"), (0.116, z1 - 0.007, "#b88a48"), (z1 - 0.007, z1, "#d8d0c0")):
                a, b = off + way * 0.0, off + way * (r - 0.001)
                p.poly([(*a, lo), (*b, lo), (*b, hi), (*a, hi)][::turn], "paint", srgb(dye))
        for u in (0.17, 0.5, 0.83):
            t = q[0] + (q[-1] - q[0]) * u
            for k, z, s in ((r - 0.013, z1 + 0.001, 0.0125), (r + 0.001, z0 + 0.007, 0.0125)):
                p.lathe([(s, 0.0), (0.0004, s * 1.15)], "trim", 6, (off[0] + k * math.cos(t), off[1] + k * math.sin(t), z), (0.64, 0.62, 0.58, 0))
        ball(p, (off[0] + 0.088 * math.cos(m), off[1] + 0.088 * math.sin(m), z1 + 0.008), 0.0115, "glaze", srgb("#8a0c14", "glaze"), 8, 4)
        p.tube([(off[0] + 0.088 * math.cos(m), off[1] + 0.088 * math.sin(m), z1 + 0.018), (off[0] + 0.092 * math.cos(m + 0.06), off[1] + 0.092 * math.sin(m + 0.06), z1 + 0.042)], 0.0009, "paint", 3, srgb("#3a5a20"), caps=False)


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
    """Clothes where they fell, each on the ones before: trousers, a jumper, a shirt, all in creases."""
    for i in range(n):
        x, y, yaw = float(rng.uniform(-0.5, 0.5)) * r, float(rng.uniform(-0.5, 0.5)) * r, float(rng.uniform(0, 180))
        own = np.random.default_rng(i + 21)
        ph = own.uniform(0, 6.28, 6)
        nu, nv = 15, 12
        t = srgb(dyes[i % len(dyes)], "cloth_plain")
        a, b = r * (1.0 - 0.06 * i), r * (0.74 - 0.05 * i)

        def lie(u: np.ndarray, v: np.ndarray, a: float = a, b: float = b, ph: np.ndarray = ph, i: int = i) -> np.ndarray:
            g, h = u * 2 - 1, v * 2 - 1
            q = np.arctan2(h, g)
            out = np.maximum(np.abs(g), np.abs(h))
            rim = 1 + 0.16 * np.sin(q * 2 + ph[0]) + 0.12 * np.sin(q * 5 + ph[1])
            k = out * rim
            tall = (0.05 + 0.028 * i) * (1 - out**2.2)
            fold = 0.02 * np.sin(q * 6 + 5 * out + ph[2]) * out * (1 - out**6) + 0.012 * np.sin(g * 9 + h * 4 + ph[3]) * (1 - out**4)
            return np.c_[a * k * np.cos(q), b * k * np.sin(q), np.maximum(0.004 + 0.002 * i, tall + fold + 0.012 * i * (1 - out**8))]

        with at(p, (x, y, 0), yaw):
            u, v = (e.ravel() for e in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
            q = lie(u, v)
            shade = np.clip(0.72 + 7 * (q[:, 2] - q[:, 2].mean()), 0.5, 1.12)
            k = nu + 1
            p.add(q, [(j * k + e, j * k + e + 1, (j + 1) * k + e + 1, (j + 1) * k + e) for j in range(nv) for e in range(nu)], "cloth_plain", np.c_[np.outer(shade, t[:3]), np.zeros(len(q))], np.c_[u * a * 2.4, v * b * 2.4], True)
            for s in (-1, 1) if i % 2 == 0 else ():  # a sleeve or a leg thrown out of it
                p.tube([(s * a * 0.5, b * 0.3 * s, 0.05), (s * a * 0.95, b * 0.5 * s, 0.032), (s * a * 1.2, b * (0.2 + 0.3 * own.random()) * s, 0.022), (s * a * 1.4, -b * 0.1 * s, 0.018)], [0.03, 0.035, 0.03, 0.024], "cloth_plain", 8, dim(t, 0.9))


def lava(p: Mesh) -> None:
    """The lamp with the slow red lumps in it."""
    p.lathe([(0.056, 0), (0.05, 0.015), (0.034, 0.06), (0.05, 0.1)], "chrome", 11, tint=srgb("#b08a40", "chrome"))
    things.dome(p, [(0.05, 0.1), (0.056, 0.13), (0.052, 0.17), (0.042, 0.24), (0.028, 0.31)], (0, 0, 0.1), "#9a1c50", 1.6, 12, inside=False)
    for x, z, r in ((0.0, 0.135, 0.032), (0.012, 0.176, 0.018), (0.006, 0.212, 0.021), (-0.004, 0.262, 0.013)):
        ball(p, (x, -0.02 - (0.05 - np.interp(z, [0.13, 0.31], [0.05, 0.022])) * 0.2, z), r, "lit", glow("#ff4a18", 3.2 - 6 * (z - 0.13)), 8, 5, 1.15)
    p.lathe([(0.03, 0.31), (0.018, 0.37), (0.001, 0.372)], "chrome", 9, tint=srgb("#b08a40", "chrome"))


def drive_wheel(p: Mesh, x: float, y: float, r: float, tint: Tint, side: int, spokes: int = 7) -> None:
    """A wheel standing on z 0 in the plane of the rails, its outside toward side * y: tread and rim, spokes over a dark web, a hub. spokes 0: a small one, all of a piece."""
    with at(p, (x, y, r), 0 if side < 0 else 180, pitch=90):
        if not spokes:
            p.lathe([(r * 1.08, -0.004), (r, -0.003), (r, 0.002), (r * 0.7, 0.0022), (0.0004, 0.0008)], "paint", 10, tint=tint)
            return
        p.lathe([(r * 1.09, -0.0045), (r, -0.0035), (r, 0.002), (r * 0.8, 0.0022)], "chrome", 14, tint=(0.36, 0.36, 0.37, 0))
        disc(p, (0, 0, 0.0004), r * 0.82, "paint", dim(tint, 0.3), 12)
        for i in range(spokes):
            q = i * 2 * math.pi / spokes
            c, s, w = math.cos(q), math.sin(q), r * 0.055
            p.poly([(s * w, -c * w, 0.0016), (r * 0.8 * c + s * w * 0.7, r * 0.8 * s - c * w * 0.7, 0.0016), (r * 0.8 * c - s * w * 0.7, r * 0.8 * s + c * w * 0.7, 0.0016), (-s * w, c * w, 0.0016)], "paint", tint)
        p.lathe([(r * 0.24, 0.001), (r * 0.17, 0.004), (0.0004, 0.0042)], "paint", 8, tint=tint)


def loco(p: Mesh, done: float = 1.0, dye: str = "#1f4a34", k: float = 1.0, both: bool = True) -> None:
    """A steam locomotive a hand and a half long, on its rails along x, chimney to the left. both: False where nobody sees its far side. done below 1: brass still bare, no cab yet, half its wheels beside it, its motor open and the wires hanging out."""
    black, brass, red = srgb("#141416"), srgb("#b08a40", "chrome"), srgb("#8a1c18")
    ready = done >= 1
    n = 10 if ready else 16  # the one under his lamp is looked at, those on the shelf are seen
    skin, coat = ("paint", srgb(dye)) if ready else ("chrome", srgb("#8a6a34", "chrome"))
    with at(p, scale=k):
        p.box((-0.128, -0.021, 0.026), (0.128, 0.021, 0.034), "paint", red if ready else dim(PLAIN, 0.7))
        for s in (-1, 1):  # running board
            a, b = sorted((s * 0.02, s * 0.031))
            p.box((-0.12, a, 0.04), (0.05, b, 0.0425), "paint", black if ready else dim(PLAIN, 0.6))
        with at(p, (-0.122, 0, 0.068), 90, pitch=90):
            p.lathe([(0.0005, -0.0065), (0.009, -0.006), (0.02, -0.003), (0.0225, 0.0), (0.0225, 0.003), (0.0275, 0.0035), (0.0275, 0.036)][:: 2 if ready else 1], "paint" if ready else "metal", n, tint=black if ready else dim(PLAIN, 0.7))
            p.lathe([(0.0275, 0.036), (0.0255, 0.037), (0.0255, 0.125), (0.0285, 0.142), (0.0285, 0.172)], skin, n, tint=coat)
            for z in (0.062, 0.09, 0.118):
                p.lathe([(0.0263, z), (0.0263, z + 0.0024)], "chrome", n, tint=brass)
            p.lathe([(0.0008, -0.013), (0.0022, -0.0105), (0.0022, -0.006)], "chrome", 7, tint=brass)
        p.lathe([(0.0125, 0.088), (0.0085, 0.094), (0.0078, 0.112), (0.0105, 0.117), (0.0125, 0.1175), (0.0105, 0.119), (0.007, 0.118), (0.0065, 0.1)][:: 2 if ready else 1], "paint", n, (-0.106, 0, 0), black)
        p.lathe(rounded([(0.0125, 0.088), (0.0095, 0.092), (0.0098, 0.1), (0.0085, 0.107), (0.0005, 0.1105)], 1), "chrome", n, (-0.05, 0, 0), brass)
        p.lathe([(0.0085, 0.09), (0.0075, 0.096), (0.0055, 0.103), (0.0005, 0.104)], skin, 10, (-0.012, 0, 0), coat)
        for s in (-1, 1):
            p.tube([(-0.108, s * 0.0285, 0.077), (0.03, s * 0.0285, 0.079)], 0.0009, "chrome", 4, brass)
            with at(p, (-0.106, s * 0.026, 0.024), 90, pitch=90):  # cylinders
                p.lathe([(0.0005, -0.002), (0.0092, -0.001), (0.0092, 0.027), (0.0005, 0.028)], "paint" if ready else "chrome", 10, tint=black if ready else brass)
        for x in (-0.136, 0.128):  # buffer beams
            p.box((x, -0.029, 0.022), (x + 0.008, 0.029, 0.038), "paint", red if ready else dim(PLAIN, 0.6))
        for s in (-1, 1):
            with at(p, (-0.136, s * 0.019, 0.03), -90, pitch=90):
                p.lathe([(0.0022, 0.0), (0.0022, 0.0065), (0.0058, 0.007), (0.0005, 0.0092)], "chrome", 8)
        if ready:
            p.box((0.05, -0.0275, 0.036), (0.053, 0.0275, 0.1), "paint", srgb(dye), skip="b")
            for s in (-1, 1):  # its cab: sides cut away for the driver, a roof bent over it
                with at(p, (0.05, s * 0.0275, 0.036), 0 if s < 0 else 180):
                    for part in ([(0, 0), (0.07, 0), (0.07, 0.026), (0, 0.026)], [(0, 0.026), (0.014, 0.026), (0.014, 0.066), (0, 0.066)], [(0.05, 0.026), (0.056, 0.026), (0.056, 0.066), (0.05, 0.066)], [(0.014, 0.056), (0.05, 0.056), (0.05, 0.066), (0.014, 0.066)]):
                        slab(p, part if s < 0 else [(-x, z) for x, z in part][::-1], 0.0016, "paint", srgb(dye), back=True)
                    quad(p, *((0.008, 0.008, 0.06, 0.0092) if s < 0 else (-0.06, 0.008, -0.008, 0.0092)), "chrome", brass, -0.0004)
            u = np.linspace(-1, 1, 9)
            arch = np.c_[u * 0.034, 0.1045 + 0.0085 * (1 - u**2)]
            v = np.vstack([np.c_[np.full(9, x), arch] for x in (0.042, 0.132)])
            p.add(v, [(i, 9 + i, 10 + i, i + 1) for i in range(8)], "paint", black, smooth=True)
            p.add(v - (0, 0, 0.0018), [(i, i + 1, 10 + i, 9 + i) for i in range(8)], "paint", dim(black, 0.7), smooth=True)
            p.poly([*v[:9][::-1], *(v[:9] - (0, 0, 0.0025))], "paint", black)
        else:  # the motor, its coil of copper, and what will be joined to what
            p.bevel_box((0.056, -0.015, 0.036), (0.094, 0.015, 0.066), 0.003, "metal", (0.3, 0.3, 0.32, 0))
            with at(p, (0.099, 0, 0.051), 90, pitch=90):
                p.lathe([(0.0125, -0.006), (0.0135, -0.002), (0.0135, 0.008), (0.011, 0.012), (0.0018, 0.012), (0.0018, 0.02), (0.0005, 0.02)], "metal", 12, tint=srgb("#c05a20", "metal"))
            for i in range(5):
                y, s = -0.012 + 0.006 * i, math.sin(i * 2.4)
                p.tube([(0.08, y, 0.066), (0.086, y * 1.4, 0.088 + 0.004 * s), (0.112, y * 2 + 0.006 * s, 0.098 + 0.006 * s), (0.137, y * 2.6 + 0.008 * s, 0.08), (0.15 + 0.008 * s, y * 3 + 0.012 * s, 0.048 + 0.01 * s)], 0.0011, "plastic", 4, srgb(("#c05a20", "#a82020", "#2050a0", "#c8a020", "#1c1c20")[i], "plastic"), caps=False)
        at_ = (-0.062, -0.012, 0.038)
        for i, x in enumerate(at_):
            for s in (-1, 1) if both else (-1,):
                if ready or i < 2:
                    drive_wheel(p, x, s * 0.0235, 0.0235, red, s, 0 if ready else 7)
        for x, r in ((-0.102, 0.0125), (0.08, 0.0155), (0.112, 0.0155)):
            for s in (-1, 1) if both else (-1,):
                if ready or x < 0:
                    drive_wheel(p, x, s * 0.0225, r, red, s, 0)
        if not ready:  # a pair and an odd one lie by it
            for x, y, turn in ((0.055, -0.085, 20), (0.108, -0.1, 75), (0.082, -0.062, 0)):
                with at(p, (x, y, 0.0055), turn, pitch=-90):
                    drive_wheel(p, 0, 0, 0.0235, red, -1)
        for s in (-1, 1):  # rods: from the cylinder to the middle wheel, and from wheel to wheel
            y = s * 0.0305
            p.box((-0.075, min(y, y + s * 0.0018), 0.0165), (0.025 if ready else -0.002, max(y, y + s * 0.0018), 0.0205), "chrome")
            if ready:
                p.tube([(-0.08, y + s * 0.002, 0.024), (-0.012, y + s * 0.003, 0.0195)], 0.0014, "chrome", 5)


def wagon(p: Mesh, dye: str, k: float = 1.0, both: bool = True) -> None:
    """A passenger carriage: clerestory roof, seven lit windows a side, doors at its ends, wheels in pairs."""
    with at(p, scale=k):
        body = srgb(dye)
        p.box((-0.12, -0.0255, 0.02), (0.12, 0.0255, 0.08), "paint", body, skip="b")
        for s in (-1, 1):
            p.box((-0.12, min(s * 0.0255, s * 0.0268), 0.043), (0.12, max(s * 0.0255, s * 0.0268), 0.0445), "chrome", srgb("#b08a40", "chrome"))
        u = np.linspace(-1, 1, 9)
        arch = np.c_[u * 0.0295, 0.0795 + 0.0125 * (1 - np.abs(u) ** 2.4)]
        v = np.vstack([np.c_[np.full(9, x), arch] for x in (-0.126, 0.126)])
        p.add(v, [(i, 9 + i, 10 + i, i + 1) for i in range(8)], "paint", srgb("#3a3a3e"), smooth=True)
        for q in (v[:9][::-1], v[9:]):
            p.poly(q, "paint", srgb("#2c2c30"))
        for i in range(7):
            x = -0.092 + 0.0305 * i
            for s in (-1, 1) if both else (-1,):
                q = [(x - 0.0105, s * 0.0259, 0.049), (x + 0.0105, s * 0.0259, 0.049), (x + 0.0105, s * 0.0259, 0.071), (x - 0.0105, s * 0.0259, 0.071)]
                p.poly(q[::-s], "lit", glow("#ffc070", 0.55 if (i * 3 + s) % 4 else 0.2))
        for s in (-1, 1):
            p.box((s * 0.12 - 0.004, -0.012, 0.026), (s * 0.12 + 0.004, 0.012, 0.074), "paint", dim(body, 0.6), skip="b")
            p.tube([(s * 0.124, 0, 0.024), (s * 0.133, 0, 0.024)], 0.0025, "metal", 5)
            for x in (-0.012, 0.012):
                for y in (-1, 1) if both else (-1,):
                    drive_wheel(p, s * 0.085 + x, y * 0.0205, 0.0105, srgb("#2c2c30"), y, 0)


def rails(p: Mesh, long: float) -> None:
    """Straight track on z 0, its rails' top at 0.0062."""
    for y in (-0.0195, 0.0195):
        p.box((-long / 2, y - 0.0016, 0.002), (long / 2, y + 0.0016, 0.0062), "chrome", (0.36, 0.35, 0.34, 0), skip="b")
    n = max(2, round(long / (0.034 if long < 1 else 0.05)))
    for i in range(n):
        x = -long / 2 + long * (i + 0.5) / n
        p.box((x - 0.0055, -0.032, 0), (x + 0.0055, 0.032, 0.0026), "walnut", (0.6, 0.5, 0.4, 0), skip="b" if long < 1 else "bklr")


def wall_clock(p: Mesh, r: float, hour: float, minute: float, rim: str = "#8a7a60", dial: str = "#e0dccc") -> None:
    """On a wall at y 0. hour, minute: where its hands stand."""
    n = 24
    q = np.arange(n) / n * 2 * math.pi
    p.poly([(r * math.cos(t), -0.018, r * math.sin(t)) for t in q], "trim", srgb(dial, "trim"))
    ring = np.array([(r * k * math.cos(t), y, r * k * math.sin(t)) for k, y in ((1.12, 0.0), (1.1, -0.03), (0.99, -0.03), (0.98, -0.018)) for t in q])
    p.add(ring, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)], "paint", srgb(rim))
    way = 1 if np.linalg.det(p.frames[-1][:3, :3]) > 0 else -1  # in a room built the other way round it still goes the way clocks go
    ink: Tint = (0.012, 0.012, 0.014, 0)

    def bar(turn: float, a: float, b: float, w0: float, w1: float, y: float) -> None:
        t = turn * 2 * math.pi * way
        d, s = np.array([math.sin(t), math.cos(t)]) * r, np.array([math.cos(t), -math.sin(t)]) * r
        v = [d * a - s * w0, d * a + s * w0, d * b + s * w1, d * b - s * w1]
        p.poly([(e[0], y, e[1]) for e in v], "plastic", ink)

    for i in range(12):
        bar(i / 12, 0.66 if i % 3 == 0 else 0.76, 0.92, 0.045 if i % 3 == 0 else 0.026, 0.045 if i % 3 == 0 else 0.026, -0.0195)
    bar(hour / 12 + minute / 720, -0.14, 0.54, 0.05, 0.036, -0.022)
    bar(minute / 60, -0.18, 0.8, 0.036, 0.022, -0.0245)
    ball(p, (0, -0.025, 0), r * 0.06, "plastic", ink, 6, 3)


def bicycle(p: Mesh, dye: str = "#b01c1c", k: float = 0.72, wrapped: bool = True, rng: Rng | None = None) -> None:
    """A child's, along x, on its stand. The front wheel is done, in paper with stars, held by too much tape; a second sheet hangs over the frame and trails to the roll it still belongs to; scissors, tape, a ribbon ready."""
    red, r = srgb(dye, "car"), 0.29
    chrome = PLAIN
    with at(p, scale=k, roll=0, pitch=5):
        for x in (-0.5, 0.5):
            t = np.linspace(0, 2 * math.pi, 29)
            p.tube(np.c_[x + r * np.cos(t), np.zeros(29), r + r * np.sin(t)], 0.021, "rubber", 8, caps=False)
            p.tube(np.c_[x + r * 0.895 * np.cos(t), np.zeros(29), r + r * 0.895 * np.sin(t)], 0.0095, "chrome", 5, caps=False)
            for i in range(8):
                a = i * math.pi / 8 + 0.1
                for s in (-1, 1):
                    p.tube([(x + r * 0.88 * math.cos(a), 0, r + r * 0.88 * math.sin(a)), (x + 0.012 * math.cos(a + 1.4), s * 0.022, r + 0.012 * math.sin(a + 1.4))], 0.0014, "chrome", 3, caps=False)
                    p.tube([(x - r * 0.88 * math.cos(a), 0, r - r * 0.88 * math.sin(a)), (x - 0.012 * math.cos(a + 1.4), s * 0.022, r - 0.012 * math.sin(a + 1.4))], 0.0014, "chrome", 3, caps=False)
            p.tube([(x, -0.045, r), (x, 0.045, r)], 0.014, "chrome", 9)
        for s in (-1, 1):  # the fork and the stays on both sides of the wheels
            p.tube([(-0.5, s * 0.042, r), (-0.3, s * 0.034, r - 0.012), (-0.1, s * 0.012, r - 0.02)], 0.0085, "car", 7, red, caps=False)
            p.tube([(-0.5, s * 0.042, r), (-0.32, s * 0.03, 0.49), (-0.21, s * 0.01, 0.64)], 0.0075, "car", 7, red, caps=False)
            p.tube([(0.5, s * 0.04, r), (0.47, s * 0.04, 0.4), (0.41, s * 0.034, 0.6), (0.4, s * 0.012, 0.66)], 0.011, "car", 8, red, caps=False)
        for a, b, w in (((-0.1, 0, r - 0.02), (0.385, 0, 0.64), 0.018), ((-0.1, 0, r - 0.02), (-0.245, 0, 0.74), 0.0155), ((-0.215, 0, 0.64), (0.37, 0, 0.7), 0.0155), ((0.402, 0, 0.62), (0.355, 0, 0.79), 0.0175)):
            p.tube([a, b], w, "car", 10, red, caps=False)
        p.tube([(-0.245, 0, 0.72), (-0.262, 0, 0.8)], 0.011, "chrome", 8, chrome)
        p.tube([(0.355, 0, 0.78), (0.34, 0, 0.87)], 0.0115, "chrome", 8, chrome)
        p.tube([(0.22, -0.28, 0.955), (0.3, -0.25, 0.955), (0.35, -0.13, 0.9), (0.352, 0, 0.88), (0.35, 0.13, 0.9), (0.3, 0.25, 0.955), (0.22, 0.28, 0.955)], 0.0095, "chrome", 8, chrome, caps=False)
        for s in (-1, 1):
            p.tube([(0.25, s * 0.272, 0.955), (0.24, s * 0.275, 0.955), (0.16, s * 0.29, 0.948), (0.15, s * 0.291, 0.947)], [0.012, 0.0165, 0.0165, 0.02], "rubber", 9)
            for i in range(5):  # streamers
                p.tube([(0.15, s * 0.291, 0.945), (0.11 - 0.008 * i, s * (0.295 + 0.012 * i), 0.88), (0.115 - 0.02 * i, s * (0.29 + 0.026 * i), 0.78 - 0.02 * (i % 3))], 0.0028, "plastic", 3, srgb(("#c8a020", "#d8d4c8", "#b01c1c")[i % 3], "plastic"), caps=False)
        with at(p, (-0.262, 0, 0.785)):  # its saddle, long and white
            n = 13
            s = np.linspace(0, 1, n)
            half, top = np.interp(s, [0, 0.12, 0.4, 0.7, 1], [0.045, 0.074, 0.06, 0.036, 0.024]), 0.052 + 0.02 * (1 - s) ** 2 + 0.006 * np.sin(s * 6)
            a = np.linspace(-0.25, math.pi + 0.25, 9)
            v = np.vstack([np.c_[np.full(9, -0.13 + 0.29 * s[i]), half[i] * np.cos(a), top[i] - 0.034 + 0.034 * np.sin(a)] for i in range(n)])
            p.add(v, [(i * 9 + j, (i + 1) * 9 + j, (i + 1) * 9 + j + 1, i * 9 + j + 1) for i in range(n - 1) for j in range(8)], "plastic", srgb("#d8d4c8", "plastic"), smooth=True)
            for i, turn in ((0, -1), (n - 1, 1)):
                p.poly(v[i * 9 : i * 9 + 9][::turn], "plastic", srgb("#b8b4a8", "plastic"))
        # Crank, pedals, the guard over its chain, the stand
        p.tube([(-0.1, -0.05, r - 0.02), (-0.1, 0.05, r - 0.02)], 0.02, "chrome", 10)
        for s in (-1, 1):
            p.tube([(-0.1, s * 0.05, r - 0.02), (-0.1 + s * 0.09, s * 0.058, r - 0.02 - s * 0.055)], 0.0075, "chrome", 7)
            p.bevel_box((-0.1 + s * 0.09 - 0.035, min(s * 0.06, s * 0.13), r - 0.032 - s * 0.055), (-0.1 + s * 0.09 + 0.035, max(s * 0.06, s * 0.13), r - 0.01 - s * 0.055), 0.004, "rubber")
        with at(p, (0, -0.036, 0)):
            slab(p, [(-0.5, r - 0.028), (-0.1, r - 0.085), (-0.03, r - 0.05), (-0.028, r + 0.02), (-0.09, r + 0.055), (-0.5, r + 0.022)], 0.004, "car", dim(red, 1.1))
        p.tube([(-0.2, 0.02, r - 0.03), (-0.22, 0.14, 0.0)], 0.008, "chrome", 7)
        if wrapped:
            paper, white = srgb("#23508a", "paper"), (0.82, 0.8, 0.74, 0)
            for s in (-1, 1):  # two sheets round the wheel, meeting at its rim, drawn in folds toward the hub, tape across them
                n = 26
                q = np.arange(n) / n * 2 * math.pi
                fold = np.where(np.arange(n) % 2, 1.0, -1.0)
                rows = [np.c_[0.5 + rr * np.cos(q + 0.03 * fold * w), s * (y + 0.006 * fold * w), np.maximum(r + rr * np.sin(q + 0.03 * fold * w), 0.003)] for rr, y, w in ((0.318 + 0.012 * np.sin(q * 3 + s), 0.012, 0.3), (0.3, 0.034, 1.0), (0.17, 0.05, 1.0), (0.05, 0.062, 0.8))]
                v = np.vstack([*rows, [(0.5, s * 0.064, r)]])
                f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)] + [(3 * n + i, 3 * n + (i + 1) % n, 4 * n) for i in range(n)]
                tone = np.r_[np.tile(np.where(np.arange(n) % 2, 1.12, 0.78), 4), 1.0]
                p.add(v, f if s < 0 else [g[::-1] for g in f], "paper", np.c_[np.clip(np.outer(tone, paper[:3]), 0, 1), np.zeros(len(v))], smooth=False)
                for i in range(16):
                    a, rr = i * 2.4, 0.07 + 0.21 * math.sqrt((i + 0.5) / 16)
                    y = float(np.interp(rr, [0.05, 0.17, 0.3], [0.062, 0.05, 0.034])) + 0.0085
                    with at(p, (0.5 + rr * math.cos(a), s * y, r + rr * math.sin(a)), 0 if s < 0 else 180, roll=25 * i):
                        things.star(p, 0.017, "paper", srgb("#d8c070", "paper"))
                for i in range(4):
                    with at(p, (0.5 + 0.17 * math.cos(i * 1.7 + 0.5), s * 0.0605, r + 0.17 * math.sin(i * 1.7 + 0.5)), 0 if s < 0 else 180, roll=70 * i):
                        quad(p, -0.045, -0.009, 0.045, 0.009, "plastic", (0.72, 0.7, 0.62, 0))
            # The second sheet: over the top tube, down on the near side, along the floor to its roll
            path = np.array([(0.10, 0.36), (0.075, 0.5), (0.045, 0.64), (0.0, 0.705), (-0.05, 0.66), (-0.1, 0.45), (-0.15, 0.2), (-0.22, 0.035), (-0.36, 0.006), (-0.56, 0.008), (-0.74, 0.03)])
            m, w_ = len(path), 7
            u = np.linspace(-1, 1, w_)
            rows = [np.c_[0.07 + 0.2 * u + 0.02 * i / m, np.full(w_, y) + 0.018 * np.sin(u * 3 + i * 0.8) * (0 < i < m - 1), np.maximum(z + 0.012 * np.sin(u * 5 + i) * (z > 0.05), 0.004) + 0.045 * u * (0.1 < z < 0.69)] for i, (y, z) in enumerate(path)]
            v = np.vstack(rows)
            f = [(i * w_ + j, i * w_ + j + 1, (i + 1) * w_ + j + 1, (i + 1) * w_ + j) for i in range(m - 1) for j in range(w_ - 1)]
            p.add(v, f, "paper", white, smooth=True)
            q = v.reshape(m, w_, 3)
            way = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0))
            way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
            p.add((q - 0.003 * way).reshape(-1, 3), [g[::-1] for g in f], "paper", paper, smooth=True)  # its printed side, a hair behind the plain one
    if wrapped:
        p.tube([(-0.2, -0.56, 0.036), (0.3, -0.56, 0.036)], 0.035, "paper", 14, srgb("#23508a", "paper"))
        for x, turn in ((-0.2005, -1), (0.3005, 1)):
            p.poly([(x, -0.56 + 0.02 * math.cos(q), 0.036 + 0.02 * math.sin(q)) for q in np.arange(12)[::turn] / 12 * 6.283], "paper", (0.2, 0.17, 0.13, 0))
        with at(p, (0.44, -0.38, 0.0), 30):  # tape, scissors, a ribbon
            p.lathe([(0.042, 0), (0.043, 0.002), (0.043, 0.017), (0.042, 0.019), (0.03, 0.019), (0.03, 0)], "plastic", 20, tint=srgb("#b8a878", "plastic"))
        with at(p, (0.5, -0.56, 0.004), 62):
            shears(p)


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
    # Its body: a wedge whose edges are all soft
    prof = [(-0.082, 0.0), (-0.086, 0.01), (-0.078, 0.022), (0.025, 0.08), (0.045, 0.086), (0.066, 0.08), (0.082, 0.02), (0.084, 0.0)]
    m = len(prof)
    rows = [np.c_[np.full(m, s * w), [y * k + (1 - k) * 0.0 for y, _ in prof], [z * k2 for _, z in prof]] for s, w, k, k2 in ((-1, 0.1, 0.93, 0.9), (-1, 0.088, 1.0, 1.0), (1, 0.088, 1.0, 1.0), (1, 0.1, 0.93, 0.9))]
    v = np.vstack(rows)
    p.add(v, [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(3) for i in range(m - 1)], "plastic", t, smooth=True)
    p.poly(rows[0][::-1], "plastic", dim(t, 0.9)), p.poly(rows[3], "plastic", dim(t, 0.9))
    with at(p, (0, -0.025, 0.0525), pitch=29.5):
        p.lathe([(0.052, 0.0), (0.05, 0.004), (0.046, 0.0045), (0.0005, 0.0045)], "plastic", 18, tint=dim(t, 1.5))
        for i in range(10):
            disc(p, (0.036 * math.cos(i * 0.55), 0.036 * math.sin(i * 0.55), 0.0052), 0.0066, "plastic", (0.05, 0.05, 0.05, 0), 6)
        disc(p, (0, 0, 0.0052), 0.019, "paper", (0.95, 0.92, 0.84, 0), 9)
    p.tube([(-0.122, 0.05, 0.088), (-0.116, 0.05, 0.1), (-0.085, 0.05, 0.121), (0, 0.05, 0.127), (0.085, 0.05, 0.121), (0.116, 0.05, 0.1), (0.122, 0.05, 0.088)], [0.026, 0.028, 0.017, 0.0145, 0.017, 0.028, 0.026], "plastic", 9, t)
    if len(cord):
        p.tube(cord, 0.004, "plastic", 3, dim(t, 0.7), caps=False)


def doily(p: Mesh, r: float, z: float = 0.002) -> None:
    things.doily(p, r, z)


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


def shears(p: Mesh, dye: str = "#c8501c") -> None:
    """Scissors, a little open, lying along x, points to the right."""
    for s in (-1, 1):
        with at(p, (0, 0, 0.0018 * (s > 0)), 7 * s):
            p.add(np.array([(-0.012, -0.006, 0), (0.1, 0.0005 * s, 0), (0.095, 0.004 * s, 0.0008), (-0.012, 0.007, 0), (-0.012, -0.006, 0.0022), (0.1, 0.0005 * s, 0.0016), (0.095, 0.004 * s, 0.0016), (-0.012, 0.007, 0.0022)]),
                  [(4, 5, 6, 7) if s > 0 else (7, 6, 5, 4), (0, 1, 5, 4), (2, 3, 7, 6)] if s > 0 else [(4, 7, 6, 5), (0, 1, 5, 4), (2, 3, 7, 6)], "chrome")
            q = np.linspace(0, 2 * math.pi, 15)
            p.tube(np.c_[-0.056 + 0.026 * np.cos(q) - 0.004, -s * (0.017 + 0.004 * np.cos(q)) + 0.0155 * np.sin(q), np.full(15, 0.0045)], 0.0042, "plastic", 7, srgb(dye, "plastic"), caps=False)
            p.tube([(-0.036, -s * 0.013, 0.0045), (-0.012, 0.0, 0.003)], [0.0055, 0.0048], "plastic", 7, srgb(dye, "plastic"))
    p.lathe([(0.0042, 0.003), (0.0038, 0.0052), (0.0005, 0.0056)], "chrome", 8, (0.004, 0, 0))


def spilt(p: Mesh, c: Sequence[float], r: float, tint: Tint, seed: int = 0) -> None:
    """Flour, sugar, a puddle: thin at its ragged edge, with a few specks beside it."""
    own = np.random.default_rng(seed + 60)
    n = 14
    a = np.arange(n) / n * 2 * math.pi
    k = r * (1 + 0.16 * np.sin(a * 2 + seed) + 0.1 * np.sin(a * 5 + 2 * seed) + own.uniform(-0.07, 0.07, n))
    p.poly([(c[0] + e * math.cos(q), c[1] + e * 0.8 * math.sin(q), c[2]) for q, e in zip(a, k)], "trim", tint)
    for _ in range(4):
        q, e, s = float(own.uniform(0, 6.28)), r * float(own.uniform(1.15, 1.7)), r * float(own.uniform(0.04, 0.12))
        x, y = c[0] + e * math.cos(q), c[1] + e * 0.8 * math.sin(q)
        p.poly([(x - s, y, c[2]), (x, y - s, c[2]), (x + s, y, c[2]), (x, y + s, c[2])], "trim", tint)


def brushed(p: Mesh, w: float, h: float, tint: Tint, seed: int = 0) -> None:
    """A patch of paint tried out on a wall: some strokes of a brush beside each other, no two of a length."""
    own = np.random.default_rng(seed + 40)
    n = 6
    lo, hi = -h / 2 + own.uniform(-0.03, 0.03, n), h / 2 + own.uniform(-0.035, 0.035, n)
    x = np.linspace(-w / 2, w / 2, n + 1) + np.r_[0, own.uniform(-0.008, 0.008, n - 1), 0]
    low, high = [], []
    for i in range(n):  # each ends round, where the brush was lifted
        for u in (0.02, 0.3, 0.7, 0.98):
            e = 0.016 * (2 * u - 1) ** 2
            low.append((x[i] + (x[i + 1] - x[i]) * u, 0, lo[i] + e))
            high.append((x[i] + (x[i + 1] - x[i]) * u, 0, hi[i] - e))
    m = len(low)
    v = np.array(low + high)
    k = np.r_[0.92 + 0.1 * np.sin(np.arange(m) * 1.7 + seed), 1.02 + 0.06 * np.sin(np.arange(m) * 2.1)]
    p.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "plaster", np.c_[np.clip(np.outer(k, tint[:3]), 0, 1), np.zeros(2 * m)])


def carrot(p: Mesh) -> None:
    """Lying along x, its green end to the right; somebody has bitten off the point."""
    x = np.array([-0.078, -0.076, -0.05, -0.02, 0.01, 0.034, 0.044, 0.047])
    r = np.array([0.0075, 0.0095, 0.0112, 0.0135, 0.0158, 0.017, 0.013, 0.004])
    orange = srgb("#d06a1c")
    p.tube(np.c_[x, 0.003 * np.sin(x * 30), x * 0], r, "paint", 12, orange, caps=False)
    for q in range(6):  # rings round it
        e = -0.06 + 0.017 * q + 0.004 * math.sin(q * 3)
        rr = float(np.interp(e, x, r)) + 0.0002
        a = np.linspace(q, q + 2.2, 6)
        p.tube(np.c_[np.full(6, e), 0.003 * math.sin(e * 30) + rr * np.cos(a), rr * np.sin(a)], 0.0004, "paint", 3, dim(orange, 0.55), caps=False)
    a = np.arange(10) / 10 * 2 * math.pi
    bite = np.vstack([[(-0.07, 0, 0)], np.c_[-0.078 + 0.003 * np.sin(a * 5), 0.0078 * np.cos(a), 0.0078 * np.sin(a)]])
    p.add(bite, [(0, 1 + (i + 1) % 10, 1 + i) for i in range(10)], "paint", srgb("#e8a050"), smooth=False)
    green = srgb("#3f7a30")
    for i in range(7):
        s, up = (i - 3) * 0.012, 0.004 + 0.007 * (i % 3)
        p.tube([(0.044, 0, 0.002), (0.075, s * 0.6, 0.006 + up), (0.118 + 0.012 * (i % 2), s * 1.7, up)], [0.0026, 0.0018, 0.0011], "paint", 4, green, caps=False)
        for e in (0.55, 0.72, 0.88):  # and fronds on its stalks
            c = np.array((0.044, 0, 0.002)) * (1 - e) + np.array((0.118 + 0.012 * (i % 2), s * 1.7, up + 0.002)) * e
            for t in (-1, 1):
                p.poly([c, c + (0.004, t * 0.004, 0.001), c + (0.014, t * 0.009, 0.003)][::t], "paint", dim(green, 1.2))


def biscuit(p: Mesh, c: Sequence[float], yaw: float, kind: str, seed: int = 0, r: float = 0.034) -> None:
    """Lying at c, as thick as a pencil, brown at its rim, iced or not: star, round, heart, tree."""
    n = 10 if kind in ("star", "round") else 14
    a = np.arange(n) / n * 2 * math.pi
    if kind == "star":
        k = np.where(np.arange(n) % 2, 0.5, 1.0)
    elif kind == "heart":
        k = 0.86 + 0.2 * np.abs(np.sin(a / 2 + math.pi / 4)) ** 0.5 - 0.42 * np.exp(-(((a - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) ** 2) / 0.06)
    elif kind == "tree":
        k = np.interp(a, [0, 0.5, 1.0, math.pi / 2, 2.14, 2.64, math.pi, 3.8, 4.4, 4.71, 5.02, 5.6, 2 * math.pi], [0.62, 0.72, 0.62, 1.15, 0.62, 0.72, 0.62, 1.05, 0.62, 0.66, 0.62, 1.05, 0.62])
    else:
        k = 1 + 0.025 * np.sin(a * 5 + seed)
    out = np.c_[r * k * np.cos(a), r * k * np.sin(a)]
    brown, gold = srgb("#8a4c22"), srgb("#c89a58")
    with at(p, c, yaw):
        v = np.vstack([np.c_[out, np.zeros(n)], np.c_[out * 0.95, np.full(n, 0.0072)], [(0, 0, 0.0085)]])
        ink = np.vstack([np.tile(brown, (n, 1)), np.tile(gold, (n, 1)), [dim(gold, 1.08)]])
        p.add(v, [*((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)), *((n + i, n + (i + 1) % n, 2 * n) for i in range(n))], "paint", ink, smooth=True)
        if seed % 3:
            t = srgb(("#d8d0c0", "#a82020", "#2f7a3a", "#d8d0c0")[seed % 4])
            w = np.vstack([np.c_[out * 0.76, np.full(n, 0.0088)], [(0, 0, 0.0105)]])
            p.add(w, [(i, (i + 1) % n, n) for i in range(n)], "trim" if seed % 4 in (0, 3) else "paint", t, smooth=True)
            for i in range(3 * (seed % 2)):
                q = i * 1.9 + seed
                p.box((0.013 * math.cos(q) - 0.0014, 0.013 * math.sin(q) - 0.0014, 0.009), (0.013 * math.cos(q) + 0.0014, 0.013 * math.sin(q) + 0.0014, 0.0118), "plastic", srgb(("#c8a020", "#2050a0", "#c02020", "#d8d0c0")[i], "plastic"), skip="b")


def cookie_tin(p: Mesh, r: float = 0.11, h: float = 0.075, name: str = "cookie_tin") -> None:
    """Round, its lid off and leaning on it, the picture on the lid; paper cups inside."""
    t = srgb("#1f3a5a", "paint")
    p.lathe([(r * 0.985, 0.0), (r, 0.003), (r, h - 0.002), (r * 0.985, h), (r * 0.97, h - 0.002), (r * 0.97, 0.03)], "paint", 24, tint=t)
    disc(p, (0, 0, 0.03), r * 0.97, "paper", (0.9, 0.86, 0.76, 0), 24)
    for i in range(7):
        q = i * 1.047
        s = 0.062 if i < 6 else 0.0
        biscuit(p, (s * math.cos(q), s * math.sin(q), 0.034 + 0.008 * (i % 2)), 50 * i, ("round", "star", "heart")[i % 3], i, 0.031)
    with at(p, (0.03, -r - 0.052, 0.004), -10, pitch=-26), at(p, (0, 0, r * 1.02), pitch=90):
        a = np.arange(28) / 28 * 2 * math.pi
        u0, v0, u1, v1 = where("wares", name, 1, 1)
        uv = np.c_[(u0 + u1) / 2 + (u1 - u0) / 2 * 0.98 * np.cos(a), (v0 + v1) / 2 + (v1 - v0) / 2 * 0.98 * np.sin(a)]
        p.add(np.c_[r * 1.01 * np.cos(a), r * 1.01 * np.sin(a), np.zeros(28)], [range(28)], material("wares", name), PLAIN, uv)
        p.lathe([(r * 1.02, -0.018), (r * 1.022, -0.002), (r * 1.01, 0.0)], "paint", 28, tint=t)


def cutlery(p: Mesh, kind: str, long: float = 0.19) -> None:
    """Lying along y, its business end away from whoever sits there: knife, fork, spoon. Silver plate, thin at the waist, its handle broadening."""
    s = np.array([0, 0.04, 0.2, 0.42, 0.56, 0.62])
    half = np.array([0.003, 0.0062, 0.0058, 0.0032, 0.0026, 0.0028]) if kind != "knife" else np.array([0.003, 0.0062, 0.0068, 0.0058, 0.005, 0.0052])
    high = 0.0032 + 0.0026 * np.sin(s * 4.2)
    if kind == "spoon":
        q = np.linspace(0, 1, 7)
        s, half, high = np.r_[s, 0.66 + 0.34 * q], np.r_[half, 0.0155 * np.sin(0.18 + q * 2.8) ** 0.7], np.r_[high, 0.0035 + 0.004 * (2 * q - 1) ** 2]
    elif kind == "knife":
        s, half, high = np.r_[s, 0.63, 0.8, 0.94, 1.0], np.r_[half, 0.0075, 0.0085, 0.0075, 0.0015], np.r_[high, 0.004, 0.0035, 0.003, 0.003]
    else:
        s, half, high = np.r_[s, 0.7, 0.76], np.r_[half, 0.0095, 0.011], np.r_[high, 0.0045, 0.004]
    y = (s - 0.5) * long
    m = len(s)
    dip = -0.0022 if kind == "spoon" else 0.0008
    v = np.vstack([np.c_[-half, y, high], np.c_[half * 0, y, high + dip * (s > 0.62) + 0.0008 * (s < 0.62)], np.c_[half, y, high]])
    p.add(v, [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(2) for i in range(m - 1)], "chrome", smooth=True)
    if kind == "fork":
        for i in range(4):
            x = -0.0093 + 0.0062 * i
            p.add(np.array([(x - 0.0013, y[-1], 0.004), (x + 0.0013, y[-1], 0.004), (x + 0.001, long * 0.42, 0.0032), (x + 0.0006, long * 0.5, 0.0062), (x - 0.0006, long * 0.5, 0.0062), (x - 0.001, long * 0.42, 0.0032)]), [(0, 1, 2, 5), (5, 2, 3, 4)], "chrome", smooth=True)


def bowl(p: Mesh, r: float, h: float, dye: str, inside: str = "#e8e0cc", band: str = "", sides: int = 18) -> None:
    """Glazed, on a foot, with a wall as thick as a finger is not; band: a line painted round it."""
    t = srgb(dye, "glaze")
    p.lathe(rounded([(r * 0.5, 0.0), (r * 0.52, h * 0.09), (r * 0.62, h * 0.2), (r * 0.88, h * 0.55), (r * 0.985, h * 0.92), (r, h)], 1), "glaze", sides, tint=t)
    p.lathe([(r, h), (r * 0.985, h * 1.015), (r * 0.955, h * 0.97), (r * 0.84, h * 0.58), (r * 0.5, h * 0.22), (0.0005, h * 0.18)], "glaze", sides, tint=srgb(inside, "glaze"))
    if band:
        p.lathe([(r * 0.935, h * 0.7), (r * 0.962, h * 0.8)], "glaze", sides, tint=srgb(band, "glaze"))


def helping(p: Mesh, r: float, z: float, dye: str, kind: str, seed: int = 0) -> None:
    """What is in a dish of radius r, filled to z: mash (swirled, a lump of butter running in it), berries, beans, carrots."""
    own = np.random.default_rng(seed + 9)
    t = srgb(dye)
    if kind == "mash":
        n, m = 16, 5
        a = np.arange(n) / n * 2 * math.pi
        rows = [np.c_[r * k * np.cos(a), r * k * np.sin(a), z + 0.034 * (1 - k**2) + 0.006 * np.sin(a * 2 + k * 9) * (0.2 < k < 0.95)] for k in np.linspace(1, 0.12, m)]
        ink = np.vstack([np.tile(dim(t, 0.86 + 0.03 * j), (n, 1)) * np.c_[np.tile((1 + 0.07 * np.sin(a * 2 + j * 1.8 + 1))[:, None], (1, 3)), np.ones(n)] for j in range(m)])
        v = np.vstack([*rows, [(0, 0, z + 0.03)]])
        p.add(v, [*((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)), *(((m - 1) * n + i, (m - 1) * n + (i + 1) % n, m * n) for i in range(n))], "paint", np.vstack([ink, [dim(t, 1)]]), smooth=True)
        with at(p, (0.01, -0.008, z + 0.031), 24, pitch=6):
            p.bevel_box((-0.015, -0.011, 0), (0.015, 0.011, 0.012), 0.004, "plastic", srgb("#d8a838", "plastic"))
        return
    disc(p, (0, 0, z - 0.004), r, "paint", dim(t, 0.45), 18)
    count = {"berries": 26, "beans": 26, "carrots": 20}[kind]
    for i in range(count):
        q, k = i * 2.4 + float(own.uniform(-0.3, 0.3)), r * 0.9 * math.sqrt((i + 0.5) / count)
        c = (k * math.cos(q), k * math.sin(q), z + 0.02 * (1 - (k / r) ** 2) + 0.004 * float(own.uniform(0, 1)))
        tone = dim(t, float(own.uniform(0.75, 1.25)))
        if kind == "berries":
            ball(p, c, 0.0122, "glaze", tone, 6, 3)
        elif kind == "beans":
            w = float(own.uniform(0, 3.14))
            d = np.array((math.cos(w), math.sin(w), float(own.uniform(-0.1, 0.1)))) * 0.034
            p.tube([np.array(c) - d, np.array(c) + (0, 0, 0.004), np.array(c) + d], [0.003, 0.0052, 0.003], "paint", 4, tone, caps=False)
        else:
            with at(p, c, float(own.uniform(0, 360)), pitch=float(own.uniform(-35, 35))):
                p.lathe([(0.0135, -0.004), (0.0135, 0.004), (0.0005, 0.0048)], "paint", 7, tint=tone)


def bird(p: Mesh) -> None:
    """Roast, on its platter among greens: breast, thighs, drumsticks with paper cuffs, the skin darker where it stood out toward the fire."""
    p.lathe(rounded([(0.12, 0.0), (0.13, 0.005), (0.2, 0.014), (0.225, 0.024), (0.222, 0.027), (0.19, 0.017), (0.0005, 0.012)], 1), "chrome", 28, tint=(0.5, 0.5, 0.52, 0))
    brown = srgb("#9a5a20")
    n, m = 14, 9
    s = np.linspace(0, 1, m)
    a = np.arange(n) / n * 2 * math.pi
    fat = np.array([0.012, 0.05, 0.078, 0.093, 0.099, 0.095, 0.08, 0.05, 0.012])
    rows, ink = [], []
    for j in range(m):
        keel = 1 + 0.13 * np.exp(-((a - math.pi / 2) ** 2) / 0.5) * (0.3 < s[j] < 0.95) - 0.05 * np.exp(-((a - math.pi / 2) ** 2) / 0.02)
        z = 0.085 + 0.012 * math.sin(s[j] * 3) + fat[j] * 0.86 * np.sin(a) * keel
        rows.append(np.c_[np.full(n, -0.14 + 0.27 * s[j]), fat[j] * np.cos(a), np.maximum(z, 0.013)])
        k = (0.74 + 0.42 * np.clip(np.sin(a), 0, 1)) * (1 + 0.1 * np.sin(a * 5 + j * 2.1))
        ink.append(np.c_[np.outer(k, brown[:3]) * (1.0, 1 - 0.1 * np.sin(j * 1.3) ** 2, 0.9), np.zeros(n)])
    p.add(np.vstack(rows), [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n)[::-1] for j in range(m - 1) for i in range(n)], "glaze", np.clip(np.vstack(ink), 0, 1) * (0.75, 0.75, 0.75, 1), smooth=True)
    skin = (*(0.75 * v for v in brown[:3]), 0.0)
    for q in (-1, 1):
        p.tube([(0.03, q * 0.075, 0.075), (0.075, q * 0.098, 0.078), (0.115, q * 0.09, 0.088), (0.155, q * 0.065, 0.104), (0.19, q * 0.046, 0.118)], [0.024, 0.045, 0.04, 0.022, 0.0105], "glaze", 10, dim(skin, 0.92), caps=False)
        with at(p, (0.19, q * 0.046, 0.118), 0):
            p.tube([(-0.004, 0, -0.001), (0.026, -q * 0.008, 0.008)], [0.0125, 0.0165], "paper", 9, (0.95, 0.93, 0.88, 0))
        p.tube([(-0.055, q * 0.08, 0.1), (-0.09, q * 0.108, 0.082), (-0.05, q * 0.118, 0.066), (-0.02, q * 0.112, 0.06)], [0.02, 0.018, 0.014, 0.008], "glaze", 8, dim(skin, 0.82))
    for i in range(14):  # greens and a few onions round it
        q = i * 0.449
        c = np.array((0.178 * math.cos(q), 0.158 * math.sin(q), 0.017))
        if i % 3 == 0:
            ball(p, c + (0, 0, 0.011), 0.017, "glaze", srgb("#c89a58", "glaze"), 9, 5, 0.9)
        else:
            for t in (-1, 0, 1):
                w = q + t * 0.9
                p.poly([c, c + (0.022 * math.cos(w - 0.4), 0.022 * math.sin(w - 0.4), 0.014), c + (0.036 * math.cos(w), 0.036 * math.sin(w), 0.006), c + (0.022 * math.cos(w + 0.4), 0.022 * math.sin(w + 0.4), 0.014)], "paint", dim(srgb("#3f6a28"), 0.8 + 0.3 * (t == 0)))


def record(p: Mesh, name: str) -> None:
    """A record in its sleeve, standing on z 0 with its back at y 0; the disc looks out a little at its side."""
    s = 0.315
    p.box((-s / 2, -0.0045, 0), (s / 2, 0, s), "paper", srgb("#c8c0ac", "paper"), skip="fk")
    with at(p, (0, -0.0045, s / 2)):
        hang(p, "wares", name, s, s, 0.0)
    a = np.linspace(-0.9, 0.9, 13)
    p.poly([(s / 2 - 0.11 + 0.15 * math.cos(q), -0.002, s / 2 + 0.15 * math.sin(q)) for q in a], "plastic", srgb("#0c0c0e", "plastic"))


def frost(p: Mesh, wide: float, long: float) -> None:
    """Snow lying on the shoulders and upper arms of a coat that hangs from the origin (as `coat` makes it, so wide and so long), blown into its collar and caught here and there in its cloth."""
    k = 1 / max(1.0, 0.6 / max(long * 0.8, 0.3))
    for s in (-1, 1):
        path = np.array([(s * wide * u, y, z * k, r) for u, y, z, r in ((0.1, -0.056, -0.018, 0.026), (0.17, -0.056, -0.035, 0.03), (0.36, -0.06, -0.085, 0.05), (0.47, -0.066, -0.17, 0.054), (0.53, -0.069, -0.27, 0.053))])
        n, m = 12, 7
        line = np.stack([np.interp(np.linspace(0, 4, n), np.arange(5), path[:, c]) for c in range(4)], -1)
        d = np.gradient(line[:, :3], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        front = np.array([0, -1.0, 0])
        up = np.cross(d, front) * s
        up *= np.sign(up[:, 2:3] + 1e-9)
        a = np.linspace(math.radians(-8), math.radians(168), m + 1)
        rows = []
        for i in range(n):
            e = math.sin(math.pi * min(1.0, 0.1 + 0.94 * i / (n - 1))) ** 0.45
            t = (0.026 * np.sin((a - a[0]) / (a[-1] - a[0]) * math.pi) ** 0.6 * e * (1 + 0.25 * math.sin(i * 2.1 + s) * np.cos(a * 2)) - 0.004)
            r = line[i, 3] + t
            q = a + 0.1 * math.sin(i * 1.7 + s)
            rows.append(line[i, :3] + r[:, None] * (np.cos(q)[:, None] * front + np.sin(q)[:, None] * up[i]))
        v = np.vstack(rows)
        w = m + 1
        f = [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j) for i in range(n - 1) for j in range(m)]
        c = v[list(f[len(f) // 2])]
        if np.cross(c[1] - c[0], c[2] - c[0]) @ (c.mean(0) - line[n // 2, :3]) < 0:
            f = [g[::-1] for g in f]
        p.add(v, f, "snow", (0.5, 0.5, 0.5, 0), smooth=True)
    own = np.random.default_rng(4)
    for _ in range(26):  # in its cloth, more of it high up
        x, z = float(own.uniform(-0.42, 0.42)) * wide, -0.09 - 0.62 * float(own.uniform(0, 1)) ** 1.8
        y = -(0.05 + 0.1 * math.cos(x / (wide / 2) * math.pi / 2)) - 0.012
        r = 0.0045 + 0.008 * float(own.uniform(0, 1)) ** 2
        ball(p, (x, y, z), r, "snow", (0.5, 0.5, 0.5, 0), 5, 3, 0.9)
    p.tube([(-0.07, -0.06, 0.012), (-0.03, -0.083, 0.016), (0.03, -0.085, 0.015), (0.072, -0.06, 0.012)], [0.008, 0.016, 0.015, 0.007], "snow", 7, (0.5, 0.5, 0.5, 0))  # along its collar
