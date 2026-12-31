"""Behind the bookcase: a narrow room, warm, very tidy, one chair. Opposite the door the pigeonholes, one for each house of the street, with what its grown man or woman once had taken away, lost or given when they were eight; under the round
window the desk with the register; under the stairs the street itself, small, with a light in every house. Nothing here is hidden: nobody has ever asked."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from cabooks import CLOTH
from camodel import NUMBERS, model
from caplan import HOLES, LEFT, Y1
from casmall import (
    BRASS,
    BRASS_C,
    CREAM_,
    INK,
    PAGE,
    hers,
    his,
    lines,
    sheaf,
)
from caup import trough
from cawalls import SECRET
from kit import Asset, Mesh, Tint, srgb
from living import woven
from small import aimed, cable, pencil
from things import at, chair, dim, glow, lean, level, light_bulb, quad, rounded
from walls import on, outlet

FIR: Tint = (0.70, 0.78, 0.90, 0.10)
"""On `oak`: planed, waxed, gone the colour of honey."""
WOOD: Tint = (0.60, 0.53, 0.48, 0.12)
EAST = 0.05
ORDER = ("ladder", "show", "couple", "icicles", "dark", "candles", "kids", "blue", "engineer", "party", "grandmother", "den", "dinner")
"""As one walks round the street; so stand the pigeonholes, and so the lines in the register."""
ROWS = (5, 5, 3)
CW, CH, CD, T = 0.244, 0.196, 0.215, 0.012
"""One hole: width, height, depth; the board between two."""
BASE, MIDY = 1.02, 6.00
"""Under the lowest row; the middle of it all along the wall."""
DESK = (LEFT + 0.004, 7.27, EAST - 0.004, Y1 - 0.002, 0.745)


def secret(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    model(a)
    pigeonholes(a)
    boxes(p)
    desk(a)
    register(p)
    on_the_desk(a)
    seat(a)
    woven(p, first)
    a.sound("pen", (-0.70, 7.45, 0.8))


# --- The pigeonholes
def place(i: int) -> tuple[float, float]:
    """Middle of a hole along the wall (x of the frame `on` the wall, to the right as one looks) and its floor's height; the first row is the top one."""
    row, k = (0, i) if i < 5 else (1, i - 5) if i < 10 else (2, i - 10)
    n = ROWS[row]
    pitch = CW + T
    return (k - (n - 1) / 2) * pitch, BASE + (2 - row) * (CH + T + 0.030)


def pigeonholes(a: Asset) -> None:
    p = a.near
    with on(p, "E", EAST, MIDY):
        pitch, up = CW + T, CH + T + 0.030
        wide = 5 * pitch + T
        # The case: back, sides, boards; the row of three stands in the middle of the lowest, a small cupboard to each side of it
        z1 = BASE + 3 * up
        p.poly([(-wide / 2, -0.004, BASE - T), (wide / 2, -0.004, BASE - T), (wide / 2, -0.004, z1), (-wide / 2, -0.004, z1)], "oak", dim(FIR, 0.85))
        for x in (-wide / 2 + T / 2, wide / 2 - T / 2):
            p.bevel_box((x - T / 2 - 0.003, -CD - 0.008, BASE - T - 0.012), (x + T / 2 + 0.003, -0.002, z1 + 0.004), 0.0025, "oak", FIR)
        for r in range(4):  # boards along, the one under each row broad enough for a card on its edge
            z = BASE + r * up
            lo, hi = (z - T - 0.030, z) if r < 3 else (z - 0.030, z - 0.030 + T)
            if r < 3:
                p.box((-wide / 2 + T, -CD, z - T), (wide / 2 - T, -0.004, z), "oak", FIR, skip="lrk")
                p.bevel_box((-wide / 2 + T, -CD - 0.005, lo), (wide / 2 - T, -CD + 0.006, hi - 0.001), 0.002, "oak", dim(FIR, 0.95))
            else:
                p.bevel_box((-wide / 2 - 0.014, -CD - 0.020, lo), (wide / 2 + 0.014, -0.002, hi + 0.004), 0.004, "oak", FIR)
        for r, n in ((2, 5), (1, 5), (0, 5)):
            z = BASE + r * up
            for k in range(1, n):
                x = (k - n / 2) * pitch
                p.bevel_box((x - T / 2, -CD + 0.002, z), (x + T / 2, -0.004, z + CH), 0.0015, "oak", dim(FIR, 1.02))
        for s in (-1, 1):  # two small doors, shut, a turned knob
            x = s * 2 * pitch
            with at(p, (x, -CD + 0.004, BASE)):
                p.bevel_box((-CW / 2 + 0.002, -0.012, 0.002), (CW / 2 - 0.002, 0.0, CH - 0.002), 0.003, "oak", dim(FIR, 0.97))
                with at(p, (-s * (CW / 2 - 0.022), -0.012, CH / 2), pitch=90):
                    p.lathe([(0.005, 0), (0.005, 0.006), (0.010, 0.012), (0.009, 0.018), (0.0004, 0.020)], "walnut", 14, tint=WOOD)
        for i, name in enumerate(ORDER):
            x, z = place(i)
            with at(p, (x, -CD - 0.0055, z - 0.022)):  # brass frame, a card, the number in her hand
                p.bevel_box((-0.036, -0.0022, -0.0155), (0.036, 0.001, 0.0155), 0.001, "chrome", BRASS_C)
                quad(p, -0.033, -0.0125, 0.033, 0.0125, "trim", dim(PAGE, 0.85), -0.0026)
                hers(p, NUMBERS[name], 0, -0.0085, 0.0170, -0.0030, seed=i, pen=0.115, middle=True, tint=dim(INK, 0.7))
            with at(p, (x, -CD * 0.52, z + 0.0004)):
                THINGS[name](p)
        with at(p, (0, 0, BASE + 3 * up + 0.02), scale=(1, 1.9, 1)):  # the twin of the one over the empty frame upstairs
            trough(a, 0.30, 0.052, "secret", 1.0)
        z = BASE + 3 * up + 0.05
        cable(p, [(0.02, -0.004, z), (0.40, -0.005, z + 0.004), (wide / 2 + 0.05, -0.005, z - 0.02), (wide / 2 + 0.075, -0.005, z - 0.12), (wide / 2 + 0.075, -0.005, 0.55), (wide / 2 + 0.075, -0.012, 0.335)], 0.0024, srgb("#5a4632", "plastic"), 6, 3)
    outlet(p, "E", EAST, MIDY - (5 * (CW + T) + T) / 2 - 0.075, 0.30)
    a.solid_box(EAST - 0.20, MIDY - 0.66, EAST, MIDY + 0.66, 1.7)


def handkerchief(p: Mesh, w: float, d: float, tint: Tint, seed: int = 0, z: float = 0.0015) -> None:
    """A square of cotton, spread, its creases still in it."""
    n, m = 12, 10
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, m + 1))
    h = z + 0.0016 * (np.exp(-((u * 6) ** 2)) + np.exp(-((v * 6) ** 2)) + np.exp(-(((np.abs(u) - 0.5) * 9) ** 2))) + np.abs(rng.normal(0, 0.0005, u.shape))
    q = np.c_[(u * w / 2).ravel(), (v * d / 2).ravel(), h.ravel()]
    p.add(q, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)], "cloth_plain", tint, smooth=True)


def sharpener(p: Mesh) -> None:
    """1636. The one off the wall of room 4: every part of it, by size, in a row; it worked when it was put together again, and one screw was over."""
    handkerchief(p, 0.215, 0.165, (0.86, 0.85, 0.82, 0), 3)
    steel, black = srgb("#b4b2ac", "chrome"), srgb("#23231f", "metal")
    with aimed(p, (-0.078, 0.025, 0.024), (0, -1, 0)):  # its housing
        p.lathe([(0.0195, 0.0), (0.0225, 0.004), (0.0225, 0.036), (0.0195, 0.040), (0.0175, 0.040), (0.0175, 0.004)], "metal", 20, tint=black)
    with aimed(p, (-0.030, 0.030, 0.014), (0.25, -1, 0)):  # the ring with the holes
        p.lathe([(0.0045, 0.0), (0.0185, 0.0), (0.0195, 0.003), (0.0185, 0.006), (0.0045, 0.006), (0.0045, 0.0)], "chrome", 20, tint=steel)
    for k in range(2):  # two cutters, fluted
        with aimed(p, (0.004 + 0.022 * k, 0.045, 0.0085), (0.05, -1, 0)):
            n = 16
            a = np.arange(n) / n * 2 * math.pi
            v = np.array([((0.0062 + 0.0014 * (i % 2)) * math.cos(q + z * 14), (0.0062 + 0.0014 * (i % 2)) * math.sin(q + z * 14), z) for z in (0.0, 0.016, 0.032) for i, q in enumerate(a)])
            p.add(v, [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for r in range(2) for i in range(n)], "chrome", steel)
            p.poly(v[2 * n :], "chrome", steel)
            p.poly(v[:n][::-1], "chrome", steel)
    p.tube([(0.052, 0.045, 0.0055), (0.053, -0.005, 0.0055), (0.050, -0.012, 0.0055), (0.034, -0.014, 0.0055)], 0.0028, "chrome", 10, steel)  # crank and its knob
    with aimed(p, (0.034, -0.014, 0.0085), (-0.3, -1, 0)):
        p.lathe([(0.004, 0), (0.0075, 0.003), (0.0068, 0.015), (0.0088, 0.021), (0.006, 0.026), (0.0004, 0.027)], "paint", 14, tint=srgb("#5a2a20", "paint"))
    for k in range(5):  # screws, the last a little apart
        x = -0.082 + 0.017 * k + (0.022 if k == 4 else 0)
        with aimed(p, (x, -0.045, 0.0050), (0.1, 1, 0)):
            p.lathe([(0.0004, 0.0), (0.0030, 0.0006), (0.0036, 0.0022), (0.0016, 0.0028), (0.0014, 0.012), (0.0003, 0.0145)], "chrome", 10, tint=steel)
    with at(p, (0.078, 0.020, 0.002), 14):
        p.box((-0.010, -0.030, 0), (0.010, 0.030, 0.0016), "metal", black)


def snowmen(p: Mesh) -> None:
    """1624. Off a birthday cake; and the second one, which he had said he did not have."""
    white, black, red = srgb("#e4e0d6", "plastic"), srgb("#1c1c1e", "plastic"), srgb("#a8261e", "plastic")
    for x, y, yaw, k in ((-0.022, 0.0, -14, 1.0), (0.030, 0.018, 20, 0.96)):
        with at(p, (x, y, 0), yaw, scale=k):
            p.lathe(lean(rounded([(0.0125, 0.0), (0.0165, 0.004), (0.0175, 0.013), (0.0125, 0.023), (0.0105, 0.026), (0.0130, 0.033), (0.0105, 0.041), (0.0075, 0.044), (0.0088, 0.050), (0.0070, 0.057), (0.0004, 0.060)], 2), 0.0003), "plastic", 18, tint=white)
            p.lathe([(0.0115, 0.0555), (0.0118, 0.0572), (0.0070, 0.0576), (0.0066, 0.0665), (0.0004, 0.067)], "plastic", 16, tint=black)
            p.lathe([(0.0092, 0.042), (0.0105, 0.0435), (0.0098, 0.0462), (0.0080, 0.0465)], "plastic", 16, tint=red)
            for z, r in ((0.014, 0.0172), (0.020, 0.0145), (0.033, 0.0128)):
                p.tube([(0, -r + 0.001, z), (0, -r - 0.0008, z)], 0.0012, "plastic", 7, black)
            for s in (-1, 1):
                p.tube([(s * 0.0026, -0.0082, 0.0520), (s * 0.0026, -0.0092, 0.0520)], 0.0008, "plastic", 6, black)
            p.tube([(0, -0.0085, 0.0498), (0, -0.0145, 0.0494)], [0.0011, 0.0002], "plastic", 7, srgb("#c8641e", "plastic"))


def note(p: Mesh) -> None:
    """1608. Folded small in the way they all knew, to be passed from desk to desk. It was taken away half way across the room, and is still shut."""
    c = srgb("#d9d2b8", "trim")
    o = [(-0.030, -0.018), (0.030, -0.018), (0.0, 0.034)]
    t = 0.0045
    v = np.array([(x, y, z) for z in (0.0006, t) for x, y in o])
    with at(p, (0.0, 0.0, 0.0), 22):
        p.add(v, [(3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)], "trim", c)
        for a, b in (((-0.030, -0.018), (0.011, 0.015)), ((0.004, -0.018), (0.0165, 0.0055))):
            d = np.array(b) - a
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * 0.0005
            p.poly([(*(np.array(a) - n), t + 0.0003), (*(np.array(b) - n), t + 0.0003), (*(np.array(b) + n), t + 0.0003), (*(np.array(a) + n), t + 0.0003)], "trim", dim(c, 0.6))
        for k in range(8):  # rules of the exercise book it was torn from
            y = -0.014 + 0.0052 * k
            w = 0.026 * (1 - (y + 0.018) / 0.052)
            if w > 0.004:
                level(p, -w, y, w, y + 0.0004, t + 0.0004, "paper", srgb("#8a9ab4", "paper"))


def slingshot(p: Mesh) -> None:
    """1612. A good one, of ash; and beside it, in a twist of paper, a piece of the window."""
    wood = (0.86, 0.72, 0.52, 0.1)
    with at(p, (-0.035, 0.004, 0.0), 28):
        r = 0.0085
        p.tube([(0, -0.080, r), (0, -0.045, r), (0.001, -0.012, r)], [0.0105, 0.0092, 0.0098], "wood_raw", 14, wood)
        for s in (-1, 1):
            p.tube([(0.0, -0.018, r), (s * 0.014, 0.004, r), (s * 0.028, 0.028, r), (s * 0.032, 0.058, r)], [0.0088, 0.0082, 0.0074, 0.0078], "wood_raw", 12, wood)
            p.tube([(s * 0.032, 0.046, r), (s * 0.032, 0.054, r)], 0.0092, "cloth_plain", 12, srgb("#c8bca0", "cloth_plain"))
        q = np.linspace(0, 1, 13)
        for s in (-1, 1):
            p.tube(np.c_[s * (0.032 + 0.030 * np.sin(q * math.pi) * (1 - q * 0.5)) * (1 - q) + 0.050 * q, 0.050 - 0.13 * q + 0.03 * np.sin(q * 5), 0.0125 - 0.0095 * np.minimum(q * 4, 1)], 0.0026, "rubber", 7, srgb("#8a3a2a", "rubber"), caps=False)
        p.bevel_box((0.030, -0.094, 0.0004), (0.070, -0.072, 0.0044), 0.0015, "rubber", srgb("#6a4024", "rubber"))
    with at(p, (0.068, 0.030, 0.0)):
        n = 9
        rng = np.random.default_rng(5)
        u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
        z = 0.0012 + 0.020 * np.clip(np.hypot(u, v) - 0.45, 0, 1) ** 1.2 + np.abs(rng.normal(0, 0.0024, u.shape))
        q = np.c_[(0.036 * u).ravel(), (0.034 * v).ravel(), z.ravel()]
        f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)]
        p.add(q, f, "trim", srgb("#c8bfa6", "trim"))
        p.add(q - (0, 0, 0.0006), [g[::-1] for g in f], "trim", srgb("#b4ab92", "trim"))
        o = [(-0.018, -0.010), (0.016, -0.013), (0.020, 0.006), (-0.004, 0.018)]
        with at(p, (0, 0, 0.010), pitch=8, roll=6):
            for x0, y0, x1, y1 in ((*o[i], *o[(i + 1) % 4]) for i in range(4)):
                p.poly([(x0, y0, 0), (x1, y1, 0), (x1, y1, 0.003), (x0, y0, 0.003)], "chrome", (0.55, 0.72, 0.66, 0))
            p.clear(points=[(x, y, 0.003) for x, y in o])


def card(p: Mesh) -> None:
    """1532. An apple, painted by a boy of ten with a real brush, a leaf, a light on its cheek; for the one beside him, who could not read yet."""
    with at(p, (0.0, 0.045, 0.0), pitch=-15):
        w, h = 0.066, 0.092
        p.box((-w, -0.0012, 0), (w, 0, 2 * h * 0.92), "trim", (0.60, 0.585, 0.52, 0))
        red, dark, light = srgb("#a8281e", "paint"), srgb("#6e1a18", "paint"), srgb("#d8705a", "paint")
        cx, cz = 0.0, 0.078

        def blot(o: list[tuple[float, float]], c: Tint, k: int) -> None:
            p.poly([(cx + x, -0.0014 - 0.0002 * k, cz + z) for x, z in o], "paint", c)

        t = np.linspace(0, 2 * math.pi, 33)[:-1]
        r = lambda q: 0.040 * (1 - 0.16 * math.exp(-(((q - math.pi / 2) / 0.35) ** 2)) - 0.06 * math.exp(-(((q - 1.5 * math.pi) / 0.3) ** 2)) + 0.03 * math.cos(2 * q))
        blot([(1.02 * r(q) * math.cos(q) + 0.001, r(q) * math.sin(q) - 0.0015) for q in t], dark, 0)
        blot([(0.95 * r(q) * math.cos(q) - 0.002, 0.95 * r(q) * math.sin(q) + 0.0012) for q in t], red, 1)
        blot([(-0.018 + 0.006 * math.cos(q) + 0.003 * math.sin(q), 0.012 + 0.013 * math.sin(q)) for q in t[::2]], light, 2)
        blot([(-0.002, 0.030), (0.0025, 0.030), (0.0065, 0.050), (0.0025, 0.052)], srgb("#4a3420", "paint"), 2)
        blot([(0.005, 0.042), (0.016, 0.050), (0.030, 0.049), (0.022, 0.040), (0.012, 0.037)], srgb("#4c6a34", "paint"), 3)
        blot([(0.006, 0.0422), (0.028, 0.0482), (0.0065, 0.0408)], srgb("#7a9a54", "paint"), 4)


def ruler(p: Mesh) -> None:
    """1540, their own. One ruler for two on one bench; it broke in 1931. Her hair ribbon."""
    wood = srgb("#c8a468", "trim")
    for s, yaw, off in ((-1, 5, 0.0), (1, -4, 0.0042)):
        with at(p, (0.0, s * 0.0045, off), yaw):
            x0, x1 = -0.082, 0.082
            jag = [(x1, -0.013), (x1 - 0.006, -0.006), (x1 + 0.004, -0.001), (x1 - 0.003, 0.005), (x1 + 0.006, 0.013)] if s > 0 else [(x1, -0.013), (x1, 0.013)]
            o = [(x0, 0.013), (x0, -0.013), *jag]
            n = len(o)
            v = np.array([(x, y, z) for z in (0.0006, 0.0040) for x, y in o])
            p.add(v, [tuple(range(n, 2 * n)), *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))], "trim", wood)
            for k in range(15):
                x = x0 + 0.010 * (k + 0.5)
                level(p, x - 0.0003, 0.013 - (0.009 if k % 5 == 0 else 0.0055), x + 0.0003, 0.0128, 0.0042, "paper", srgb("#2a2622", "paper"))
    blue = srgb("#5a7a9a", "cloth_plain")
    q = np.linspace(0, 2 * math.pi, 17)
    for x in (-0.004, 0.004):
        p.tube(np.c_[np.full(17, x), 0.0215 * np.cos(q), 0.0052 + 0.0052 * np.sin(q)], 0.0022, "cloth_plain", 7, blue, caps=False)
    for s in (-1, 1):
        p.tube([(0, -0.002, 0.0115), (s * 0.014, 0.008, 0.017), (s * 0.026, 0.006, 0.014), (s * 0.020, -0.006, 0.0125), (0, -0.002, 0.0118)], [0.002, 0.003, 0.0034, 0.003, 0.002], "cloth_plain", 8, blue)
        p.tube([(0, -0.002, 0.0115), (s * 0.016, -0.018, 0.010), (s * 0.022, -0.036, 0.0032), (s * 0.026, -0.052, 0.003)], [0.0022, 0.003, 0.0032, 0.0026], "cloth_plain", 8, blue)


def plane(p: Mesh) -> None:
    """1536. A spelling test: nine of ten. One wing is longer; it flew in curves."""
    c = (0.60, 0.585, 0.53, 0)
    with at(p, (0.0, 0.012, 0.034), 24, pitch=4):
        nose, tail = np.array((0.0, -0.095, 0.0)), 0.080
        for s, w in ((-1, 0.062), (1, 0.074)):
            keel = np.array((0.0, tail, -0.028))
            root = np.array((s * 0.004, tail, 0.004))
            tip = np.array((s * w, tail + 0.004, 0.014))
            for q, k in (((nose, root, tip), 1.0), ((nose, keel, root), 0.86)):
                o = [tuple(u) for u in q]
                p.poly(o, "trim", dim(c, k))
                p.poly(o[::-1], "trim", dim(c, k * 0.93))
            for k in range(1, 6):  # its blue rules run askew over the wing
                a_ = nose + (root - nose) * (k / 6)
                b_ = nose + (tip - nose) * min(1.0, k / 6 + 0.02)
                d = np.array((0, 0.0005, 0.0))
                o = [tuple(a_ - d + (0, 0, 0.0006)), tuple(b_ - d + (0, 0, 0.0006)), tuple(b_ + d + (0, 0, 0.0006)), tuple(a_ + d + (0, 0, 0.0006))]
                p.poly(o if s > 0 else o[::-1], "paper", srgb("#8a9ab4", "paper"))
    p.tube([(-0.008, 0.02, 0.0), (0.0, 0.02, 0.012)], 0.001, "trim", 4)


def fork(p: Mesh) -> None:
    """1528. A tuning fork; he had struck it on his desk and held it to the window, and the whole pane sang."""
    steel = srgb("#8e9094", "chrome")
    with at(p, (0.0, 0.0, 0.0052), 62):
        for s in (-1, 1):
            p.bevel_box((-0.012, s * 0.0085 - 0.0026, -0.0028), (0.088, s * 0.0085 + 0.0026, 0.0028), 0.0009, "chrome", steel)
        q = np.linspace(math.pi / 2, 1.5 * math.pi, 9)
        p.tube(np.c_[-0.012 + 0.0085 * np.cos(q), 0.0085 * np.sin(q), 0 * q], 0.0030, "chrome", 8, steel)
        p.tube([(-0.020, 0, 0), (-0.030, 0, 0), (-0.056, 0, 0), (-0.060, 0, 0)], [0.0034, 0.0026, 0.0026, 0.0040], "chrome", 12, steel)
        p.lathe([(0.0004, -0.0045), (0.0040, -0.002), (0.0045, 0.001), (0.0030, 0.004), (0.0004, 0.005)], "chrome", 10, (-0.063, 0, 0), steel)


def key(p: Mesh) -> None:
    """1516. The key of a clockwork engine. A label, tied on: capitals, ruled above and below."""
    brass = srgb("#a8823c", "chrome")
    with at(p, (-0.018, -0.01, 0.0036), -20):
        q = np.linspace(0, 2 * math.pi, 21)
        for s in (-1, 1):
            p.tube(np.c_[-0.012 + 0.0105 * np.sin(q), s * 0.0135 + 0.0105 * np.cos(q), 0.0 * q], 0.0024, "chrome", 8, brass, caps=False)
        p.tube([(-0.008, 0, 0), (0.030, 0, 0)], 0.0036, "chrome", 12, brass)
        p.tube([(0.030, 0, 0), (0.0302, 0, 0)], 0.0024, "rubber", 4)
    cable(p, [(-0.030, 0.006, 0.006), (-0.010, 0.030, 0.0014), (0.022, 0.034, 0.0014), (0.036, 0.026, 0.0022)], 0.0006, srgb("#c8bca0", "cloth_plain"), 5, 4, "cloth_plain")
    with at(p, (0.062, 0.016, 0.0014), -12):
        p.poly([(-0.030, 0.0, 0), (-0.024, -0.0125, 0), (0.030, -0.0125, 0), (0.030, 0.0125, 0), (-0.024, 0.0125, 0)], "trim", srgb("#d0b884", "trim"))
        with at(p, (0, 0, 0.0006), pitch=-90):
            his(p, "ENGINE 7", -0.020, -0.0040, 0.0075)


def cards(p: Mesh) -> None:
    """1600. A pack in a rubber band; one corner of the top card is bent, by a finger's breadth."""
    with at(p, (0.0, 0.0, 0.0), 17):
        w, d = 0.0315, 0.044
        rng = np.random.default_rng(3)
        for k in range(5):
            x, y = rng.normal(0, 0.0005, 2)
            p.box((x - w, y - d, 0.0006 + 0.0032 * k), (x + w, y + d, 0.0006 + 0.0032 * (k + 1) - 0.0003), "trim", (0.56, 0.55, 0.50, 0), skip="b" if k else "")
        z = 0.0168
        o = [(-w, -d), (w, -d), (w, d - 0.014), (w - 0.014, d), (-w, d)]
        p.poly([(x, y, z) for x, y in o], "trim", (0.60, 0.59, 0.55, 0))
        p.poly([(w, d - 0.014, z), (w, d, z + 0.007), (w - 0.014, d, z)], "trim", (0.60, 0.59, 0.55, 0))
        blue = srgb("#2c4468", "paper")
        p.poly([(x * 0.86, y * 0.90 - 0.0006, z + 0.0003) for x, y in o], "paper", blue)
        for i in range(3):
            for j in range(5):
                x, y = -0.017 + 0.017 * i, -0.030 + 0.0145 * j
                if x + y < 0.040:
                    p.poly([(x, y - 0.0052, z + 0.0006), (x + 0.0052, y, z + 0.0006), (x, y + 0.0052, z + 0.0006), (x - 0.0052, y, z + 0.0006)], "trim", (0.55, 0.54, 0.50, 0))
        red = srgb("#a8543c", "rubber")
        p.tube([(-w - 0.001, 0.002, 0.001), (-w - 0.001, 0.003, z + 0.0004), (0, 0.0045, z + 0.0014), (w + 0.001, 0.003, z + 0.0004), (w + 0.001, 0.002, 0.001)], 0.0013, "rubber", 6, red, caps=False)


def mitten(p: Mesh) -> None:
    """1476. Small, blue green, a pale cuff. The other hangs on the line."""
    from wear import mitten as knitted

    with at(p, (-0.052, -0.012, 0.0165), -72, pitch=-88):
        knitted(p, srgb("#4a8a94", "wool"), 0.46, srgb("#d6cfbe", "wool"))


def yoyo(p: Mesh) -> None:
    """1472. Red, of wood; its string wound as it should be, and the loop ready for a finger."""
    red = srgb("#a4241c", "car")
    with at(p, (0.0, 0.0, 0.0285), 58):
        for s in (-1, 1):
            with aimed(p, (s * 0.0022, 0, 0), (s, 0, 0)):
                p.lathe(lean(rounded([(0.008, 0.0), (0.0225, 0.0016), (0.0275, 0.0045), (0.0282, 0.0085), (0.0245, 0.0135), (0.0150, 0.0165), (0.0004, 0.0172)], 3), 0.0002), "car", 28, tint=red)
                p.lathe([(0.0135, 0.0171), (0.0115, 0.0178)], "metal", 24, tint=srgb("#c8a850", "metal"))
        p.tube([(-0.0024, 0, 0), (0.0024, 0, 0)], 0.0175, "cloth_plain", 22, srgb("#d8d0ba", "cloth_plain"))
        t = np.linspace(0, 1, 12)
        p.tube(np.c_[0.001 + 0.03 * t**2, -0.019 - 0.030 * t, -0.0265 * np.minimum(1, t * 1.6) ** 0.8 - 0.0007 * 0], 0.0007, "cloth_plain", 5, srgb("#d8d0ba", "cloth_plain"), caps=False)
        q = np.linspace(0, 2 * math.pi, 13)
        p.tube(np.c_[0.031 + 0.008 * np.cos(q) + 0.007, -0.052 + 0.0062 * np.sin(q), np.full(13, -0.0272)], 0.0007, "cloth_plain", 5, srgb("#d8d0ba", "cloth_plain"), caps=False)


def wishbone(p: Mesh) -> None:
    """1644. Dried on the radiator of room 2, for a wish. She was waiting for somebody to pull the other end."""
    bone = (0.98, 0.90, 0.74, 0.05)
    with at(p, (0.0, 0.0, 0.0), -24):
        p.box((-0.052, -0.040, 0.0004), (0.052, 0.040, 0.0030), "cloth_plain", srgb("#5a6a7a", "cloth_plain"))
        z = 0.0052
        for s in (-1, 1):
            p.tube([(s * 0.026, 0.030, z), (s * 0.0235, 0.012, z + 0.003), (s * 0.016, -0.008, z + 0.0065), (s * 0.006, -0.022, z + 0.0055), (0.0, -0.026, z + 0.003)], [0.0024, 0.0017, 0.0016, 0.0019, 0.0024], "plaster", 9, bone)
        p.tube([(0, -0.024, z + 0.003), (0, -0.034, z + 0.0035), (0, -0.038, z + 0.0032)], [0.0026, 0.0034, 0.0008], "plaster", 9, bone)


THINGS = {"ladder": sharpener, "show": snowmen, "couple": note, "icicles": slingshot, "dark": card, "candles": ruler, "kids": plane, "blue": fork, "engineer": key, "party": cards, "grandmother": mitten, "den": yoyo, "dinner": wishbone}


# --- Under them: forty boxes
def boxes(p: Mesh) -> None:
    """A low shelf with a grey box for each year, 1953 to 1992, its number on the back of it. One has been put back a little too far out."""
    rng = np.random.default_rng(40)
    with on(p, "E", EAST, MIDY):
        wide = 1.30
        for z in (0.10, 0.50, 0.875):
            p.bevel_box((-wide / 2 - 0.018, -0.205, z - 0.018), (wide / 2 + 0.018, -0.002, z), 0.003, "oak", FIR)
        for x in (-wide / 2 - 0.018, wide / 2):
            p.bevel_box((x, -0.200, 0.0), (x + 0.018, -0.002, 0.858), 0.003, "oak", dim(FIR, 0.95))
        for k in range(40):
            row, i = divmod(k, 20)
            z = 0.50 if row == 0 else 0.10
            x = -wide / 2 + 0.065 * (i + 0.5)
            out = 0.028 if k == 21 else float(rng.uniform(0, 0.004))
            c = dim(srgb(("#8a8f8c", "#8f8a7c", "#848a90")[k % 3], "paper"), float(rng.uniform(0.92, 1.08)))
            with at(p, (x, -0.175 - out, z)):
                p.box((-0.0305, 0, 0.0005), (0.0305, 0.16, 0.285), "paper", c, skip="bk")
                quad(p, -0.021, 0.180, 0.021, 0.222, "trim", PAGE, -0.0004)
                his(p, str(1953 + k), 0, 0.192, 0.0155, -0.0008, seed=k, middle=True)
                p.poly([(0.006 * math.cos(q), -0.0005, 0.070 + 0.006 * math.sin(q)) for q in np.arange(10) / 10 * 2 * math.pi], "rubber")


# --- The desk
def desk(a: Asset) -> None:
    p = a.near
    x0, y0, x1, y1, h = DESK
    p.bevel_box((x0, y0, h - 0.032), (x1, y1, h), 0.006, "oak", (0.52, 0.52, 0.56, 0.15))
    p.box((x0, y0 + 0.05, h - 0.13), (x1, y0 + 0.068, h - 0.032), "oak", (0.48, 0.48, 0.52, 0.08), skip="lrt")
    for x in (x0 + 0.26, x1 - 0.26):  # two shallow drawers, neither quite shut
        with at(p, (x, y0 + 0.050 - (0.007 if x < -1 else 0.0), h - 0.082)):
            p.bevel_box((-0.20, -0.006, -0.040), (0.20, 0.004, 0.040), 0.003, "oak", (0.52, 0.52, 0.56, 0.1))
            for s in (-0.09, 0.09):
                with at(p, (s, -0.006, 0), pitch=90):
                    p.lathe([(0.0055, 0), (0.005, 0.006), (0.0105, 0.013), (0.0095, 0.019), (0.0004, 0.021)], "walnut", 14, tint=WOOD)
    for x in (x0 + 0.035, x1 - 0.035):
        p.bevel_box((x - 0.024, y0 + 0.055, 0), (x + 0.024, y0 + 0.103, h - 0.032), 0.004, "oak", (0.48, 0.48, 0.52, 0.08))
    a.solid_box(x0, y0 + 0.02, x1, y1, h)


BOOK = (-0.80, 7.520, 0.745)
"""The register's middle on the desk."""
SLOPE = 9.0
PW, PH = 0.300, 0.420
"""One page: large, so that what is written on it can be read by whoever stands before it, on 480 lines of tape."""
LINES, TOP_LINE, STEP_LINE = 14, 0.3270, 0.0225
DAY0, DAY = 0.0670, 0.00910
"""Where on the right page the first line stands, how far apart they are; where the first day's column begins, and how wide one is."""


def curl(u: float) -> float:
    """How high the page lies at u (0 at the spine, 1 at its outer edge)."""
    return 0.017 - 0.0135 * u**0.8 + 0.010 * math.exp(-(((u - 0.16) / 0.13) ** 2)) - 0.012 * math.exp(-((u / 0.05) ** 2))


def on_page(p: Mesh, x: float, z: float, lift: float = 0.0004) -> tuple[float, float, float]:
    """A spot on the right page (from the spine, from its lower edge) in the frame of the register."""
    del p
    return (x, z - PH / 2, curl(x / PW) + lift)


def tick_place(i: int) -> dict:
    """The middle of a line's box for the 24th, in the plan: where the page puts a tick. i: 0 to 12 as ORDER, 13 the line without a number."""
    x, z = DAY0 + 23.5 * DAY + 0.0008, TOP_LINE - i * STEP_LINE + 0.0056
    q = on_page(None, x, z, 0.0007)  # type: ignore[arg-type]
    s, c = math.sin(math.radians(SLOPE)), math.cos(math.radians(SLOPE))
    return {"house": ORDER[i] if i < 13 else "", "at": [round(BOOK[0] + q[0], 4), round(BOOK[1] + q[1] * c - q[2] * s, 4), round(BOOK[2] + 0.030 + q[1] * s + q[2] * c, 4)], "tilt": SLOPE}


def register(p: Mesh) -> None:
    """Green cloth, red corners. On the right page a line for each house, a column for each day of December; up to the 23rd all of them have the same short stroke. On the left November, full of them."""
    rng = np.random.default_rng(24)
    with at(p, (BOOK[0], BOOK[1], BOOK[2])):
        # A sloping stand of fir, as schools had them
        s = math.radians(SLOPE)
        w, d = PW + 0.035, PH / 2 + 0.024
        v = [(x, y, z) for x in (-w, w) for y, z in ((-d, 0.0), (d, 0.0), (d, 0.030 + d * math.sin(s) - 0.003), (-d, 0.030 - d * math.sin(s) - 0.003))]
        p.add(np.array(v), [(0, 3, 2, 1), (4, 5, 6, 7), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)], "oak", FIR)
        p.bevel_box((-w, -d - 0.010, 0.0), (w, -d + 0.002, 0.030 - d * math.sin(s) + 0.010), 0.002, "oak", FIR)
    with at(p, (BOOK[0], BOOK[1], BOOK[2] + 0.030), pitch=SLOPE):
        green, red = srgb("#3a5244", "paper"), srgb("#7a2620", "paper")
        p.bevel_box((-PW - 0.008, -PH / 2 - 0.006, -0.002), (PW + 0.008, PH / 2 + 0.006, 0.0016), 0.0008, "paper", green)
        for sx in (-1, 1):
            for sy in (-1, 1):
                q = [(sx * (PW + 0.0082), sy * (PH / 2 + 0.0062)), (sx * (PW - 0.026), sy * (PH / 2 + 0.0062)), (sx * (PW + 0.0082), sy * (PH / 2 - 0.028))]
                p.poly([(x, y, 0.0018) for x, y in (q if sx * sy < 0 else q[::-1])][::-1 if sx * sy < 0 else 1][::1], "paper", red)
        n = 15
        us = np.linspace(0, 1, n + 1) ** 1.35
        paper: Tint = (0.50, 0.475, 0.385, 0)
        for side in (-1, 1):
            v = np.array([(side * u * PW, y, curl(u)) for y in (-PH / 2, PH / 2) for u in us])
            f = [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
            tint = np.array([(*(np.array(paper[:3]) * (1 - 0.30 * math.exp(-u / 0.035))), 0.0) for _ in (0, 1) for u in us])
            p.add(v, f if side > 0 else [g[::-1] for g in f], "trim", tint, smooth=True)
            v = np.array([(side * u * PW, -PH / 2, z) for z in (0.0016, 1.0) for u in us])
            v[n + 1 :, 2] = [curl(u) for u in us]
            p.add(v, f if side > 0 else [g[::-1] for g in f], "trim", (0.46, 0.43, 0.35, 0))
            p.poly([(side * PW, -PH / 2, 0.0016), (side * PW, PH / 2, 0.0016), (side * PW, PH / 2, curl(1.0)), (side * PW, -PH / 2, curl(1.0))][::side], "trim", (0.46, 0.43, 0.35, 0))
        ruled(p, rng)


def penned(p: Mesh, text: str, x: float, z: float, tall: float, side: int = 1, **how: object) -> None:
    """Her hand on a page, following it where it curls. x: from the spine outward, on the left page (side -1) of the word's outer end."""
    first = len(p.verts)
    with at(p, (side * x, z - PH / 2, 0.0005), pitch=-90):
        hers(p, text, 0, 0, tall, -0.0002, **how)  # type: ignore[arg-type]
    m = p.frames[-1]
    inv = np.linalg.inv(m)
    for i in range(first, len(p.verts)):
        v = p.verts[i] @ inv[:3, :3].T + inv[:3, 3]
        v[:, 2] += [curl(abs(u) / PW) for u in v[:, 0]]
        p.verts[i] = v @ m[:3, :3].T + m[:3, 3]


def bar(p: Mesh, x0: float, z0: float, x1: float, z1: float, tint: Tint, side: int = 1, lift: float = 0.0004) -> None:
    """A ruled line or a stroke on a page, following it where it curls. side: -1 for the left page, x then from the spine outward all the same."""
    # In short bits, which share a sheet of the map of light (caflat.py): a line of its own is thinner than one spot of it and catches a stranger's light
    if x1 - x0 > 0.15:
        for a, b in ((x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)):
            bar(p, a, z0, b, z1, tint, side, lift)
        return
    if z1 - z0 > 0.15:  # parted on the lines of rows, where no tick lies
        cuts = [z0, *(TOP_LINE - k * STEP_LINE - 0.0025 for k in (9, 4)), z1]
        for a, b in pairwise(cuts):
            bar(p, x0, a, x1, b, tint, side, lift)
        return
    m = max(1, round((x1 - x0) / 0.05))
    xs = np.linspace(x0, x1, m + 1)
    v = np.array([(side * x, z - PH / 2, curl(x / PW) + lift) for z in (z0, z1) for x in xs])
    f = [(i, i + 1, m + 2 + i, m + 1 + i) for i in range(m)]
    p.add(v, f if side > 0 else [g[::-1] for g in f], "paper", tint)


def ruled(p: Mesh, rng: np.random.Generator) -> None:
    faint, red = srgb("#9aa4ac", "paper"), srgb("#a8483c", "paper")
    low, high = TOP_LINE - LINES * STEP_LINE + 0.004, TOP_LINE + STEP_LINE - 0.0025
    for side, days in ((1, 24), (-1, 30)):
        w = DAY if side > 0 else (PW - 0.022 - 0.030) / 30
        d0 = DAY0 if side > 0 else 0.026
        for i in range(LINES + 1):
            z = high - i * STEP_LINE
            bar(p, 0.018, z - 0.0003, PW - 0.010, z + 0.0003, faint, side)
        for k in range(days + 1):
            x = d0 + k * w
            bar(p, x - 0.00025, low, x + 0.00025, high + 0.012, red if k % 7 == 0 else faint, side, 0.0005)
        if side > 0:
            bar(p, d0 - 0.0014, low, d0 - 0.0010, high + 0.012, red, 1, 0.0005)
        for i in range(LINES):
            z = TOP_LINE - i * STEP_LINE
            if i == 13:
                continue  # its earlier days are empty: nobody is missing on them
            for k in range(days - (1 if side > 0 else 0)):  # not here: a short stroke, day by day, at the same hour
                x = d0 + (k + 0.5) * w
                e, f_, t = rng.normal(0, 0.0003, 3)
                q = [(x + sx * 0.0029 + e, z + 0.0082 + f_ + (0.0007 + t if sx > 0 else 0) + sz * 0.00075) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                v = [(side * a, b - PH / 2, curl(a / PW) + 0.0006) for a, b in q]
                p.poly(v if side > 0 else v[::-1], "paper", dim(INK, float(rng.uniform(0.7, 1.1))))
    # What she wrote: the month over each page, a number for each house, the days
    for i, name in enumerate(ORDER):
        penned(p, NUMBERS[name], 0.0215, TOP_LINE - i * STEP_LINE + 0.0022, 0.0150, seed=i + 60, pen=0.11, tint=dim(INK, 0.7))
    for k in range(24):
        penned(p, str(k + 1), DAY0 + (k + 0.5) * DAY, high + 0.0018, 0.0060, seed=k, pen=0.15, middle=True)
    penned(p, "December", 0.020, high + 0.022, 0.0210, seed=5, pen=0.085)
    penned(p, "November", PW - 0.026, high + 0.022, 0.0210, -1, seed=6, pen=0.085)
    x = DAY0 + 23.5 * DAY  # a red ring round today's date
    q = np.linspace(0, 2 * math.pi, 21)
    p.tube(np.c_[x + 0.0062 * np.cos(q), high + 0.0048 - PH / 2 + 0.0058 * np.sin(q), np.full(21, curl(x / PW) + 0.0005)], 0.0004, "paper", 4, srgb("#a02a24", "paper"), caps=False)


def on_the_desk(a: Asset) -> None:
    p, h = a.near, DESK[4]
    lamp(a)
    # Ink, open; the pen, laid down this minute; the blotter
    with at(p, (-0.375, 7.40, h)):
        with at(p, (0.01, 0.06, 0)):
            p.clear([(0.024, 0.0), (0.026, 0.002), (0.026, 0.026), (0.022, 0.031), (0.012, 0.033), (0.012, 0.041)], 22)
            p.lathe([(0.0004, 0.002), (0.0235, 0.002), (0.0238, 0.018), (0.0004, 0.018)], "glaze", 20, tint=srgb("#141a30", "glaze"))
            with at(p, (0.052, -0.012, 0)):
                p.lathe([(0.0145, 0), (0.0150, 0.002), (0.0150, 0.010), (0.0135, 0.012), (0.0004, 0.012)], "plastic", 18, tint=srgb("#1a1a1c", "plastic"))
        with at(p, (-0.03, -0.035, 0.0055), 24):
            pen(p)
        with at(p, (0.18, -0.02, 0.0), -12):  # rocking blotter
            r = 0.085
            t = np.linspace(-0.62, 0.62, 13)
            v = np.array([(r * math.sin(q), y, r - r * math.cos(q)) for y in (-0.028, 0.028) for q in t])
            p.add(v, [(i, 13 + i, 14 + i, i + 1) for i in range(12)], "trim", srgb("#c8c0ac", "trim"), smooth=True)
            for y, turn in ((-0.028, 1), (0.028, -1)):
                o = [(r * math.sin(q), y, r - r * math.cos(q)) for q in t]
                p.poly(o[::turn], "walnut", WOOD)
            p.bevel_box((-r * math.sin(0.62) - 0.003, -0.031, r - r * math.cos(0.62)), (r * math.sin(0.62) + 0.003, 0.031, r - r * math.cos(0.62) + 0.007), 0.002, "walnut", WOOD)
            p.lathe(lean(rounded([(0.010, 0.022), (0.006, 0.030), (0.013, 0.042), (0.014, 0.052), (0.007, 0.060), (0.0004, 0.061)], 2)), "walnut", 16, tint=WOOD)
    # The fourteenth thing: the candle that stands in no window. It is not plugged in.
    with at(p, (-0.115, Y1 - 0.15, h)):
        from casmall import IVORY

        p.lathe([(0.0, 0.0), (0.037, 0.0), (0.0375, 0.004), (0.036, 0.008), (0.026, 0.0115), (0.0165, 0.018), (0.0125, 0.028), (0.0112, 0.036), (0.0112, 0.128), (0.0128, 0.133), (0.0132, 0.140), (0.0135, 0.152), (0.0125, 0.158), (0.0105, 0.160), (0.0105, 0.172), (0.0004, 0.1725)], "plastic", 20, tint=IVORY)
        p.lathe(lean(rounded([(0.006, 0.172), (0.0098, 0.180), (0.0118, 0.190), (0.0098, 0.200), (0.0048, 0.208), (0.0004, 0.2125)], 3), 0.0003), "glaze", 16, tint=srgb("#c8bea8", "glaze"))
        q = np.linspace(0, 1, 40)
        r = 0.024 + 0.004 * np.sin(q * 21)
        cable(p, [(0.036, 0.0, 0.004), *((-0.075 + r_ * math.cos(t), -0.045 + r_ * 0.8 * math.sin(t), 0.003 + 0.004 * (k // 9)) for k, (r_, t) in enumerate(zip(r[::2], q[::2] * 2 * math.pi * 3.2, strict=True)))], 0.0021, srgb("#d8cfb8", "plastic"), 5, 2)
        with at(p, (0.0, -0.041, 0.030), pitch=8):  # tied to it a luggage label with the number
            p.box((-0.020, -0.0008, -0.013), (0.020, 0, 0.013), "trim", srgb("#c9ac74", "trim"))
            hers(p, NUMBERS["dark"], 0, -0.0055, 0.0125, -0.0011, middle=True)
        p.tube([(0.0, -0.013, 0.050), (0.0, -0.030, 0.047), (0.0, -0.040, 0.042)], 0.0005, "cloth_plain", 4, srgb("#c8bca0", "cloth_plain"), caps=False)
    # Letters of absence, forty years of them, tied together; pencils in a tray; her cup
    with at(p, (-1.43, 7.62, h), 12):
        sheaf(p, 14, np.random.default_rng(2), 0.15, 0.105, 0.052, (CREAM_, PAGE), "#7a2a24")
    for k, c in enumerate(("#a02a24", "#b8862a", "#b8862a")):
        with at(p, (-1.36 + 0.014 * k, 7.40, h)):
            pencil(p, 0, 0, 82 + 3 * k, c, 0.15 - 0.03 * k)


def pen(p: Mesh) -> None:
    """A fountain pen, uncapped, a drop on its nib."""
    black = srgb("#16171c", "car")
    with aimed(p, (0, 0, 0), (1, 0, 0)):
        p.lathe([(0.0004, 0.0), (0.0040, 0.002), (0.0054, 0.010), (0.0058, 0.045), (0.0056, 0.078), (0.0044, 0.088), (0.0040, 0.096), (0.0044, 0.099), (0.0030, 0.101)], "car", 18, tint=black)
        p.lathe([(0.0060, 0.074), (0.0060, 0.078)], "chrome", 18, tint=BRASS_C)
    v = np.array([(0.100, -0.0028, 0.0002), (0.100, 0.0028, 0.0002), (0.110, 0.0030, 0.0), (0.122, 0.0002, -0.0016), (0.122, -0.0002, -0.0016), (0.110, -0.0030, 0.0), (0.108, 0.0, 0.0022)])
    p.add(v, [(0, 5, 6), (5, 4, 3, 6), (3, 2, 6), (2, 1, 6), (1, 0, 6)], "chrome", BRASS_C)
    p.lathe([(0.0003, -0.0011), (0.0011, 0.0), (0.0003, 0.0011)], "glaze", 8, (0.1225, 0, -0.0020), srgb("#10142a", "glaze"))


def lamp(a: Asset) -> None:
    """Brass, on a jointed stem, a green glass shade; it is always on when the others are."""
    p, h = a.near, DESK[4]
    x, y = -1.27, 7.66
    with at(p, (x, y, h)):
        p.lathe(lean(rounded([(0.078, 0.0), (0.080, 0.006), (0.074, 0.013), (0.040, 0.022), (0.016, 0.030), (0.010, 0.045), (0.0085, 0.06)], 3), 0.0003), "chrome", 30, tint=BRASS_C)
        p.tube([(0, 0, 0.05), (0, 0, 0.30), (0.02, -0.006, 0.36), (0.09, -0.028, 0.395), (0.16, -0.050, 0.395)], [0.0068, 0.0062, 0.0062, 0.0062, 0.0062], "chrome", 14, BRASS_C)
        with at(p, (0.165, -0.052, 0.388), yaw=-17, roll=9):
            prof = [(0.022, 0.0), (0.026, -0.006), (0.052, -0.020), (0.084, -0.044), (0.104, -0.074), (0.108, -0.084)]
            n = 32
            t = np.arange(n + 1) / n * 2 * math.pi
            v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, z)] for r, z in prof])
            f = [(i * (n + 1) + k, i * (n + 1) + k + 1, (i + 1) * (n + 1) + k + 1, (i + 1) * (n + 1) + k) for i in range(len(prof) - 1) for k in range(n)]
            green = np.vstack([np.tile(glow("#3f8a26", much), (n + 1, 1)) for much in (1,) * len(prof)]) * np.repeat([(k, k, k, 0.42) for k in (0.02, 0.03, 0.07, 0.20, 0.55, 1.0)], n + 1, axis=0)
            p.add(v, [g[::-1] for g in f], "lit", green, smooth=True)
            white = np.vstack([np.tile(glow("#ffd9a0", much), (n + 1, 1)) for much in (1.2, 1.3, 1.1, 0.8, 0.6, 0.45)])
            p.add(v * (0.975, 0.975, 1) - (0, 0, 0.0012), f, "lit", white, smooth=True)
            p.lathe([(0.017, -0.034), (0.017, 0.004), (0.022, 0.006), (0.020, 0.014), (0.0004, 0.018)], "chrome", 18, tint=BRASS_C)
            light_bulb(p, (0, 0, -0.048), 4.0, 0.026, True, 16)
            p.tube([(0.107 * math.cos(q), 0.107 * math.sin(q), -0.0842) for q in t], 0.0018, "chrome", 6, BRASS_C, caps=False)
            a.lamp("table", (0, 0, -0.050), 0.055, room="secret", size=0.03)
        for k in range(1):
            p.tube([(0.0, -0.010, 0.030), (0.0, -0.016, 0.031)], 0.005, "plastic", 10, srgb("#1a1a1a", "plastic"))
    outlet(p, "W", LEFT, 7.04, 0.30)
    with on(p, "W", LEFT, 7.04, 0.30):
        p.bevel_box((-0.0125, -0.030, -0.034), (0.0125, -0.006, -0.010), 0.004, "plastic", srgb("#5a4632", "plastic"))
    cable(p, [(x - 0.05, y + 0.06, h + 0.006), (x - 0.16, y + 0.10, h + 0.004), (LEFT + 0.05, y + 0.02, h + 0.003), (LEFT + 0.020, 7.40, h + 0.002), (LEFT + 0.022, 7.258, h - 0.01), (LEFT + 0.020, 7.23, 0.5), (LEFT + 0.024, 7.10, 0.30), (LEFT + 0.028, 7.04, 0.272)], 0.0026, srgb("#5a4632", "plastic"), 6, 3)


def seat(a: Asset) -> None:
    """One chair, pushed back as one does who is only going to look whether that was the door."""
    p = a.near
    with at(p, (-1.17, 6.86, 0), 148):
        chair(p, "windsor", "walnut", (0.52, 0.45, 0.42, 0.12))
        with at(p, (0, 0.0, 0.452)):
            from small import pad

            pad(p, (-0.185, -0.18, 0.0), (0.185, 0.17, 0.035), 0.016, "wool", srgb("#5a4632", "wool"), 0.008, (4, 4, 1), seed=3)
    a.solid_poly([(-1.36, 6.66), (-0.99, 6.66), (-0.99, 7.05), (-1.36, 7.05)], 0.9)


__all__ = ["BOOK", "BRASS", "CLOTH", "HOLES", "ORDER", "SECRET", "lines", "secret", "tick_place"]
