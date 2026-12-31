"""The seats for the picture: fourteen, each from another house and brought along by whoever sits on it. On z 0, front toward -y. A seat says who it belongs to before one has looked at its crown."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from cothings import folding_chair
from forms import bend, loops, oblong, raise_, soft
from kit import Mesh, Tint, srgb
from palawn import lawn_chair
from pathings import RIBBONS
from small import garment, pad, smoothed, write
from things import at, ball, beanbag, chair, dim, disc, grained, puff

CHROME = srgb("#b6b8bb", "chrome")


@contextmanager
def rounder(p: Mesh, least: int = 9) -> Iterator[None]:
    """tools/rooms draws its chairs for people behind a window: here no bar has fewer than so many sides."""
    plain = Mesh.tube

    def tube(self: Mesh, points: object, radius: object, mat: str, sides: int = 8, tint: Tint = (0.5, 0.5, 0.5, 0.0), caps: bool = True) -> None:
        plain(self, points, radius, mat, max(sides, least), tint, caps)  # type: ignore[arg-type]

    Mesh.tube = tube  # type: ignore[method-assign]
    try:
        yield
    finally:
        Mesh.tube = plain  # type: ignore[method-assign]


def plain_chair(p: Mesh, tint: Tint, mat: str = "oak", seat: float = 0.45) -> None:
    """Four legs, a board, two posts that lean back, two slats: the chair a child draws."""
    first = len(p.faces)
    o = np.array([(-0.205, -0.20), (0.205, -0.20), (0.185, 0.185), (-0.185, 0.185)])
    rim = smoothed(o, 2, 0.07)
    ring = lambda k, z: np.c_[rim * k, np.full(len(rim), z)]
    loops(p, [ring(0.975, seat - 0.024), ring(1.0, seat - 0.017), ring(1.0, seat - 0.006), ring(0.985, seat), ring(0.72, seat - 0.0045), ring(0.3, seat - 0.006)], mat, tint, cap=True)
    p.poly(ring(0.975, seat - 0.024)[::-1], mat, dim(tint, 0.7))
    for s in (-1, 1):
        q = np.array([(s * 0.168, -0.165, seat - 0.022), (s * 0.176, -0.176, 0.24), (s * 0.186, -0.188, 0.0)])
        p.tube(q, [0.0165, 0.0175, 0.0125], mat, 12, tint)
        q = bend([(s * 0.176, 0.215, 0.0), (s * 0.166, 0.178, 0.24), (s * 0.160, 0.168, seat), (s * 0.166, 0.196, 0.70), (s * 0.172, 0.236, 0.905)], 3)
        p.tube(q, np.interp(np.linspace(0, 1, len(q)), (0, 0.3, 0.55, 1), (0.0125, 0.0175, 0.0165, 0.0115)), mat, 12, tint)
        p.tube([(s * 0.180, -0.180, 0.15), (s * 0.172, 0.190, 0.17)], 0.0092, mat, 10, tint, caps=False)
    p.tube([(-0.176, 0.0, 0.16), (0.176, 0.0, 0.16)], 0.0092, mat, 10, tint, caps=False)
    for z0, z1 in ((0.635, 0.70), (0.785, 0.88)):  # bent to a back, their edges round
        u = np.linspace(-1, 1, 9)
        y = lambda z: float(np.interp(z, (seat, 0.70, 0.905), (0.168, 0.196, 0.236)))
        rows = []
        for z, off in ((z0, -0.002), (z0 + 0.004, -0.0065), (z1 - 0.004, -0.0065), (z1, -0.002), (z1, 0.002), (z1 - 0.004, 0.0065), (z0 + 0.004, 0.0065), (z0, 0.002)):
            rows.append(np.c_[u * 0.164, y(z) + 0.022 * (1 - u**2) + off, z + 0.008 * (1 - u**2) * (1 if z > (z0 + z1) / 2 else 0.4)])
        n = len(u)
        p.add(np.vstack([*rows, rows[0]]), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(8) for i in range(n - 1)], mat, dim(tint, 1.04), smooth=True)
    grained(p, first)


# --- The back row
def reading_chair(p: Mesh) -> None:
    """The teachers': slats up the back, dark, worn pale where forty years of elbows went; a cardigan over its shoulders."""
    with rounder(p):
        chair(p, "ladder", "walnut", (0.62, 0.55, 0.50, 0.08), seat=srgb("#5c2a30", "cloth_plain"))
    with rounder(p, 12), at(p, (0, 0.262, 1.125)):
        garment(p, 0.44, 0.52, srgb("#7a4a4e", "wool"), np.random.default_rng(3), "wool", 0.42, 0.05, hanger=False)


def dining_chair(p: Mesh) -> None:
    """One of the eleven at the grandparents' table, its seat striped gold and cream."""
    with rounder(p):
        chair(p, "queen", "walnut", (0.95, 0.72, 0.60, 0.02), seat=srgb("#b8923e", "cloth_plain"))
    for i in range(5):
        x = -0.16 + 0.08 * i
        p.grid(lambda u, v, x=x: np.c_[x - 0.011 + 0.022 * u, -0.205 + 0.385 * v, 0.4872 + 0.0165 * np.cos((x - 0.011 + 0.022 * u) / 0.225 * math.pi / 2) ** 0.6 * np.sin(np.clip((v * 0.385 + 0.015) / 0.42, 0, 1) * math.pi) ** 0.6], 1, 6, "cloth_plain", srgb("#dccfa8", "cloth_plain"))


def kitchen_chair(p: Mesh) -> None:
    """The grandmother's, with bowed back, and on it a round she crocheted, lilac and cream."""
    with rounder(p):
        chair(p, "windsor", "oak", (0.44, 0.36, 0.30, 0.05))
    n = 36
    t = np.arange(n) / n * 2 * math.pi
    lilac, cream = srgb("#a48ac4", "wool"), srgb("#dcd2bc", "wool")
    radii = (0.176, 0.170, 0.142, 0.112, 0.082, 0.050, 0.020)
    dye = (lilac, lilac, cream, lilac, cream, lilac, cream)
    rows = [np.c_[r * (1 + (0.035 * np.abs(np.sin(9 * t)) if j < 2 else 0)) * np.cos(t), r * (1 + (0.035 * np.abs(np.sin(9 * t)) if j < 2 else 0)) * np.sin(t), np.full(n, 0.4405 + (0.0 if j == 0 else 0.0085 + 0.0015 * (j % 2)))] for j, r in enumerate(radii)]
    for j, ((a, b), d) in enumerate(zip(pairwise(rows), dye, strict=False)):
        p.add(np.vstack([a, b]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "wool", d if j else dim(d, 0.8), smooth=True)
    p.poly(rows[-1], "wool", cream)


def painters_chair(p: Mesh) -> None:
    """From the sign painter's shop: every colour he ever cleaned off a brush, and on the back a flower as he painted them for her, white, five strokes."""
    plain_chair(p, (0.40, 0.41, 0.42, 0.1))
    own = np.random.default_rng(1962)
    for _ in range(46):
        x, y = own.uniform(-0.18, 0.18), own.uniform(-0.18, 0.17)
        r = float(own.choice([0.0025, 0.004, 0.0065, 0.011], p=[0.4, 0.3, 0.2, 0.1]))
        disc(p, (x, y, 0.4505), r, "enamel", srgb(str(own.choice(["#b83020", "#e0b030", "#2a5a9a", "#e6e2d6", "#1f6a3a", "#181818"])), "enamel"), 9)
    y = 0.236 + 0.022 - 0.0078
    with at(p, (0, y, 0.838), pitch=-9):
        for k in range(5):
            a = k * 2 * math.pi / 5 + 0.3
            c = np.array((0.0165 * math.cos(a), 0.0165 * math.sin(a)))
            t = np.arange(12) / 12 * 2 * math.pi
            q = c + np.outer(0.0125 * np.cos(t), (math.cos(a), math.sin(a))) + np.outer(0.0075 * np.sin(t) * (1 + 0.3 * np.cos(t)), (-math.sin(a), math.cos(a)))
            p.poly([(u, -0.0004 * (k + 1), v) for u, v in q], "enamel", srgb("#e8e4d8", "enamel"))
        p.poly([(0.0062 * math.cos(q), -0.003, 0.0062 * math.sin(q)) for q in np.arange(12) / 12 * 2 * math.pi], "enamel", srgb("#d8a42c", "enamel"))


# --- The middle row
def couples_chair(p: Mesh) -> None:
    folding_chair(p, srgb("#8a7a58", "enamel"))
    with at(p, (0, -0.01, 0.443)):
        pad(p, (-0.18, -0.175, 0), (0.18, 0.165, 0.042), 0.02, "cloth_plain", srgb("#e0c04a", "cloth_plain"), 0.012, 4, tuck=0.0015)


def shop_stool(p: Mesh) -> None:
    """The engineer's: a turning stool from the works, its back on a spring of steel; what it is he has written on it."""
    grey = srgb("#5c6a62", "enamel")
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        c, s = math.cos(a), math.sin(a)
        p.tube(bend([(0.245 * c, 0.245 * s, 0.0), (0.225 * c, 0.225 * s, 0.05), (0.10 * c, 0.10 * s, 0.33), (0.035 * c, 0.035 * s, 0.39)], 3), 0.0125, "metal", 12, grey)
        p.lathe([(0.017, 0), (0.0175, 0.006), (0.014, 0.022)], "rubber", 14, (0.246 * c, 0.246 * s, 0))
    t = np.linspace(0, 2 * math.pi, 37)
    p.tube(np.c_[0.178 * np.cos(t), 0.178 * np.sin(t), np.full(37, 0.165)], 0.0075, "metal", 10, grey, caps=False)
    p.lathe([(0.030, 0.36), (0.031, 0.40), (0.0145, 0.405), (0.0145, 0.44), (0.06, 0.444), (0.062, 0.45)], "metal", 20, tint=srgb("#77787a", "metal"))
    p.lathe([(0.150, 0.449), (0.172, 0.451), (0.178, 0.460), (0.178, 0.468), (0.170, 0.4785), (0.150, 0.481), (0.09, 0.4755), (0.0005, 0.473)], "oak", 40, tint=(0.46, 0.42, 0.38, 0.1))
    p.tube(bend([(0, 0.10, 0.446), (0, 0.185, 0.452), (0, 0.232, 0.50), (0, 0.232, 0.64), (0, 0.205, 0.735)], 4), 0.011, "metal", 12, grey)
    u = np.linspace(-1, 1, 15)
    rows = [np.c_[0.158 * u, 0.200 + off - 0.045 * u**2, 0.735 + z * (1 - 0.18 * u**4)] for z, off in ((-0.050, 0), (-0.045, -0.007), (0.045, -0.007), (0.050, 0), (0.045, 0.007), (-0.045, 0.007), (-0.050, 0))]
    n = len(u)
    p.add(np.vstack(rows), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(6) for i in range(n - 1)], "oak", (0.46, 0.42, 0.38, 0.08), smooth=True)
    with at(p, (0, 0.1915, 0.735)):  # raised letters on a strip of tape: STOOL
        p.box((-0.042, -0.0012, -0.0062), (0.042, 0.0006, 0.0062), "plastic", srgb("#1c1c1e", "plastic"), skip="k")
        write(p, "STOOL 4", 0, -0.0032, 0.0066, srgb("#e4e0d4", "paper"), -0.0014, 0.14, 0.0, middle=True)


def cantilever(p: Mesh) -> None:
    """New money: one bent chrome tube and two pads of white leather. Nobody has ever spilt anything on it."""
    r = 0.0125
    way = [(0.215, 0.20, 0.88), (0.215, 0.175, 0.62), (0.215, 0.165, 0.47), (0.215, 0.12, 0.437), (0.215, -0.19, 0.44), (0.215, -0.235, 0.415), (0.215, -0.245, 0.36), (0.215, -0.235, 0.06), (0.215, -0.215, 0.0135), (0.215, 0.20, 0.0135), (0.20, 0.232, 0.0135), (0, 0.235, 0.0135)]
    q = bend(way, 3)
    p.tube(np.vstack([q, (q * (-1, 1, 1))[::-1][1:]]), r, "chrome", 12, CHROME)
    white = srgb("#e8e6e0", "plastic")
    pad(p, (-0.205, -0.215, 0.445), (0.205, 0.15, 0.492), 0.02, "plastic", white, 0.006, 3)
    with at(p, (0, 0.166, 0.62), pitch=-5.5):
        pad(p, (-0.205, -0.024, -0.05), (0.205, 0.012, 0.27), 0.016, "plastic", white, 0.005, 3)
    for x in (-0.07, 0.07):  # piping
        p.tube([(x, -0.212, 0.4925), (x, -0.03, 0.4985), (x, 0.146, 0.4925)], 0.0022, "plastic", 6, dim(white, 0.85))


def dinette(p: Mesh) -> None:
    """Their own, from the kitchen: chrome legs, red vinyl with a white stripe, a split in it mended with tape."""
    red, white = srgb("#a81e26", "plastic"), srgb("#e2ddd0", "plastic")
    for s in (-1, 1):
        p.tube(bend([(s * 0.215, -0.215, 0.0), (s * 0.20, -0.195, 0.22), (s * 0.185, -0.175, 0.425)], 3), 0.0115, "chrome", 14, CHROME)
        p.tube(bend([(s * 0.215, 0.235, 0.0), (s * 0.195, 0.19, 0.24), (s * 0.185, 0.165, 0.45), (s * 0.185, 0.195, 0.66), (s * 0.170, 0.245, 0.87)], 3), 0.0115, "chrome", 14, CHROME)
        for y in (-0.215, 0.235):
            p.lathe([(0.0145, 0), (0.015, 0.005), (0.0125, 0.022)], "rubber", 12, (s * 0.215, y, 0))
    ring = lambda g, z: raise_(oblong(-0.205 + g, -0.205 + g, 0.205 - g, 0.19 - g, 0.06, 6), z)
    loops(p, [ring(0.004, 0.424), ring(0.0, 0.428), ring(0.0, 0.446), ring(0.004, 0.45)], "chrome", CHROME)
    loops(p, [ring(0.006, 0.449), ring(-0.004, 0.462), ring(-0.004, 0.480), ring(0.012, 0.494), ring(0.05, 0.500), ring(0.12, 0.4975), ring(0.17, 0.496)], "plastic", red, cap=True)
    p.poly(ring(0.004, 0.424)[::-1], "plastic", dim(red, 0.4))
    with at(p, (0, 0.196, 0.655), pitch=-13):
        pad(p, (-0.185, -0.028, -0.02), (0.185, 0.014, 0.235), 0.02, "plastic", red, 0.010, 4)
        soft(p, (-0.045, -0.0395, 0.0), (0.045, -0.02, 0.215), 0.003, "plastic", white, "k")
    with at(p, (0.09, -0.03, 0.5012), 32):
        p.box((-0.055, -0.014, 0), (0.055, 0.014, 0.0009), "plastic", dim(red, 0.82), skip="b")


# --- In front
def child_chair(p: Mesh) -> None:
    """Of beech, 28 cm high, painted by whoever sits on it: every bar another colour, none quite to its end."""
    with at(p, scale=0.62):
        first = len(p.faces)
        plain_chair(p, srgb("#c8322e", "enamel"), "enamel")
        dyes = [srgb(c, "enamel") for c in ("#e0b030", "#2f6ab0", "#3a8a4a", "#c8322e", "#e07a2a", "#e6e2d6")]
        n = len(p.faces) - first
        for i in range(first, len(p.faces)):
            p.tints[i] = np.tile(dyes[(i - first) * 11 // n % 6], (len(p.tints[i]), 1))


def daddys_beanbag(p: Mesh) -> None:
    beanbag(p, srgb("#8cb832", "cloth_plain"), 4, 0.36)


def piano_stool(p: Mesh) -> None:
    """The quiet man's: iron claws round balls of glass, a screw one turns it up by, a round of blue velvet worn in the middle."""
    iron = srgb("#3c3a38", "metal")
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        c, s = math.cos(a), math.sin(a)
        p.tube(bend([(0.195 * c, 0.195 * s, 0.042), (0.180 * c, 0.180 * s, 0.075), (0.085 * c, 0.085 * s, 0.12), (0.045 * c, 0.045 * s, 0.22), (0.022 * c, 0.022 * s, 0.27)], 3), np.interp(np.linspace(0, 1, 13), (0, 0.2, 1), (0.010, 0.0125, 0.0155)), "metal", 10, iron)
        ball(p, (0.198 * c, 0.198 * s, 0.021), 0.021, "glaze", srgb("#8a9a94", "glaze"), 12, 6)
        for e in (-0.5, 0.0, 0.5):  # claws
            q = np.array((0.198 * c, 0.198 * s, 0.021))
            d = np.array((math.cos(a + e), math.sin(a + e), 0)) * 0.021
            p.tube([q + (0, 0, 0.0225) - d * 0.3, q + d * 0.8 + (0, 0, 0.0145), q + d * 1.05 + (0, 0, 0.0)], [0.006, 0.005, 0.0025], "metal", 6, iron)
    p.lathe([(0.020, 0.10), (0.032, 0.13), (0.026, 0.16), (0.034, 0.25), (0.027, 0.285), (0.030, 0.30), (0.0145, 0.305), (0.0145, 0.42)], "metal", 24, tint=iron)
    q = np.linspace(0, 1, 40)
    p.tube(np.c_[0.0150 * np.cos(q * 30), 0.0150 * np.sin(q * 30), 0.306 + 0.112 * q], 0.0018, "metal", 3, dim(iron, 1.3), caps=False)
    p.lathe([(0.06, 0.418), (0.150, 0.421), (0.168, 0.428), (0.172, 0.438), (0.168, 0.447), (0.160, 0.449)], "walnut", 40, tint=(0.62, 0.55, 0.50, 0.05))
    v = [(0.160, 0.447), (0.161, 0.462), (0.150, 0.478), (0.115, 0.4865), (0.06, 0.4835), (0.0005, 0.4815)]
    blue = srgb("#2c4a8c", "cloth_plain")
    p.lathe(v, "cloth_plain", 40, tint=blue)
    for k in range(28):  # tacks
        a = k / 28 * 2 * math.pi
        ball(p, (0.1605 * math.cos(a), 0.1605 * math.sin(a), 0.4525), 0.0034, "chrome", srgb("#a88a4a", "chrome"), 5, 2)


def step_stool(p: Mesh) -> None:
    """What he stands on when he hangs the lights: two steps knocked together out of a plank, paint drips on it, a hand hole."""
    wood: Tint = (0.50, 0.50, 0.50, 0.1)
    first = len(p.faces)
    for x in (-0.19, 0.172):  # the sides are cut in steps
        o = [(-0.20, 0.0), (-0.20, 0.205), (0.0, 0.205), (0.0, 0.405), (0.19, 0.405), (0.19, 0.0), (0.11, 0.0), (0.06, 0.06), (-0.07, 0.06), (-0.12, 0.0)]
        lo, hi = np.array([(x, a, b) for a, b in o]), np.array([(x + 0.018, a, b) for a, b in o])
        n = len(o)
        p.add(np.vstack([lo, hi]), [range(n), range(2 * n - 1, n - 1, -1), *((i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n))], "oak", dim(wood, 0.94))
    soft(p, (-0.205, -0.215, 0.205), (0.205, 0.005, 0.226), 0.004, "oak", wood)
    soft(p, (-0.205, -0.015, 0.405), (0.205, 0.20, 0.426), 0.004, "oak", wood)
    p.box((-0.172, 0.172, 0.10), (0.172, 0.19, 0.405), "oak", dim(wood, 0.9), skip="lr")
    grained(p, first)
    o = oblong(-0.05, 0.075, 0.05, 0.103, 0.0139, 6)
    p.poly(raise_(o, 0.4264), "rubber", (0.12, 0.10, 0.09, 0))
    own = np.random.default_rng(8)
    for _ in range(16):
        top = own.random() < 0.5
        disc(p, (float(own.uniform(-0.19, 0.19)), float(own.uniform(-0.19, -0.02) if not top else own.uniform(0.0, 0.18)), 0.2264 if not top else 0.4266), float(own.uniform(0.002, 0.006)), "enamel", srgb(str(own.choice(["#e6e2d6", "#5f7c6a", "#e6e2d6", "#a83028"])), "enamel"), 8)


SEATS: dict[str, tuple[object, float, float, float, float]] = {
    # whose; what draws it; where (x, y in the plan), how far it is turned from facing the camera, how high its seat is. "" is yours.
    "candles": (reading_chair, 4.80, 4.80, 4, 0.505), "dinner": (dining_chair, 4.78, 5.34, -3, 0.502), "grandmother": (kitchen_chair, 4.80, 5.86, 5, 0.450), "dark": (painters_chair, 4.76, 6.37, -7, 0.4515),
    "couple": (couples_chair, 4.10, 4.79, 6, 0.494), "show": (lawn_chair, 4.10, 5.32, -4, 0.418), "engineer": (shop_stool, 4.08, 5.83, 9, 0.482), "icicles": (cantilever, 4.12, 6.27, 0, 0.500), "party": (dinette, 4.08, 6.71, -10, 0.5015),
    "kids": (child_chair, 3.44, 4.76, 10, 0.2795), "den": (daddys_beanbag, 3.40, 5.24, 0, 0.215), "blue": (piano_stool, 3.42, 5.76, 0, 0.4835), "ladder": (step_stool, 3.42, 6.20, 3, 0.427),
    "": (lambda p: plain_chair(p, (0.60, 0.60, 0.58, 0.04)), 3.18, 6.66, 26, 0.4465),
}
assert set(SEATS) == set(RIBBONS), set(SEATS) ^ set(RIBBONS)
_ = puff
