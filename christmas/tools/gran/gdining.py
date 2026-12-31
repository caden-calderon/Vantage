"""The grandmother's dining room: laid for eight with everything that is good, and one place used. What it shares with the living room (china, crochet, photographs) comes from gliving.py."""

from __future__ import annotations

import math

import numpy as np
from gliving import (
    COTTON,
    CREAM,
    GOLD,
    WOOD,
    hung,
    laid,
    loft,
    pad,
    panel_of,
    plates,
    pole,
    soft_rect,
    stick,
    taper,
    teacup,
    tone,
    trimmed,
    woven,
)
from gplan import X1, Y1
from gwalls import BRASS_C
from kit import PLAIN, Asset, Mesh, Tint, srgb
from small import ink, write
from things import at, ball, candle, dim, disc, quad, rounded
from walls import on

MID, TOP = (3.35, 5.80), 0.74
RUBY, SILVER = srgb("#7e1622", "glaze"), srgb("#8e8a80", "chrome")
IVORY = srgb("#ddd2b8", "plastic")
SEAT: Tint = (0.33, 0.18, 0.19, 0)
"""Damask on the chairs, dusty red."""


def dining(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with at(p, (*MID, 0)):
        table(p)
        a.solid_box(-0.50, -0.68, 0.50, 0.68, 0.8)
        places(p)
        middle(a)
    seats(a)
    sideboard(a)
    cupboard(p)
    curtains(p)
    woven(p, first, len(p.faces))
    walls(p)
    trimmed(p, first, (1.90, 4.55, X1, Y1))


# --- The table
def table(p: Mesh) -> None:
    """Walnut on two feet; over it the good linen, with the creases it has lain in since last year, and along the middle the runner she crocheted for her own wedding."""
    p.bevel_box((-0.475, -0.65, TOP - 0.03), (0.475, 0.65, TOP), 0.012, "walnut", WOOD)
    p.box((-0.4, -0.56, TOP - 0.1), (0.4, 0.56, TOP - 0.03), "walnut", dim(WOOD, 0.8), skip="bt")
    for y in (-0.36, 0.36):
        p.lathe(rounded([(0.03, 0.2), (0.055, 0.27), (0.05, 0.36), (0.03, 0.42), (0.04, 0.58), (0.07, TOP - 0.09)], 1), "walnut", 12, (0, y, 0), WOOD)
        for yaw in (35, 145, 215, 325):
            with at(p, (0, y, 0), yaw):
                p.tube([(0.02, 0, 0.25), (0.13, 0, 0.19), (0.24, 0, 0.055), (0.3, 0, 0.012)], [0.028, 0.024, 0.016, 0.018], "walnut", 7, WOOD)
    k = len(p.faces)  # what the cloth falls on is deeper than the board, or its hem would pull it through; then that goes again
    p.bevel_box((-0.479, -0.654, TOP - 0.4), (0.479, 0.654, TOP), 0.008, "walnut")
    hang = np.array([0.215, 0.165, 0.115, 0.065, 0.03, 0.01])
    lines = [np.r_[-e - hang, np.linspace(-e, e, m + 1), e + hang[::-1]] for e, m in ((0.468, 8), (0.643, 12))]  # wide cells where it lies, narrow ones where it falls into folds, and a line just within the edge
    span = [np.linspace(0, 1, len(q)) for q in lines]
    linen = srgb("#e6decb", "cloth_plain")

    def iron(x: np.ndarray, y: np.ndarray) -> np.ndarray:  # folded in three one way and in four the other: a line of light on one side of each crease, of shade on the other
        q = 1 - 0.05 * np.exp(-(((np.abs(x) - 0.156) / 0.02) ** 2)) - 0.05 * np.exp(-(((np.abs(y) - 0.322) / 0.03) ** 2)) - 0.04 * np.exp(-((y / 0.03) ** 2))
        return q * np.where((np.abs(x) > 0.476) | (np.abs(y) > 0.651), 0.94, 1.0)
    laid(p, range(k, len(p.faces)), lambda u, v: np.c_[np.interp(u, span[0], lines[0]), np.interp(v, span[1], lines[1]), np.full(len(u), TOP + 0.0045)], len(lines[0]) - 1, len(lines[1]) - 1, "cloth_plain", linen, held=lambda x, y: (np.abs(x) < 0.47) & (np.abs(y) < 0.645), finer=1.0,
         thick=0.004, seconds=1.8, rub=0.9, stiff=0.10, slack=1.0)
    tone(p, k, lambda v: iron(v[:, 0], v[:, 1]))
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        del part[k : k + 26]
    n = 13  # the runner: it hangs over at both ends
    q = np.linspace(-1, 1, n)
    y = np.sign(q) * np.minimum(np.abs(q) * 0.84, 0.655 + 0.018 * (np.abs(q) * 0.84 > 0.66) + 0.16 * np.clip(np.abs(q) * 0.84 - 0.66, 0, 1))
    z = TOP + 0.0075 - np.maximum(np.abs(q) * 0.84 - 0.655, 0)
    v = np.vstack([np.c_[np.full(n, sx * 0.135), y, z] for sx in (-1, 1)])
    p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], "lace", COTTON, np.c_[np.repeat((0, 0.36), n), np.tile(q * 1.12, 2)], smooth=False)


SIDES = ((-0.29, -0.395, 90, "RUTH"), (-0.29, 0.0, 90, "DAVID"), (-0.29, 0.395, 90, "JIM"), (0.29, -0.395, -90, "ANNA"), (0.29, 0.0, -90, "MARK"), (0.29, 0.395, -90, "SUSAN"), (0.0, -0.522, 180, "PETER"), (0.0, 0.517, 0, ""))
"""Where each sits: middle of the plate, which way it is turned (0: he looks toward the street), and the card at it. The one without a card is hers."""


def places(p: Mesh) -> None:
    rng = np.random.default_rng(6)
    for x, y, yaw, name in SIDES:
        with at(p, (x, y, TOP + 0.0055), yaw + 180 + float(rng.normal(0, 1.2))):  # in here he sits at -y
            plate(p, 0.122)
            fork(p, -0.152, -0.012)
            knife(p, 0.148, -0.012)
            with at(p, (0.135, 0.118, 0)):
                goblet(p)
            if name:
                napkin(p)
                with at(p, (0.0, 0.148, 0), float(rng.normal(0, 5))):  # a card, folded like a roof
                    for turn in (0, 180):
                        with at(p, (0, 0, 0.031), turn, pitch=-28):
                            p.poly([(-0.034, 0, -0.034), (0.034, 0, -0.034), (0.034, 0, 0), (-0.034, 0, 0)], "trim", (0.6, 0.58, 0.51, 0))
                            if not turn:
                                write(p, name, 0, -0.0235, 0.0125, ink("#5a1a1c"), -0.0006, 0.12, 0.04, middle=True)
            else:
                eaten(p)


def plate(p: Mesh, r: float, sides: int = 20) -> None:
    """Cream porcelain: a foot ring, a well, a shoulder, a broad rim with a gold edge and a blue band."""
    p.lathe([(r * 0.58, 0.0), (r * 0.99, 0.0165), (r * 1.0, 0.0185), (r * 0.985, 0.0195)], "glaze", sides, tint=dim(CREAM, 0.95))
    p.lathe([(r * 0.985, 0.0195), (r * 0.955, 0.0187)], "chrome", sides, tint=GOLD)
    p.lathe([(r * 0.955, 0.0187), (r * 0.79, 0.0152)], "glaze", sides, tint=srgb("#6c92bc", "glaze"))
    p.lathe([(r * 0.79, 0.0152), (r * 0.68, 0.0125), (r * 0.6, 0.0072)], "glaze", sides, tint=CREAM)
    disc(p, (0, 0, 0.0072), r * 0.6, "glaze", CREAM, sides)


def bar(p: Mesh, pts: list[tuple[float, float]], y: float, z: float, tint: Tint = SILVER) -> None:
    """A flat length of silver: (half width, y) from its handle's end on, crowned along the middle."""
    n = len(pts)
    v = np.array([(-w, y + q, z) for w, q in pts] + [(0, y + q, z + 0.0022) for _, q in pts] + [(w, y + q, z) for w, q in pts])
    p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)] + [(n + i, 2 * n + i, 2 * n + i + 1, n + i + 1) for i in range(n - 1)], "chrome", tint, smooth=True)


def fork(p: Mesh, x: float, y: float) -> None:
    with at(p, (x, y, 0.001), 1.5):
        bar(p, [(0.007, -0.095), (0.0035, -0.03), (0.0035, 0.02), (0.0115, 0.04), (0.0115, 0.055)], 0, 0.001)
        for i in range(3):
            quad_up(p, -0.0115 + 0.0088 * i, 0.055, -0.0062 + 0.0088 * i, 0.093, 0.002)


def quad_up(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float) -> None:
    p.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], "chrome", SILVER)


def knife(p: Mesh, x: float, y: float) -> None:
    with at(p, (x, y, 0.001), -1.2):
        bar(p, [(0.007, -0.1), (0.005, -0.02), (0.0045, 0.0), (0.0095, 0.02), (0.0085, 0.085), (0.002, 0.108)], 0, 0.001)
    with at(p, (x + 0.026, y - 0.005, 0.001), 0.6):
        bar(p, [(0.007, -0.085), (0.003, -0.02), (0.003, 0.03), (0.015, 0.048), (0.016, 0.068), (0.007, 0.088)], 0, 0.001)


def goblet(p: Mesh) -> None:
    """Pressed ruby glass, one of twelve that came with soap powder."""
    p.lathe(rounded([(0.033, 0), (0.031, 0.003), (0.008, 0.012), (0.0065, 0.045), (0.028, 0.062), (0.037, 0.095), (0.035, 0.128)], 1), "glaze", 13, tint=RUBY)
    p.lathe([(0.035, 0.128), (0.0335, 0.1285), (0.032, 0.09), (0.0005, 0.063)], "glaze", 13, tint=dim(RUBY, 0.6))
    p.lathe([(0.0357, 0.1225), (0.0353, 0.1288)], "chrome", 13, tint=GOLD)


def napkin(p: Mesh) -> None:
    """Red linen drawn through a silver ring: gathered there, open like a bow at both its ends."""
    nu, nv = 10, 9
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.array([-1, -0.72, -0.45, -0.22, -0.08, 0.08, 0.2, 0.4, 0.7, 1.0]))
    far = np.abs(v)
    wide = np.interp(far, (0, 0.12, 0.45, 1), (0.0125, 0.014, 0.034, 0.052)) * np.where(v > 0, 0.62, 1.0)  # drawn through further on one side
    ply = np.sin(u * 2.5 * math.pi) * np.interp(far, (0, 0.12, 0.5, 1), (0.009, 0.0085, 0.0065, 0.003))
    z = 0.0165 + np.interp(far, (0, 0.15, 0.6, 1), (0.004, 0.004, 0.0055, 0.0035)) + ply + 0.004 * (1 - u**2)
    y = np.where(v > 0, v * 0.05, v * 0.105) + 0.022 + 0.012 * np.where(far > 0.9, np.abs(u), 0) * np.sign(v)
    red = srgb("#a83034", "cloth_plain")
    shade_ = np.clip(1 + ply / 0.012 * 0.25, 0.6, 1.3).ravel()
    q = np.c_[(u * wide).ravel(), y.ravel(), z.ravel()]
    n = nu + 1
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(nv) for i in range(nu)]
    p.add(q, f, "cloth_plain", np.c_[np.clip(np.outer(shade_, red[:3]), 0, 1), np.zeros(len(q))], np.c_[u.ravel() * 0.1, y.ravel()], smooth=True)
    a = np.linspace(-0.4, math.pi + 0.4, 9)  # the ring, as far as it is seen
    ring = lambda k, yy: np.c_[0.0185 * k * np.cos(a), np.full(9, yy + 0.022), 0.0205 + 0.0145 * k * np.sin(a)]
    rows = [ring(0.93, -0.0105), ring(1.03, -0.007), ring(1.03, 0.007), ring(0.93, 0.0105)]
    p.add(np.vstack(rows), [(9 * j + i, 9 * j + i + 1, 9 * j + 10 + i, 9 * j + 9 + i)[::-1] for j in range(3) for i in range(8)], "chrome", SILVER, smooth=True)


def eaten(p: Mesh) -> None:
    """Hers: half a slice of fruitcake, crumbs, the napkin as she dropped it, tea poured."""
    dark, z = srgb("#4a2814", "paint"), 0.0068
    v = [(-0.03, -0.012), (0.036, -0.02), (0.03, 0.022), (-0.022, 0.026)]
    p.add(np.array([(x, y, z) for x, y in v] + [(x * 0.97, y * 0.95, z + 0.027) for x, y in v]), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], "wool", srgb("#4a2814", "wool"))
    rng = np.random.default_rng(2)
    for i in range(6):  # cherries and peel where it is cut
        x, h = -0.024 + 0.009 * i, z + 0.007 + 0.013 * (i % 2)
        with at(p, (x, -0.0135 - 0.0012 * i, h)):
            quad(p, -0.003, -0.0025, 0.003, 0.0025, "plastic", srgb(("#a01c20", "#b08a30", "#2f6a3a")[i % 3], "plastic"), 0)
    for _ in range(9):
        x, y = rng.normal(0.01, 0.035), rng.normal(-0.045, 0.014)
        p.poly([(x, y, z + 0.001), (x + 0.005, y + 0.001, z + 0.001), (x + 0.002, y + 0.005, z + 0.002)], "paint", dark)
    with at(p, (-0.05, 0.198, 0.0), 70):
        teacup(p, "#4a2a12", sides=11)
    # linen, let fall
    n = 7
    u, w = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    h = 0.006 + 0.017 * np.abs(np.sin(u * 3.1 + w * 1.4) * np.cos(w * 2.2 - u)) * (1 - 0.7 * np.maximum(np.abs(u), np.abs(w)) ** 4)
    v2 = np.c_[(0.225 + 0.05 * u + 0.012 * np.sin(w * 4)).ravel(), (-0.01 + 0.085 * w + 0.012 * np.sin(u * 3)).ravel(), h.ravel()]
    p.add(v2, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)], "cloth_plain", srgb("#8a2226", "cloth_plain"), smooth=True)


def middle(a: Asset) -> None:
    """Two candles, one of them just lit and the match laid down beside it, the other for whoever comes; and a bowl of glass balls too old for the tree. The flame is the page's (src/world/flames.ts, `grandmother`)."""
    p = a.near
    with at(p, (0, -0.01, TOP + 0.006)):
        for y, lean in ((-0.225, 0.005), (0.215, -0.004)):
            with at(p, (0, y, 0)):
                stick(p, 0.2)
                if y > 0:
                    taper(p, 0.195, 0.24, "#7a1a1e", lean)
                    continue
                with at(p, (0, 0, 0.195)):
                    candle(a, "dining", 0.236, 0.0104, srgb("#7a1a1e", "plastic"), 0.022)
        p.lathe(rounded([(0.045, 0), (0.04, 0.01), (0.075, 0.03), (0.1, 0.06)], 1), "glaze", 14, tint=CREAM)
        p.lathe([(0.1, 0.06), (0.07, 0.036), (0.0005, 0.024)], "glaze", 14, tint=CREAM)
        for i, hue in enumerate(("#8a1c20", "#b08a3a", "#2a5a40", "#a8a8a4", "#30487a", "#8a1c20", "#b0603a")):
            q = i * 1.047
            c = (0.052 * math.cos(q), 0.052 * math.sin(q), 0.062 + 0.004 * (i % 2)) if i < 6 else (0.0, 0.0, 0.096)
            ball(p, c, 0.0285, "chrome", srgb(hue, "chrome"), 8, 5)
        with at(p, (0.075, -0.17, 0), 35):
            p.box((-0.026, -0.017, 0), (0.026, 0.017, 0.013), "paper", ink("#a8302a"), skip="b")
            quad(p, -0.026, 0.002, 0.026, 0.011, "paper", ink("#2a2020"), -0.0176)
        p.tube([(0.11, -0.14, 0.002), (0.152, -0.15, 0.002)], 0.0011, "wood_raw", 3, PLAIN)
        ball(p, (0.153, -0.1502, 0.0022), 0.0022, "plastic", srgb("#16120f", "plastic"), 5, 3)  # burnt


# --- Around it
def chair(p: Mesh) -> None:
    """One of six, bought in 1949: bowed front legs on pads, a vase let in between the posts, its edges worn round, a slip seat in damask with a dent. Front toward -y, 0.41 wide."""
    for s in (-1, 1):
        p.tube([(s * 0.163, -0.172, 0.425), (s * 0.178, -0.195, 0.35), (s * 0.18, -0.2, 0.28), (s * 0.166, -0.182, 0.13), (s * 0.166, -0.182, 0.045), (s * 0.174, -0.194, 0.014), (s * 0.174, -0.194, 0)], [0.027, 0.0255, 0.0215, 0.0125, 0.0105, 0.0185, 0.0165], "walnut", 7, WOOD, caps=False)
        p.tube([(s * 0.165, 0.255, 0), (s * 0.166, 0.195, 0.25), (s * 0.166, 0.182, 0.43), (s * 0.171, 0.196, 0.62), (s * 0.177, 0.226, 0.82), (s * 0.181, 0.246, 0.925)], [0.0135, 0.0175, 0.019, 0.0155, 0.014, 0.0135], "walnut", 7, WOOD, caps=False)
    # Rails: the front one shaped like a bracket
    x = np.linspace(-0.165, 0.165, 9)
    low = 0.352 + 0.018 * np.cos(x / 0.165 * math.pi * 2) * (np.abs(x) < 0.17)
    p.add(np.vstack([np.c_[x, np.full(9, -0.193), low], np.c_[x, np.full(9, -0.193), np.full(9, 0.424)]]), [(i, i + 1, 10 + i, 9 + i) for i in range(8)], "walnut", WOOD)
    for s in (-1, 1):
        p.poly([(s * 0.183, -0.18, 0.362), (s * 0.183, 0.18, 0.362), (s * 0.183, 0.18, 0.424), (s * 0.183, -0.18, 0.424)][::s], "walnut", WOOD)
    p.poly([(0.17, 0.195, 0.362), (-0.17, 0.195, 0.362), (-0.17, 0.195, 0.424), (0.17, 0.195, 0.424)], "walnut", WOOD)
    loft(p, [soft_rect(0.386, 0.386, 0.035, 0.416, -0.004, 2), soft_rect(0.392, 0.392, 0.04, 0.428, -0.004, 2)], "walnut", WOOD, cap=False)
    loft(p, [soft_rect(0.372, 0.372, 0.04, 0.426, -0.004, 3), soft_rect(0.378, 0.378, 0.045, 0.444, -0.004, 3), soft_rect(0.345, 0.345, 0.05, 0.4635, -0.004, 3), soft_rect(0.24, 0.24, 0.05, 0.4695, -0.004, 3), soft_rect(0.1, 0.1, 0.04, 0.4655, -0.004, 3)], "wallpaper",
         np.repeat(np.array([dim(SEAT, k) for k in (0.55, 0.9, 1.05, 1.15, 1.2)]), 12, 0))
    # The crest: a yoke whose ears sweep out over the posts
    n = 11
    u = np.linspace(-1, 1, n)
    mid = 0.948 + 0.020 * np.cos(u * math.pi) + 0.012 * np.abs(u) ** 6
    tall, deep = 0.030 - 0.008 * np.abs(u) ** 3 - 0.010 * (np.abs(u) > 0.99), 0.0115 - 0.003 * (np.abs(u) > 0.99)
    bow = 0.247 - 0.018 * (1 - u**2) * -1
    ring = [(-0.6, -0.85), (-1.0, 0.0), (-0.6, 0.85), (0.6, 0.85), (1.0, 0.0), (0.6, -0.85)]
    v = np.array([(q * 0.207, b + d * dy, z + t * dz) for q, z, t, d, b in zip(u, mid, tall, deep, bow, strict=True) for dy, dz in ring])
    p.add(v, [*((i * 6 + (k + 1) % 6, i * 6 + k, (i + 1) * 6 + k, (i + 1) * 6 + (k + 1) % 6) for i in range(n - 1) for k in range(6)), tuple(range(6)), tuple(range((n - 1) * 6, n * 6))[::-1]], "walnut", WOOD, smooth=True)
    # The vase, bent to a back
    half = np.array([(0.052, 0.425), (0.050, 0.455), (0.026, 0.50), (0.030, 0.55), (0.058, 0.62), (0.072, 0.69), (0.066, 0.76), (0.040, 0.83), (0.030, 0.875), (0.048, 0.95)])
    spine = np.interp(half[:, 1], (0.425, 0.55, 0.7, 0.85, 0.95), (0.178, 0.183, 0.204, 0.238, 0.262))
    rows = [np.vstack([np.c_[-(half[:, 0] - g), spine + d, half[:, 1]], np.c_[half[:, 0] - g, spine + d, half[:, 1]]]) for g, d in ((0.006, -0.006), (0.0, 0.001), (0.005, 0.009))]
    m = len(half)
    face = [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)]
    p.add(rows[0], face, "walnut", dim(WOOD, 1.08), smooth=True)
    p.add(rows[2], [f[::-1] for f in face], "walnut", WOOD, smooth=True)
    v = np.vstack(rows)
    for j in range(2):
        a, b = j * 2 * m, (j + 1) * 2 * m
        p.add(v, [*((b + i, a + i, a + i + 1, b + i + 1) for i in range(m - 1)), *((a + m + i, b + m + i, b + m + i + 1, a + m + i + 1) for i in range(m - 1))], "walnut", WOOD, smooth=True)


def seats(a: Asset) -> None:
    """Six of the set, one from the kitchen, and for the smallest the piano stool with a volume of the encyclopedia on it: the one that is missing from the shelf."""
    p, (cx, cy) = a.near, MID
    for x, y, yaw in ((-0.42, -0.435, 91), (-0.425, 0.43, 89), (0.5, -0.43, -91), (0.51, 0.435, -88), (0.01, -0.645, 181), (0.09, 0.83, -13)):  # front toward the table; the last is hers, pushed back
        with at(p, (cx + x, cy + y, 0), yaw):
            chair(p)
            a.solid_box(-0.19, -0.2, 0.19, 0.235)
    with at(p, (cx - 0.52, cy, 0), 14):
        p.lathe([(0.172, 0.43), (0.18, 0.44), (0.18, 0.468), (0.172, 0.4765), (0.165, 0.478), (0.0005, 0.478)], "walnut", 26, tint=WOOD)
        p.lathe([(0.03, 0.22), (0.045, 0.27), (0.02, 0.32), (0.02, 0.43)], "walnut", 8, tint=WOOD)
        for yaw in (45, 135, 225, 315):
            with at(p, yaw=yaw):
                p.tube([(0.02, 0, 0.27), (0.1, 0, 0.22), (0.15, 0, 0.09), (0.185, 0, 0.012)], [0.018, 0.017, 0.013, 0.017], "walnut", 6, WOOD)
        with at(p, (0.005, 0, 0.4785), 72):
            red = srgb("#3a1c1a", "plastic")
            p.box((-0.1, -0.135, 0), (0.1, 0.135, 0.004), "plastic", red)
            p.box((-0.094, -0.13, 0.004), (0.093, 0.13, 0.034), "trim", (0.5, 0.46, 0.36, 0), skip="bt")
            p.box((-0.1, -0.135, 0.034), (0.1, 0.135, 0.0385), "plastic", red)
            p.box((0.094, -0.135, 0.004), (0.1, 0.135, 0.034), "plastic", red, skip="bt")
        a.solid_circle((0, 0), 0.18)
    with at(p, (cx + 0.52, cy, 0), -86):  # the kitchen's, painted
        white: Tint = (0.44, 0.43, 0.38, 0)
        p.bevel_box((-0.185, -0.19, 0.42), (0.185, 0.185, 0.45), 0.01, "trim", white)
        for s in (-1, 1):
            p.tube([(s * 0.15, -0.155, 0.425), (s * 0.17, -0.18, 0)], [0.018, 0.013], "trim", 8, white, caps=False)
            p.tube([(s * 0.16, 0.21, 0), (s * 0.1555, 0.167, 0.36), (s * 0.156, 0.17, 0.52), (s * 0.165, 0.225, 0.9)], [0.014, 0.0165, 0.017, 0.013], "trim", 8, white, caps=False)
        for z in (0.58, 0.72, 0.84):
            y = 0.165 + 0.06 * (z - 0.44) / 0.46
            p.bevel_box((-0.16, y - 0.008, z - 0.022), (0.16, y + 0.008, z + 0.026), 0.006, "trim", white)
        a.solid_box(-0.19, -0.2, 0.19, 0.24)


def sideboard(a: Asset) -> None:
    """Under the side window: a cake beneath its tin cover, oranges, and in the window the five electric candles that everybody on the street had then."""
    p = a.near
    w, d, h = 1.30, 0.37, 0.80
    with on(p, "E", X1 - 0.036, 5.40):  # x runs toward the street
        a.solid_box(-w / 2, -d, w / 2, 0.03)
        for s in (-1, 1):
            for y in (-d + 0.03, -0.04):
                p.tube([(s * (w / 2 - 0.05), y, 0.18), (s * (w / 2 - 0.045), y, 0)], [0.024, 0.013], "walnut", 6, WOOD, caps=False)
        p.box((-w / 2, -d + 0.01, 0.17), (w / 2, 0, h - 0.02), "walnut", WOOD, skip="kt")
        p.bevel_box((-w / 2 - 0.02, -d - 0.012, h - 0.024), (w / 2 + 0.02, 0, h), 0.009, "walnut", WOOD)
        for i, (x0, x1, z0, z1) in enumerate(((-0.63, -0.235, 0.2, 0.75), (0.235, 0.63, 0.2, 0.75), (-0.225, 0.225, 0.2, 0.37), (-0.225, 0.225, 0.385, 0.56), (-0.225, 0.225, 0.575, 0.75))):
            p.bevel_box((x0, -d - 0.004, z0), (x1, -d + 0.02, z1), 0.006, "walnut", dim(WOOD, 1.12))
            for x in ((x1 - 0.045 if i == 0 else x0 + 0.045,) if i < 2 else (-0.13, 0.13)):
                z = (z0 + z1) / 2 + (0.08 if i < 2 else 0)
                p.tube([(x - 0.03, -d - 0.004, z + 0.006), (x - 0.02, -d - 0.02, z - 0.008), (x + 0.02, -d - 0.02, z - 0.008), (x + 0.03, -d - 0.004, z + 0.006)], 0.0032, "chrome", 4, BRASS_C, caps=False)
        with at(p, (0, -d / 2, h)):
            u = np.array([(-0.677, -0.16), (-0.673, -0.015), (-0.66, 0.0015), (0.66, 0.0015), (0.673, -0.015), (0.677, -0.14)])
            v = np.vstack([np.c_[u[:, 0], np.full(6, y), u[:, 1]] for y in (-0.13, 0.13)])
            p.add(v, [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "lace", COTTON, np.c_[np.tile(np.r_[0, 0.15, 0.17, 1.49, 1.51, 1.64], 2), np.repeat((0, 0.24), 6)])
            with at(p, (-0.44, 0.0, 0.002)):
                p.lathe(rounded([(0.07, 0), (0.06, 0.012), (0.02, 0.03), (0.018, 0.07), (0.05, 0.092), (0.152, 0.1), (0.158, 0.108)], 1), "glaze", 16, tint=CREAM)
                p.lathe(rounded([(0.14, 0.106), (0.142, 0.112), (0.138, 0.19), (0.12, 0.215), (0.06, 0.228), (0.008, 0.23)], 1), "chrome", 18, tint=srgb("#b0aca4", "chrome"))
                p.lathe(rounded([(0.007, 0.228), (0.016, 0.243), (0.012, 0.256), (0.0005, 0.26)], 1), "plastic", 9, tint=srgb("#8a1c20", "plastic"))
            with at(p, (-0.12, 0.03, 0.002)):
                p.lathe(rounded([(0.05, 0), (0.045, 0.01), (0.09, 0.035), (0.122, 0.075)], 1), "glaze", 16, tint=srgb("#3a587c", "glaze"))
                p.lathe([(0.122, 0.075), (0.085, 0.043), (0.0005, 0.03)], "glaze", 16, tint=srgb("#8a9cb0", "glaze"))
                for i in range(7):
                    q = i * 1.257
                    c = (0.062 * math.cos(q), 0.062 * math.sin(q), 0.077) if i < 5 else (0.022 * (1 if i == 5 else -1), 0.012 * (i - 5.5), 0.122)
                    ball(p, c, 0.0355 + 0.0015 * (i % 3), "plastic", srgb(("#c87818", "#c06c14", "#cc8424")[i % 3], "plastic"), 9, 5, 0.95)
                    disc(p, (c[0], c[1], c[2] + 0.0348), 0.0035, "paint", srgb("#4a4a20"), 5)
            window_candles(a, 0.25, 0.085)
            with at(p, (0.545, 0.0, 0.002)):  # plates for the cake, eight, and nobody has taken one
                for k in range(3):
                    p.lathe([(0.05, 0.007 * k), (0.085, 0.0125 + 0.007 * k), (0.0865, 0.0145 + 0.007 * k)], "glaze", 18, tint=dim(CREAM, 0.94 + 0.03 * (k % 2)))
                with at(p, (0, 0, 0.021)):
                    plate(p, 0.087, 18)


def window_candles(a: Asset, x: float, y: float) -> None:
    """Ivory plastic, five tubes like a roof, an orange bulb in each; the cord goes down behind."""
    p = a.near
    with at(p, (x, y, 0.002), 2):
        v = [(-0.19, 0.0), (0.19, 0.0), (0.19, 0.022), (0.1, 0.03), (0.0, 0.05), (-0.1, 0.03), (-0.19, 0.022)]
        with at(p, (0, -0.022, 0)):
            pad(p, v, 0.044, 0.007, "plastic", IVORY)
        for i in range(5):
            cx, z0, tall = -0.16 + 0.08 * i, (0.022, 0.03, 0.045, 0.03, 0.022)[i], (0.075, 0.105, 0.135, 0.105, 0.075)[i]
            p.lathe([(0.017, z0), (0.013, z0 + 0.008), (0.0105, z0 + 0.012), (0.0105, z0 + tall), (0.006, z0 + tall + 0.002)], "plastic", 9, (cx, 0, 0), IVORY)
            a.bulb("c7", "orange", (cx, 0, z0 + tall - 0.004), (0, 0, 1), string=92)
        a.lamp("figure", (0, -0.05, 0.22), 0.12, (1, 0.36, 0.09), 0.07, "dining")


def cupboard(p: Mesh) -> None:
    """The corner cupboard of gfit.py, filled: plates on their edges along both walls, cups before them, no two rows of one pattern."""
    dyes = ("#4a6a8c", "#a85a66", "#5f7a54", "#a87a34")

    def upright(x: float, y: float, z: float, yaw: float, r: float, dye: str) -> None:
        with at(p, (x, y, z), yaw, pitch=78), at(p, (0, r, 0)):
            p.lathe([(r, 0.014), (r * 0.66, 0.004)], "glaze", 18, tint=CREAM)
            disc(p, (0, 0, 0.004), r * 0.66, "glaze", CREAM, 18)
            p.lathe([(r * 0.95, 0.0136), (r * 0.8, 0.0092)], "glaze", 18, tint=srgb(dye, "glaze"))
            disc(p, (0, 0, 0.0052), r * 0.26, "glaze", srgb(dye, "glaze"), 10)

    def cup(x: float, y: float, z: float, dye: str, turn: float) -> None:
        with at(p, (x, y, z), turn, scale=1.22):
            p.lathe([(0.02, 0), (0.032, 0.022), (0.0385, 0.055), (0.03, 0.035), (0.0005, 0.02)], "glaze", 10, tint=CREAM)
            p.lathe([(0.0353, 0.031), (0.0384, 0.045)], "glaze", 10, tint=srgb(dye, "glaze"))
            p.tube([(0.034, 0, 0.045), (0.054, 0, 0.042), (0.05, 0, 0.024), (0.03, 0, 0.018)], 0.0026, "glaze", 3, CREAM, caps=False)

    with at(p, (X1, Y1, 0), -45):
        for j, z in enumerate((0.922, 1.242, 1.532, 1.802)):
            r = (0.118, 0.105, 0.105, 0.09)[j]
            for s in (-1, 1):
                for k in (0.31, 0.68):
                    if j == 0 and k < 0.5:
                        continue
                    upright(s * 0.405 * k, -0.49 * k - 0.045, z, -s * 45, r, dyes[(j + (k > 0.5)) % 4])
            if j in (1, 2):
                for i in range(5):
                    x = -0.25 + 0.125 * i
                    cup(x, -0.335 - 0.02 * math.cos(i * 1.57) + 0.1 * (x / 0.25) ** 2 * -0.45, z, dyes[j - 1 if i != 3 else 3], 200 + 35 * i)
        with at(p, (0.0, -0.27, 0.922), 25):  # tureen
            p.lathe(rounded([(0.06, 0), (0.05, 0.015), (0.1, 0.05), (0.118, 0.095), (0.112, 0.125), (0.115, 0.13)], 1), "glaze", 13, tint=CREAM)
            p.lathe(rounded([(0.12, 0.13), (0.1, 0.155), (0.05, 0.18), (0.012, 0.186), (0.018, 0.2), (0.0005, 0.212)], 1), "glaze", 13, tint=CREAM)
            p.lathe([(0.1055, 0.062), (0.119, 0.092)], "glaze", 13, tint=srgb(dyes[0], "glaze"))
            for s in (-1, 1):
                p.tube([(s * 0.108, 0, 0.075), (s * 0.145, 0, 0.09), (s * 0.142, 0, 0.115), (s * 0.112, 0, 0.115)], 0.0065, "glaze", 5, CREAM, caps=False)
        with at(p, (0.0, -0.3, 1.802), 200):  # the teapot, too high to be used
            p.lathe(rounded([(0.035, 0), (0.06, 0.02), (0.068, 0.05), (0.045, 0.085), (0.028, 0.092), (0.01, 0.105), (0.013, 0.115), (0.0005, 0.12)], 1), "glaze", 12, tint=CREAM)
            p.tube([(0.055, 0, 0.035), (0.085, 0, 0.05), (0.1, 0, 0.09)], [0.015, 0.0095, 0.007], "glaze", 6, CREAM, caps=False)
            p.tube([(-0.055, 0, 0.078), (-0.098, 0, 0.075), (-0.1, 0, 0.045), (-0.062, 0, 0.026)], 0.005, "glaze", 5, CREAM, caps=False)
            p.lathe([(0.0665, 0.036), (0.0675, 0.06)], "glaze", 12, tint=srgb(dyes[1], "glaze"))


def curtains(p: Mesh) -> None:
    """Lace in both windows, and at the back one short drapes in the green of the walls."""
    with at(p, (3.10, Y1 - 0.085, 0)):
        for x0, x1, seed in ((-0.47, -0.02, 3), (0.02, 0.47, 9)):
            panel_of(p, x0, x1, 0.83, 2.13, "lace", COTTON, folds=6, full=2.0, rows=(0, 0.115, 1), back=True, net=2, shade_=0.42, deep=0.026, seed=seed, stiff=0.1)
        for s, seed in ((-1, 4), (1, 6)):  # held back by a band of the same stuff
            x0, x1 = sorted((s * 0.30, s * 0.68))
            sage = srgb("#a39c80", "curtain")
            with at(p, (0, -0.06, 0)):
                panel_of(p, x0, x1, 0.72, 2.16, "curtain", sage, folds=5, full=1.7, rows=(0, 0.2, 0.32, 0.4, 0.46, 0.54, 0.75, 1), back=False, deep=0.028, seed=seed, tied=1.30, tie_to=s * 0.62)
                p.tube([(s * 0.70, 0.03, 1.36), (s * 0.67, -0.055, 1.325), (s * 0.60, -0.07, 1.30), (s * 0.545, -0.04, 1.305), (s * 0.535, 0.0, 1.32)], 0.011, "curtain", 6, dim(sage, 0.85), caps=False)
        with at(p, (0, -0.06, 0)):
            pole(p, 0.70, 2.175)
    with at(p, (X1 - 0.085, 5.15, 0), -90):
        for x0, x1, seed in ((-0.47, -0.02, 5), (0.02, 0.47, 7)):
            panel_of(p, x0, x1, 1.0, 2.13, "lace", COTTON, folds=6, full=2.0, rows=(0, 0.13, 1), back=True, net=2, shade_=0.42, deep=0.026, seed=seed, stiff=0.1)
        pole(p, 0.52, 2.145)


def walls(p: Mesh) -> None:
    """Plates from three services round the windows, still lifes, and two photographs of who used to sit here."""
    with on(p, "W", 1.90, 0):
        hung(p, (("prints", "fruit", 6.63, 1.62, 0.60, 0, 0.0), ("prints", "cows", 4.94, 1.72, 0.40, 1, 0.0)))
        plates(p, ((6.40, 2.03, 0.095, "#4a6a8c"), (6.63, 2.09, 0.105, "#a85a66"), (6.86, 2.03, 0.095, "#4a6a8c")))
    with on(p, "N", 0, Y1):
        plates(p, ((2.13, 1.99, 0.095, "#5f7a54"), (2.13, 1.70, 0.11, "#4a6a8c"), (2.13, 1.40, 0.095, "#5f7a54"), (4.04, 1.85, 0.095, "#a85a66"), (4.04, 1.55, 0.095, "#a85a66")))
    with on(p, "E", X1, 0):
        hung(p, (("prints", "ducks", -6.05, 1.72, 0.48, 0, 0.03),))
    with on(p, "S", 0, 4.55):
        hung(p, (("prints", "autumn", -4.40, 1.78, 0.50, 1, 0.0), ("prints", "map", -4.60, 1.34, 0.27, 2, 0.015), ("prints", "ship", -4.20, 1.35, 0.29, 0, 0.0)))
