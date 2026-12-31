"""The room of the picture: fourteen seats in three rows, a crown on each, a canvas behind them, a camera before them that is about to go off. Nobody. Axes of the plan, floor at 0."""

from __future__ import annotations

import math
import os
from itertools import pairwise

import numpy as np
from forms import bend, loops, oblong, raise_, soft
from kit import Asset, Mesh, Tint, srgb
from paplan import BACKDROP, CEIL, FLOOR, Y1
from paseats import SEATS, rounder
from pathings import band, crown, drawn_back, glass, napkin, tied
from small import aimed, carton, cup, flex, garment, ink, plugged, write
from things import at, ball, dim, disc, glow, grained, level, quad, shade, table
from walls import on, outlet, register, switch

STEEL, BLACK, BRASS = srgb("#a4a6a8", "chrome"), srgb("#1b1b1d", "plastic"), srgb("#a88a4a", "chrome")
CAMERA = (1.98, 5.70, 1.30)
"""The camera's middle, over the floor; it looks along +x, a hair down."""
TABLE = (1.34, 7.26, 0.56)
"""The small table's top, where the instant pictures lie."""
NEW = (1.223, 7.19, 0.5625, -14.0)
"""Where the new picture lies, and how it is turned."""
FLASH = (2.05, 5.70, 1.43)
"""The flash bar's middle."""
UP = FLOOR
"""Deeds and pieces are told in the asset's axes, where the floor lies so high."""


# --- The canvas
SKY = ("#0f1a3a", "#1c2f5c", "#3c5484", "#7a86a0")
W, H, LIFT = 2.14, 2.02, 0.10
"""Its width, its height, how high its lower edge stands."""


def painted(p: Mesh) -> None:
    """Thirteen houses round a road in the snow, a light in every window, as he painted signs: flat colours, a clean edge, one shadow side, gold for what is lit. In pencil at its right edge a fourteenth. x across, z up, facing -y, its lower
    left corner at the origin."""
    face = lambda pts, dye, y, mat="paper": p.poly([(x, y, z) for x, z in pts], mat, srgb(dye, mat))
    n, m = 8, 12
    gx, gz = np.meshgrid(np.linspace(0, W, n + 1), np.linspace(0, H, m + 1))
    s = np.clip((gz - 0.95) / (H - 0.95), 0, 1)
    lin = np.array([srgb(c, "paper")[:3] for c in SKY[::-1]])
    ink_ = np.stack([np.interp(s, np.linspace(0, 1, 4), lin[:, k]) for k in range(3)], -1) * (1 + 0.05 * np.sin(gx * 3 + gz * 7))[..., None]
    p.add(np.c_[gx.ravel(), np.zeros(gx.size), gz.ravel()], [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)], "paper", np.c_[ink_.reshape(-1, 3), np.full(gx.size, 0.1)])
    own = np.random.default_rng(1977)
    for _ in range(64):  # stars, dabbed with the end of the brush
        x, z, r = float(own.uniform(0.03, W - 0.03)), float(own.uniform(1.32, H - 0.03)), float(own.choice([0.0028, 0.004, 0.0062], p=[0.6, 0.3, 0.1]))
        p.poly([(x + r * math.cos(a), -0.0006, z + r * math.sin(a)) for a in np.arange(6) * math.pi / 3], "paper", srgb("#e8e2c4", "paper"))
    face([(1.60 + 0.085 * math.cos(a), 1.74 + 0.085 * math.sin(a)) for a in np.arange(28) / 28 * 2 * math.pi], "#ece2b8", -0.0007)
    # Hills, woods, snow
    x = np.linspace(0, W, 25)
    for base, amp, dye, y, phase in ((1.20, 0.05, "#2a3c62", -0.0008, 0.4), (1.10, 0.04, "#1c2c44", -0.0010, 2.1)):
        top = base + amp * np.sin(x * 2.6 + phase) + amp * 0.5 * np.sin(x * 6.1 + phase * 2)
        p.add(np.vstack([np.c_[x, np.full(25, y), np.full(25, 0.8)], np.c_[x, np.full(25, y), top]]), [(i, i + 1, 26 + i, 25 + i) for i in range(24)], "paper", srgb(dye, "paper"))
    for i in range(46):  # the woods, tree by tree
        q, z, t = (i + 0.5) / 46 * W + float(own.uniform(-0.015, 0.015)), 1.02 + 0.03 * math.sin(i * 0.9), float(own.uniform(0.07, 0.14))
        face([(q - t * 0.27, z), (q + t * 0.27, z), (q, z + t)], ("#16283a", "#1b3040", "#122232")[i % 3], -0.0012 - 0.00001 * i)
    ground = 1.045 + 0.018 * np.sin(x * 3.1)
    p.add(np.vstack([np.c_[x, np.full(25, -0.0018), np.zeros(25)], np.c_[x, np.full(25, -0.0018), ground]]), [(i, i + 1, 26 + i, 25 + i) for i in range(24)], "paper", np.vstack([np.tile(srgb("#8fa2c2", "paper"), (25, 1)), np.tile(srgb("#c6d0e0", "paper"), (25, 1))]))
    t = np.linspace(0, 2 * math.pi, 41)[:-1]  # the oval of the road, and the park within
    face([(1.05 + 0.86 * math.cos(a), 0.66 + 0.255 * math.sin(a)) for a in t], "#6a7690", -0.0021)
    face([(1.05 + 0.62 * math.cos(a), 0.67 + 0.150 * math.sin(a)) for a in t], "#d4dcea", -0.0024)
    face([(0.80, 0.0), (1.30, 0.0), (1.17, 0.42), (0.93, 0.42)], "#6a7690", -0.0022)

    tone = lambda c, k: "#" + "".join(f"{int(v * k):02x}" for v in c)

    def fir(q: float, z: float, tall: float, y: float) -> None:
        for k in range(3):
            w, a = tall * (0.27 - 0.06 * k), z + tall * (0.12 + 0.25 * k)
            face([(q - w, a), (q + w, a), (q, a + tall * 0.42)], "#1f4636", y - 0.0002 * k)
            face([(q - w, a), (q - w * 0.35, a + tall * 0.035), (q, a + tall * 0.42)], "#dfe6f0", y - 0.0002 * k - 0.0001)

    def house(q: float, z: float, w: float, h: float, wall: str, roof_: str, door_: str, kind: int, y: float) -> None:
        """Seen a little from the right: a front, a side in shadow, a roof under snow, a stone chimney, lit windows with a bar of their own."""
        d = w * 0.34
        face([(q, z), (q + w, z), (q + w, z + h), (q, z + h)], wall, y)
        c = tuple(int(wall[i : i + 2], 16) for i in (1, 3, 5))
        face([(q + w, z), (q + w + d, z + d * 0.22), (q + w + d, z + d * 0.22 + h), (q + w, z + h)], tone(c, 0.58), y)
        if kind:  # its gable to the road
            face([(q - w * 0.05, z + h), (q + w * 1.05, z + h), (q + w / 2, z + h + w * 0.42)], wall, y - 0.0001)
            face([(q + w / 2, z + h + w * 0.42), (q + w * 1.05, z + h - 0.004), (q + w + d * 1.04, z + h + d * 0.2), (q + w / 2 + d, z + h + w * 0.42 + d * 0.22)], "#c2cde0", y - 0.0002)
            face([(q - w * 0.09, z + h - 0.006), (q + w / 2, z + h + w * 0.40), (q + w / 2, z + h + w * 0.48), (q - w * 0.12, z + h + 0.008)], "#eef2f8", y - 0.0003)
            face([(q + w / 2, z + h + w * 0.40), (q + w * 1.09, z + h - 0.006), (q + w * 1.12, z + h + 0.008), (q + w / 2, z + h + w * 0.48)], "#e2e8f2", y - 0.0003)
        else:
            face([(q - w * 0.05, z + h - 0.004), (q + w * 1.03, z + h - 0.004), (q + w * 0.93, z + h + h * 0.62), (q + w * 0.06, z + h + h * 0.62)], "#e8edf5", y - 0.0002)
            face([(q - w * 0.05, z + h - 0.004), (q + w * 1.03, z + h - 0.004), (q + w * 1.02, z + h + 0.008), (q - w * 0.045, z + h + 0.008)], roof_, y - 0.0003)
            face([(q + w, z + h), (q + w + d, z + d * 0.22 + h), (q + w * 0.93, z + h + h * 0.62)], tone(c, 0.5), y - 0.0001)
        u, e = q + w * (0.74 if not kind else 0.18), z + h * (1.25 if not kind else 1.3)  # chimney
        face([(u, e), (u + w * 0.09, e), (u + w * 0.09, e + h * 0.62), (u, e + h * 0.62)], "#7a4a3a", y - 0.0004)
        face([(u - 0.003, e + h * 0.60), (u + w * 0.09 + 0.003, e + h * 0.60), (u + w * 0.09, e + h * 0.68), (u, e + h * 0.68)], "#eef2f8", y - 0.0005)
        gold = "#f0c050"
        for k, (a, b, c2, d2) in enumerate(((0.10, 0.36, 0.32, 0.72), (0.70, 0.36, 0.92, 0.72)) if not kind else ((0.12, 0.34, 0.36, 0.70), (0.64, 0.34, 0.88, 0.70), (0.38, 1.06, 0.62, 1.32))):
            r = (q + w * a, z + h * b, q + w * c2, z + h * d2)
            face([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], gold, y - 0.0005)
            i, j = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            for bar in ((i - 0.0012, r[1], i + 0.0012, r[3]), (r[0], j - 0.0012, r[2], j + 0.0012)):
                face([(bar[0], bar[1]), (bar[2], bar[1]), (bar[2], bar[3]), (bar[0], bar[3])], wall, y - 0.0007)
        face([(q + w * 0.43, z), (q + w * 0.57, z), (q + w * 0.57, z + h * 0.56), (q + w * 0.43, z + h * 0.56)], door_, y - 0.0005)
        face([(q + w * 0.40, z - 0.012), (q + w * 0.62, z - 0.012), (q + w * 0.60, z + 0.004), (q + w * 0.41, z + 0.004)], "#f4d890", y - 0.0005)  # its light on the snow

    walls = ("#a83c30", "#d8d2c0", "#5f7a94", "#c8a45a", "#8a4a34", "#e0dccc", "#6a7f64", "#b8693a", "#d4c8a8", "#7a3040", "#4f6a80", "#c9c3b2", "#a8503a")
    far_ = [(0.10, 1.005, 0.17), (0.40, 1.03, 0.16), (0.68, 1.045, 0.15), (0.95, 1.05, 0.16), (1.24, 1.045, 0.15), (1.50, 1.03, 0.16), (1.79, 1.005, 0.17)]
    near_ = [(0.03, 0.72, 0.22), (1.83, 0.72, 0.21), (0.02, 0.40, 0.27), (1.72, 0.38, 0.27), (0.30, 0.13, 0.32), (1.38, 0.12, 0.32)]
    for k, (q, z, w) in enumerate([*far_, *near_]):
        house(q, z, w, w * (0.40 if k % 3 else 0.46), walls[k], ("#5a4a40", "#3c4654", "#4a3a34")[k % 3], ("#1f4a34", "#8a1f24", "#26426a", "#e0dccc")[k % 4], int(k % 3 == 1), -0.0030 - 0.0012 * k)
    for q, z, tall in ((0.34, 0.98, 0.17), (1.47, 0.99, 0.15), (0.30, 0.66, 0.20), (1.70, 0.64, 0.19), (0.67, 0.10, 0.26), (1.30, 0.30, 0.16)):
        fir(q, z, tall, -0.0195)
    fir(1.02, 0.63, 0.30, -0.0198)
    for i, a in enumerate(np.linspace(0, 1, 13)):  # the great tree in the park, its lights
        q, z = 1.02 + 0.055 * (1 - a) * math.sin(i * 2.4), 0.68 + 0.27 * a
        face([(q + 0.0045 * math.cos(b), z + 0.0045 * math.sin(b)) for b in np.arange(7) / 7 * 2 * math.pi], ("#e04030", "#f0c050", "#4a80d0", "#50a060")[i % 4], -0.0206)
    for k in range(5):  # the one chimney that smokes
        q, z, r = 0.555 + 0.02 * k + 0.012 * math.sin(k * 2), 0.43 + 0.055 * k, 0.012 + 0.006 * k
        face([(q + r * math.cos(b), z + r * 0.8 * math.sin(b)) for b in np.arange(12) / 12 * 2 * math.pi], "#b8c2d4", -0.0208 - 0.0001 * k)
    pencil = srgb("#4a5060", "paper")  # never painted: a fourteenth, sketched on the snow between two others
    x0, z0, w, h = 0.86, 0.86, 0.13, 0.055
    lines = [[(x0, z0), (x0 + w, z0), (x0 + w, z0 + h), (x0, z0 + h), (x0, z0)], [(x0 - 0.008, z0 + h), (x0 + w / 2, z0 + h + 0.05), (x0 + w + 0.008, z0 + h)], [(x0 + 0.055, z0), (x0 + 0.055, z0 + 0.034), (x0 + 0.075, z0 + 0.034), (x0 + 0.075, z0)], [(x0 + 0.016, z0 + 0.02), (x0 + 0.04, z0 + 0.02), (x0 + 0.04, z0 + 0.042), (x0 + 0.016, z0 + 0.042), (x0 + 0.016, z0 + 0.02)]]
    for line in lines:
        for (a, b), (c, d) in pairwise(line):
            e = np.array((c - a, d - b))
            e /= np.linalg.norm(e)
            o = np.array((-e[1], e[0])) * 0.0009
            q0, q1 = np.array((a, b)) - e * 0.003, np.array((c, d)) + e * 0.004
            p.poly([(u, -0.0030, v) for u, v in (q0 - o, q1 - o, q1 + o, q0 + o)], "paper", pencil)


def canvas(a: Asset) -> None:
    """Sailcloth on a stretcher of battens, standing on two feet and held to the ceiling by cords; its back is raw, with his grid in charcoal and the paint come through."""
    p = a.near
    y0 = 4.535
    with at(p, (BACKDROP, y0 + W, LIFT), -90):  # facing -x: its left side is at the high y
        painted(p)
        raw = srgb("#b8a884", "cloth_plain")
        n = 6
        gx, gz = np.meshgrid(np.linspace(0, W, n + 1), np.linspace(0, H, n + 1))
        sag = 0.004 * np.sin(gx / W * math.pi) * np.sin(gz / H * math.pi)
        dye = np.outer((1 - 0.10 * np.clip(1.1 - gz, 0, 1) + 0.04 * np.sin(gx * 5 + gz * 3)).ravel(), raw[:3])
        p.add(np.c_[gx.ravel(), 0.004 + sag.ravel(), gz.ravel()], [(j * (n + 1) + i, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1) for j in range(n) for i in range(n)], "cloth_plain", np.c_[dye, np.zeros(gx.size)])
        for q in ([(0, 0, 0), (0, 0, H), (0, 0.030, H), (0, 0.030, 0)], [(W, 0.030, 0), (W, 0.030, H), (W, 0, H), (W, 0, 0)], [(0, 0, H), (W, 0, H), (W, 0.030, H), (0, 0.030, H)]):
            p.poly(q, "cloth_plain", dim(raw, 0.9))
        for i in range(12):
            for x, s_ in ((-0.0004, -1), (W + 0.0004, 1)):
                with at(p, (x, 0.019, 0.09 + i * (H - 0.18) / 11), roll=90 * s_):
                    p.lathe([(0.0046, 0.0), (0.0032, 0.0014), (0.0005, 0.0019)], "metal", 7, tint=srgb("#5a5650", "metal"))
        first = len(p.faces)
        pine: Tint = (0.62, 0.64, 0.64, 0.0)
        for lo, hi in (((0, 0.008, 0), (0.045, 0.030, H)), ((W - 0.045, 0.008, 0), (W, 0.030, H)), ((0.045, 0.008, 0), (W - 0.045, 0.030, 0.045)), ((0.045, 0.008, H - 0.045), (W - 0.045, 0.030, H)), ((W / 2 - 0.022, 0.010, 0.045), (W / 2 + 0.022, 0.028, H - 0.045)), ((0.045, 0.010, H / 2 - 0.022), (W - 0.045, 0.0265, H / 2 + 0.022))):
            p.bevel_box(lo, hi, 0.0015, "oak", pine)
        for x in (0.30, W - 0.30):  # feet, each with a sandbag's worth of brick on it
            p.bevel_box((x - 0.022, -0.16, -LIFT), (x + 0.022, 0.30, -LIFT + 0.045), 0.003, "oak", dim(pine, 0.9))
            p.bevel_box((x - 0.022, 0.030, -LIFT + 0.045), (x + 0.022, 0.052, 0.55), 0.003, "oak", dim(pine, 0.9))
            p.tube([(x, 0.285, -LIFT + 0.05), (x, 0.055, 0.42)], 0.011, "oak", 10, dim(pine, 0.85), caps=False)
            p.bevel_box((x - 0.05, 0.12, -LIFT + 0.0455), (x + 0.05, 0.215, -LIFT + 0.105), 0.004, "brick", (0.5, 0.5, 0.5, 0))
        grained(p, first)
        for z in (0, 1):  # his grid
            for k in range(1, 6):
                u = (W if z == 0 else H) * k / 6
                q = [(u - 0.0012, 0.0086, 0.05), (u + 0.0012, 0.0086, 0.05), (u + 0.0012, 0.0086, H - 0.05), (u - 0.0012, 0.0086, H - 0.05)] if z == 0 else [(0.05, 0.0086, u - 0.0012), (W - 0.05, 0.0086, u - 0.0012), (W - 0.05, 0.0086, u + 0.0012), (0.05, 0.0086, u + 0.0012)]
                p.poly(q[::-1], "paper", srgb("#6a6458", "paper"))
        with at(p, (0.62, 0.0087, 1.62), 180):  # when he did it
            write(p, "77", 0, 0, 0.07, srgb("#4a463e", "paper"), 0, 0.08, 0.05)
        for x in (0.12, W - 0.12):  # to hooks in the ceiling
            p.tube([(x, 0.018, H), (x, 0.018, CEIL - LIFT)], 0.0018, "cloth_plain", 6, srgb("#d8d0b8", "cloth_plain"), caps=False)
    a.solid_box(BACKDROP - 0.02, y0, BACKDROP + 0.06, y0 + W)


# --- What takes the picture
def tripod(p: Mesh, x: float, y: float, top: float, spread: float = 0.40, turn: float = 0.0, mat: str = "chrome", tint: Tint = STEEL) -> None:
    """Three legs in two draws each, a brace between them, a column, rubber feet."""
    hub = np.array((x, y, top - 0.20))
    for k in range(3):
        a = math.radians(turn + 120 * k)
        d = np.array((math.cos(a), math.sin(a), 0))
        foot, head = hub * (1, 1, 0) + d * spread, hub + d * 0.024
        for s0, s1, r in ((0.0, 0.52, 0.0072), (0.46, 1.0, 0.0105)):
            p.tube([foot + (head - foot) * s0 + (0, 0, 0.012 * (1 - s0)), foot + (head - foot) * s1], r, mat, 12, tint, caps=False)
        q = foot + (head - foot) * 0.475
        with aimed(p, tuple(q), tuple(head - foot)):
            p.lathe([(0.0105, -0.02), (0.0145, -0.018), (0.0150, 0.0), (0.0145, 0.018), (0.0105, 0.02)], "plastic", 14, tint=BLACK)
        with aimed(p, tuple(foot + (0, 0, 0.0)), (0, 0, 1)):
            p.lathe([(0.0125, 0.0), (0.0130, 0.004), (0.0105, 0.020), (0.0075, 0.028)], "rubber", 14)
        q = foot + (head - foot) * 0.62
        p.tube([q, (x, y, q[2] - 0.05)], 0.0042, mat, 8, tint, caps=False)
    p.lathe([(0.030, -0.03), (0.036, -0.02), (0.036, 0.016), (0.026, 0.028), (0.0125, 0.034)], "plastic", 20, tuple(hub), BLACK)
    p.tube([hub - (0, 0, 0.32), hub + (0, 0, 0.19)], 0.0105, mat, 14, tint)


def camera(a: Asset) -> None:
    """An instant camera of 1977 on its tripod: a pressed grey body, a lens with a rubber collar, a bar of ten flash bulbs half used up, the slot the pictures come out of. The little lamp of its self-timer is `party_blink`."""
    p = a.near
    x, y, z = CAMERA
    tripod(p, x, y, z - 0.075, 0.42, 75)
    a.solid_circle((x, y), 0.24)
    with at(p, (x, y, z), 90, pitch=0):  # from here on its front is toward -y
        grey, dark = srgb("#8a867c", "plastic"), srgb("#26262a", "plastic")
        p.bevel_box((-0.035, -0.035, -0.105), (0.035, 0.035, -0.075), 0.004, "plastic", BLACK)
        p.tube([(0.0, 0.03, -0.085), (0.02, 0.10, -0.115), (0.03, 0.17, -0.155)], 0.0055, "chrome", 10, STEEL)
        p.lathe([(0.0005, 0.0), (0.0085, 0.004), (0.010, 0.02), (0.009, 0.055), (0.0005, 0.06)], "rubber", 12, (0.032, 0.175, -0.205))
        soft(p, (-0.095, -0.052, -0.075), (0.095, 0.075, -0.020), 0.006, "plastic", dark)
        # The upper part slopes back from the lens
        ring = lambda s, w, d0, d1, zz: raise_(oblong(-w, d0, w, d1, 0.012, 4), zz)
        loops(p, [ring(0, 0.092, -0.046, 0.072, -0.021), ring(0, 0.092, -0.044, 0.070, 0.020), ring(0, 0.088, -0.034, 0.052, 0.052), ring(0, 0.080, -0.024, 0.040, 0.060)], "plastic", grey, cap=True)
        quad(p, -0.082, -0.050, 0.082, -0.038, "plastic", srgb("#0c0c0e", "plastic"), -0.0526)  # the slot
        quad(p, -0.070, -0.066, 0.070, -0.060, "chrome", STEEL, -0.0524)
        with at(p, (-0.028, -0.040, 0.012), pitch=90):
            p.lathe([(0.036, 0.0), (0.036, 0.010), (0.033, 0.014), (0.028, 0.0145), (0.026, 0.011), (0.021, 0.007), (0.0005, 0.0095)], "plastic", 32, tint=dark)
            p.lathe([(0.0205, 0.0075), (0.012, 0.0105), (0.0005, 0.0115)], "glass_dark", 24)
        for dx, dz, r in ((0.052, 0.014, 0.0125), (0.052, 0.040, 0.007)):
            with at(p, (dx, -0.036, dz), pitch=90):
                p.lathe([(r + 0.002, 0.0), (r + 0.0018, 0.004), (r, 0.005), (0.0005, 0.0045)], "glass_dark", 20)
        p.bevel_box((-0.088, -0.0475, -0.012), (-0.072, -0.040, 0.004), 0.002, "plastic", srgb("#a82420", "plastic"))
        # Its back, which is what one sees first: a window to look through, a counter that stands at one, a strap that hangs
        soft(p, (0.018, 0.045, 0.018), (0.062, 0.072, 0.050), 0.003, "plastic", dark)
        quad(p, -0.056, 0.024, -0.024, 0.044, "glass_dark", y=0.0)  # turned to the back below
        p.faces[-1], p.uvs[-1], p.tints[-1] = p.faces[-1][::-1], p.uvs[-1][::-1], p.tints[-1][::-1]
        p.verts[-1] = p.verts[-1] + (p.world((0, 0.0726, 0)) - p.world((0, 0, 0)))
        soft(p, (-0.060, 0.070, -0.012), (-0.034, 0.0725, 0.006), 0.001, "paper", (0.95, 0.93, 0.84, 0), "f")
        strap = bend([(-0.094, 0.0, 0.030), (-0.104, 0.02, -0.02), (-0.112, 0.045, -0.14), (-0.085, 0.075, -0.235), (-0.030, 0.090, -0.225), (0.010, 0.082, -0.13), (0.050, 0.076, -0.05), (0.094, 0.02, 0.028)], 4)
        band(p, strap, np.tile((0.0, 0.0065, 0.0), (len(strap), 1)), srgb("#2a2a2e", "cloth_plain"), srgb("#2a2a2e", "cloth_plain"))
        # The flash bar, plugged in on top; the page lights it with `party_flash`
        soft(p, (-0.080, -0.026, 0.060), (0.080, -0.006, 0.070), 0.002, "plastic", dark, "b")
        soft(p, (-0.088, -0.024, 0.070), (0.088, -0.004, 0.118), 0.003, "plastic", srgb("#c8c6be", "plastic"))
        for i in range(5):
            cx = -0.068 + 0.034 * i
            spent = i < 2
            ring2 = [(cx - 0.0145, 0.075), (cx + 0.0145, 0.075), (cx + 0.0145, 0.113), (cx - 0.0145, 0.113)]
            p.poly([(u, -0.0243, v) for u, v in ring2], "chrome", dim(STEEL, 0.45 if spent else 1.1))
            with at(p, (cx, -0.0245, 0.094), pitch=90):
                p.lathe([(0.0075, 0.0), (0.0068, 0.003), (0.004, 0.0055), (0.0005, 0.0062)], "glaze", 12, tint=srgb("#5a5450" if spent else "#c4d0e0", "glaze"))
    a.sound("timer", (x, y, z))


def blink(a: Asset) -> None:
    """The self-timer's lamp, lit; it blinks until the flash."""
    p = a.near
    x, y, z = CAMERA
    with at(p, (x, y, z), 90), at(p, (0.052, -0.0415, 0.040), pitch=90):
        p.lathe([(0.0062, 0.0), (0.0055, 0.0016), (0.0005, 0.0026)], "lit", 16, tint=glow("#ff2a14", 6))
    c = (x + 0.0428, y + 0.052, z + 0.040 + UP)
    a.piece("timer", (c[0] - 0.0016, c[1] - 0.0068, c[2] - 0.0068), (c[0] + 0.0020, c[1] + 0.0068, c[2] + 0.0068), "blinks", when="flash")


def photo_lamp(a: Asset) -> None:
    """A tin reflector as large as a bowl on a stand with thin legs, borrowed from the church's play; it is what makes this room the brightest in the house, and it throws every chair on the canvas."""
    p = a.near
    x, y, top = 2.52, 4.95, 1.98
    tripod(p, x, y, top + 0.12, 0.30, 20, "metal", srgb("#4a4a4c", "metal"))
    a.solid_circle((x, y), 0.13)
    aim = np.array((4.35, 5.72, 0.75)) - (x, y, top)
    with aimed(p, (x, y, top), tuple(aim)):
        p.lathe([(0.0005, -0.075), (0.022, -0.074), (0.026, -0.066), (0.026, -0.022), (0.032, -0.012), (0.062, 0.022), (0.104, 0.082), (0.134, 0.150), (0.139, 0.153), (0.1375, 0.1555), (0.1325, 0.1515)], "metal", 40, tint=srgb("#9a9a96", "metal"))
        hot = np.array([(1, 0.80, 0.52, k) for k in np.repeat((0.05, 0.10, 0.22, 0.45, 0.6), 41)])
        p.lathe([(0.1325, 0.1515), (0.102, 0.083), (0.060, 0.024), (0.030, -0.009), (0.0005, -0.012)], "lit", 40, tint=hot)  # type: ignore[arg-type]
        p.lathe([(0.0135, -0.010), (0.016, 0.012), (0.030, 0.040), (0.0335, 0.060), (0.028, 0.082), (0.012, 0.094), (0.0005, 0.096)], "lit", 22, tint=glow("#ffe6b8", 8))
        p.tube([(0, -0.02, -0.05), (0, -0.05, -0.06), (0, -0.075, -0.045)], 0.008, "metal", 10, srgb("#4a4a4c", "metal"))
    way = aim / np.linalg.norm(aim)
    a.lamp("ceiling", tuple(np.array((x, y, top)) + way * 0.075), 0.95, size=0.05, room="picture")
    outlet(p, "S", 2.05, 4.50)
    with on(p, "S", 2.05, 4.50, 0.3):
        q = plugged(p)
    flex(p, [(x - 0.03, y - 0.02, top - 0.10), (x - 0.03, y - 0.05, 1.2), (x - 0.06, y - 0.10, 0.25), (x - 0.10, y - 0.15, 0.02), (x - 0.22, y - 0.20, 0.006), (x - 0.33, y - 0.24, 0.02), q], sides=8)


# --- The seats, and who sits on them
def seats(a: Asset) -> None:
    p = a.near
    own = np.random.default_rng(14)
    lies = {"candles": (0.0, -0.03), "dinner": (0.02, -0.02), "grandmother": (0.0, 0.0), "dark": (0.03, -0.02), "couple": (-0.02, -0.02), "show": (0.0, 0.0), "engineer": (0.0, 0.0), "icicles": (0.0, -0.04), "party": (0.02, 0.0), "kids": (0.0, 0.0), "den": (0.0, -0.10), "blue": (0.0, 0.0), "ladder": (0.0, 0.10)}
    for k, (house, (draw, x, y, turn, high)) in enumerate(SEATS.items()):
        with at(p, (x, y, 0), -90 + turn):
            draw(p)  # type: ignore[operator]
            if house and house != "show":
                with at(p, (*lies[house], high), float(own.uniform(0, 360))):
                    crown(p, house, r=0.088 if house != "kids" else 0.076, seed=k)
            r = {"den": 0.30, "candles": 0.20, "show": 0.24}.get(house, 0.19 if house != "kids" else 0.13)
            if house == "ladder":
                a.solid_box(-0.19, -0.20, 0.19, 0.19)
            elif house in ("den", "engineer", "blue"):
                a.solid_circle((0, 0), r)
            else:
                a.solid_box(-r, -r, r, r)
        c, s = math.cos(math.radians(turn - 90)), math.sin(math.radians(turn - 90))
        if house not in ("dark", "grandmother"):  # a glass by each foot; those two are not here tonight
            u, v = 0.27, -0.16 + 0.05 * (k % 3)
            if house in ("party", ""):
                u = -0.27
            q = (x + u * c - v * s, y + u * s + v * c)
            if 4.62 < q[1] < 7.1:
                with at(p, (*q, 0.0012), 37 * k):
                    glass(p, ("rocks", "tall", "wine", "coupe")[k % 4], house, (0.2, 0.5, 0.75, 0.1)[k % 4] if house else 0.85, ("punch", "whisky", "wine", "ginger")[k % 4] if house else "nog", seed=k)
    lit_snowman(a)


def lit_snowman(a: Asset) -> None:
    """Knee high, of blown plastic, a bulb in him, from the collection of the man with too many figures: he has a seat of his own and a crown like everybody else."""
    p = a.near
    _, x, y, turn, high = SEATS["show"]
    with at(p, (x, y, high - 0.008), -90 + turn):
        prof = [(0.0005, 0.0), (0.070, 0.0), (0.082, 0.010), (0.098, 0.050), (0.102, 0.090), (0.092, 0.135), (0.070, 0.165), (0.062, 0.176), (0.074, 0.196), (0.080, 0.226), (0.074, 0.258), (0.055, 0.282), (0.044, 0.290), (0.050, 0.300), (0.056, 0.322), (0.050, 0.348), (0.030, 0.366), (0.0005, 0.372)]
        n = 22
        warm = [0.10, 0.12, 0.16, 0.24, 0.30, 0.26, 0.17, 0.13, 0.18, 0.24, 0.20, 0.13, 0.10, 0.12, 0.16, 0.13, 0.08, 0.06]
        ink_ = np.array([(1.0, 0.72 + 0.1 * k, 0.42 + 0.2 * k, k * 0.32) for k in np.repeat(warm, n + 1)])
        p.lathe(prof, "lit", n, tint=ink_)  # type: ignore[arg-type]
        coal, red = srgb("#141416", "plastic"), srgb("#b02020", "plastic")
        for dx, z, r, y0 in ((-0.019, 0.336, 0.0055, 0.0535), (0.019, 0.336, 0.0055, 0.0535), (0, 0.236, 0.0065, 0.0798), (0, 0.206, 0.0065, 0.0775), (0, 0.105, 0.0075, 0.1012)):
            ball(p, (dx, -math.sqrt(max(y0**2 - dx**2, 0)) - 0.0008, z), r, "plastic", coal, 12, 7)
        for i in range(7):
            t = (i - 3) * 0.21
            ball(p, (0.0525 * math.sin(t), -0.0525 * math.cos(t) - 0.0006, 0.3085 + 0.011 * (t / 0.63) ** 2), 0.0034, "plastic", coal, 9, 5)
        with aimed(p, (0, -0.0535, 0.3235), (0.05, -1, -0.12)):
            p.lathe([(0.0070, -0.002), (0.0058, 0.010), (0.0030, 0.030), (0.0005, 0.038)], "plastic", 12, tint=srgb("#d8641c", "plastic"))
        p.lathe([(0.0480, 0.282), (0.0560, 0.286), (0.0585, 0.293), (0.0540, 0.300), (0.0470, 0.300)], "plastic", n, tint=red)  # a scarf, moulded on
        with at(p, (0.030, -0.0515, 0.289), roll=9):
            p.bevel_box((-0.0125, -0.012, -0.085), (0.0125, 0.0, 0.0), 0.004, "plastic", red)
        for s in (-1, 1):  # arms, moulded on as well
            p.tube(bend([(s * 0.070, -0.010, 0.255), (s * 0.090, -0.040, 0.225), (s * 0.072, -0.072, 0.200), (s * 0.048, -0.086, 0.206)], 4), 0.0135, "lit", 12, (1.0, 0.76, 0.46, 0.05))
        with at(p, (0.002, 0, 0.352), 20, roll=5):
            crown(p, "show", r=0.060, tall=0.066, seed=6, squash=1.0)
        q = p.world((0.0, 0.088, 0.03))
        a.lamp("figure", (0, -0.02, 0.20), 0.05, (1, 0.55, 0.24), 0.07, "picture")
    outlet(p, "S", 4.62, 4.50)
    with on(p, "S", 4.62, 4.50, 0.3):
        w = plugged(p, hue="#1d3a26")
    flex(p, [q, (x + 0.28, y + 0.02, 0.36), (x + 0.33, y - 0.06, 0.10), (x + 0.36, y - 0.22, 0.006), (4.52, 4.66, 0.006), (4.60, 4.56, 0.05), w], "#1d3a26", sides=8)


def your_crown(a: Asset) -> None:
    """White, on the fourteenth seat. With the flash it is gone."""
    if "PARTY_FLASHED" in os.environ:  # for the picture the camera takes
        return
    p = a.near
    _, x, y, turn, high = SEATS[""]
    with at(p, (x, y, high), -90 + turn), at(p, (0, -0.01, 0.001), 12):
        crown(p, "", seed=14)
    a.piece("crown", (x - 0.115, y - 0.115, high + UP), (x + 0.115, y + 0.115, high + UP + 0.12), "goes", when="flash")


STUMP = (-1.20, 11.60, -0.052 + 0.4365)
"""The free seat by the fire (tools/backs/party.json, back_party_stump), and how high its top lies over the snow the house stands on; so in the asset's axes, not over the floor."""


def by_the_fire(a: Asset) -> None:
    """With the flash the white crown lies out there, on the one seat nobody had taken, and beside it stands a mug with a white ribbon, full, steaming."""
    p = a.near
    x, y, z = STUMP
    with at(p, (x, y, z - UP), 40):
        crown(p, "", seed=14)
    a.piece("crown_fire", (x - 0.115, y - 0.115, z - 0.0012), (x + 0.115, y + 0.115, z + 0.12), "comes", when="flash")
    u, v, w = x + 0.37, y - 0.18, z - 0.4365 + 0.0245  # on the clean board
    with at(p, (u, v, w - UP), 200):
        cup(p, (0.95, 0.93, 0.88, 0), 0.041, 0.088, "#3a2014", 0.84)
        tied(p, 0.0412, 0.036, "", 3)
    a.piece("mug_fire", (u - 0.09, v - 0.09, w - 0.001), (u + 0.09, v + 0.09, w + 0.11), "comes", when="flash")
    STEAM.append([round(u, 3), round(v, 3), round(w + 0.075, 3)])


STEAM: list = []

# --- The table with the pictures
def instant(p: Mesh, what: str, x: float, y: float, z: float, turn: float, curl: float = 0.004) -> None:
    """One instant picture lying face up, 88 by 107 mm, its corners standing up a little."""
    from prints import covered
    with at(p, (x, y, z), turn):
        w, h = 0.088, 0.107
        lie = lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * h, 0.0008 + curl * (np.abs(2 * u - 1) ** 2.2) * 0.6 + curl * (np.abs(2 * v - 1) ** 2.5) * 0.5]
        covered(p, "snaps", what, w, h, lie, 4, 4)
        p.grid(lambda u, v: lie(1 - u, v) - (0, 0, 0.0007), 4, 4, "paper", srgb("#1c1c1e", "paper"))


PICTURES = ("party_t1", "party_t2", "party_t3")
"""The evening's first three: they sit down, they laugh, they get up and go, to the left, out of the picture."""


def picture_table(a: Asset) -> None:
    p = a.near
    x, y, z = TABLE
    with at(p, (x, y, 0)):
        table(p, 0.52, 0.42, z, "walnut", shelf=True)
        a.solid_box(-0.24, -0.19, 0.24, 0.19)
    for k, (dx, dy, t) in enumerate(((0.045, 0.085, 6), (0.135, 0.045, -11), (0.17, -0.075, 17))):
        instant(p, PICTURES[k], x + dx, y + dy, z + 0.0006 + 0.0012 * k, t)
    with at(p, (x - 0.15, y + 0.12, z)):
        glass(p, "sherry", "candles", 0.45, "sherry", seed=2)
    with at(p, (x - 0.07, y + 0.145, z), 50):
        glass(p, "sherry", "candles", 0.2, "sherry", seed=9)
    with at(p, (x + 0.02, y + 0.02, 0.17)):  # its shelf: boxes of film, bars of bulbs, spent
        for i, (u, v, t, dye) in enumerate(((-0.12, 0.0, 4, "#d8d0b8"), (-0.115, 0.005, -6, "#c8602a"), (0.05, 0.03, 12, "#d8d0b8"))):
            with at(p, (u, v, 0.028 * (i % 2)), t):
                soft(p, (-0.055, -0.05, 0), (0.055, 0.05, 0.027), 0.0015, "paper", ink(dye), "b")
                quad(p, -0.05, 0.004, 0.05, 0.012, "paper", ink("#2a5a9a"), -0.0506)
        with at(p, (0.12, -0.05, 0.0), 70):
            p.bevel_box((-0.088, -0.01, 0), (0.088, 0.01, 0.048), 0.003, "plastic", srgb("#8a867e", "plastic"))


def pin_up(a: Asset) -> None:
    """Over the small table, on a hook in the wall: a lamp of the fifties with a brass arm and a pleated shade, its flex straight down."""
    p = a.near
    x, z = 1.30, 1.42
    with on(p, "N", x, Y1, z):
        p.bevel_box((-0.026, -0.010, -0.075), (0.026, 0.001, 0.055), 0.004, "chrome", BRASS)
        p.tube(bend([(0, -0.008, -0.03), (0, -0.05, -0.055), (0, -0.11, -0.045), (0, -0.135, 0.0)], 4), 0.0052, "chrome", 10, BRASS, caps=False)
        with at(p, (0, -0.135, 0.0)):
            p.lathe([(0.0005, -0.006), (0.012, -0.004), (0.016, 0.004), (0.011, 0.014), (0.011, 0.045), (0.0005, 0.046)], "chrome", 16, tint=BRASS)
            shade(p, 0.012, 0.105, 0.058, 0.135, "#ffc478", 1.3, pleats=20, bulb=0.4)
            a.lamp("table", (0, 0, 0.07), 0.12, size=0.03, room="picture")
        q = p.world((0.0, -0.006, -0.075))
    outlet(p, "N", x, Y1, 0.86)
    with on(p, "N", x, Y1, 0.86):
        w = plugged(p, lower=False, hue="#5a4630", turn=1)
    flex(p, [w, (x + 0.004, Y1 - 0.012, 1.05), (x + 0.006, Y1 - 0.008, 1.22), q], "#5a4630", sides=7)


def new_picture(a: Asset) -> None:
    """The one the camera has just let go of, still coming up: the seats, and on the last of them no crown."""
    instant(a.near, "party_new", *NEW, curl=0.007)
    x, y, z, _ = NEW
    a.piece("photo", (x - 0.0575, y - 0.0645, z - 0.001 + UP), (x + 0.0575, y + 0.0645, z + 0.02 + UP), "comes", when="flash")


# --- Behind the canvas, and round it
def backstage(a: Asset) -> None:
    """A way as wide as a person between raw cloth and the wall: what nineteen pictures needed and nobody threw away."""
    p = a.near
    wall_ = 6.30
    with on(p, "E", wall_, 5.62, 1.72):  # a board with hooks, things on it
        p.bevel_box((-0.62, -0.02, -0.045), (0.62, 0.001, 0.045), 0.004, "oak", (0.42, 0.42, 0.42, 0.08))
        for i in range(5):
            u = -0.5 + 0.25 * i
            p.tube(bend([(u, -0.02, 0.0), (u, -0.045, -0.008), (u, -0.058, 0.006), (u, -0.060, 0.026)], 3), 0.0035, "chrome", 8, BRASS)
        with rounder(p, 12), at(p, (-0.5, -0.062, 0.02)):  # the red coat, moth-eaten since 1981
            garment(p, 0.46, 0.78, srgb("#8e1c20", "wool"), np.random.default_rng(2), "wool", 0.5, 0.06)
            for q in (-1, 1):
                p.tube([(q * 0.235, -0.02, -0.66), (q * 0.262, -0.022, -0.65)], 0.040, "wool", 14, (0.92, 0.9, 0.85, 0))
            p.tube([(-0.25, -0.03, -0.875), (0.0, -0.052, -0.88), (0.25, -0.03, -0.875)], 0.032, "wool", 12, (0.92, 0.9, 0.85, 0))
        wings(p)
        with at(p, (0.5, -0.064, 0.03), roll=8):  # a staff, a crook of cane, hangs by its bend
            p.tube(bend([(0.07, 0, -0.03), (0.065, 0, 0.03), (0.0, 0, 0.055), (-0.055, 0, 0.02), (-0.06, 0, -0.10), (-0.05, 0, -0.55), (-0.045, 0, -1.18)], 5), 0.0105, "oak", 12, (0.5, 0.45, 0.36, 0.1))
    for i, (y, t) in enumerate(((4.78, 0), (4.95, 0), (5.10, 0))):  # his pots, dry: three blues
        with at(p, (6.19, y, 0)):
            p.lathe([(0.050, 0.0), (0.052, 0.003), (0.0515, 0.118), (0.0540, 0.121), (0.0540, 0.125), (0.0480, 0.125), (0.0475, 0.05 + 0.02 * i), (0.0005, 0.048 + 0.02 * i)], "metal", 28, tint=srgb("#97968f", "metal"))
            p.lathe([(0.0472, 0.052 + 0.02 * i), (0.040, 0.0495 + 0.02 * i), (0.0005, 0.049 + 0.02 * i)], "enamel", 28, tint=srgb(("#1c2f5c", "#7a86a0", "#e2e8f2")[i], "enamel"))
            o = [(0.0525 * math.cos(q), 0.0525 * math.sin(q)) for q in np.linspace(3.4, 4.1, 7)]
            v = np.array([(u, w, 0.124) for u, w in o] + [(u, w, 0.045 + 0.03 * math.sin(k * 2.1)) for k, (u, w) in enumerate(o)])
            p.add(v, [(k, 7 + k, 8 + k, k + 1) for k in range(6)], "enamel", srgb(("#1c2f5c", "#7a86a0", "#e2e8f2")[i], "enamel"), smooth=True)
    with at(p, (6.18, 4.95, 0.1262), 80):  # the brush laid across two of them
        p.tube([(-0.13, 0, 0.007), (-0.03, 0, 0.007), (0.02, 0, 0.007)], [0.004, 0.0075, 0.006], "enamel", 12, srgb("#a83028", "enamel"))
        p.tube([(0.02, 0, 0.007), (0.055, 0, 0.007)], [0.0075, 0.0085], "chrome", 12, STEEL)
        p.tube([(0.055, 0, 0.007), (0.085, 0, 0.0065), (0.108, 0, 0.006)], [0.0085, 0.0095, 0.004], "wool", 12, srgb("#24324e", "wool"))
    with at(p, (6.10, 6.62, 0), -84):
        carton(p, 0.42, 0.30, 0.27, open_=0.07)
        with at(p, (0, -0.1506, 0.13)):
            write(p, "CROWNS", 0, 0, 0.055, ink("#1b1a1c"), -0.0006, 0.16, 0.06, middle=True)
        for i, h in enumerate(("kids", "couple", "blue", "den", "show")):
            with at(p, (-0.13 + 0.065 * i, 0.03 * math.sin(i * 2), 0.215), 50 * i, 58, 10 * i):
                crown(p, h, seed=60 + i, r=0.08, squash=0.45)
        a.solid_box(-0.21, -0.15, 0.21, 0.15)


def wings(p: Mesh) -> None:
    """An angel's, of coat-hanger wire and an old net curtain."""
    wire, net = srgb("#8c8c88", "metal"), (0.92, 0.9, 0.84, 0)
    for s in (-1, 1):
        o = bend([(0, -0.064, 0.02), (s * 0.05, -0.075, 0.09), (s * 0.13, -0.085, 0.10), (s * 0.20, -0.08, 0.02), (s * 0.19, -0.07, -0.16), (s * 0.12, -0.06, -0.33), (s * 0.05, -0.055, -0.22), (0, -0.060, -0.05)], 4)
        p.tube(o, 0.0022, "metal", 7, wire, caps=False)
        c = o.mean(0) + (0, -0.012, 0)
        v = np.vstack([[c], o])
        f = [(0, 1 + i, 2 + i) for i in range(len(o) - 1)]
        from pathings import both_sides
        both_sides(p, v, f if s < 0 else [q[::-1] for q in f], "curtain", net)
        for k in (8, 14, 20):
            p.tube([o[0], (o[0] + o[k]) / 2 - (0, 0.008, 0), o[k]], 0.0014, "metal", 6, wire, caps=False)


def marks(p: Mesh) -> None:
    """Strips of tape on the carpet, from other years and this one: where the front feet go, and a cross for the tripod."""
    t = srgb("#d8cfae", "paper")
    for k, (x, y, turn, long) in enumerate(((3.90, 4.62, 0, 0.09), (3.90, 5.06, 3, 0.08), (3.89, 5.60, -4, 0.1), (3.92, 6.08, 2, 0.08), (3.91, 6.52, 5, 0.09), (4.58, 5.10, 90, 0.08), (4.60, 5.62, 86, 0.08), (3.22, 5.50, 8, 0.10), (3.20, 5.98, -6, 0.08))):
        with at(p, (x, y, 0.0016), turn):
            level(p, -0.012, -long, 0.012, long * 0.3, 0.00002 * k, "paper", dim(t, 0.8 + 0.2 * (k % 2)))
    for turn in (45, -45):
        with at(p, (CAMERA[0], CAMERA[1], 0.0016 + 0.0004 * (turn > 0)), turn):
            level(p, -0.011, -0.10, 0.011, 0.10, 0, "paper", t)


def picture(a: Asset) -> None:
    p = a.near
    canvas(a)
    seats(a)
    your_crown(a)
    by_the_fire(a)
    camera(a)
    blink(a)
    # Whoever runs down the hall and out at the back has it behind him as well
    a.deed("flash", (-1.45, 4.50, 6.30, 7.62), on="leave", flash=((FLASH[0], FLASH[1], FLASH[2] + UP), (4.4, 5.7, 0.8 + UP), (1.7, 6.1, 1.5 + UP), (-1.4, 6.3, 1.05 + UP)))  # and out through the wide opening onto the hall's wall: one is there when it goes off
    photo_lamp(a)
    picture_table(a)
    new_picture(a)
    pin_up(a)
    backstage(a)
    marks(p)
    with at(p, (3.40, Y1 - 0.115, 0)):  # the low window: curtains of the same gold as next door, drawn aside: from the fire one sees the seats
        for x0, x1, seed in ((-1.36, -0.98, 5), (0.98, 1.36, 6)):
            drawn_back(p, x0, x1, 0.05, 2.12, srgb("#8a7a56", "curtain"), seed=seed, folds=5, full=2.2, tied=None)
        p.tube([(-1.44, 0, 2.135), (1.44, 0, 2.135)], 0.0105, "chrome", 12, BRASS)
        for s in (-1, 1):
            ball(p, (s * 1.455, 0, 2.135), 0.019, "chrome", BRASS, 16, 10)
            p.tube([(s * 1.41, 0, 2.135), (s * 1.41, 0.115, 2.135)], 0.0055, "chrome", 8, BRASS)
    napkin(p, 2.95, 6.20, 0.0012, 0.19, "#c4161c", 5, 60)
    for x, y in ((2.86, 5.02), (2.70, 5.25)):
        disc(p, (x, y, 0.0015), 0.012, "paper", ink("#d8a42c"), 10)
    switch(p, "W", 1.05, 7.08, 1, (1,))
    outlet(p, "N", 5.6, Y1)
    register(p, "N", 3.40, Y1, 0.34)



