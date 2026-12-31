"""The landing: a window with its candle, and before it a brass spyglass on three legs, at the height of somebody not tall. Dust lies on the little table beside it and in the open case; none on the glass. At the head of the stairs hangs a frame with no
picture in it, and its lamp is on."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from caplan import CEIL_UP, LEFT, SIDE, Y0
from casmall import (
    LACE,
    curtains,
    electric_candle,
    his,
)
from cawalls import BRASS_C
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import woven
from prints import framed, moulding
from small import aimed, cable, plugged
from things import at, chair, dim, glow, lean, level, quad, rounded
from walls import on, outlet, switch

NORTH = 6.10
GLASS = (0.02, 0.98, 1.13)
"""Where the spyglass turns on its head: x, y, height."""
WOOD: Tint = (0.55, 0.48, 0.44, 0.12)


def landing(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    window(a)
    spyglass(a)
    side_table(a)
    empty_frame(a)
    carpet(p)
    switch(p, "E", 1.15, 4.70, 1, (0,))
    with at(p, (0.78, 5.72, 0), 0):  # where one sits down to tie a lace
        with at(p, yaw=8):
            chair(p, "ladder", "walnut", (0.52, 0.45, 0.42, 0.12))
        a.solid_box(-0.20, -0.20, 0.20, 0.20, 0.9)
    for x, name, w in ((-0.02, "botanical", 0.30), (0.52, "map", 0.44)):
        with on(p, "N", x, NORTH, 1.50):
            framed(p, "prints", name, w, None, "walnut", (0.52, 0.45, 0.40, 0.1), 0.020, 0.03)
    woven(p, first)


def window(a: Asset) -> None:
    p, x = a.near, 0.10
    curtains(p, "S", x, Y0, 0.43, 0.75, 2.27, "curtain", LACE, tied=1.32, seed=31, reach=0.10, mm=2.2, full=1.45, cell=0.055)
    outlet(p, "S", x + 0.56, Y0, 0.30)
    with on(p, "S", x + 0.56, Y0, 0.30):
        plugged(p, hue="#d8cfb8")
    electric_candle(a, x - 0.06, Y0 - 0.022, 0.773, [(x + 0.18, Y0 - 0.02, 0.778), (x + 0.38, Y0 + 0.045, 0.782), (x + 0.455, Y0 + 0.074, 0.75), (x + 0.49, Y0 + 0.032, 0.52), (x + 0.545, Y0 + 0.030, 0.36), (x + 0.56, Y0 + 0.026, 0.262)], 177)


def spyglass(a: Asset) -> None:
    """A ship's, three draws, its leather worn; the smallest tube is out and in focus on something no farther than a street."""
    p = a.near
    x, y, h = GLASS
    legs = [(-0.27, 0.17), (0.27, 0.17), (0.0, -0.30)]
    for u, v in legs:
        way = np.array([(x + u * 0.12, y + v * 0.12, h - 0.075), (x + u * 0.55, y + v * 0.55, 0.52), (x + u, y + v, 0.0)])
        p.tube(way, [0.0125, 0.0145, 0.0095], "walnut", 12, WOOD)
        p.tube([way[1] - (way[2] - way[1]) * 0.015, way[1] + (way[2] - way[1]) * 0.03], 0.0175, "chrome", 14, BRASS_C)
        p.tube([way[2] + (way[1] - way[2]) * 0.055, way[2]], [0.0112, 0.0085], "chrome", 12, BRASS_C)
    a.solid_circle((x, y + 0.02), 0.20, h + 0.1)
    with at(p, (x, y, h - 0.10)):  # the head
        p.lathe(lean(rounded([(0.010, 0.0), (0.040, 0.004), (0.044, 0.016), (0.036, 0.026), (0.018, 0.034), (0.013, 0.050), (0.016, 0.062), (0.010, 0.074)], 2)), "chrome", 22, tint=BRASS_C)
    # Its way: out of the window, over the road, a little to the left and down
    way = np.array([0.16, -0.965, -0.20])
    way /= np.linalg.norm(way)
    c = np.array([x, y, h])
    with aimed(p, tuple(c - way * 0.26), tuple(way)):
        brass, leather = BRASS_C, srgb("#5a2c1c", "rubber")
        tube = [  # radius, along, from the eye to the big lens
            ("chrome", brass, [(0.0040, 0.0), (0.0155, 0.0), (0.0170, 0.004), (0.0170, 0.013), (0.0150, 0.017), (0.0135, 0.020), (0.0135, 0.105)]),
            ("chrome", brass, [(0.0135, 0.105), (0.0165, 0.105), (0.0175, 0.108), (0.0175, 0.116), (0.0162, 0.118), (0.0162, 0.205)]),
            ("chrome", brass, [(0.0162, 0.205), (0.0195, 0.205), (0.0205, 0.208), (0.0205, 0.217), (0.0190, 0.219), (0.0190, 0.236), (0.0235, 0.238), (0.0245, 0.242), (0.0245, 0.254), (0.0225, 0.257)]),
            ("rubber", leather, [(0.0225, 0.257), (0.0228, 0.262), (0.0228, 0.505), (0.0225, 0.510)]),
            ("chrome", brass, [(0.0225, 0.510), (0.0245, 0.512), (0.0255, 0.516), (0.0262, 0.560), (0.0275, 0.563), (0.0275, 0.570), (0.0255, 0.572), (0.0240, 0.566)]),
            ("glass_dark", PLAIN, [(0.0240, 0.566), (0.0120, 0.5675), (0.0003, 0.568)]),
        ]
        for mat, tint, prof in tube:
            p.lathe(prof, mat, 28, tint=tint)
        for z in (0.300, 0.455):  # thread sewn round the leather
            q = np.linspace(0, 2 * math.pi, 29)
            p.tube(np.c_[0.0231 * np.cos(q), 0.0231 * np.sin(q), np.full(29, z)], 0.0008, "cloth_plain", 5, srgb("#c8a86a", "cloth_plain"), caps=False)
    # The cradle it lies in
    for s in (-0.05, 0.07):
        q = c + way * s
        p.tube([q - (0.0, 0.0, 0.055), q - (0.0, 0.0, 0.030)], 0.007, "chrome", 10, BRASS_C)
        t = np.linspace(0, 2 * math.pi, 25)
        u, w = np.cross(way, (0, 0, 1.0)), np.cross(np.cross(way, (0, 0, 1.0)), way)
        u, w = u / np.linalg.norm(u), w / np.linalg.norm(w)
        p.tube([q + (u * math.cos(k) + w * math.sin(k)) * 0.0262 for k in t], 0.0030, "chrome", 8, BRASS_C, caps=False)
    q0, q1 = c + way * -0.07 - (0, 0, 0.055), c + way * 0.09 - (0, 0, 0.055)
    p.tube([q0, q1], 0.0068, "chrome", 10, BRASS_C)


def side_table(a: Asset) -> None:
    """Its case, open, lined with blue; the shape it lay in. On the table's top dust, and a clean oblong as large as the case; a card."""
    p, h = a.near, 0.62
    x, y = 0.80, 0.52
    with at(p, (x, y, 0), 90):  # its long side along the wall
        w, d = 0.25, 0.17
        p.bevel_box((-w, -d, h - 0.020), (w, d, h), 0.006, "walnut", WOOD)
        p.box((-w + 0.03, -d + 0.03, h - 0.085), (w - 0.03, d - 0.03, h - 0.020), "walnut", WOOD, skip="bt")
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.lathe(lean(rounded([(0.010, 0), (0.014, 0.01), (0.011, 0.03), (0.015, 0.25), (0.018, 0.44), (0.013, 0.48), (0.017, 0.51), (0.016, h - 0.022)], 2)), "walnut", 14, (sx * (w - 0.045), sy * (d - 0.045), 0), WOOD)
        a.solid_box(-w, -d, w, d, h)
        # Dust, a hair of it, but where the case stood and where a hand has just been
        grey = dim(srgb("#8d857a", "paper"), 0.9)
        clean = (-0.205, -0.055, 0.155, 0.075)
        e = h + 0.0006
        for q in ((-w + 0.008, -d + 0.008, w - 0.008, clean[1]), (-w + 0.008, clean[3], w - 0.008, d - 0.008), (-w + 0.008, clean[1], clean[0], clean[3]), (clean[2], clean[1], w - 0.008, clean[3])):
            level(p, *q, e, "paper", grey)
        with at(p, (0.02, 0.075, h + 0.0012), 11):
            box_(p)
        with at(p, (-0.13, -0.095, h + 0.0014), -8):
            count(p)


def box_(p: Mesh) -> None:
    """The case: a long one, lid back against the wall."""
    w, d, t, tall = 0.215, 0.050, 0.006, 0.050
    lea, blue = srgb("#3a241a", "rubber"), srgb("#2a3a5c", "wool")
    for q in ((-w, -d, w, -d + t), (-w, d - t, w, d), (-w, -d + t, -w + t, d - t), (w - t, -d + t, w, d - t)):
        p.box((q[0], q[1], 0), (q[2], q[3], tall), "rubber", lea, skip="b")
    n = 14
    q = np.linspace(-1, 1, n + 1)
    v = np.array([(x, (d - t) * u, 0.034 - 0.024 * math.sqrt(max(0.0, 1 - (u / 0.62) ** 2)) if abs(u) < 0.62 else 0.034) for x in (-w + t, w - t) for u in q])
    p.add(v, [(i, n + 1 + i, n + 2 + i, i + 1) for i in range(n)], "wool", blue, smooth=True)
    with at(p, (0, d, tall), pitch=104):
        p.box((-w, 0, 0), (w, 2 * d, 0.012), "rubber", lea)
        p.box((-w + t, t, -0.0008), (w - t, 2 * d - t, 0), "wool", dim(blue, 1.1), skip="t")
    for x in (-0.12, 0.12):
        p.bevel_box((x - 0.010, -d - 0.003, tall - 0.016), (x + 0.010, -d + 0.001, tall - 0.002), 0.001, "chrome", BRASS_C)


def count(p: Mesh) -> None:
    """A card: an oval drawn with one line, thirteen short strokes across it, one of them made again beside the first; his pencil."""
    from casmall import PAGE, PENCIL

    p.box((-0.064, -0.045, 0.0), (0.064, 0.045, 0.0006), "trim", PAGE, skip="b")
    t = np.linspace(0, 2 * math.pi, 41)
    f = lambda k, q: (k * 0.046 * math.cos(q), k * 0.028 * math.sin(q), 0.0009)
    for a_, b_ in pairwise(t):
        p.poly([f(0.99, a_), f(1.01, a_), f(1.01, b_), f(0.99, b_)], "paper", PENCIL)
    for k in range(13):
        q = k * 2 * math.pi / 13 + 0.2
        n = np.array([-math.sin(q), math.cos(q)]) * 0.0005
        u, w = np.array(f(0.86, q)[:2]), np.array(f(1.15, q)[:2])
        p.poly([(*(u - n), 0.0011), (*(w - n), 0.0011), (*(w + n), 0.0011), (*(u + n), 0.0011)], "paper", dim(PENCIL, 0.7))
    with at(p, (0, 0, 0.0010), pitch=-90):
        his(p, "23.50", 0.030, -0.041, 0.0062)


def trough(a: Asset, long: float, much: float, room: str, bright: float = 2.4) -> None:
    """A picture lamp on a wall at y 0, its foot 0.03 over the origin: a bow out of the wall, a trough of brass, a tube of light in it. long: half its length. There are two of them in the house."""
    p, z, n = a.near, 0.085, 12
    p.tube([(0, -0.004, 0.030), (0, -0.030, 0.040), (0, -0.075, z), (0, -0.118, z + 0.004)], 0.0055, "chrome", 12, BRASS_C)
    p.tube([(0, -0.002, 0.030), (0, -0.008, 0.030)], 0.022, "chrome", 20, BRASS_C)
    q = np.linspace(-0.15 * math.pi, 1.02 * math.pi, n + 1)
    ring = lambda r, x: [(x, -0.128 - r * math.cos(k), z - 0.004 + r * math.sin(k)) for k in q]
    f = [(i, n + 1 + i, n + 2 + i, i + 1) for i in range(n)]
    p.add(np.array([*ring(0.0235, -long), *ring(0.0235, long)]), f, "chrome", BRASS_C, smooth=True)
    p.add(np.array([*ring(0.0222, -long), *ring(0.0222, long)]), [g[::-1] for g in f], "chrome", dim(BRASS_C, 1.2), smooth=True)
    for x in (-long, long):
        for turn in (-1, 1):
            p.poly([tuple(k) for k in ring(0.0235, x)][::turn], "chrome", BRASS_C)
    p.tube([(-long + 0.02, -0.128, z - 0.006), (long - 0.02, -0.128, z - 0.006)], 0.0085, "lit", 12, glow("#ffd090", bright))
    a.lamp("table", (0, -0.132, z - 0.022), much, room=room, size=0.03)


def empty_frame(a: Asset) -> None:
    """At the head of the stairs, where everybody who climbs them looks: the frame for the year that never came, a clean card in it, a brass lamp over it, lit."""
    p = a.near
    w, h = 0.36, 0.46
    with on(p, "N", (LEFT + SIDE) / 2, NORTH, 1.56):
        moulding(p, w, h, 0.030, 0.024, "walnut", (0.50, 0.43, 0.38, 0.12))
        quad(p, -w / 2 + 0.028, -h / 2 + 0.028, w / 2 - 0.028, h / 2 - 0.028, "trim", srgb("#cdbf9c", "trim"), -0.007)
        v = [(x, -y, z) for q, y in ((0.0, 0.0072), (0.0022, 0.0050)) for x, z in ((-w / 2 + 0.062 + q, -h / 2 + 0.066 + q), (w / 2 - 0.062 - q, -h / 2 + 0.066 + q), (w / 2 - 0.062 - q, h / 2 - 0.062 - q), (-w / 2 + 0.062 + q, h / 2 - 0.062 - q))]
        p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "trim", srgb("#f0e8d4", "trim"))
        quad(p, -w / 2 + 0.0645, -h / 2 + 0.0685, w / 2 - 0.0645, h / 2 - 0.0645, "trim", srgb("#dccfae", "trim"), -0.0080)
        with at(p, (0, 0, h / 2)):
            trough(a, 0.115, 0.055, "landing")
    # Its flex runs down beside the frame and behind the skirting's end to the socket
    x = (LEFT + SIDE) / 2
    outlet(p, "N", x + 0.30, NORTH, 0.30)
    with on(p, "N", x + 0.30, NORTH, 0.30):
        plugged(p, hue="#5a4632")
    top = 1.56 + h / 2 + 0.030
    cable(p, [(x + 0.020, NORTH - 0.006, top), (x + 0.12, NORTH - 0.005, top - 0.015), (x + 0.225, NORTH - 0.005, top - 0.10), (x + 0.240, NORTH - 0.005, 1.0), (x + 0.265, NORTH - 0.006, 0.40), (x + 0.30, NORTH - 0.024, 0.255)], 0.0024, srgb("#5a4632", "plastic"), 6, 3)


def carpet(p: Mesh) -> None:
    """The stairs' runner goes on, over the landing and round to the window; worn there as nowhere else."""
    wine, band, gold = srgb("#5a2a2a", "carpet"), srgb("#3a2428", "carpet"), srgb("#8c7650", "carpet")
    h = 0.0072

    def piece(x0: float, y0: float, x1: float, y1: float, c: Tint, lift: float = 0.0) -> None:
        nx, ny = max(1, round((x1 - x0) / 0.28)), max(1, round((y1 - y0) / 0.40))
        for i in range(nx):
            for j in range(ny):
                q = [(x0 + (x1 - x0) * (i + a_) / nx, y0 + (y1 - y0) * (j + b_) / ny) for a_, b_ in ((0, 0), (1, 0), (1, 1), (0, 1))]
                worn = [0.42 * math.exp(-(((x - 0.05) / 0.30) ** 2 + ((y - 1.7) / 0.35) ** 2)) + 0.22 * math.exp(-(((x - 0.25) / 0.2) ** 2)) for x, y in q]
                p.add(np.array([(x, y, h + lift) for x, y in q]), [range(4)], "carpet", np.array([(*(c[k] * (1 + (0.55, 0.62, 0.6)[k] * w) for k in range(3)), 0.3 * w) for w in worn]))

    # In three pieces, sewn: across the head of the stairs, the corner, along the well to the window
    piece(-0.16, 1.55, 0.66, 5.15, band)
    piece(LEFT + 0.14, 5.15, 0.66, 6.0, band)
    piece(-0.10, 1.61, 0.60, 5.21, wine, 0.0004)
    piece(LEFT + 0.20, 5.21, 0.60, 5.94, wine, 0.0004)
    for q in ((-0.105, 1.605, -0.090, 5.21), (0.590, 1.605, 0.605, 5.945), (-0.09, 1.605, 0.59, 1.62), (LEFT + 0.195, 5.93, 0.59, 5.945), (LEFT + 0.195, 5.205, -0.105, 5.22), (LEFT + 0.195, 5.22, LEFT + 0.21, 5.93)):
        level(p, *q, h + 0.0008, "carpet", gold)
    for (x0, y0), (x1, y1) in (((-0.16, 1.55), (0.66, 1.55)), ((0.66, 1.55), (0.66, 6.0)), ((0.66, 6.0), (LEFT + 0.14, 6.0)), ((LEFT + 0.14, 6.0), (LEFT + 0.14, 5.15)), ((-0.16, 5.15), (-0.16, 1.55))):
        p.poly([(x0, y0, 0.0004), (x1, y1, 0.0004), (x1, y1, h), (x0, y0, h)], "carpet", band)


__all__ = ["CEIL_UP", "landing", "trough"]
