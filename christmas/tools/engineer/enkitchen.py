"""The kitchen, where the line has its other end: a shelf over the table on which the wagons stop. Two people eat here, one after the other. She has left his supper between two plates; he has begun to lay her breakfast; the dough for the morning stands
under its cloth. What comes in by the front door is his, what goes out by the back door hers."""

from __future__ import annotations

import math

import numpy as np
from bliving import saucepan
from encars import boxcar, gondola
from endeeds import piece
from enline import (
    BED,
    BRASS,
    IRON,
    WOOD,
    board,
    bracket,
    fork,
    rails,
    reach,
    stretch,
)
from enliving import clock
from enpost import afterwards, breakfast_egg, on_her_plate, star_load
from enplan import HOLES, LOW_, X1, Y1
from forms import bend, cling, loops, mark, oblong, raise_, soft, throw
from forms import hung as let_hang
from gcloth import hung_up, panel
from gkitchen import cookie, cup, kettle, plate, saucer
from kit import Asset, Mesh, Tint, srgb
from nineties import tape_player
from small import blob, cable, flatly, spill
from things import at, ball, dim, disc, grained, level, puff, quad, star
from walls import on

CHINA: Tint = (0.60, 0.59, 0.55, 0)
RIM = srgb("#2f5a44", "glaze")
"""The railway's dining car had it so: a green line. She buys them back, plate by plate, at sales."""
FLOUR: Tint = (0.62, 0.61, 0.57, 0)
STEAM: list[list[float]] = []


# --- Where the wagons stop
def shelf(a: Asset) -> None:
    """The line comes through the wall at the left, runs along over the table, and goes back through it at a slant; nearer to the room a siding for whatever is to be taken off."""
    p = a.near
    out, back = reach("street", 1, 5.3, 0), reach("street", 1, 5.3, -1)
    q = stretch("street", out - 0.08, back + 0.12)
    z = LOW_ - BED
    o = [(2.72, 5.30), (5.02, 5.30), (5.02, 5.42), (4.72, 5.72), (4.60, 5.765), (3.02, 5.765), (2.80, 5.68), (2.72, 5.48)]
    n = len(o)
    p.poly([(x, y, z) for x, y in o], "oak", WOOD)
    p.poly([(x, y, z - 0.02) for x, y in o][::-1], "oak", dim(WOOD, 0.8))
    p.add(np.array([(x, y, k) for k in (z - 0.02, z) for x, y in o]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(1, n)], "oak", WOOD)
    for x in (2.98, 3.70, 4.46):
        bracket(p, "S", x, 5.3, z - 0.02, 0.36)
    rails(p, q, 0.0235, 21)
    s = np.linspace(0, 1, 9)  # the siding leaves the line by the left bend
    ease = s * s * (3 - 2 * s)
    turn = np.c_[3.30 + 0.34 * s, 5.62 + 0.085 * ease, np.full(9, LOW_)]
    side = np.vstack([turn, np.c_[np.linspace(3.70, 4.44, 6), np.full(6, 5.705), np.full(6, LOW_)]])
    rails(p, side, 0.0235, 22)
    fork(p, (3.30, 5.62, LOW_), 0)
    with at(p, (4.452, 5.705, z)):  # a bumper of two bits of rail and a sleeper, a red lens on it
        for k in (-1, 1):
            p.tube([(-0.028, k * 0.011, 0.004), (0.004, k * 0.011, 0.024), (0.006, k * 0.011, 0.0)], 0.0016, "metal", 6, IRON, caps=False)
        p.box((-0.002, -0.022, 0.016), (0.005, 0.022, 0.026), "wood_raw", srgb("#8a2a22", "wood_raw"))

    def sent(m: Mesh) -> None:
        """What she put on it before she went up: a star, and a slip folded once."""
        with piece(a, "star", "goes", "snack"):  # what is for him goes when one leaves the kitchen, and is on his bench before one gets there (enpost.py)
            with at(m, yaw=180):  # its red side to the room
                star_load(m)
    for x, car in ((4.352, lambda m: boxcar(m, srgb("#3a5a48", "paint"))), (4.190, lambda m: gondola(m, load=sent))):
        with at(p, (x, 5.705, LOW_)):
            car(p)


# --- The table
def bentwood(p: Mesh) -> None:
    """From the station's waiting room: beech bent in steam, a seat of pressed plywood with a star of holes in it. One sits facing -y."""
    wood: Tint = (0.24, 0.20, 0.18, 0.08)
    t = np.linspace(0, 2 * math.pi, 29)
    p.tube(np.c_[0.200 * np.cos(t), 0.200 * np.sin(t), np.full(29, 0.446)], 0.0155, "oak", 10, wood, caps=False)
    p.lathe([(0.0004, 0.4555), (0.12, 0.4535), (0.185, 0.458), (0.194, 0.462), (0.196, 0.456)][::-1], "oak", 28, tint=dim(wood, 1.35))
    p.lathe([(0.19, 0.440), (0.0004, 0.446)][::1], "oak", 24, tint=dim(wood, 0.7))
    for i in range(8):
        q = i * math.pi / 4
        for r in (0.035, 0.062, 0.088):
            disc(p, (r * math.cos(q), r * math.sin(q), 0.4562 + 0.0002 * r), 0.0042, "rubber", (0.3, 0.3, 0.3, 0), 8)
    p.tube(np.c_[0.158 * np.cos(t), 0.158 * np.sin(t), np.full(29, 0.215)], 0.0085, "oak", 8, wood, caps=False)
    for s in (-1, 1):
        p.tube(bend([(s * 0.172, -0.190, 0), (s * 0.160, -0.170, 0.12), (s * 0.150, -0.138, 0.32), (s * 0.145, -0.128, 0.44)], 3), [0.0105] * 3 + [0.0125] * 4 + [0.0145] * 3, "oak", 10, wood)
    back = [(-0.165, 0.215, 0), (-0.158, 0.185, 0.16), (-0.155, 0.150, 0.42), (-0.172, 0.178, 0.62), (-0.158, 0.225, 0.80), (-0.09, 0.262, 0.895), (0, 0.272, 0.915), (0.09, 0.262, 0.895), (0.158, 0.225, 0.80), (0.172, 0.178, 0.62), (0.155, 0.150, 0.42), (0.158, 0.185, 0.16), (0.165, 0.215, 0)]
    p.tube(bend(back, 3), 0.0135, "oak", 9, wood)
    inner = [(-0.080, 0.170, 0.45), (-0.100, 0.180, 0.60), (-0.088, 0.214, 0.74), (0, 0.242, 0.815), (0.088, 0.214, 0.74), (0.100, 0.180, 0.60), (0.080, 0.170, 0.45)]
    p.tube(bend(inner, 3), 0.0095, "oak", 8, wood, caps=False)


def table(a: Asset) -> None:
    """Enamel on steel with a green line round it, 1934: it was cheap when everybody wanted wood grain. Pushed to the wall, under the shelf."""
    p = a.near
    x0, x1, y0, y1, z = 2.98, 4.34, 5.335, 6.13, 0.752
    white, green = srgb("#dcd8c9", "enamel"), srgb("#2f5a44", "enamel")
    ring = lambda g, h, r=0.045: raise_(oblong(x0 + g, y0 + g, x1 - g, y1 - g, max(r - g * 0.6, 0.004), 4), h)
    loops(p, [ring(0.016, z - 0.034), ring(0.0, z - 0.030), ring(0.0, z - 0.008), ring(0.003, z - 0.002), ring(0.010, z)], "enamel", [white, white, green, green, green])
    loops(p, [ring(0.010, z), ring(0.022, z + 0.0002)], "enamel", white, smooth=False)
    loops(p, [ring(0.022, z + 0.0002), ring(0.028, z + 0.0002)], "enamel", green, smooth=False)
    loops(p, [ring(0.028, z + 0.0002), ring(0.034, z + 0.0002)], "enamel", white, smooth=False, cap=True)
    for q in ((x0 + 0.07, y0 + 0.07), (x1 - 0.07, y0 + 0.07), (x0 + 0.07, y1 - 0.07), (x1 - 0.07, y1 - 0.07)):
        with at(p, (*q, 0)):
            p.lathe([(0.017, 0), (0.021, 0.012), (0.018, 0.03), (0.0235, 0.10), (0.029, 0.36), (0.0245, 0.50), (0.0305, 0.515), (0.0305, 0.53), (0.024, 0.545)], "trim", 14, tint=srgb("#d6d0bd", "trim"))
            p.bevel_box((-0.029, -0.029, 0.545), (0.029, 0.029, z - 0.03), 0.004, "trim", srgb("#d6d0bd", "trim"))
    for (ax, ay), (bx, by) in (((x0 + 0.07, y0 + 0.05), (x1 - 0.07, y0 + 0.07)), ((x0 + 0.07, y1 - 0.07), (x1 - 0.07, y1 - 0.05)), ((x0 + 0.05, y0 + 0.07), (x0 + 0.07, y1 - 0.07)), ((x1 - 0.07, y0 + 0.07), (x1 - 0.05, y1 - 0.07))):
        p.box((ax, ay, z - 0.13), (bx, by, z - 0.032), "trim", srgb("#d6d0bd", "trim"), skip="t")
    p.bevel_box((3.42, y1 - 0.052, z - 0.118), (3.90, y1 - 0.034, z - 0.040), 0.004, "trim", srgb("#dcd6c4", "trim"))  # its drawer
    with at(p, (3.66, y1 - 0.034, z - 0.080), 180, pitch=90):
        p.lathe([(0.009, 0), (0.007, 0.008), (0.014, 0.016), (0.012, 0.023), (0.0004, 0.025)], "glaze", 14, tint=CHINA)
    a.solid_box(x0, y0, x1, y1, 0.8)
    # His: at the right. A dinner plate with another upside down on it; the fork he took up, and put down again across the edge
    hx, hy = 4.00, 5.93
    with at(p, (hx, hy, z)):
        plate(p, 0.128, RIM, 28, CHINA)
        with at(p, (0.002, -0.003, 0.0375), 20, pitch=180):
            plate(p, 0.124, RIM, 28, CHINA)
            closed(p, 0.070)
        puff(p, (-0.075, -0.07, 0.008), (0.075, 0.075, 0.026), 0.012, "paint", srgb("#6a3a1c"), 0.002, skip="b")  # all one sees of it from the side
    for u, kind, turn in ((0.152, "knife", 0), (0.178, "spoon", 2)):
        with at(p, (hx + u, hy - 0.015, z + 0.0016), turn):
            silver(p, kind)
    with at(p, (hx - 0.115, hy + 0.085, z + 0.0155), -62, pitch=-5.5):
        silver(p, "fork")
    with at(p, (hx - 0.205, hy + 0.0, z + 0.0006), -4):
        puff(p, (-0.038, -0.085, 0), (0.038, 0.085, 0.009), 0.0042, "cloth_plain", srgb("#c8c0a8", "cloth_plain"), 0.001, skip="b")
    with at(p, (hx + 0.115, hy - 0.155, z)):  # milk, poured at eight, a skin round its edge
        from bnight import tumbler
        tumbler(p, 0.032, 0.115, 0.0, 20)
        p.lathe([(0.0275, 0.006), (0.0290, 0.082), (0.0004, 0.0818)], "glaze", 20, tint=(0.62, 0.61, 0.57, 0))
    # Hers: at the left, half laid
    ex, ey = 3.36, 5.94
    with at(p, (ex, ey, z)):
        plate(p, 0.092, RIM, 26, CHINA)
        on_her_plate(a)
    with at(p, (ex + 0.125, ey, z + 0.0016), 1):
        silver(p, "knife")
    with at(p, (ex + 0.155, ey - 0.13, z)):
        saucer(p, 0.072, RIM, 26)
        with at(p, (0, 0, 0.072), 140, pitch=180):
            cup(p, 0.041, 0.060, CHINA, RIM, 26)
            closed(p, 0.0245)
    with at(p, (ex - 0.13, ey - 0.12, z)):  # an egg cup, waiting for its egg
        breakfast_egg(a, RIM, CHINA)
    # In the middle, against the wall
    with at(p, (3.70, 5.83, z)):
        p.lathe([(0.031, 0), (0.034, 0.003), (0.034, 0.060), (0.031, 0.070), (0.0285, 0.074), (0.0285, 0.082)], "glaze", 20, tint=srgb("#7a1f1a", "glaze"))
        p.lathe([(0.031, 0.078), (0.032, 0.080), (0.032, 0.092), (0.030, 0.094), (0.0004, 0.095)], "metal", 20, tint=srgb("#c8b078", "metal"))
        p.lathe([(0.0345, 0.016), (0.0345, 0.050)], "paper", 20, tint=(0.90, 0.87, 0.76, 0))
    for x, k in ((3.60, 1.0), (3.565, 0.9)):
        p.lathe([(0.015, 0), (0.0165, 0.003), (0.0135, 0.030 * k), (0.0125, 0.050 * k)], "glaze", 16, (x, 5.85, z), CHINA)
        p.lathe([(0.0128, 0.049 * k), (0.0128, 0.056 * k), (0.008, 0.063 * k), (0.0004, 0.065 * k)], "chrome", 16, (x, 5.85, z))
    for x, y, turn, back in ((3.36, 6.33, 180, 0), (4.05, 6.44, 197, 1)):
        with at(p, (x, y, 0), turn), at(p, yaw=180):
            bentwood(p)
        _ = back
        a.solid_circle((x, y), 0.19, 0.95)


def closed(p: Mesh, r: float) -> None:
    """The underside of what stands upside down, within its foot."""
    p.lathe([(0.0004, 0.0030), (r, 0.0030)], "glaze", 24, tint=dim(CHINA, 0.94))


def silver(p: Mesh, kind: str) -> None:
    """Heavy, plated, worn yellow at the points: the dining car's too. Along y, its business end away; lies on z 0."""
    t: Tint = (0.52, 0.50, 0.45, 0.05)
    q = np.array([(0, -0.095), (0, -0.088), (0, -0.05), (0, 0.0), (0, 0.02)])
    w = np.array([0.004, 0.0085, 0.0058, 0.0032, 0.0034])

    def flat_(way: np.ndarray, half: np.ndarray, z: np.ndarray) -> None:
        n = len(way)
        v = np.vstack([np.c_[way[:, 0] - half, way[:, 1], z], np.c_[way[:, 0], way[:, 1], z + 0.0016], np.c_[way[:, 0] + half, way[:, 1], z]])
        p.add(v, [f for i in range(n - 1) for f in ((i, n + i, n + i + 1, i + 1), (n + i, 2 * n + i, 2 * n + i + 1, n + i + 1))], "chrome", t, smooth=True)
    flat_(q, w, np.array([0.0012, 0.0014, 0.0022, 0.0034, 0.0036]))
    if kind == "knife":
        y = np.linspace(0.02, 0.118, 7)
        flat_(np.c_[0.0012 * np.sin((y - 0.02) * 12), y], np.array([0.0045, 0.0085, 0.0092, 0.0092, 0.0088, 0.0070, 0.0010]), np.full(7, 0.0012))
    elif kind == "fork":
        flat_(np.array([(0, 0.02), (0, 0.032), (0, 0.044), (0, 0.052)]), np.array([0.0034, 0.0090, 0.0115, 0.0118]), np.array([0.0036, 0.0028, 0.0018, 0.0014]))
        for u in (-0.0092, -0.0031, 0.0031, 0.0092):
            flat_(np.array([(u, 0.051), (u, 0.075), (u * 0.96, 0.094)]), np.array([0.0019, 0.0016, 0.0005]), np.array([0.0014, 0.0014, 0.0050]))
    else:
        u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 2 * math.pi, 15))
        r = u.ravel()
        x, y = 0.0160 * r * np.cos(v.ravel()), 0.045 + 0.026 * r * np.sin(v.ravel())
        p.add(np.c_[x, y, 0.0012 + 0.0052 * r**2.2], [(j * 7 + i, j * 7 + i + 1, (j + 1) * 7 + i + 1, (j + 1) * 7 + i) for j in range(14) for i in range(6)], "chrome", t, smooth=True)


# --- Hers: the board by the back door
def dough(p: Mesh) -> None:
    """A crock as wide as her arm is long, and over it a cloth that the dough has lifted: set at seven, for four o'clock."""
    glaze = srgb("#b89a6a", "glaze")
    prof = [(0.095, 0.0), (0.105, 0.004), (0.112, 0.02), (0.148, 0.085), (0.165, 0.132), (0.172, 0.138), (0.174, 0.150), (0.168, 0.154), (0.158, 0.148), (0.150, 0.12)]
    p.lathe(prof, "glaze", 36, tint=glaze)
    p.lathe([(0.1495, 0.085), (0.1548, 0.100)], "glaze", 36, tint=srgb("#4a6a7a", "glaze"))
    first = len(p.faces)
    p.lathe([(0.158, 0.146), (0.150, 0.166), (0.120, 0.186), (0.070, 0.198), (0.0005, 0.202)], "paint", 24, tint=srgb("#d8c8a0"))
    p.lathe([(0.176, 0.02), (0.176, 0.152), (0.168, 0.156)], "paint", 24, tint=glaze)
    onto = range(first, len(p.faces))
    white, blue = srgb("#cfcabc", "cloth_plain"), srgb("#4a6284", "cloth_plain")
    hue = lambda i, j: blue if i in (2, 4, 17, 19) or j in (2, 4, 17, 19) else white
    throw(p, lambda u, v: np.c_[(u - 0.5) * 0.47, (v - 0.5) * 0.47 + 0.01, np.full(len(u), 0.225)], 22, 22, "cloth_plain", hue=hue, onto=onto, thick=0.0035, floor=0.0, seconds=2.0, stiff=0.12, seed=5)
    del p.faces[onto.stop - 24 * 2 : onto.stop], p.uvs[onto.stop - 24 * 2 : onto.stop], p.mats[onto.stop - 24 * 2 : onto.stop], p.tints[onto.stop - 24 * 2 : onto.stop], p.smooth[onto.stop - 24 * 2 : onto.stop]  # what held the cloth off the crock is not seen


def baking(p: Mesh) -> None:
    """On the maple: flour where she worked, wiped with the side of a hand; pin, scraper, a scale with brass pans, a rack of stars with two gone, and a cutter."""
    z = 0.9205
    with on(p, "N", 3.80, Y1):  # x along the wall, the room toward -y
        for c, r, k, sd in (((-0.02, -0.40), 0.15, 1.0, 1), ((0.16, -0.47), 0.09, 0.8, 5), ((-0.22, -0.44), 0.07, 0.9, 9)):
            spill(p, blob(*c, r, sd, 20, 0.62), z + 0.0003 + 0.0001 * sd, "trim", (0.60 * k, 0.59 * k, 0.55 * k, 0))
        with at(p, (-0.265, -0.215, z)):
            dough(p)
        with at(p, (0.02, -0.50, z + 0.026), 7):  # the pin
            p.tube([(-0.145, 0, 0), (-0.138, 0, 0), (0.138, 0, 0), (0.145, 0, 0)], [0.022, 0.026, 0.026, 0.022], "oak", 18, srgb("#c09a68", "oak"))
            for s in (-1, 1):
                p.tube([(s * 0.145, 0, 0), (s * 0.158, 0, 0), (s * 0.175, 0, 0), (s * 0.215, 0, 0), (s * 0.235, 0, 0)], [0.008, 0.008, 0.0135, 0.0125, 0.006], "oak", 12, srgb("#a87a48", "oak"))
        with at(p, (0.27, -0.45, z), 32):  # the scraper
            p.box((-0.06, -0.038, 0.0002), (0.06, 0.028, 0.0016), "chrome", (0.46, 0.46, 0.44, 0.05), skip="b")
            p.tube([(-0.062, 0.032, 0.0095), (0.062, 0.032, 0.0095)], 0.0095, "oak", 12, srgb("#7a4a28", "oak"))
        # The rack
        with at(p, (0.165, -0.185, z), -3):
            for u in np.linspace(-0.17, 0.17, 12):
                p.tube([(u, -0.115, 0.018), (u, 0.115, 0.018)], 0.0011, "chrome", 5, caps=False)
            for v in (-0.115, 0.0, 0.115):
                p.tube([(-0.17, v, 0.0165), (0.17, v, 0.0165)], 0.0016, "chrome", 6, caps=False)
            for u in (-0.165, 0.165):
                for v in (-0.11, 0.11):
                    p.tube([(u, v, 0.017), (u, v, 0)], 0.0016, "chrome", 6)
            k = 0
            for j in range(3):
                for i in range(5):
                    k += 1
                    if k in (4, 5):
                        continue
                    with at(p, (-0.135 + 0.068 * i, -0.075 + 0.075 * j, 0.0195), 37 * k):
                        cookie(p, 0, k, 0.031)
        with at(p, (0.425, -0.12, z)):  # flour, sifted into a tin with a scoop in it
            p.lathe([(0.078, 0), (0.081, 0.003), (0.081, 0.175), (0.083, 0.178), (0.079, 0.178), (0.078, 0.12)], "metal", 28, tint=srgb("#8a9a8c", "metal"))
            p.lathe([(0.078, 0.135), (0.05, 0.150), (0.0004, 0.158)], "snow", 24, tint=FLOUR)
            p.lathe([(0.0815, 0.06), (0.0815, 0.115)], "paper", 28, tint=(0.88, 0.84, 0.70, 0))
            with at(p, (0.01, -0.02, 0.15), 30, pitch=52):
                p.tube([(0, 0, 0), (0, 0, 0.075)], [0.022, 0.024], "metal", 14, srgb("#a8a8a4", "metal"), caps=False)
                p.tube([(0, 0.02, 0.075), (0, 0.02, 0.16)], 0.007, "oak", 10, srgb("#a87a48", "oak"))
        # Her music for four in the morning: he sleeps then, and it came from the boy with a tape in it. Flour on its keys
        with at(p, (-0.375, -0.455, z + 0.0004), 78):
            tape_player(p, phones=((0.05, 0.10, 0.002), (0.02, 0.15, 0.002), (-0.06, 0.16, 0.002), (-0.10, 0.12, 0.002), (-0.125, 0.06, 0.002)))
        with at(p, (0.36, -0.53, z), 20):  # the star it was done with
            o = np.array([(0.036 * (1 if i % 2 == 0 else 0.5) * math.cos(i * math.pi / 5), 0.036 * (1 if i % 2 == 0 else 0.5) * math.sin(i * math.pi / 5)) for i in range(10)])
            for f in (1, -1):
                p.add(np.vstack([raise_(o, 0.0), raise_(o, 0.022)]), [(i, (i + 1) % 10, 10 + (i + 1) % 10, 10 + i)[::f] for i in range(10)], "chrome", (0.5, 0.49, 0.45, 0))


def her_door(a: Asset) -> None:
    """By the back door four white pegs: her coat, a baker's jacket, the apron that belongs over it, a string bag. White clogs beneath, side by side, toes to the door: she steps into them in the dark."""
    p = a.near
    with on(p, "N", 0.72, Y1, 1.68):
        p.bevel_box((-0.55, -0.017, -0.036), (0.55, 0.001, 0.036), 0.005, "trim", srgb("#d8d2c0", "trim"))
        for i in range(4):
            x = -0.42 + 0.28 * i
            with at(p, (x, -0.017, 0), pitch=78):
                p.lathe([(0.012, 0), (0.0095, 0.008), (0.0085, 0.045), (0.0135, 0.058), (0.012, 0.068), (0.0004, 0.071)], "trim", 14, tint=srgb("#d8d2c0", "trim"))
        with at(p, (0.42, -0.020, -0.020)):
            hung_up(p, 1.02, 0.180, 0.27, "wool", srgb("#7c3428", "wool"), seed=3, lap=0.045, deep=0.066, stiff=0.42, arm=0.57, r=0.055, lapel=(0.20, 0.06), facing=srgb("#8a4030", "wool"), lining=srgb("#4a2a24", "cloth_plain"), buttons=(0.26, 0.42, 0.58), nu=26, nv=16)
        with at(p, (0.14, -0.016, -0.020)):
            white = srgb("#d6d3c8", "cloth_plain")
            x = let_hang(p, ((0.0, 0.225), (0.30, 0.215), (0.55, 0.19), (0.64, 0.12), (0.93, 0.115), (1.0, 0.075)), 0.92, "cloth_plain", white, full=1.35, nu=18, nv=16, deep=0.05, off=0.020, held=0.03, seed=11, folds=3.0)
            start = mark(p)
            for u in (-0.05, 0.06):  # the pocket, and a hand's worth of flour
                p.tube([(u, 0, -0.50), (u, 0, -0.62)], 0.0012, "cloth_plain", 4, dim(white, 0.7), caps=False)
            cling(p, start, x, 0.005)
            for s in (-1, 1):  # its strings
                q = bend([(s * 0.185, -0.030, -0.40), (s * 0.205, -0.038, -0.52), (s * 0.190, -0.034, -0.74), (s * 0.200, -0.030, -0.98)], 4)
                p.tube(q, 0.0035, "cloth_plain", 5, white)
        with at(p, (-0.14, -0.045, -0.01)):  # a string bag, empty, long
            cord = srgb("#a8905c", "wool")
            for k in range(9):
                t = (k - 4) / 4
                p.tube(bend([(0.006 * t, 0, 0.0), (0.022 * t, -0.004, -0.10), (0.050 * t, -0.008 * abs(t), -0.26), (0.040 * t, -0.004, -0.40), (0.012 * t, 0, -0.46)], 3), 0.0011, "wool", 4, cord, caps=False)
            for z, w in ((-0.15, 0.030), (-0.20, 0.042), (-0.25, 0.050), (-0.30, 0.050), (-0.35, 0.046), (-0.40, 0.040)):
                t = np.linspace(-1, 1, 9)
                p.tube(np.c_[w * t, -0.008 * np.abs(t) - 0.001, z - 0.008 * np.cos(t * 9)], 0.0011, "wool", 4, cord, caps=False)
    for s in (-1, 1):
        with at(p, (1.47 + 0.062 * s, 7.80, 0), 2 * s, scale=(s, 1, 1)):
            clog(p)
    with at(p, (2.22, 7.62, 0), 1):  # and a mat of rags
        q = lambda g, h: raise_(oblong(-0.36 + g, -0.22 + g, 0.36 - g, 0.22 - g, 0.06, 4), h)
        cols = [srgb(c, "wool") for c in ("#6a3a2e", "#8a8470", "#3f5a4c", "#a8804a", "#6a6a72", "#6a3a2e")]
        for i in range(6):
            loops(p, [q(0.033 * i, 0.002 if i == 0 else 0.010), q(0.033 * i + 0.006, 0.0125), q(0.033 * i + 0.027, 0.0125), q(0.033 * (i + 1), 0.0100)], "wool", cols[i])
        p.poly(q(0.198, 0.0100), "wool", cols[1])


def clog(p: Mesh) -> None:
    """White leather over a wooden sole, a right one; toes toward +y."""
    side = lambda y: 0.036 + 0.010 * math.sin((y + 0.13) / 0.27 * math.pi) + (0.006 if y > 0 else 0)
    ys = np.linspace(-0.128, 0.142, 12)
    half = np.array([side(y) * min(1, ((y + 0.142) / 0.03) ** 0.5, ((0.152 - y) / 0.05) ** 0.55) for y in ys])
    ring = np.vstack([np.c_[half, ys], np.c_[-half * 0.9, ys][::-1]])
    lift = lambda k: np.where(ring[:, 1] < -0.03, 0.0, np.clip((ring[:, 1] - 0.02) / 0.12, 0, 1) * 0.012 * k)
    loops(p, [np.c_[ring * 0.97, lift(1)], np.c_[ring, 0.004 + lift(1)], np.c_[ring, 0.030 + 0.012 * np.clip(-ring[:, 1] / 0.1, 0, 1) + lift(0.6)]], "wood_raw", srgb("#a08058", "wood_raw"), first=True)
    top = np.c_[ring * 0.97, 0.030 + 0.012 * np.clip(-ring[:, 1] / 0.1, 0, 1) + lift(0.6)]
    p.poly(top, "plastic", srgb("#8a7a62", "plastic"))
    t = np.linspace(0, math.pi, 13)
    rows = []
    for y, w, h in ((0.010, 0.0465, 0.068), (0.045, 0.0485, 0.060), (0.085, 0.0455, 0.046), (0.115, 0.036, 0.034), (0.137, 0.018, 0.020)):
        rows.append(np.c_[w * np.cos(t) + 0.002, np.full(13, y), 0.030 + 0.006 + h * np.sin(t) ** 0.8])
    v = np.vstack(rows)
    f = [(j * 13 + i, j * 13 + i + 1, (j + 1) * 13 + i + 1, (j + 1) * 13 + i) for j in range(4) for i in range(12)]
    white = srgb("#cfccc0", "plastic")
    p.add(v, [q[::-1] for q in f], "plastic", white, smooth=True)
    p.add(v * (0.95, 1, 0.985), f, "plastic", dim(white, 0.45), smooth=True)
    p.tube(rows[0], 0.0024, "plastic", 6, dim(white, 0.85), caps=False)


# --- The rest
def on_the_stove(a: Asset) -> None:
    p = a.near
    with on(p, "S", 6.66, 5.3):
        with at(p, (-0.19, -0.20, 0.918), 35):
            kettle(p)
        with at(p, (0.19, -0.46, 0.918), 0):  # one egg in cold water: a flame, and it is breakfast
            saucepan(p, 0.066, 0.075, way=200)
            p.lathe([(0.0605, 0.048), (0.0004, 0.048)], "ice", 20, tint=(0.5, 0.52, 0.5, 0))
            with at(p, (0.014, 0.008, 0.040), 30, roll=78):
                p.lathe([(0.0004, -0.0285), (0.013, -0.025), (0.0205, -0.012), (0.0215, 0.0), (0.0190, 0.014), (0.0125, 0.026), (0.0004, 0.0315)], "glaze", 18, tint=srgb("#c89a70", "glaze"))


def at_the_sink(a: Asset) -> None:
    p = a.near
    h = HOLES["w_sink"]
    with on(p, "N", 0, Y1):
        red, white = srgb("#b8b096", "curtain"), srgb("#6a7f6c", "curtain")
        p.tube([(h.a - 0.06, -0.05, 1.56), (h.b + 0.06, -0.05, 1.56)], 0.0055, "chrome", 10, BRASS)
        for x0, x1, sd in ((h.a - 0.03, h.a + 0.62, 4), (h.b - 0.63, h.b + 0.03, 9)):
            panel(p, x0, x1, 1.03, 1.555, red, y=-0.05, full=1.55, folds=5, deep=0.018, seed=sd, rings=0.0055, band=white, mm=(1.0, 2.6), cell=0.018)
        z = h.z0 + 0.003
        with at(p, (6.72, 0.03, z)):  # a geranium she brought through the winter
            p.lathe([(0.036, 0), (0.048, 0.075), (0.052, 0.076), (0.053, 0.092), (0.049, 0.092), (0.046, 0.08), (0.0004, 0.078)], "concrete", 22, tint=srgb("#8a4a30", "concrete"))
            rng = np.random.default_rng(8)
            for i in range(11):
                t = i * 2.4
                r = 0.03 + 0.05 * rng.random()
                tip_ = (r * math.cos(t), r * 0.7 * math.sin(t) - 0.012, 0.13 + 0.09 * rng.random())
                p.tube([(0.01 * math.cos(t), 0.01 * math.sin(t), 0.078), tip_], [0.0022, 0.0014], "needles", 5, (0.6, 0.7, 0.4, 0), caps=False)
                q = np.arange(9) / 9 * 2 * math.pi
                k = 0.021 * (1 + 0.12 * np.cos(5 * q))
                with at(p, tip_, math.degrees(t), pitch=float(rng.uniform(-35, 20)), roll=float(rng.uniform(-25, 25))):
                    leaf_ = np.vstack([np.c_[k * np.cos(q), k * np.sin(q), 0.004 * np.cos(3 * q)], [(0, 0, -0.004)]])
                    for f in (1, -1):
                        p.add(leaf_, [(j, (j + 1) % 9, 9)[::f] for j in range(9)], "plastic", dim(srgb("#4a6e34", "plastic"), float(rng.uniform(0.8, 1.25))), smooth=True)
        # The rack: a cup, the crock's lid, four muffin rings; a cloth over the tap
        with at(p, (5.36, -0.30, 0.901)):
            for u in np.linspace(-0.16, 0.16, 9):
                p.tube(bend([(u, -0.13, 0.02), (u, -0.13, 0.055), (u, -0.05, 0.03), (u, 0.05, 0.03), (u, 0.13, 0.055), (u, 0.13, 0.02)], 2), 0.0015, "chrome", 5, caps=False)
            for v in (-0.13, 0.13):
                p.tube([(-0.17, v, 0.02), (0.17, v, 0.02)], 0.0022, "chrome", 6)
                p.tube([(-0.17, v, 0.055), (0.17, v, 0.055)], 0.0022, "chrome", 6)
            for u, r in ((-0.12, 0.112), (-0.08, 0.112), (-0.04, 0.09)):
                with at(p, (u, 0.0, 0.034 + r), 90, pitch=84):
                    plate(p, r, RIM, 24, CHINA)
            with at(p, (0.09, -0.02, 0.098), 40, pitch=180):
                cup(p, 0.041, 0.060, CHINA, RIM, 22)
                closed(p, 0.0245)
        with at(p, (6.20, -0.555, 0.60)):  # a towel over the edge of the sink
            t = srgb("#8a3a30", "cloth_plain")
            w = srgb("#cac4b2", "cloth_plain")
            x = let_hang(p, ((0.0, 0.15), (1.0, 0.145)), 0.34, "cloth_plain", w, full=1.12, nu=14, nv=11, deep=0.018, off=0.012, held=0.02, seed=6, hue=lambda i, j: t if j in (1, 2) else w, back=False)
            _ = x
            p.add(np.array([(u, y, z_) for y, z_ in ((-0.014, 0.0), (-0.020, 0.150), (-0.012, 0.302), (0.0, 0.3115), (0.030, 0.3125)) for u in (-0.145, 0.145)]), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(1, 4)], "cloth_plain", w, smooth=True)
        # The drawer he was at when something called him away
        x0, x1, f = 6.683, 7.137, -(0.61 - 0.05)
        z0, z1, pull = 0.703, 0.852, 0.17
        steel = srgb("#d6d2c4", "enamel")
        soft(p, (x0, f - 0.02 - pull, z0), (x1, f - pull, z1), 0.007, "enamel", srgb("#e2ddce", "enamel"))
        m = (x0 + x1) / 2
        p.tube([(m - 0.045, f - 0.019 - pull, 0.777), (m - 0.0405, f - 0.043 - pull, 0.777), (m + 0.0405, f - 0.043 - pull, 0.777), (m + 0.045, f - 0.019 - pull, 0.777)], 0.0045, "chrome", 8)
        for x, s in ((x0 + 0.012, 1), (x1 - 0.012, -1)):
            p.box((min(x, x + s * 0.004), f - pull, z0 + 0.01), (max(x, x + s * 0.004), f, z1 - 0.03), "enamel", steel, skip="fk")
        level(p, x0 + 0.012, f - pull, x1 - 0.012, f + 0.01, z0 + 0.02, "paper", srgb("#a8b0a0", "paper"))
        quad(p, x0, z0, x1, z1, "rubber", (0.25, 0.25, 0.25, 0), f)  # the dark behind it
        for k, u in enumerate((-0.15, -0.075, 0.0, 0.075)):
            p.box((m + u + 0.034, f - pull, z0 + 0.02), (m + u + 0.037, f, z0 + 0.052), "oak", (0.6, 0.55, 0.48, 0), skip="b")
            for j in range(3):
                with at(p, (m + u + 0.004 * j - 0.004, f - 0.078, z0 + 0.0205 + 0.004 * j), 1.5 * j, scale=0.88):
                    silver(p, ("fork", "knife", "spoon", "spoon")[k])
        a.solid_box(x0, f - pull - 0.02, x1, f, 0.9)


def papers(a: Asset) -> None:
    """What they say to each other when there is no wagon: a pad on a nail by the passage, line under line, hers in red, his in green; two pencils on one string. And on the refrigerator, under a magnet that was a wheel, the boy's card."""
    p = a.near
    rng = np.random.default_rng(12)
    with on(p, "W", 1.35, 5.78, 1.48):
        for i in range(3):
            quad(p, -0.075 + 0.001 * i, -0.115, 0.075 + 0.001 * i, 0.115, "paper", (0.93, 0.91, 0.82, 0), -0.0012 * (i + 1))
        p.bevel_box((-0.077, -0.010, 0.106), (0.077, 0, 0.122), 0.002, "metal", srgb("#8a8a80", "metal"))
        z = 0.090
        for k in range(9):  # lines, not words
            c = srgb("#a83a2c" if k % 2 == 0 else "#2f7a4c", "paper")
            for _ in range(1 + int(rng.random() * 1.8)):
                x = -0.062 + (0.03 if k % 2 else 0)
                while x < 0.05 - 0.05 * rng.random():
                    w = float(rng.uniform(0.008, 0.024))
                    t = np.linspace(0, 1, 7)
                    q = np.c_[x + w * t, np.full(7, -0.0042), z + 0.0026 * np.sin(t * rng.uniform(9, 17) + k)]
                    p.add(np.vstack([q, q + (0, 0, 0.0012)]), [(i, i + 1, 8 + i, 7 + i) for i in range(6)], "paper", c)
                    x += w + 0.006
                z -= 0.0098
        cable(p, [(0.06, -0.008, 0.112), (0.085, -0.010, 0.02), (0.088, -0.010, -0.10), (0.084, -0.010, -0.18)], 0.0009, srgb("#c8c0a8", "wool"), 4, 4, "wool")
        for s, c in ((0.0815, "#a83a2c"), (0.0895, "#2f7a4c")):
            with at(p, (s, -0.010, -0.18), roll=(s - 0.085) * 900):
                p.tube([(0, 0, 0), (0, 0, -0.092), (0, 0, -0.108)], [0.0037, 0.0037, 0.0006], "paint", 7, srgb(c))
    a.sound("fridge", (8.03, Y1 - 0.2, 0.3))
    with on(p, "N", 8.03, Y1, 1.40), at(p, (0, -0.6962, 0)):  # the refrigerator's door
        with at(p, (-0.10, -0.001, 0.02), roll=2.5):
            quad(p, -0.05, -0.036, 0.05, 0.036, "paper", (0.94, 0.92, 0.84, 0))
            quad(p, -0.044, -0.030, 0.044, 0.030, "prints", (0.5, 0.5, 0.5, 0), -0.0004)
        with at(p, (-0.10, -0.002, 0.052), pitch=90):
            p.lathe([(0.0125, 0), (0.0125, 0.003), (0.0105, 0.004), (0.0100, 0.003), (0.004, 0.003), (0.0035, 0.006), (0.0004, 0.006)], "metal", 18, tint=IRON)
    with on(p, "E", X1, 7.0, 1.72):
        clock(p, 0.115, 11, 58, "#d8d2c0")


def kitchen(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    shelf(a)
    table(a)
    with at(p):
        baking(p)
    her_door(a)
    on_the_stove(a)
    at_the_sink(a)
    papers(a)
    afterwards()
    grained(p, first)


__all__ = ["ball", "board", "disc", "flatly", "kitchen", "silver", "star"]
