"""The rooms off the hall: the hall with the boxes under the hatch, her room with nothing in it, theirs, the bath he made safe for her. Axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import dacards as cards
import numpy as np
from dacloth import covered, hidden, walked
from daday import DUST_OAK, OAK, PINE, dents, woven
from dafit import WHITE_E
from daplan import X0, Y0, Y1
from forms import bend, soft
from gcloth import show
from kit import Asset, Mesh, Tint, srgb
from small import carton, folded, ink, write
from things import at, dim, level, puff, quad
from walls import on

TAPE = srgb("#ded7c2", "cloth_plain")
"""Cloth tape, two inches wide, off the same roll as everything he stuck in this house."""
BRASS = srgb("#96824a", "chrome")
WALNUT: Tint = (0.25, 0.27, 0.31, 0.12)
"""What their bedroom was bought in, on `oak`."""


# --- Hall
def strip(p: Mesh, way: Sequence[tuple[float, float]], wide: float = 0.05, z: float = 0.0016, seed: int = 0) -> None:
    """Tape on the floor along a way, cut and laid anew at every bend, worn where feet went, its ends torn a little."""
    rng = np.random.default_rng(seed)
    for k, (a, b) in enumerate(pairwise(way)):
        u, v = np.array(a, float), np.array(b, float)
        d = (v - u) / np.linalg.norm(v - u)
        m = np.array([-d[1], d[0]]) * wide / 2
        n = max(1, round(float(np.linalg.norm(v - u)) / 0.28))
        s = np.linspace(0, 1, n + 1)
        c = u - d * wide * 0.5 * (k > 0) + np.outer(s, v - u + d * wide * 0.5 * (k > 0))
        off = rng.normal(0, 0.0012, (n + 1, 1)) * m / (wide / 2)
        h = z + 0.0004 * (k % 2)
        q = np.vstack([np.c_[c - m + off, np.full(n + 1, h)], np.c_[c + m + off, np.full(n + 1, h)]])
        wear = np.array([(*(t * (1 - 0.22 * w) for t in TAPE[:3]), 0.0) for w in np.tile(np.clip(rng.normal(0.35, 0.35, n + 1), 0, 1), 2)])
        p.add(q, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "cloth_plain", wear)


def shop_bell(p: Mesh) -> None:
    """Off some shop door he once lettered: brass, on a curl of spring steel, screwed over her door so that it swings when the door does."""
    steel = srgb("#8a8880", "metal")
    soft(p, (-0.012, -0.004, -0.03), (0.012, 0, 0.03), 0.0015, "metal", steel)
    t = np.linspace(0, 1.75 * math.pi, 22)
    r = 0.034 - 0.012 * t / t[-1]
    way = np.c_[np.zeros(22), -0.036 - r * np.cos(t) + 0.0, 0.028 + r * np.sin(t)]
    p.tube(np.vstack([[(0, -0.003, 0.02)], way[1:]]), 0.0022, "metal", 6, steel, caps=False)
    y, z = float(way[-1][1]), float(way[-1][2])
    p.tube([(0, y, z), (0, y - 0.012, z - 0.01), (0, y - 0.014, z - 0.02)], 0.002, "metal", 6, steel, caps=False)
    with at(p, (0, y - 0.014, z - 0.02), 0, pitch=-6):
        out = [(0.0045, 0.0), (0.012, -0.004), (0.019, -0.013), (0.0215, -0.026), (0.024, -0.036), (0.0305, -0.044), (0.031, -0.0465)]
        p.lathe(out[::-1], "chrome", 24, tint=BRASS)
        p.lathe([(0.031, -0.0465), (0.029, -0.046), (0.0225, -0.036), (0.02, -0.026), (0.0005, -0.006)], "chrome", 24, tint=dim(BRASS, 0.6))
        p.tube([(0, 0, -0.008), (0.004, 0, -0.036)], 0.0012, "metal", 5, steel)
        p.lathe([(0.0004, -0.0475), (0.0045, -0.044), (0.0055, -0.040), (0.0035, -0.036), (0.0004, -0.035)], "metal", 12, (0.004, 0, 0), steel)


def marked(p: Mesh, w: float, d: float, h: float, tint: Tint, drawn: object = None, words: str = "", seed: int = 0, string: bool = False) -> None:
    """A carton with its flaps taped, a line of dust along every edge of its lid, and on its side what is in it: from the years of words, or from the year after."""
    carton(p, w, d, h, tint)
    level(p, -w / 2 + 0.003, -d / 2 + 0.003, w / 2 - 0.003, -0.026, h + 0.0009, "paper", dim(tint, 1.24))  # dust lies on it like felt
    level(p, -w / 2 + 0.003, 0.026, w / 2 - 0.003, d / 2 - 0.003, h + 0.0009, "paper", dim(tint, 1.22))
    quad(p, w / 2 - 0.07, h - 0.045, w / 2 - 0.02, h - 0.012, "paper", dim(tint, 0.85), -d / 2 - 0.0005)  # where a label was
    if words:
        write(p, words, 0.0, h * 0.42, min(0.052, w * 0.11), ink("#26221f"), -d / 2 - 0.0009, 0.16, 0.03, np.random.default_rng(seed), "paper", True)
    if drawn:
        with at(p, (-w * 0.26, -d / 2 - 0.0002, h * 0.5)):
            cards.card(p, 0.11, 0.125, drawn, 1.5, 0.86)
    if string:
        cord = srgb("#a89468", "cloth_plain")
        for a, b in (((-w / 2 - 0.002, 0.05 * w), (w / 2 + 0.002, 0.05 * w)),):
            p.tube([(a[0], a[1], 0.004), (a[0], a[1], h + 0.003), (b[0], b[1], h + 0.003), (b[0], b[1], 0.004)], 0.0022, "cloth_plain", 5, cord, caps=False)
        p.tube([(0.02, d / 2 + 0.002, 0.004), (0.02, d / 2 + 0.002, h + 0.004), (0.02, -d / 2 - 0.002, h + 0.004), (0.02, -d / 2 - 0.002, 0.004)], 0.0022, "cloth_plain", 5, cord, caps=False)


def bauble(b: cards.Brush) -> None:
    b.fill(cards.oval(0, -0.008, 0.036, 0.036, 28), cards.RED)
    b.line(cards.oval(0, -0.008, 0.036, 0.036, 28), 0.0048, shut=True)
    b.fill([(-0.009, 0.026), (0.009, 0.026), (0.008, 0.038), (-0.008, 0.038)], cards.GOLD)
    b.line(cards.oval(0, 0.045, 0.007, 0.008, 12), 0.0026, shut=True)
    b.line([(-0.022, 0.004), (-0.016, 0.014)], 0.004, srgb("#d8b0a0", "paint"), taper=True)


def tree(b: cards.Brush) -> None:
    for k, z in ((0.040, -0.034), (0.031, -0.008), (0.021, 0.016)):
        b.fill([(-k, z), (k, z), (0, z + 0.034)], cards.GREEN)
    b.fill([(-0.006, -0.05), (0.006, -0.05), (0.006, -0.034), (-0.006, -0.034)], cards.OCHRE)
    b.fill([(0.012 * math.sin(i * math.pi / 5) * (1 if i % 2 == 0 else 0.42), 0.053 + 0.012 * math.cos(i * math.pi / 5) * (1 if i % 2 == 0 else 0.42)) for i in range(10)][::-1], cards.GOLD)


def ladder(p: Mesh) -> None:
    """Four steps, wood, folded, leaning at the wall: its feet a good foot from it, its head at it. Drops of thirty years of other people's colours."""
    wood = PINE
    with at(p, (0, -0.374, 0), pitch=-10):
        for s in (-1, 1):
            v = np.array([(s * (0.215 - 0.045 * z / 1.4) + g * 0.011, y, z) for z in (0.012, 1.40) for g, y in ((-1, 0), (1, 0), (1, 0.066), (-1, 0.066))])
            p.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)], "oak", wood)
            v = np.array([(s * (0.195 - 0.04 * z / 1.3) + g * 0.009, y, z) for z in (0.03, 1.32) for g, y in ((-1, 0.07), (1, 0.07), (1, 0.102), (-1, 0.102))])
            p.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0)], "oak", dim(wood, 0.88))
        for i in range(4):
            z = 0.28 + 0.28 * i
            w = 0.204 - 0.045 * z / 1.4
            soft(p, (-w, -0.012, z - 0.02), (w, 0.074, z), 0.003, "oak", dim(wood, 1.06))
            for k, c in enumerate(("#a82c22", "#2f5f93", "#c8c4b6", "#b8892e", "#3f6e44")):
                x, y = 0.13 * math.sin(i * 5.1 + k * 2.3), 0.03 + 0.028 * math.sin(i * 3 + k * 4.4)
                p.poly([(x + 0.0055 * (1 + 0.4 * math.sin(k)) * math.cos(t), y + 0.0048 * math.sin(t), z + 0.0005) for t in np.arange(9) * 2 * math.pi / 9], "paint", srgb(c))
        soft(p, (-0.185, -0.018, 1.395), (0.185, 0.115, 1.418), 0.004, "oak", wood)


TRAIL: tuple[tuple[str, float, float, float, float, float, float], ...] = (
    # side, x, y, z, turn, size, how bright: from her chair in the kitchen round two corners and along the hall to her door, and three over the place where her pillow lay
    ("W", 1.05, 0.99, 1.30, 10, 1.5, 1.0), ("W", 1.05, 1.19, 1.12, -25, 1.2, 0.95), ("E", 0.95, 2.52, 1.10, 40, 1.35, 0.6), ("E", 0.95, 2.80, 0.97, 5, 1.1, 0.55), ("E", 0.95, 3.12, 1.06, -30, 1.4, 0.5), ("E", 0.95, 3.38, 1.20, 20, 1.15, 0.5),
    ("N", 0.72, 3.55, 1.12, 55, 1.3, 0.5), ("N", 0.52, 3.55, 1.27, 12, 1.05, 0.5), ("S", -0.98, 3.65, 1.22, 30, 1.35, 0.45), ("S", -1.38, 3.65, 1.08, -10, 1.15, 0.45), ("S", -1.80, 3.65, 1.16, 48, 1.4, 0.4), ("S", -2.30, 3.65, 1.07, 5, 1.1, 0.4),
    ("S", -2.72, 3.65, 1.19, -35, 1.3, 0.4), ("S", -3.18, 3.65, 1.06, 22, 1.2, 0.4), ("S", -3.60, 3.65, 1.17, 60, 1.35, 0.4), ("S", -4.02, 3.65, 1.10, -8, 1.45, 0.45),
    ("W", X0, 1.58, 0.93, 15, 1.4, 0.4), ("W", X0, 1.80, 1.06, -20, 1.7, 0.45), ("W", X0, 2.03, 0.95, 42, 1.25, 0.4),
)


def trail(p: Mesh) -> None:
    """Flowers off one stencil. By the lamp's light they are hardly there. He did them last of all, for when the lamp had gone out and she did not know which way."""
    for side, x, y, z, turn, size, much in TRAIL:
        with on(p, side, x, y, z):
            cards.stencilled(p, turn, size, much)


def hall(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    # What had just come down from the attic: seven boxes, and room for an eighth
    row = (  # x, y, turn, w, d, h, tint, drawing, words
        (-6.52, 3.98, 88, 0.46, 0.44, 0.34, "#8f7350", None, "CANDLES"), (-6.50, 4.44, 93, 0.42, 0.46, 0.30, "#84694a", None, "LIGHTS"), (-6.00, 4.45, 92, 0.42, 0.36, 0.36, "#957a55", tree, ""), (-6.02, 3.90, 87, 0.40, 0.40, 0.28, "#8a6f4c", bauble, ""),
    )
    for i, (x, y, turn, w, d, h, c, what, words) in enumerate(row):
        with at(p, (x, y, 0), turn):
            marked(p, w, d, h, ink(c), what, words, i, i == 1)
            a.solid_box(-w / 2, -d / 2, w / 2, d / 2, h + 0.4)
    with at(p, (-6.52, 4.02, 0.3425), 95):
        marked(p, 0.40, 0.36, 0.24, ink("#937852"), None, "STAR", 6)
    with at(p, (-6.51, 4.45, 0.3025), 86):
        marked(p, 0.36, 0.30, 0.22, ink("#7f6546"), None, "", 7, True)
    # On the box in front: dust, and in it a place as clean as a plate, sharp at every edge; a drag of four fingers beside it
    with at(p, (-6.00, 4.45, 0.3612), 92):
        t = ink("#957a55")
        with at(p, (-0.03, -0.002, 0.0011), 7):
            level(p, -0.15, -0.115, 0.15, 0.115, 0, "paper", dim(t, 0.86))
            level(p, -0.15, -0.022, 0.15, 0.022, 0.0003, "paper", ink("#a88a5c"))
        for i in range(4):
            y = -0.075 + 0.021 * i
            p.poly([(0.150, y - 0.006, 0.0013), (0.192 + 0.006 * math.sin(i * 2), y - 0.005, 0.0013), (0.198 + 0.006 * math.sin(i * 2), y, 0.0013), (0.192 + 0.006 * math.sin(i * 2), y + 0.005, 0.0013), (0.150, y + 0.006, 0.0013)], "paper", dim(t, 0.9))
    with on(p, "S", -5.55, 3.65):
        ladder(p)
    # The way he laid for her: out of her door, along the hall, into the bath
    strip(p, [(-4.74, 3.30), (-4.74, 4.18), (-1.15, 4.20), (-1.15, 4.86)], seed=2)
    for x, y, turn in ((-3.9, 4.183, -90), (-2.35, 4.195, -90), (-1.15, 4.62, 0)):  # heads of arrows, cut out of the same tape
        with at(p, (x, y, 0.0024), turn):
            p.add(np.array([(-0.075, -0.05, 0), (-0.04, -0.075, 0), (0, 0.0, 0), (0, 0.075, 0), (0.04, -0.075, 0), (0.075, -0.05, 0)]), [(0, 1, 2, 3), (2, 4, 5, 3)], "cloth_plain", TAPE)
    with on(p, "N", -1.72, 4.72, 1.50):
        cards.card(p, 0.15, 0.175, cards.closet, 0.7, 1.2)
    with on(p, "S", -4.75, 3.65, 2.14):
        shop_bell(p)
    # Three hooks by the living room, one with a cap's weight of dust and nothing else
    with on(p, "S", -2.05, 3.65, 1.66):
        soft(p, (-0.27, -0.018, -0.035), (0.27, 0, 0.035), 0.005, "oak", OAK, "k")
        for x in (-0.18, 0.0, 0.18):
            p.tube(bend([(x, -0.018, 0.006), (x, -0.045, 0.0), (x, -0.058, 0.018), (x, -0.054, 0.034)], 3), [0.0062, *[0.0045] * 8, 0.0052], "chrome", 10, BRASS)
            p.tube(bend([(x, -0.018, -0.008), (x, -0.032, -0.022), (x, -0.036, -0.012)], 3), 0.0042, "chrome", 10, BRASS)
    with on(p, "S", -2.05, 3.65, 1.66), at(p, (0.18, -0.052, -0.012)):  # a shoehorn on a loop
        p.tube([(0, 0, 0.002), (0.004, 0.001, -0.05), (0.0, 0.002, -0.10), (-0.004, 0.001, -0.05), (0, 0, 0.002)], 0.0009, "cloth_plain", 4, srgb("#5a4632", "cloth_plain"), caps=False)
        v = np.array([(x * w, 0.004 - 0.012 * (1 - x * x) * w / 0.02, z) for z, w in ((-0.10, 0.007), (-0.16, 0.009), (-0.24, 0.016), (-0.29, 0.021), (-0.31, 0.013)) for x in (-1, -0.5, 0, 0.5, 1)])
        f = [(j * 5 + i, j * 5 + 5 + i, j * 5 + 6 + i, j * 5 + 1 + i) for j in range(4) for i in range(4)]
        p.add(v, f, "chrome", (0.42, 0.42, 0.42, 0.1), smooth=True)
        p.add(v + (0, 0.0008, 0), [q[::-1] for q in f], "chrome", (0.4, 0.4, 0.4, 0.1), smooth=True)
    # Soles: to the boxes and back again, once
    block = lambda x, y: x < -5.66 or (abs(y - 4.19) < 0.05)
    walked(p, [(-0.1, 3.72), (-0.45, 3.98), (-3.0, 4.03), (-5.62, 4.10)], DUST_OAK, "oak", 0.66, True, block)
    walked(p, [(-5.4, 4.42), (-3.2, 4.38), (-0.8, 4.34), (0.4, 4.30)], DUST_OAK, "oak", 0.58, False, block)
    trail(p)
    woven(p, first)


# --- Her room
def hers(a: Asset) -> None:
    """Nothing, and the shape of all that was in it."""
    p, first = a.near, len(a.near.faces)
    # Her door stands two thirds open. The front door has not caught and the air goes through the house: as one comes up to it, it opens the rest of the way
    a.piece("door_hers", (-4.745, 2.835, 0.424), (-4.3503, 3.5985, 2.4095), "swings", "draught", hinge=(-4.372, 3.572), turn=25, takes=3.5)
    for z in (0.19, 0.99, 1.77):
        p.tube([(-4.3455, 3.566, z), (-4.3455, 3.566, z + 0.088)], 0.004, "metal", 8, srgb("#a49e8c", "metal"))
    tan = srgb("#8b8066", "carpet")
    for x in (-6.76, -4.97):  # the bed's feet, the chest's, the chair's, the lamp's foot
        dents(p, [(x, 1.38), (x, 2.24)], tan)
    dents(p, [(-6.76, 2.43), (-6.43, 2.43), (-6.43, 2.76), (-6.76, 2.76), (-4.52, 1.15), (-4.16, 1.15), (-4.52, 2.11), (-4.16, 2.11)], tan, 0.016)
    dents(p, [(-5.94, 0.68), (-5.46, 0.68), (-5.92, 1.12), (-5.48, 1.12)], tan, 0.014)
    # The plan, by the door, where one looks last: three tacks, the lower corner has come away
    with on(p, "N", -5.72, 3.55, 1.45):
        cards.room_plan(p)
        for x, z in ((-0.195, 0.245), (0.195, 0.245), (-0.195, -0.245)):
            with at(p, (x, -0.0085, z), pitch=90):
                p.lathe([(0.0046, 0), (0.0042, 0.0014), (0.002, 0.0022), (0.0005, 0.0024)], "metal", 12, tint=srgb("#a08a50", "metal"))
    with on(p, "E", -4.1, 0.62, 1.42):  # the one card he left: she would not need it there, since it is all as it was
        cards.card(p, 0.15, 0.175, cards.morning, -0.8, 1.2)
    # Brackets of a curtain rod, the curtains gone with everything else
    with on(p, "S", -5.45, Y0, 2.06):
        for s in (-1, 1):
            with at(p, (s * 0.76, 0, 0)):
                soft(p, (-0.009, -0.003, -0.024), (0.009, 0, 0.024), 0.001, "metal", srgb("#a49e8c", "metal"))
                p.tube(bend([(0, -0.002, 0.0), (0, -0.05, -0.002), (0, -0.066, 0.006), (0, -0.066, 0.016)], 3), 0.0035, "metal", 8, srgb("#a49e8c", "metal"))
    with at(p, (-6.62, 1.52, 0.0022), 62), at(p, pitch=-90):  # and one that had slipped behind the bed, and was not missed
        cards.card(p, 0.15, 0.175, cards.uphill, 0, 1.2, held="")
    strip(p, [(-5.05, 2.62), (-4.74, 2.62), (-4.74, 3.32)], z=0.0024, seed=5)
    # Where her hand went along the wall to the door, every night: a rub in the paper, at 0.95
    with on(p, "N", -5.25, 3.55, 0.97):
        for i in range(5):
            p.poly([(-0.15 - 0.17 * i + 0.075 * math.cos(t), -0.0008 - 0.0001 * i, 0.012 * math.sin(i * 2) + 0.03 * math.sin(t)) for t in np.arange(14) * math.pi / 7], "wallpaper_small", dim(srgb("#d3c08c", "wallpaper_small"), 0.93))
    woven(p, first)


# --- Theirs
def drawer(p: Mesh, w: float, h: float, z: float, y: float, out: float, wood: Tint, deep: float) -> None:
    with at(p, (0, y - out, z)):
        soft(p, (-w, -0.018, 0.004), (w, 0, h - 0.004), 0.004, "oak", wood)
        for x in (-w * 0.55, w * 0.55):
            p.tube(bend([(x - 0.036, -0.018, h / 2), (x - 0.034, -0.034, h / 2 - 0.004), (x, -0.038, h / 2 - 0.008), (x + 0.034, -0.034, h / 2 - 0.004), (x + 0.036, -0.018, h / 2)], 3), 0.0038, "chrome", 8, BRASS)
        if out > 0.02:
            raw = PINE
            for x0, x1 in ((-w + 0.015, -w + 0.027), (w - 0.027, w - 0.015)):
                p.box((x0, 0, 0.012), (x1, min(out + 0.02, deep), h - 0.03), "oak", raw, skip="kf")
            level(p, -w + 0.027, 0, w - 0.027, min(out + 0.02, deep), 0.02, "oak", dim(raw, 0.9))


def chest(p: Mesh) -> None:
    """Four drawers, one of them out, and at its edge a pile of ironed handkerchiefs he had counted off and did not take: twelve will do."""
    wood, w, d, h = WALNUT, 0.40, 0.42, 0.86
    p.box((-w, -d + 0.02, 0.07), (w, -0.002, h - 0.02), "oak", dim(wood, 0.92), skip="kb")
    soft(p, (-w - 0.012, -d - 0.004, h - 0.022), (w + 0.012, 0, h), 0.006, "oak", wood, "k")
    p.box((-w + 0.02, -d + 0.05, 0), (w - 0.02, -0.02, 0.072), "oak", dim(wood, 0.6), skip="tb")
    z = 0.08
    for i, tall in enumerate((0.21, 0.20, 0.185, 0.15)):
        if i == 3:
            quad(p, -w + 0.012, z + 0.004, w - 0.012, z + tall - 0.004, "paint", (0.03, 0.028, 0.025, 0), -d + 0.0195)
        drawer(p, w - 0.012, tall, z, -d + 0.02, 0.19 if i == 3 else 0.0, wood, 0.36)
        z += tall + 0.004
    with at(p, (0.13, -d - 0.105, 0.7025)):
        for i in range(7):
            with at(p, (0.002 * math.sin(i * 2), 0.002 * math.cos(i * 3), 0.0068 * i), 2 * math.sin(i * 5)):
                puff(p, (-0.062, -0.062, 0), (0.062, 0.062, 0.0066), 0.003, "cloth_plain", srgb(("#cfccc2", "#c6c8c8", "#cfccc2")[i % 3], "cloth_plain"), 0.0)
    with at(p, (-0.16, -0.20, h)):  # an alarm clock that ran down on some morning
        pale = srgb("#a9a491", "enamel")
        with at(p, (0, 0, 0.056), 12), at(p, pitch=90):
            p.lathe([(0.044, -0.022), (0.047, -0.016), (0.047, 0.018), (0.0445, 0.022), (0.041, 0.0185)], "enamel", 28, tint=pale)
            p.lathe([(0.041, 0.018), (0.0005, 0.018)], "paper", 28, tint=srgb("#cfc9b4", "paper"))
            p.lathe([(0.0005, -0.0225), (0.044, -0.022)], "enamel", 28, tint=dim(pale, 0.7))
        with at(p, (0, 0, 0.056), 12):
            for ang, long, t in ((4 * 30 + 9, 0.022, 0.0022), (18 * 6, 0.033, 0.0014)):
                q = math.radians(90 - ang)
                p.tube([(0, -0.0192, 0), (long * math.cos(q), -0.0192, long * math.sin(q))], t, "plastic", 4, srgb("#1c1a18", "plastic"))
            for i in range(12):
                q = i * math.pi / 6
                p.tube([(0.034 * math.cos(q), -0.0184, 0.034 * math.sin(q)), (0.038 * math.cos(q), -0.0184, 0.038 * math.sin(q))], 0.0008, "plastic", 4, srgb("#1c1a18", "plastic"))
            for s in (-1, 1):
                p.tube([(s * 0.024, 0.004, -0.038), (s * 0.032, 0.004, -0.0555)], [0.005, 0.0035], "chrome", 8, BRASS)


def wardrobe(p: Mesh) -> None:
    """Open, and nothing in it but wooden hangers, his on the left, hers on the right, spread evenly; below, in the dust, the shapes of two suitcases, a large one and a small one."""
    wood, w, d, h = WALNUT, 0.52, 0.56, 1.86
    inner = dim(wood, 0.8)
    for x0, x1 in ((-w, -w + 0.02), (w - 0.02, w)):
        p.box((x0, -d, 0.0), (x1, 0, h), "oak", wood, skip="kb")
    soft(p, (-w - 0.02, -d - 0.02, h), (w + 0.02, 0, h + 0.025), 0.006, "oak", wood, "k")
    p.poly([(-w + 0.02, -0.004, 0.09), (w - 0.02, -0.004, 0.09), (w - 0.02, -0.004, h), (-w + 0.02, -0.004, h)], "oak", dim(inner, 0.8))
    p.poly([(-w + 0.02, 0, h - 0.0005), (w - 0.02, 0, h - 0.0005), (w - 0.02, -d, h - 0.0005), (-w + 0.02, -d, h - 0.0005)], "oak", inner)
    p.box((-w + 0.02, -d, 0.0), (w - 0.02, 0, 0.09), "oak", inner, skip="kblr")
    dusty = dim(inner, 1.18)
    level(p, -w + 0.021, -d + 0.004, w - 0.021, -0.006, 0.0906, "oak", dusty)
    for x0, y0, x1, y1 in ((-0.44, -0.50, 0.16, -0.30), (-0.30, -0.24, 0.12, -0.07)):
        level(p, x0, y0, x1, y1, 0.0911, "oak", dim(inner, 0.78))
    p.box((-w + 0.02, -d + 0.03, h - 0.24), (w - 0.02, -0.01, h - 0.222), "oak", inner, skip="klr")
    z = h - 0.30
    p.tube([(-w + 0.02, -d / 2, z), (w - 0.02, -d / 2, z)], 0.0135, "wood_raw", 14, srgb("#9a8458", "wood_raw"), caps=False)
    for i, x in enumerate((-0.41, -0.33, -0.25, -0.17, 0.10, 0.18, 0.26, 0.34, 0.42)):
        beech = srgb(("#a88c5c", "#8f6f46", "#b39a6c")[i % 3], "wood_raw")
        with at(p, (x, -d / 2, z), 90 + 6 * math.sin(i * 4.1)):
            t = np.linspace(-0.4, math.pi * 1.02, 13)
            p.tube(np.vstack([[(0, 0, -0.052), (0, 0, -0.03)], np.c_[-0.0172 * np.cos(t[::-1]) * -1, np.zeros(13), 0.0005 + 0.0172 * np.sin(t[::-1])][::-1]]), 0.0017, "chrome", 6, (0.42, 0.42, 0.41, 0.1))
            q = bend([(-0.205, 0, -0.122), (-0.12, 0, -0.082), (0, 0, -0.054), (0.12, 0, -0.082), (0.205, 0, -0.122)], 3)
            p.tube(q, [0.007, 0.0095, 0.0105, 0.011, *[0.0115] * 5, 0.011, 0.0105, 0.0095, 0.007], "wood_raw", 9, beech)
            if i < 4:
                p.tube([(-0.178, 0, -0.118), (0.178, 0, -0.118)], 0.005, "wood_raw", 8, beech)
    with at(p, (w - 0.004, -d - 0.002, 0), -32):  # inside the open one what she puts on first, and what then
        for i in range(4):
            with at(p, ((w - 0.008) / 2, 0, 1.62 - 0.145 * i)):
                cards.card(p, 0.115, 0.125, lambda b, i=i: cards.dressing(b, i), (0.8, -0.6, 0.4, -1.1)[i], 0.98)
    for s in (-1, 1):  # its doors: one shut, one wide open
        with at(p, (s * (w - 0.004), -d - 0.002, 0), -3 if s < 0 else -32):
            leaf = w - 0.008
            soft(p, (0, -0.018 if s < 0 else 0, 0.03), (leaf, 0.0 if s < 0 else 0.018, h - 0.006), 0.004, "oak", wood)
            with at(p, (leaf - 0.05, -0.018 if s < 0 else 0.018, 1.0), pitch=90 if s < 0 else -90):
                p.lathe([(0.011, 0), (0.007, 0.008), (0.014, 0.018), (0.012, 0.026), (0.0005, 0.028)], "chrome", 14, tint=BRASS)


def bed(p: Mesh) -> None:
    """A double bed, its mattress bare, two blankets and a quilt squared upon it, one pillow; a sheet lies over the pile and does not reach the floor. The head is at the wall on y 0, its middle at x 0."""
    wood, w, long = WALNUT, 0.70, 1.94
    for y, h in ((-0.03, 0.92), (-long - 0.03, 0.52)):
        for s in (-1, 1):
            p.lathe([(0.018, 0), (0.026, 0.05), (0.022, 0.1), (0.024, 0.3), (0.024, h - 0.05), (0.028, h - 0.035), (0.021, h - 0.02), (0.027, h), (0.02, h + 0.022), (0.0005, h + 0.03)], "oak", 16, (s * (w + 0.02), y, 0), wood)
        soft(p, (-w - 0.01, y - 0.012, h - 0.42 if h > 0.6 else 0.2), (w + 0.01, y + 0.012, h - 0.06), 0.006, "oak", wood)
    for s in (-1, 1):
        soft(p, (s * (w + 0.018) - 0.012, -long, 0.24), (s * (w + 0.018) + 0.012, -0.05, 0.36), 0.004, "oak", wood, "fk")
    tick, line = srgb("#c2bba6", "cloth_plain"), srgb("#7f8796", "cloth_plain")
    puff(p, (-w, -long + 0.0, 0.30), (w, -0.06, 0.52), 0.05, "cloth_plain", tick, 0.012, 10)
    for i in range(19):  # the blue lines of ticking, over the top and down the side
        x = -w + 0.05 + (2 * w - 0.1) * i / 18
        k = 0.522 + 0.0105 * (1 - (x / w) ** 2)
        way = [(x, -long + 0.055, 0.5205), (x, -long * 0.75, k + 0.0008), (x, -long * 0.5, k + 0.0012), (x, -long * 0.25, k + 0.0008), (x, -0.115, 0.5205)]
        v = np.array([(q[0] + g * 0.0035, q[1], q[2] + 0.0014) for q in way for g in (-1, 1)])
        p.add(v, [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(4)], "cloth_plain", line)
    with at(p, (0.05, -1.42, 0.536), 2):
        for i, (c, mat, h) in enumerate((("#7a3f38", "wool", 0.07), ("#5f6b58", "wool", 0.06), ("#a59a7e", "cloth_plain", 0.085))):
            with at(p, (0.006 * i, -0.004 * i, sum((0.07, 0.06, 0.085)[:i])), 1.5 * i):
                folded(p, 0.62 - 0.02 * i, 0.44 - 0.02 * i, h, srgb(c, mat), mat, i)


def bedroom(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with on(p, "W", X0, 6.02):
        bed(p)
        a.solid_box(-0.72, -1.98, 0.72, 0, 0.6)
        with at(p, (0.24, -0.33, 0.534), -4):  # one pillow, its slip off
            puff(p, (-0.31, -0.20, 0), (0.31, 0.20, 0.13), 0.06, "cloth_plain", srgb("#c4bda9", "cloth_plain"), 0.02, 8, wob=0.006, seed=3)
        heap = hidden([((-0.27, -1.65, 0.50), (0.37, -1.19, 0.752), 0.04), ((-0.70, -1.94, 0.3), (0.70, -0.06, 0.531), 0.05)])
        covered(p, heap, (1.12, 0.98), 0.80, "band", at_=(0.05, -1.42), turn=5, cell=0.05, seed=22, floor=None, seconds=1.8, back=True, tidy=False)
    with on(p, "W", X0, 5.12):  # his table; hers has left its shape on the other side
        wood = WALNUT
        soft(p, (-0.19, -0.38, 0.56), (0.19, -0.01, 0.58), 0.005, "oak", wood)
        p.box((-0.175, -0.36, 0.42), (0.175, -0.02, 0.56), "oak", dim(wood, 0.92), skip="tb")
        drawer(p, 0.165, 0.12, 0.43, -0.36, 0.0, wood, 0.3)
        for sx in (-1, 1):
            for sy in (-0.345, -0.035):
                p.tube([(sx * 0.162, sy, 0), (sx * 0.162, sy, 0.44)], [0.011, 0.0155], "oak", 10, wood)
        a.solid_box(-0.19, -0.38, 0.19, 0, 0.58)
        with at(p, (0.03, -0.2, 0.58), 15):  # a glass turned over, a ring under it
            p.lathe([(0.0335, 0.0), (0.0345, 0.001), (0.030, 0.10), (0.028, 0.104), (0.0005, 0.104)], "ice", 20, tint=(0.42, 0.44, 0.44, 0.1)) if not p.clear([(0.034, 0.0), (0.030, 0.10), (0.0005, 0.104)], 20) else None
            t = np.linspace(0, 2 * math.pi, 21)
            for r, z in ((0.034, 0.0012), (0.0295, 0.1035)):
                p.tube(np.c_[r * np.cos(t), r * np.sin(t), np.full(21, z)], 0.0011, "glaze", 5, (0.6, 0.62, 0.62, 0), caps=False)
    with on(p, "S", -4.18, 4.82):
        chest(p)
        a.solid_box(-0.41, -0.42, 0.41, 0, 0.9)
    with on(p, "N", -3.62, Y1):
        wardrobe(p)
        a.solid_box(-0.54, -0.58, 0.54, 0, 1.9)
        with at(p, (0.516, -0.562, 0), -32):
            a.solid_box(0, -0.015, 0.5, 0.015, 1.9)
    woven(p, first)


# --- Bath
def rail(p: Mesh, a: Sequence[float], b: Sequence[float]) -> None:
    """A length of water pipe, flanges, white enamel he put on in three coats: it will hold a person."""
    u, v = np.array(a, float), np.array(b, float)
    d = (v - u) / np.linalg.norm(v - u)
    out = np.array([0, -0.062, 0])
    way = bend([u, u + out * 0.72, u + out + d * 0.03, u + out + d * 0.1, v + out - d * 0.1, v + out - d * 0.03, v + out * 0.72, v], 3)
    p.tube(way, 0.0145, "enamel", 14, WHITE_E, caps=False)
    for q in (u, v):
        with at(p, tuple(q), pitch=90):
            p.lathe([(0.034, 0), (0.033, 0.005), (0.018, 0.008), (0.0165, 0.016)], "enamel", 20, tint=WHITE_E)
            for i in range(3):
                t = i * 2.094 + 0.5
                p.lathe([(0.0042, 0.0055), (0.0036, 0.0075), (0.0003, 0.008)], "metal", 8, (0.026 * math.cos(t), 0.026 * math.sin(t), 0), srgb("#8a8880", "metal"))


def tap_top(p: Mesh, dye: str) -> None:
    """A cross of steel, and on its middle a drop of paint: red is hot."""
    p.lathe([(0.013, 0.0), (0.012, 0.012), (0.0085, 0.016), (0.0085, 0.028)], "chrome", 14)
    for i in range(2):
        with at(p, (0, 0, 0.033), 45 + 90 * i):
            p.tube([(-0.026, 0, 0), (-0.022, 0, 0), (0, 0, 0.001), (0.022, 0, 0), (0.026, 0, 0)], [0.0045, 0.0068, 0.0055, 0.0068, 0.0045], "chrome", 10)
    p.lathe([(0.0115, 0.034), (0.0115, 0.0385), (0.0095, 0.0405), (0.0004, 0.041)], "glaze", 18, tint=srgb(dye, "glaze"))


def bath(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with on(p, "E", -0.65, 6.05):
        for x, dye in ((-0.085, "#b02a20"), (0.085, "#2a5fa0")):  # the hot one is on the left
            with at(p, (x, -0.055, 0.80)):
                tap_top(p, dye)
        # The mirror, and a pillow case tacked over it. She had begun to be afraid of the woman in there
        soft(p, (-0.23, -0.022, 1.18), (0.23, 0, 1.78), 0.005, "metal", srgb("#8f8c82", "metal"), "k")
        quad(p, -0.215, 1.195, 0.215, 1.765, "chrome", (0.5, 0.5, 0.5, 0), -0.0225)
        nu, nv = 18, 22
        u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1))
        pins = np.array([-0.93, 0.02, 0.95])
        near = np.abs(u[..., None] - pins).min(-1)
        drop = 0.052 * np.minimum(near / 0.48, 1) ** 1.6  # it sags between its three tacks
        x = 0.262 * u + 0.004 * np.sin(v * 9 + u * 3)
        z = 1.80 - drop - (0.70 - drop * 0.55) * v
        fold = 0.010 * np.sin(u * 8.2 + 1.2 * v) * np.clip(v * 2.2, 0.15, 1) + 0.006 * np.sin(u * 15 + 2) * np.clip(1 - v * 1.4, 0, 1)
        y = -0.029 - 0.010 * (1 + fold / 0.016) - 0.012 * v
        q = np.stack([x, y, z], -1)[::-1]
        rest = np.stack([(u + 1) * 0.262, v * 0.7], -1)
        stripe, linen = srgb("#8fa0b0", "cloth_plain"), srgb("#c6c1b2", "cloth_plain")
        show(p, q, rest, "cloth_plain", hue=lambda i, j: stripe if j in (1, 3) else linen, thick=0.0022, back=False)
        for k in pins:
            with at(p, (0.262 * k, -0.034, 1.796), pitch=90):
                p.lathe([(0.0052, -0.004), (0.0048, 0.0016), (0.0025, 0.0026), (0.0005, 0.003)], "metal", 12, tint=srgb("#a08a50", "metal"))
        # A shelf of glass with two rings of dust where two mugs stood, and one toothbrush's holder, empty
        soft(p, (-0.20, -0.095, 1.055), (0.20, 0, 1.062), 0.0018, "glaze", srgb("#a3a8a0", "glaze"))
        for s in (-1, 1):
            p.tube(bend([(s * 0.17, 0, 1.045), (s * 0.17, -0.05, 1.047), (s * 0.17, -0.088, 1.051)], 3), 0.005, "chrome", 10)
        t = np.linspace(0, 2 * math.pi, 21)
        for x in (-0.09, 0.075):
            r = np.vstack([np.c_[x + k * np.cos(t), -0.05 + k * np.sin(t), np.full(21, 1.0626)] for k in (0.034, 0.028)])
            p.add(r, [(i, i + 1, 22 + i, 21 + i) for i in range(20)], "paper", srgb("#a8a290", "paper"))
        with at(p, (-0.02, -0.29, 0.8005), 35):  # soap, dried and split
            puff(p, (-0.036, -0.024, 0), (0.036, 0.024, 0.017), 0.009, "glaze", srgb("#c2b48c", "glaze"), 0.002, 2)
            for i in range(3):
                p.tube([(-0.02 + 0.014 * i, -0.012, 0.0192), (-0.012 + 0.014 * i, 0.002, 0.0196), (-0.016 + 0.015 * i, 0.013, 0.0190)], 0.0005, "paper", 4, srgb("#6a5a3a", "paper"), caps=False)
    with on(p, "E", -0.65, 6.82):
        rail(p, (-0.20, 0, 0.74), (0.24, 0, 0.74))
    with on(p, "W", -2.45, 6.0):
        rail(p, (-0.28, 0, 0.68), (0.30, 0, 0.90))
    with on(p, "E", -0.65, 7.0, 0.98):  # paper, the last of a roll
        for s in (-1, 1):
            p.tube([(s * 0.066, 0, 0), (s * 0.066, -0.05, 0)], 0.005, "chrome", 10)
        p.tube([(-0.066, -0.05, 0), (0.066, -0.05, 0)], 0.0045, "chrome", 10)
        with at(p, (-0.052, -0.05, -0.012), 90, pitch=90):
            p.lathe([(0.019, 0), (0.024, 0), (0.024, 0.104), (0.019, 0.104)], "paper", 22, tint=srgb("#cfcabc", "paper"))
        quad(p, -0.05, -0.085, 0.052, -0.012, "paper", srgb("#cfcabc", "paper"), -0.0745)
    # On the lid's wall the card, larger than the others; on the wall beside the door two hooks, a belt on one
    with on(p, "S", -2.03, 4.82, 1.60):
        soft(p, (-0.17, -0.014, -0.028), (0.17, 0, 0.028), 0.004, "trim", srgb("#cbc6b6", "trim"), "k")
        for x in (-0.1, 0.1):
            p.tube(bend([(x, -0.014, 0.004), (x, -0.042, -0.004), (x, -0.054, 0.014), (x, -0.05, 0.03)], 3), [0.006, *[0.0042] * 8, 0.005], "chrome", 10)
        blue = srgb("#6f86a0", "wool")
        way = bend([(0.093, -0.050, -0.42), (0.092, -0.052, -0.2), (0.095, -0.050, -0.03), (0.1, -0.050, 0.004), (0.107, -0.046, -0.03), (0.112, -0.044, -0.25), (0.114, -0.044, -0.60)], 4)
        n = len(way)
        for side in (1, -1):
            v = np.vstack([way + (-0.004, -0.0145 * side, 0), way + (0.004, 0.0145 * side, 0)])
            p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "wool", blue, smooth=True)
    # In the tub a stool to sit on, rubber on its feet
    with at(p, (-2.12, 6.12, 0.083), 97), at(p, scale=(0.86, 0.86, 1)):
        white = dim(WHITE_E, 0.95)
        puff(p, (-0.16, -0.125, 0.40), (0.16, 0.125, 0.435), 0.014, "plastic", srgb("#b9b39c", "plastic"), 0.003, 2)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.tube([(sx * 0.13, sy * 0.098, 0.402), (sx * 0.152, sy * 0.118, 0.02)], 0.0105, "enamel", 12, white, caps=False)
                p.lathe([(0.014, 0), (0.0155, 0.008), (0.0145, 0.03)], "rubber", 12, (sx * 0.1525, sy * 0.1185, 0))
    strip(p, [(-1.15, 4.84), (-1.12, 6.40)], z=0.0016, seed=9)
    with at(p, (-1.12, 6.42, 0.0024)):
        p.add(np.array([(-0.075, -0.05, 0), (-0.04, -0.075, 0), (0, 0.0, 0), (0, 0.075, 0), (0.04, -0.075, 0), (0.075, -0.05, 0)]), [(0, 1, 2, 3), (2, 4, 5, 3)], "cloth_plain", TAPE)
    woven(p, first)


__all__ = ["bath", "bedroom", "hall", "hers"]
