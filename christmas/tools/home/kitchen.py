"""The kitchen and the corner where they eat. World axes of the plan, floor at 0. On the table lies what came with the thing the visitor holds in the hand."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from clutter import wall_clock
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL
from living import woven
from rooms import art, crumple, disc_front
from small import (
    LETTERS,
    blob,
    cable,
    flatly,
    ink,
    person,
    photo,
    puff,
    spill,
)
from small import write as pen_write
from things import (
    at,
    ball,
    cells,
    dim,
    disc,
    glow,
    level,
    panel,
    patch,
    quad,
    rod,
    slab,
    table,
)
from walls import BRASS_C, on

OAK: Tint = (0.46, 0.4, 0.34, 0)
PINE: Tint = (0.44, 0.35, 0.27, 0)
"""Cupboards, and the table with its chairs, which have been waxed more often."""
TOP: Tint = (0.5, 0.45, 0.37, 0)
GOLD = srgb("#b8862c")
ALMOND = srgb("#d2c8ae", "trim")
ENAMEL: Tint = (0.62, 0.61, 0.58, 0)
STEEL: Tint = (0.62, 0.62, 0.64, 0)
BLACK = srgb("#17171a", "plastic")
CHECK, CLOTH = srgb("#a83a34", "curtain"), (0.52, 0.5, 0.45, 0)
BACK, RIGHT, LEFT = 7.42, 3.72, -1.80
"""The kitchen's walls."""
FACE, SIDE, HIGH = BACK - 0.62, RIGHT - 0.62, 0.9
"""Front edge of the counter along the back wall and along the right one, and its height."""
SOFFIT, WALLS, UNDER = 2.12, 0.33, 1.42
STOVE = (5.76, 6.52)
TX, TY, TZ = 2.60, 1.42, 0.75
"""Middle of the table and its height."""


def write(p: Mesh, *what: Any, **how: Any) -> float:
    """small.write, but each stroke lies a hair before the last one: where two cross in one plane the light bakes black."""
    n = len(p.verts)
    end = pen_write(p, *what, **how)
    way = p.turned((0, -1, 0)) * 0.00018
    for i, v in enumerate(p.verts[n:]):
        v += way * (i % 3)
    return end


# --- The kitchen, large
def run(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float, doors: int, knob: int = 0) -> None:
    """Cupboard doors side by side on a front at y. knob: side of the first one's, the next has it opposite."""
    for i in range(doors):
        a, b = x0 + (x1 - x0) * i / doors, x0 + (x1 - x0) * (i + 1) / doors
        side = knob or (1 if i % 2 == 0 else -1)
        panel(p, a + 0.007, z0 + 0.007, b - 0.007, z1 - 0.007, "oak", dim(OAK, 0.96 + 0.05 * ((i * 7 + round(x0 * 9)) % 3)), z1 - z0 > 0.4, side, y)


def drawer(p: Mesh, x0: float, x1: float, z0: float, z1: float, y: float) -> None:
    p.box((x0 + 0.007, y - 0.018, z0 + 0.006), (x1 - 0.007, y, z1 - 0.006), "oak", dim(OAK, 1.03), skip="k")
    m = (x0 + x1) / 2
    p.tube([(m - 0.045, y - 0.018, (z0 + z1) / 2), (m - 0.035, y - 0.038, (z0 + z1) / 2 - 0.004), (m + 0.035, y - 0.038, (z0 + z1) / 2 - 0.004), (m + 0.045, y - 0.018, (z0 + z1) / 2)], 0.004, "chrome", 3, BRASS_C, caps=False)


def cupboards(a: Asset) -> None:
    p, y, x = a.near, FACE + 0.03, SIDE + 0.03
    left = 0.85
    # Below, along the back: a door, the pair under the sink, drawers, a door into the corner
    quad(p, left, 0.09, x, HIGH - 0.04, "oak", dim(OAK, 0.72), y)
    quad(p, left, 0, x + 0.07, 0.09, "paint", (0.07, 0.06, 0.05, 0), y + 0.06)
    p.poly([(left, BACK, 0), (left, y, 0), (left, y, HIGH - 0.04), (left, BACK, HIGH - 0.04)], "oak", dim(OAK, 0.8))
    run(p, left + 0.01, 1.21, 0.1, 0.86, y, 1, 1)
    drawer(p, 1.21, 2.19, 0.71, 0.86, y)
    run(p, 1.21, 2.19, 0.1, 0.71, y, 2)
    for i, (z0, z1) in enumerate(((0.1, 0.34), (0.34, 0.54), (0.54, 0.71), (0.71, 0.86))):
        drawer(p, 2.19, 2.66, z0, z1, y - (0.05 if i == 3 else 0))  # the one with the tea towels never shuts
    p.box((2.2, y - 0.05, 0.72), (2.65, y, 0.84), "oak", dim(OAK, 0.6), skip="fkt")
    drawer(p, 2.66, 3.10, 0.71, 0.86, y)
    run(p, 2.66, 3.10, 0.1, 0.71, y, 1, -1)
    # ...and along the garage's wall, the stove between
    with on(p, "E", RIGHT, 0):
        f = -0.59
        for y0, y1 in ((5.45, STOVE[0]), (STOVE[1], y)):
            u, v = -y1, -y0
            quad(p, u, 0.09, v, HIGH - 0.04, "oak", dim(OAK, 0.72), f)
            quad(p, u, 0, v, 0.09, "paint", (0.07, 0.06, 0.05, 0), f + 0.06)
            drawer(p, u, v, 0.71, 0.86, f)
            run(p, u, v, 0.1, 0.71, f, 1, -1 if y0 < 6 else 1)
        p.poly([(-5.45, f, 0), (-5.45, 0, 0), (-5.45, 0, HIGH - 0.04), (-5.45, f, HIGH - 0.04)], "oak", dim(OAK, 0.85))
    # The top: laminate that was the colour of oatmeal; its edge has gone brown where hips have leaned
    lo, sx0, sx1, sy0, sy1 = HIGH - 0.04, 1.29, 2.11, FACE + 0.1, BACK - 0.12
    for x0, y0, x1, y1 in ((left, FACE, sx0, BACK), (sx1, FACE, RIGHT, BACK), (sx0, FACE, sx1, sy0), (sx0, sy1, sx1, BACK), (SIDE, STOVE[1], RIGHT, FACE), (SIDE, 5.44, RIGHT, STOVE[0])):
        level(p, x0, y0, x1, y1, HIGH, "linoleum", TOP)
    edge = dim(TOP, 0.62)
    for v in ([(left, FACE), (SIDE, FACE)], [(SIDE, FACE), (SIDE, STOVE[1])], [(SIDE, STOVE[0]), (SIDE, 5.44)], [(SIDE, 5.44), (RIGHT, 5.44)], [(left, BACK), (left, FACE)]):
        (ax, ay), (bx, by) = v
        p.poly([(ax, ay, lo), (bx, by, lo), (bx, by, HIGH), (ax, ay, HIGH)], "linoleum", edge)
        n = np.array([by - ay, ax - bx]) / math.hypot(bx - ax, by - ay) * 0.0015
        p.poly([(ax + n[0], ay + n[1], HIGH - 0.007), (bx + n[0], by + n[1], HIGH - 0.007), (bx, by, HIGH + 0.0008), (ax, ay, HIGH + 0.0008)], "metal", (0.5, 0.48, 0.44, 0.2))
    for x, ry, r, s in ((1.7, FACE + 0.05, 0.05, 3), (2.75, FACE + 0.16, 0.13, 6), (3.2, 5.6, 0.07, 1)):  # rubbed pale
        spill(p, blob(x, ry, r, s, 12, 0.55 if r < 0.1 else 1), HIGH + 0.0006, "linoleum", dim(TOP, 1.12))
    p.box((left, BACK - 0.018, HIGH), (RIGHT, BACK, HIGH + 0.062), "linoleum", dim(TOP, 0.96), skip="bkr")
    p.box((RIGHT - 0.018, STOVE[1], HIGH), (RIGHT, BACK, HIGH + 0.062), "linoleum", dim(TOP, 0.96), skip="bkr")
    p.box((RIGHT - 0.018, 5.44, HIGH), (RIGHT, STOVE[0], HIGH + 0.062), "linoleum", dim(TOP, 0.96), skip="bkr")
    # Two bowls of steel let into it, the tap over the middle
    rim, m, t = HIGH + 0.004, (sx0 + sx1) / 2, 0.022
    for x0, y0, x1, y1 in ((sx0 - 0.015, sy0 - 0.015, sx1 + 0.015, sy0 + t), (sx0 - 0.015, sy1 - 0.05, sx1 + 0.015, sy1 + 0.015), (sx0 - 0.015, sy0 + t, sx0 + t, sy1 - 0.05), (sx1 - t, sy0 + t, sx1 + 0.015, sy1 - 0.05), (m - t, sy0 + t, m + t, sy1 - 0.05)):
        level(p, x0, y0, x1, y1, rim, "metal", STEEL)
    for x0, x1 in ((sx0 + t, m - t), (m + t, sx1 - t)):
        y0, y1, z, k = sy0 + t, sy1 - 0.05, HIGH - 0.17, 0.02
        v = np.array([(x0, y0, rim), (x1, y0, rim), (x1, y1, rim), (x0, y1, rim), (x0 + k, y0 + k, z), (x1 - k, y0 + k, z), (x1 - k, y1 - k, z), (x0 + k, y1 - k, z)])
        p.add(v, [(4, 5, 6, 7), (1, 0, 4, 5)[::-1], (2, 1, 5, 6)[::-1], (3, 2, 6, 7)[::-1], (0, 3, 7, 4)[::-1]], "metal", dim(STEEL, 0.8))
        disc(p, ((x0 + x1) / 2, (y0 + y1) / 2, z + 0.001), 0.035, "chrome", (0.2, 0.2, 0.2, 0), 8)
    ty = sy1 - 0.015
    p.bevel_box((m - 0.1, ty - 0.022, rim), (m + 0.1, ty + 0.022, rim + 0.022), 0.008, "chrome")
    p.tube([(m, ty, rim), (m, ty, rim + 0.1), (m + 0.02, ty - 0.03, rim + 0.17), (m + 0.06, ty - 0.12, rim + 0.17), (m + 0.075, ty - 0.17, rim + 0.13)], [0.014, 0.012, 0.011, 0.011, 0.012], "chrome", 6)
    for s in (-1, 1):
        p.lathe([(0.014, 0), (0.012, 0.022), (0.022, 0.03), (0.02, 0.05), (0.0005, 0.054)], "chrome", 7, (m + s * 0.085, ty, rim + 0.02))
    # On the wall, and the soffit above them all
    d = BACK - WALLS
    p.box((0.06, d - 0.03, SOFFIT), (RIGHT, BACK, CEIL), "wallpaper", (0.5, 0.42, 0.27, 0), skip="tkr")
    p.box((RIGHT - WALLS - 0.03, 5.44, SOFFIT), (RIGHT, d - 0.03, CEIL), "wallpaper", (0.5, 0.42, 0.27, 0), skip="tkr")
    for x0, x1, z0, n, knob in ((0.06, 1.07, 1.78, 2, 0), (0.84, 1.07, UNDER, 1, -1), (2.335, RIGHT - WALLS, UNDER, 2, 0)):
        z1 = 1.78 if (x0, z0) == (0.84, UNDER) else SOFFIT
        p.box((x0, d, z0), (x1, BACK, z1), "oak", dim(OAK, 0.82), skip="tk")
        run(p, x0, x1, z0, z1, d, n, knob)
    with on(p, "E", RIGHT, 0):
        for y0, y1, z0, n, knob in ((5.45, STOVE[0], UNDER, 1, -1), (STOVE[0], STOVE[1], 1.72, 2, 0), (STOVE[1], d, UNDER, 1, 1)):
            p.box((-y1, -WALLS, z0), (-y0, 0, SOFFIT), "oak", dim(OAK, 0.82), skip="tk")
            run(p, -y1, -y0, z0, SOFFIT, -WALLS, n, knob)
    # Between the two over the sink, a board he sawed in waves
    n, x0, x1 = 24, 1.07, 2.335
    wave = [(x0 + (x1 - x0) * i / n, 2.035 - 0.022 * math.cos(i / n * 6 * math.pi) + 0.03 * abs(2 * i / n - 1) ** 3 * -1) for i in range(n + 1)]
    with at(p, (0, d + 0.01, 0)):
        slab(p, [*wave, (x1, SOFFIT), (x0, SOFFIT)], 0.016, "oak", OAK, True)
    a.solid_box(left, FACE, RIGHT, BACK)
    a.solid_box(SIDE, 5.44, RIGHT, FACE)


def stove(a: Asset) -> None:
    """Harvest gold, of 1974, and it will see them all out. Its hood's bulb is what they leave on at night."""
    p = a.near
    y = (STOVE[0] + STOVE[1]) / 2
    w = 0.372
    with on(p, "E", RIGHT, y):
        f, z = -0.645, HIGH + 0.006
        p.box((-w, f, 0.08), (w, 0, z - 0.03), "paint", GOLD, skip="kbt")
        p.bevel_box((-w - 0.003, f - 0.012, z - 0.03), (w + 0.003, -0.02, z), 0.008, "paint", GOLD)
        p.bevel_box((-w + 0.012, f - 0.022, 0.27), (w - 0.012, f, 0.8), 0.008, "paint", dim(GOLD, 1.05))
        quad(p, -0.2, 0.4, 0.2, 0.62, "chrome", (0.35, 0.33, 0.3, 0), f - 0.0225)
        quad(p, -0.19, 0.41, 0.19, 0.61, "glass_dark", PLAIN, f - 0.023)
        p.box((-w + 0.012, f - 0.016, 0.1), (w - 0.012, f, 0.25), "paint", GOLD, skip="k")
        p.tube([(-w + 0.05, f - 0.02, 0.735), (-w + 0.07, f - 0.058, 0.735), (w - 0.07, f - 0.058, 0.735), (w - 0.05, f - 0.02, 0.735)], 0.011, "chrome", 6, caps=False)
        for i, (bx, by, r) in enumerate(((-0.18, -0.48, 0.1), (0.18, -0.48, 0.078), (-0.18, -0.21, 0.078), (0.18, -0.21, 0.1))):
            p.lathe([(r * 1.1, z + 0.007), (r * 0.3, z + 0.001)], "chrome", 12, (bx, by, 0), (0.42, 0.4, 0.36, 0))
            p.lathe([(r * 1.18, z + 0.001), (r * 1.1, z + 0.007)], "chrome", 12, (bx, by, 0), (0.42, 0.4, 0.36, 0))
            for k in (0.25, 0.55, 0.85) if i in (1, 2) else (0.85,):  # two of them have something standing on them
                p.lathe([(r * (k + 0.17), z + 0.009), (r * (k + 0.02), z + 0.0125)], "metal", 12, (bx, by, 0), (0.05, 0.045, 0.045, 0))
        # Its back, with the clock and six knobs
        p.box((-w, -0.075, z), (w, 0, z + 0.2), "paint", GOLD, skip="kb")
        quad(p, -w + 0.02, z + 0.03, w - 0.02, z + 0.175, "chrome", (0.3, 0.29, 0.27, 0), -0.0755)
        quad(p, -0.1, z + 0.045, 0.1, z + 0.16, "plastic", srgb("#1c1a18", "plastic"), -0.0762)
        disc_front(p, 0, -0.0768, z + 0.103, 0.045, srgb("#d8d0b8"), 12)
        for turn, long, wide in ((11.87 / 12, 0.024, 0.003), (52 / 60, 0.037, 0.0022)):
            q = turn * 2 * math.pi
            c, s = math.cos(q), math.sin(q)
            p.poly([(wide * c, -0.0775, z + 0.103 - wide * s), (long * s, -0.0775, z + 0.103 + long * c), (-wide * c, -0.0775, z + 0.103 + wide * s)], "plastic", BLACK)
        for i, x in enumerate((-0.31, -0.235, -0.16, 0.16, 0.235, 0.31)):
            with at(p, (x, -0.0755, z + 0.1), pitch=90):
                p.lathe([(0.021, 0), (0.017, 0.018), (0.0005, 0.02)], "plastic", 6, tint=BLACK)
                p.box((-0.0025, 0.004, 0.019), (0.0025, 0.017, 0.0215), "plastic", ENAMEL)
    # The hood
    with on(p, "E", RIGHT, y):
        z0, z1, h = 1.56, 1.72, -0.46
        v = np.array([(-w, h, z0), (w, h, z0), (w, 0, z0), (-w, 0, z0), (-w, h, z0 + 0.06), (w, h, z0 + 0.06), (w, h + 0.13, z1), (-w, h + 0.13, z1), (w, 0, z1), (-w, 0, z1)])
        p.add(v, [(0, 1, 5, 4), (4, 5, 6, 7), (1, 2, 8, 6, 5), (3, 0, 4, 7, 9), (7, 6, 8, 9)], "paint", GOLD)
        p.add(v[:4] + (0, 0, 0.012), [(3, 2, 1, 0)], "metal", (0.4, 0.38, 0.34, 0))
        p.poly([(-0.12, h + 0.05, z0 + 0.01), (-0.12, h + 0.19, z0 + 0.01), (0.12, h + 0.19, z0 + 0.01), (0.12, h + 0.05, z0 + 0.01)], "lit", glow("#ffcf90", 3.0))
        for x in (0.22, 0.27):
            p.box((x - 0.012, h - 0.006, z0 + 0.022), (x + 0.012, h, z0 + 0.038), "plastic", BLACK, skip="k")
        a.lamp("ceiling", (0, h + 0.12, z0 - 0.05), 0.28, (1, 0.5, 0.17), 0.06, "kitchen")


def fridge(a: Asset) -> None:
    p = a.near
    p.box((0.085, 6.76, 0.02), (0.815, BACK - 0.03, 1.695), "trim", ALMOND, skip="kb")
    p.bevel_box((0.08, 6.69, 0.09), (0.82, 6.757, 1.165), 0.014, "trim", ALMOND)
    p.bevel_box((0.08, 6.69, 1.177), (0.82, 6.757, 1.7), 0.014, "trim", ALMOND)
    quad(p, 0.09, 0.02, 0.81, 0.085, "plastic", BLACK, 6.75)
    for z0, z1 in ((0.72, 1.13), (1.21, 1.44)):
        p.tube([(0.125, 6.692, z0), (0.125, 6.645, z0 + 0.03), (0.125, 6.645, z1 - 0.03), (0.125, 6.692, z1)], 0.0105, "chrome", 5, caps=False)
    a.solid_box(0.06, 6.68, 0.85, BACK)
    a.sound("hum", (0.45, 7.2, 0.3))


def laundry(a: Asset) -> None:
    """The washer is new, the dryer has outlived two of them."""
    p = a.near
    for y, t, dryer in ((4.79, ENAMEL, False), (5.49, ALMOND, True)):
        with on(p, "W", LEFT, y):
            f = -0.66
            p.box((-0.335, f, 0.05), (0.335, -0.02, 0.89), "trim", t, skip="kbt")
            quad(p, -0.32, 0, 0.32, 0.05, "plastic", BLACK, f + 0.05)
            p.bevel_box((-0.338, f - 0.006, 0.885), (0.338, -0.02, 0.92), 0.01, "trim", t)
            p.box((-0.335, -0.16, 0.92), (0.335, -0.02, 1.08), "trim", dim(t, 0.95), skip="kb")
            quad(p, -0.31, 0.94, 0.31, 1.06, "plastic", srgb("#3a3630" if dryer else "#8a9098", "plastic"), -0.161)
            for x in ((-0.2, 0.22) if dryer else (0.2, 0.08, -0.1)):
                with at(p, (x, -0.161, 1.0), pitch=90):
                    p.lathe([(0.03, 0), (0.024, 0.022), (0.0005, 0.024)], "chrome", 7)
            if dryer:
                p.bevel_box((-0.24, f - 0.014, 0.3), (0.24, f, 0.76), 0.012, "trim", t)
                p.box((0.14, f - 0.026, 0.68), (0.21, f - 0.013, 0.7), "chrome", skip="k")
            else:
                level(p, -0.28, f + 0.05, 0.28, -0.2, 0.9206, "trim", dim(t, 0.9))
                level(p, -0.275, f + 0.055, 0.275, -0.205, 0.9212, "trim", t)
    a.solid_box(LEFT, 4.44, LEFT + 0.67, 5.85)


# --- The kitchen, small
def baking(a: Asset) -> None:
    """Where the girl stood on a chair: one half iced under her knife, six done, seven bare, and everything white."""
    p, rng = a.near, np.random.default_rng(24)
    ice = ("#dcd8cc", "#b02a2a", "#2f7a44")
    with at(p, (0, 0, HIGH)):
        flour: Tint = (0.62, 0.6, 0.56, 0)
        for x, y, r, k in ((2.60, 6.93, 0.095, 2), (2.74, 6.87, 0.05, 5), (3.08, 6.98, 0.05, 1), (2.5, 6.855, 0.03, 8)):
            spill(p, blob(x, y, r, k, 11, 0.7), 0.0012 + k * 1e-4, "trim", flour)
        with at(p, (2.38, 7.08, 0), -7):  # the sheet from the oven
            tin: Tint = (0.3, 0.29, 0.28, 0)
            p.box((-0.19, -0.135, 0.002), (0.19, 0.135, 0.006), "metal", tin, skip="b")
            for x0, y0, x1, y1 in ((-0.195, -0.14, 0.195, -0.135), (-0.195, 0.135, 0.195, 0.14), (-0.195, -0.135, -0.19, 0.135), (0.19, -0.135, 0.195, 0.135)):
                p.box((x0, y0, 0), (x1, y1, 0.02), "metal", dim(tin, 1.3), skip="b")
            for i in range(8):
                if i == 5:  # his crumbs
                    continue
                with at(p, (-0.138 + 0.092 * (i % 4), -0.064 + 0.125 * (i // 4), 0.0062), float(rng.uniform(-25, 25))), at(p, pitch=-90):
                    biscuit(p, ("star", "tree", "man", "tree", "man", "star", "star", "tree")[i], 0.042)
        with at(p, (2.90, 7.12, 0), 11):  # the rack
            wire: Tint = (0.3, 0.3, 0.31, 0)
            p.tube([(-0.17, -0.115, 0.03), (0.17, -0.115, 0.03), (0.17, 0.115, 0.03), (-0.17, 0.115, 0.03), (-0.17, -0.115, 0.03)], 0.0025, "chrome", 3, wire, caps=False)
            for i in range(9):
                p.tube([(-0.15 + 0.0375 * i, -0.115, 0.032), (-0.15 + 0.0375 * i, 0.115, 0.032)], 0.0013, "chrome", 3, wire, caps=False)
            for x in (-0.16, 0.16):
                for y in (-0.1, 0.1):
                    p.tube([(x, y, 0), (x, y, 0.03)], 0.0025, "chrome", 3, wire, caps=False)
            for i in range(6):
                with at(p, (-0.108 + 0.105 * (i % 3), -0.055 + 0.112 * (i // 3), 0.034), float(rng.uniform(-30, 30))), at(p, pitch=-90):
                    biscuit(p, ("tree", "star", "man", "star", "man", "tree")[i], 0.045, ice[(2, 0, 0, 1, 0, 2)[i]], ("#c02a2a", "#2050a0", "#c02a2a", "#e0d8c0", "#20803a", "#d8a020")[i])
        with at(p, (2.61, 6.915, 0.003), -8), at(p, pitch=-90):  # the one she was at: iced down to its belt
            biscuit(p, "man", 0.052)
            p.poly([(0.052 * x * 0.82, -0.0073, 0.052 * z * 0.82) for x, z in ((-0.33, 0.02), (-0.1, -0.06), (0.12, 0.05), (0.3, 0.0), (0.8, 0.08), (0.75, 0.34), (0.3, 0.36), (0.32, 0.75), (0, 1), (-0.32, 0.75), (-0.3, 0.36), (-0.75, 0.34), (-0.8, 0.08))], "trim", srgb(ice[0], "trim"))
        with at(p, (2.70, 6.90, 0.004), 118):  # her knife, icing on its blade
            p.tube([(-0.09, 0, 0.004), (0.0, 0, 0.004)], [0.007, 0.005], "oak", 5, (0.3, 0.22, 0.16, 0))
            p.poly([(0, -0.008, 0.005), (0.085, -0.008, 0.003), (0.095, 0, 0.003), (0.085, 0.008, 0.003), (0, 0.008, 0.005)], "chrome")
            p.poly([(0.045, -0.009, 0.006), (0.09, -0.0085, 0.0055), (0.098, 0.001, 0.0055), (0.08, 0.009, 0.006), (0.05, 0.004, 0.006)], "trim", srgb(ice[0], "trim"))
        for x, y, r, hue, c in ((2.48, 6.885, 0.052, "#34507a", 0), (2.775, 6.955, 0.04, "#d8c890", 1), (2.86, 6.90, 0.04, "#7a9a6a", 2)):  # three bowls
            with at(p, (x, y, 0)):
                p.lathe([(r * 0.55, 0), (r * 0.9, r * 0.42), (r, r * 0.95), (r * 0.93, r * 0.95), (r * 0.8, r * 0.5)], "trim", 11, tint=srgb(hue, "trim"))
                disc(p, (0, 0, r * 0.52), r * 0.84, "trim", srgb(ice[c], "trim"), 9)
                if c != 1:
                    p.tube([(-0.2 * r, 0, r * 0.6), (r * 1.5, 0.4 * r, r * 1.65)], [0.005, 0.0035], "chrome", 4)
        with at(p, (3.06, 7.29, 0), -12):  # flour, the sack rolled down
            k: Tint = ink("#d8ccb0")
            p.box((-0.058, -0.038, 0), (0.058, 0.038, 0.17), "paper", k, skip="bt")
            p.box((-0.062, -0.043, 0.158), (0.062, 0.043, 0.185), "paper", dim(k, 0.86), skip="bt")
            level(p, -0.058, -0.038, 0.058, 0.038, 0.15, "trim", flour)
            quad(p, -0.056, 0.03, 0.056, 0.085, "paper", ink("#a02c28"), -0.0385)
            write(p, "FLOUR", 0, 0.046, 0.021, ink("#e8e2d0"), -0.039, 0.2, middle=True)
        with at(p, (3.32, 6.93, 0.027), -38):
            p.tube([(-0.2, 0, 0), (-0.17, 0, 0), (-0.135, 0, 0), (-0.128, 0, 0), (0.128, 0, 0), (0.135, 0, 0), (0.17, 0, 0), (0.2, 0, 0)], [0.008, 0.013, 0.008, 0.027, 0.027, 0.008, 0.013, 0.008], "oak", 8, (0.6, 0.5, 0.42, 0))
        for i in range(12):  # sprinkles that rolled
            x, y = float(rng.uniform(2.5, 2.86)), float(rng.uniform(6.84, 6.99))
            level(p, x, y, x + 0.004, y + 0.0025, 0.003, "plastic", srgb(("#c02a2a", "#20803a", "#d8a020", "#2050a0")[i % 4], "plastic"))
    # One of the four chairs, pushed up to the counter; two small feet in flour on its seat, a hand on the cupboard
    with at(p, (2.60, 6.515, 0), 171):
        windsor(p)
        a.solid_circle((0, 0), 0.21, 0.95)
        for x, y, yaw in ((-0.045, 0.02, 186), (0.05, -0.01, 171)):
            with at(p, (x, y, 0.4465), yaw, scale=(0.62, 0.62, 1)):
                p.poly([(q[0], q[1], 0) for q in ((-0.03, 0.0), (0.03, -0.005), (0.045, 0.06), (0.036, 0.13), (0.0, 0.15), (-0.034, 0.13), (-0.044, 0.06))], "trim", (0.55, 0.52, 0.47, 0))
                p.poly([(q[0], q[1], 0) for q in ((-0.027, -0.1), (0.0, -0.115), (0.027, -0.1), (0.027, -0.03), (-0.027, -0.03))], "trim", (0.55, 0.52, 0.47, 0))


def by_the_sink(a: Asset) -> None:
    p = a.near
    # The rack for the bottles: four stand on their heads, a ring and its teat lie by
    with at(p, (1.045, 7.08, HIGH), 4):
        t = srgb("#c8d0cc", "plastic")
        p.box((-0.15, -0.2, 0.0), (0.15, 0.2, 0.012), "plastic", t, skip="b")
        for x0, y0, x1, y1 in ((-0.155, -0.205, 0.155, -0.198), (-0.155, 0.198, 0.155, 0.205), (-0.155, -0.198, -0.148, 0.198), (0.148, -0.198, 0.155, 0.198)):
            p.box((x0, y0, 0), (x1, y1, 0.035), "plastic", t, skip="b")
        for i, (x, y, hue) in enumerate(((-0.085, 0.13, "#d88a9a"), (0.0, 0.14, "#6a9ac0"), (0.085, 0.12, "#d8b84a"), (-0.03, 0.045, "#6a9ac0"))):
            with at(p, (x, y, 0.012), 25 * i):
                p.lathe([(0.021, 0), (0.021, 0.022), (0.03, 0.036), (0.03, 0.138), (0.0005, 0.143)], "trim", 8, tint=(0.52, 0.55, 0.56, 0))
                for z in (0.062, 0.084, 0.106):  # ounces
                    quad(p, -0.008, z, 0.008, z + 0.0024, "plastic", srgb(hue, "plastic"), -0.0306)
        for x, y, hue in ((0.07, 0.03, "#d88a9a"), (0.095, -0.05, "#6a9ac0"), (0.04, -0.06, "#d8b84a")):
            p.lathe([(0.025, 0.012), (0.024, 0.028), (0.011, 0.038), (0.006, 0.058), (0.0005, 0.063)], "plastic", 7, (x, y, 0), srgb(hue, "plastic"))
        with at(p, (-0.085, -0.09, 0.012)):  # and two plates, a small one in front
            for i, r in enumerate((0.105, 0.085)):
                with at(p, (0.05 * i, 0, r), 88, pitch=80):
                    p.lathe([(r, 0.012), (r * 0.62, 0), (0.0005, 0)], "trim", 12, tint=(0.55, 0.54, 0.5, 0))
                    p.lathe([(0.0005, -0.004), (r, 0.0115)], "trim", 12, tint=(0.52, 0.51, 0.48, 0))
    # In the left bowl what the dough was made in; at the tap a brush, soap, a cloth over the edge
    with at(p, (1.50, 7.08, HIGH - 0.168)):
        p.lathe([(0.05, 0), (0.095, 0.045), (0.124, 0.104), (0.113, 0.1), (0.085, 0.045)], "trim", 12, tint=srgb("#c8bfa4", "trim"))
        disc(p, (0, 0, 0.055), 0.092, "trim", (0.44, 0.45, 0.45, 0), 10)
        p.tube([(-0.02, 0.0, 0.06), (0.15, 0.06, 0.2)], [0.007, 0.008], "oak", 5, (0.42, 0.32, 0.24, 0))
    with at(p, (1.955, 7.325, HIGH + 0.004)):
        p.lathe([(0.028, 0), (0.028, 0.12), (0.012, 0.14), (0.012, 0.165), (0.0005, 0.168)], "plastic", 9, tint=srgb("#3a8a4a", "plastic"))
        p.lathe([(0.0287, 0.03), (0.0287, 0.095)], "paper", 9, tint=ink("#d8d8c0"))
    ribbon(p, [(1.98, 6.98, HIGH - 0.05), (1.98, 6.915, HIGH + 0.008), (1.98, 6.84, HIGH + 0.006), (1.98, 6.792, HIGH - 0.004), (1.98, 6.788, HIGH - 0.12)], 0.17, "cloth_plain", (CHECK, CLOTH, CHECK, CLOTH, CHECK), [(0, 1, 0.2), (0, 0, 1), (0, 0, 1), (0, -0.7, 0.7), (0, -1, 0)], 2)
    # On the sill: one candle for the window, a stone of an avocado that will never sprout, a snowman of clay
    with on(p, "N", 1.70, BACK):
        with at(p, (0.0, 0.03, 1.053)):
            cream = srgb("#d8cba8", "trim")
            p.lathe([(0.036, 0), (0.034, 0.01), (0.009, 0.02), (0.009, 0.127)], "trim", 8, tint=cream)
            a.bulb("c7", "white", (0, 0, 0.127), (0, 0, 1), string=46)
            cable(p, [(0.03, 0, 0.006), (0.2, -0.02, 0.005), (0.44, -0.03, 0.005), (0.56, -0.05, -0.02), (0.585, -0.012, -0.03)], 0.002, cream, 3, 2)
        with at(p, (0.3, 0.03, 1.053)):
            glass(p, 0.075)
            ball(p, (0, 0, 0.078), 0.022, "oak", (0.4, 0.28, 0.2, 0), 7, 4, 1.25)
            for q in (0.4, 2.5, 4.6):
                p.tube([(0.018 * math.cos(q), 0.018 * math.sin(q), 0.08), (0.042 * math.cos(q), 0.042 * math.sin(q), 0.084)], 0.0011, "oak", 3, caps=False)
        with at(p, (-0.32, 0.03, 1.053), 15):
            ball(p, (0, 0, 0.022), 0.024, "trim", ENAMEL, 7, 3)
            ball(p, (0.003, 0, 0.056), 0.016, "trim", ENAMEL, 6, 3)
            p.lathe([(0.018, 0.067), (0.011, 0.069), (0.012, 0.085), (0.0005, 0.085)], "paint", 6, (0.004, 0, 0), BLACK)
        with at(p, (0, -0.062, 0)):
            checked(p, -0.64, 0.64, 1.79, 2.09, 7, 0.016, 3)
    # Over it on the soffit, the clock, eight minutes to
    with on(p, "N", 1.70, BACK - WALLS - 0.03, 2.27):
        wall_clock(p, 0.125, 11, 52, "#7a3a24", "#d8d0b8")


def by_the_stove(a: Asset) -> None:
    p = a.near
    with on(p, "E", RIGHT, 0):
        y = -(STOVE[0] + STOVE[1]) / 2
        with at(p, (y - 0.18, -0.48, HIGH + 0.019), 0):  # cocoa with a skin on it, the spoon left standing
            r, t = 0.092, srgb("#7a2420")
            p.lathe([(r * 0.92, 0), (r, 0.012), (r, 0.095), (r + 0.005, 0.099), (r - 0.003, 0.099), (r - 0.003, 0.05)], "paint", 16, tint=t)
            disc(p, (0, 0, 0.062), r - 0.002, "paint", srgb("#4a2814"), 16)
            p.poly([(q[0], q[1], 0.0625) for q in blob(0.012, -0.008, 0.05, 3, 11)], "paint", srgb("#6a4028"))
            p.tube([(-r, 0.0, 0.08), (-r - 0.06, -0.035, 0.094), (-r - 0.17, -0.105, 0.1)], [0.007, 0.01, 0.0115], "plastic", 6, BLACK)
            p.tube([(0.035, 0.0, 0.055), (0.085, 0.045, 0.105), (0.155, 0.105, 0.175)], [0.007, 0.006, 0.008], "oak", 5, (0.42, 0.32, 0.24, 0))
        with at(p, (y + 0.18, -0.21, HIGH + 0.02), 20):  # the kettle
            t = srgb("#c8bfa4", "trim")
            p.lathe([(0.075, 0), (0.09, 0.025), (0.085, 0.075), (0.042, 0.117), (0.012, 0.122), (0.014, 0.14), (0.0005, 0.143)], "trim", 11, tint=t)
            p.tube([(0.075, 0, 0.055), (0.12, 0, 0.095), (0.132, 0, 0.115)], [0.018, 0.011, 0.009], "trim", 6, t)
            p.tube([(-0.06, 0, 0.09), (-0.055, 0, 0.17), (0.0, 0, 0.19), (0.055, 0, 0.17), (0.05, 0, 0.1)], 0.007, "oak", 4, PINE, caps=False)
        # A towel over the oven's bar
        f = -0.645 - 0.058
        p.grid(lambda u, v: np.c_[y + 0.02 + (u - 0.5) * 0.19, f - 0.0135 - 0.004 * np.sin(u * 11) * (1 - v), 0.43 + 0.318 * v], 5, 1, "cloth_plain", srgb("#c8c0a8", "cloth_plain"))
        for z in (0.47, 0.49, 0.52):
            quad(p, y - 0.074, z, y + 0.114, z + 0.009, "cloth_plain", srgb("#2f5a3a" if z == 0.49 else "#9a2a2a", "cloth_plain"), f - 0.0185)
        level(p, y - 0.075, f - 0.0135, y + 0.115, f + 0.012, 0.7475, "cloth_plain", srgb("#c8c0a8", "cloth_plain"))
        # Beside it a crock of spoons, the tin the cocoa came in, two mugs that were not used
        with at(p, (-5.60, -0.2, HIGH)):
            p.lathe([(0.055, 0), (0.062, 0.02), (0.06, 0.14), (0.064, 0.15), (0.054, 0.15), (0.052, 0.1)], "trim", 11, tint=srgb("#9a8a6a", "trim"))
            for i, (q, h) in enumerate(((0.3, 0.3), (1.6, 0.27), (2.9, 0.31), (4.2, 0.26), (5.3, 0.29))):
                c, d = math.cos(q), math.sin(q)
                hue = ("oak", (0.5, 0.4, 0.3, 0)) if i != 2 else ("plastic", BLACK)
                p.tube([(0.015 * c, 0.015 * d, 0.05), (0.05 * c, 0.05 * d, h - 0.05), (0.057 * c, 0.057 * d, h - 0.02), (0.06 * c, 0.06 * d, h)], [0.0045, 0.0045, 0.018, 0.012], hue[0], 5, hue[1])
        with at(p, (-5.62, -0.41, HIGH), -15):
            p.lathe([(0.042, 0), (0.042, 0.13), (0.045, 0.131), (0.045, 0.145), (0.0005, 0.146)], "paint", 11, tint=srgb("#4a2414"))
            p.lathe([(0.0425, 0.03), (0.0425, 0.105)], "paper", 11, tint=ink("#c8a050"))
            write(p, "COCOA", 0, 0.058, 0.014, ink("#4a2414"), -0.0435, 0.2, middle=True)
        for i, (y0, x0, r, tall) in enumerate(((-6.61, -0.15, 0.07, 0.2), (-6.75, -0.17, 0.06, 0.165))):  # tins for sugar and tea
            t = srgb("#b8a070", "trim")
            p.lathe([(r, 0), (r, tall), (r * 1.05, tall), (r * 1.05, tall + 0.025), (0.014, tall + 0.034), (0.018, tall + 0.05), (0.0005, tall + 0.055)], "trim", 11, (y0, x0, HIGH), t)
            disc_front(p, y0, x0 - r - 0.0015, HIGH + tall * 0.5, r * 0.55, srgb("#7a3a24"), 8)
    # The radio in the corner, its dial alight: carols, very low
    with at(p, (3.43, 7.15, HIGH), -45):
        p.bevel_box((-0.145, -0.045, 0.006), (0.145, 0.045, 0.165), 0.012, "walnut", (0.7, 0.6, 0.5, 0))
        quad(p, -0.13, 0.02, 0.03, 0.15, "cloth_plain", srgb("#8a7450", "cloth_plain"), -0.0458)
        for i in range(7):
            quad(p, -0.13, 0.03 + 0.018 * i, 0.03, 0.033 + 0.018 * i, "metal", srgb("#5a4a30", "metal"), -0.0464)
        quad(p, 0.042, 0.095, 0.132, 0.145, "lit", glow("#ffb050", 0.55), -0.0458)
        lines(p, 0.048, 0.127, 0.13, 2, 0.018, "#3a2010", -0.0464, 0.004)
        quad(p, 0.074, 0.098, 0.0765, 0.142, "paint", srgb("#c02a20"), -0.047)
        for x in (0.062, 0.112):
            with at(p, (x, -0.045, 0.055), pitch=90):
                p.lathe([(0.019, 0), (0.016, 0.016), (0.0005, 0.018)], "chrome", 8, tint=BRASS_C)
        p.tube([(0.12, 0.03, 0.16), (0.2, 0.03, 0.42)], 0.0018, "chrome", 3, caps=False)
        a.sound("music", (0, -0.05, 0.1))


def shift_plan(p: Mesh) -> None:
    """Four weeks from the ward, run off on a machine; her line is marked."""
    w, h = 0.23, 0.165
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", (0.95, 0.95, 0.9, 0))
    write(p, "DECEMBER   WARD 4", -w / 2 + 0.01, h / 2 - 0.02, 0.0095, ink("#3a3a40"), -0.0005, 0.16)
    x0, step, z0, row = -w / 2 + 0.046, 0.0126, h / 2 - 0.032, 0.0205
    p.poly([(-w / 2 + 0.005, -0.0004, z0 - row * 3), (w / 2 - 0.004, -0.0004, z0 - row * 3), (w / 2 - 0.004, -0.0004, z0 - row * 2), (-w / 2 + 0.005, -0.0004, z0 - row * 2)], "paper", ink("#d8cc60"))
    for i in range(7):
        quad(p, -w / 2 + 0.005, z0 - row * i, w / 2 - 0.004, z0 - row * i + 0.0009, "paper", ink("#8a8a8a"), -0.0008)
    for i in range(15):
        quad(p, x0 + step * i, z0 - row * 6, x0 + step * i + 0.0009, z0, "paper", ink("#8a8a8a"), -0.0008)
    for j in range(6):
        quad(p, -w / 2 + 0.008, z0 - row * (j + 0.65), -w / 2 + 0.008 + 0.024 + 0.006 * (j * 5 % 3), z0 - row * (j + 0.4), "paper", ink("#5a5a5e"), -0.0008)
        for i in range(14):
            if (j == 2 and i in (0, 1, 2, 7, 8, 9)) or (j != 2 and (i * 3 + j * 5) % 7 == 0):
                write(p, "N", x0 + step * i + 0.003, z0 - row * (j + 0.8), 0.011, ink("#b01c1c" if j == 2 else "#4a4a50"), -0.001, 0.17)
            elif (i + j * 2) % 5 == 0 and j != 2:
                write(p, "D", x0 + step * i + 0.003, z0 - row * (j + 0.8), 0.011, ink("#4a4a50"), -0.001, 0.13)


def on_the_fridge(a: Asset) -> None:
    p, rng = a.near, np.random.default_rng(17)
    magnet = lambda x, z, hue: ball(p, (x, -0.004, z), 0.0105, "plastic", srgb(hue, "plastic"), 6, 2)
    with on(p, "N", 0.45, 6.6893):
        with at(p, (0.06, -0.0008, 1.535), roll=2.5):  # for her, where she looks first
            w, h, red = 0.24, 0.2, ink("#b01c28")
            sheet_ = [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)]
            p.poly(sheet_, "paper", (1, 0.96, 0.84, 0))
            for i in range(7):
                quad(p, -w / 2, -0.08 + 0.024 * i, w / 2, -0.0792 + 0.024 * i, "paper", ink("#a8c0d0"), -0.0004)
            write(p, "MOM", 0.002, 0.04, 0.038, red, -0.0008, 0.15, 0.1, rng, middle=True)
            write(p, "WE SAVED", 0.004, -0.013, 0.027, ink("#24407a"), -0.0008, 0.15, 0.13, rng, middle=True)
            write(p, "YOU SOME", 0.0, -0.057, 0.027, ink("#24407a"), -0.0008, 0.15, 0.13, rng, middle=True)
            write(p, "*", 0.086, -0.095, 0.022, red, -0.0008, 0.2)
        magnet(0.055, 1.625, "#c02020")
        art(p, -0.17, 1.58, 0.15, 0.19, -0.002, 3, rng)
        art(p, 0.27, 1.5, 0.13, 0.17, -0.002, 1, rng)
        for i, (ch, x, z, hue, roll) in enumerate((("N", -0.16, 1.235, "#c02020", 4), ("O", -0.115, 1.24, "#2050a0", 0), ("E", -0.07, 1.232, "#7a2f7a", -8), ("L", -0.025, 1.238, "#20803a", 5), ("H", 0.09, 1.3, "#d06020", 24), ("W", 0.2, 1.225, "#2050a0", -170), ("3", 0.285, 1.27, "#c02020", 12), ("B", 0.22, 0.42, "#d8a020", 75), ("A", 0.05, 0.34, "#c02020", 160), ("X", 0.12, 0.5, "#20803a", 20), ("Z", -0.1, 0.44, "#2050a0", -40))):
            with at(p, (x, -0.0012 - 0.0001 * i, z), roll=roll):  # high up a word, low down what the baby can reach
                bar = 0
                for line in LETTERS[ch]:  # each stroke a hair before the last, or their overlaps bake black
                    for (u0, v0), (u1, v1) in pairwise(line):
                        b0, b1 = np.array([u0 - 2, v0]) * 0.0062, np.array([u1 - 2, v1]) * 0.0062
                        way = (b1 - b0) / np.linalg.norm(b1 - b0) * 0.0042
                        n = np.array([-way[1], way[0]])
                        p.poly([(c[0], -0.004 - 0.0004 * bar, c[1]) for c in (b0 - way - n, b1 + way - n, b1 + way + n, b0 - way + n)], "plastic", srgb(hue, "plastic"))
                        bar += 1
        with at(p, (0.13, -0.001, 1.04), roll=-1.2):
            shift_plan(p)
        magnet(0.05, 1.115, "#2050a0"), magnet(0.21, 1.112, "#20803a")
        art(p, -0.14, 0.98, 0.22, 0.17, -0.002, 2, rng)
        art(p, -0.13, 0.75, 0.2, 0.15, -0.002, 0, rng)
        for i, (x, z, roll, hue) in enumerate(((0.1, 0.8, 5, "#d8d060"), (0.11, 0.785, -7, "#d8d4c4"), (0.21, 0.81, 3, "#d89a8a"))):  # coupons, dashed round, for things they were going to buy
            with at(p, (x, -0.001 - 0.0008 * i, z), roll=roll):
                quad(p, -0.045, -0.032, 0.045, 0.032, "paper", ink(hue))
                write(p, ("50 OFF", "2 FOR 1", "SAVE 35")[i], 0, -0.004, 0.0135, ink("#a02020"), -0.0004, 0.2, middle=True)
                lines(p, -0.038, 0.038, -0.015, 2, 0.007, "#6a6a66")
        magnet(0.11, 0.822, "#d8a020"), magnet(0.21, 0.835, "#c02020")
        with at(p, (0.24, -0.003, 0.66), roll=-4):  # her, at this counter, last year
            quad(p, -0.045, -0.055, 0.045, 0.055, "paper", (1, 0.98, 0.94, 0))
            quad(p, -0.038, -0.036, 0.038, 0.047, "paper", ink("#6a5a44"), -0.0004)
            person(p, 0, -0.036, 0.068, "#a83a34", "#6a4424", -0.0008, long=True)
        magnet(0.24, 0.705, "#c02020")
    # What does not fit anywhere else goes on top
    with at(p, (0.45, 6.87, 1.7)):
        with at(p, (-0.25, 0, 0), 5):  # cereal lying on its back, a cake tin, a box of matches
            p.box((-0.1, -0.09, 0), (0.1, 0.09, 0.055), "paper", ink("#c86a20"), skip="b")
            quad(p, -0.08, 0.012, 0.03, 0.044, "paper", ink("#e0d060"), -0.0905)
        with at(p, (0.2, 0, 0), 8):
            p.lathe([(0.105, 0), (0.105, 0.06), (0.108, 0.06), (0.108, 0.072), (0.0005, 0.074)], "paint", 14, tint=srgb("#1f4a7a"))
            p.lathe([(0.1055, 0.012), (0.1055, 0.05)], "paper", 14, tint=ink("#c8b060"))


def washing(a: Asset) -> None:
    """Half of it folded. Her other uniform is done, and hangs where she will see it."""
    p, rng = a.near, np.random.default_rng(12)
    dyes = ("#8aa8b8", "#c8b890", "#a86a60", "#8a9a70", "#c8c0b0", "#5a6a8a")
    with on(p, "W", LEFT, 5.49, 0.921):
        for x, n, w, k in ((-0.16, 5, 0.25, 0), (0.12, 3, 0.19, 2)):  # towels; small shirts
            for i in range(n):
                with at(p, (x + 0.006 * math.sin(i * 2.1), -0.4, 0.034 * i), 3 * math.sin(i * 3.3)):
                    p.bevel_box((-w / 2, -0.13 if n > 3 else -0.1, 0.0005), (w / 2, 0.13 if n > 3 else 0.1, 0.034), 0.013, "wool", srgb(dyes[(i + k) % 6], "wool"))
    with on(p, "W", LEFT, 4.80, 0.921):  # the basket, and what is still in it
        t = srgb("#c8c4b4", "plastic")
        with at(p, (0, -0.38, 0), 6, scale=(1.35, 1, 1)):
            p.lathe([(0.15, 0), (0.185, 0.2), (0.195, 0.205), (0.18, 0.205), (0.15, 0.02)], "plastic", 14, tint=t)
            for z in (0.06, 0.1, 0.14):
                for i in range(10):
                    q = i * 0.6283 + 3.3
                    r = 0.1512 + 0.175 * z
                    p.poly([(r * math.cos(q - 0.12), r * math.sin(q - 0.12), z), (r * math.cos(q + 0.12), r * math.sin(q + 0.12), z), ((r + 0.0045) * math.cos(q + 0.12), (r + 0.0045) * math.sin(q + 0.12), z + 0.02), ((r + 0.0045) * math.cos(q - 0.12), (r + 0.0045) * math.sin(q - 0.12), z + 0.02)], "plastic", dim(t, 0.25))
        for i, (x, y, r, z) in enumerate(((-0.1, -0.4, 0.11, 0.17), (0.1, -0.36, 0.12, 0.165), (0.0, -0.45, 0.1, 0.19), (0.02, -0.3, 0.1, 0.18))):
            with at(p, (x, y, z), 40 * i, scale=(1.3, 1, 1)):
                v = [(r * math.cos(q) * math.sin(b) * k, r * math.sin(q) * math.sin(b) * k, r * 0.62 * math.cos(b) * k) for b in (1.75, 1.2, 0.6, 0.02) for q in np.arange(8) * 0.785 for k in [1 + 0.16 * float(rng.uniform(-1, 1))]]
                patch(p, np.array(v), [(j * 8 + m, j * 8 + (m + 1) % 8, (j + 1) * 8 + (m + 1) % 8, (j + 1) * 8 + m) for j in range(3) for m in range(8)], "cloth_plain", [dim(srgb(dyes[(i * 2 + 1) % 6], "cloth_plain"), 0.85 + 0.3 * (m % 2)) for m in range(24)])
        p.grid(lambda u, v: np.c_[0.12 + 0.05 * (u - 0.5), -0.56 - 0.05 * np.sin(v * 1.5) - 0.012, 0.21 - 0.17 * (1 - v) + 0.012 * np.sin(v * 3)], 1, 4, "wool", srgb("#c84a3a", "wool"))  # one sock over the side
    # A shelf over them, with what one washes with
    with on(p, "W", LEFT, 5.13, 1.45):
        p.box((-0.6, -0.24, 0), (0.6, 0, 0.02), "oak", OAK, skip="k")
        # A bare bulb screwed under it, with a chain: whoever folded the wash left it on
        p.lathe([(0.03, -0.03), (0.03, 0.0)], "trim", 8, (0.1, -0.13, 0), ENAMEL)
        ball(p, (0.1, -0.13, -0.056), 0.027, "lit", glow("#ffd090", 5), 8, 4)
        p.tube([(0.125, -0.13, -0.02), (0.13, -0.135, -0.16)], 0.0015, "metal", 3, caps=False)
        a.lamp("ceiling", (0.1, -0.13, -0.065), 0.14, (1, 0.45, 0.14), 0.03, "kitchen")
        for x in (-0.45, 0.45):
            v = np.array([(x + t, y, z) for t in (-0.009, 0.009) for y, z in ((-0.2, 0), (0, 0), (0, -0.16))])
            p.add(v, [(0, 1, 2), (5, 4, 3), (0, 2, 5, 3)], "oak", dim(OAK, 0.8))
        for x, w, d, h, hue, band in ((-0.44, 0.2, 0.12, 0.27, "#c87a20", "#d8d060"), (-0.22, 0.15, 0.1, 0.2, "#2a5a9a", "#d8d4c4")):
            with at(p, (x, -0.12, 0.02), 7 - 40 * (w < 0.17) * 0.3):
                p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, h), "paper", ink(hue), skip="b")
                disc_front(p, 0, -d / 2 - 0.0008, h * 0.58, w * 0.34, ink(band), 12, "paper")
        with at(p, (0.0, -0.12, 0.02)):
            p.lathe([(0.055, 0), (0.055, 0.17), (0.02, 0.2), (0.022, 0.23), (0.0005, 0.23)], "plastic", 9, tint=srgb("#d8d4c8", "plastic"))
        with at(p, (0.3, -0.12, 0.02), 68):  # the iron on its heel
            p.poly([(-0.06, -0.05, 0), (0.06, -0.05, 0), (0.05, -0.055, 0.15), (0, -0.058, 0.23), (-0.05, -0.055, 0.15)], "chrome")
            p.add(np.array([(-0.06, -0.05, 0), (0.06, -0.05, 0), (0.05, -0.055, 0.15), (0, -0.058, 0.23), (-0.05, -0.055, 0.15), (-0.05, 0.02, 0), (0.05, 0.02, 0), (0.035, -0.005, 0.14), (0, -0.03, 0.2), (-0.035, -0.005, 0.14)]), [(1, 6, 7, 2), (2, 7, 8, 3), (3, 8, 9, 4), (4, 9, 5, 0), (5, 9, 8, 7, 6)], "plastic", srgb("#5a7a8a", "plastic"))
            p.tube([(0, 0.0, 0.02), (0, 0.05, 0.03), (0, 0.05, 0.13), (0, -0.005, 0.15)], 0.011, "plastic", 5, BLACK, caps=False)
    # The uniform on the furnace's door
    with on(p, "W", LEFT, 6.75, 1.9), at(p, (0, -0.035, 0)):
        white: Tint = (0.95, 0.95, 0.93, 0)
        p.tube([(-0.19, 0, -0.14), (0, 0, -0.07), (0.19, 0, -0.14)], 0.0035, "metal", 3, caps=False)
        p.tube([(0.02, 0, 0.0), (0, 0, -0.03), (0, 0, -0.07)], 0.0024, "metal", 3, caps=False)

        def cut(u: np.ndarray, v: np.ndarray, side: int) -> np.ndarray:
            v = np.interp(v, [0, 0.2, 0.4, 0.6, 0.8, 1], [0, 0.32, 0.58, 0.86, 0.955, 1])  # rows where a dressmaker has her seams
            half = 0.22 * np.interp(v, [0, 0.58, 0.86, 0.955, 1], [1.12, 0.84, 0.98, 0.9, 0.36])
            out = 0.05 * np.sin(u * math.pi) ** 0.6 * np.interp(v, [0, 1], [1, 0.6]) + 0.011 * np.sin(u * 19) * (1 - v) ** 0.7
            return np.c_[(u * 2 - 1) * half * -side, side * out, -0.1 - 0.045 * np.abs(u * 2 - 1) * (v > 0.99) - 0.98 * (1 - v)]

        p.grid(lambda u, v: cut(u, v, -1), 9, 5, "cloth_plain", white)
        p.grid(lambda u, v: cut(u, v, 1), 4, 5, "cloth_plain", dim(white, 0.7))
        for x in (-1, 1):
            p.tube([(x * 0.18, 0, -0.15), (x * 0.235, -0.004, -0.27), (x * 0.245, -0.012, -0.37)], [0.05, 0.056, 0.058], "cloth_plain", 7, dim(white, 0.93), caps=False)
        p.tube([(0.02, 0.0, 0.0), (0.012, 0.0, 0.03), (0.0, 0.03, 0.115)], 0.003, "metal", 3, caps=False)
        for s in (-1, 1):  # collar, and the flat pocket with what she writes with
            p.poly([(s * 0.005, -0.046, -0.175), (s * 0.075, -0.05, -0.165), (s * 0.055, -0.03, -0.1)][::s], "cloth_plain", white)
        quad(p, -0.215, -0.52, 0.215, -0.475, "cloth_plain", dim(white, 0.82), -0.066)
        for i in range(7):
            disc_front(p, 0.0, -0.064, -0.21 - 0.075 * i, 0.0055, dim(white, 0.55), 6, "trim")
        quad(p, 0.055, -0.33, 0.135, -0.235, "cloth_plain", dim(white, 0.86), -0.06)
        for x, hue in ((0.075, "#24407a"), (0.09, "#b01c1c")):
            p.box((x - 0.003, -0.066, -0.27), (x + 0.003, -0.061, -0.215), "plastic", srgb(hue, "plastic"), skip="k")
        with at(p, (-0.09, -0.058, -0.24), roll=3):  # her badge
            p.box((-0.032, -0.004, -0.019), (0.032, 0, 0.019), "plastic", srgb("#d8d8d8", "plastic"), skip="k")
            quad(p, -0.032, 0.007, 0.032, 0.019, "plastic", srgb("#2a6a7a", "plastic"), -0.0045)
            quad(p, -0.026, -0.013, -0.008, 0.004, "paper", ink("#b08a6a"), -0.0045)
            lines(p, -0.003, 0.028, -0.002, 2, 0.008, "#3a3a3a", -0.0046)


def small_shoe(p: Mesh, t: Tint) -> None:
    """A slipper, toe toward -y: a sole and a fur-edged upper, open behind."""
    out = [(0.045 * k, y) for k, y in ((0.62, 0.125), (0.85, 0.07), (0.8, 0.0), (1.0, -0.06), (0.88, -0.11), (0.4, -0.135))]
    o = [*out, *[(-x, y) for x, y in out[::-1]]]
    n = len(o)
    v = np.array([(x, y, z) for z in (0.0, 0.022) for x, y in o])
    p.add(v, [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)], "wool", dim(t, 0.6))
    p.poly([(x, y, 0.022) for x, y in o][::-1], "wool", dim(t, 1.25))
    p.grid(lambda u, v_: np.c_[-0.049 * np.cos(u * math.pi) * np.interp(v_, [0, 0.35, 0.7, 1], [0.35, 0.95, 1.05, 0.98]), -0.138 + 0.14 * v_, 0.016 + 0.062 * np.sin(u * math.pi) ** 0.7 * np.interp(v_, [0, 0.35, 0.7, 1], [0.25, 0.7, 0.95, 1.05])], 6, 4, "wool", t)
    p.tube([(-0.05 * math.cos(u * math.pi), 0.002, 0.018 + 0.066 * math.sin(u * math.pi) ** 0.7) for u in np.linspace(0, 1, 7)], 0.009, "wool", 5, (0.85, 0.82, 0.75, 0))


def way_home(a: Asset) -> None:
    """From the garage: her slippers side by side on the mat, her dressing gown on the door."""
    p = a.near
    with at(p, (3.36, 4.93, 0), -91):
        p.bevel_box((-0.3, -0.2, 0), (0.3, 0.2, 0.012), 0.005, "wool", srgb("#4a5a44", "wool"))
        for x, yaw in ((-0.058, 1.5), (0.058, -2)):
            with at(p, (x, -0.02, 0.012), yaw):
                small_shoe(p, srgb("#a85a68", "wool"))
    with on(p, "E", 3.728, 4.98, 1.74):
        t = srgb("#a86a74", "wool")
        p.bevel_box((-0.02, -0.012, -0.03), (0.02, 0, 0.03), 0.005, "chrome", BRASS_C)
        p.tube([(0, -0.01, 0.0), (0, -0.05, -0.006), (0, -0.062, 0.016)], 0.005, "chrome", 5, BRASS_C)
        n, m = 9, 6

        def fall(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            half = np.interp(v, [0, 0.45, 0.8, 0.95, 1], [0.2, 0.17, 0.16, 0.09, 0.02])
            fold = 0.016 * np.sin(u * 19 + 1) * (1.15 - v)
            return np.c_[(u * 2 - 1) * half, -(0.012 + np.interp(v, [0, 0.8, 1], [0.1, 0.085, 0.045]) * np.sin(u * math.pi) ** 0.6) - fold * np.sin(u * math.pi), -1.12 * (1 - v) + 0.005]

        cells(p, fall, n, m, "wool", lambda i, j: dim(t, 0.6 if i == 4 else 1.0 if i % 2 else 0.88))
        for s in (-1, 1):
            p.tube([(s * 0.1, -0.05, -0.1), (s * 0.18, -0.055, -0.32), (s * 0.175, -0.07, -0.6)], [0.05, 0.058, 0.062], "wool", 7, dim(t, 0.94))
            p.tube([(s * 0.175, -0.069, -0.565), (s * 0.175, -0.071, -0.605)], 0.066, "wool", 7, dim(t, 1.35), caps=False)
            p.tube([(s * 0.012, -0.075, -0.015), (s * 0.045, -0.1, -0.16), (s * 0.018, -0.112, -0.42)], [0.014, 0.02, 0.013], "wool", 4, dim(t, 1.35), caps=False)
        for x, z1 in ((-0.03, -0.98), (0.025, -0.86)):  # its belt, hanging from the loops
            p.tube([(x * 0.6, -0.118, -0.46), (x, -0.13, -0.7), (x * 1.3, -0.125, z1)], 0.008, "wool", 4, dim(t, 1.2))


def on_the_floor(a: Asset) -> None:
    p = a.near
    # The walker, turned toward the door they all went out by
    with at(p, (0.98, 4.90, 0), 128):
        blue, pale = srgb("#4a7a9a", "plastic"), srgb("#d8d0b8", "plastic")
        ring = lambda r, z, n=12: [(r * math.cos(q), r * 0.92 * math.sin(q), z) for q in np.linspace(0, 2 * math.pi, n + 1)]
        p.tube(ring(0.3, 0.075), 0.02, "plastic", 5, pale, caps=False)
        for q in np.arange(6) * math.pi / 3 + 0.3:
            c, s = math.cos(q), math.sin(q)
            with at(p, (0.3 * c, 0.276 * s, 0.026), 40 * q), at(p, pitch=90):
                p.lathe([(0.026, -0.011), (0.026, 0.011)], "plastic", 8, tint=BLACK)
                disc(p, (0, 0, 0.011), 0.026, "plastic", dim(pale, 0.7), 8)
        for q in (0.75, 2.4, 3.9, 5.5):
            for turn in (-0.35, 0.35):
                p.tube([(0.29 * math.cos(q - turn), 0.27 * math.sin(q - turn), 0.08), (0.235 * math.cos(q + turn), 0.22 * math.sin(q + turn), 0.4)], 0.0085, "chrome", 4, caps=False)
        with at(p, scale=(1, 0.95, 1)):
            p.lathe([(0.25, 0.385), (0.293, 0.41), (0.285, 0.44), (0.2, 0.43), (0.163, 0.436)], "plastic", 16, tint=blue)
            p.lathe([(0.075, 0.2), (0.15, 0.3), (0.162, 0.425)][::-1], "cloth_plain", 12, tint=srgb("#c8a848", "cloth_plain"))
            disc(p, (0, 0, 0.2), 0.076, "cloth_plain", srgb("#8a7430", "cloth_plain"), 12)
        p.tube([(-0.09, -0.225, 0.435), (-0.07, -0.225, 0.485), (0.07, -0.225, 0.485), (0.09, -0.225, 0.435)], 0.004, "chrome", 4, caps=False)
        for i, hue in enumerate(("#c02a2a", "#d8a020", "#20803a")):
            ball(p, (-0.045 + 0.038 * i, -0.225, 0.485), 0.017, "plastic", srgb(hue, "plastic"), 6, 3)
        with at(p, (0.17, -0.13, 0.437), 40):  # half a rusk
            p.bevel_box((-0.02, -0.014, 0), (0.02, 0.014, 0.009), 0.004, "paint", srgb("#b08848"))
        a.solid_circle((0, 0), 0.31, 0.6)
    # The cat's two bowls by the back door, one of them licked clean
    for x, y, hue, what in ((-0.255, 7.29, "#a8262a", "#4a2a18"), (-0.055, 7.27, "#2f5a80", "#6a7a80")):
        p.lathe([(0.082, 0), (0.07, 0.042), (0.062, 0.042), (0.052, 0.014), (0.0005, 0.012)], "plastic", 11, (x, y, 0.004), srgb(hue, "plastic"))
        disc(p, (x, y, 0.03 if x > -0.1 else 0.0175), 0.058 if x > -0.1 else 0.03, "ice" if x > -0.1 else "paint", (0.35, 0.38, 0.4, 0) if x > -0.1 else srgb(what), 11)
    p.poly([(x, y, 0.0035) for x, y in ((-0.35, 7.17), (0.045, 7.17), (0.045, 7.39), (-0.35, 7.39))], "rubber", (0.7, 0.68, 0.62, 0))
    for i in range(5):
        q, r = i * 2.4, 0.09 + 0.012 * (i % 4)
        ball(p, (-0.255 + r * math.cos(q), 7.27 + 0.7 * r * math.sin(q), 0.008), 0.006, "paint", srgb("#6a4020"), 4, 2)
    # Between the two ways in: the broom, and two of the photographs that found no place in the hall
    with on(p, "S", 1.55, 4.40), at(p, (0, -0.16, 0), pitch=-6.5):
        p.tube([(0, 0, 0.2), (0, 0, 1.36)], 0.0115, "paint", 5, srgb("#9a2a2a"))
        v = np.array([(x, y, z) for x, y, z in ((-0.15, -0.025, 0.012), (0.15, -0.025, 0.012), (0.15, 0.025, 0.012), (-0.15, 0.025, 0.012), (-0.04, -0.018, 0.27), (0.04, -0.018, 0.27), (0.04, 0.018, 0.27), (-0.04, 0.018, 0.27))])
        p.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], "wood_raw", srgb("#c8a058", "wood_raw"))
    for x, z, w, h, what, roll in ((1.22, 1.62, 0.2, 0.25, "school2", -1.2), (0.92, 1.53, 0.25, 0.2, "dog", 0.8)):
        with on(p, "S", x, 4.40, z, roll):
            photo(p, w, h, what, "walnut", border=0.018, mount=0.016)
    # The bin, too full of one evening's paper for its lid
    with at(p, (-1.56, 6.10, 0), 12):
        p.lathe([(0.125, 0), (0.155, 0.4), (0.162, 0.402), (0.148, 0.395), (0.142, 0.3)], "plastic", 14, tint=srgb("#5a5040", "plastic"))
        for x, y, z, r, hue, k in ((-0.05, 0.03, 0.33, 0.1, "#1e4a30", 4), (0.06, -0.03, 0.35, 0.09, "#a8262a", 7), (0.0, 0.06, 0.4, 0.075, "#c8b48c", 9)):
            with at(p, (x, y, z), 40 * k):
                crumple(p, r, ink(hue), k)
        ribbon(p, [(0.05, -0.05, 0.43), (0.14, -0.1, 0.45), (0.185, -0.13, 0.36), (0.175, -0.14, 0.2), (0.2, -0.15, 0.12)], 0.018, "paper", (ink("#b02020"),), [(0, 0, 1), (0.4, -0.4, 0.8), (0.8, -0.6, 0), (0.8, -0.6, 0), (0.9, -0.3, 0)], 3)
        a.solid_circle((0, 0), 0.16, 0.5)
    with at(p, (-1.2, 6.02, 0), 70):  # one that missed
        crumple(p, 0.055, ink("#a8262a"), 13)


def paper_chain(p: Mesh, x0: float, x1: float, y: float, high: float, sag: Sequence[float], n: int) -> None:
    """Glued by her, in three colours until the green ran out."""
    s = (np.arange(n) + 0.5) / n
    m = len(sag)
    hang = lambda q: high - np.interp(np.floor(np.clip(q, 0, 0.9999) * m), range(m), sag) * 4 * ((q * m) % 1.0) * (1 - (q * m) % 1.0)
    for i, q in enumerate(s):
        x, z = x0 + (x1 - x0) * q, float(hang(q))
        lean = math.degrees(math.atan2(float(hang(min(q + 0.004, 0.9999)) - hang(q - 0.004)), (x1 - x0) * 0.008))
        hue = ("#a01c20", "#1f6a38", "#c8b48c")[i % 3] if i < n * 0.7 else ("#a01c20", "#c8b48c")[i % 2]
        with at(p, (x, y, z), pitch=90 * (i % 2) + 12 * math.sin(i * 2.3), roll=-lean):
            k = 7
            v = np.array([(0.05 * math.cos(t), w, 0.034 * math.sin(t)) for w in (-0.011, 0.011) for t in np.arange(k) / k * 2 * math.pi])
            f = [(j, (j + 1) % k, k + (j + 1) % k, k + j) for j in range(k)]
            p.add(v, f, "paper", dim(ink(hue), 0.75), smooth=True)
            p.add(v * (1.02, 1, 1.02), [q_[::-1] for q_ in f], "paper", ink(hue), smooth=True)


def kitchen(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    cupboards(a)
    stove(a)
    fridge(a)
    laundry(a)
    baking(a)
    by_the_sink(a)
    by_the_stove(a)
    on_the_fridge(a)
    washing(a)
    way_home(a)
    on_the_floor(a)
    paper_chain(p, 1.92, 3.60, 4.35, 2.105, (0.11, 0.15), 25)
    woven(p, first)


# --- Where they eat
def windsor(p: Mesh, tint: Tint = PINE) -> None:
    """One of the set of four: turned legs with bars between, a saddle seat, a bow worn pale where it is taken hold of."""
    z = 0.445
    p.lathe([(0.17, z - 0.035), (0.212, z - 0.01), (0.2, z), (0.1, z - 0.007)], "oak", 12, tint=tint)
    disc(p, (0, 0, z - 0.007), 0.1, "oak", dim(tint, 1.12), 12)
    foot = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            top, end = np.array([sx * 0.12, sy * 0.125, z - 0.03]), np.array([sx * 0.195, sy * 0.21, 0.0])
            foot[sx, sy] = top + (end - top) * 0.6
            p.tube([top, top + (end - top) * 0.35, foot[sx, sy], end], [0.013, 0.019, 0.015, 0.011], "oak", 4, tint, caps=False)
    for s in (-1, 1):
        p.tube([foot[s, -1], foot[s, 1]], 0.0085, "oak", 4, tint, caps=False)
    p.tube([(foot[-1, -1] + foot[-1, 1]) / 2, (foot[1, -1] + foot[1, 1]) / 2], 0.0085, "oak", 4, tint, caps=False)
    q = np.linspace(0.0, math.pi, 11)
    at_ = lambda t: (0.205 * math.cos(t), 0.14 + 0.085 * math.sin(t), z + 0.52 * max(math.sin(t), 0) ** 0.62)
    p.tube([at_(t) for t in q], 0.0125, "oak", 4, dim(tint, 1.1), caps=False)
    for x in np.linspace(-0.145, 0.145, 7):
        t = math.acos(x / 0.205)
        p.tube([(x * 0.72, 0.15, z - 0.005), at_(t)], [0.0072, 0.005], "oak", 3, tint, caps=False)


def lamp_leaded(a: Asset, x: float, y: float, low: float) -> None:
    """Coloured glass in lead over the table: cream above, a wreath of leaves and fruit round its rim, one pane mended."""
    p, k = a.near, 24
    prof = [(0.245, 0.0), (0.24, 0.052), (0.19, 0.125), (0.105, 0.185), (0.045, 0.205)]
    an = np.arange(k) / k * 2 * math.pi
    rim = [0.008 * math.sin(i * math.pi / 2) ** 2 for i in range(k)]
    v = np.array([(r * math.cos(q), r * math.sin(q), z - (rim[i] if j == 0 else 0)) for j, (r, z) in enumerate(prof) for i, q in enumerate(an)])
    faces = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(4) for i in range(k)]
    fruit, leaf, cream = ("#c02414", "#d8701c", "#c02414", "#7a1c50"), ("#1f7a30", "#3a8a2c"), ("#ffa84c", "#ff9a3c", "#ffb45c")
    tone = [glow(fruit[(i // 2) % 4] if i % 2 else leaf[i // 2 % 2], 0.42) for i in range(k)] + [glow(cream[(i * 5) % 3], 0.5 + 0.08 * (i % 3)) for i in range(k)] + [glow(cream[i * 7 % 3], 0.58) for i in range(k)] + [glow("#c86a1c", 0.4)] * k
    tone[k + 5] = glow("#ffe0a8", 0.7)
    with at(p, (x, y, low)):
        patch(p, v, faces, "lit", tone, smooth=False)
        patch(p, v * (0.985, 0.985, 1), [f[::-1] for f in faces], "lit", tone, smooth=False)
        lead: Tint = (0.12, 0.1, 0.08, 0)
        for i, q in enumerate(an):
            for j in range(3) if i % 2 == 0 else range(2):
                (r0, z0), (r1, z1) = prof[j], prof[j + 1]
                s0, s1 = 0.0025 / r0, 0.0025 / r1
                p.poly([(r0 * 1.008 * math.cos(q - s0), r0 * 1.008 * math.sin(q - s0), z0), (r0 * 1.008 * math.cos(q + s0), r0 * 1.008 * math.sin(q + s0), z0), (r1 * 1.008 * math.cos(q + s1), r1 * 1.008 * math.sin(q + s1), z1 + 0.001), (r1 * 1.008 * math.cos(q - s1), r1 * 1.008 * math.sin(q - s1), z1 + 0.001)], "metal", lead)
        for r, z in prof[1:3]:
            p.lathe([(r * 1.012, z - 0.003), (r * 1.006, z + 0.003)], "metal", k, tint=lead)
        p.lathe([(0.05, 0.2), (0.046, 0.212), (0.014, 0.225), (0.018, 0.255), (0.004, 0.275)], "chrome", 8, tint=BRASS_C)
        ball(p, (0, 0, 0.06), 0.03, "lit", glow("#ffd090", 5), 8, 4)
        p.tube([(0, 0, 0.09), (0, 0, 0.2)], 0.012, "chrome", 5, BRASS_C, caps=False)
        links = 9
        rise = CEIL - low - 0.3
        for i in range(links):  # its chain
            z, turn = 0.275 + rise * (i + 0.5) / links, 90 * (i % 2)
            h = rise / links * 0.62
            with at(p, (0, 0, z), turn):
                p.tube([(0.009 * math.sin(q), 0, h * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 6)], 0.0024, "chrome", 3, BRASS_C, caps=False)
        cable(p, [(0.004, 0, 0.27), (-0.006, 0.006, 0.27 + rise * 0.5), (0.004, 0, 0.275 + rise)], 0.0024, srgb("#6a5a38", "plastic"), 3, 2)
        with at(p, (0, 0, CEIL - low), pitch=180):
            p.lathe([(0.06, 0), (0.055, 0.015), (0.015, 0.028), (0.006, 0.04)], "chrome", 10, tint=BRASS_C)
        a.lamp("ceiling", (0, 0, 0.03), 0.45, room="dining", size=0.035)


def table_oak(a: Asset) -> None:
    p = a.near
    with at(p, (TX, TY, 0)):
        table(p, 0.9, 1.5, TZ, "oak", PINE, legs="turned")
        for y in (-0.19, 0.19):  # where the leaf goes in
            level(p, -0.445, y - 0.0012, 0.445, y + 0.0012, TZ + 0.0005, "oak", dim(PINE, 0.25))
        a.solid_box(-0.45, -0.75, 0.45, 0.75, TZ)
    for x, y, yaw in ((0.03, 0.93, 6), (0.02, -0.93, 178), (-0.86, -0.18, 118)):  # hers, his, and the girl's, who jumped up
        with at(p, (TX + x, TY + y, 0), yaw):
            windsor(p)
            a.solid_circle((0, 0.02), 0.21, 0.95)


def highchair(a: Asset) -> None:
    p = a.near
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.tube([(sx * 0.13, sy * 0.13, 0.56), (sx * 0.2, sy * 0.21, 0)], [0.017, 0.013], "oak", 5, PINE, caps=False)
        p.tube([(sx * 0.165, -0.17, 0.27), (sx * 0.165, 0.17, 0.27)], 0.009, "oak", 4, PINE, caps=False)
        p.tube([(sx * 0.145, 0.14, 0.56), (sx * 0.15, 0.19, 0.95)], [0.013, 0.011], "oak", 5, PINE, caps=False)
        p.tube([(sx * 0.15, 0.165, 0.76), (sx * 0.165, 0.0, 0.765), (sx * 0.165, -0.15, 0.755)], 0.012, "oak", 5, PINE)
        p.tube([(sx * 0.15, -0.09, 0.56), (sx * 0.165, -0.1, 0.76)], 0.009, "oak", 4, PINE, caps=False)
    p.bevel_box((-0.16, -0.15, 0.545), (0.16, 0.15, 0.572), 0.01, "oak", PINE)
    p.bevel_box((-0.16, 0.165, 0.86), (0.16, 0.19, 0.96), 0.01, "oak", PINE)
    for i in range(5):
        u = -0.1 + 0.05 * i
        p.tube([(u, 0.14, 0.57), (u, 0.177, 0.87)], 0.006, "oak", 3, PINE, caps=False)
    p.box((-0.17, -0.235, 0.27), (0.17, -0.165, 0.285), "oak", PINE)
    puff(p, (-0.13, -0.12, 0.57), (0.13, 0.13, 0.6), 0.014, "cloth_plain", srgb("#5a86a8", "cloth_plain"), 0.004, skip="b")
    t = srgb("#d8d4c4", "plastic")  # its tray
    p.bevel_box((-0.21, -0.36, 0.768), (0.21, -0.1, 0.782), 0.006, "plastic", t)
    rim = [(-0.205, -0.105), (-0.205, -0.32), (-0.17, -0.355), (0.17, -0.355), (0.205, -0.32), (0.205, -0.105)]
    p.tube([(q[0], q[1], 0.788) for q in rim], 0.008, "plastic", 4, t)
    a.solid_box(-0.21, -0.34, 0.21, 0.21, 0.95)


# --- What came with the thing in the visitor's hand. Its outline from the side, lens to the left: once as a drawing, once as a hole.
ABOVE = ((-0.15, 0.0), (-0.15, 0.036), (-0.1, 0.036), (-0.097, 0.05), (-0.085, 0.062), (-0.035, 0.062), (-0.02, 0.046), (0.028, 0.046), (0.036, 0.07), (0.132, 0.078), (0.152, 0.064), (0.148, 0.036), (0.12, 0.03), (0.118, 0.0))
BELOW = ((-0.15, 0.0), (-0.15, -0.036), (-0.1, -0.036), (-0.092, -0.054), (-0.062, -0.072), (0.1, -0.072), (0.118, -0.056), (0.118, 0.0))


def camcorder(p: Mesh, k: float = 1.0, y: float = -0.0006, line: str = "#26262b") -> None:
    """Drawn on paper, upright, its middle at the origin."""
    with at(p, (0, y, 0), scale=(k, 1, k)):
        flat = lambda pts, c, d=0.0: p.poly([(x, -d, z) for x, z in pts], "paper", ink(c))
        flat([*BELOW, *ABOVE[::-1][1:-1]], line)
        flat([(-0.09, -0.046), (-0.06, -0.064), (0.098, -0.064), (0.11, -0.052), (0.11, 0.024), (-0.09, 0.024)], "#4a4a52", 0.0004)
        flat([(0.042, 0.05), (0.13, 0.058), (0.13, 0.071), (0.042, 0.064)], "#4a4a52", 0.0004)
        for x0, x1, c in ((-0.15, -0.138, "#86a4c4"), (-0.128, -0.12, "#8a8a92"), (-0.112, -0.107, "#8a8a92")):  # glass, rings
            flat([(x0, -0.031), (x1, -0.031), (x1, 0.031), (x0, 0.031)], c, 0.0004)
        flat([(-0.055, -0.036), (0.075, -0.05), (0.082, -0.012), (-0.05, 0.004)], "#1a1a1e", 0.0008)  # the strap over the hand
        flat([(-0.045, -0.026), (0.068, -0.04), (0.071, -0.024), (-0.042, -0.01)], "#7a7a84", 0.0012)
        flat([(0.092, -0.004), (0.104, -0.004), (0.104, 0.01), (0.092, 0.01)], "#c01c1c", 0.0008)
        flat([(-0.078, 0.034), (-0.042, 0.034), (-0.042, 0.054), (-0.078, 0.054)], "#6a6a74", 0.0004)


def videobox(p: Mesh) -> None:
    """The carton, its lid thrown back; in white foam the hollow where it lay, and a small one for the battery."""
    w, d, h, t = 0.24, 0.125, 0.215, 0.004
    white, blue, kraft = ink("#dcd8cc"), ink("#1c3466"), ink("#94704a")
    p.box((-w, -d, 0), (w, d, h), "paper", white, skip="bt")
    # Its front: the drawing, what it is, how far it sees
    y = -d - 0.0008
    quad(p, -w, 0, w, 0.052, "paper", blue, y)
    quad(p, -w, 0.052, w, 0.058, "paper", ink("#c02a20"), y)
    write(p, "VIDEO CAMERA", -w + 0.02, 0.014, 0.024, ink("#e8e4d8"), y - 0.0006, 0.17)
    with at(p, (-0.052, y, 0.132), roll=-3):
        camcorder(p, 0.94)
    write(p, "12X", 0.122, 0.13, 0.044, ink("#c02a20"), y - 0.0006, 0.2)
    write(p, "ZOOM", 0.124, 0.098, 0.02, ink("#1c3466"), y - 0.0006, 0.18)
    with at(p, yaw=90):  # its end, toward the kitchen
        quad(p, -d, 0, d, 0.052, "paper", blue, -w - 0.0008)
        quad(p, -d, 0.052, d, 0.058, "paper", ink("#c02a20"), -w - 0.0008)
        with at(p, (-0.005, -w - 0.0008, 0.135)):
            camcorder(p, 0.66)
    # Inside
    a, b, z, deep = w - t, d - t, h - 0.028, 0.075
    for q in ([(-a, -b, z), (-a, -b, h), (a, -b, h), (a, -b, z)], [(a, b, z), (a, b, h), (-a, b, h), (-a, b, z)], [(-a, b, z), (-a, b, h), (-a, -b, h), (-a, -b, z)], [(a, -b, z), (a, -b, h), (a, b, h), (a, b, z)]):
        p.poly(q[::-1], "paper", kraft)
    foam, pit, floor = (0.64, 0.63, 0.6, 0), (0.33, 0.32, 0.3, 0), (0.17, 0.165, 0.155, 0)
    move = lambda pts: [(x - 0.052, v - 0.002) for x, v in pts]
    cell = ((0.142, 0.0), (0.142, 0.05), (0.208, 0.05), (0.208, 0.0))
    up, low = move(ABOVE), move(BELOW)
    up[0] = low[0] = (up[0][0], 0.0)
    up[-1] = low[-1] = (up[-1][0], 0.0)
    under = [(x, -v) for x, v in cell]
    p.poly([(x, v, z) for x, v in [(-a, 0), *up, *cell, (a, 0), (a, b), (-a, b)]], "trim", foam)
    p.poly([(x, v, z) for x, v in [(-a, 0), *low, *under, (a, 0), (a, -b), (-a, -b)]][::-1], "trim", foam)
    for high, down in ((up, low), (cell, under)):
        ring = [*down, *high[::-1][1:-1]]
        p.poly([(x, v, z - deep) for x, v in ring], "trim", floor)
        n = len(ring)
        top = np.array([(x, v, q) for q in (z, z - deep) for x, v in ring])
        p.add(top, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "trim", np.array([pit] * n + [dim(pit, 0.6)] * n))
    # The lid, back; two ears; the tongue that closed it, down over the front
    for (x, v, yaw, wide, long), ang in (((0, d, 180, w, 2 * d), 112), ((w, 0, 90, d - 0.004, 0.09), 158), ((-w, 0, -90, d - 0.004, 0.09), 141), ((0, -d, 0, w * 0.96, 0.016), 222)):
        with at(p, (x, v, h), yaw), at(p, pitch=-(180 - ang)):
            q = [(-wide, 0, 0), (wide, 0, 0), (wide * 0.985, -long, 0), (-wide * 0.985, -long, 0)]
            p.poly(q[::-1], "paper", white)
            p.poly([(u, v_, -0.003) for u, v_, _ in q], "paper", kraft)
            if long > 0.2:  # the tuck at its far edge, bent, and the drawing again on its outside
                with at(p, (0, -long, 0), pitch=-62):
                    q = [(-wide * 0.97, 0, 0), (wide * 0.97, 0, 0), (wide * 0.92, -0.035, 0), (-wide * 0.92, -0.035, 0)]
                    p.poly(q[::-1], "paper", white)
                    p.poly([(u, v_, -0.003) for u, v_, _ in q], "paper", kraft)


def ribbon(p: Mesh, points: Sequence[Sequence[float]], wide: float, mat: str, dyes: Sequence[Tint], up: Sequence[Sequence[float]] | None = None, fine: int = 4) -> None:
    """Webbing along the points, its stripes in `dyes` across it, seen from both sides. up: which way its face looks at each point."""
    q = np.asarray(points, float)
    s = np.linspace(0, len(q) - 1, (len(q) - 1) * fine + 1)
    k = np.arange(len(q))
    ext = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    i = np.minimum(s.astype(int), len(q) - 2)
    f = (s - i)[:, None]
    a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    c_ = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    n = np.stack([np.interp(s, k, np.asarray(up, float)[:, j]) for j in range(3)], -1) if up is not None else np.tile((0.0, 0, 1), (len(s), 1))
    way = np.gradient(c_, axis=0)
    side = np.cross(way, n)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    m = len(dyes)
    v = np.vstack([c_ + side * wide * (j / m - 0.5) for j in range(m + 1)])
    r = len(c_)
    faces = [(j * r + i, (j + 1) * r + i, (j + 1) * r + i + 1, j * r + i + 1) for j in range(m) for i in range(r - 1)]
    tints = [dyes[j] for j in range(m) for _ in range(r - 1)]
    patch(p, v, faces, mat, tints)
    n_ = n / np.linalg.norm(n, axis=1, keepdims=True)
    patch(p, v - np.tile(n_, (m + 1, 1)) * 0.0016, [f_[::-1] for f_ in faces], mat, tints)


def lines(p: Mesh, x0: float, x1: float, z: float, n: int, step: float, hue: str = "#8a867c", y: float = -0.0008, thick: float = 0.0022) -> None:
    """Print too small to read."""
    for i in range(n):
        quad(p, x0, z - step * i, x1 - (x1 - x0) * (0.38 if i == n - 1 else 0.06 * (i * 5 % 3)), z - step * i + thick, "paper", ink(hue), y)


def manual(p: Mesh) -> None:
    """Open on its back. Left: what one sees when one looks into it. Right: the thing itself, and which button brings things nearer."""
    w, h = 0.118, 0.165
    for s in (-1, 1):
        with at(p, (0, 0, 0)):
            p.grid(lambda u, v, s=s: np.c_[u * w if s > 0 else (u - 1) * w, -0.004 - 0.011 * np.sin((u if s > 0 else 1 - u) * math.pi) ** 0.8, (v - 0.5) * h], 4, 1, "paper", (1, 0.97, 0.88, 0))
    p.box((-w, -0.0035, -h / 2 - 0.001), (w, -0.0005, h / 2 + 0.001), "paper", ink("#c8c0aa"), skip="k")
    with at(p, (-w / 2, -0.0158, 0)):  # the picture in the eyepiece: a tree with its lights, corners round it, a red dot
        quad(p, -0.044, -0.012, 0.044, 0.056, "paper", ink("#1a1a20"))
        quad(p, -0.04, -0.008, 0.04, 0.052, "paper", ink("#46587a"), -0.0004)
        p.poly([(-0.018, -0.0008, 0.0), (0.018, -0.0008, 0.0), (0, -0.0008, 0.042)], "paper", ink("#1c4a2a"))
        for x, z, c in ((-0.008, 0.007, "#e04030"), (0.007, 0.01, "#e0b030"), (-0.003, 0.018, "#4a8ae0"), (0.004, 0.026, "#e04030"), (0.0, 0.035, "#e0b030")):
            quad(p, x - 0.0016, z - 0.0016, x + 0.0016, z + 0.0016, "paper", ink(c), -0.0012)
        for sx in (-1, 1):
            for z, sz in ((-0.003, 1), (0.047, -1)):
                x = 0.034 * sx
                quad(p, *sorted((x, x - 0.01 * sx))[:1], min(z, z + 0.0014 * sz), max(x, x - 0.01 * sx), max(z, z + 0.0014 * sz), "paper", ink("#e8e8e8"), -0.0012)
                quad(p, min(x, x - 0.0014 * sx), min(z, z + 0.008 * sz), max(x, x - 0.0014 * sx), max(z, z + 0.008 * sz), "paper", ink("#e8e8e8"), -0.0012)
        disc_front(p, 0.017, -0.0012, 0.0425, 0.0024, ink("#e02020"), 6, "paper")
        lines(p, -0.044, 0.044, -0.024, 6, 0.0085)
    with at(p, (w / 2, -0.0158, 0)):
        write(p, "ZOOM", -0.044, 0.056, 0.012, ink("#1c3466"), -0.0006, 0.2)
        with at(p, (0.0, 0, 0.018)):
            camcorder(p, 0.27)
        p.poly([(0.004, -0.0022, 0.046), (0.0105, -0.0022, 0.046), (0.0075, -0.0022, 0.033)], "paper", ink("#c02a20"))
        lines(p, -0.044, 0.044, -0.018, 7, 0.0085)


def warranty(p: Mesh) -> None:
    """Filled in as far as the date, in a hand of eight years."""
    w, h, blue = 0.17, 0.115, ink("#24407a")
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", ink("#d4dcd4"))
    quad(p, -w / 2, h / 2 - 0.02, w / 2, h / 2, "paper", ink("#1c3466"), -0.0005)
    write(p, "WARRANTY", 0, h / 2 - 0.0155, 0.0105, ink("#e8e4d8"), -0.001, 0.18, middle=True)
    for i in range(4):
        z = 0.016 - 0.0205 * i
        quad(p, -0.077, z, -0.052, z + 0.0024, "paper", ink("#6a6a6a"), -0.0005)
        quad(p, -0.046, z - 0.0016, 0.077, z - 0.0006, "paper", ink("#7a7a7a"), -0.0005)
    rng = np.random.default_rng(8)
    write(p, "ALL OF US", -0.043, 0.0175, 0.0125, blue, -0.001, 0.13, 0.12, rng)
    write(p, "DEC 2", -0.043, -0.0035, 0.0125, blue, -0.001, 0.13, 0.12, rng)


def labels(p: Mesh) -> None:
    """Two by five to stick on tapes. One is gone, one is written and waits."""
    w, h = 0.15, 0.13
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", ink("#b8a878"))
    for i in range(10):
        x, z = -0.071 + 0.0725 * (i % 2), -h / 2 + 0.005 + 0.0245 * (i // 2)
        if i == 7:
            continue
        with at(p, (x, -0.0005, z), roll=2.5 if i == 5 else 0):
            quad(p, 0, 0, 0.069, 0.021, "paper", (1, 0.98, 0.92, 0))
            quad(p, 0, 0.0165, 0.069, 0.021, "paper", ink(("#c02a20", "#24407a")[i % 2]), -0.0004)
            if i == 8:
                write(p, "XMAS 96", 0.034, 0.0035, 0.0105, ink("#1c2a5a"), -0.0006, 0.15, 0.1, middle=True)


def charger(p: Mesh) -> None:
    """The battery sits on it and is nearly full."""
    p.bevel_box((-0.05, -0.062, 0), (0.05, 0.062, 0.034), 0.007, "plastic", srgb("#2a2a2f", "plastic"))
    p.bevel_box((-0.034, -0.034, 0.033), (0.034, 0.055, 0.062), 0.005, "plastic", srgb("#3c3c44", "plastic"))
    with flatly(p, 0, 0.01, 0.0622):
        quad(p, -0.026, -0.034, 0.026, 0.028, "paper", ink("#a8a49a"), -0.0004)
        quad(p, -0.026, 0.014, 0.026, 0.028, "paper", ink("#c02a20"), -0.0008)
        lines(p, -0.022, 0.022, 0.004, 4, 0.008, "#4a4a4a")
    for x, hue, much in ((-0.03, "#ff1808", 4.5), (-0.014, "#204020", 0.05)):
        with at(p, (x, -0.05, 0.034)):
            p.lathe([(0.0042, 0), (0.0036, 0.0025), (0.0003, 0.0035)], "lit", 6, tint=glow(hue, much))


def glass(p: Mesh, tall: float = 0.115) -> None:
    """Upside down. There is no clear stuff to make it of: so its edges, the light down its sides, and nothing between."""
    clear: Tint = (0.62, 0.63, 0.65, 0)
    for r, z in ((0.036, 0.0), (0.0295, tall - 0.004)):
        p.lathe([(r, z), (r - 0.001, z + 0.004)], "chrome", 12, tint=clear)
    p.lathe([(0.0295, tall - 0.001), (0.0225, tall)], "chrome", 12, tint=clear)
    for q, wide in ((0.5, 0.02), (1.9, 0.035), (2.1, 0.012), (3.9, 0.02), (4.6, 0.04)):
        v = [(r * math.cos(q + t), r * math.sin(q + t), z) for t, r, z in ((-wide, 0.036, 0.004), (wide, 0.036, 0.004), (wide, 0.03, tall - 0.004), (-wide, 0.03, tall - 0.004))]
        p.poly(v, "chrome", clear), p.poly([(x * 0.98, y * 0.98, z) for x, y, z in v[::-1]], "chrome", clear)


def mothers(p: Mesh, rng: np.random.Generator) -> None:
    """Her place, laid; what they saved her under foil; and a star, the best one, with a card."""
    mat = srgb("#2a5a3c", "cloth_plain")
    p.bevel_box((-0.225, -0.155, 0), (0.225, 0.155, 0.005), 0.0025, "cloth_plain", mat)
    for x in (-0.14, -0.07, 0, 0.07, 0.14):
        level(p, x - 0.0012, -0.145, x + 0.0012, 0.145, 0.0055, "cloth_plain", dim(mat, 0.6))
    for y in (-0.07, 0, 0.07):
        level(p, -0.215, y - 0.0012, 0.215, y + 0.0012, 0.0055, "cloth_plain", dim(mat, 0.6))
    with at(p, (0, 0, 0.005)):  # a plate, and foil pinched down round it
        p.lathe([(0.075, 0), (0.128, 0.017), (0.13, 0.02)], "trim", 16, tint=(0.55, 0.55, 0.53, 0))
        k, prof = 18, ((0.132, 0.013), (0.139, 0.021), (0.118, 0.029), (0.103, 0.05), (0.07, 0.068), (0.034, 0.075))
        v = np.array([((r + d) * math.cos(q), (r + d) * math.sin(q), z + 0.6 * d) for j, (r, z) in enumerate(prof) for i in range(k) for q in [(i + 0.5 * (j % 2) + 0.22 * float(rng.uniform(-1, 1))) / k * 6.283] for d in [0.0055 * float(rng.uniform(-1, 1))]])
        f = []
        for j in range(5):
            for i in range(k):
                a, b, c, d = j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i
                f += [(a, b, d), (b, c, d)] if j % 2 == 0 else [(a, b, c), (a, c, d)]
        f.append(tuple(range(5 * k, 6 * k)))
        patch(p, v, f, "chrome", [(g, g, g * 1.03, 0) for g in (float(rng.uniform(0.42, 0.66)) for _ in f)], smooth=False)
    # Fork and napkin at the left, knife at the right
    with at(p, (-0.178, -0.005, 0.0055), 2):
        p.poly([(-0.034, -0.095, 0.0008), (0.034, -0.095, 0.0008), (0.034, 0.095, 0.0008), (-0.034, 0.095, 0.0008)], "paper", ink("#b8302c"))
        p.tube([(0, -0.085, 0.004), (0, 0.0, 0.003), (0, 0.03, 0.005)], [0.005, 0.003, 0.004], "chrome", 4)
        for x in (-0.008, -0.0027, 0.0027, 0.008):
            p.tube([(x * 0.8, 0.028, 0.005), (x, 0.045, 0.004), (x, 0.082, 0.007)], 0.0016, "chrome", 3, caps=False)
    with at(p, (0.172, -0.005, 0.0055), -3):
        p.tube([(0, -0.085, 0.004), (0, 0.0, 0.004)], [0.006, 0.004], "chrome", 4)
        p.poly([(-0.007, 0, 0.004), (0.006, 0, 0.004), (0.006, 0.08, 0.004), (-0.002, 0.098, 0.004), (-0.007, 0.08, 0.004)], "chrome", (0.62, 0.62, 0.64, 0))
    with at(p, (0.185, 0.185, 0)):  # upside down, as they do so that no dust falls in
        glass(p)
    with at(p, (-0.175, 0.2, 0), 14):  # folded once, standing: her name for her, and a heart
        for s in (-1, 1):
            p.poly([(-0.045, s * 0.022, 0), (0.045, s * 0.022, 0), (0.045, 0, 0.068), (-0.045, 0, 0.068)][::-s], "paper", (1, 0.96, 0.86, 0))
            p.poly([(-0.045, s * 0.021, 0), (0.045, s * 0.021, 0), (0.045, 0, 0.067), (-0.045, 0, 0.067)][::s], "paper", (0.8, 0.76, 0.68, 0))
        with at(p, (0, -0.0225, 0), pitch=-17.9):
            write(p, "MOM", 0, 0.034, 0.02, ink("#b01c28"), -0.0006, 0.17, 0.08, rng, middle=True)
            write(p, "*", -0.002, 0.008, 0.02, ink("#b01c28"), -0.0006, 0.2)
    with at(p, (-0.055, 0.205, 0)):  # iced twice over
        level(p, -0.045, -0.045, 0.045, 0.045, 0.0012, "paper", (0.95, 0.93, 0.88, 0))
        with at(p, (0, 0, 0.002), 9), at(p, pitch=-90):
            biscuit(p, "star", 0.04, "#c9b48c", "#c02a30")


def biscuit(p: Mesh, kind: str, r: float, ice: str = "", dots: str = "") -> None:
    """Upright, its back at y 0; lay it down with pitch -90. ice: its colour, none if it still waits."""
    dough = srgb("#9a6230")
    shape = {
        "star": [(r * q * math.cos(t), r * q * math.sin(t)) for i in range(10) for q, t in [(1.0 if i % 2 == 0 else 0.5, math.pi / 2 + i * math.pi / 5)]],
        "tree": [(r * x, r * z) for x, z in ((-0.2, -1), (0.2, -1), (0.2, -0.65), (0.8, -0.65), (0.4, -0.1), (0.6, -0.1), (0, 1), (-0.6, -0.1), (-0.4, -0.1), (-0.8, -0.65), (-0.2, -0.65))],
        "man": [(r * x, r * z) for x, z in ((-0.55, -0.95), (-0.15, -1), (0, -0.45), (0.15, -1), (0.55, -0.95), (0.35, -0.1), (0.8, 0.05), (0.75, 0.35), (0.3, 0.35), (0.32, 0.75), (0, 1), (-0.32, 0.75), (-0.3, 0.35), (-0.75, 0.35), (-0.8, 0.05), (-0.35, -0.1))],
        "round": [(r * 0.85 * math.cos(t), r * 0.85 * math.sin(t)) for t in np.arange(9) * 0.698],
    }[kind]
    with at(p, (0, -0.006, 0)):
        slab(p, shape, 0.006, "paint", dough)
        if ice:
            p.poly([(x * 0.82, -0.0012, z * 0.82) for x, z in shape], "trim", srgb(ice, "trim"))
        if dots:
            for x, z in ((0, 0.42), (0, 0.0), (-0.28, -0.3), (0.28, -0.3)):
                quad(p, r * x - 0.0024, r * z - 0.0024, r * x + 0.0024, r * z + 0.0024, "plastic", srgb(dots, "plastic"), -0.0022)


def on_the_table(a: Asset) -> None:
    """Its middle is the box, and what lies round that is laid out as somebody lays things out who cannot wait."""
    p, rng = a.near, np.random.default_rng(96)
    with at(p, (TX, TY, TZ)):
        with at(p, (0.13, -0.11, 0), -101):
            videobox(p)
        with flatly(p, -0.285, 0.135, 0, -97):
            manual(p)
        with flatly(p, -0.285, -0.2, 0.0012, -79):
            warranty(p)
        with at(p, (-0.255, -0.215, 0.0065), 24):  # the pen, where the date stops
            p.tube([(-0.07, 0, 0), (0.05, 0, 0), (0.062, 0, 0), (0.068, 0, -0.001)], [0.0042, 0.0042, 0.003, 0.0006], "plastic", 6, srgb("#24407a", "plastic"))
            p.box((-0.07, -0.001, 0.003), (-0.03, 0.001, 0.0062), "chrome")
        with flatly(p, -0.27, -0.44, 0.0012, -112):
            labels(p)
        with at(p, (0.27, 0.27, 0), -62):
            charger(p)
        # Its lead goes over the edge and along to the socket in the wall
        cable(p, [(0.33, 0.24, 0.012), (0.4, 0.2, 0.006), (0.455, 0.14, 0.004), (0.468, 0.1, -0.05), (0.49, 0.0, -0.42), (0.6, -0.12, -0.735), (0.85, -0.3, -0.742), (1.06, -0.4, -0.62), (1.095, -0.42, -0.45)], 0.003, BLACK, 3, 3)
        p.box((1.085, -0.435, -0.445), (1.115, -0.405, -0.41), "plastic", BLACK)
        # The strap to hang it round one's neck, still kinked from its bag
        red, dark = srgb("#a02420", "cloth_plain"), srgb("#1c1c22", "cloth_plain")
        ribbon(p, [(0.33, -0.36, 0.004), (0.36, -0.5, 0.012), (0.26, -0.62, 0.02), (0.1, -0.6, 0.004), (0.02, -0.5, 0.016), (-0.07, -0.55, 0.02), (-0.06, -0.67, 0.006), (0.06, -0.69, 0.012), (0.17, -0.65, 0.004)], 0.034, "cloth_plain", (dark, red, dark),
               [(0, 0, 1), (0.6, 0, 0.8), (0, 0.5, 0.8), (0, 0, 1), (0.7, 0.3, 0.6), (0.5, 0.2, 0.8), (0, 0, 1), (0, -0.4, 0.9), (0, 0, 1)])
        for x, y, yaw in ((0.327, -0.345, 100), (0.185, -0.645, 10)):
            with at(p, (x, y, 0.005), yaw):
                p.tube([(0.02 * math.cos(q), 0.013 * math.sin(q), 0) for q in np.linspace(0, 6.283, 7)], 0.0022, "chrome", 4, caps=False)
        with at(p, (-0.36, -0.02, 0)):  # what she ate while reading
            with at(p, (0.0, 0.0, 0.001), 40), at(p, pitch=-90):
                biscuit(p, "round", 0.036, "#d8d0c0", "#1f7a3a")
            for i in range(6):
                x, y = float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05))
                level(p, x, y, x + 0.005, y + 0.004, 0.0015, "paint", srgb("#9a6230"))
        with at(p, (-0.02, 0.56, 0), 178):
            mothers(p, rng)
        for x, hue, k in ((0.385, "#d8d4c8", 1.0), (0.37, "#b8302c", 0.94)):  # salt and pepper, two small houses
            with at(p, (x, -0.02 if k == 1 else 0.05, 0), 20 * k, scale=k):
                p.box((-0.018, -0.018, 0), (0.018, 0.018, 0.045), "trim", srgb(hue, "trim"), skip="bt")
                for s in (-1, 1):
                    p.poly([(s * 0.022, -0.02, 0.043), (s * 0.022, 0.02, 0.043), (0, 0.02, 0.072), (0, -0.02, 0.072)][::s], "trim", srgb("#7a2a26" if k == 1 else "#d8d4c8", "trim"))
                    p.poly([(-0.018, s * 0.018, 0.045), (0.018, s * 0.018, 0.045), (0, s * 0.018, 0.07)][::-s], "trim", srgb(hue, "trim"))


# --- The walls round it
def curled(p: Mesh, path: Sequence[Sequence[float]], pitch: Sequence[float], r: float, t: Tint) -> None:
    """A telephone's cord that has been stretched through half the house. A true spiral of wire costs too much at this length: this is a three-edged bar twisted on itself, whose edges run as the turns do.
    pitch: from turn to turn between each two points of its way, short where it lies, long where it hangs."""
    q = np.asarray(path, float)
    n = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1) / np.asarray(pitch) * 2)]
    s = np.linspace(0, n[-1], round(n[-1]))
    c = np.stack([np.interp(s, n, q[:, k]) for k in range(3)], -1)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, (0.0, 1, 0.02))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    w = np.cross(d, u)
    a = np.arange(len(s)) * math.pi / 3
    v = np.vstack([c + r * (np.cos(a + k * 2.0944)[:, None] * u + np.sin(a + k * 2.0944)[:, None] * w) for k in range(3)])
    m = len(s)
    p.add(v, [(k * m + i, (k + 1) % 3 * m + i, (k + 1) % 3 * m + i + 1, k * m + i + 1) for i in range(m - 1) for k in range(3)], "plastic", t)


def telephone(p: Mesh) -> None:
    """On the wall at the origin, the receiver at its left; the floor lies 1.38 below."""
    t = srgb("#4a2c1c", "plastic")
    p.bevel_box((-0.052, -0.05, -0.108), (0.052, 0, 0.108), 0.012, "plastic", t)
    p.box((-0.008, -0.056, -0.095), (0.044, -0.049, 0.03), "plastic", dim(t, 0.72), skip="k")
    for i in range(12):
        x, z = -0.0005 + 0.0155 * (i % 3), 0.006 - 0.0235 * (i // 3)
        p.box((x - 0.0055, -0.0595, z - 0.008), (x + 0.0055, -0.055, z + 0.008), "plastic", ENAMEL, skip="kb")
    quad(p, -0.006, 0.05, 0.042, 0.075, "paper", ink("#d8d0b8"), -0.0506)  # numbers one may need
    lines(p, -0.002, 0.038, 0.066, 3, 0.006, "#8a2a24", -0.0512)
    p.tube([(-0.03, -0.062, -0.1), (-0.033, -0.09, -0.066), (-0.034, -0.096, 0.0), (-0.033, -0.09, 0.066), (-0.03, -0.062, 0.1)], [0.018, 0.022, 0.0125, 0.022, 0.018], "plastic", 7, dim(t, 1.08))
    for z in (-0.082, 0.082):
        p.lathe([(0.021, 0), (0.023, 0.016)], "plastic", 8, (-0.032, -0.062, z - 0.008), dim(t, 0.9))
    f = -1.374
    heap = [(-0.05 + (0.08 + 0.02 * math.sin(q * 1.7)) * math.cos(q), -0.135 + (0.07 + 0.012 * math.sin(q)) * math.sin(q), f + 0.012 + 0.006 * (q > 7)) for q in np.linspace(2.4, 9.6, 12)]
    way = [(-0.032, -0.07, -0.118), (-0.055, -0.075, -0.4), (-0.095, -0.085, -0.85), (-0.12, -0.1, -1.22), *heap, (0.075, -0.09, -1.2), (0.07, -0.06, -0.8), (0.04, -0.045, -0.4), (0.02, -0.035, -0.11)]
    curled(p, way, [0.036, 0.032, 0.029, 0.025, *[0.022] * 11, 0.024, 0.029, 0.032, 0.036], 0.0105, dim(t, 1.25))


def calendar(p: Mesh, rng: np.random.Generator) -> None:
    """December. N is for nights."""
    w, tall = 0.27, 0.215
    quad(p, -w / 2, 0.006, w / 2, 0.2, "paper", ink("#3a4a6a"), -0.002)  # the picture: a barn in the snow
    p.poly([(-w / 2, -0.0024, 0.006), (w / 2, -0.0024, 0.006), (w / 2, -0.0024, 0.075), (0.02, -0.0024, 0.095), (-w / 2, -0.0024, 0.07)], "paper", ink("#c8d0dc"))
    quad(p, -0.02, 0.07, 0.06, 0.12, "paper", ink("#8a2a22"), -0.0028)
    p.poly([(-0.03, -0.0032, 0.118), (0.07, -0.0032, 0.118), (0.056, -0.0032, 0.148), (-0.014, -0.0032, 0.148)], "paper", ink("#e0e4ea"))
    quad(p, 0.01, 0.07, 0.03, 0.1, "paper", ink("#e0a030"), -0.0032)
    for x, k in ((-0.09, 1.0), (-0.06, 0.7), (0.1, 0.9)):
        p.poly([(x - 0.022 * k, -0.003, 0.068), (x + 0.022 * k, -0.003, 0.068), (x, -0.003, 0.068 + 0.075 * k)], "paper", ink("#1c3a2a"))
    quad(p, -w / 2, -tall, w / 2, 0.006, "paper", (1, 0.97, 0.9, 0), -0.003)
    write(p, "DECEMBER", 0, -0.019, 0.016, ink("#a02020"), -0.0036, 0.16, middle=True)
    cw, ch, top = w / 7, 0.036, -0.028
    for i in range(6):
        quad(p, -w / 2, top - ch * i, w / 2, top - ch * i + 0.0009, "paper", ink("#8a867c"), -0.0034)
    for i in range(1, 7):
        quad(p, -w / 2 + cw * i, top - ch * 5, -w / 2 + cw * i + 0.0009, top, "paper", ink("#8a867c"), -0.0034)
    for day in range(1, 32):  # the first is a Sunday
        x, z = -w / 2 + cw * ((day - 1) % 7), top - ch * ((day - 1) // 7)
        write(p, str(day), x + 0.0028, z - 0.0095, 0.007, ink("#a02020" if day % 7 == 1 or day == 25 else "#3a3a3a"), -0.0036, 0.15)
        if day in (3, 4, 5, 9, 10, 16, 17, 18, 23, 24, 25):
            write(p, "N", x + 0.016, z - 0.03, 0.0165, ink("#24407a"), -0.0038, 0.15, 0.1, rng)
        elif day < 23:  # crossed off
            p.poly([(x + 0.006, -0.0038, z - 0.032), (x + 0.008, -0.0038, z - 0.032), (x + 0.034, -0.0038, z - 0.006), (x + 0.032, -0.0038, z - 0.006)], "paper", ink("#8a8a90"))
    x, z = -w / 2 + cw * 2.52, top - ch * 3.52
    for turn, r in ((0, 1.0), (0.35, 1.09)):  # twice round, in red
        ring = [((x + r * 0.023 * math.cos(q + turn) * k, -0.0042, z + r * 0.0205 * math.sin(q + turn) * k)) for k in (1.0, 0.9) for q in np.arange(14) * 2 * math.pi / 14]
        p.add(np.array(ring), [(i, (i + 1) % 14, 14 + (i + 1) % 14, 14 + i) for i in range(14)], "paper", ink("#c01c1c"))
    ball(p, (0, -0.006, 0.193), 0.005, "metal", STEEL, 5, 3)
    with at(p, (w / 2 + 0.03, 0, 0.06)):  # the pencil on its string
        p.tube([(0, -0.004, 0.0), (0.002, -0.006, -0.12), (0.001, -0.007, -0.2)], 0.0008, "cloth_plain", 3, ENAMEL, caps=False)
        p.tube([(0.001, -0.007, -0.2), (0.004, -0.007, -0.29), (0.0045, -0.007, -0.305)], [0.0036, 0.0036, 0.0005], "paint", 5, srgb("#c89020"))


def checked(p: Mesh, x0: float, x1: float, z0: float, z1: float, folds: int, deep: float, rows: int = 4, gather: float = 0.0) -> None:
    """Red and white check in soft folds, sewn by her mother."""
    n = folds * 4
    white, half = CLOTH, tuple((a + b) / 2 for a, b in zip(CLOTH, CHECK))
    f = lambda u, v: np.c_[x0 + (x1 - x0) * u + gather * (v - 0.5) * (0.5 - u), deep * np.sin(u * folds * 2 * math.pi) * (1.1 - 0.5 * v), z0 + (z1 - z0) * v]
    cells(p, f, n, rows, "curtain", lambda i, j: CHECK if j == 0 or (i // 2 % 2 and j % 2) else half if i // 2 % 2 or j % 2 else white)


def window_dining(a: Asset) -> None:
    """A valance and two short curtains drawn well apart, so that whoever goes by can see the lamp and the table; on the sill the arch of candles."""
    p = a.near
    with on(p, "S", 2.5, 0.18):
        with at(p, (0, -0.08, 0)):
            checked(p, -0.71, 0.71, 1.83, 2.13, 8, 0.02, 3)
            rod(p, -0.68, 0.68, 2.125, srgb("#a87c34", "metal"))
            for x0, x1 in ((-0.72, -0.45), (0.45, 0.72)):
                checked(p, x0, x1, 0.86, 1.56, 2, 0.02, 7)
            p.tube([(-0.74, 0, 1.565), (0.74, 0, 1.565)], 0.006, "chrome", 5, BRASS_C)
        with at(p, (0.26, 0.02, 0.953)):  # to one side, or it stands before the box
            wood = srgb("#c8b890", "trim")
            p.bevel_box((-0.2, -0.028, 0), (0.2, 0.028, 0.016), 0.005, "oak", PINE)
            t = np.linspace(0.0, math.pi, 13)
            p.tube([(0.185 * math.cos(q), 0, 0.016 + 0.105 * math.sin(q)) for q in t], 0.007, "oak", 4, PINE, caps=False)
            for i in range(7):
                x = -0.18 + 0.06 * i
                z = 0.016 + 0.105 * math.sqrt(max(0.0, 1 - (x / 0.187) ** 2))
                p.lathe([(0.0125, z), (0.0075, z + 0.006), (0.0075, z + 0.05)], "trim", 5, (x, 0, 0), wood)
                a.bulb("c7", "orange", (x, 0, z + 0.05), (0, 0, 1), string=45)
            quad(p, -0.05, 0.016, 0.05, 0.075, "oak", dim(PINE, 0.9), 0.0)  # two deer cut out of a board, or nearly
            cable(p, [(-0.2, 0.0, 0.008), (-0.5, -0.01, 0.006), (-0.86, -0.06, 0.004), (-0.95, -0.075, -0.3), (-1.16, -0.03, -0.63)], 0.0022, srgb("#c8c0a8", "plastic"), 3, 3)


def tray_things(p: Mesh) -> None:
    """In the high chair's frame: rings of cereal, a cup with a spout on its side, the bib over the back."""
    rng = np.random.default_rng(10)
    for _ in range(9):
        x, y = float(rng.uniform(-0.16, 0.12)), float(rng.uniform(-0.32, -0.13))
        p.lathe([(0.0078, 0), (0.0065, 0.0045), (0.0025, 0.002)], "paint", 6, (x, y, 0.782), srgb("#a87838"))
    with at(p, (0.13, -0.2, 0.812), 35), at(p, pitch=88):
        p.lathe([(0.024, -0.04), (0.029, 0.03), (0.031, 0.034), (0.028, 0.042), (0.012, 0.046), (0.009, 0.062)], "plastic", 9, tint=srgb("#3a7ab0", "plastic"))
        disc(p, (0, 0, 0.0621), 0.009, "plastic", srgb("#d8d4c4", "plastic"), 6)
    p.grid(lambda u, v: np.c_[(u - 0.5) * (0.19 - 0.06 * v), 0.197 + 0.012 * np.sin(u * 7) - 0.045 * np.clip(v - 0.8, 0, 1) * 5, 0.70 + np.minimum(v, 0.82) / 0.82 * 0.27], 4, 5, "cloth_plain", srgb("#d8c890", "cloth_plain"))


def on_the_walls(a: Asset) -> None:
    p, rng = a.near, np.random.default_rng(31)
    with on(p, "N", 1.24, 3.40, 1.38):
        telephone(p)
    with on(p, "N", 1.585, 3.40, 1.5, roll=-1.0):
        calendar(p, rng)
    # Her plates, and what her mother stitched
    for y, z, r, hue in ((1.62, 1.72, 0.115, "#34507a"), (1.32, 1.6, 0.1, "#7a2f34"), (1.62, 1.42, 0.09, "#34507a")):
        with on(p, "E", RIGHT, y, z), at(p, (0, -0.004, 0), pitch=90):
            p.lathe([(r, 0.02), (r * 0.66, 0.006)], "trim", 14, tint=srgb(hue, "trim"))
            p.lathe([(r * 0.88, 0.0175), (r * 0.72, 0.0105)], "trim", 14, tint=(0.56, 0.55, 0.51, 0))
            disc(p, (0, 0, 0.006), r * 0.66, "trim", (0.56, 0.55, 0.51, 0), 14)
            p.lathe([(r * 0.8, 0.0), (r, 0.0195)], "trim", 14, tint=(0.4, 0.4, 0.38, 0))
            for q in range(5):
                x, v = r * 0.36 * math.cos(q * 1.257), r * 0.36 * math.sin(q * 1.257)
                disc(p, (x, v, 0.0066), r * 0.15, "trim", srgb(hue, "trim"), 6)
    with on(p, "W", 1.05, 1.2, 1.58, roll=0.8):
        w, h = 0.2, 0.15
        for x0, z0, x1, z1 in ((-w, -h, w, -h + 0.022), (-w, h - 0.022, w, h), (-w, -h + 0.022, -w + 0.022, h - 0.022), (w - 0.022, -h + 0.022, w, h - 0.022)):
            p.box((x0, -0.018, z0), (x1, 0, z1), "oak", PINE, skip="k")
        quad(p, -w + 0.02, -h + 0.02, w - 0.02, h - 0.02, "cloth_plain", srgb("#c8bfa4", "cloth_plain"), -0.006)
        red, green = srgb("#9a2a2a", "cloth_plain"), srgb("#2f5a3a", "cloth_plain")
        write(p, "BLESS", 0, 0.052, 0.036, red, -0.007, 0.16, mat="cloth_plain", middle=True)
        write(p, "OUR", 0, 0.0, 0.032, red, -0.007, 0.16, mat="cloth_plain", middle=True)
        write(p, "HOME", 0, -0.055, 0.036, red, -0.007, 0.16, mat="cloth_plain", middle=True)
        for i in range(12):
            x = -0.154 + 0.028 * i
            for z in (-0.098, 0.105):
                p.poly([(x - 0.008, -0.007, z), (x, -0.007, z - 0.008), (x + 0.008, -0.007, z), (x, -0.007, z + 0.008)], "cloth_plain", green if i % 2 else red)


def dining(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    table_oak(a)
    on_the_table(a)
    lamp_leaded(a, TX, TY, 1.5)
    with at(p, (3.36, 2.12, 0), -74):
        highchair(a)
        tray_things(p)
    window_dining(a)
    on_the_walls(a)
    woven(p, first)
