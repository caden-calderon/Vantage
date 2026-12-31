"""What belongs to the walls of the young couple's house, all of it the old couple's of 1958: hooks at two heights and the divider by the door, steel cupboards, sink, stove, the pink bath, lamps on ceilings, grilles, switches, sockets.
A function for each room of coplan.ROOMS; build_couple.py calls each after the room's walls. The furnishers bring what is the young ones'."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import bfit
import numpy as np
from bfit import MILK, drum
from bnight import Pen, upright
from coplan import BACK, CEIL, FRONT, HOLES, X0, X1, Y0, Y1
from cothings import layered
from cowalls import NICKEL, PAPER, WHITE
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import lay
from things import at, dim, disc, level, quad
from walls import on, outlet, register, switch

STEEL: Tint = srgb("#9dbab2", "enamel")
"""The kitchen's cupboards: turquoise, as pale as it has become."""
TOP: Tint = srgb("#d9d2be", "trim")
PINK, PINK_D = srgb("#d2a49c", "enamel"), srgb("#c08f88", "enamel")
ENAMEL = srgb("#d8d5ca", "enamel")
BLACK = srgb("#17171a", "plastic")
HIGH, DEEP, EYE, SOFFIT = 0.91, 0.61, 1.42, 2.13


# --- The room with the door
def hooks(p: Mesh) -> None:
    """A board on the wall to the left with four hooks for those who were grown, and one a yard over the floor with four for those who were not."""
    for z, y0, y1, k in ((1.66, 1.22, 2.08, 1.0), (0.98, 2.02, 2.66, 0.8)):
        with on(p, "W", -0.95, (y0 + y1) / 2, z):
            w = (y1 - y0) / 2
            p.bevel_box((-w, -0.019, -0.045), (w, 0.001, 0.045), 0.006, "oak", (0.40, 0.42, 0.45, 0.12))
            for i in range(4):
                x = -w + (i + 0.5) * w / 2
                with at(p, (x, -0.019, 0), scale=k):  # of cast metal: a plate, a long arm up, a short one below, a knob on each
                    p.bevel_box((-0.0085, -0.0035, -0.036), (0.0085, 0, 0.03), 0.0025, "chrome", NICKEL)
                    p.tube(bend([(0, -0.002, 0.012), (0, -0.024, 0.006), (0, -0.05, 0.016), (0, -0.064, 0.044)], 2), 0.0042, "chrome", 6, NICKEL)
                    p.tube(bend([(0, -0.002, -0.022), (0, -0.018, -0.030), (0, -0.031, -0.024), (0, -0.034, -0.008)], 2), 0.0038, "chrome", 6, NICKEL)
                    for c, r in (((0, -0.0645, 0.047), 0.0072), ((0, -0.034, -0.0045), 0.006)):
                        p.lathe([(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0.02, math.pi - 0.02, 6)], "chrome", 9, c, NICKEL)


SPINDLE = [(0.0090, 0.0), (0.0090, 0.022), (0.0165, 0.031), (0.0100, 0.041), (0.0100, 0.048), (0.0195, 0.063), (0.0100, 0.078), (0.0130, 0.092), (0.0118, 0.20), (0.0145, 0.42),
           (0.0212, 0.82), (0.0110, 0.947), (0.0190, 0.965), (0.0115, 0.981), (0.0195, 1.0)]


def owners(p: Mesh) -> None:
    """Over the low hooks, in enamel left from a sled: whose they were. Two each."""
    with on(p, "W", -0.95, 2.34, 0.98):
        for i, name in enumerate("KKDD"):
            pen = Pen(upright(-0.0200))
            pen.word(name, -0.32 + (i + 0.5) * 0.16 + 0.030, -0.017, 0.038, 0.0058, 0.05, i)
            layered(p, pen, srgb("#e0d8bc" if name == "K" else "#9cc0d2", "paper"))


def divider(a: Asset) -> None:
    """1958: a low box for plants between the door and the room, spindles from it to the ceiling. Nothing grows in it: gravel, and the rims of five pots pressed into it."""
    p, x0, x1, y0, y1, h = a.near, 1.26, 1.50, Y0 + 0.004, 1.72, 0.46
    wood: Tint = (0.33, 0.34, 0.36, 0.12)
    for lo, hi in (((x0, y0, 0.05), (x0 + 0.019, y1, h)), ((x1 - 0.019, y0, 0.05), (x1, y1, h)), ((x0, y1 - 0.019, 0.05), (x1, y1, h))):
        p.bevel_box(lo, hi, 0.004, "oak", wood)
    p.box((x0 + 0.03, y0, 0), (x1 - 0.03, y1 - 0.03, 0.055), "rubber", (0.6, 0.55, 0.5, 0), skip="bt")
    rng = np.random.default_rng(58)
    nx, ny = 9, 58
    gx, gy = np.meshgrid(np.linspace(x0 + 0.019, x1 - 0.019, nx + 1), np.linspace(y0, y1 - 0.019, ny + 1))
    z = 0.385 + 0.004 * rng.normal(0, 1, gx.shape)
    for k in range(5):  # where the pots stood
        d = np.hypot(gx - 1.38, gy - (0.38 + 0.285 * k))
        z -= 0.016 * (d < 0.075) - 0.009 * np.exp(-(((d - 0.093) / 0.014) ** 2))
    n = nx + 1
    ink = np.outer(rng.uniform(0.72, 1.25, gx.size), (0.44, 0.42, 0.39))
    p.add(np.c_[gx.ravel(), gy.ravel(), z.ravel()], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(ny) for i in range(nx)], "concrete", np.c_[np.clip(ink, 0, 1), np.zeros(len(ink))], smooth=False)
    x = x1 - 0.045
    p.bevel_box((x - 0.022, y0, h - 0.02), (x + 0.022, y1 - 0.019, h + 0.002), 0.004, "oak", wood)
    p.bevel_box((x - 0.022, y0, CEIL - 0.022), (x + 0.022, y1, CEIL), 0.004, "oak", wood)
    long = (CEIL - 0.022 - h) / 2
    for i in range(7):
        y = y0 + 0.10 + 0.225 * i
        p.lathe([(r, h + q * (long - 0.004)) for r, q in SPINDLE] + [(r, CEIL - 0.022 - q * (long - 0.004)) for r, q in SPINDLE[-2::-1]], "oak", 12, (x, y, 0), wood)
    a.solid_box(x0, y0, x1, y1)


def living(a: Asset) -> None:
    p = a.near
    hooks(p)
    owners(p)
    divider(a)
    switch(p, "W", -0.95, 1.10, 2, (-1, -1))
    switch(p, "N", 1.83, FRONT, 1, (-1,))
    for side, x, y in (("W", -0.95, 2.9), ("N", 3.12, FRONT), ("N", 5.9, FRONT), ("E", X1, 0.95), ("E", X1, 3.55), ("S", 2.2, Y0), ("S", 6.2, Y0)):
        outlet(p, side, x, y)
    register(p, "S", 4.05, Y0, 0.42)
    register(p, "S", 0.86, Y0, 0.30)
    register(p, "E", X1, 2.95, 0.32)


def hall(a: Asset) -> None:
    p = a.near
    drum(a, -1.9, 3.675, 0.13)
    for side, x, y in (("S", -3.56, 3.20), ("N", -1.2, FRONT)):
        outlet(p, side, x, y)
    switch(p, "N", -5.38, FRONT, 1, (1,))
    switch(p, "N", -4.30, FRONT, 1, (-1,))
    switch(p, "S", -2.16, 3.20, 1, (-1,))
    switch(p, "N", -3.27, FRONT, 1, (-1,))
    with on(p, "S", -1.12 - 0.06, 3.20, 1.46), at(p, pitch=90):  # round, gold once: the thermostat of that year
        p.lathe([(0.046, 0), (0.0445, 0.006), (0.040, 0.008), (0.039, 0.022), (0.034, 0.029), (0.0005, 0.031)], "plastic", 28, tint=srgb("#b9a878", "plastic"))
        p.lathe([(0.0395, 0.010), (0.0408, 0.0145), (0.0395, 0.019)], "chrome", 28, tint=srgb("#a98d4e", "chrome"))
    with at(p, (-3.9, 3.675, CEIL), pitch=180):  # the smoke detector is theirs: white, new
        p.lathe([(0.07, 0), (0.07, 0.012), (0.062, 0.03), (0.042, 0.037), (0.0005, 0.038)], "plastic", 28, tint=srgb("#dcdad2", "plastic"))
    with on(p, "N", -4.40 - 0.02, FRONT, 2.24):  # the bell's box, a long chime of brass pipes
        p.bevel_box((-0.085, -0.045, -0.055), (0.085, 0, 0.055), 0.008, "plastic", srgb("#d5cbb0", "plastic"))


def bowl_lamp(p: Mesh, x: float, y: float) -> None:
    """Pressed glass on a ceiling, pale, a brass knob in its middle; not on."""
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.062, 0), (0.060, 0.012), (0.03, 0.018)], "metal", 20, tint=srgb("#a08a58", "metal"))
        p.lathe([(0.158, 0.028), (0.16, 0.034), (0.147, 0.050), (0.105, 0.071), (0.05, 0.082), (0.012, 0.084)], "glaze", 28, tint=MILK)
        p.lathe([(0.158, 0.028), (0.03, 0.022)], "glaze", 28, tint=dim(MILK, 0.8))
        p.lathe([(0.010, 0.083), (0.011, 0.091), (0.006, 0.100), (0.0005, 0.102)], "metal", 12, tint=srgb("#a08a58", "metal"))


def nursery(a: Asset) -> None:
    p = a.near
    switch(p, "S", -5.72, Y0, 1, (-1,))
    switch(p, "E", -5.55, 3.13, 1, (1,))
    for side, x, y in (("W", X0, 1.35), ("W", X0, 3.45), ("N", -7.0, FRONT), ("E", -5.55, 1.55), ("S", -5.9, Y0)):
        outlet(p, side, x, y)


def empty(a: Asset) -> None:
    p = a.near
    bowl_lamp(p, -2.9, 1.64)
    switch(p, "N", -2.17, 3.10, 1, (-1,))
    for side, x, y in (("N", -2.75, 3.10), ("E", -1.05, 2.3), ("S", -4.25, Y0), ("S", -2.05, Y0)):
        outlet(p, side, x, y)
    register(p, "S", -3.3, Y0, 0.32)


def rod(p: Mesh, x: float, y0: float, y1: float, z: float, shelf: tuple[float, float]) -> None:
    """A closet's pole and the shelf over it."""
    p.tube([(x, y0, z), (x, y1, z)], 0.0165, "oak", 16, (0.42, 0.42, 0.42, 0), caps=False)
    p.bevel_box((shelf[0], y0, z + 0.09), (shelf[1], y1, z + 0.11), 0.003, "trim", WHITE)
    for y, s in ((y0, 1), (y1, -1)):
        a, b = sorted((y, y + s * 0.018))
        p.box((shelf[0], a, z + 0.01), (shelf[1], b, z + 0.09), "trim", WHITE)


def closet(a: Asset) -> None:
    rod(a.near, -5.17, Y0, 3.10, 1.68, (-5.45, -5.12))


def wardrobe(a: Asset) -> None:
    rod(a.near, -8.93, BACK, Y1, 1.70, (X0, -8.88))


# --- Kitchen
def pressed(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float) -> None:
    """The field of a pressed steel door: it stands forward on a soft slope, its corners round. From its slope one reads in lamplight that this is a sheet, not a board."""
    k, rings = 6, []
    for inn, out in ((0.0, -0.0002), (0.003, 0.0006), (0.007, 0.0024), (0.010, 0.003)):
        r = 0.034 - inn
        for cx, cz, t0 in ((x1 - 0.034, z1 - 0.034, 0), (x0 + 0.034, z1 - 0.034, 1), (x0 + 0.034, z0 + 0.034, 2), (x1 - 0.034, z0 + 0.034, 3)):
            t = (t0 + np.linspace(0, 1, k)) * math.pi / 2
            rings.append(np.c_[cx + r * np.cos(t), np.full(k, y - out), cz + r * np.sin(t)])
    v, n = np.concatenate(rings), 4 * k
    p.add(v, [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(3) for j in range(n)], "enamel", STEEL, smooth=True)
    p.poly([tuple(q) for q in v[-n:]], "enamel", STEEL)


def steel(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, pull: str) -> None:
    """A front pressed out of sheet steel: its edge rolled over, on a door a field pressed forward by 3 mm, a chrome bow to pull it by. pull: l, r (a door's, upright), h (a drawer's), "" none."""
    g = 0.002
    soft(p, (x0 + g, y - 0.019, z0 + g), (x1 - g, y, z1 - g), 0.0055, "enamel", STEEL, "k")
    if pull in ("l", "r") and x1 - x0 > 0.2 and z1 - z0 > 0.25:
        pressed(p, x0 + 0.058, z0 + 0.05, x1 - 0.058, z1 - 0.05, y - 0.019)
    if not pull:
        return
    wide = 0.048
    if pull == "h":
        c, d = ((x0 + x1) / 2, (z0 + z1) / 2), (1, 0)
    else:
        c, d = (x0 + 0.032 if pull == "l" else x1 - 0.032, z1 - 0.10 if z0 < 1 else z0 + 0.10), (0, 1)
    way = [(c[0] + d[0] * u, y - 0.019 - o, c[1] + d[1] * u) for u, o in ((-wide, 0.0), (-wide, 0.012), (-wide * 0.72, 0.023), (0, 0.027), (wide * 0.72, 0.023), (wide, 0.012), (wide, 0.0))]
    p.tube(bend(way, 2)[1:-1], 0.0044, "chrome", 6, NICKEL, caps=False)
    for u in (-wide, wide):
        with at(p, (c[0] + d[0] * u, y - 0.019, c[1] + d[1] * u), pitch=90):
            p.lathe([(0.009, 0), (0.0085, 0.002), (0.005, 0.0035)], "chrome", 9, tint=NICKEL)


def base(p: Mesh, x0: float, x1: float, fronts: Sequence[tuple[float, float, str]]) -> None:
    """Steel units under a worktop, against a wall at y 0. fronts: `d` a drawer over a door, `dd` over two, `4` four drawers, `s` two doors under a blind front."""
    f, top = -(DEEP - 0.05), HIGH - 0.038
    p.box((x0, f, 0.10), (x1, -0.002, top), "enamel", dim(STEEL, 0.9), skip="kbt")
    p.box((x0, f + 0.06, 0), (x1, -0.002, 0.101), "rubber", (0.7, 0.7, 0.75, 0.2), skip="kbt")
    p.poly([(x0, f, 0.10), (x0, f + 0.06, 0.10), (x1, f + 0.06, 0.10), (x1, f, 0.10)], "enamel", dim(STEEL, 0.5))
    for a, b, what in fronts:
        if what == "4":
            for z0, z1 in pairwise((0.11, 0.33, 0.52, 0.70, top - 0.008)):
                steel(p, a, z0, b, z1, f, "h")
            continue
        m = (a + b) / 2
        steel(p, a, 0.70, b, top - 0.008, f, "" if what == "s" else "h")
        if what == "d":
            steel(p, a, 0.11, b, 0.70, f, "l")
        else:
            steel(p, a, 0.11, m, 0.70, f, "r")
            steel(p, m, 0.11, b, 0.70, f, "l")


def worktop(p: Mesh, x0: float, x1: float, hole: tuple[float, float, float, float] | None = None) -> None:
    """Laminate, cream, under a band of ribbed chrome; it goes up the wall by a hand."""
    u0, v0, u1, v1 = hole or (x1, -0.1, x1, -0.1)
    for a, b, c, d in ((x0, -DEEP, u0, -0.018), (u0, -DEEP, u1, v0), (u0, v1, u1, -0.018), (u1, -DEEP, x1, -0.018)):
        if c - a > 1e-4:
            level(p, a, b, c, d, HIGH, "trim", TOP)
    prof = [(-DEEP, HIGH), (-DEEP - 0.0035, HIGH + 0.0006), (-DEEP - 0.005, HIGH - 0.003), (-DEEP - 0.0038, HIGH - 0.009), (-DEEP - 0.005, HIGH - 0.014), (-DEEP - 0.0038, HIGH - 0.019), (-DEEP - 0.005, HIGH - 0.024), (-DEEP - 0.0038, HIGH - 0.029), (-DEEP - 0.005, HIGH - 0.034), (-DEEP, HIGH - 0.038), (-DEEP + 0.05, HIGH - 0.038)]
    n = len(prof)
    p.add(np.array([(x, y, z) for x in (x0, x1) for y, z in prof]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "chrome", NICKEL, smooth=True)
    for x, s in ((x0, -1), (x1, 1)):
        p.poly([(x, 0, HIGH), (x, -DEEP - 0.004, HIGH), (x, -DEEP - 0.004, HIGH - 0.038), (x, 0, HIGH - 0.038)][::s], "chrome", NICKEL)
    p.box((x0, -0.018, HIGH), (x1, 0, HIGH + 0.09), "trim", TOP, skip="kb")
    p.box((x0, -0.0195, HIGH + 0.086), (x1, 0, HIGH + 0.094), "chrome", NICKEL, skip="k")


def splash(p: Mesh, x0: float, z0: float, x1: float, z1: float) -> None:
    first = len(p.faces)
    p.box((x0, -0.007, z0), (x1, 0, z1), "tile", (0.53, 0.52, 0.485, 0), skip="kb")
    for i in range(first, len(p.faces)):
        p.uvs[i] = p.uvs[i] * 1.39


def upper(p: Mesh, x0: float, x1: float, z0: float, doors: int, bare: int = -1, deep: float = 0.32) -> None:
    """Wall cupboards up to a boxed-in soffit. bare: the one whose door is off, so that one sees its shelves."""
    z1, w = SOFFIT, (x1 - x0) / doors
    t = 0.012
    for i in range(doors):
        a, b = x0 + i * w, x0 + (i + 1) * w
        if i != bare:
            p.box((a, -deep, z0), (b, -0.002, z1), "enamel", dim(STEEL, 0.9), skip="k")
            steel(p, a, z0 + 0.003, b, z1 - 0.003, -deep, "r" if i % 2 == 0 else "l")
            continue
        inside = srgb("#d3cdb8", "enamel")
        p.box((a, -deep, z0), (b, -0.002, z1), "enamel", dim(STEEL, 0.9), skip="kf")
        lay(p, z0, [(a, z1), (b, z1)], [(a + t, z0 + t, b - t, z1 - t)], [(-1e9, -1e9, 1e9, 1e9, "enamel", STEEL)], y=-deep)
        quad(p, a + t, z0 + t, b - t, z1 - t, "enamel", dim(inside, 0.9), -0.004)
        for x, s in ((a + t, 1), (b - t, -1)):
            p.poly([(x, -deep, z0 + t), (x, -0.004, z0 + t), (x, -0.004, z1 - t), (x, -deep, z1 - t)][::s], "enamel", inside)
        p.poly([(a + t, -0.004, z1 - t), (b - t, -0.004, z1 - t), (b - t, -deep, z1 - t), (a + t, -deep, z1 - t)], "enamel", inside)
        level(p, a + t, -deep, b - t, -0.004, z0 + t, "enamel", inside)
        p.box((a + t, -deep + 0.02, z0 + 0.35), (b - t, -0.004, z0 + 0.362), "enamel", inside, skip="klr")
        for z in (z0 + 0.09, z1 - 0.12):  # its two hinges have stayed
            p.box((a + 0.001, -deep - 0.003, z), (a + 0.010, -deep, z + 0.05), "chrome", NICKEL, skip="k")


def soffit(p: Mesh, x0: float, x1: float, deep: float = 0.32) -> None:
    """Boxed in from the cupboards to the ceiling, as was done that year."""
    p.box((x0 - 0.02, -deep - 0.02, SOFFIT), (x1 + 0.02, 0, CEIL), "plaster", PAPER["kitchen"][1], skip="kt")


SHELF = (1.96, 3.04)
"""Where the cupboards left of the window begin and end; the open one is the third of three."""


def quarter(p: Mesh, x: float, z0: float) -> None:
    """The end of the row: three shelves, a quarter of a round each, on a back."""
    r, n = 0.24, 12
    for z in (z0, z0 + 0.34, SOFFIT - 0.014):
        o = [(x, 0.0), (x, -r - 0.05)] + [(x + r * math.sin(t), -0.05 - r * math.cos(t)) for t in np.linspace(0.08, math.pi / 2, n)] + [(x + r, 0.0)]
        m = len(o)
        v = np.array([(u, w, q) for q in (z, z + 0.014) for u, w in o])
        p.add(v, [tuple(range(m))[::-1], tuple(range(m, 2 * m)), *((i, i + 1, m + i + 1, m + i) for i in range(1, m - 1))], "enamel", STEEL)
    quad(p, x, z0, x + r, SOFFIT, "enamel", dim(STEEL, 0.95), -0.003)


def kitchen(a: Asset) -> None:
    p = a.near
    with on(p, "N", 0, Y1):
        x0, x1 = 1.96, 4.52
        base(p, x0, x1, ((x0, 2.42, "4"), (2.42, 3.20, "dd"), (3.20, 4.20, "s"), (4.20, x1, "d")))
        worktop(p, x0 - 0.01, x1, (3.312, -0.53, 4.088, -0.075))
        base(p, 5.30, 5.84, ((5.30, 5.84, "d"),))
        worktop(p, 5.30, 5.85)
        with white_goods():
            bfit.basins(p, 3.30, -0.54, 4.10, -0.065)
            with at(p, (4.91, 0, 0)):
                bfit.stove(p, 0.77)
        w = HOLES["w_sink"]
        splash(p, x0 - 0.01, HIGH + 0.094, w.a - 0.08, EYE)
        splash(p, w.b + 0.08, HIGH + 0.094, 5.85, EYE)
        upper(p, *SHELF, EYE, 3, 2)
        upper(p, 4.36, 4.52, EYE, 1)
        upper(p, 4.52, 5.30, 1.72, 2)
        upper(p, 5.30, 5.84, EYE, 1)
        quarter(p, 5.84, EYE)
        soffit(p, *SHELF)
        soffit(p, 4.36, 6.06)
        a.solid_box(x0 - 0.01, -DEEP, 5.85, 0)
        tube_lamp(a, 3.70, 2.19)
        for x in (2.26, 4.44, 5.62):
            with at(p, (x, -0.007, 1.17)):
                _outlet(p)
    with on(p, "S", 0, BACK):  # over the place of the refrigerator
        upper(p, -5.12, -4.28, 1.80, 2)
        soffit(p, -5.12, -4.28)
        sooty(p, -5.14, -4.26)
    switch(p, "S", 1.86, BACK, 2, (-1, 1))
    outlet(p, "S", 3.9, BACK)
    outlet(p, "S", 4.36, BACK, 0.45)
    outlet(p, "W", 0.60, 6.9)
    with at(p, (3.0, 5.75, CEIL), pitch=180):  # a ring of cold light nobody has on in the evening
        p.lathe([(0.075, 0), (0.073, 0.02), (0.02, 0.035), (0.018, 0.06), (0.05, 0.066), (0.0005, 0.07)], "enamel", 24, tint=ENAMEL)
        t = np.linspace(0, 2 * math.pi, 41)
        p.tube(np.c_[0.15 * np.cos(t), 0.15 * np.sin(t), np.full(41, 0.055)], 0.0145, "glaze", 12, MILK, caps=False)
        for q in np.arange(4) * math.pi / 2 + 0.3:
            p.tube([(0.045 * math.cos(q), 0.045 * math.sin(q), 0.045), (0.14 * math.cos(q), 0.14 * math.sin(q), 0.045)], 0.004, "metal", 6, NICKEL, caps=False)
    register(p, "E", X1, 7.0, 0.3)


def _outlet(p: Mesh) -> None:
    """walls.outlet in the frame that is current, for one that sits on tiles."""
    ivory = srgb("#cfc4a4", "plastic")
    p.bevel_box((-0.035, -0.006, -0.057), (0.035, 0.001, 0.057), 0.0022, "plastic", ivory)
    for dz in (-0.022, 0.022):
        t = np.arange(16) / 16 * 2 * math.pi
        o = np.c_[0.0165 * np.cos(t), np.clip(0.0165 * np.sin(t), -0.0142, 0.0142)]
        p.poly([(u, -0.0064, dz + v) for u, v in o * 1.06], "plastic", dim(ivory, 0.45))
        p.poly([(u, -0.0068, dz + v) for u, v in o], "plastic", dim(ivory, 0.9))
        for dx, h in ((-0.0064, 0.0052), (0.0064, 0.0042)):
            quad(p, dx - 0.0012, dz + 0.0015 - h, dx + 0.0012, dz + 0.0015 + h, "plastic", srgb("#1a1814", "plastic"), -0.0071)


def sooty(p: Mesh, x0: float, x1: float) -> None:
    """The warm air of thirty-eight years behind a refrigerator: a brown bloom up the wall, sharp at its sides, and the two lines where it stood."""
    n, m = 12, 10
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1))
    clean = np.array(PAPER["kitchen"][2][:3])
    k = np.clip((v - 0.55) / 0.45, 0, 1) ** 1.6 * (0.35 + 0.65 * np.sin(u * math.pi)) * 0.42
    ink = clean * (1 - k[..., None] * (0.55, 0.75, 1.0))
    s = n + 1
    p.add(np.c_[(x0 + (x1 - x0) * u).ravel(), np.full(u.size, -0.0012), (0.08 + 1.70 * v).ravel()], [(j * s + i, j * s + i + 1, (j + 1) * s + i + 1, (j + 1) * s + i) for j in range(m) for i in range(n)], "plaster", np.c_[ink.reshape(-1, 3), np.zeros(u.size)])
    for x in (x0, x1):
        quad(p, x - 0.004, 0.08, x + 0.004, 1.72, "plaster", dim(PAPER["kitchen"][1], 0.62), -0.0016)


@contextmanager
def white_goods() -> Iterator[None]:
    """tools/blue's stove in this kitchen's white, its bath in this bath's pink."""
    was, rays = (bfit.GOLD, bfit.POWDER, bfit.POWDER_D), bfit.rim

    def finer(n: int | np.ndarray) -> int | np.ndarray:
        """Two rays for one: a number of them, or the angles themselves."""
        return n * 2 if isinstance(n, int) else (n[:, None] + (np.diff(n, append=n[0] + 2 * math.pi))[:, None] * np.arange(2) / 2).ravel() % (2 * math.pi)

    bfit.rim = lambda *a: rays(*a[:-1], finer(a[-1]))  # rounder than there
    bfit.GOLD, bfit.POWDER, bfit.POWDER_D = ENAMEL, PINK, PINK_D
    try:
        yield
    finally:
        bfit.GOLD, bfit.POWDER, bfit.POWDER_D = was
        bfit.rim = rays


def tube_lamp(a: Asset, x: float, z: float) -> None:
    """Over the sink, on the wall over its window: a tube in a trough of white tin. The one light in the kitchen that is on."""
    p, w = a.near, 0.31
    soft(p, (x - w, -0.085, z), (x + w, 0, z + 0.035), 0.006, "enamel", ENAMEL, "k")
    v = [(x + s * w, y, q) for s in (-1, 1) for y, q in ((-0.085, z + 0.002), (-0.115, z - 0.03), (-0.113, z - 0.031), (-0.083, z))]
    p.add(np.array(v), [(1, 5, 4, 0), (3, 7, 6, 2), (2, 6, 5, 1)], "enamel", ENAMEL)
    glow_ = np.array([(1.0, 0.72, 0.42, k) for k in np.repeat((0.22, 0.44, 0.44, 0.22), 15)])
    q = np.array([-w + 0.03, -w + 0.09, w - 0.09, w - 0.03])
    t = np.arange(15) / 14 * 2 * math.pi
    ring = np.vstack([np.c_[np.full(15, x + e), -0.055 + 0.013 * np.sin(t), z - 0.024 + 0.013 * np.cos(t)] for e in q])
    p.add(ring, [(k * 15 + i, k * 15 + i + 1, (k + 1) * 15 + i + 1, (k + 1) * 15 + i) for k in range(3) for i in range(14)], "lit", glow_, smooth=True)
    for s in (-1, 1):
        p.bevel_box((x + s * (w - 0.018) - 0.014, -0.07, z - 0.044), (x + s * (w - 0.018) + 0.014, -0.038, z + 0.002), 0.004, "plastic", srgb("#d8d4c6", "plastic"))
    p.tube([(x + w - 0.06, -0.078, z), (x + w - 0.06, -0.078, z - 0.10)], 0.0008, "metal", 4, NICKEL, caps=False)
    p.lathe([(0.0005, -0.009), (0.0038, -0.006), (0.0042, 0.0), (0.0005, 0.008)], "plastic", 10, (x + w - 0.06, -0.078, z - 0.106), srgb("#d8d4c6", "plastic"))
    a.lamp("table", (x, -0.06, z - 0.06), 0.22, (1, 0.60, 0.27), size=0.09, room="kitchen")


def dining(a: Asset) -> None:
    p = a.near
    switch(p, "S", -1.17, BACK, 1, (1,))
    for side, x, y in (("N", -0.6, Y1), ("W", -2.5, 5.4), ("E", 0.5, 4.75), ("S", -0.3, BACK)):
        outlet(p, side, x, y)
    register(p, "N", -1.7, Y1, 0.32)


def bedroom(a: Asset) -> None:
    p = a.near
    bowl_lamp(p, -6.2, 5.9)
    switch(p, "S", -5.42, BACK, 1, (-1,))
    for side, x, y in (("N", -8.32, Y1), ("N", -6.58, Y1), ("E", -4.3, 6.0), ("S", -7.2, BACK)):
        outlet(p, side, x, y)
    register(p, "N", -5.9, Y1, 0.34)


# --- Bath
def water_closet(p: Mesh) -> None:
    """tools/blue's water closet, rounder: its tank at the wall on y 0; the lid is down."""
    t = np.arange(52) / 52 * 2 * math.pi
    bfit.rings(p, [bfit.oval(0, -0.1, rx, ry, z, 7, t) for rx, ry, z in ((0.165, 0.064, 0.365), (0.187, 0.078, 0.375), (0.198, 0.084, 0.42), (0.205, 0.0885, 0.69))], "enamel", PINK)
    bfit.rings(p, [bfit.oval(0, -0.1, rx, ry, z, 7, t) for rx, ry, z in ((0.208, 0.092, 0.691), (0.217, 0.0985, 0.697), (0.219, 0.0995, 0.717), (0.211, 0.0935, 0.728), (0.18, 0.066, 0.731))], "enamel", PINK, close=True)
    with at(p, (-0.145, -0.1865, 0.635), pitch=90):
        p.lathe([(0.014, 0), (0.013, 0.007), (0.007, 0.01), (0.0065, 0.02)], "chrome", 12)
    p.tube([(-0.146, -0.206, 0.635), (-0.12, -0.21, 0.633), (-0.085, -0.212, 0.625)], [0.0065, 0.0055, 0.0085], "chrome", 10)
    prof = ((0.118, 0.225, 0.0, -0.27, 3.2), (0.116, 0.222, 0.018, -0.27, 3.2), (0.102, 0.205, 0.04, -0.272, 3), (0.092, 0.19, 0.11, -0.28, 2.8), (0.102, 0.2, 0.19, -0.305, 2.6), (0.138, 0.225, 0.27, -0.355, 2.4), (0.172, 0.242, 0.335, -0.39, 2.2), (0.181, 0.246, 0.372, -0.396, 2.15), (0.179, 0.244, 0.386, -0.396, 2.15))
    bfit.rings(p, [bfit.oval(0, cy, rx, ry, z, e, t) for rx, ry, z, cy, e in prof], "enamel", PINK)
    soft(p, (-0.12, -0.24, 0.26), (0.12, -0.03, 0.372), 0.02, "enamel", PINK, "tbk")
    for s in (-1, 1):
        p.lathe([(0.016, 0), (0.014, 0.012), (0.0004, 0.017)], "glaze", 10, (s * 0.108, -0.215, 0.03), PINK)
        p.tube([(s * 0.075 - 0.018, -0.178, 0.402), (s * 0.075 + 0.018, -0.178, 0.402)], 0.0095, "plastic", 8, srgb("#dddad0", "plastic"))
    seat = srgb("#dddad0", "plastic")
    bfit.rings(p, [bfit.oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.239, 0.386), (0.186, 0.246, 0.391), (0.186, 0.246, 0.402), (0.18, 0.241, 0.405))], "plastic", seat)
    bfit.rings(p, [bfit.oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.238, 0.407), (0.185, 0.245, 0.411), (0.185, 0.245, 0.419), (0.172, 0.23, 0.427), (0.1, 0.14, 0.431))], "plastic", seat, close=True)
    p.tube([(-0.18, -0.008, 0.17), (-0.18, -0.05, 0.17)], [0.011, 0.009], "chrome", 10)
    with at(p, (-0.18, -0.05, 0.17), pitch=90):
        p.lathe([(0.006, 0), (0.017, 0.006), (0.017, 0.014), (0.004, 0.018)], "chrome", 12)
    p.tube([(-0.18, -0.042, 0.178), (-0.183, -0.05, 0.25), (-0.16, -0.075, 0.31), (-0.145, -0.09, 0.372)], 0.0045, "chrome", 6, caps=False)


def basin(a: Asset) -> None:
    """Pink, on two chrome legs, with a bar for a towel at either side; its taps on the wall side. Over it a mirror cabinet let into the wall, a dark tube on each side. Against a wall at y 0."""
    p, w, d, h = a.near, 0.29, 0.46, 0.82
    cx, cy = 0.0, -0.255
    edge, t = bfit.rim(-w, -d, w, 0, cx, cy, h, 72)
    corner = lambda q, r: np.array([(x, y) for x, y in oblong(-w - q, -d - q, w + q, 0, (r, 0.004, 0.004, r), 7)])
    n = len(t)
    bowl = [bfit.oval(cx, cy, rx, ry, z, e, t) for rx, ry, z, e in ((0.225, 0.155, h - 0.004, 2.8), (0.215, 0.146, h - 0.012, 2.7), (0.205, 0.137, h - 0.035, 2.6), (0.17, 0.112, h - 0.10, 2.4), (0.10, 0.07, h - 0.14, 2.1), (0.024, 0.022, h - 0.147, 2.0))]
    edge[:, 0] = np.clip(edge[:, 0], -w + 0.004, w - 0.004)
    p.add(np.vstack([edge, bowl[0]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "enamel", PINK)
    bfit.rings(p, bowl, "enamel", PINK, close=True)
    loops(p, [raise_(corner(-0.03, 0.03), h - 0.152), raise_(corner(0.0, 0.03), h - 0.10), raise_(corner(0.004, 0.03), h - 0.02), raise_(corner(0.003, 0.03), h - 0.004), raise_(corner(-0.004, 0.028), h + 0.0004)], "enamel", PINK)
    p.poly([(*q, h - 0.152) for q in corner(-0.03, 0.03)[::-1]], "enamel", PINK_D)
    soft(p, (-w, -0.022, h), (w, 0, h + 0.10), 0.007, "enamel", PINK, "kb")
    disc(p, (cx, cy, h - 0.1462), 0.02, "chrome", PLAIN, 18)
    for s in (-1, 1):  # legs, bars
        p.tube([(s * 0.25, -d + 0.04, 0.004), (s * 0.25, -d + 0.04, h - 0.115)], 0.0125, "chrome", 16)
        p.lathe([(0.022, 0), (0.02, 0.008), (0.0125, 0.014)], "chrome", 16, (s * 0.25, -d + 0.04, 0))
        p.tube(bend([(s * 0.25, -d + 0.04, h - 0.17), (s * 0.325, -d + 0.045, h - 0.17), (s * 0.345, -d + 0.09, h - 0.17), (s * 0.345, -0.09, h - 0.17), (s * 0.33, -0.03, h - 0.17), (s * 0.33, 0, h - 0.17)], 3), 0.0065, "chrome", 12)
        with at(p, (s * 0.115, -0.055, h)):
            p.lathe([(0.026, 0), (0.024, 0.006), (0.012, 0.012), (0.0115, 0.03), (0.022, 0.036), (0.023, 0.05), (0.0005, 0.055)], "chrome", 18)
    p.lathe([(0.026, 0), (0.024, 0.008), (0.017, 0.012)], "chrome", 18, (0, -0.055, h))
    p.tube(bend([(0, -0.055, h + 0.008), (0, -0.058, h + 0.045), (0, -0.09, h + 0.066), (0, -0.145, h + 0.052), (0, -0.152, h + 0.036)], 3), 0.0105, "chrome", 14)
    p.tube(bend([(0.0, -0.20, h - 0.15), (0, -0.20, h - 0.30), (0, -0.17, h - 0.345), (0, -0.13, h - 0.30), (0, -0.09, h - 0.27), (0, 0, h - 0.27)], 3), 0.0165, "chrome", 12)
    # The cabinet: let into the wall, only its mirror stands out
    x0, z0, x1, z1 = -0.21, 1.33, 0.21, 1.86
    soft(p, (x0, -0.016, z0), (x1, 0, z1), 0.003, "chrome", srgb("#b9b6ab", "chrome"), "k")
    quad(p, x0 + 0.009, z0 + 0.009, x1 - 0.009, z1 - 0.009, "chrome", (0.62, 0.63, 0.64, 0), -0.0166)
    for s in (-1, 1):
        soft(p, (s * 0.265 - 0.022, -0.03, z0 + 0.02), (s * 0.265 + 0.022, 0, z1 - 0.02), 0.005, "chrome", NICKEL, "k")
        p.tube([(s * 0.265, -0.052, z0 + 0.06), (s * 0.265, -0.052, z1 - 0.06)], 0.0145, "glaze", 14, MILK)
        for z in (z0 + 0.05, z1 - 0.05):
            p.bevel_box((s * 0.265 - 0.016, -0.066, z - 0.016), (s * 0.265 + 0.016, -0.028, z + 0.016), 0.004, "plastic", srgb("#d8d4c6", "plastic"))
    a.solid_box(-w, -d, w, 0)


def bath(a: Asset) -> None:
    p = a.near
    with white_goods():
        k = 1.6 / 1.45
        with at(p, (-2.6 + 0.45 * k, 0.5, 0), scale=(k, 1, 1)):
            bfit.tub(a)
        with on(p, "E", -2.60, 6.02):
            water_closet(p)  # with a seat of their own, white: the first thing they bought for the house
            a.solid_box(-0.2, -0.65, 0.2, 0)
    with on(p, "E", -2.60, 5.10):
        basin(a)
    with on(p, "W", -4.20, 6.36, 0.95), at(p, roll=0):  # a bar by the tub, screwed on late and well
        p.tube(bend([(-0.24, -0.002, -0.09), (-0.23, -0.05, -0.085), (-0.20, -0.06, -0.075), (0.20, -0.06, 0.075), (0.23, -0.05, 0.085), (0.24, -0.002, 0.09)], 3), 0.0155, "chrome", 16, srgb("#b9b6ab", "chrome"))
        for s in (-1, 1):
            with at(p, (s * 0.24, 0, s * 0.09), pitch=90):
                p.lathe([(0.04, 0), (0.038, 0.004), (0.018, 0.007)], "chrome", 20, tint=srgb("#b9b6ab", "chrome"))
    with on(p, "W", -4.20, 5.30, 1.30):  # the towel bar, of glass once, of chrome since
        p.tube([(-0.28, -0.065, 0), (0.28, -0.065, 0)], 0.0085, "chrome", 14, caps=False)
        for s in (-1, 1):
            p.bevel_box((s * 0.28 - 0.016, -0.077, -0.018), (s * 0.28 + 0.016, 0, 0.018), 0.005, "glaze", srgb("#cf9f98", "glaze"))
    switch(p, "S", -3.20, BACK, 1, (-1,))
    outlet(p, "E", -2.60, 4.62, 1.12)
    with at(p, (-3.45, 5.9, CEIL)):  # the fan
        p.box((-0.12, -0.12, -0.012), (0.12, 0.12, 0), "plastic", srgb("#d2cbb6", "plastic"), skip="t")
        for i in range(8):
            level_down(p, -0.1, -0.094 + 0.025 * i, 0.1, -0.082 + 0.025 * i, -0.0125)


def level_down(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float) -> None:
    p.poly([(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)], "plastic", (0.02, 0.02, 0.02, 0))


def bare(a: Asset) -> None:
    """For looking at the empty house: a lamp where each of theirs will be."""
    for x, y, z, much, name in ((-7.2, 2.1, 2.1, 0.42, "nursery"), (2.2, 2.9, 0.95, 0.26, "living"), (-1.0, 6.0, 1.5, 0.2, "dining"), (-8.3, 6.6, 0.45, 0.12, "bedroom")):
        a.lamp("table", (x, y, z), much, size=0.05, room=name)
