"""What belongs to the walls of the signalman's house: kitchen units, sink, stove and refrigerator, basin and water closet, warm-water heaters, switches, sockets, lamps on ceilings, the fire's opening, the pegs. A function for each room of
enplan.ROOMS; build_engineer.py calls each after the room's walls. The shapes that are any house's come from tools/blue/bfit.py, in this house's colours."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

import bfit
import numpy as np
from enline import GREEN, IRON
from enplan import CEIL, HOLES, X0, X1, Y0, Y1
from enwalls import STEEL, TRIM
from forms import soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import lay
from things import at, dim, light_bulb, quad
from walls import on, outlet, switch

APPLE = srgb("#e2ddce", "enamel")
"""Stove, refrigerator, steel cupboards: white enamel of 1958, gone to cream."""
MAPLE: Tint = srgb("#b98d5c", "oak")
"""The worktop by the oven: a baker's board, scrubbed."""
HIGH, DEEP, EYE = bfit.HIGH, bfit.DEEP, bfit.EYE


@contextmanager
def dressed(module: ModuleType, **colours: Tint) -> Iterator[None]:
    """The other house's pieces in our colours."""
    was = {k: getattr(module, k) for k in colours}
    for k, v in colours.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(module, k, v)


def shade_lamp(a: Asset, x: float, y: float, z: float, r: float, much: float, room: str, rod: bool = True, kind: str = "ceiling", shows: float = 1.0, deep: float = 0.0) -> None:
    """A works lamp: a cone of enamelled steel, green outside and white within, on a pipe from the ceiling; its bulb looks out below. deep: a collar so high under the cone; the bulb sits within it, and light falls on what is below and nowhere else."""
    p = a.near
    z += deep
    with at(p, (x, y, 0)):
        if rod:
            p.tube([(0, 0, z + 0.10), (0, 0, CEIL)], 0.007, "paint", 8, GREEN, caps=False)
            p.lathe([(0.03, CEIL), (0.03, CEIL - 0.006), (0.008, CEIL - 0.022)][::-1], "paint", 16, tint=GREEN)
        outer = [(r, z), (r * 1.01, z + 0.004), (r * 0.93, z + 0.022), (r * 0.62, z + 0.058), (r * 0.3, z + 0.082), (0.026, z + 0.098), (0.024, z + 0.125), (0.012, z + 0.132)]
        p.lathe(outer, "enamel", 28, tint=srgb("#2c5140", "enamel"))
        if deep:
            p.lathe([(r, z - deep), (r, z + 0.001)], "enamel", 28, tint=srgb("#2c5140", "enamel"))
            p.lathe([(r * 0.985, z + 0.001), (r * 0.985, z - deep), (r, z - deep)], "enamel", 28, tint=(0.52, 0.51, 0.48, 0))
        inner = [(r * 0.99, z + 0.002), (r * 0.9, z + 0.021), (r * 0.6, z + 0.055), (0.03, z + 0.078)]
        n = 29
        if much:
            glow = np.repeat([(1.0, 0.62, 0.28, 0.10), (1.0, 0.64, 0.30, 0.16), (1.0, 0.66, 0.33, 0.30), (1.0, 0.7, 0.38, 0.5)], n, 0)
            p.lathe(inner[::-1], "lit", 28, tint=glow[::-1] * (1, 1, 1, shows))  # type: ignore[arg-type]
            light_bulb(p, (0, 0, z + 0.03), (7.0 if much > 0.1 else 3.0) * shows, 0.027, sides=14)
            a.lamp(kind, (0, 0, z - 0.01), much, size=0.05, room=room)
        else:
            p.lathe(inner[::-1], "enamel", 28, tint=(0.52, 0.51, 0.48, 0))
            with at(p, (0, 0, z + 0.075), pitch=180):
                p.lathe([(0.012, 0), (0.014, 0.02), (0.027, 0.045), (0.024, 0.065), (0.0004, 0.074)], "glaze", 14, tint=(0.6, 0.59, 0.55, 0))


def hall(a: Asset) -> None:
    p = a.near
    shade_lamp(a, 0.35, 1.45, 2.14, 0.15, 0.11, "hall", shows=0.45)  # turned down: the train is what one sees first
    shade_lamp(a, 0.6, 4.7, 2.14, 0.13, 0.095, "hall")
    # Two small ones on the bridge's front chord, their cups turned up at the train and away from whoever comes in
    for x in (-0.42, 0.66):
        p.tube([(x, 2.418, 2.148), (x, 2.34, 2.105), (x, 2.262, 2.098)], 0.0035, "metal", 7, srgb("#2c3032", "metal"), caps=False)
        with at(p, (x, 2.255, 2.092), pitch=-28):
            p.lathe([(0.0004, -0.012), (0.014, -0.010), (0.024, 0.004), (0.031, 0.030), (0.033, 0.034)], "enamel", 20, tint=srgb("#2c5140", "enamel"))
            p.lathe([(0.032, 0.034), (0.029, 0.029), (0.022, 0.006), (0.0004, 0.0)][::-1], "lit", 20, tint=np.repeat([(1.0, 0.7, 0.38, 0.35), (1.0, 0.68, 0.36, 0.28), (1.0, 0.64, 0.30, 0.14), (1.0, 0.62, 0.28, 0.08)], 21, 0))  # type: ignore[arg-type]
            light_bulb(p, (0, 0, 0.018), 4.0, 0.010, sides=10)
            a.lamp("figure", (0, 0, 0.040), 0.034, (1.0, 0.56, 0.22), 0.012, room="hall")
    switch(p, "E", 1.25, 2.40, 2, (1, -1))
    switch(p, "W", -0.05, 5.9, 1, (-1,))
    outlet(p, "W", -1.05, 1.95)
    outlet(p, "E", 1.25, 4.9)
    bfit.heater(p, "E", 1.25, 3.9, 1.2)
    # A station's row of iron hooks on a green board, left wall
    with on(p, "W", -1.05, 1.02, 1.66):
        p.bevel_box((-0.72, -0.018, -0.05), (0.62, 0.001, 0.05), 0.005, "paint", GREEN)
        for i in range(6):
            with at(p, (-0.62 + 0.225 * i, -0.018, 0)):
                p.bevel_box((-0.011, -0.004, -0.036), (0.011, 0, 0.03), 0.002, "metal", IRON)
                p.tube([(0, -0.003, 0.012), (0, -0.045, 0.018), (0, -0.062, 0.04), (0, -0.064, 0.058)], [0.0055, 0.0055, 0.005, 0.0048], "metal", 8, IRON)
                p.tube([(0, -0.003, -0.018), (0, -0.03, -0.024), (0, -0.037, -0.008)], [0.005, 0.0045, 0.0042], "metal", 8, IRON)
                for z in (0.022, -0.029):
                    with at(p, (0, -0.004, z), pitch=90):
                        p.lathe([(0.004, 0), (0.003, 0.0015), (0.0004, 0.002)], "metal", 8, tint=STEEL)


def hearth(a: Asset) -> None:
    """Common brick, the chimney of the furnace gone by behind it. A shelf of the railway's own wood: a sleeper from the branch, sawn through, its spike holes in it."""
    p, h = a.near, HOLES["hearth"]
    m, half, top, deep = (h.a + h.b) / 2, (h.b - h.a) / 2, h.z1, h.hi - h.lo
    soot = lambda k: (*(0.5 * k * v for v in (1.0, 0.95, 0.9)), 0.0)
    clean: Tint = (0.5, 0.47, 0.44, 0.03)
    with on(p, "E", X1, m):
        b, c = half - 0.12, 0.045
        p.poly([(-b, deep, 0), (b, deep, 0), (b * 0.96, deep - 0.05, top + 0.06), (-b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.16))
        p.poly([(-half, -c, 0), (-b, deep, 0), (-b * 0.96, deep - 0.05, top + 0.06), (-half, -c, top + 0.06)], "brick_old", soot(0.3))
        p.poly([(b, deep, 0), (half, -c, 0), (half, -c, top + 0.06), (b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.3))
        p.poly([(-half, -c + 0.02, top + 0.05), (-b, deep, top + 0.05), (b, deep, top + 0.05), (half, -c + 0.02, top + 0.05)], "rubber", dim(PLAIN, 0.4))
        p.poly([(-half, 0, 0.013), (half, 0, 0.013), (b, deep, 0.013), (-b, deep, 0.013)], "brick_old", soot(0.34))
        w, high = half + 0.25, 1.02
        lay(p, 0.0, [(-w, high), (w, high)], [(-half, 0, half, top)], [(-1e9, -1e9, 1e9, 1e9, "brick_old", clean)], y=-c)
        p.poly([(-half, -c, top), (half, -c, top), (half, 0.05, top), (-half, 0.05, top)], "brick_old", soot(0.7))
        for x, s in ((-w, 1), (w, -1)):
            p.poly([(x, -c, 0), (x, 0, 0), (x, 0, high), (x, -c, high)][::-s], "brick_old", clean)
        soft(p, (-w - 0.05, -0.43, 0), (w + 0.05, 0.0, 0.016), 0.005, "concrete", (0.32, 0.31, 0.30, 0.1), "kb")
        soft(p, (-w - 0.10, -0.20, high), (w + 0.10, 0, high + 0.11), 0.012, "wood_raw", srgb("#4a3a2c", "wood_raw"), "k")
        for x in (-0.46, -0.41, 0.42, 0.47):  # where the spikes were
            quad(p, x - 0.007, high + 0.05, x + 0.007, high + 0.064, "rubber", dim(PLAIN, 0.35), -0.2006)
    a.solid_box(X1 - 0.21, m - half - 0.35, X1, m + half + 0.35)


def living(a: Asset) -> None:
    p = a.near
    hearth(a)
    bfit.heater(p, "S", 4.7, Y0, 2.5)
    bfit.heater(p, "W", 1.35, 3.9, 1.6)
    switch(p, "W", 1.35, 2.42, 3, (1, -1, 1))
    for side, x, y in (("W", 1.35, 2.75), ("S", 2.5, Y0), ("S", 6.45, Y0), ("E", X1, 2.9), ("N", 6.1, 5.2), ("N", 8.0, 5.2)):
        outlet(p, side, x, y)


def steel_base(p: Mesh, x0: float, x1: float, fronts: tuple[tuple[float, float, str], ...]) -> None:
    """Units of enamelled steel under a worktop, against a wall at y 0: flat fronts with rolled edges, a bar of chrome on each. fronts as in bfit.base; `o` a drawer over a door, the drawer pulled out a hand."""
    f, top = -(DEEP - 0.05), HIGH - 0.04
    p.box((x0, f, 0.095), (x1, -0.002, top), "enamel", dim(APPLE, 0.8), skip="kbt")
    p.box((x0, f + 0.065, 0), (x1, -0.002, 0.096), "rubber", (0.6, 0.6, 0.62, 0.2), skip="kbt")
    p.poly([(x0, f, 0.095), (x0, f + 0.065, 0.095), (x1, f + 0.065, 0.095), (x1, f, 0.095)], "enamel", dim(APPLE, 0.5))

    def leaf_(a: float, z0: float, b: float, z1: float, bar: str) -> None:
        soft(p, (a + 0.003, f - 0.02, z0 + 0.003), (b - 0.003, f, z1 - 0.003), 0.007, "enamel", APPLE, "k", once=True)
        u, w = ((a + b) / 2, (z0 + z1) / 2) if bar == "m" else (a + 0.045 if bar == "l" else b - 0.045, z1 - 0.09 if z0 < 1 else z0 + 0.09)
        d = (0.045, 0.0) if bar == "m" else (0.0, 0.045)
        p.tube([(u - d[0], f - 0.019, w - d[1]), (u - d[0] * 0.9, f - 0.043, w - d[1] * 0.9), (u + d[0] * 0.9, f - 0.043, w + d[1] * 0.9), (u + d[0], f - 0.019, w + d[1])], 0.0045, "chrome", 8)
    for a, b, what in fronts:
        if what == "4":
            for z0, z1 in ((0.105, 0.33), (0.33, 0.52), (0.52, 0.69), (0.69, top - 0.005)):
                leaf_(a, z0, b, z1, "m")
            continue
        m = (a + b) / 2
        if what != "o":
            leaf_(a, 0.70, b, top - 0.005, "m")
        if what in "do":
            leaf_(a, 0.105, b, 0.69, "r")
        else:
            leaf_(a, 0.105, m, 0.69, "r")
            leaf_(m, 0.105, b, 0.69, "l")


def steel_upper(p: Mesh, x0: float, x1: float, z0: float, z1: float, doors: int, deep: float = 0.32) -> None:
    soft(p, (x0, -deep, z0), (x1, -0.002, z1), 0.006, "enamel", dim(APPLE, 0.85), "k")
    w = (x1 - x0) / doors
    for i in range(doors):
        a, b = x0 + i * w, x0 + (i + 1) * w
        soft(p, (a + 0.003, -deep - 0.02, z0 + 0.003), (b - 0.003, -deep, z1 - 0.003), 0.007, "enamel", APPLE, "k", once=True)
        u = b - 0.045 if doors == 1 or i % 2 == 0 else a + 0.045
        p.tube([(u, -deep - 0.019, z0 + 0.04), (u, -deep - 0.043, z0 + 0.045), (u, -deep - 0.043, z0 + 0.125), (u, -deep - 0.019, z0 + 0.13)], 0.0045, "chrome", 8)


def board_top(p: Mesh, x0: float, x1: float) -> None:
    """Hard maple, four fingers thick, laid on edge in strips and scrubbed white in its middle: she had it from the bakery when they went over to steel."""
    n = 11
    rng = np.random.default_rng(3)
    for i in range(n):
        y0, y1 = -DEEP - 0.02 + (DEEP + 0.018) * i / n, -DEEP - 0.02 + (DEEP + 0.018) * (i + 1) / n
        t = dim(MAPLE, float(rng.uniform(0.9, 1.12)) * (1.12 if 2 < i < 8 else 1.0))
        p.poly([(x0, y0, HIGH + 0.02), (x1, y0, HIGH + 0.02), (x1, y1, HIGH + 0.02), (x0, y1, HIGH + 0.02)], "oak", t)
    soft(p, (x0, -DEEP - 0.024, HIGH - 0.04), (x1, -0.002, HIGH + 0.0196), 0.006, "oak", MAPLE, "kt")


def kitchen(a: Asset) -> None:
    p = a.near
    with dressed(bfit, GOLD=APPLE, COLONIAL=APPLE, TOP=srgb("#a9b0a2", "trim")):
        # The garden side: from the back door to the right wall, the sink under the window
        with on(p, "N", 0, Y1):
            x0, x1, s0, s1 = 3.30, 8.40, 5.80, 6.60
            steel_base(p, x0, 7.62, ((x0, 3.84, "d"), (3.84, 4.30, "4"), (4.30, 5.02, "dd"), (5.02, 5.72, "dd"), (5.72, 6.68, "s"), (6.68, 7.14, "o"), (7.14, 7.62, "d")))
            bfit.worktop(p, 4.32, 7.64, (s0 + 0.012, -0.53, s1 - 0.012, -0.075))
            board_top(p, x0 - 0.012, 4.31)
            bfit.basins(p, s0, -0.54, s1, -0.065)
            w = HOLES["w_sink"]
            bfit.splash(p, 4.32, HIGH + 0.095, w.a - 0.093, EYE)
            bfit.splash(p, w.b + 0.093, HIGH + 0.095, 7.64, EYE)
            bfit.splash(p, x0 - 0.012, HIGH + 0.02, 4.32, EYE)
            steel_upper(p, x0, 4.26, EYE, 2.14, 2)
            steel_upper(p, 4.28, w.a - 0.1, EYE, 2.14, 3)
            a.solid_box(x0 - 0.012, -DEEP, 7.64, 0)
            bfit.refrigerator(p, 7.67, x1)
            steel_upper(p, 7.05, 7.64, EYE, 2.14, 1)
            a.solid_box(7.66, -0.71, x1, 0)
        # The railway's side: the stove, a worktop, the hood
        with on(p, "S", 0, 5.3):
            steel_base(p, -7.80, -7.06, ((-7.80, -7.06, "dd"),))
            bfit.worktop(p, -7.81, -7.05)
            bfit.splash(p, -7.81, HIGH + 0.095, -7.05, EYE)
            bfit.splash(p, -7.05, 0.92, -6.27, 1.52)
            steel_upper(p, -7.80, -7.06, EYE, 2.14, 2)
            a.solid_box(-7.81, -DEEP, -6.27, 0)
            with at(p, (-6.66, 0, 0)):
                bfit.stove(p)
                hood = a.lamps[:]
                bfit.hood(a)
                a.lamps[:] = hood
                a.lamp("table", (0, -0.36, 1.50), 0.085, size=0.035, room="kitchen")
    switch(p, "S", 1.2, 6.25, 2, (-1, 1))
    switch(p, "N", 2.86, Y1, 1, (-1,))
    outlet(p, "N", 0.3, Y1)
    outlet(p, "S", 2.62, 5.3, 0.3)
    outlet(p, "E", X1, 6.55)
    with at(p, (0, -0.007, 0)):
        for x in (3.6, 4.9, 7.3):
            outlet(p, "N", x, Y1, 1.14)
    bfit.heater(p, "N", 0.75, Y1, 1.3)
    shade_lamp(a, 3.65, 6.02, 1.64, 0.19, 0.26, "kitchen", deep=0.115)


def bench(a: Asset) -> None:
    p = a.near
    switch(p, "E", -1.15, 3.06, 2, (1, -1))
    for side, x, y, z in (("W", X0, 0.72, 0.3), ("W", X0, 1.25, 1.02), ("W", X0, 3.35, 1.02), ("E", -1.15, 3.9, 0.3), ("N", -2.2, 6.05, 0.3)):
        outlet(p, side, x, y, z)
    bfit.heater(p, "S", -2.45, Y0, 1.3)
    shade_lamp(a, -2.3, 4.2, 2.10, 0.16, 0.0, "bench")


def wash(a: Asset) -> None:
    p = a.near
    white = srgb("#dcd8ca", "enamel")
    with dressed(bfit, POWDER=white, POWDER_D=dim(white, 0.85), srgb=lambda h, m="paint": srgb("#e0dccf" if h == "#a4bccb" else h, m)):  # type: ignore[arg-type]
        with on(p, "W", X0, 6.62):
            bfit.closet_(p)
            a.solid_box(-0.2, -0.65, 0.2, 0)
        with on(p, "S", -2.30, 6.15):
            bfit.basin(a)
    switch(p, "E", -0.15, 7.55, 1, (-1,))
    outlet(p, "N", -1.0, Y1, 1.1)
    bfit.heater(p, "N", -2.9, Y1, 1.0)
    bfit.drum(a, -1.9, 7.1, 0.13)


def bare(a: Asset) -> None:
    """For looking at the empty house."""
    a.lamp("table", (4.2, 1.2, 1.9), 0.4, size=0.05, room="living")
    a.lamp("table", (-3.0, 2.6, 1.5), 0.3, size=0.05, room="bench")


__all__ = ["APPLE", "MAPLE", "TRIM", "math"]
