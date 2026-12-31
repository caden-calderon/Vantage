"""The rooms at the young couple's back: the one nobody has decided anything about, the pink bath, and the bedroom where they lie on the floor exactly where two others lay for thirty-eight years."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from bnight import night_light, toothbrush
from coday import candolier
from coplan import BACK, HOLES, X0, Y0, Y1
from cothings import (
    CARD,
    HARD,
    IRON,
    NICKEL,
    PAGE,
    PAINT,
    Pen,
    film,
    glass_of,
    hers,
    his,
    layered,
    lead,
    upright,
    woven,
)
from drape import curtain, fall, patched, shapes, sheet
from forms import bend, loops, oblong, raise_, soft
from gbedroom import pump
from gcloth import plump
from gkitchen import over_rail
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import SPINES, hang
from shell import hue
from small import blob, cable, carton
from things import at, ball, dim, disc, level, puff, quad, rounded, spine_dye
from walls import on

BRASS = srgb("#b08e48", "chrome")
YOLK = hue("#d2a648", "cloth_plain")
LINEN = srgb("#d6d3c9", "cloth_plain")


# --- The room nobody has decided about
def tape_measure(p: Mesh) -> None:
    """Of steel, pulled out over the carpet and locked at a yard and a bit; whatever was measured for, nobody wrote it down. The pencil lies where it would have been."""
    first = 1.10
    with at(p, (-3.02, 1.16, 0.0), 63):
        body = lambda g, x: np.array([(x, y, z) for y, z in oblong(-0.034 + g, 0.0 + g, 0.034 - g, 0.062 - g, (0.006, 0.022, 0.022, 0.006), 5)])
        steel, yellow = srgb("#b4b1a8", "chrome"), srgb("#c9992c", "plastic")
        with at(p, (0, 0, 0.0015)):
            loops(p, [body(0.004, -0.019), body(0.0, -0.016), body(0.0, 0.016), body(0.004, 0.019)], "chrome", steel, cap=True, first=True)
            for s in (-1, 1):
                with at(p, (s * 0.0192, 0, 0.031), roll=90 * s):
                    p.lathe([(0.022, 0.0), (0.022, 0.0008), (0.0005, 0.0010)], "plastic", 28, tint=yellow)
            p.bevel_box((-0.008, -0.040, 0.046), (0.008, -0.026, 0.056), 0.002, "plastic", srgb("#1c1c1e", "plastic"))
        n, m = 34, 4

        def blade(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            y = -0.034 - first * v
            x = (u - 0.5) * 0.019
            return np.c_[x + 0.006 * np.sin(v * 5), y, 0.0095 * np.exp(-v * 14) + 0.0035 + 7.0 * x**2 + 0.0012 * np.sin(v * 21)]

        p.grid(lambda u, v: blade(1 - u, v), m, n, "paint", srgb("#c9a43a"))
        p.grid(lambda u, v: blade(u, v) - (0, 0, 0.0004), m, n, "metal", IRON)
        ink = Pen(lambda x, y: np.c_[x + 0.006 * np.sin((-y - 0.034) / first * 5), y, blade(np.asarray(x) / 0.019 + 0.5, (-np.asarray(y) - 0.034) / first)[:, 2] + 0.0004])
        for i in range(1, 174):
            y = -0.034 - first + i * 0.00635
            long = 0.0085 if i % 4 == 0 else 0.0045
            ink.line([(0.0092, y), (0.0092 - long, y)], 0.0005 if i % 4 else 0.0008)
        ink.into(p, srgb("#1c1b1a", "paper"))
        e = blade(np.array([0.5]), np.array([1.0]))[0]
        p.bevel_box((e[0] - 0.009, e[1] - 0.0018, 0.0005), (e[0] + 0.009, e[1] + 0.0004, 0.013), 0.0006, "chrome", steel)
    with at(p, (-2.44, 0.78, 0.0042), -38):
        t = np.arange(7) / 6 * 2 * math.pi
        ring = lambda x, r: np.c_[np.full(7, x), r * np.cos(t), r * np.sin(t)]
        p.add(np.vstack([ring(-0.078, 0.0036), ring(0.055, 0.0036)]), [(i, i + 1, 8 + i, 7 + i) for i in range(6)], "paint", srgb("#c9992c"))
        p.tube([(0.055, 0, 0), (0.072, 0, 0), (0.077, 0, 0)], [0.0035, 0.0012, 0.0003], "oak", 9, (0.7, 0.75, 0.8, 0))
        p.tube([(-0.083, 0, 0), (-0.078, 0, 0)], 0.0037, "chrome", 12, NICKEL)
        p.tube([(-0.091, 0, 0), (-0.083, 0, 0)], [0.003, 0.0034], "rubber", 12, srgb("#b8706a", "rubber"))


def tacks(p: Mesh) -> None:
    """At the corners of the big fresh oblong: three thumb tacks, and under one of them the corner of whatever it was."""
    with on(p, "E", -1.05, 1.35, 1.52):
        for x, z in ((-0.30, 0.45), (0.30, 0.45), (0.30, -0.45)):
            with at(p, (x, -0.0015, z), pitch=90):
                p.lathe([(0.0052, 0.0), (0.0050, 0.0012), (0.0028, 0.0022), (0.0005, 0.0025)], "chrome", 16, tint=BRASS)
        p.poly([(0.312, -0.0022, 0.462), (0.262, -0.0022, 0.462), (0.270, -0.0022, 0.446), (0.288, -0.0022, 0.440), (0.294, -0.0022, 0.424), (0.312, -0.0022, 0.414)], "paper", srgb("#2c4668", "paper"))


def hangers(p: Mesh) -> None:
    """Seven of wire and one of wood, pushed together and one apart; they hang from a pole with nothing else on it."""
    x, z = -5.17, 1.68
    for i, y in enumerate((1.98, 2.015, 2.045, 2.09, 2.115, 2.16, 2.55, 2.31)):
        wood = i == 7
        with at(p, (x, y, z + 0.0165), (6, -4, 9, 2, -7, 5, 16, -3)[i]):
            wire = srgb("#8d8a80", "metal")
            hook = [(0.0, 0, -0.085), (0.0, 0, -0.050), (0.014, 0, -0.034), (0.0215, 0, -0.016), (0.0165, 0, 0.0005), (0.0, 0, 0.0025), (-0.0165, 0, -0.004), (-0.0195, 0, -0.016)]
            p.tube(bend(hook, 2), 0.0021 if wood else 0.0015, "chrome" if wood else "metal", 4, NICKEL if wood else wire)
            if wood:
                q = [(-0.215, 0, -0.150), (-0.19, 0, -0.128), (-0.09, 0, -0.098), (0, 0, -0.086), (0.09, 0, -0.098), (0.19, 0, -0.128), (0.215, 0, -0.150)]
                p.tube(bend(q, 3), [0.006, *[0.0105] * 17, 0.006], "oak", 12, (0.48, 0.56, 0.60, 0.1))
            else:
                t = 0.001 * (i % 3)
                p.tube([(-0.006, t, -0.075), (0.005, t, -0.079), (-0.004, t, -0.084), (0.004, t, -0.088)], 0.0014, "metal", 6, wire, caps=False)
                p.tube([(0, 0, -0.085), (-0.10, 0, -0.118), (-0.198, 0, -0.157), (-0.2035, 0, -0.164), (-0.197, 0, -0.1705), (0.0, 0, -0.1735 - 0.004 * (i % 2)), (0.197, 0, -0.1705), (0.2035, 0, -0.164), (0.198, 0, -0.157), (0.10, 0, -0.118), (0, 0, -0.085)], 0.0013, "metal", 5, wire, caps=False)


def marble(p: Mesh) -> None:
    """In the closet's far corner, in the pile. Green, with a yellow twist."""
    c = np.array([-5.415, 2.62, 0.0085])
    ball(p, c, 0.008, "glaze", srgb("#2f6a4a", "glaze"), 24, 16)
    for k in range(2):
        t = np.linspace(0.3, math.pi - 0.3, 13)
        v = []
        for s in (-1, 1):
            a = t * 2.2 + k * math.pi + s * 0.16
            v.append(c + 0.00812 * np.c_[np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
        q = np.vstack(v)
        p.add(q, [(i, 13 + i, 14 + i, i + 1) for i in range(12)], "glaze", srgb("#c9a43a", "glaze"), smooth=True)


def empty(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    h = HOLES["w_empty"]
    candolier(a, -3.22, 0.135, h.z0 + 0.003, 184, 37)
    lead(p, "S", -4.25, Y0, [(-4.22, Y0 + 0.035, 0.13), (-4.12, Y0 + 0.02, 0.10), (-3.99, Y0 + 0.016, 0.34), (-3.945, Y0 + 0.018, 0.69), (-3.925, Y0 + 0.060, 0.765), (-3.86, Y0 + 0.048, h.z0 + 0.0065), (-3.70, Y0 + 0.012, h.z0 + 0.0060), (-3.40, 0.155, h.z0 + 0.0060), (-3.345, 0.137, h.z0 + 0.0075)], hue="#cfc6ac")
    tape_measure(p)
    tacks(p)
    hangers(p)
    marble(p)
    woven(p, first)


# --- The bath
def soaking(p: Mesh) -> None:
    """In the basin: water gone yellow, a roller's sleeve, two brushes with their handles over the rim. Somebody meant to come back in five minutes."""
    h = 0.82
    with on(p, "E", -2.60, 5.10):
        cx, cy, z = 0.0, -0.255, h - 0.062
        t = np.arange(40) / 40 * 2 * math.pi
        rx, ry = 0.196, 0.130
        e = 2.55
        r = ((np.abs(np.cos(t)) / rx) ** e + (np.abs(np.sin(t)) / ry) ** e) ** (-1 / e)
        water = hue("#d2b05e", "glaze")
        ring = lambda k, dz: np.c_[cx + k * r * np.cos(t), cy + k * r * np.sin(t), np.full(40, z + dz)]
        loops(p, [ring(1.0, 0.0012), ring(0.985, 0.0), ring(0.6, 0.0004), ring(0.25, -0.0002)], "glaze", [dim(water, 1.05), water, dim(water, 0.94), dim(water, 0.9)], cap=True)
        with at(p, (cx + 0.035, cy + 0.035, z + 0.006), 24):  # the sleeve, half under
            q = np.arange(21) / 20 * 2 * math.pi
            v = np.vstack([np.c_[np.full(21, x), 0.0215 * k * np.cos(q), 0.0215 * k * np.sin(q)] for x, k in ((-0.112, 0.9), (-0.108, 1), (0.108, 1), (0.112, 0.9))])
            p.add(v, [(j * 21 + i, j * 21 + i + 1, (j + 1) * 21 + i + 1, (j + 1) * 21 + i) for j in range(3) for i in range(20)], "wool", hue("#dcb85c", "wool"), smooth=True)
            for s in (-1, 1):
                p.poly([(s * 0.1122, 0.0195 * math.cos(g), 0.0195 * math.sin(g)) for g in q[:-1]][::s], "paper", CARD)
        for x, yaw, dye in ((-0.09, 62, "#9a3a2c"), (-0.15, 78, "#c9b894")):
            with at(p, (cx + x, cy + 0.030, z + 0.008), yaw, pitch=0, roll=27):
                s = lambda q, w, d: np.c_[np.full(16, q), oblong(-w, -d, w, d, min(w, d) * 0.98, 3)]
                loops(p, [s(q, w, d) for q, w, d in ((-0.205, 0.004, 0.0035), (-0.200, 0.0085, 0.005), (-0.15, 0.0095, 0.0058), (-0.10, 0.0075, 0.0055), (-0.05, 0.015, 0.0066), (-0.035, 0.0205, 0.007))], "paint", srgb(dye), cap=True, first=True)
                loops(p, [s(q, w, d) for q, w, d in ((-0.036, 0.0212, 0.0078), (0.004, 0.0214, 0.0078))], "chrome", BRASS, smooth=False)
        for x, long in ((0.20, 0.05), (0.212, 0.028), (-0.215, 0.035)):  # drips over the rim
            p.tube([(x, -0.40, h + 0.0012), (x + 0.001, -0.44, h + 0.0012), (x, -0.4645, h - 0.008), (x, -0.4660, h - 0.012 - long)], [0.0022, 0.0030, 0.0028, 0.0038], "enamel", 8, PAINT)
        with at(p, (0.225, -0.075, h + 0.0008)):  # a jam jar: two brushes, one new, one not
            p.clear([(0.0005, 0.0), (0.029, 0.0006), (0.031, 0.005), (0.031, 0.070), (0.026, 0.078), (0.026, 0.090), (0.0245, 0.090), (0.0245, 0.078), (0.0295, 0.069), (0.0295, 0.006), (0.0005, 0.005)], 28)
            p.lathe([(0.0258, 0.0892), (0.0264, 0.0902), (0.0246, 0.0906)], "glaze", 28, tint=srgb("#a9bcc4", "glaze"))
            for s, dye, worn in ((-1, "#b0483c", True), (1, "#3f7a8c", False)):
                with at(p, (0.012 * s, 0.004 * s, 0.006), 40 * s, roll=9 * s):
                    toothbrush(p, dye, worn)
        with at(p, (-0.235, -0.085, h + 0.0008), 12):  # soap, thin as a leaf, on the new cake
            s = lambda g, z_: raise_(oblong(-0.040 + g, -0.026 + g, 0.040 - g, 0.026 - g, 0.02 - g * 0.4, 5), z_)
            loops(p, [s(0.004, 0.0), s(0.0, 0.006), s(0.0, 0.014), s(0.004, 0.019), s(0.012, 0.021)], "plastic", srgb("#e0d6c0", "plastic"), cap=True)
            with at(p, (0.004, 0.002, 0.0212), 9):
                loops(p, [s(0.010, 0.0) * (0.9, 0.9, 1), s(0.008, 0.002) * (0.9, 0.9, 1), s(0.012, 0.0045) * (0.9, 0.9, 1)], "plastic", srgb("#c9958c", "plastic"), cap=True)


def new_towel(p: Mesh) -> None:
    """On the old rail the best thing they were given: thick, white, their two letters on it, and still the ribbon round it; nobody dares."""
    with on(p, "W", -4.20, 5.30, 1.30), at(p, (0.02, -0.065, 0)):
        c = srgb("#dcd9cf", "wool")
        over_rail(p, 0.40, 0.47, 0.40, 0.0085, "wool", lambda i, j: c, 12, 24, 5, 0.004, thick=0.011, wall=0.056)
        # the ribbon, right round both halves
        t = hue("#d2a648", "cloth_plain")
        y0, y1 = -0.050, 0.044
        z = -0.25
        o = [(-0.208, y0), (0.208, y0), (0.208, y1), (-0.208, y1)]
        for i in range(4):
            a, b = o[i], o[(i + 1) % 4]
            p.poly([(*a, z - 0.011), (*b, z - 0.011), (*b, z + 0.011), (*a, z + 0.011)], "cloth_plain", t)
        for s in (-1, 1):
            q = bend([(0, y0 - 0.004, z), (s * 0.03, y0 - 0.020, z + 0.018), (s * 0.058, y0 - 0.014, z + 0.012), (s * 0.055, y0 - 0.006, z - 0.006), (s * 0.02, y0 - 0.004, z - 0.002), (0, y0 - 0.004, z)], 4)
            w = np.interp(np.linspace(0, 1, len(q)), (0, 0.4, 1), (0.004, 0.0105, 0.004))
            n = len(q)
            v = np.vstack([q - np.c_[0 * w, 0 * w, w], q + np.c_[0 * w, 0 * w, w]])
            f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
            p.add(v, f, "cloth_plain", t, smooth=True)
            p.add(v, [r[::-1] for r in f], "cloth_plain", dim(t, 0.82), smooth=True)
            p.poly([(s * 0.002, y0 - 0.0045, z - 0.004), (s * 0.016, y0 - 0.0045, z - 0.004), (s * 0.040, y0 - 0.006, z - 0.075), (s * 0.032, y0 - 0.006, z - 0.068), (s * 0.024, y0 - 0.006, z - 0.078)][:: s], "cloth_plain", dim(t, 0.94))
        ball(p, (0, y0 - 0.008, z), 0.0085, "cloth_plain", t, 14, 8)
        pen = Pen(upright(y0 - 0.0016))
        pen.word("R", -0.034, -0.40, 0.034, 0.0042, 0.16)
        pen.word("H", 0.010, -0.40, 0.034, 0.0042, 0.16)
        layered(p, pen, hue("#c9a24a", "cloth_plain"), "cloth_plain")


def shower(p: Mesh) -> None:
    """New, white, creased as it was folded in its packet; twelve rings, one of them not through its hole."""
    y, z, x0, x1 = 6.92, 1.96, -4.17, -3.72
    white = srgb("#d9dad6", "curtain")
    with at(p, (0, y, 0)):
        x = curtain(Mesh(), x0, x1, 0.30, z - 0.045, "curtain", white, full=2.6, folds=9, deep=0.036, seed=12, cell=0.034)
        rest = np.stack(np.meshgrid(np.linspace(0, 1.17, x.shape[1]), np.linspace(0, 1.6, x.shape[0])), -1)
        sheet(p, x, rest, "curtain", white, 0.002, back=False)
    for i in range(12):
        x = x0 + 0.018 + (x1 - x0 - 0.036) * i / 11
        t = np.linspace(0, 2 * math.pi, 15)
        p.tube(np.c_[np.full(15, x) + 0.004 * np.sin(t), y + 0.021 * np.sin(t), z - 0.012 + 0.031 * np.cos(t)], 0.0019, "plastic", 5, white, caps=False)


def on_the_tank(p: Mesh) -> None:
    """A roll of paper, and what one reads there: how to raise the other kind of house."""
    with on(p, "E", -2.60, 6.02, 0.7335), at(p, (-0.10, -0.095, 0)):
        p.lathe([(0.021, 0.0005), (0.052, 0.0005), (0.053, 0.05), (0.052, 0.100), (0.021, 0.100)], "paper", 32, tint=srgb("#d9d5ca", "paper"))
        p.lathe([(0.021, 0.100), (0.0195, 0.060), (0.021, 0.0005)], "paper", 24, tint=CARD)
    with on(p, "E", -2.60, 6.02, 0.7335), at(p, (0.07, -0.098, 0), 8):
        w, d, t = 0.150, 0.110, 0.021
        p.box((-w / 2, -d / 2 + 0.003, 0.0015), (w / 2 - 0.003, d / 2 - 0.003, t - 0.0015), "paper", PAGE)
        for z in (0.0, t - 0.0015):
            p.box((-w / 2 - 0.0008, -d / 2, z), (w / 2, d / 2, z + 0.0015), "paper", srgb("#7a93a0", "paper"))
        p.box((-w / 2 - 0.0016, -d / 2, 0), (-w / 2 - 0.0005, d / 2, t), "paper", srgb("#7a93a0", "paper"))
        with at(p, (0, 0, t + 0.0003), -90, pitch=-90):
            pen = Pen(upright(-0.0004))
            pen.word("2000", -0.040, 0.028, 0.026, 0.0038, 0)
            pen.word("NAMES", -0.042, -0.006, 0.021, 0.0032, 0)
            pen.into(p, PAGE)
        for x in (0.03, 0.045, 0.055):  # corners turned down
            p.poly([(x, -d / 2 - 0.004, t * 0.5), (x + 0.007, -d / 2 - 0.0045, t * 0.5), (x + 0.007, -d / 2 + 0.004, t * 0.5)], "paper", PAGE)


def bath(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    soaking(p)
    new_towel(p)
    shower(p)
    on_the_tank(p)
    with on(p, "S", -3.20, BACK, 1.18):  # a thumb, on its way to the light
        for x, z, rx, rz in ((0.014, -0.030, 0.0085, 0.0115), (0.018, 0.034, 0.004, 0.005)):
            p.poly([(x + rx * math.cos(t) * (1 + 0.08 * math.sin(3 * t)), -0.0075, z + rz * math.sin(t)) for t in np.arange(18) / 18 * 2 * math.pi], "enamel", PAINT)
    with at(p, (-3.42, 5.12, 0.0), 91):  # the mat: their own
        n = 30
        w, d = 0.62, 0.40
        p.grid(lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * d, 0.011 * np.clip(np.minimum(np.minimum(u, 1 - u) * w, np.minimum(v, 1 - v) * d) / 0.012, 0, 1) ** 0.5 + 0.0010 * np.sin(u * 90) * np.sin(v * 60) + 0.001], n, 20, "carpet", srgb("#cda95a", "carpet"))
    night_light(a, "E", -2.60, 4.62, 1.12, 0.035, "bath")
    woven(p, first)


# --- The bedroom
BED = (-7.45, 6.68)
WIDE, LONG, HIGH = 1.38, 1.86, 0.215


def bed(p: Mesh) -> None:
    """A mattress on the carpet, head to the wall, where the outline of another bed is on the paper. Slept in; the quilt was sewn by somebody who could, of what was over from forty years of dresses. Her side is turned back."""
    x0, x1 = BED[0] - WIDE / 2, BED[0] + WIDE / 2
    y0, y1 = BED[1] - LONG / 2, Y1 - 0.012
    first = len(p.faces)
    puff(p, (x0, y0, 0.004), (x1, y1, HIGH), 0.045, "cloth_plain", LINEN, 0.010, 7, wob=0.003, seed=6)
    for z in (0.052, HIGH - 0.045):
        o = oblong(x0 + 0.004, y0 + 0.004, x1 - 0.004, y1 - 0.004, 0.05, 5)
        p.tube([(*q, z) for q in [*o, o[0]]], 0.0042, "cloth_plain", 6, dim(LINEN, 0.82), caps=False)
    # Two pillows, close together; each keeps the shape of a head
    for x, dx, yaw, seed in ((BED[0] - 0.33, 0.02, 3, 1), (BED[0] + 0.32, -0.05, -5, 2)):
        case = 0.62, 0.42, srgb("#d4d2ca" if seed == 1 else "#c9d0d2", "cloth_plain"), 0.105, 20, 14, (dx, -0.02, 0.305, 0.235), seed
        lie = plump(Mesh(), *case)  # feathers push it round a little while they settle: laid straight again
        along_ = (lie[:, -1] - lie[:, 0]).mean(0)
        with at(p, (x, y1 - 0.235, HIGH + 0.012), yaw - math.degrees(math.atan2(along_[1], along_[0]))), at(p, (*-lie.reshape(-1, 3)[:, :2].mean(0), 0)):
            plump(p, *case)
    dyes = [hue(c, "cloth_plain") for c in ("#c9a86a", "#a9706a", "#7f98a4", "#8a9a78", "#cdbfa2", "#b58a94", "#6f7f94", "#c98a5a", "#a9a48c", "#94748a")]
    pale = srgb("#cbc6b8", "cloth_plain")
    rng = np.random.default_rng(38)
    pick = rng.integers(0, len(dyes), (40, 40, 2))

    def patch_(i: int, j: int) -> Tint:
        """Nine patches to a block, plain blocks between them, a band all round."""
        if i in (0, 1) or j in (0, 1) or i >= 40 or j >= 36:
            return dyes[1]
        bi, bj, u, v = (i - 2) // 6, (j - 2) // 6, ((i - 2) % 6) // 2, ((j - 2) % 6) // 2
        if (bi + bj) % 2:
            return pale
        return dyes[int(pick[bi, bj, 0])] if (u + v) % 2 == 0 else dim(dyes[int(pick[bi, bj, 1])], 1.1) if u != 1 else pale

    span, low = 1.92, y0 - 0.22

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Let go flat over them; her corner, the upper right, already thrown back over itself."""
        x, y = BED[0] - 0.06 + (u - 0.5) * span, low + v * 1.72
        z = np.full(len(u), HIGH + 0.06)
        fold = (x - (BED[0] + 0.18)) * 0.62 + (y - (low + 1.26)) * 0.9
        k = fold > 0
        nx, ny = 0.62 / math.hypot(0.62, 0.9), 0.9 / math.hypot(0.62, 0.9)
        d = np.where(k, fold / math.hypot(0.62, 0.9), 0)
        return np.c_[x - 2 * d * nx, y - 2 * d * ny, z + np.where(k, 0.045 + 0.02 * np.clip(d / 0.05, 0, 1), 0)]

    nu, nv = 42, 38
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = start(u.ravel(), v.ravel()).reshape(nv + 1, nu + 1, 3)
    rest = np.stack([u * span, v * 1.72], -1)
    x = fall(q, rest, np.zeros(u.shape, bool), onto=shapes(p, range(first, len(p.faces))), floor=0.0, thick=0.0115, seconds=1.8, stiff=0.32, seed=4)
    for _ in range(2):  # wadding does not crease as a sheet does
        x[1:-1, 1:-1] = (x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:] + 2 * x[1:-1, 1:-1]) / 6
    def finer(q: np.ndarray) -> np.ndarray:
        """Half as fine again along its first axis, on an easy curve: what fell in folds is round."""
        at_ = np.arange(round((len(q) - 1) * 1.5) + 1) / 1.5
        i = np.minimum(at_.astype(int), len(q) - 2)
        t = (at_ - i)[:, None, None]
        o = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
        p0, p1, p2, p3 = (o[i + k] for k in range(4))
        return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))

    x, rest = (finer(finer(q).swapaxes(0, 1)).swapaxes(0, 1) for q in (x, rest))
    nu, nv = x.shape[1] - 1, x.shape[0] - 1
    y, fine = x, rest
    out = np.cross(np.gradient(y, axis=1), np.gradient(y, axis=0))
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
    j, i = np.indices(y.shape[:2])
    y = y + out * np.where((i % 3 == 0) | (j % 3 == 0), -0.0006, 0.0024)[..., None] + out * np.interp(out[..., 2:], (-0.5, 0.5), (-0.007, 0.005))  # quilted along its patches; what smoothing took is given back upward, or what lies under it looks through
    first, nx, ny = len(p.faces), nu + 1, nv + 1
    cells_ = [(b * nx + a, b * nx + a + 1, (b + 1) * nx + a + 1, (b + 1) * nx + a) for b in range(ny - 1) for a in range(nx - 1)]
    p.add(y.reshape(-1, 3), cells_, "cloth_plain", PLAIN, fine.reshape(-1, 2), True)
    for k in range(len(cells_)):
        b, a = divmod(k, nx - 1)
        p.tints[first + k] = np.tile(np.array(patch_(a * 2 // 3, b * 2 // 3)), (4, 1))
    under = [q_[::-1] for q_ in cells_ if out.reshape(-1, 3)[list(q_)].mean(0)[2] < 0.55]  # its lining, where it is turned up or hangs
    p.add((y - out * 0.010).reshape(-1, 3), under, "cloth_plain", srgb("#bdb49c", "cloth_plain"), fine.reshape(-1, 2), True)
    rim = np.vstack([y[0], y[1:, -1], y[-1, -2::-1], y[-2:0:-1, 0]]) - np.vstack([out[0], out[1:, -1], out[-1, -2::-1], out[-2:0:-1, 0]]) * 0.005
    p.tube(np.vstack([rim, rim[:1]]), 0.0058, "cloth_plain", 5, dyes[1], caps=False)


def her_side(a: Asset) -> None:
    """A wooden crate stood on end, on the window's side: a lamp for students, bent toward the closet, so that what light there is falls on the dress; water, crackers for the mornings, a book on its face on the carpet beside it."""
    p = a.near
    with at(p, (-6.555, 7.395, 0), -2):
        wood = (0.60, 0.72, 0.85, 0.15)
        w, d, h = 0.16, 0.17, 0.40
        for s in (-1, 1):
            soft(p, (s * w - 0.007, -d, 0), (s * w + 0.007, d, h), 0.0015, "oak", wood)
        for z in (0.0, h - 0.014):
            soft(p, (-w - 0.007, -d, z), (w + 0.007, d, z + 0.014), 0.0015, "oak", wood)
        for i in range(4):
            z = 0.02 + 0.093 * i
            soft(p, (-w - 0.007, d - 0.008, z), (w + 0.007, d, z + 0.078), 0.0015, "oak", dim(wood, 0.92))
        a.solid_box(-w, -d, w, d, 0.46)
        with at(p, (-0.055, 0.06, h)):
            grey = srgb("#8f9a94", "enamel")
            p.lathe(rounded([(0.058, 0.0), (0.060, 0.006), (0.050, 0.018), (0.018, 0.026), (0.010, 0.032)], 2), "enamel", 24, tint=grey)
            neck = bend([(0, 0, 0.030), (-0.004, 0.004, 0.11), (0.000, 0.000, 0.20), (-0.016, -0.022, 0.275), (-0.052, -0.070, 0.292), (-0.076, -0.100, 0.272)], 3)
            p.tube(neck, 0.0058, "chrome", 12, NICKEL)
            down = neck[-1] - neck[-2]
            down /= np.linalg.norm(down)
            tip = math.degrees(math.acos(float(np.clip(-down[2], -1, 1))))
            with at(p, neck[-1], math.degrees(math.atan2(down[1], down[0])) + 90, pitch=180 + tip * 1.0):
                p.lathe(rounded([(0.010, -0.018), (0.020, -0.014), (0.026, 0.010), (0.046, 0.040), (0.066, 0.078), (0.068, 0.084)], 2), "enamel", 24, tint=grey)
                q = rounded([(0.022, 0.012), (0.042, 0.041), (0.062, 0.078), (0.0665, 0.084)], 2)
                n = 24
                t = np.arange(n + 1) / n * 2 * math.pi
                v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, z)] for r, z in q])
                glow_ = np.repeat(np.linspace(1.0, 0.35, len(q)), n + 1)
                p.add(v, [((j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1, j * (n + 1) + i) for j in range(len(q) - 1) for i in range(n)], "lit", np.c_[np.ones(len(v)), 0.58 + 0.08 * glow_, 0.24 + 0.1 * glow_, 0.22 * glow_], smooth=True)
                w_ = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, z)] for r, z in ((0.012, 0.014), (0.0225, 0.036), (0.0245, 0.052), (0.016, 0.066), (0.0004, 0.070))])
                p.add(w_, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)], "lit", (1.0, 0.80, 0.52, 0.6), smooth=True)
                a.lamp("table", (0, 0, 0.096), 0.19, size=0.03, room="bedroom")
        with at(p, (0.095, 0.075, h)):
            glass_of(p, 0.032, 0.115, 0.0, PLAIN)
            k = 0.030
            p.clear([(k, 0.072), (0.0005, 0.0715)], 24)
            p.lathe([(k * 1.003, 0.0714), (k * 0.985, 0.0726), (k * 0.95, 0.0718)], "glaze", 24, tint=srgb("#a9bcc4", "glaze"))
        with at(p, (0.055, -0.095, h + 0.0005), 24):
            crackers(p)
    lead(p, "N", -6.58, Y1, [(-6.575, Y1 - 0.030, 0.15), (-6.50, Y1 - 0.022, 0.10), (-6.372, Y1 - 0.030, 0.12), (-6.376, 7.565, 0.38), (-6.405, 7.545, 0.4035), (-6.52, 7.51, 0.4035), (-6.565, 7.475, 0.412)], hue="#3a3a3c")


def clock(p: Mesh) -> None:
    """Two bells and a hammer: a present from his mother, who knows him. Ten to twelve; set for six."""
    body, r = srgb("#c9992c", "enamel"), 0.042
    with at(p, (0, 0, 0.055), pitch=90):
        p.lathe([(r * 0.8, -0.022), (r * 0.96, -0.020), (r, -0.012), (r, 0.016), (r * 0.97, 0.021), (r * 0.90, 0.0225), (r * 0.88, 0.018)], "enamel", 36, tint=body)
        p.lathe([(r * 0.88, 0.018), (0.0005, 0.018)], "paper", 36, tint=PAGE)
        p.lathe([(r * 0.8, -0.022), (0.0005, -0.0215)][::-1], "enamel", 36, tint=dim(body, 0.9))
    face = Pen(upright(-0.0186))
    for i in range(12):
        g = i * math.pi / 6
        a, b = (0.029, 0.034) if i % 3 else (0.026, 0.034)
        face.line([(a * math.sin(g), 0.055 + a * math.cos(g)), (b * math.sin(g), 0.055 + b * math.cos(g))], 0.0012 if i % 3 else 0.0022)
    hand = Pen(upright(-0.0190))
    for turn, long, wide in (((11 + 50 / 60) / 12, 0.019, 0.0028), (50 / 60, 0.029, 0.0020)):
        g = turn * 2 * math.pi
        hand.line([(-0.005 * math.sin(g), 0.055 - 0.005 * math.cos(g)), (long * math.sin(g), 0.055 + long * math.cos(g))], wide)
    layered(p, face, srgb("#26241f", "paper"))
    layered(p, hand, srgb("#1b1a18", "paper"))
    for s in (-1, 1):
        p.tube([(s * 0.018, 0, 0.020), (s * 0.030, 0, 0.002)], [0.0036, 0.0046], "chrome", 10)
        with at(p, (s * 0.022, 0, 0.0945), roll=26 * s):
            p.lathe(rounded([(0.0175, 0.0), (0.0172, 0.006), (0.0125, 0.0135), (0.0005, 0.0165)], 2), "chrome", 24)
            p.tube([(0, 0, -0.008), (0, 0, 0.001)], 0.002, "chrome", 8)
            p.lathe([(0.0026, 0.0160), (0.0026, 0.0190), (0.0005, 0.0198)], "chrome", 10)
    p.tube([(0, 0, 0.094), (0, 0, 0.110)], 0.0014, "chrome", 8)
    ball(p, (0, 0, 0.111), 0.0044, "chrome", PLAIN, 12, 7)
    p.tube(bend([(-0.022, 0, 0.112), (-0.013, 0, 0.127), (0.013, 0, 0.127), (0.022, 0, 0.112)], 4), 0.0018, "chrome", 8)


def crackers(p: Mesh) -> None:
    """For the mornings. A sleeve of waxed paper torn open, four left in it, one out, crumbs."""
    t = srgb("#c9a468", "paper")
    for i in range(5):
        x, y, z, yaw = (0.012 * i, 0.0, 0.0205, 0) if i < 4 else (-0.075, -0.012, 0.0, 18)
        with at(p, (x, y, z if i < 4 else 0.0022), yaw, roll=82 if i < 4 else 0):
            q = oblong(-0.022, -0.022, 0.022, 0.022, 0.003, 2)
            loops(p, [raise_(q, -0.0022), raise_(q * 1.02, 0.0), raise_(q, 0.0022)], "paper", t, cap=True, first=True)
            for u in (-0.012, 0.0, 0.012):
                for v in (-0.012, 0.0, 0.012):
                    disc(p, (u, v, 0.0024), 0.0011, "paper", dim(t, 0.6), 7)
    wax = srgb("#d8d6cc", "glaze")
    p.grid(lambda u, v: np.c_[-0.020 + 0.11 * u - 0.012 * np.sin(v * 9) * (u < 0.1), 0.027 * np.cos(v * math.pi * 1.25 + 2.75) * 1.05, 0.0225 + 0.0245 * np.sin(v * math.pi * 1.25 + 2.75) - 0.0], 6, 14, "glaze", wax)
    for x, y, r in ((-0.045, 0.012, 0.0014), (-0.052, -0.026, 0.0011), (-0.030, -0.030, 0.0016), (-0.085, 0.021, 0.0012)):
        ball(p, (x, y, r * 0.7), r, "paper", t, 6, 4)


def shut(p: Mesh, w: float, h: float, deep: float, dye: Tint, bound: bool) -> None:
    """What `things.volume` leaves out, since a book on a shelf never shows it: the foot, and the side it opens at, paper between two boards."""
    b, d = (0.0026, 0.004) if bound else (0.0008, 0.0006)
    leafy: Tint = (0.9, 0.85, 0.7, 0)
    p.poly([(b, deep - d, d), (w - b, deep - d, d), (w - b, 0.006, d), (b, 0.006, d)], "paper", dim(leafy, 0.95))
    p.poly([(w - b, deep - d, 0), (b, deep - d, 0), (b, deep - d, h), (w - b, deep - d, h)], "paper", leafy)
    for lo, hi in ((0, b), (w - b, w)):
        p.poly([(lo, deep, 0), (hi, deep, 0), (hi, 0.004, 0), (lo, 0.004, 0)], "paper", dye)
        p.poly([(hi, deep, 0), (lo, deep, 0), (lo, deep, h), (hi, deep, h)], "paper", dye)
        x, s = (b, 1) if lo == 0 else (w - b, -1)  # the board's inner side, over the paper
        p.poly([(x, 0.006, 0), (x, deep, 0), (x, deep, d), (x, 0.006, d)][::s], "paper", dim(dye, 0.8))


def his_side(p: Mesh) -> None:
    """Between the bed and the closet: five books for a table, and on them the alarm clock; he is up first. Hers lies open on its face where her arm let it down."""
    from things import volume
    x, y = -8.335, 7.37
    z = 0.0
    for i, (name, w, h, deep) in enumerate(((3, 0.036, 0.25, 0.18), (8, 0.030, 0.235, 0.165), (13, 0.034, 0.23, 0.16), (18, 0.022, 0.18, 0.115), (22, 0.024, 0.178, 0.112))):
        with at(p, (x + 0.006 * math.sin(i * 2.7), y - 0.115 * (h / 0.23), z), 88 + 7 * math.sin(i * 1.9)), at(p, (h * 0.0, 0.0, w), 0, 0, 90), at(p, (0, 0, -h / 2)):  # lying, their backs to the room
            dye = spine_dye(SPINES[name])
            volume(p, w, h, deep, dye, SPINES[name], "paper", i < 3)
            shut(p, w, h, deep, dye, i < 3)
        z += w + 0.0006
    with at(p, (x - 0.054, y - 0.086, z), 14):
        clock(p)
    with at(p, (-6.40, 6.93, 0.001), 24):  # open, on its face
        n = 10
        for s in (-1, 1):
            u = np.linspace(0, 1, n + 1)
            hgt = 0.020 * np.exp(-u * 3.2) + 0.0045 * (1 - u) + 0.0025
            v = np.vstack([np.c_[s * 0.112 * u, np.full(n + 1, e), hgt + 0.0022] for e in (-0.088, 0.088)])
            f = [(i, i + 1, n + 2 + i, n + 1 + i)[:: s] for i in range(n)]
            p.add(v, f, "paper", srgb("#a9584a", "paper"), smooth=True)
            for e, turn in ((-0.0865, s), (0.0865, -s)):
                q = [*((s * 0.110 * k, e, g + 0.0018) for k, g in zip(u, hgt, strict=True)), (s * 0.110, e, 0.0004), (0.0, e, 0.0004)]
                p.poly(q[::-turn], "paper", PAGE)
            p.poly([(s * 0.1105, -0.0865, 0.0004), (s * 0.1105, 0.0865, 0.0004), (s * 0.1105, 0.0865, 0.0040), (s * 0.1105, -0.0865, 0.0040)][:: s], "paper", PAGE)
        with at(p, (0.058, 0, 0.0085), 0, pitch=-90, roll=0), at(p, roll=0):
            hang(p, "wares", "cover_garden", 0.100, 0.160, -0.0035)


def sheet_curtain(p: Mesh) -> None:
    """A bed sheet, its stripes going the wrong way, over a string between two nails, with eight clothes pegs."""
    h = HOLES["w_bed"]
    m, z = (h.a + h.b) / 2, 2.24
    with on(p, "N", m, Y1):
        w = 0.72
        sag = lambda x: z - 0.028 * (1 - (x / w) ** 2)
        xs = np.linspace(-w, w, 15)
        p.tube([(x, -0.035, float(sag(x))) for x in xs], 0.0014, "cloth_plain", 6, srgb("#cfc8b4", "cloth_plain"), caps=False)
        for s in (-1, 1):
            p.tube([(s * w, 0.0, z), (s * w, -0.038, z + 0.004)], 0.0016, "metal", 7, IRON)
        plain, line = hue("#d9d9d2", "curtain"), hue("#a9bccb", "curtain")
        x = curtain(Mesh(), -0.665, 0.640, 0.70, z - 0.018, "curtain", PLAIN, full=1.16, folds=7, deep=0.022, seed=9, cell=0.026, lean=0.02)
        rest = np.stack(np.meshgrid(np.linspace(0, 1.5, x.shape[1]), np.linspace(0, 1.52, x.shape[0])), -1)
        with at(p, (0, -0.035, 0)):
            patched(p, x, rest, "curtain", lambda i, j: line if j % 4 == 1 else plain, 0.002)
        for i in range(8):
            c = -0.65 + 1.275 * i / 7
            with at(p, (c, -0.037, float(sag(c)) - 0.006), roll=5 * math.sin(i * 2.1)):
                wood = (0.66, 0.80, 0.90, 0)
                for s in (-1, 1):
                    q = [(-0.0045, s * 0.0015, -0.030), (0.0045, s * 0.0015, -0.030), (0.0045, s * 0.0055, -0.008), (0.0045, s * 0.0085, 0.040), (-0.0045, s * 0.0085, 0.040), (-0.0045, s * 0.0055, -0.008)]
                    o = [(u, v + s * 0.0045, g) for u, v, g in q]
                    p.poly(o if s < 0 else o[::-1], "oak", wood)
                    p.poly(q[::-1] if s < 0 else q, "oak", dim(wood, 0.8))
                    for k in range(6):
                        a_, b_ = k, (k + 1) % 6
                        p.poly([q[a_], q[b_], o[b_], o[a_]] if s > 0 else [o[a_], o[b_], q[b_], q[a_]], "oak", dim(wood, 0.92))
                p.tube([(-0.006, -0.011, 0.006), (0.006, -0.011, 0.006)], 0.0024, "metal", 8, NICKEL)


def on_hanger(p: Mesh, wide: float, long: float, tint: Tint, seed: int, mat: str, flare: float = 0.0, arm: float = 0.56) -> None:
    """A shirt or a frock on a hanger, seen from its side as often as from in front: hook at the origin, shoulders across x. The cloth slopes from its neck, hangs in soft folds that deepen downward, its sleeves flat beside it."""
    p.tube(bend([(0.0, 0, -0.075), (0, 0, -0.035), (0.016, 0, -0.016), (0.0, 0, 0.002), (-0.017, 0, -0.012)], 2), 0.0019, "metal", 5, IRON, caps=False)
    rng = np.random.default_rng(seed)
    n, half = 34, wide / 2
    t = np.arange(n) / n * 2 * math.pi
    c, s = np.cos(t), np.sin(t)
    ph = rng.uniform(0, 6.28, 4)
    rows, ink = [], []
    for f in (1.0, 0.985, 0.965, 0.93, 0.88, 0.70, 0.35, 0.0):  # from the neck down
        k = 1 - f
        w = half * float(np.interp(k, (0, 0.015, 0.035, 0.07, 0.12, 0.3, 1.0), (0.24, 0.46, 0.74, 0.97, 1.0, 0.94, 0.98 + flare)))
        d = float(np.interp(k, (0, 0.035, 0.12, 0.4, 1.0), (0.030, 0.044, 0.056, 0.060, 0.050)))
        drop = float(np.interp(k, (0, 0.015, 0.035, 0.07, 0.12), (0.0, 0.010, 0.024, 0.040, 0.050)))
        deep = 0.34 * k ** 0.8
        wave = np.sin(4 * t + ph[0] + 1.2 * np.sin(t + ph[1])) + 0.45 * np.sin(9 * t + ph[2] + 2 * k)
        x = w * np.sign(c) * np.abs(c) ** 0.86 * (1 + 0.03 * deep * wave)
        rows.append(np.c_[x, d * s * (1 + deep * wave), np.full(n, -0.085 - (drop if k < 0.12 else 0.05 + (k - 0.12) * long / 0.88)) - 0.020 * (np.abs(c) ** 2) * (k < 0.1)])
        ink.append(np.c_[np.outer(np.clip(1.0 + 0.20 * deep * 2.4 * wave * (np.abs(s) > 0.2), 0.7, 1.25), tint[:3]), np.zeros(n)])
    m = len(rows)
    p.add(np.vstack(rows[::-1]), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)], mat, np.clip(np.vstack(ink[::-1]), 0, 1), smooth=True)
    p.poly([tuple(q) for q in rows[-1][::-1]], mat, dim(tint, 0.2))
    p.poly([tuple(q) for q in rows[0]], mat, dim(tint, 0.35))
    p.tube(np.vstack([rows[0][::2], rows[0][:1]]) + (0, 0, 0.007), 0.0085, mat, 5, dim(tint, 1.08), caps=False)
    for g in (-1, 1):
        way = bend([(g * half * 0.92, 0.0, -0.140), (g * (half + 0.012), 0.004, -0.20), (g * (half + 0.018), 0.010, -0.36), (g * (half + 0.004), -0.006, -0.12 - arm)], 2)
        a = np.arange(10) / 10 * 2 * math.pi
        rings = [q + np.c_[0.024 * r * np.cos(a) * (1 + 0.08 * np.sin(3 * a + i)), 0.050 * r * np.sin(a) * (1 + 0.05 * np.sin(5 * a + i * 0.7)), 0 * a] for i, (q, r) in enumerate(zip(way, np.interp(np.linspace(0, 1, len(way)), (0, 0.12, 0.5, 1), (0.75, 1.05, 1.0, 0.82)), strict=True))]
        loops(p, rings[::-1], mat, dim(tint, 0.95), first=True)


def clothes(p: Mesh) -> None:
    """In the closet: at one end his, at the other hers, more pole between them than clothes; and in the middle, alone and in clear plastic, the dress. Its shoes under it, soles clean but for one dance."""
    x, z = -8.93, 1.70 + 0.0165
    for y, dye, long, wide, mat, seed in ((5.13, "#39424e", 0.80, 0.46, "cloth_plain", 1), (5.2, "#6a5a48", 0.78, 0.45, "cloth_plain", 2), (5.345, "#a34a3a", 0.75, 0.45, "plaid", 4), (5.42, "#c9c6ba", 0.74, 0.44, "cloth_plain", 5),
                                                (6.62, "#7f98a4", 0.92, 0.38, "cloth_plain", 6), (6.69, "#a9706a", 1.02, 0.37, "cloth_plain", 7), (6.75, "#c9b48a", 0.66, 0.38, "cloth_plain", 8), (6.83, "#5a6a58", 0.98, 0.38, "wool", 9), (6.98, "#8a5a78", 0.90, 0.38, "cloth_plain", 11), (7.05, "#4c5a74", 1.05, 0.38, "cloth_plain", 12)):
        with at(p, (x, y, z), 4 * math.sin(seed * 2.3)):
            on_hanger(p, wide, long, hue(dye, mat) if mat != "plaid" else PLAIN, seed, mat, 0.0 if y < 6 else 0.16)
    with at(p, (x + 0.02, 5.92, z), 78):  # turned a little to the room, as somebody left who looked at it
        dress(p)
    for s, left in ((-1, True), (1, False)):
        with at(p, (-8.86 , 5.80 + 0.105 * s, 0.001), 86 + 4 * s):
            pump(p, srgb("#dedace", "plastic"), left)


def dress(p: Mesh) -> None:
    """White, June, tea length, on a padded hanger; puffed at the shoulder, drawn in at the waist, and from there all it has. Over it a bag from the cleaner's, tied in a knot below."""
    white = srgb("#dcd9d0", "curtain")
    p.tube(bend([(0.0, 0, -0.10), (0, 0, -0.045), (0.016, 0, -0.016), (0.0, 0, 0.002), (-0.018, 0, -0.012)], 4), 0.0021, "chrome", 9, NICKEL)
    n = 60
    t = np.arange(n) / n * 2 * math.pi
    # height, half width, half depth, how deep its folds
    marks = np.array([(-0.135, 0.150, 0.040, 0.0), (-0.165, 0.168, 0.058, 0.0), (-0.24, 0.158, 0.075, 0.004), (-0.33, 0.150, 0.082, 0.004), (-0.42, 0.128, 0.068, 0.006), (-0.475, 0.116, 0.058, 0.008), (-0.50, 0.122, 0.064, 0.03), (-0.58, 0.170, 0.095, 0.06), (-0.75, 0.222, 0.130, 0.10), (-0.95, 0.258, 0.152, 0.13), (-1.15, 0.280, 0.166, 0.15), (-1.30, 0.292, 0.174, 0.16)])
    fine = np.linspace(0, len(marks) - 1, 25)
    rows = np.stack([np.interp(fine, range(len(marks)), marks[:, c]) for c in range(4)], -1)
    rows[1:-1, 1:3] = (rows[:-2, 1:3] + 2 * rows[1:-1, 1:3] + rows[2:, 1:3]) / 4
    rings, tones = [], []
    for z, w, d, k in rows:
        wave = np.sin(13 * t + 1.7 * np.sin(2 * t) + 0.6 * z * 3) + 0.4 * np.sin(29 * t + z * 5)
        f = 1 + k * wave
        rings.append(np.c_[w * f * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.9, d * f * np.sin(t), np.full(n, z) + 0.004 * wave * (z < -1.28)])
        tones.append(np.c_[np.outer(np.clip(1 + 0.16 * np.clip(wave, -1, 1) * min(1, k * 9), 0, 2), white[:3]), np.zeros(n)])
    v = np.vstack(rings[::-1])
    m = len(rings)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)], "curtain", np.clip(np.vstack(tones[::-1]), 0, 1), smooth=True)
    p.poly([tuple(q) for q in rings[-1][::-1] * (0.99, 0.99, 1)], "curtain", dim(white, 0.35))
    p.poly([tuple(q) for q in rings[0]], "curtain", dim(white, 0.9))
    for s in (-1, 1):  # its sleeves, short and full
        c = np.array([s * 0.172, 0, -0.185])
        a = np.linspace(0, 2 * math.pi, 25)
        rr = [(0.030, 0.045, 0.0), (0.058, 0.060, -0.018), (0.070, 0.068, -0.055), (0.062, 0.062, -0.092), (0.046, 0.046, -0.112), (0.043, 0.043, -0.124)]
        q = np.vstack([np.c_[c[0] + s * 0.020 * (i > 0) + u * np.cos(a) * (1 + 0.06 * np.sin(9 * a)), e * np.sin(a) * (1 + 0.06 * np.sin(9 * a)), np.full(25, c[2] + 0.05 + h)] for i, (u, e, h) in enumerate(rr)])
        p.add(q, [((j + 1) * 25 + i, (j + 1) * 25 + i + 1, j * 25 + i + 1, j * 25 + i) for j in range(5) for i in range(24)], "curtain", white, smooth=True)
    band = np.array([(0.1215 * math.cos(g), 0.063 * math.sin(g), -0.482) for g in np.linspace(0, 2 * math.pi, 41)])
    p.tube(band, 0.0085, "cloth_plain", 8, dim(srgb("#dcd9d0", "cloth_plain"), 0.95), caps=False)
    for k in range(9):  # buttons down its back, which is to the room
        ball(p, (0.0, -0.0835 + 0.0022 * abs(k - 4), -0.21 - 0.028 * k), 0.0052, "glaze", srgb("#dedace", "glaze"), 8, 5)

    def bag(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        g = u * 2 * math.pi
        z = -0.075 - 1.42 * v
        w = np.interp(v, (0, 0.03, 0.09, 0.3, 0.8, 0.93, 1), (0.020, 0.10, 0.215, 0.245, 0.315, 0.25, 0.03))
        d = np.interp(v, (0, 0.03, 0.09, 0.3, 0.8, 0.93, 1), (0.018, 0.045, 0.075, 0.125, 0.195, 0.17, 0.03))
        f = 1 + 0.022 * np.sin(g * 7 + v * 9) + 0.012 * np.sin(g * 17 - v * 21)
        return np.c_[w * f * np.cos(-g), d * f * np.sin(-g), z]

    film(p, bag, 26, 14)
    p.tube([(0, 0, -1.49), (0.004, 0.0, -1.515), (0.020, 0.004, -1.545)], [0.024, 0.008, 0.016], "glaze", 9, srgb("#c9d2d6", "glaze"))


def box_of_clothes(a: Asset) -> None:
    """STUFF 3: a jumper has one arm out, as if it had tried."""
    p = a.near
    with at(p, (-4.66, 6.62, 0), -96):
        carton(p, 0.52, 0.42, 0.36, CARD, 0.10, flaps=(130, 118, 100, 122))
        with at(p, (0, -0.2108, 0)):
            his(p, "STUFF 3", -0.21, 0.205, 0.062, -0.0004, 11)
            hers(p, "SWEATERS. (HIS. ALL OF THEM)", -0.21, 0.160, 0.0165, -0.0004, 12)
        a.solid_box(-0.26, -0.21, 0.26, 0.21, 0.5)
        for i, (x, y, dye, w, d) in enumerate(((-0.11, 0.05, "#5a6a58", 0.26, 0.28), (0.12, 0.06, "#8a4a38", 0.24, 0.27), (0.0, -0.07, "#b8a888", 0.36, 0.20))):
            with at(p, (x, y, 0.262 + 0.03 * i), 9 * (-1) ** i):
                puff(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, 0.062), 0.026, "wool", hue(dye, "wool"), 0.012, 4, wob=0.007, seed=i + 2)
        arm = bend([(-0.03, -0.09, 0.375), (0.02, -0.16, 0.392), (0.045, -0.212, 0.376), (0.060, -0.236, 0.30), (0.066, -0.240, 0.20), (0.075, -0.243, 0.135)], 4)
        r = np.interp(np.linspace(0, 1, len(arm)), (0, 0.3, 0.88, 0.9, 1), (0.046, 0.040, 0.034, 0.029, 0.030))
        k = 18
        t = np.arange(k) / k * 2 * math.pi
        d = np.gradient(arm, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rings = []
        for i, c in enumerate(arm):
            side = np.array([1.0, 0, 0]) - d[i] * d[i][0]
            side /= np.linalg.norm(side)
            up = np.cross(side, d[i])
            f = 1 + 0.07 * np.sin(3 * t + i * 0.9) + 0.05 * math.sin(i * 1.7)
            rings.append(c + np.outer(r[i] * f * np.cos(t), side) + np.outer(r[i] * 0.42 * f * np.sin(t), up))
        loops(p, [r_[::-1] for r_ in rings], "wool", hue("#b8a888", "wool"), cap=True)


def for_somebody(a: Asset) -> None:
    """Bought first of all things, and switched on already: the half of the pair that listens for them stands on her crate, turned to the door, and there is nobody yet to be heard. Once somebody has been in the nursery its lamps stand up.
    On her side a player, its phones wider apart than any head: they go over a sweater, for whoever is in there to have some of the slow ones."""
    from nineties import baby_monitor, tape_player
    from nineties import lead as cord
    p = a.near
    with at(p, (-6.652, 7.292, 0.4008)):
        burning = baby_monitor(p, listens=False)
        a.piece("hears", *burning, "comes", when="cot")
        cord(p, [(0, 0.017, 0.022), (-0.012, 0.035, 0.005), (-0.045, 0.045, 0.0025), (-0.068, 0.050, 0.001), (-0.0745, 0.055, -0.04), (-0.077, 0.075, -0.25), (-0.080, 0.12, -0.394), (-0.075, 0.25, -0.396), (-0.02, 0.30, -0.396)], 0.0020, "#1a1a1c")
    with at(p, (-6.17, 7.17, 0.002), -28):
        tape_player(p, phones=((0.05, 0.10, 0.002), (0.10, 0.09, 0.002), (0.13, 0.03, 0.002), (0.10, -0.05, 0.002), (0.15, -0.11, 0.002)))


def bedroom(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    bed(p)
    a.solid_box(BED[0] - WIDE / 2, BED[1] - LONG / 2, BED[0] + WIDE / 2, Y1, 0.46)
    her_side(a)
    his_side(p)
    for_somebody(a)
    a.sound("clock", (-8.39, 7.28, 0.20))  # small, loud and cheap: one hears it first when one stands still
    sheet_curtain(p)
    clothes(p)
    box_of_clothes(a)
    woven(p, first)


__all__ = ["HARD", "X0", "Sequence", "bath", "bedroom", "blob", "cable", "empty", "level", "quad"]
