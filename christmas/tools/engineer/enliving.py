"""What the railway has left of the front room: a corner by the fire, where two seats out of a coach of the branch stand face to face as they stood in the train, so that two people who have an hour and a quarter a day between them can sit with their knees
nearly touching; the tree by the window, of aluminium, up every year since the boy was born; six clocks in a row; what hangs on the walls. Axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from boots import boot
from endeeds import piece
from enfit import shade_lamp
from enline import BRASS, GREEN, IRON, WOOD, course
from nineties import disposable_camera
from enpost import long_wall
from enplan import HOLES, X1, Y0
from forms import bend, loops, oblong, raise_
from gcloth import panel, pole
from gliving import embers
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import framed
from small import WEAVE, cable, flatly, folded, ink, plugged, write
from things import (
    at,
    ball,
    dim,
    disc,
    glow,
    grained,
    level,
    mug,
    puff,
    quad,
    shade,
    stocking,
)
from trees import tree
from walls import on

PLUSH = srgb("#4a5e3c", "cloth_plain")
"""What the coach was covered in; it was a better green once."""
STEAM: list[list[float]] = []
BLACK = srgb("#17171a", "plastic")
HOUR, MINUTE = 11, 58
"""What five clocks say, and the tape."""


def woven(p: Mesh, first: int) -> None:
    grained(p, first)
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


# --- By the fire
def rounded(p: Mesh, start: int, half: float, top: float, r: float) -> None:
    """Takes the two upper corners off whatever was drawn since `start`: a square corner of r by r becomes a quarter round, nothing else moves. In the frame it stands in."""
    m = p.frames[-1]
    back = np.linalg.inv(m)
    for i in range(start, len(p.verts)):
        q = np.asarray(p.verts[i], float) @ back[:3, :3].T + back[:3, 3]
        u, v = np.clip((np.abs(q[:, 0]) - half + r) / r, 0, 1), np.clip((q[:, 2] - top + r) / r, 0, 1)
        q[:, 0] += np.sign(q[:, 0]) * r * u * (np.sqrt(1 - v * v / 2) - 1)
        q[:, 2] += r * v * (np.sqrt(1 - u * u / 2) - 1)
        p.verts[i] = (q @ m[:3, :3].T + m[:3, 3]).astype(np.asarray(p.verts[i]).dtype)


def coach_seat(p: Mesh, wide: float = 1.02, worn: float = 1.0) -> dict[str, range]:
    """A seat for two from a day coach of 1912: ends of cast iron with a leaf in them, arm rests of mahogany, plush over springs, a back that walks over to the other side when the train turns round. One sits facing -y."""
    got: dict[str, range] = {}
    iron, wood = srgb("#2f3a30", "paint"), srgb("#5a2f1c", "oak")
    h = wide / 2
    for s in (-1, 1):  # the ends: a foot, a waist, a shoulder that carries the arm, all of one casting with a rolled rim
        o = [(-0.27, 0.0), (-0.20, 0.0), (-0.17, 0.05), (-0.05, 0.10), (0.05, 0.10), (0.17, 0.05), (0.20, 0.0), (0.27, 0.0), (0.262, 0.05), (0.215, 0.11), (0.185, 0.21), (0.215, 0.33), (0.245, 0.42), (0.245, 0.56), (0.21, 0.60), (-0.21, 0.60), (-0.245, 0.56), (-0.245, 0.42), (-0.215, 0.33), (-0.185, 0.21), (-0.215, 0.11), (-0.262, 0.05)]
        q = np.array(o)
        x = s * h
        for d, turn in ((x + s * 0.011, 1), (x - s * 0.011, -1)):
            f = np.c_[np.full(len(q), d), q]
            p.add(f, [range(len(q))[:: turn * s]], "paint", iron)
        ring = np.vstack([np.c_[np.full(len(q), x - 0.011), q], np.c_[np.full(len(q), x + 0.011), q]])
        n = len(q)
        p.add(ring, [(i, (i + 1) % n, n + (i + 1) % n, n + i)[::-1] for i in range(n)], "paint", iron, smooth=True)
        p.tube([(x + s * 0.011, *k) for k in (*o, o[0])], 0.0055, "paint", 6, dim(iron, 1.2), caps=False)
        for k in range(6):  # the leaf
            t = math.radians(90 + (k - 2.5) * 34)
            v = [(x + s * 0.012, 0.0 + r * math.cos(t + e), 0.30 + r * math.sin(t + e)) for r, e in ((0.02, 0), (0.07, -0.2), (0.125, 0), (0.07, 0.2))]
            p.poly(v if s > 0 else v[::-1], "paint", dim(iron, 1.55))
        ball(p, (x + s * 0.012, 0, 0.30), 0.016, "paint", dim(iron, 1.4), 10, 4, 1.0)
        arm = lambda g, z, x=x: raise_(oblong(x - 0.029 + g, -0.235 + g, x + 0.029 - g, 0.235 - g, 0.026 - g * 0.5, 4), z)
        loops(p, [arm(0.004, 0.598), arm(0.0, 0.605), arm(0.0, 0.619), arm(0.006, 0.628), arm(0.016, 0.631)], "oak", [wood, wood, wood, dim(wood, 1.15), dim(wood, 1.5)], cap=True, first=True)
        p.tube([(x - s * 0.018, 0.0, 0.40), (x - s * 0.020, 0.14, 0.52), (x - s * 0.020, 0.235, 0.66)], 0.0085, "metal", 8, IRON, caps=False)  # the bar the back walks over on
    first = len(p.faces)
    puff(p, (-h + 0.014, -0.285, 0.335), (h - 0.014, 0.245, 0.468), 0.045, "cloth_plain", PLUSH, 0.016, 4, "b", 0.35, 0.004, 3, ("ft", "fb"), dim(PLUSH, 0.55))
    got["seat"] = range(first, len(p.faces))
    v = np.vstack(p.verts)
    m = np.linalg.inv(p.frames[-1])
    for i in got["seat"]:  # hollowed and rubbed pale where two have sat
        q = v[list(p.faces[i])] @ m[:3, :3].T + m[:3, 3]
        if q[:, 2].min() > 0.44:
            k = sum(np.exp(-(((q[:, 0] - c) / 0.17) ** 2 + ((q[:, 1] + 0.03) / 0.16) ** 2)) for c in (-h * 0.47, h * 0.47))
            p.tints[i] = np.c_[np.clip(np.asarray(p.tints[i])[:, :3] * (1 + 0.28 * worn * k[:, None]), 0, 1), np.zeros(len(q))]
    first = len(p.faces)
    with at(p, (0, 0.215, 0.475), pitch=-13):
        start = len(p.verts)
        puff(p, (-h + 0.022, -0.002, 0.0), (h - 0.022, 0.135, 0.56), 0.055, "cloth_plain", PLUSH, 0.016, 7, "", 0.2, 0.004, 5, ("ft", "kt"), dim(PLUSH, 0.55))
        rounded(p, start, h - 0.022, 0.56, 0.15)
        got["back"] = range(first, len(p.faces))
        for s in (-1, 1):  # a grip of brass at each upper corner, for whoever comes down the aisle
            x = s * (h - 0.21)
            p.tube(bend([(x - 0.045, 0.046, 0.548), (x - 0.045, 0.046, 0.582), (x - 0.025, 0.046, 0.597), (x + 0.025, 0.046, 0.597), (x + 0.045, 0.046, 0.582), (x + 0.045, 0.046, 0.548)], 2), 0.0065, "chrome", 9, BRASS, caps=False)
        for x in np.linspace(-h + 0.19, h - 0.19, 4):  # buttons, pulled in
            for z in (0.19, 0.38):
                with at(p, (x, -0.0125, z), pitch=90):
                    p.lathe([(0.0125, -0.004), (0.010, 0.002), (0.0004, 0.0035)], "cloth_plain", 9, tint=dim(PLUSH, 0.8))
    p.tube([(-h, -0.06, 0.13), (h, -0.06, 0.13)], 0.011, "metal", 10, IRON, caps=False)  # for the feet of the one opposite
    p.box((-h + 0.02, -0.255, 0.30), (h - 0.02, 0.23, 0.345), "oak", dim(wood, 0.8), skip="t")
    return got


def suitcase(p: Mesh) -> None:
    """Between them, for a table: a case of vulcanised fibre on end of its long life, corners riveted, two clasps, a strap mended with wire. Stands flat; 0.62 by 0.40, 0.44 high with the stool under it."""
    fibre = srgb("#5a4632", "plastic")
    for sx in (-1, 1):  # a folding stand from an hotel, webbing between its legs
        p.tube([(sx * 0.24, -0.17, 0.0), (sx * 0.24, 0.17, 0.27)], 0.0125, "oak", 10, (0.34, 0.31, 0.29, 0.05))
        p.tube([(sx * 0.215, 0.17, 0.0), (sx * 0.215, -0.17, 0.27)], 0.0125, "oak", 10, (0.34, 0.31, 0.29, 0.05))
    for y in (-0.17, 0.17):
        p.tube([(-0.25, y, 0.27), (0.25, y, 0.27)], 0.0125, "oak", 10, (0.34, 0.31, 0.29, 0.05))
    body = lambda g, z: raise_(oblong(-0.31 + g, -0.20 + g, 0.31 - g, 0.20 - g, 0.028, 4), z)
    loops(p, [body(0.006, 0.284), body(0, 0.292), body(0, 0.385)], "plastic", fibre, first=True)
    loops(p, [body(-0.002, 0.385), body(-0.002, 0.392)], "metal", srgb("#8a7a50", "metal"))
    loops(p, [body(0, 0.392), body(0, 0.443), body(0.003, 0.449), body(0.012, 0.452)], "plastic", dim(fibre, 1.06), cap=True)
    for x in (-0.19, 0.19):
        with at(p, (x, -0.202, 0.386)):
            p.bevel_box((-0.018, -0.006, -0.022), (0.018, 0, 0.016), 0.002, "chrome", BRASS)
            p.bevel_box((-0.011, -0.010, -0.012), (0.011, -0.005, 0.022), 0.002, "chrome", dim(BRASS, 0.9))
    p.tube(bend([(-0.055, -0.204, 0.352), (-0.05, -0.222, 0.345), (0, -0.229, 0.342), (0.05, -0.222, 0.345), (0.055, -0.204, 0.352)], 3), [0.006] * 4 + [0.009] * 5 + [0.006] * 4, "plastic", 10, srgb("#3a2a1c", "plastic"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z in (0.300, 0.432):
                with at(p, (sx * 0.292, sy * 0.182, z), math.degrees(math.atan2(sy, sx)) + 90, pitch=90):
                    p.lathe([(0.0045, 0.0085), (0.0036, 0.011), (0.0004, 0.0118)], "chrome", 8, tint=BRASS)
    for k, (x, z, w, h, c, r) in enumerate(((-0.09, 0.335, 0.075, 0.05, "#b8a878", 6), (0.03, 0.330, 0.06, 0.044, "#8a3a2a", -9))):  # labels of two stations, scuffed
        with at(p, (x, -0.2006 - 0.0004 * k, z), roll=r):
            quad(p, -w / 2, -h / 2, w / 2, h / 2, "paper", srgb(c, "paper"))
            quad(p, -w * 0.38, -h * 0.06, w * 0.3, h * 0.08, "paper", dim(srgb(c, "paper"), 0.4), -0.0004)


def lantern_lamp(a: Asset) -> None:
    """A trackman's lantern, wired for a bulb the winter the branch was closed: wire guard, a globe with rust in its seams, a paper shade over it that is hers."""
    p = a.near
    tin = srgb("#6e726c", "metal")
    p.lathe([(0.070, 0), (0.074, 0.004), (0.074, 0.022), (0.066, 0.030), (0.062, 0.052), (0.045, 0.058)], "metal", 24, tint=tin)
    p.lathe([(0.044, 0.056), (0.058, 0.085), (0.060, 0.115), (0.050, 0.150), (0.042, 0.158)], "glaze", 24, tint=srgb("#8d9a94", "glaze"))
    p.lathe([(0.043, 0.156), (0.050, 0.160), (0.050, 0.172), (0.036, 0.186), (0.034, 0.200), (0.018, 0.204), (0.010, 0.214), (0.009, 0.262)], "metal", 24, tint=tin)
    for i in range(6):
        t = i * math.pi / 3
        c, s = math.cos(t), math.sin(t)
        p.tube([(0.070 * c, 0.070 * s, 0.026), (0.074 * c, 0.074 * s, 0.11), (0.051 * c, 0.051 * s, 0.166)], 0.0021, "metal", 6, tin, caps=False)
    t = np.linspace(0, 2 * math.pi, 25)
    p.tube(np.c_[0.0745 * np.cos(t), 0.0745 * np.sin(t), np.full(25, 0.11)], 0.0021, "metal", 6, tin, caps=False)
    p.tube(bend([(-0.052, 0, 0.165), (-0.085, 0.012, 0.13), (-0.088, 0.03, 0.08), (-0.060, 0.070, 0.045), (0, 0.092, 0.035), (0.060, 0.070, 0.045), (0.088, 0.03, 0.08), (0.085, 0.012, 0.13), (0.052, 0, 0.165)], 3), 0.0024, "metal", 6, tin, caps=False)  # its bail, let down behind
    shade(p, 0.225, 0.155, 0.095, 0.19, "#ffbf72", 1.7, pleats=20)
    a.lamp("table", (0, 0, 0.30), 0.18, size=0.03, room="living")


def fireside(a: Asset) -> None:
    """The two seats, what lies on them, the case between, the fire, the rug that was the coach's aisle."""
    p = a.near
    h = HOLES["hearth"]
    m = (h.a + h.b) / 2
    x = 7.28
    with at(p, (x + 0.02, 3.22, 0), 210):  # his: turned a little from the fire, so that he has the street before him as well
        coach_seat(p)
        a.solid_box(-0.53, -0.29, 0.53, 0.33)
        with at(p, (0.24, -0.04, 0.474), 14):  # the paper, folded to the crossword, a pencil in it
            puff(p, (-0.115, -0.15, 0), (0.115, 0.15, 0.013), 0.006, "paper", (0.92, 0.89, 0.80, 0), 0.002, skip="b")
            for i in range(7):
                level(p, -0.095, 0.115 - 0.017 * i, 0.01 if i % 3 else 0.09, 0.121 - 0.017 * i, 0.0156, "paper", ink("#4a4a4c"))
            for i in range(6):
                for j in range(6):
                    level(p, -0.09 + 0.028 * i, -0.125 + 0.018 * j, -0.0635 + 0.028 * i, -0.1085 + 0.018 * j, 0.0157, "paper", ink("#2a2a2c") if (i * 5 + j * 3) % 7 == 0 else (0.98, 0.96, 0.88, 0))
            p.tube([(0.02, -0.10, 0.0195), (0.10, 0.03, 0.0195), (0.108, 0.043, 0.0195)], [0.0036, 0.0036, 0.0007], "paint", 6, srgb("#b8862c"))
    with at(p, (x, 4.83, 0)):  # hers: the wool blanket, a cushion worn flat
        coach_seat(p, worn=0.9)
        a.solid_box(-0.53, -0.29, 0.53, 0.30)
        with at(p, (-0.27, 0.07, 0.50), 0, pitch=62):
            puff(p, (-0.19, -0.16, -0.05), (0.19, 0.16, 0.05), 0.05, "cloth_plain", srgb("#a8603a", "cloth_plain"), 0.028, 4, wob=0.006, seed=2, piped=("ft",), pipe=srgb("#5a2c1c", "cloth_plain"))
        with at(p, (0.25, -0.02, 0.472), -6):
            for i, c in enumerate(("#8a8f86", "#7d8278", "#92978d")):  # folded in three, as she leaves everything
                with at(p, (0.002 * i, -0.003 * i, 0.021 * i), 1.5 * i):
                    folded(p, 0.36, 0.30, 0.023, srgb(c, "wool"), "wool", i)
    with at(p, (x - 0.16, 4.08, 0), 90):
        suitcase(p)
        a.solid_box(-0.31, -0.20, 0.31, 0.20, 0.5)
    with at(p, (x - 0.16, 4.20, 0.452)):
        lantern_lamp(a)
    with at(p, (x - 0.21, 3.90, 0.452), 40):
        mug(p, srgb("#c9c2ae", "trim"), 0.040, 0.086, "#2a1a10")
    with at(p, (x - 0.06, 3.93, 0.452), -25):  # spectacles folded on a book
        p.bevel_box((-0.075, -0.055, 0), (0.075, 0.055, 0.021), 0.003, "paper", srgb("#6a2c24", "paper"))
        p.box((-0.0735, -0.0565, 0.003), (0.0755, 0.0535, 0.018), "paper", (0.93, 0.89, 0.78, 0), skip="tbl")
        for s in (-1, 1):
            t = np.linspace(0, 2 * math.pi, 19)
            p.tube(np.c_[s * 0.026 + 0.021 * np.cos(t), 0.0 * t, 0.0385 + 0.017 * np.sin(t)], 0.0013, "chrome", 5, BRASS, caps=False)
            p.tube([(s * 0.047, 0, 0.044), (s * 0.044, 0.006, 0.040), (-s * 0.020, 0.012 + 0.003 * s, 0.026)], 0.0012, "chrome", 5, BRASS, caps=False)
        p.tube([(-0.006, 0, 0.041), (0, 0, 0.0435), (0.006, 0, 0.041)], 0.0012, "chrome", 5, BRASS, caps=False)
    # Its flex: down between case and seat to the socket in the outer wall
    with on(p, "E", X1, 2.9, 0.3):
        end = plugged(p, turn=-1)
    cable(p, [(x - 0.10, 4.20, 0.456), (x + 0.03, 4.19, 0.4545), (x + 0.055, 4.17, 0.43), (x + 0.058, 4.12, 0.20), (x + 0.075, 4.05, 0.006), (x + 0.32, 3.80, 0.0048), (x + 0.66, 3.55, 0.0048), (x + 0.86, 3.25, 0.0048), (X1 - 0.035, 3.0, 0.006), (X1 - 0.022, 2.91, 0.09), tuple(end - (0, 0, p.frames[1][2, 3]))], 0.0028, srgb("#3a2a1c", "plastic"), 6, 5)
    # The fire
    with on(p, "E", X1, m):
        with at(p, (0, 0.045, 0.013)):
            embers(p)
        for i, (px, tall, k) in enumerate(((-0.10, 0.13, 1.0), (0.02, 0.17, 1.15), (0.12, 0.11, 0.9))):  # a few flames, low, over what glows
            for turn in (0, 1):
                with at(p, (px, 0.17 + 0.02 * i, 0.10), 55 * turn - 25):
                    f = lambda u, v, tall=tall, i=i: np.c_[(u - 0.5) * 0.075 * np.sin(np.pi * np.clip(v * 0.92 + 0.08, 0, 1)) ** 0.8 + 0.018 * np.sin(v * 5 + i * 2) * v, 0 * u, v * tall]
                    n, q = 5, 7
                    u, v = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, q)))
                    hot = np.c_[np.full(len(u), 1.0), 0.30 + 0.38 * (1 - v) * (1 - np.abs(u - 0.5)), 0.03 + 0.14 * (1 - v) ** 2, np.clip(k * (0.50 * (1 - v) ** 0.8 * (1 - 1.5 * np.abs(u - 0.5)) + 0.03), 0, 1)]
                    fs = [(j * n + g, j * n + g + 1, (j + 1) * n + g + 1, (j + 1) * n + g) for j in range(q - 1) for g in range(n - 1)]
                    p.add(f(u, v), fs, "lit", hot, smooth=True)
                    p.add(f(u, v), [g[::-1] for g in fs], "lit", hot, smooth=True)
        a.lamp("fire", (0, -0.02, 0.17), 0.16, (1.0, 0.33, 0.06), 0.07, room="living")
        a.sound("fire", (0, 0.1, 0.15))
        for s, t in ((-0.60, 0), (-0.555, 1)):  # poker and shovel against the brick, off the railway: one is a coupling hook
            p.tube(bend([(s, -0.12 - 0.02 * t, 0.018), (s + 0.01, -0.09, 0.30), (s + 0.018, -0.054, 0.66)], 3), 0.006, "metal", 8, IRON, caps=True)
            p.tube(bend([(s + 0.018, -0.054, 0.66), (s + 0.034, -0.054, 0.69), (s + 0.018, -0.054, 0.715), (s + 0.003, -0.054, 0.69), (s + 0.018, -0.054, 0.665)], 3), 0.005, "metal", 7, IRON, caps=False)
        for i in range(5):  # oak, split, in a coal scuttle
            with at(p, (0.665 + 0.035 * (i % 3), -0.205, 0.10 + 0.055 * (i // 3)), 88 + 5 * math.sin(i * 3), roll=20 * i):
                p.tube([(-0.142, 0, 0), (0.142, 0, 0)], 0.034, "bark_maple", 11, (0.5, 0.47, 0.44, 0))
                for s in (-1, 1):
                    with at(p, (s * 0.1425, 0, 0), 90 * s, pitch=90):
                        disc(p, (0, 0, 0), 0.033, "wood_raw", (0.78, 0.6, 0.4, 0), 11)
        o = lambda g, z: raise_(oblong(0.58 - g, -0.38 - g, 0.82 + g, -0.02 + g, 0.05, 4), z)
        loops(p, [o(-0.02, 0.017), o(0.0, 0.03), o(0.02, 0.16), o(0.026, 0.165)], "metal", srgb("#4a4c4a", "metal"), first=True)
        loops(p, [o(0.022, 0.165), o(-0.004, 0.032), o(-0.02, 0.024)], "metal", srgb("#2a2c2a", "metal"), cap=True)
    # The rug: the carpet from the coach's aisle, cut to what was left of it
    red, line_ = srgb("#5e2a22", "carpet"), srgb("#a08a5c", "carpet")
    x0, y0, x1, y1 = x - 0.60, 3.64, x + 0.44, 4.52
    for q, t, z in (((x0, y0, x1, y1), red, 0.0065), ((x0 + 0.05, y0 + 0.05, x1 - 0.05, y0 + 0.07), line_, 0.0068), ((x0 + 0.05, y1 - 0.07, x1 - 0.05, y1 - 0.05), line_, 0.0068), ((x0 + 0.05, y0 + 0.07, x0 + 0.07, y1 - 0.07), line_, 0.0068), ((x1 - 0.07, y0 + 0.07, x1 - 0.05, y1 - 0.07), line_, 0.0068)):
        level(p, *q, z, "carpet", t)
    p.box((x0, y0, 0), (x1, y1, 0.0064), "carpet", dim(red, 0.7), skip="tb")


def mantel(a: Asset) -> None:
    """On the sleeper over the fire: a whistle, a lens, two candle ends; two stockings from two spikes: one of hickory stripe, one of a flour bag's print."""
    p = a.near
    h = HOLES["hearth"]
    with on(p, "E", X1, (h.a + h.b) / 2):
        z = 1.13
        for x, dye, s in ((-0.40, "#4a5a78", 1), (0.36, "#b8503a", 2)):
            with at(p, (x, -0.2, z - 0.045), pitch=90):  # a track spike
                p.lathe([(0.0055, 0), (0.0055, 0.035)], "metal", 4, tint=srgb("#5a3a2a", "metal"))
                p.lathe([(0.0055, 0.033), (0.0125, 0.036), (0.0115, 0.044), (0.0004, 0.047)], "metal", 10, tint=srgb("#5a3a2a", "metal"))
            with at(p, (x, -0.222, z - 0.055)):
                stocking(p, srgb(dye, "wool"), srgb("#d8d0bc", "wool"), 0.36, 0.42, "wool", srgb("#d8d0bc", "wool") if s == 1 else None, cane=False)
        with at(p, (-0.36, -0.10, z)):  # a chime whistle off an engine
            p.lathe([(0.030, 0), (0.030, 0.010), (0.016, 0.014), (0.012, 0.040), (0.030, 0.046), (0.030, 0.058), (0.026, 0.060), (0.026, 0.066), (0.029, 0.068), (0.029, 0.165), (0.024, 0.176), (0.007, 0.182), (0.007, 0.194), (0.010, 0.197), (0.010, 0.204), (0.0004, 0.208)], "chrome", 24, tint=BRASS)
        with at(p, (0.02, -0.085, z), pitch=-9), at(p, (0, 0, 0.118)):
            framed(p, "snaps", "railway", 0.19, 0.236, "walnut", (0.6, 0.5, 0.42, 0), 0.016, 0.012)
        p.poly([(-0.02, -0.06, z + 0.13), (0.06, -0.06, z + 0.13), (0.07, -0.025, z), (-0.03, -0.025, z)], "paper", srgb("#3a3028", "paper"))
        with at(p, (0.33, -0.062, z), pitch=-14), at(p, pitch=90), at(p, (0, 0.105, 0)):  # the red lens the signal had before it was made green for good
            p.lathe([(0.104, -0.006), (0.105, 0.0), (0.104, 0.006), (0.094, 0.008)], "metal", 32, tint=IRON)
            p.lathe([(0.094, 0.004), (0.06, 0.013), (0.0004, 0.018)], "glass_dark", 32, tint=(1.0, 0.10, 0.05, 0))
            for r in (0.078, 0.058, 0.038, 0.02):
                p.lathe([(r + 0.002, 0.006), (r, 0.021 - r * 0.07), (r - 0.0025, 0.010)], "glass_dark", 32, tint=(0.85, 0.10, 0.05, 0))
            p.lathe([(0.104, -0.006), (0.0004, -0.006)][::-1], "metal", 32, tint=IRON)
        for x, t in ((-0.17, 0.055), (0.19, 0.03)):
            p.lathe([(0.020, 0), (0.020, 0.006), (0.012, 0.010), (0.012, 0.024)], "chrome", 14, (x, -0.09, z), BRASS)
            p.lathe([(0.0098, 0.02), (0.0098, 0.02 + t), (0.007, 0.022 + t), (0.0006, 0.020 + t)], "trim", 14, (x, -0.09, z), srgb("#b03a2a", "trim"))
            p.tube([(x, -0.09, z + 0.020 + t), (x + 0.002, -0.09, z + 0.029 + t)], 0.0009, "plastic", 5, BLACK)


# --- Clocks
def clock(p: Mesh, r: float, hour: float, minute: float, rim: str = "#26262a", wood: bool = False, hands: bool = True) -> None:
    """A railway's wall clock at y 0: a spun rim, a white dial with a track of minutes, black hands, glass before them."""
    n = 28
    tint = srgb(rim, "oak" if wood else "paint")
    with at(p, pitch=90):
        p.lathe([(r * 1.17, 0), (r * 1.17, 0.022), (r * 1.13, 0.034), (r * 1.05, 0.037), (r * 1.0, 0.030), (r * 0.995, 0.014)], "oak" if wood else "paint", n, tint=tint)
        p.lathe([(r * 1.0, 0.014), (0.0004, 0.014)], "trim", n, tint=srgb("#d9d3bf", "trim"))
        p.lathe([(r * 1.012, 0.030), (r * 0.965, 0.033), (r * 0.96, 0.029)], "chrome", n, tint=BRASS)
        p.clear([(r * 0.96, 0.030), (r * 0.6, 0.0345), (0.0005, 0.036)], n)

    def bar(turn: float, a: float, b: float, w0: float, w1: float, y: float, tint_: Tint = (0.012, 0.012, 0.014, 0)) -> None:
        t = turn * 2 * math.pi
        d, s = np.array([math.sin(t), math.cos(t)]) * r, np.array([math.cos(t), -math.sin(t)]) * r
        v = [d * a - s * w0, d * a + s * w0, d * b + s * w1, d * b - s * w1]
        p.poly([(e[0], y, e[1]) for e in v], "plastic", tint_)
    for i in range(60):
        bar(i / 60, 0.875 if i % 5 else 0.70 if i % 15 else 0.62, 0.92, *((0.007,) * 2 if i % 5 else (0.026,) * 2 if i % 15 else (0.036,) * 2), -0.0147)
    if hands:
        point(p, r, hour, minute)
        with at(p, (0, -0.014, 0), pitch=90):
            p.lathe([(r * 0.055, 0), (r * 0.055, 0.010), (0.0004, 0.012)], "chrome", 12, tint=BRASS)


def point(p: Mesh, r: float, hour: float, minute: float, y: float = 0.0, cap: bool = False) -> None:
    """A clock's two hands; cap: with a button of their own over them."""
    for turn, a, b, w0, w1, deep in ((hour / 12 + minute / 720, -0.16, 0.52, 0.042, 0.026, -0.0185), (minute / 60, -0.20, 0.82, 0.030, 0.014, -0.0215 if not cap else -0.0200)):
        t = turn * 2 * math.pi
        d, s = np.array([math.sin(t), math.cos(t)]) * r, np.array([math.cos(t), -math.sin(t)]) * r
        p.poly([(e[0], deep + y, e[1]) for e in (d * a - s * w0, d * a + s * w0, d * b + s * w1, d * b - s * w1)], "plastic", (0.012, 0.012, 0.014, 0))
    if cap:
        with at(p, (0, -0.0204 + y, 0), pitch=90):
            p.lathe([(r * 0.055, 0), (r * 0.045, 0.0008), (0.0004, 0.0011)], "chrome", 12, tint=BRASS)


def clocks(a: Asset) -> None:
    """Six in a row over the line, hung with a level, each with its plate. Five of them he sets by the radio. The big one hung in the station of the branch; it went for a day after they took the rails up."""
    p = a.near
    z = 1.90
    for i, x in enumerate((5.72, 6.14, 6.56, 6.98, 7.44, 7.92)):
        odd = i == 4
        with on(p, "N", x, 5.2, z):
            if odd:  # an octagon of oak with a short case under it, its pendulum hanging straight down
                r = 0.150
                o = np.array([(1.30 * r * math.cos(t), 1.30 * r * math.sin(t)) for t in np.arange(8) * math.pi / 4 + math.pi / 8])
                wood: Tint = (0.27, 0.24, 0.23, 0.08)
                oct_ = lambda k, y, o=o: np.c_[o[:, 0] * k, np.full(8, y), o[:, 1] * k]
                loops(p, [oct_(1.0, 0), oct_(1.0, -0.03), oct_(0.93, -0.045), oct_(0.80, -0.045)], "oak", wood, smooth=False)
                p.poly(oct_(0.80, -0.045), "oak", wood)
                q = [(-0.105, -0.15), (0.105, -0.15), (0.105, -0.30), (0.0, -0.355), (-0.105, -0.30)]
                front = np.array([(u, -0.040, w) for u, w in q])
                p.poly(front[[0, 4, 3, 2, 1]], "oak", wood)
                p.add(np.vstack([front, front * (1, 0, 1)]), [(k, (k + 1) % 5, 5 + (k + 1) % 5, 5 + k) for k in range(5)], "oak", dim(wood, 0.8))
                quad(p, -0.062, -0.285, 0.062, -0.175, "glass_dark", PLAIN, -0.0406)
                p.tube([(0, -0.0415, -0.15), (0, -0.0415, -0.235)], 0.0018, "chrome", 5, BRASS, caps=False)
                with at(p, (0, -0.041, -0.240), pitch=90):
                    p.lathe([(0.024, 0), (0.022, 0.003), (0.0004, 0.005)], "chrome", 22, tint=BRASS)
                with at(p, (0, -0.045, 0)):
                    clock(p, r * 0.92, 3, 17, "#3a2a1e", wood=True, hands=False)
                    with piece(a, "clock_then", "goes", "home"):
                        point(p, r * 0.92, 3, 17, 0.0014, cap=True)
                    with piece(a, "clock_now", "comes", "home"):  # as the other five have it
                        point(p, r * 0.92, HOUR, MINUTE, -0.0060, cap=True)
            else:
                clock(p, 0.128, HOUR, MINUTE, ("#26262a", "#2f4a3a", "#26262a", "#5a3a22", "", "#26262a")[i], wood=i == 3)
            zz = -0.435 if odd else -0.215  # the plate
            p.bevel_box((-0.062, -0.004, zz - 0.0145), (0.062, 0, zz + 0.0145), 0.002, "chrome", BRASS)
            k = 0.040 - 0.006 * ((i * 2) % 3)
            quad(p, -k, zz - 0.0045, k, zz + 0.0045, "plastic", BLACK, -0.0044)
    a.sound("clock", (6.6, 5.1, z))


# --- By the window
def the_tree(a: Asset) -> None:
    """Aluminium, on its tripod; they have been going to buy a real one since 1971. Two parcels: one in a time table, one in bakery paper with string."""
    p = a.near
    x, y = 7.02, 1.03
    rng = np.random.default_rng(14)
    with at(p, (x, y, 0)):
        plain = p.lathe

        def heart(prof: Seq, mat: str, sides: int = 16, *k: object, **q: object) -> None:
            """The cone in the middle of the foil has nine sides and a hard edge below, and among foil that thin one sees both."""
            if mat == "tinsel":
                prof, sides = [(max(float(u), 0.0004), float(w)) for u, _, w in bend([(u, 0, w) for u, w in prof], 4)], 26
            plain(prof, mat, sides, *k, **q)
        p.lathe = heart  # type: ignore[method-assign]
        tree(a, "living", rng, h=1.80, r=0.50, green=(0.95, 0.97, 1.0, 0), mat="tinsel", fronds=118, lights="multi", minis=26, c7=18, balls=28, tinsel=0, skirt="#2c4a38", seen=-140, lean=0.5, dyes=("#8a1a1c", "#24452f", "#b08a40", "#8a1a1c"), string=40)
        p.lathe = plain  # type: ignore[method-assign]
        a.solid_circle((0, 0), 0.30, 1.6)
    with at(p, (6.62, 1.52, 0), 24):
        parcel(p, 0.34, 0.24, 0.13, "table")
    with at(p, (6.98, 1.62, 0), -12):
        parcel(p, 0.22, 0.20, 0.19, "string")
    with on(p, "S", 6.45, Y0, 0.3):
        end = plugged(p, turn=-1)
    cable(p, [(x - 0.14, y - 0.05, 0.05), (x - 0.24, y - 0.20, 0.0048), (6.62, 0.62, 0.0048), (6.52, 0.40, 0.0048), (6.455, 0.22, 0.02), tuple(end - (0, 0, p.frames[1][2, 3]))], 0.0026, srgb("#12301c", "plastic"), 6, 5)
    a.lamp("figure", (x - 0.75, y + 0.35, 0.25), 0.05, (1.0, 0.55, 0.22), 0.05, room="living")
    with at(p, (x - 0.80, y + 0.40, 0), -28):  # the floor light it is lit by; it had a wheel of coloured glass once
        p.lathe([(0.075, 0), (0.078, 0.004), (0.070, 0.014), (0.012, 0.018), (0.010, 0.07)], "metal", 20, tint=srgb("#7a7c78", "metal"))
        with at(p, (0, 0, 0.11), 0, pitch=62):
            p.lathe([(0.030, -0.075), (0.045, -0.055), (0.062, 0.0), (0.066, 0.035), (0.0625, 0.036)], "metal", 22, tint=srgb("#7a7c78", "metal"))
            p.lathe([(0.0625, 0.030), (0.03, 0.036), (0.0004, 0.038)], "lit", 20, tint=glow("#ffcf8a", 3.4))
        cable(p, [(0, 0.03, 0.02), (0.05, 0.12, 0.0046), (0.20, 0.16, 0.0046), (0.36, 0.02, 0.0046), (0.46, -0.45, 0.0046), (0.42, -1.02, 0.0046)], 0.0024, srgb("#3a2a1c", "plastic"), 5, 5)


def parcel(p: Mesh, w: float, d: float, h: float, kind: str) -> None:
    """Paper that was something else before: its creases sharp, its ends folded to points."""
    base = (0.93, 0.90, 0.80, 0) if kind == "table" else srgb("#a8845a", "paper")
    puff(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.006, "paper", base, 0.0015, skip="b", wob=0.001, seed=len(kind))
    if kind == "table":  # columns of hours; it was to be a joke
        rng = np.random.default_rng(3)
        for i in range(9):
            for j in range(6):
                u, v = -w / 2 + 0.02 + 0.036 * i, -d / 2 + 0.022 + 0.036 * j
                level(p, u, v, u + (0.026 if i % 3 else 0.016), v + 0.0045, h + 0.0022, "paper", ink("#3a3e48" if rng.random() > 0.12 else "#9a3a2a"))
            for z in np.arange(0.02, h - 0.015, 0.024):
                quad(p, -w / 2 + 0.02 + 0.036 * i, z, -w / 2 + 0.044 + 0.036 * i, z + 0.0045, "paper", ink("#3a3e48"), -d / 2 - 0.0022)
        t, m = srgb("#8a1a1c", "cloth_plain"), "cloth_plain"
        r = 0.0045
    else:
        t, m, r = srgb("#d8cfb8", "wool"), "wool", 0.0018
    e, f, g = w / 2 + 0.0022, d / 2 + 0.0022, h + 0.003
    p.tube([(-e, 0, 0.002), (-e, 0, g - 0.003), (-e + 0.003, 0, g), (e - 0.003, 0, g), (e, 0, g - 0.003), (e, 0, 0.002)], r, m, 6, t, caps=False)
    p.tube([(0, -f, 0.002), (0, -f, g - 0.003), (0, -f + 0.003, g + 0.001), (0, f - 0.003, g + 0.001), (0, f, g - 0.003), (0, f, 0.002)], r, m, 6, t, caps=False)
    for s in (-1, 1):
        q = bend([(0, 0, g + 0.002), (s * 0.026, 0.012, g + 0.018), (s * 0.052, 0.006, g + 0.016), (s * 0.050, -0.010, g + 0.007), (s * 0.018, -0.006, g + 0.006), (0, 0, g + 0.003)], 4)
        p.tube(q, r * 0.95, m, 6, t, caps=False)
        p.tube(bend([(0, 0, g + 0.002), (s * 0.02, -0.03, g + 0.006), (s * 0.045, -0.055, g + 0.001 + r)], 4), r * 0.9, m, 6, t)


def window(a: Asset) -> None:
    """Drapes of ochre, drawn back as far as they go: what stands in the lawn has to be seen from the desk. On the sill his field glass, and hers: a sweet potato in a jar."""
    p = a.near
    h = HOLES["w_living"]
    with on(p, "S", 0, Y0):
        pole(p, -h.b - 0.32, -h.a + 0.46, 2.155, -0.075, 0.0085)
        ochre = srgb("#8f6a30", "curtain")
        panel(p, -h.a + 0.03, -h.a + 0.42, 0.12, 2.145, ochre, y=-0.075, full=2.0, folds=6, deep=0.030, seed=3, rings=0.0085, mm=(0.6, 2.6), cell=0.014)
        panel(p, -h.b - 0.28, -h.b - 0.02, 0.12, 2.145, ochre, y=-0.075, full=2.2, folds=5, deep=0.030, seed=8, rings=0.0085, mm=(0.6, 2.6), cell=0.014)
    z = h.z0 + 0.003
    with at(p, (3.72, Y0 - 0.005, z), 20):  # the glass: two barrels, upright on their eyepieces
        for s in (-1, 1):
            p.lathe([(0.0175, 0), (0.0175, 0.012), (0.0145, 0.018), (0.0155, 0.055), (0.0235, 0.072), (0.0245, 0.118), (0.0255, 0.122), (0.0225, 0.123), (0.0225, 0.114)], "plastic", 18, (s * 0.031, 0, 0), BLACK)
            p.lathe([(0.0225, 0.114), (0.0004, 0.116)], "glass_dark", 18, (s * 0.031, 0, 0))
        p.bevel_box((-0.02, -0.009, 0.030), (0.02, 0.009, 0.046), 0.003, "plastic", BLACK)
        p.lathe([(0.008, 0.044), (0.008, 0.068), (0.0004, 0.069)], "chrome", 12, (0, 0, 0), BRASS)
        cable(p, [(-0.052, 0, 0.066), (-0.075, -0.01, 0.03), (-0.080, -0.012, 0.004), (-0.055, -0.030, 0.003), (0.0, -0.036, 0.003), (0.060, -0.030, 0.003), (0.078, -0.008, 0.03), (0.052, 0, 0.066)], 0.0022, srgb("#3a2a1c", "plastic"), 5, 4)
    with at(p, (4.36, Y0 - 0.002, z), 172):  # the boy left it there at Thanksgiving, pointed at the street: one is to press, and send it to him
        disposable_camera(p, left=9)
    with at(p, (5.62, Y0 - 0.005, z)):
        p.lathe([(0.036, 0.0), (0.040, 0.004), (0.041, 0.075), (0.033, 0.088), (0.034, 0.100)], "glaze", 20, tint=srgb("#9fb0a8", "glaze"))
        ball(p, (0, 0, 0.115), 0.030, "paint", srgb("#8a5238"), 14, 8, 1.25)
        rng = np.random.default_rng(6)
        for i in range(5):
            t = i * 1.26 + 0.3
            tip_ = np.array([0.10 * math.cos(t), 0.035 * math.sin(t), 0.23 + 0.05 * rng.random()])
            q = bend([(0.006 * math.cos(t), 0.006 * math.sin(t), 0.14), (0.05 * math.cos(t), 0.02 * math.sin(t), 0.20), tuple(tip_)], 3)
            p.tube(q, 0.0016, "needles", 5, srgb("#5a6a3a", "needles"), caps=False)
            for k in (2, 4, 6):
                c = q[min(k, len(q) - 1)]
                with at(p, c, math.degrees(t) + 60 * (k - 4), pitch=-30):
                    v = np.array([(0, 0, 0), (-0.018, -0.016, 0.004), (-0.011, -0.036, 0.002), (0, -0.046, -0.004), (0.011, -0.036, 0.002), (0.018, -0.016, 0.004)])
                    for turn in (1, -1):
                        p.add(v, [(0, 1, 2, 3)[::turn], (0, 3, 4, 5)[::turn]], "plastic", srgb("#4a6a34", "plastic"))


# --- On the walls, and about
def track_plan(p: Mesh, w: float, h: float) -> None:
    """The drawing it was all built from, a blueprint of his own: the house in white lines and the line through it, sizes, a title block, one corner stained by a cup. Middle at the origin, facing -y."""
    blue, white = srgb("#24477c", "paper"), (0.80, 0.86, 0.95, 0)
    p.box((-w / 2, -0.0030, -h / 2), (w / 2, 0, h / 2), "paper", blue, skip="k")  # drawn on board: a sheet flush with its wall flickers through it
    k = (w - 0.10) / 12.5
    ox, oz = -w / 2 + 0.05 + 3.9 * k, -h / 2 + 0.075

    def stroke(q: np.ndarray, wide: float, y: float, tint: Tint = white) -> None:
        q = np.asarray(q, float)
        d = np.gradient(q, axis=0)
        e = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None] * wide / 2
        n = len(q)
        v = np.vstack([np.c_[(q - e)[:, 0], np.full(n, y), (q - e)[:, 1]], np.c_[(q + e)[:, 0], np.full(n, y), (q + e)[:, 1]]])
        p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "paper", tint)
    put = lambda x, y: (ox + x * k, oz + y * k)
    for x0, y0, x1, y1 in ((-3.9, 0, 8.6, 0), (8.6, 0, 8.6, 8.2), (8.6, 8.2, -3.9, 8.2), (-3.9, 8.2, -3.9, 0), (-1.1, 0, -1.1, 6.1), (1.3, 2.2, 1.3, 6.2), (1.3, 0, 1.3, 0.5), (1.3, 5.25, 1.6, 5.25), (2.5, 5.25, 8.6, 5.25), (-3.9, 6.1, -0.1, 6.1), (-0.1, 6.1, -0.1, 8.2)):
        stroke(np.array([put(x0, y0), put(x1, y1)]), 0.0016, -0.0045, (0.62, 0.70, 0.86, 0))
    c = course()[::7, :2]
    q = np.array([put(*v) for v in np.vstack([c, c[:1]])])
    for s in (-1, 1):
        d = np.gradient(q, axis=0)
        e = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None] * 0.0022 * s
        stroke(q + e, 0.0010, -0.0075)
    for i in range(0, len(q), 3):  # ties
        d = q[(i + 1) % len(q)] - q[i - 1]
        e = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9) * 0.0036
        stroke(np.array([q[i] - e, q[i] + e]), 0.0008, -0.0060)
    t = np.linspace(0, 2 * math.pi, 41)
    stroke(np.array([put(3.9 + 0.62 * math.cos(u), 3.75 + 0.95 * math.sin(u)) for u in t]), 0.0016, -0.0045)
    for x0, y0, x1, y1 in ((-0.45, 0, 0, 0), (0, 0, 0, 0)):
        _ = (x0, y0, x1, y1)
    x0, z0 = w / 2 - 0.175, -h / 2 + 0.012  # the block with his name in it, and the date it was to be done by
    for a_, b_ in (((x0, z0), (x0 + 0.163, z0)), ((x0 + 0.163, z0), (x0 + 0.163, z0 + 0.048)), ((x0 + 0.163, z0 + 0.048), (x0, z0 + 0.048)), ((x0, z0 + 0.048), (x0, z0)), ((x0, z0 + 0.024), (x0 + 0.163, z0 + 0.024))):
        stroke(np.array([a_, b_]), 0.0012, -0.0045)
    for z, long in ((z0 + 0.034, 0.10), (z0 + 0.010, 0.06)):
        quad(p, x0 + 0.01, z, x0 + 0.01 + long, z + 0.0045, "paper", white, -0.0045)
    r = 0.043
    stroke(np.array([(-w / 2 + 0.085 + r * math.cos(u), -h / 2 + 0.055 + r * 0.98 * math.sin(u)) for u in np.linspace(0.4, 5.9, 30)]), 0.0030, -0.0090, (0.30, 0.24, 0.22, 0))
    for sx in (-1, 1):
        for sz in (-1, 1):
            with at(p, (sx * (w / 2 - 0.012), -0.003, sz * (h / 2 - 0.012)), pitch=90):
                p.lathe([(0.0055, 0), (0.005, 0.0022), (0.0004, 0.003)], "chrome", 12, tint=BRASS)


def walls_(a: Asset) -> None:
    """To the left of the street, where one goes through to the kitchen: the drawing, the boy's train in wax crayon, an old print, a row of switch keys. And the stool the boy stood on: it holds a box of trees now."""
    p = a.near
    with on(p, "W", 1.35, 3.62, 1.52):
        track_plan(p, 0.98, 0.70)
    with on(p, "W", 1.35, 4.62, 1.62):
        framed(p, "prints", "train_crayon", 0.34, None, "oak", (0.40, 0.38, 0.36, 0), 0.018, 0.0)
    with on(p, "W", 1.35, 4.62, 1.28), at(p, roll=0.8):
        framed(p, "prints", "express", 0.34, None, "walnut", (0.6, 0.5, 0.42, 0), 0.018, 0.02)
    with on(p, "W", 1.35, 2.86, 1.55):  # keys: brass, long, each on its nail with a disc
        p.bevel_box((-0.13, -0.014, -0.022), (0.13, 0, 0.022), 0.004, "oak", WOOD)
        for i in range(5):
            u = -0.10 + 0.05 * i
            p.tube([(u, -0.012, 0.0), (u, -0.028, 0.004)], 0.0019, "metal", 6, IRON)
            if i == 3:
                continue
            with at(p, (u, -0.024, 0.0), roll=(-1) ** i * 3):
                t = np.linspace(0, 2 * math.pi, 15)
                p.tube(np.c_[0.0105 * np.cos(t), 0 * t, -0.0095 + 0.0105 * np.sin(t)], 0.0021, "chrome", 6, BRASS, caps=False)
                p.tube([(0, 0, -0.020), (0, 0, -0.066)], 0.0028, "chrome", 8, BRASS)
                p.box((-0.0015, -0.0015, -0.066), (0.0105, 0.0015, -0.052), "chrome", BRASS)
    # The step stool: two treads, a hole for a hand, painted red by somebody with a small brush; worn through to the wood in two places
    with at(p, (2.40, 4.62, 0), 82):
        red, bare = srgb("#8a2a22", "paint"), (0.62, 0.52, 0.40, 0.1)
        for s in (-1, 1):
            o = [(-0.20, 0), (0.16, 0), (0.16, 0.36), (-0.02, 0.36), (-0.02, 0.19), (-0.20, 0.19)]
            for x, turn in ((s * 0.17 + 0.009, 1), (s * 0.17 - 0.009, -1)):
                p.poly([(x, u, v) for u, v in o][::turn], "paint", red)
            for (u0, v0), (u1, v1) in zip(o, [*o[1:], o[0]], strict=True):
                p.poly([(s * 0.17 + 0.009, u0, v0), (s * 0.17 - 0.009, u0, v0), (s * 0.17 - 0.009, u1, v1), (s * 0.17 + 0.009, u1, v1)], "paint", dim(red, 0.85))
        for y0, y1, z in ((-0.215, -0.005, 0.19), (-0.035, 0.175, 0.36)):
            p.bevel_box((-0.195, y0, z), (0.195, y1, z + 0.02), 0.006, "paint", red)
            for s in (-1, 1):
                p.poly([(s * 0.075 + 0.045 * math.cos(t), (y0 + y1) / 2 + 0.062 * math.sin(t), z + 0.0204) for t in np.arange(16) * math.pi / 8], "wood_raw", bare)
        with at(p, (0.0, 0.07, 0.381), 8):  # small spruces to come, upright in a lid
            p.box((-0.10, -0.07, 0), (0.10, 0.07, 0.03), "paper", srgb("#a08050", "paper"), skip="bt")
            level(p, -0.1, -0.07, 0.1, 0.07, 0.004, "paper", srgb("#6a5434", "paper"))
            for i in range(9):
                x, y = -0.072 + 0.036 * (i % 5), -0.036 + 0.066 * (i // 5)
                p.lathe([(0.0022, 0.004), (0.0022, 0.014), (0.017, 0.016), (0.0115, 0.040), (0.014, 0.041), (0.007, 0.066), (0.009, 0.067), (0.0004, 0.098)], "wool", 9, (x, y, 0), dim(srgb("#3a5a40", "wool"), 0.8 + 0.1 * (i % 4)))
        a.solid_box(-0.2, -0.22, 0.2, 0.18, 0.5)
    # His stool at the desk: iron, a round seat, turned away as he left it
    with at(p, (4.55, 1.62, 0), 25):
        for i in range(4):
            t = i * math.pi / 2 + 0.785
            p.tube([(0.19 * math.cos(t), 0.19 * math.sin(t), 0.0), (0.185 * math.cos(t), 0.185 * math.sin(t), 0.012), (0.09 * math.cos(t), 0.09 * math.sin(t), 0.52)], [0.014, 0.0105, 0.0105], "paint", 10, GREEN)
        t = np.linspace(0, 2 * math.pi, 29)
        p.tube(np.c_[0.158 * np.cos(t), 0.158 * np.sin(t), np.full(29, 0.17)], 0.008, "paint", 8, GREEN, caps=False)
        p.lathe([(0.10, 0.515), (0.10, 0.527), (0.02, 0.53), (0.014, 0.53), (0.014, 0.60), (0.06, 0.603), (0.06, 0.61)], "paint", 20, tint=GREEN)
        p.lathe([(0.0004, 0.609), (0.155, 0.609), (0.165, 0.615), (0.165, 0.630), (0.155, 0.638), (0.10, 0.632), (0.0004, 0.627)], "oak", 28, tint=(0.36, 0.33, 0.31, 0.06))
        a.solid_circle((0, 0), 0.17, 0.65)
    shade_lamp(a, 3.75, 1.98, 1.96, 0.15, 0.075, "living")
    # Overshoes: he puts them on to go out and look at the signal
    for x, y, turn, left in ((1.62, 0.36, 176, True), (1.50, 0.38, 189, False)):
        _ = (x, y, turn, left)


def living(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    fireside(a)
    mantel(a)
    clocks(a)
    the_tree(a)
    window(a)
    walls_(a)
    long_wall(a)
    woven(p, first)


Seq = Sequence[float]
__all__ = ["boot", "clock", "coach_seat", "flatly", "living", "parcel", "track_plan", "write"]
