"""The nursery: the largest and the brightest room of the house, and nobody in it yet. A cot half put together, everything they needed for it round about on the boards, and what was finished long before: a shelf with a rabbit and a moon."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from bfit import rim
from coplan import CEIL, FRONT, X0, Y0
from coradio import answering
from cothings import (
    BLACKPEN,
    BLUEPEN,
    BLUETAPE,
    CARD,
    HARD,
    IRON,
    NICKEL,
    PAGE,
    PAINT,
    Pen,
    film,
    hers,
    layered,
    lead,
    lying_flat,
    mug,
    newsprint,
    paint_tin,
    screw,
    screwdriver,
    socket_lamp,
    upright,
    woven,
)
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from plush import rabbit
from prints import SPINES, hang
from shell import hue
from small import carton
from things import at, ball, dim, disc, level, quad, spine_dye, volume
from walls import on

BIRCH: Tint = (0.60, 0.90, 1.0, 0.02)
"""On `oak`: new, sanded, not varnished yet: it is to be bitten."""
YOLK = srgb("#e6c468", "enamel")
COT = (-8.04, 2.58, 0.0)
"""Where its middle stands, and how it is turned: square to the room, or the side that comes to it later could not have a box of its own."""
LONG, WIDE, TALL = 1.26, 0.68, 0.96


# --- The cot
def bar(p: Mesh, a: Sequence[float], b: Sequence[float], r: float = 0.0085, sides: int = 9) -> None:
    """Turned, a little thicker in the middle, its ends drawn in to go into their holes."""
    u, v = np.asarray(a, float), np.asarray(b, float)
    s = np.array([0.0, 0.03, 0.035, 0.5, 0.965, 0.97, 1.0])
    p.tube(u + (v - u) * s[:, None], [r * 0.62, r * 0.62, r * 0.9, r * 1.06, r * 0.9, r * 0.62, r * 0.62], "oak", sides, BIRCH, caps=False)


def lath(p: Mesh, x0: float, x1: float, y: float, z: float, deep: float = 0.021, tall: float = 0.042, tint: Tint = BIRCH) -> None:
    """A rail along x, y and z its middle, every edge rounded."""
    soft(p, (x0, y - deep / 2, z - tall / 2), (x1, y + deep / 2, z + tall / 2), 0.006, "oak", tint)


def end(p: Mesh, sheet: bool) -> None:
    """The head or the foot, across x at y 0: two posts, a rail that rises to its middle, seven bars; or, at the head, a board with three stars sawn out."""
    w = WIDE / 2
    for s in (-1, 1):
        prof = [(0.0145, 0.0), (0.0165, 0.012), (0.0175, 0.03), (0.0185, 0.10), (0.0185, TALL - 0.07), (0.0165, TALL - 0.055), (0.0115, TALL - 0.047), (0.0115, TALL - 0.043), (0.0185, TALL - 0.032), (0.0205, TALL - 0.018), (0.0165, TALL - 0.004), (0.0005, TALL)]
        p.lathe(prof, "oak", 20, (s * w, 0, 0), BIRCH)
        for z in (0.285, TALL - 0.145):  # the brass the sides' bolts go into
            with at(p, (s * w, -0.0178, z), pitch=90):
                p.lathe([(0.0062, 0), (0.006, 0.0015), (0.0036, 0.0016), (0.0034, -0.004), (0.0004, -0.004)], "chrome", 12, tint=srgb("#b08e48", "chrome"))
    lath(p, -w + 0.015, w - 0.015, 0, 0.26)
    n = 14
    x = np.linspace(-w + 0.015, w - 0.015, n + 1)
    rise = lambda q: 0.055 * np.cos(q / (w - 0.015) * math.pi / 2)
    z = TALL - 0.115 + rise(x)
    prof = [(-0.0105, -0.022), (0.0105, -0.022), (0.0125, 0.0), (0.0105, 0.018), (0.005, 0.024), (-0.005, 0.024), (-0.0105, 0.018), (-0.0125, 0.0)]
    rings = [np.array([(a, u, b + v) for u, v in prof]) for a, b in zip(x, z, strict=True)]
    loops(p, rings, "oak", BIRCH)
    if sheet:
        t = np.arange(10) / 10 * 2 * math.pi + math.pi / 2
        star = lambda cx, cz, r: [(cx + r * (1 if i % 2 == 0 else 0.45) * math.cos(q), cz + r * (1 if i % 2 == 0 else 0.45) * math.sin(q)) for i, q in enumerate(t)]
        soft(p, (-w + 0.05, -0.006, 0.30), (w - 0.05, 0.006, TALL - 0.17), 0.003, "oak", dim(BIRCH, 0.97))
        for s in (-1, 1):
            for c in ((-0.15, 0.60, 0.032), (0.0, 0.665, 0.042), (0.15, 0.60, 0.032)):
                o = star(*c)
                p.poly([(a * s, s * 0.0064, b) for a, b in o][::1], "oak", (0.40, 0.33, 0.28, 0))
    for i in range(0 if sheet else 7):
        q = -w + 0.062 + (2 * w - 0.124) * i / 6
        bar(p, (q, 0, 0.278), (q, 0, TALL - 0.132 + float(rise(np.array(q)))))
    for q in (-w + 0.034, w - 0.034) if sheet else ():
        bar(p, (q, 0, 0.278), (q, 0, TALL - 0.132 + float(rise(np.array(q)))))


def side(p: Mesh, many: Sequence[int], total: int = 13) -> None:
    """One long side along x: two rails at z 0 and 0.53, and those bars that are in. The rails show the holes of the others."""
    w = LONG / 2 - 0.022
    for z in (0.0, 0.53):
        lath(p, -w, w, 0, z)
    for i in range(total):
        x = -w + 0.05 + (2 * w - 0.10) * i / (total - 1)
        if i in many:
            bar(p, (x, 0, 0.014), (x, 0, 0.516))
        else:
            for z, s in ((0.0212, 1), (0.53 - 0.0212, -1)):
                t = np.arange(12) / 12 * 2 * math.pi
                p.poly([(x + 0.0056 * math.cos(q), 0.0056 * math.sin(q) * s, z) for q in t], "oak", (0.09, 0.08, 0.07, 0))


def cot(a: Asset) -> None:
    p = a.near
    with at(p, (*COT[:2], 0), COT[2]):
        with at(p, (-LONG / 2, 0, 0), -90):
            end(p, True)
        with at(p, (LONG / 2, 0, 0), 90):
            end(p, False)
        with at(p, (0, WIDE / 2, 0.285)):
            side(p, range(13))
        lath(p, -LONG / 2 + 0.02, LONG / 2 - 0.02, -WIDE / 2, 0.285)  # of the near side only the rail that keeps it upright
        for x in (-LONG / 2 + 0.022, LONG / 2 - 0.022):  # what carries the slats
            lath(p, x - 0.012, x + 0.012, 0, 0.255, WIDE - 0.05, 0.022)
        for i in range(3):  # three of nine are in
            x = -LONG / 2 + 0.12 + 0.128 * i
            soft(p, (x - 0.033, -WIDE / 2 + 0.03, 0.268), (x + 0.033, WIDE / 2 - 0.03, 0.278), 0.003, "oak", dim(BIRCH, 0.95))
        with answering(a, "side_up", "comes", "built", grow=0.0004):  # stands there when one comes back
            w = LONG / 2 - 0.022
            for i in range(13):
                x = -w + 0.05 + (2 * w - 0.10) * i / 12
                bar(p, (x, -WIDE / 2, 0.3095), (x, -WIDE / 2, 0.285 + 0.516))
            lath(p, -w, w, -WIDE / 2, 0.285 + 0.53)
        held(a)
        # A bolt half in, its key still on it: it was here that they stopped
        y = -WIDE / 2 - 0.0185
        with at(p, (LONG / 2, y, 0.285), pitch=90):
            p.lathe([(0.0032, 0.0), (0.0032, 0.022), (0.0062, 0.022), (0.0064, 0.0275), (0.0052, 0.0285), (0.0005, 0.0283)], "chrome", 14, tint=NICKEL)
        key = [(LONG / 2, y - 0.024, 0.285), (LONG / 2, y - 0.046, 0.285), (LONG / 2 + 0.003, y - 0.051, 0.281), (LONG / 2 + 0.010, y - 0.052, 0.268), (LONG / 2 + 0.03, y - 0.052, 0.226)]
        p.tube(key, 0.0022, "metal", 6, IRON)
        a.solid_box(-LONG / 2 - 0.02, -WIDE / 2 - 0.03, LONG / 2 + 0.03, WIDE / 2 + 0.02)


def held(a: Asset) -> None:
    """The bolt of the other corner is not to be found: blue tape holds the rail to its post, three times round. Once he has it, the bolt."""
    p, x, y, z = a.near, -LONG / 2, -WIDE / 2, 0.285
    r, h = 0.0190, 0.0125
    t = np.radians(np.linspace(205, 292, 12))
    post = np.r_[np.c_[x + r * np.cos(t), y + r * np.sin(t)], [(x + 0.0183, y - 0.0152)]]  # each its own box, so that neither holds a corner of the rail
    rail = np.array([(x + 0.0189, y - 0.0150), (x + 0.026, y - 0.0128), (x + 0.045, y - 0.0119), (x + 0.092, y - 0.0119), (x + 0.104, y - 0.0145), (x + 0.114, y - 0.0185)])
    for name, way in (("tape_post", post), ("tape_rail", rail)):
        with answering(a, name, "goes", "fetched", grow=0.0001):
            for k, (z0, lean) in enumerate(((0.0, 0.0), (0.006, 0.12), (-0.005, -0.10))):
                line = way - (0, 0.0003 * k)
                if name == "tape_rail" and k:
                    line = line[:4]
                n = len(line)
                v = np.vstack([np.c_[line, z + z0 + q + lean * (line[:, 0] - x)] for q in (-h, h)])
                f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
                p.add(v, f, "paper", dim(BLUETAPE, 1 - 0.05 * k), smooth=True)
                if name == "tape_rail" and not k:  # an end that did not hold, seen from behind
                    p.add(v[[3, 4, 5, 9, 10, 11]] + (0.0004, 0.0004, 0), [(1, 0, 3, 4), (2, 1, 4, 5)], "paper", dim(BLUETAPE, 0.8), smooth=True)
    with answering(a, "bolt_in", "comes", "fetched", grow=0.0004), at(p, (x, y - 0.0210, z), pitch=90):
        p.lathe([(0.0088, 0.0), (0.0088, 0.0012), (0.0064, 0.0016), (0.0066, 0.0050), (0.0052, 0.0060), (0.0030, 0.0060), (0.0028, 0.0035), (0.0004, 0.0035)], "chrome", 20, tint=NICKEL)


def near_side(a: Asset) -> None:
    """Stands on its rail against the yellow wall, six bars in; the other seven lie in the carton they came in. Whoever has left the room finds all of it in its place.
    Light is baked with it standing here: on the floor its shadow stayed when it had gone, on this wall the cot's own bars lie over it, and the carton is dark within."""
    p = a.near
    with answering(a, "side_down", "goes", "built", grow=0.0003), at(p, (-9.1150, 1.55, 0.0228), 90), at(p, pitch=-9):
        side(p, (0, 1, 2, 3, 4, 6))
    with at(p, (-7.45, 1.56, 0.0), 3):
        carton(p, 0.64, 0.24, 0.13, CARD, 0.126, flaps=(150, 112, 141, 122))
        with at(p, (0, -0.1204, 0)):
            pen = Pen(upright(-0.0006))
            for x in (-0.255, 0.255):  # what is in it, as the maker prints it: a cot, no more than its lines
                k = 0.050
                for u in (-1, 1):
                    pen.line([(x + u * k, 0.022), (x + u * k, 0.106)], 0.0030)
                for z in (0.040, 0.092):
                    pen.line([(x - k, z), (x + k, z)], 0.0026)
                for i in range(6):
                    u = x - k + 2 * k * (i + 1) / 7
                    pen.line([(u, 0.040), (u, 0.092)], 0.0014)
            layered(p, pen, srgb("#4a3420", "paper"))
        with answering(a, "bars_down", "goes", "built", grow=0.0010):
            for i, (y, z, yaw) in enumerate(((-0.062, 0.0125, 1.0), (-0.036, 0.0125, -1.5), (-0.010, 0.0125, 0.5), (0.018, 0.0125, 2.0), (0.046, 0.0125, -1.0), (-0.024, 0.0290, 3.0), (0.020, 0.0295, -4.0))):
                with at(p, (0.012 * (-1) ** i, y, z + 0.004), yaw):
                    bar(p, (-0.258, 0, 0), (0.258, 0, 0))


# --- What it takes
def muffin_tin(p: Mesh) -> None:
    """Six cups, pressed out of one sheet: screws by length, dowels, nuts, washers; one cup is empty."""
    grey, dark = srgb("#8b8a88", "metal"), srgb("#5f5c58", "metal")
    top, n = 0.031, 20
    sx, sy = 0.098, 0.096
    for i in range(6):
        cx, cy = -sx + sx * (i % 3), -sy / 2 + sy * (i // 3)
        x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
        edge, t = rim(x0, y0, x1, y1, cx, cy, top, n)
        m = len(t)
        cup = [np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.full(m, z)] for r, z in ((0.0385, top), (0.0365, top - 0.002), (0.030, 0.004), (0.028, 0.0015), (0.012, 0.001))]
        p.add(np.vstack([edge, cup[0]]), [(k, (k + 1) % m, m + (k + 1) % m, m + k) for k in range(m)], "metal", grey)
        loops(p, cup, "metal", [grey, grey, dark, dark, dark], cap=True)
    o = lambda g, z: raise_(oblong(-1.5 * sx - g, -sy - g, 1.5 * sx + g, sy + g, 0.012 + g, 4), z)
    loops(p, [o(0.013, top - 0.004), o(0.017, top - 0.002), o(0.016, top + 0.001), o(0.012, top + 0.0005), o(0.0, top)], "metal", grey)
    p.poly([(*q[:2], 0.0) for q in o(-0.02, 0)[::-1]], "metal", dark)
    rng = np.random.default_rng(5)
    brass = srgb("#b08e48", "chrome")
    for cup_, (many, long, r, tint) in enumerate(((7, 0.044, 0.0023, brass), (8, 0.032, 0.0021, PLAIN), (9, 0.020, 0.0018, brass), (0, 0, 0, PLAIN), (5, 0.030, 0.0042, None), (6, 0, 0.0062, PLAIN))):
        cx, cy = -sx + sx * (cup_ % 3), -sy / 2 + sy * (cup_ // 3)
        for k in range(many):
            q, d = rng.uniform(0, 360), rng.uniform(0, 0.012)
            g = rng.uniform(0, 6.28)
            x, y, z = cx + d * math.cos(g), cy + d * math.sin(g), 0.0022 + 0.0032 * k * 0.62
            if tint is None:  # dowels, of beech, grooved
                with at(p, (x, y, z + r), q, pitch=rng.uniform(-7, 7)):
                    p.tube([(0, -long / 2, 0), (0, -long / 2 + 0.002, 0), (0, long / 2 - 0.002, 0), (0, long / 2, 0)], [r * 0.7, r, r, r * 0.7], "oak", 10, (0.72, 0.68, 0.62, 0))
            elif long:
                u = math.radians(q)
                screw(p, x - math.cos(u) * long / 2, y - math.sin(u) * long / 2, z, q, long, r, tint, rng.uniform(-9, 12))
            else:
                with at(p, (x * 1.0 + 0.004 * k - 0.008, y, z), q, pitch=rng.uniform(-14, 14)):
                    p.lathe([(0.0028, 0.0), (r, 0.0), (r, 0.0012), (0.0028, 0.0012), (0.0028, 0.0)], "chrome", 14, tint=tint)


def instructions(p: Mesh) -> None:
    """Folded in eight and opened, twelve drawings: from two boards to a cot. A ring from a mug, a pencil's tick beside each step that is done; the seventh has a question mark."""
    w, d = 0.594, 0.42

    def lie(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, v = np.asarray(x) / w + 0.5, np.asarray(y) / d + 0.5
        z = 0.0016 + 0.0085 * (1 - np.abs(((u * 4) % 1) * 2 - 1)) ** 2 * 0 + 0.0095 * np.exp(-(((u * 4 - 2) / 0.10) ** 2)) + 0.004 * (np.exp(-(((u * 4 - 1) / 0.09) ** 2)) + np.exp(-(((u * 4 - 3) / 0.09) ** 2))) + 0.003 * np.exp(-(((v * 2 - 1) / 0.06) ** 2))
        curl = 0.03 * np.clip((u - 0.80) / 0.2, 0, 1) ** 2 * np.clip((v - 0.45) / 0.55, 0, 1)
        return np.c_[x, y, z + curl]

    us = np.unique(np.r_[np.linspace(0, 1, 13), 0.24, 0.26, 0.48, 0.5, 0.52, 0.74, 0.76, 0.85, 0.9, 0.95])
    vs = np.unique(np.r_[np.linspace(0, 1, 7), 0.48, 0.52])
    gx, gy = np.meshgrid((us - 0.5) * w, (vs - 0.5) * d)
    n = len(us)
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(vs) - 1) for i in range(n - 1)]
    v = lie(gx.ravel(), gy.ravel())
    p.add(v, f, "paper", PAGE, smooth=True)
    p.add(v - (0, 0, 0.0006), [q[::-1] for q in f], "paper", dim(PAGE, 0.8), smooth=True)
    pen, thin, told = Pen(lambda x, y: lie(x, y) + (0, 0, 0.0007)), Pen(lambda x, y: lie(x, y) + (0, 0, 0.0007)), Pen(lambda x, y: lie(x, y) + (0, 0, 0.0009))
    cw, ch = w / 4, d / 3
    for k in range(12):
        ox, oy = -w / 2 + cw * (k % 4) + 0.012, d / 2 - ch * (k // 4) - ch + 0.012
        a, b = cw - 0.024, ch - 0.024
        thin.line([(ox, oy), (ox + a, oy), (ox + a, oy + b), (ox, oy + b), (ox, oy)], 0.0008)
        pen.word(str(k + 1), ox + 0.004, oy + b - 0.017, 0.012, 0.0018, 0)
        # The cot as far as it has come, seen from a corner
        sx, sy = ox + 0.022, oy + 0.018
        t = lambda x, y, z, sx=sx, sy=sy: (sx + x * 0.052 + y * 0.026, sy + z * 0.046 + y * 0.016)
        ends = [0.0] if k == 0 else [0.0, 1.0]
        for x in ends:
            for y in (0.0, 1.0):
                pen.line([t(x, y, 0), t(x, y, 1)], 0.0013)
            for z in (0.3, 0.95):
                pen.line([t(x, 0, z), t(x, 1, z)], 0.0011)
            for y in (0.25, 0.5, 0.75):
                thin.line([t(x, y, 0.3), t(x, y, 0.95)], 0.0007)
        if k >= 2:
            for z in (0.3, 0.86) if k >= 3 else (0.3,):
                pen.line([t(0, 1, z), t(1, 1, z)], 0.0011)
            for x in np.linspace(0.1, 0.9, 8) if k >= 4 else ():
                thin.line([t(x, 1, 0.3), t(x, 1, 0.86)], 0.0007)
        if k >= 5:
            pen.line([t(0, 0, 0.3), t(1, 0, 0.3)], 0.0011)
        for x in np.linspace(0.1, 0.9, 8)[: 3 if k == 6 else 8] if k in (6, 7) or k >= 9 else ():
            thin.line([t(x, 0, 0.3), t(x, 0, 0.86)], 0.0007)
        if k >= 8:
            pen.line([t(0, 0, 0.86), t(1, 0, 0.86)], 0.0011)
        if k >= 10:
            for x in np.linspace(0.05, 0.95, 7):
                thin.line([t(x, 0.05, 0.36), t(x, 0.95, 0.36)], 0.0008)
        c = t(1.25, 0.2, 0.55)  # an arrow that explains nothing
        pen.line([c, (c[0] + 0.014, c[1] + 0.004 * (-1) ** k)], 0.0014)
        pen.line([(c[0] + 0.004, c[1] + 0.004), c, (c[0] + 0.004, c[1] - 0.004)], 0.0014)
        if k < 6:
            told.line([(ox + a - 0.018, oy + 0.012), (ox + a - 0.013, oy + 0.006), (ox + a - 0.002, oy + 0.022)], 0.0013)
    layered(p, thin, srgb("#5a5a60", "paper"), way=(0, 0, 1))
    layered(p, pen, srgb("#2a2a30", "paper"), way=(0, 0, 1))
    ox, oy = -w / 2 + cw * 2 + 0.012, d / 2 - ch * 2 + 0.012
    told.line([(ox + 0.098, oy + 0.071), (ox + 0.103, oy + 0.080), (ox + 0.112, oy + 0.078), (ox + 0.113, oy + 0.069), (ox + 0.105, oy + 0.061), (ox + 0.105, oy + 0.053)], 0.0015)
    told.line([(ox + 0.105, oy + 0.047), (ox + 0.105, oy + 0.045)], 0.0018)
    layered(p, told, BLUEPEN, way=(0, 0, 1))
    q = np.linspace(0.3, 6.1, 33)  # the mug stood here
    ring = [lie(np.array([-0.205 + r * math.cos(t)]), np.array([-0.135 + r * math.sin(t)]))[0] + (0, 0, 0.0013) for r in (0.0305, 0.0335) for t in q]
    p.add(np.array(ring), [(i, 33 + i, 33 + i + 1, i + 1) for i in range(32)], "paper", srgb("#b39a72", "paper"))


def mallet(p: Mesh) -> None:
    """Wood, with a baby's sock drawn over its head so that it leaves no mark; somebody has tied it with a rubber band. Lying along x."""
    p.tube([(-0.17, 0, 0.0145), (-0.155, 0, 0.0145), (-0.05, 0, 0.0165), (0.10, 0, 0.026)], [0.0095, 0.0135, 0.012, 0.0115], "oak", 14, (0.52, 0.50, 0.48, 0.05))
    stripes = [srgb("#e2dccb", "wool"), hue("#d2a648", "wool")]
    c = np.array([0.128, 0, 0.034])
    prof = [(-0.062, 0.010), (-0.060, 0.026), (-0.050, 0.0325), (-0.030, 0.0335), (0.0, 0.0338), (0.030, 0.0335), (0.050, 0.0325), (0.060, 0.026), (0.062, 0.010)]
    t = np.arange(24) / 24 * 2 * math.pi
    fine = np.linspace(0, len(prof) - 1, 13)
    ys, rs = np.interp(fine, range(len(prof)), [q[0] for q in prof]), np.interp(fine, range(len(prof)), [q[1] for q in prof])
    rings = [np.c_[c[0] + r * np.cos(t) * (1 + 0.02 * np.sin(5 * t + 40 * y)), np.full(24, y), c[2] + r * np.sin(t) * (1 + 0.02 * np.sin(4 * t + 55 * y))] for y, r in zip(ys, rs, strict=True)]
    for j in range(12):
        loops(p, [rings[j][::-1], rings[j + 1][::-1]], "wool", stripes[(j // 2) % 2])
    p.poly(rings[0][::1], "wool", stripes[0])
    p.poly(rings[-1][::-1], "wool", stripes[1])
    p.tube(bend([(0.125, 0.060, 0.045), (0.12, 0.082, 0.036), (0.125, 0.108, 0.018), (0.14, 0.124, 0.011)], 3), [0.024, 0.0225, 0.021, 0.0195, 0.018, 0.017, 0.0145, 0.0125, 0.0112, 0.006], "wool", 14, stripes[0])  # its toe hangs over
    p.tube([(c[0] - 0.036 * math.cos(q) * 1.0, 0.012 * math.sin(3 * q) * 0.1, c[2] + 0.0355 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 25)], 0.0012, "rubber", 5, srgb("#8a4a34", "rubber"), caps=False)


def kneeling(p: Mesh) -> None:
    """A blanket in four, two pairs of hollows in it, close together."""
    w, d, h = 0.78, 0.52, 0.034

    def top(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        x, y = (u - 0.5) * w, (v - 0.5) * d
        e = np.minimum(np.minimum(u, 1 - u) * w, np.minimum(v, 1 - v) * d)
        z = h * np.sqrt(np.clip(1 - (1 - np.clip(e / 0.022, 0, 1)) ** 2, 0, 1))
        for cx, cy, r in ((-0.25, 0.03, 0.062), (-0.11, 0.0, 0.066), (0.13, 0.05, 0.056), (0.26, 0.03, 0.055)):
            q = np.hypot((x - cx) / r, (y - cy) / (r * 1.35))
            z = z * (1 - 0.62 * np.exp(-(q**2.4))) + 0.0065 * np.exp(-(((q - 1.35) / 0.3) ** 2)) * np.clip(e / 0.03, 0, 1)
        z += 0.0016 * np.sin(x * 47 + 3 * np.sin(y * 21)) * np.clip(e / 0.03, 0, 1)
        return np.c_[x * (1 + 0.012 * np.sin(v * 9)), y * (1 + 0.016 * np.sin(u * 11)), z + 0.0012]

    grey = srgb("#8d97a0", "wool")
    ease = lambda q: q + 0.055 * np.sin(2 * math.pi * q) * -1
    p.grid(lambda u, v: top(ease(u), ease(v)), 34, 24, "wool", grey)
    for k, (z, tone) in enumerate(((0.0055, 0.72), (0.0135, 0.80), (0.0215, 0.76))):  # its folds, seen at the edge
        o = oblong(-w / 2 + 0.004, -d / 2 + 0.004, w / 2 - 0.004, d / 2 - 0.004, 0.012, 3)
        p.tube([(*q, z) for q in [*o, o[0]]], 0.0046, "wool", 6, dim(grey, tone + 0.1 * (k == 1)), caps=False)


def searching(a: Asset) -> None:
    """Small things roll. He has lifted the grille out of the warm air's hole in the floor by the wall, leant it there, and laid a flashlight before it: that is where one looks last."""
    p = a.near
    yellow, black = srgb("#d9a72a", "plastic"), srgb("#1c1c1e", "plastic")
    with at(p, (-6.835, 0.560, 0.0262), -50), at(p, pitch=90):  # its glass to the hole
        p.lathe([(0.0005, -0.115), (0.0135, -0.115), (0.0165, -0.111), (0.0168, -0.095), (0.0160, -0.093), (0.0160, 0.020), (0.0180, 0.030), (0.0250, 0.048), (0.0260, 0.052), (0.0260, 0.066), (0.0240, 0.068)], "plastic", 36, tint=yellow)
        for q in (-0.085, 0.036):
            p.lathe([(0.0169 if q < 0 else 0.0206, q), (0.0180 if q < 0 else 0.0222, q + 0.002), (0.0180 if q < 0 else 0.0240, q + 0.007), (0.0169 if q < 0 else 0.0232, q + 0.009)], "rubber", 32, tint=black)
        p.lathe([(0.0238, 0.0665), (0.0140, 0.0600), (0.0050, 0.0520)], "chrome", 32, tint=NICKEL)
        p.lathe([(0.0236, 0.0668), (0.0100, 0.0672), (0.0005, 0.0673)], "lit", 32, tint=(1.0, 0.74, 0.40, 0.55))
        p.bevel_box((-0.006, -0.0195, -0.045), (0.006, -0.0150, -0.018), 0.0015, "rubber", black)
    tin = srgb("#8a7a60", "metal")
    with on(p, "S", -7.05, Y0, 0):  # the hole, its rim, and as much of the duct as the light gets to
        w = 0.18
        x = np.linspace(-w + 0.012, w - 0.012, 11)
        lit_ = np.exp(-(((x + 0.03) / 0.10) ** 2))
        v = np.r_[np.c_[x, np.full(11, -0.228), np.full(11, 0.0012)], np.c_[x, np.full(11, -0.190), np.full(11, 0.0012)], np.c_[x, np.full(11, -0.142), np.full(11, 0.0012)]]
        c = np.r_[np.outer(0.02 + 0 * lit_, (1, 1, 1)), np.outer(0.03 + 0.05 * lit_, (1, 0.9, 0.75)), np.outer(0.05 + 0.42 * lit_, (1, 0.88, 0.70))]
        p.add(v, [(j * 11 + i, j * 11 + i + 1, (j + 1) * 11 + i + 1, (j + 1) * 11 + i) for j in range(2) for i in range(10)], "metal", np.c_[c, np.zeros(33)], smooth=True)
        for x0, y0, x1, y1 in ((-w, -0.24, w, -0.228), (-w, -0.142, w, -0.13), (-w, -0.228, -w + 0.012, -0.142), (w - 0.012, -0.228, w, -0.142)):
            p.box((x0, y0, 0), (x1, y1, 0.004), "metal", dim(tin, 0.8), skip="b")
        with at(p, (0.30, -0.030, 0.002), 0, pitch=-9), at(p, roll=2):  # and the grille, on its long edge against the wall
            soft(p, (-w, -0.0035, 0.0), (w, 0.0035, 0.11), 0.0025, "metal", tin)
            for i in range(1, 16):
                u = -w + 2 * w * i / 16
                quad(p, u - 0.004, 0.012, u + 0.004, 0.098, "metal", (0.02, 0.02, 0.02, 0), -0.0039)
    a.lamp("table", (-6.96, 0.44, 0.070), 0.030, (1, 0.62, 0.28), size=0.03, room="nursery")


def handyman(p: Mesh) -> None:
    """Everything that lies about on the boards, in the order in which it was needed."""
    with at(p, (-7.52, 0.93, 0), 6):
        kneeling(p)
    with at(p, (-6.72, 0.98, 0), -13):
        instructions(p)
    with at(p, (-7.0, 2.02, 0), 21):
        muffin_tin(p)
    with at(p, (-7.52, 2.06, 0), 172):
        screwdriver(p, "#d08a28")
    with at(p, (-6.36, 1.22, 0), -8):
        screwdriver(p, "#2f5f8a", 0.15)
    with at(p, (-8.36, 1.40, 0), 64):
        mallet(p)
    for x, y, yaw, long in ((-7.13, 1.93, 40, 0.032), (-6.30, 1.42, 40, 0.032), (-7.70, 1.98, 160, 0.044)):
        screw(p, x, y, 0.0, yaw, long, 0.0022, srgb("#b08e48", "chrome"))
    with at(p, (-6.27, 0.80, 0), 30):  # his tea, cold
        mug(p, srgb("#5d7a90", "glaze"), full=0.031, drink="#6a4526", inside=srgb("#d8d2c4", "glaze"))
    with at(p, (-8.72, 1.60, 0), 80):  # six slats, still in the paper band they came in
        for i in range(6):
            z = 0.0105 * i
            soft(p, (-0.31, -0.033 + 0.0012 * (-1) ** i, z), (0.31, 0.033 + 0.0012 * (-1) ** i, z + 0.0098), 0.003, "oak", dim(BIRCH, 0.92 + 0.03 * (i % 3)))
        for y0, y1, z0, z1 in ((-0.0355, -0.0355, 0, 0.0642), (0.0355, 0.0355, 0.0642, 0)):
            p.poly([(-0.03, y0, z0), (0.03, y0, z0), (0.03, y1, z1), (-0.03, y1, z1)], "paper", srgb("#d8d2c0", "paper"))
        level(p, -0.03, -0.0355, 0.03, 0.0355, 0.0642, "paper", srgb("#d8d2c0", "paper"))


# --- What was done long before
def moon(a: Asset, room: str) -> None:
    """A night light: a ball of milky glass, pitted with a few seas, one side turned from the light."""
    p, r, n, m = a.near, 0.072, 36, 24
    u, v = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), np.linspace(0.02, math.pi - 0.02, m + 1))
    d = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), -np.cos(v)], -1)
    dark, dip = np.zeros(u.shape), np.zeros(u.shape)
    for c, w, k in (((-0.3, -0.85, 0.42), 0.36, 0.30), ((0.35, -0.86, 0.32), 0.24, 0.26), ((0.1, -0.98, -0.15), 0.28, 0.2), ((-0.55, -0.7, -0.35), 0.2, 0.26), ((0.6, -0.65, -0.4), 0.15, 0.22), ((0.85, -0.4, 0.3), 0.3, 0.2), ((-0.95, 0.1, 0.2), 0.3, 0.25)):
        q = np.asarray(c) / np.linalg.norm(c)
        s = np.exp(-((np.arccos(np.clip(d @ q, -1, 1)) / w) ** 4))
        dark += k * s
        dip += 0.018 * s
    side_ = np.clip(0.62 - 0.55 * d[..., 0] * 0.6 - 0.35 * d[..., 1], 0.25, 1.05)
    glow_ = np.clip(side_ * (1 - dark), 0.08, 1)
    v_ = (d * (r * (1 - dip))[..., None]).reshape(-1, 3) + (0, 0, r + 0.022)
    k = n + 1
    p.add(v_, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(m) for i in range(n)], "lit", np.c_[np.ones(glow_.size), 0.66 + 0.10 * glow_.ravel(), 0.30 + 0.20 * glow_.ravel(), 0.32 * glow_.ravel()], smooth=True)
    p.lathe([(0.034, 0.0), (0.035, 0.003), (0.030, 0.010), (0.027, 0.024), (0.022, 0.030)], "plastic", 28, tint=srgb("#dcd6c6", "plastic"))
    a.lamp("table", (0.02, -0.11, r + 0.03), 0.075, (1, 0.50, 0.17), size=0.07, room=room)


def shelf(a: Asset) -> None:
    """The one thing in the room that is finished: straight ahead as one comes down the hall. Its brackets hang level; his pencil line is still under it."""
    p, z = a.near, 1.30
    with on(p, "W", X0, 3.42, z):
        soft(p, (-0.50, -0.20, 0), (0.50, 0, 0.022), 0.004, "trim", srgb("#e4e0d2", "trim"), "k")
        for x in (-0.33, 0.33):
            q = bend([(x, -0.004, -0.17), (x, -0.012, -0.15), (x, -0.03, -0.09), (x, -0.09, -0.028), (x, -0.165, -0.008)], 3)
            p.tube(q, 0.0052, "metal", 10, srgb("#d9d4c6", "metal"))
            p.bevel_box((x - 0.011, -0.004, -0.185), (x + 0.011, 0, 0.0), 0.0018, "metal", srgb("#d9d4c6", "metal"))
            p.bevel_box((x - 0.011, -0.18, -0.004), (x + 0.011, 0, 0.0), 0.0018, "metal", srgb("#d9d4c6", "metal"))
            for h in (-0.155, -0.06):
                with at(p, (x, -0.004, h), pitch=90):
                    p.lathe([(0.0042, 0), (0.0034, 0.0016), (0.0004, 0.002)], "chrome", 10, tint=NICKEL)
        quad(p, -0.56, -0.0008, 0.57, 0.0004, "paper", HARD, -0.0012)
        with at(p, (-0.27, -0.055, 0.022), 14):
            rabbit(p, srgb("#b9ab98", "wool"), 0.66, bow=hue("#d2a648", "cloth_plain"), worn=0.0, seed=4, fine=1)
        with at(p, (0.035, -0.03, 0.022), pitch=-10), at(p, (0, -0.006, 0.108)):  # one book shows its face, two wait
            hang(p, "wares", "cover_child", 0.205, 0.205, -0.008)
            p.box((-0.1025, -0.0078, -0.1025), (0.1025, 0.0, 0.1025), "paper", srgb("#28406a", "paper"), skip="f")
        x = 0.165
        for name, w, h in ((SPINES[11], 0.024, 0.20), (SPINES[14], 0.028, 0.185)):
            with at(p, (x, -0.165, 0.022)):
                volume(p, w, h, 0.135, spine_dye(name), name, "paper")
            x += w + 0.0015
        with at(p, (0.355, -0.10, 0.022)):
            moon(a, "nursery")
        with at(p, (-0.435, -0.085, 0.0225)):  # one of the pair, on since the shelf was up; the other stands by their bed
            from nineties import baby_monitor
            baby_monitor(p, listens=True)
    # Its flex: down behind the shelf's end, along the wall to the socket
    y = 3.42 + 0.355
    lead(p, "W", X0, 3.45, [(X0 + 0.030, 3.47, 0.12), (X0 + 0.018, 3.60, 0.10), (X0 + 0.012, 3.78, 0.34), (X0 + 0.010, 3.955, 0.80), (X0 + 0.010, 3.965, 1.16), (X0 + 0.030, 3.945, 1.315), (X0 + 0.060, 3.89, 1.328), (X0 + 0.10, y + 0.034, 1.3305)], lower=False)


def crane(p: Mesh, k: float, tint: Tint, back: Tint) -> None:
    """Folded from a square of paper: a body, two wings, a neck with its beak, a tail. Hangs from its back at the origin."""
    v = np.array([(0, 0, 0), (0, -0.20, -0.42), (0, 0.20, -0.42), (0, 0, -0.62), (0.98, -0.08, 0.30), (-0.98, -0.08, 0.30), (0.62, 0.14, 0.02), (-0.62, 0.14, 0.02), (0, -0.78, 0.36), (0, -0.98, 0.10), (0.022, -0.74, 0.22), (-0.022, -0.74, 0.22), (0, 0.98, 0.42)]) * k
    f = [(0, 6, 4), (0, 4, 1), (1, 4, 6), (0, 5, 7), (0, 1, 5), (1, 7, 5), (0, 2, 6), (0, 7, 2), (1, 6, 3), (1, 3, 7), (2, 3, 6), (2, 7, 3), (1, 10, 8), (1, 8, 11), (3, 11, 8), (3, 8, 10), (8, 10, 9), (8, 9, 11), (2, 12, 3), (2, 3, 12)]
    hue = [tint if i not in (2, 5, 10, 11) else back for i in range(len(f))]
    for q, t in zip(f, hue, strict=True):
        c = v[list(q)]
        out = np.cross(c[1] - c[0], c[2] - c[0])
        out /= max(float(np.linalg.norm(out)), 1e-12)
        p.add(c + out * 0.0004, [(0, 1, 2)], "paper", t)
        p.add(c - out * 0.0004, [(2, 1, 0)], "paper", dim(t, 0.92))


def mobile(p: Mesh, x: float, y: float) -> None:
    """Seven paper cranes on two sticks and a ring of thread, folded at the kitchen table; hung first of all, over a place where no bed is yet."""
    z, thread = 2.10, srgb("#d8d2c0", "cloth_plain")
    line = lambda a, b: p.tube([a, b], 0.0006, "cloth_plain", 4, thread, caps=False)
    line((x, y, CEIL), (x, y, z))
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.0095, 0), (0.009, 0.003), (0.0025, 0.004), (0.0024, 0.012)], "chrome", 12)
    papers = ("#e2c470", "#d9d4c6", "#8fa9b8", "#dca83c", "#c9d2d2", "#d8a48c", "#e6dcb8")
    spots = []
    for k, yaw in enumerate((20, 108)):
        c, s, tip = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.012 * (-1) ** k
        a, b = np.array([x - 0.25 * c, y - 0.25 * s, z - tip + 0.007 * k]), np.array([x + 0.25 * c, y + 0.25 * s, z + tip + 0.007 * k])
        p.tube([a, (a + b) / 2, b], [0.0034, 0.0042, 0.0034], "oak", 9, BIRCH)
        spots += [(a + (b - a) * 0.03, 0.20 + 0.09 * k), (a + (b - a) * 0.97, 0.31 - 0.07 * k), (a + (b - a) * 0.27, 0.36 + 0.05 * k)]
    spots.append((np.array([x, y, z]), 0.24))
    for i, (q, drop) in enumerate(spots):
        line(q, q - (0, 0, drop))
        t = hue(papers[i], "paper")
        with at(p, q - (0, 0, drop), 47 * i + 13, pitch=4 * math.sin(i * 2)):
            crane(p, 0.062 if i % 3 else 0.070, t, dim(t, 0.82))


def ladder(a: Asset) -> None:
    """A step ladder of aluminium, folded and leant where the roller stopped, yellow on two of its steps."""
    p = a.near
    alu = srgb("#a9aaa8", "metal")
    with on(p, "N", -7.60, FRONT), at(p, (0, -0.30, 0), 0, pitch=-9.6):
        w0, w1, h = 0.215, 0.165, 1.62
        wide = lambda z: w0 + (w1 - w0) * z / h
        for s in (-1, 1):
            for y0, d in ((-0.052, 0.050), (0.002, 0.026)):
                v = [(s * (wide(z) + e), y, z) for z in (0.018, h) for e, y in ((-0.011, y0), (0.011, y0), (0.011, y0 + d), (-0.011, y0 + d))]
                f = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
                p.add(np.array(v), f if s > 0 else [q[::-1] for q in f], "metal", alu)
            p.bevel_box((s * w0 - 0.017, -0.057, 0.0), (s * w0 + 0.017, 0.032, 0.034), 0.004, "rubber", srgb("#2a2a2c", "rubber"))
        for i in range(5):
            z = 0.29 * (i + 1)
            u = wide(z) - 0.011
            p.bevel_box((-u, -0.078, z - 0.018), (u, 0.0, z), 0.0025, "metal", dim(alu, 1.05))
            for q in np.linspace(-0.07, -0.012, 6):  # grooves underfoot
                p.box((-u + 0.01, q - 0.0016, z), (u - 0.01, q + 0.0016, z + 0.0014), "metal", dim(alu, 0.7), skip="b")
            if i in (1, 2):
                rng = np.random.default_rng(i)
                for _ in range(9):
                    c, r = (rng.uniform(-u + 0.02, u - 0.02), rng.uniform(-0.07, -0.01)), rng.uniform(0.0025, 0.009)
                    p.poly([(c[0] + r * math.cos(t), c[1] + r * 0.8 * math.sin(t), z + 0.0019) for t in np.arange(12) / 12 * 2 * math.pi], "enamel", PAINT)
        p.bevel_box((-w1 - 0.02, -0.12, h - 0.002), (w1 + 0.02, 0.05, h + 0.022), 0.005, "plastic", srgb("#9a2c24", "plastic"))
        a.solid_box(-0.24, -0.12, 0.24, 0.12)


def tray(p: Mesh) -> None:
    """The roller lies in its tray where it was put down, half in the yellow. On newspaper."""
    newsprint(p, 0.74, 0.54, 3)
    grey, wet = srgb("#8e8e8c", "metal"), PAINT
    x, y0, y1 = 0.135, -0.18, 0.19
    prof = [(y0, 0.066), (y0 + 0.006, 0.064), (y0 + 0.012, 0.010), (y0 + 0.024, 0.0045), (y0 + 0.13, 0.0045), (y0 + 0.155, 0.011), (y1 - 0.01, 0.060), (y1, 0.063)]
    n = len(prof)
    p.add(np.array([(s * x, y, z + 0.003) for s in (-1, 1) for y, z in prof]), [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], "metal", grey)
    p.add(np.array([(s * x, y, z + 0.0015) for s in (-1, 1) for y, z in prof]), [(i + 1, n + i + 1, n + i, i) for i in range(n - 1)], "metal", dim(grey, 0.8))
    for s in (-1, 1):
        o = [(s * x, y, z + 0.003) for y, z in prof]
        cap = [*o, (s * x, y1, 0.066), (s * x, y0, 0.069)]
        p.poly(cap[::s], "metal", grey)
        p.poly([(q[0] + s * 0.0012, *q[1:]) for q in cap][::-s], "metal", dim(grey, 0.85))
        p.tube([(s * x, y0, 0.069), (s * x, y1, 0.066)], 0.0032, "metal", 8, grey)
        p.tube([(s * (x - 0.012), y1 - 0.02, 0.058), (s * (x - 0.012), y1 + 0.004, 0.002)], 0.0035, "metal", 8, grey)
    p.tube([(-x, y0, 0.069), (x, y0, 0.069)], 0.0032, "metal", 8, grey)
    p.tube([(-x, y1, 0.066), (x, y1, 0.066)], 0.0032, "metal", 8, grey)
    for i in range(6):  # ribs to roll it out on
        y = y0 + 0.165 + 0.029 * i
        z = float(np.interp(y, *np.array(prof).T)) + 0.003
        p.box((-x + 0.02, y, z), (x - 0.02, y + 0.006, z + 0.0035), "enamel", wet if i < 4 else dim(grey, 1.1), skip="b")
    level(p, -x + 0.001, y0 + 0.0135, x - 0.001, y0 + 0.158, 0.0165, "enamel", wet)
    q = np.linspace(-1, 1, 15)  # a smear up the slope
    top = np.interp(q, (-1, -0.7, -0.2, 0.3, 0.8, 1), (0.30, 0.325, 0.31, 0.33, 0.30, 0.285)) + y0
    zz = lambda y: np.interp(y, *np.array(prof).T) + 0.0042
    lo = np.full(15, y0 + 0.155)
    p.add(np.r_[np.c_[q * (x - 0.014), lo, zz(lo)], np.c_[q * (x - 0.014), top, zz(top)]], [(i, i + 1, 16 + i, 15 + i) for i in range(14)], "enamel", wet)
    with at(p, (0.0, -0.045, 0.040), 7):
        t = np.arange(29) / 28 * 2 * math.pi
        own = np.random.default_rng(2)
        xs = np.linspace(-0.112, 0.112, 9)
        v = np.vstack([np.c_[np.full(29, u), (0.0235 + 0.0012 * np.sin(9 * t + u * 90)) * np.cos(t) * (0.9 if abs(u) > 0.111 else 1), (0.0235 + 0.0012 * np.sin(11 * t + u * 70)) * np.sin(t) * (0.9 if abs(u) > 0.111 else 1)] for u in xs])
        ink = np.clip(np.outer(own.uniform(0.86, 1.08, len(v)), srgb("#dcb95c", "wool")[:3]), 0, 1)
        p.add(v, [(j * 29 + i + 1, j * 29 + i, (j + 1) * 29 + i, (j + 1) * 29 + i + 1)[::-1] for j in range(8) for i in range(28)], "wool", np.c_[ink, np.zeros(len(ink))], smooth=True)
        for s in (-1, 1):
            p.poly([(s * 0.1125, 0.021 * math.cos(q_), 0.021 * math.sin(q_)) for q_ in np.arange(20) / 20 * 2 * math.pi][::s], "plastic", srgb("#2f6a4c", "plastic"))
        p.tube(bend([(0.113, 0, 0), (0.135, 0, 0.0), (0.140, -0.012, 0.004), (0.140, -0.10, 0.040), (0.125, -0.118, 0.046), (0.02, -0.135, 0.050), (0.0, -0.152, 0.052)], 3), 0.0033, "chrome", 10, caps=False)
        with at(p, (0, -0.150, 0.0515), pitch=-6):
            p.tube([(0, 0, 0), (0, -0.008, 0), (0, -0.05, 0.0), (0, -0.10, 0), (0, -0.128, 0), (0, -0.134, 0)], [0.009, 0.0125, 0.0145, 0.0125, 0.0148, 0.010], "plastic", 18, srgb("#2f6a4c", "plastic"))


def small_chair(p: Mesh) -> None:
    """Out of the attic, two children older than anybody remembers; sanded and painted this afternoon. Seat 0.27 over the floor."""
    c, mat = PAINT, "enamel"
    seat = lambda g, z: np.c_[np.array([(x * (1 - g), y * (1 - g)) for x, y in oblong(-0.140, -0.135, 0.140, 0.125, (0.045, 0.030, 0.030, 0.045), 5)]), np.full(24, z)]
    loops(p, [seat(0.05, 0.254), seat(0.0, 0.259), seat(0.0, 0.268), seat(0.03, 0.273), seat(0.12, 0.2725), seat(0.35, 0.2685), seat(0.7, 0.267)], mat, c, cap=True, first=True)
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        foot = np.array([sx * 0.128, sy * 0.122 + 0.006, 0.001])
        top = np.array([sx * 0.095, sy * 0.090, 0.257])
        s = np.array([0, 0.04, 0.3, 0.42, 0.46, 0.5, 0.75, 1.0])
        p.tube(foot + (top - foot) * s[:, None], [0.0085, 0.0095, 0.0125, 0.0105, 0.0145, 0.0105, 0.0128, 0.0105], mat, 14, c)
    for (a, b), z in ((((-0.117, -0.108), (0.117, -0.108)), 0.10), (((-0.119, 0.118), (0.119, 0.118)), 0.115), (((-0.117, -0.11), (-0.117, 0.118)), 0.135), (((0.117, -0.11), (0.117, 0.118)), 0.135)):
        p.tube([(*a, z), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z), (*b, z)], [0.0065, 0.0085, 0.0065], mat, 12, c, caps=False)
    for x in (-0.108, 0.108):
        p.tube([(x, 0.105, 0.262), (x * 1.03, 0.125, 0.42), (x * 1.08, 0.150, 0.560)], [0.0105, 0.0115, 0.0085], mat, 14, c)
    for x in (-0.052, 0.0, 0.052):
        p.tube([(x, 0.106, 0.262), (x, 0.128, 0.40), (x * 1.02, 0.148, 0.525)], [0.0065, 0.0082, 0.0062], mat, 12, c, caps=False)
    n = 16
    u = np.linspace(-1, 1, n + 1)
    prof = [(-0.0085, -0.026), (0.0085, -0.026), (0.0105, 0.0), (0.0075, 0.026), (0.0, 0.031), (-0.0075, 0.026), (-0.0105, 0.0)]
    rail = [np.array([(q * 0.137, 0.150 + 0.016 * (1 - q * q) + a, 0.535 + 0.030 * (1 - q * q) + b * (1 - 0.35 * abs(q) ** 6)) for a, b in prof]) for q in u]
    loops(p, rail, mat, c, cap=True, first=True)


def drying(p: Mesh) -> None:
    with at(p, (-6.12, 0.0, 0)):
        pass
    with at(p, (-5.94, 1.92, 0), 5):
        newsprint(p, 0.76, 0.58, 9)
        with at(p, (-0.10, 0.02, 0.003), 27):
            small_chair(p)
        with at(p, (0.24, -0.12, 0.002)):
            paint_tin(p)
        with at(p, (0.245, -0.12, 0.193), 200):  # the brush, across the tin
            brush(p)
        for x, y, r in ((0.10, -0.20, 0.006), (0.135, -0.16, 0.003), (-0.22, -0.17, 0.004), (0.02, 0.21, 0.005)):
            disc(p, (x, y, 0.0045), r, "enamel", PAINT, 14)


def brush(p: Mesh) -> None:
    """Two inches wide, along x, lying on its flat."""
    beech: Tint = (0.60, 0.55, 0.49, 0.05)
    s = lambda x, w, h: np.c_[np.full(16, x), oblong(-w, 0.009 - h, w, 0.009 + h, min(w, h) * 0.98, 3)]
    loops(p, [s(x, w, h) for x, w, h in ((-0.155, 0.005, 0.0035), (-0.150, 0.0085, 0.005), (-0.12, 0.0098, 0.0058), (-0.075, 0.0078, 0.0058), (-0.04, 0.016, 0.0070), (-0.025, 0.0245, 0.0072))], "oak", beech, cap=True, first=True)
    loops(p, [s(x, w, h) for x, w, h in ((-0.027, 0.0255, 0.0082), (0.018, 0.0258, 0.0082), (0.019, 0.0245, 0.0072))], "chrome", srgb("#b08e48", "chrome"), smooth=False)
    loops(p, [s(x, w, h) for x, w, h in ((0.018, 0.0245, 0.0072), (0.045, 0.0250, 0.0070), (0.066, 0.0235, 0.0045), (0.076, 0.0215, 0.0018))], "enamel", [srgb("#8a744c", "enamel"), dim(PAINT, 0.95), PAINT, PAINT], cap=True)


def small_mattress(a: Asset) -> None:
    """Leaning on the wall in its plastic, blue ticking, buttons; the plastic draws tight over its corners and catches the bulb."""
    p = a.near
    with on(p, "E", -5.55, 2.93), at(p, (0, -0.186, 0.006), 0, pitch=-6.2):
        w, h, d = 0.30, 1.20, 0.05
        n, m = 28, 38
        for s in (1,):  # its back is to the wall
            def face(u: np.ndarray, v: np.ndarray, s: int = s) -> np.ndarray:
                x, z = (u - 0.5) * 2 * w * s, v * h
                e = np.minimum(np.minimum(u, 1 - u) * 2 * w, np.minimum(v, 1 - v) * h)
                out = d * np.sqrt(np.clip(1 - (1 - np.clip(e / 0.05, 0, 1)) ** 2, 0, 1)) + 0.004 * np.sin(z * 19 + x * 7) * np.sin(x * 23) * np.clip(e / 0.05, 0, 1)
                for i in range(2):
                    for j in range(4):
                        out = out - 0.016 * np.exp(-((np.hypot(x - (-0.13 + 0.26 * i), z - (0.18 + 0.28 * j)) / 0.03) ** 2))
                return np.c_[x, -s * out, z]

            first = len(p.faces)
            ease = lambda q: 0.5 - 0.5 * np.cos(math.pi * q) * (1.0 + 0.0 * q)
            p.grid(lambda u, v, face=face, ease=ease: face(0.35 * u + 0.65 * ease(u), 0.35 * v + 0.65 * ease(v)), n, m, "cloth_plain", srgb("#cfd3d2", "cloth_plain"))
            for i in range(first, len(p.faces)):  # ticking
                p.tints[i] = np.tile(np.array(srgb("#a9b8c4" if ((i - first) % n) % 4 == 1 else "#cfccc0", "cloth_plain")), (4, 1))
            for i in range(2):
                for j in range(4):
                    with at(p, (-0.13 + 0.26 * i, -s * (d - 0.0145), 0.18 + 0.28 * j), pitch=90 * s):
                        p.lathe([(0.0085, 0.0), (0.007, 0.004), (0.0005, 0.0055)], "cloth_plain", 12, tint=srgb("#7f98ad", "cloth_plain"))
        film(p, lambda u, v: np.c_[(u - 0.5) * 2 * (w - 0.004), -d - 0.004 - 0.0035 * np.sin(v * 31 + 5 * np.sin(u * 4)) * np.sin(u * 13 + v * 6) - 0.002 * np.sin(u * 40 + v * 23), 0.01 + v * (h - 0.02)], 18, 26)
        shine = srgb("#d8dde0", "glaze")  # the plastic: seen only where it is gathered and where it folds
        for (x0, z0), (x1, z1) in (((-w, 0.02), (-w, h - 0.02)), ((w, 0.02), (w, h - 0.02)), ((-w + 0.02, h), (w - 0.02, h)), ((-w + 0.02, 0.004), (w - 0.02, 0.004))):
            p.tube([(x0, 0, z0), (x1, 0, z1)], 0.0022, "glaze", 6, shine, caps=False)
        rng = np.random.default_rng(8)
        for sx, sz in ((-1, 0), (1, 0), (-1, 1), (1, 1)):
            for k in range(4):
                g = math.radians(18 + 20 * k)
                long = rng.uniform(0.06, 0.13)
                c = np.array([sx * (w - 0.012), sz * h + (0.012 if sz == 0 else -0.012)])
                e = c + np.array([-sx * math.cos(g), (1 if sz == 0 else -1) * math.sin(g)]) * long
                p.tube([(c[0], -0.020, c[1]), ((c[0] + e[0]) / 2, -d - 0.0015, (c[1] + e[1]) / 2), (e[0], -d - 0.0008, e[1])], [0.0004, 0.0013, 0.0002], "glaze", 4, shine, caps=False)
        a.solid_box(-w, -0.05, w, 0.12)


def names(p: Mesh) -> None:
    """On the wall beside the door: a list, most of it struck out by one of them or by the other."""
    with on(p, "E", -5.55, 1.86, 1.50), at(p, roll=-2.2):
        w, h = 0.216, 0.279
        curl = lambda x, z: -0.0014 - 0.018 * np.clip((-z - h * 0.28) / (h * 0.22), 0, 1) ** 2
        p.grid(lambda u, v: np.c_[(u - 0.5) * w, curl((u - 0.5) * w, (v - 0.5) * h), (v - 0.5) * h], 4, 10, "paper", PAGE)
        rule = Pen(lambda x, z: np.c_[x, curl(x, z) - 0.0004, z])
        for i in range(17):
            z = h * 0.40 - 0.0148 * i
            rule.line([(-w / 2 + 0.002, z), (w / 2 - 0.002, z)], 0.0005)
        rule.into(p, srgb("#a9bccb", "paper"))
        pen, other = Pen(lambda x, z: np.c_[x, curl(x, z) - 0.0008, z]), Pen(lambda x, z: np.c_[x, curl(x, z) - 0.0010, z])
        for i, (text, struck) in enumerate((("WALTER", 1), ("ROSE", 2), ("DEAN", 1), ("IRIS", 0), ("GORDON", 3), ("FAYE", 1), ("HUGH", 2), ("EDITH", 1), ("OSCAR", 0), ("PEARL", 2), ("MOM'S IDEA", 3), ("NORA", 0))):
            z = h * 0.40 - 0.0148 * (i + 1) - (0.0148 if i > 5 else 0) + 0.0015
            x = -w / 2 + 0.026
            e = (pen if i % 3 else other).word(text, x, z, 0.0105, 0.0011, 0.24 if i % 3 else 0.03, i)
            if struck & 1:
                pen.line([(x - 0.004, z + 0.004), (e, z + 0.0062)], 0.0012)
            if struck & 2:
                other.line([(x - 0.003, z + 0.0065), (e + 0.002, z + 0.0038)], 0.0016)
        for t in np.linspace(0, 6.6, 22):  # and round the last one a ring, twice
            z = h * 0.40 - 0.0148 * 13 + 0.007
            f = lambda q, z=z: (-w / 2 + 0.043 + (0.028 + 0.0006 * q) * math.cos(q), z + (0.0098 + 0.0003 * q) * math.sin(q))
            pen.line([f(t), f(t + 0.32)], 0.0012)
        layered(p, pen, BLUEPEN)
        layered(p, other, BLACKPEN)
        for s in (-1, 1):
            with at(p, (s * w * 0.36, -0.0022, h / 2 - 0.004), roll=s * 21 + 90):
                quad(p, -0.021, -0.012, 0.021, 0.012, "paper", BLUETAPE, -0.0004)


def bulb(a: Asset) -> None:
    """Where the glass bowl was: a plate, two feet of cord, a porcelain socket, a hundred watts; low enough to throw the cot's bars up the wall. The bowl waits on the floor, its screws in it."""
    p, x, y, z = a.near, -7.02, 1.92, 1.965
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.066, 0), (0.064, 0.010), (0.034, 0.016), (0.012, 0.022), (0.006, 0.034)], "metal", 28, tint=srgb("#a08a58", "metal"))
    p.tube(bend([(x, y, CEIL - 0.03), (x + 0.006, y + 0.003, CEIL - 0.18), (x + 0.002, y - 0.003, CEIL - 0.34), (x, y, z - 0.002)], 4), 0.0031, "cloth_plain", 8, srgb("#c9c0a8", "cloth_plain"), caps=False)
    socket_lamp(a, x, y, z, 0.42, "nursery")
    with at(p, (-9.0, 0.44, 0.0)):
        p.lathe([(0.012, 0.0008), (0.05, 0.002), (0.105, 0.013), (0.147, 0.034), (0.16, 0.050), (0.158, 0.054), (0.144, 0.037), (0.10, 0.017), (0.05, 0.006), (0.0005, 0.005)], "glaze", 36, tint=(0.64, 0.63, 0.58, 0))
        for i, q in enumerate((0.4, 2.0)):
            with at(p, (0.03 * math.cos(q), 0.03 * math.sin(q), 0.007), 50 * i):
                p.lathe([(0.0065, 0.0), (0.0065, 0.006), (0.0025, 0.007), (0.0025, 0.013)], "metal", 12, tint=srgb("#a08a58", "metal"))


def tapes(p: Mesh) -> None:
    """Round the door that nobody painted: blue tape on the wall beside its casing, all the way up, over and down."""
    from coplan import HOLES
    h = HOLES["nursery"]
    for x, s in ((h.hi, 1), (h.lo, -1)):
        side_ = "W" if s > 0 else "E"
        with on(p, side_, x, (h.a + h.b) / 2):
            w = (h.b - h.a) / 2 + 0.057 + 0.002
            quad(p, -w - 0.016, 0.08, -w, h.z1 + 0.059, "paper", BLUETAPE, -0.0012)
            quad(p, w, 0.08, w + 0.016, h.z1 + 0.059, "paper", BLUETAPE, -0.0012)
            quad(p, -w - 0.02, h.z1 + 0.059, w + 0.02, h.z1 + 0.083, "paper", dim(BLUETAPE, 1.06), -0.0014)


def nursery(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    cot(a)
    near_side(a)
    handyman(p)
    searching(a)
    a.deed("cot", (-8.9, 0.3, -5.7, 4.0))
    for box in ((-0.9, 0.3, 6.6, 3.1), (-8.4, 4.5, -4.4, 7.5), (-4.1, 4.4, -2.7, 7.5), (-4.6, 0.3, -1.2, 3.0), (0.7, 4.4, 6.6, 7.5)):  # wherever the cot is out of sight
        a.deed("built", box, after="cot")
    shelf(a)
    mobile(p, -8.42, 0.98)
    ladder(a)
    with at(p, (-6.93, 3.62, 0), -18):
        tray(p)
    drying(p)
    small_mattress(a)
    names(p)
    bulb(a)
    tapes(p)
    woven(p, first)
    a.sound("creak", (-6.4, 2.6, 0.02))


__all__ = ["HARD", "Y0", "ball", "hers", "lying_flat", "nursery", "upright"]
