"""The street as he built it, one to a hundred and ten, all of it true: the oval road, the pond, thirteen houses in their colours, trees of bottle brush. Its places are read from plan/plan.json, so it stays true when the street changes.
In every house a grain-of-wheat bulb; the page lights each with the mains of the house it stands for."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from caplan import LEFT
from casmall import hers
from kit import ROOT, Asset, Mesh, Tint, srgb
from shell import lay
from small import cable
from things import at, level, quad

SCALE = 1 / 110
MIDDLE = (-0.80, 4.715)
"""Of the park, in the plan of the house."""
TABLE = (LEFT + 0.03, 4.13, 0.02, 5.27)
HIGH = 0.72
"""The board's upper side."""


class Little(NamedTuple):
    body: tuple[float, float, float, float]
    """left, front, right, back of the walls, in the lot's own metres (y away from the street)"""
    eave: float
    pitch: float
    walls: str
    kind: str = "gable"
    """gable: the ridge runs along the front; front: across it; hip"""
    wing: tuple[float, float, float, float, float, float, str] | None = None
    """a garage or a half: left, front, right, back, eave, pitch, kind"""
    chimney: tuple[float, float, float] | None = None
    windows: tuple[tuple[float, float], ...] = ()
    """middles of the lit windows of the front: x, z"""
    door: float = 0.0


ONE, TWO = 1.45, 4.6
HOUSES: dict[str, Little] = {
    "show": Little((-7.4, 0, 7.9, 8.2), 5.0, 0.36, "#d9ceb4", chimney=(-7.1, 4.0, 7.6), windows=((-5.4, 3.9), (-3.1, 3.9), (2.6, 3.9), (5.6, 3.9), (-4.4, 1.3))),
    "couple": Little((-9.4, 0, 6.9, 7.8), 3.1, 0.30, "#b08f68", "hip", (6.9, 0.6, 10.2, 6.8, 2.9, 0.24, "hip"), (5.7, 4.4, 5.7), ((-7.0, 1.9), (-3.3, 1.9), (4.0, 1.8))),
    "icicles": Little((-7.0, 0, 4.6, 8.4), 5.9, 0.62, "#cdbd9e", wing=(4.6, -1.0, 10.0, 5.3, 3.0, 0.5, "gable"), windows=((-4.6, 1.8), (-4.6, 4.6), (3.2, 4.6), (3.2, 1.8), (0.0, 4.8))),
    "dark": Little((-7.0, 0, 7.9, 7.4), 2.95, 0.32, "#a0a298", chimney=(0.0, 5.3, 4.9), windows=((-5.4, 1.8), (-2.6, 1.7), (2.7, 1.9))),
    "candles": Little((-6.4, 0, 6.6, 8.0), 6.05, 0.52, "#afbcc3", wing=(6.6, 1.4, 10.1, 7.5, 3.0, 0.52, "gable"), chimney=(-5.8, 4.0, 9.3), windows=((-5.05, 2.1), (-2.55, 2.1), (2.75, 2.1), (5.25, 2.1), (-5.05, 4.9), (-2.55, 4.9), (0.1, 4.9), (2.75, 4.9), (5.25, 4.9))),
    "kids": Little((0.4, 0, 8.6, 8.0), 3.1, 0.34, "#dccf9f", wing=(-7.2, -0.35, 0.4, 8.0, 5.0, 0.36, "front"), chimney=(0.8, 5.0, 6.6), windows=((3.6, 1.9), (6.6, 1.9), (-5.2, 3.9), (-2.0, 3.9), (-3.6, 1.4))),
    "blue": Little((-4.9, 0, 4.8, 7.3), 3.05, 0.95, "#b9bcb8", wing=(5.85, 2.0, 8.95, 7.4, 2.6, 0.6, "front"), chimney=(0.55, 3.65, 7.5), windows=((-3.5, 1.8), (-1.65, 1.8), (2.65, 1.8))),
    "engineer": Little((-3.9, 0, 8.6, 8.2), 5.9, 0.50, "#c6bfae", wing=(-9.45, -1.2, -3.85, 6.0, 3.0, 0.55, "front"), chimney=(8.8, 4.3, 9.1), windows=((2.2, 1.9), (6.0, 1.9), (-1.8, 4.7), (2.4, 4.7), (6.4, 4.7))),
    "party": Little((-10.2, 0, 9.4, 7.8), 2.95, 0.29, "#8c4a3c", chimney=(3.95, 4.2, 5.4), windows=((-3.6, 1.7), (3.4, 1.7), (7.0, 1.7))),
    "grandmother": Little((-4.7, 0, 5.1, 7.3), 3.05, 0.92, "#e6e3d8", wing=(-9.05, 2.6, -6.15, 7.8, 2.6, 0.62, "front"), chimney=(5.3, 3.6, 7.7), windows=((-3.4, 1.9), (-1.5, 1.9), (2.9, 1.8))),
    "den": Little((-7.4, 0, 3.0, 8.0), 4.35, 0.36, "#8c7a60", wing=(3.0, 0.5, 8.6, 6.7, 3.0, 0.36, "gable"), chimney=(-7.6, 3.5, 7.2), windows=((-5.0, 3.4), (-1.0, 3.4), (-5.0, 1.0))),
    "dinner": Little((-6.7, 0, 7.0, 8.4), 6.3, 0.55, "#8a4636", "hip", chimney=(-5.4, 4.4, 9.4), windows=((-5.0, 2.1), (-2.6, 2.1), (2.9, 2.1), (5.3, 2.1), (-5.0, 5.0), (-2.6, 5.0), (0.1, 5.0), (2.9, 5.0), (5.3, 5.0))),
    "ladder": Little((-9.4, 0, 4.4, 7.4), 2.95, 0.33, "#b7c0a6", wing=(4.4, -1.1, 9.8, 7.1, 2.9, 0.48, "front"), chimney=(-2.2, 5.3, 5.3), windows=((-6.4, 1.7), (-2.8, 1.8), (2.4, 1.8))),
}


def plan() -> dict:
    return json.loads((ROOT / "plan/plan.json").read_text())


def spot(x: float, z: float) -> tuple[float, float]:
    """A place of the street on the table: whoever stands before it has the retired teachers' own side nearest."""
    return MIDDLE[0] - x * SCALE, MIDDLE[1] + z * SCALE


def bulbs() -> list[dict]:
    """Where each house's light is, in the plan (x, y) and over the floor, and how the house is turned (degrees)."""
    out = []
    for q in plan()["lots"]:
        h = HOUSES[q["name"]]
        x, y = spot(q["x"], q["z"])
        yaw = math.degrees(q["yaw"]) + 180
        mx, my = (h.body[0] + h.body[2]) / 2 * SCALE, (h.body[1] + h.body[3]) / 2 * SCALE
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        out.append({"house": q["name"], "at": [round(x + mx * c - my * s, 4), round(y + mx * s + my * c, 4), round(HIGH + 0.010 + min(h.eave, 3.2) * SCALE * 0.5, 4)], "yaw": round(yaw, 1), "size": [round((h.body[2] - h.body[0]) * SCALE, 4), round((h.body[3] - h.body[1]) * SCALE, 4), round(h.eave * SCALE, 4)]})
    return out


def roof_on(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, pitch: float, kind: str, tint: Tint, over: float = 0.45) -> None:
    """Card, painted white with a little sand in it: snow."""
    a, b, c, d = x0 - over, y0 - over, x1 + over, y1 + over
    z0 = z - over * pitch
    if kind == "gable":
        m = (b + d) / 2
        top = z0 + (m - b) * pitch
        f = [[(a, b, z0), (c, b, z0), (c, m, top), (a, m, top)], [(c, d, z0), (a, d, z0), (a, m, top), (c, m, top)]]
        g = [[(x0, y1, z), (x0, y0, z), (x0, m, z + (m - y0) * pitch)], [(x1, y0, z), (x1, y1, z), (x1, m, z + (m - y0) * pitch)]]
        edge = [[(a, b, z0), (a, m, top)], [(a, m, top), (a, d, z0)], [(c, m, top), (c, b, z0)], [(c, d, z0), (c, m, top)], [(c, b, z0), (a, b, z0)], [(a, d, z0), (c, d, z0)]]
    elif kind == "front":
        m = (a + c) / 2
        top = z0 + (m - a) * pitch
        f = [[(a, d, z0), (a, b, z0), (m, b, top), (m, d, top)], [(c, b, z0), (c, d, z0), (m, d, top), (m, b, top)]]
        g = [[(x0, y0, z), (x1, y0, z), (m, y0, z + (m - x0) * pitch)], [(x1, y1, z), (x0, y1, z), (m, y1, z + (m - x0) * pitch)]]
        edge = [[(m, b, top), (a, b, z0)], [(c, b, z0), (m, b, top)], [(a, d, z0), (m, d, top)], [(m, d, top), (c, d, z0)], [(a, b, z0), (a, d, z0)], [(c, d, z0), (c, b, z0)]]
    else:
        m, r = (b + d) / 2, (d - b) / 2
        top = z0 + r * pitch
        f = [[(a, b, z0), (c, b, z0), (c - r, m, top), (a + r, m, top)], [(c, d, z0), (a, d, z0), (a + r, m, top), (c - r, m, top)], [(a, d, z0), (a, b, z0), (a + r, m, top)], [(c, b, z0), (c, d, z0), (c - r, m, top)]]
        g, edge = [], [[(c, b, z0), (a, b, z0)], [(a, d, z0), (c, d, z0)], [(a, b, z0), (a, d, z0)], [(c, d, z0), (c, b, z0)]]
    for q in f:
        p.poly(q, "trim", (0.60, 0.61, 0.62, 0))
    for q in g:
        p.poly(q, "paint", tint)
    for u, v in edge:  # as thick as card is
        t = 0.16
        p.poly([u, v, (v[0], v[1], v[2] - t), (u[0], u[1], u[2] - t)][::-1], "trim", (0.52, 0.52, 0.52, 0))
    p.poly([(a, d, z0 - 0.1), (c, d, z0 - 0.1), (c, b, z0 - 0.1), (a, b, z0 - 0.1)], "trim", (0.4, 0.4, 0.4, 0))


def little(p: Mesh, h: Little) -> None:
    """One house in the lot's own metres: walls of card with the windows cut out, so that the bulb within shows."""
    tint = srgb(h.walls, "paint")
    x0, y0, x1, y1 = h.body
    lit = [(x - 0.55, z - 0.62, x + 0.55, z + 0.62) for x, z in h.windows if x0 < x < x1]
    door = (h.door - 0.45, 0.1, h.door + 0.45, 2.3)
    skin = [(-1e9, -1e9, 1e9, 1e9, "paint", tint)]
    with at(p, (0, y0, 0)):
        lay(p, 0, [(x0, h.eave), (x1, h.eave)], lit, skin)
        if x0 < h.door < x1:
            quad(p, *door, "paint", srgb("#4a2620", "paint"), -0.04)
        for a, b, c, d in lit:  # a bar across each
            quad(p, a, (b + d) / 2 - 0.06, c, (b + d) / 2 + 0.06, "trim", y=0.02)
            quad(p, (a + c) / 2 - 0.05, b, (a + c) / 2 + 0.05, d, "trim", y=0.03)
    p.poly([(x1, y0, 0), (x1, y1, 0), (x1, y1, h.eave), (x1, y0, h.eave)], "paint", tint)
    p.poly([(x0, y1, 0), (x0, y0, 0), (x0, y0, h.eave), (x0, y1, h.eave)], "paint", tint)
    back = [(-x - 0.55, z - 0.62, -x + 0.55, z + 0.62) for x, z in h.windows[::2] if x0 < x < x1]
    with at(p, (0, y1, 0), 180):
        lay(p, 0, [(-x1, h.eave), (-x0, h.eave)], back, skin)
    roof_on(p, x0, y0, x1, y1, h.eave, h.pitch, h.kind, tint)
    if h.wing:
        a, b, c, d, e, k, kind = h.wing
        more = [(x - 0.55, z - 0.62, x + 0.55, z + 0.62) for x, z in h.windows if a < x < c]
        with at(p, (0, b, 0)):
            lay(p, 0, [(a, e), (c, e)], more, skin)
            if not more:
                m = (a + c) / 2
                quad(p, m - 1.3, 0.05, m + 1.3, 2.2, "trim", (0.45, 0.45, 0.43, 0), -0.04)
        p.poly([(c, b, 0), (c, d, 0), (c, d, e), (c, b, e)], "paint", tint)
        p.poly([(a, d, 0), (a, b, 0), (a, b, e), (a, d, e)], "paint", tint)
        p.poly([(c, d, 0), (a, d, 0), (a, d, e), (c, d, e)], "paint", tint)
        roof_on(p, a, b, c, d, e, k, kind, tint, 0.3)
    if h.chimney:
        x, y, z = h.chimney
        p.box((x - 0.42, y - 0.42, h.eave), (x + 0.42, y + 0.42, z), "paint", srgb("#7a4436", "paint"), skip="b")


def brush(p: Mesh, x: float, y: float, tall: float, seed: int) -> None:
    """A tree off a bottle brush, dipped in white: tier over tier of bristle that droops, pale where the flour caught; on it snow in lumps, no two alike, and a cap. After the signalman's (tools/engineer/entown.py, spruce)."""
    rng = np.random.default_rng(seed + 500)
    sides, r, levels, h, wide = 7 if tall > 0.12 else 5, tall * 0.245, [], 0.12, 1.0
    while h < 0.92:  # each tier begins where the one below it stops hiding the stem
        levels.append((tall * h, r * wide))
        h += (0.66 if sides > 5 else 0.86) * 0.235 * wide
        wide = 1 - 0.88 * (h - 0.12) / 0.82
    green, snow = float(rng.uniform(0.8, 1.15)), (0.74, 0.75, 0.76, 0.0)  # flour, on `trim`: `snow` is made for outdoors and shines in a dark room
    u0, v0, u1, v1 = 0.29, 0.73, 0.71, 0.94  # the small spray on the sheet, its stem at the right
    with at(p, (x, y, 0), float(rng.uniform(0, 360)), pitch=float(rng.normal(0, 1.6)), roll=float(rng.normal(0, 1.6))):
        p.lathe([(tall * 0.016, 0), (tall * 0.014, tall * 0.13)], "wood_raw", 5, tint=srgb("#4a3626", "wood_raw"))
        p.lathe([(r * 0.12, tall * 0.11), (r * 0.40, tall * 0.13), (tall * 0.003, tall * 0.96)], "needles", 6, tint=(0.20 * green, 0.24 * green, 0.20 * green, 0))
        for i, (lo, wide) in enumerate(levels):
            around = max(4, round(sides * (0.55 + 0.45 * wide / r)))
            for t in np.arange(around) / around * 2 * math.pi + i * 2.4 + rng.uniform(-0.16, 0.16, around):
                c, q = math.cos(t), math.sin(t)
                half, out = wide * math.sin(math.pi / around) * float(rng.uniform(1.15, 1.4)), wide * float(rng.uniform(1.0, 1.24))
                r0, z_in, z_out = wide * 0.06, lo + wide * float(rng.uniform(0.85, 1.05)), lo - wide * float(rng.uniform(0.04, 0.16))
                on_it = lambda d, w, up=0.0, c=c, q=q, r0=r0, z_in=z_in, z_out=z_out, out=out: (d * c + w * q, d * q - w * c, z_in + (z_out - z_in) * (d - r0) / (out - r0) + up)
                g = green * float(rng.uniform(0.85, 1.15))
                pale, dark = (min(1.0, 0.80 * g), min(1.0, 0.86 * g), min(1.0, 0.84 * g), 0), (0.44 * g, 0.54 * g, 0.44 * g, 0)
                p.add(np.array([on_it(r0, half), on_it(out, half), on_it(out, -half), on_it(r0, -half)]), [(0, 1, 2, 3)], "sprig", np.array([pale, dark, dark, pale]), np.array([(u1, v0), (u0, v0), (u0, v1), (u1, v1)]))
                if rng.random() < 0.7:
                    m, w, k = wide * float(rng.uniform(0.46, 0.66)), half * float(rng.uniform(0.52, 0.86)), rng.uniform(0.75, 1.2, 5)
                    p.poly([on_it(m + wide * 0.36 * k[e] * math.cos(a), w * k[e] * math.sin(a), 0.0006 + wide * 0.035 * (1 - math.cos(a)) / 2) for e, a in enumerate(np.arange(5) * 1.2566 + 0.3)][::-1], "trim", snow)
        p.lathe([(r * 0.085, tall * 0.945), (r * 0.06, tall * 0.98), (0.0003, tall * 1.005)], "trim", 4, tint=snow)


def ribbon(p: Mesh, line: Sequence[Sequence[float]], half: float, z: float, mat: str, tint: Tint, shut: bool = True) -> None:
    q = np.asarray(line, float)
    d = np.roll(q, -1, 0) - np.roll(q, 1, 0) if shut else np.gradient(q, axis=0)
    w = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    n = len(q)
    v = np.vstack([np.c_[q - w * half, np.full(n, z)], np.c_[q + w * half, np.full(n, z)]])
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n if shut else n - 1)]
    a, b, c = v[f[0][0]], v[f[0][1]], v[f[0][2]]
    if np.cross(b - a, c - a)[2] < 0:
        f = [g[::-1] for g in f]
    p.add(v, f, mat, tint)


def model(a: Asset) -> None:
    p, world = a.near, plan()
    x0, y0, x1, y1 = TABLE
    snow: Tint = (0.60, 0.61, 0.62, 0)
    # Two trestles, a board with a rim, plaster on it
    raw: Tint = (0.72, 0.80, 0.92, 0.08)
    for x in (x0 + 0.24, x1 - 0.24):
        for s in (-1, 1):
            for d in (-0.30, 0.30):
                p.tube([(x + s * 0.13, (y0 + y1) / 2 + d, 0.0), (x + s * 0.02, (y0 + y1) / 2 + d * 0.92, HIGH - 0.10)], 0.017, "wood_raw", 4, raw)
        p.bevel_box((x - 0.045, y0 + 0.12, HIGH - 0.105), (x + 0.045, y1 - 0.12, HIGH - 0.045), 0.004, "oak", raw)
        p.bevel_box((x - 0.10, (y0 + y1) / 2 - 0.32, 0.26), (x + 0.10, (y0 + y1) / 2 + 0.32, 0.285), 0.003, "oak", raw)
    p.box((x0, y0, HIGH - 0.045), (x1, y1, HIGH - 0.022), "oak", raw)
    for q in ((x0, y0, x1, y0 + 0.016), (x0, y1 - 0.016, x1, y1), (x0, y0, x0 + 0.016, y1), (x1 - 0.016, y0, x1, y1)):
        p.bevel_box((q[0], q[1], HIGH - 0.05), (q[2], q[3], HIGH + 0.012), 0.003, "walnut", (0.62, 0.55, 0.50, 0.1))
    e = 0.016
    n, m = 30, 22
    rng = np.random.default_rng(110)
    xs, ys = np.linspace(x0 + e, x1 - e, n + 1), np.linspace(y0 + e, y1 - e, m + 1)
    gx, gy = np.meshgrid(xs, ys)
    far = np.clip(np.hypot((gx - MIDDLE[0]) / 0.62, (gy - MIDDLE[1]) / 0.45) - 1, 0, 1)
    gz = HIGH + far * (0.004 + 0.010 * (0.5 + 0.5 * np.sin(gx * 23) * np.sin(gy * 19 + 1)))
    p.add(np.c_[gx.ravel(), gy.ravel(), gz.ravel()], [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)], "plaster", snow, smooth=True)
    # The road, trodden snow at its sides; the pond; each house's drive and walk
    road = [spot(*q) for q in world["road"]["line"]]
    ribbon(p, road, (world["road"]["half"] + 1.1) * SCALE, HIGH + 0.0010, "trim", (0.44, 0.45, 0.46, 0))
    ribbon(p, road, world["road"]["half"] * SCALE, HIGH + 0.0018, "paint", srgb("#4c4a48", "paint"))
    o = world["pond"]
    c = spot(o["x"], o["z"])
    t = np.arange(26) / 26 * 2 * math.pi
    for k, z, mat, tint in ((1.10, 0.0012, "trim", (0.46, 0.47, 0.49, 0)), (1.0, 0.0018, "chrome", srgb("#8a98a0", "chrome"))):
        p.poly([(c[0] + o["a"] * SCALE * k * math.cos(q), c[1] + o["b"] * SCALE * k * math.sin(q), HIGH + z) for q in t], mat, tint)
    for q in world["lots"]:
        x, y = spot(q["x"], q["z"])
        with at(p, (x, y, HIGH + 0.0012), math.degrees(q["yaw"]) + 180, scale=SCALE):
            for u, w in ((0.0, 0.7), (q["drive"], q["wide"] / 2)):
                level(p, u - w, -11.5, u + w, 0.0, 0.03, "paint", srgb("#6a6762", "paint"))
            little(p, HOUSES[q["name"]])
    # The great tree in the park, trees behind the houses
    with at(p, (0, 0, HIGH)):
        brush(p, *spot(8, -4), 0.17, 1)
    k = 0
    for i in range(46):
        q = i * 2 * math.pi / 46 + float(rng.normal(0, 0.04))
        for r in (1.0, 1.10):
            x, y = MIDDLE[0] + 0.755 * r * math.cos(q), MIDDLE[1] + 0.545 * r * math.sin(q)
            if x0 + 0.05 < x < x1 - 0.05 and y0 + 0.05 < y < y1 - 0.045 and all(math.dist((x, y), spot(w["x"], w["z"])) > 0.105 for w in world["lots"]):
                with at(p, (0, 0, HIGH)):
                    brush(p, x, y, float(rng.uniform(0.055, 0.10)), k)
                k += 1
    for i in range(9):
        q, r = i * 2.4, 0.09 + 0.022 * i
        if math.hypot((MIDDLE[0] + r * 1.3 * math.cos(q) + 0.02 - c[0]) / (o["a"] * SCALE * 1.15), (MIDDLE[1] + r * 0.62 * math.sin(q) - c[1]) / (o["b"] * SCALE * 1.15)) < 1:
            continue  # nobody plants one in the pond
        with at(p, (0, 0, HIGH)):
            brush(p, MIDDLE[0] + r * 1.3 * math.cos(q) + 0.02, MIDDLE[1] + r * 0.62 * math.sin(q), float(rng.uniform(0.045, 0.07)), 60 + i)
    # A card with each number, pinned before each house: his figures would do, but she wrote them
    for q in world["lots"]:
        x, y = spot(q["x"], q["z"])
        with at(p, (x, y, HIGH), math.degrees(q["yaw"]) + 180):
            s = -1 if q["drive"] > 0 else 1
            with at(p, (s * 0.030, -0.060, 0.0)):
                p.tube([(0, 0, 0), (0, 0, 0.012)], 0.0005, "metal", 4, caps=False)
                with at(p, (0, -0.0008, 0.0155), pitch=-18):
                    quad(p, -0.0125, -0.005, 0.0125, 0.005, "trim", (0.58, 0.55, 0.46, 0))
                    hers(p, NUMBERS[q["name"]], 0, -0.0028, 0.0056, -0.0004, pen=0.12, middle=True)
    under(p)
    a.solid_box(x0 - 0.05, 4.50, x1 + 0.03, y1, 0.75)


NUMBERS = {"ladder": "1636", "show": "1624", "couple": "1608", "icicles": "1612", "dark": "1532", "candles": "1540", "kids": "1536", "blue": "1528", "engineer": "1516", "party": "1600", "grandmother": "1476", "den": "1472", "dinner": "1644"}
"""As on the houses; three that show none are ours: icicles, kids, dinner."""


def under(p: Mesh) -> None:
    """Thirteen wires come down through the board, are bound together with thread, and go to a small transformer on the shelf between the trestles."""
    end = np.array((-0.42, 4.86, 0.40))
    for i, b in enumerate(bulbs()):
        x, y, _ = b["at"]
        c = srgb(("#7a2a22", "#2a4a34", "#c8b888")[i % 3], "plastic")
        mid = np.array((-0.55 + 0.004 * (i % 4), 4.80 + 0.003 * (i // 4), HIGH - 0.13))
        cable(p, [(x, y, HIGH - 0.045), (x + (mid[0] - x) * 0.25, y + (mid[1] - y) * 0.25, HIGH - 0.085 - 0.012 * (i % 3)), tuple(mid), tuple(end + (0.002 * (i % 5), 0.002 * (i % 3), 0.0))], 0.0009, c, 4, 4)
    for k in (0.25, 0.55, 0.82):
        q = np.array((-0.545, 4.803, HIGH - 0.13)) * (1 - k) + (end + 0.003) * k
        p.tube([q - (0.0, 0.0, 0.004), q + (0.0, 0.0, 0.004)], 0.0085, "cloth_plain", 10, srgb("#c8bca0", "cloth_plain"))
    p.box((-0.47, 4.81, 0.2855), (-0.33, 4.93, 0.375), "metal", srgb("#3a4238", "metal"), skip="b")
    p.bevel_box((-0.475, 4.805, 0.370), (-0.325, 4.935, 0.398), 0.004, "metal", srgb("#3a4238", "metal"))


__all__ = ["HIGH", "HOUSES", "NUMBERS", "SCALE", "TABLE", "bulbs", "model", "spot"]
