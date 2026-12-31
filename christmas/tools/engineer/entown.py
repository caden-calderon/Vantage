"""The heart of the house: this street in small, as he has been building it since the boy was six. Places come from plan/plan.json itself, at one to seventy; what stands there is one to sixty-four, as every modeller cheats. A frame of two-by-fours
grown on to the back wall, green boards round it, the line along its edge through the woods, thirteen houses, the pond, the ridge, the great tree; at its front the desk with the levers and the plan of the line, at its corner the board where the signal's
wires should end. Everything stands on z 0 = the floor."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from endeeds import piece
from enline import (
    BED,
    BRASS,
    GAUGE,
    GREEN,
    IRON,
    STEEL,
    WOOD,
    course,
    fork,
    insulator,
    pole_wire,
    rails,
    reach,
    ribbon,
    sideways,
    stretch,
)
from enplan import HOLES, LOW_, TABLE, Y0
from ensmall import small
from forms import raise_, soft
from kit import PLAIN, ROOT, Asset, Mesh, Tint, srgb
from shell import lay
from small import cable, ink, write
from things import at, ball, dim, disc, glow, level, quad

PLAN = json.loads((ROOT / "plan/plan.json").read_text())
FAR, NEAR = 1 / 70, 1 / 64
"""Between things, and of things."""
MID = ((TABLE[0] + TABLE[2]) / 2 - 0.01, (TABLE[1] + TABLE[3]) / 2 - 0.02)
GROUND = LOW_ - BED
"""The snow where it is level, and the road."""
SNOW: Tint = (0.5, 0.5, 0.51, 0)
STEAM: list[list[float]] = []


def spot(x: float, z: float) -> tuple[float, float]:
    """A place in the plan's own axes, on the table: turned a quarter, so that the fronts on the far side look at whoever comes in from the hall."""
    return MID[0] - z * FAR, MID[1] - x * FAR


def turned(yaw: float) -> float:
    """What faces the plan's yaw (radians), in degrees on the table."""
    return math.degrees(yaw) - 90


def even(q: np.ndarray, n: int) -> np.ndarray:
    """A closed line with n points equally far apart: the plan keeps a hundred and some."""
    c = np.vstack([q, q[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, c[:, k]) for k in (0, 1)], -1)


ROAD = even(np.array([spot(*q) for q in PLAN["road"]["line"]]), 1024)
POND = PLAN["pond"]
RIDGE = np.array([(-34, -7, 1.6), (-26, -9.5, 2.9), (-16, -10.5, 3.3), (-8.5, -9.5, 2.4), (-4.5, -8.5, 0.5), (0, -8.0, 2.5), (9, -8.0, 3.9), (19, -7.0, 3.6), (28, -4.5, 2.3), (35, -1.5, 0.9)])


def near_road(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Metres on the table to the road's middle."""
    q = ROAD[::8]
    return np.sqrt(((x[..., None] - q[:, 0]) ** 2 + (y[..., None] - q[:, 1]) ** 2).min(-1))


def land(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """The lie of the snow: flat road, lots a little higher, the ridge in the park, the pond's hollow, a bank for the line along the edge."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    px, pz = (MID[1] - y) / FAR, (MID[0] - x) / FAR
    d = near_road(x, y)
    h = 0.010 * np.clip((d - 0.066) / 0.09, 0, 1) + 0.0035 * np.sin(x * 9 + 1.3 * np.sin(y * 7)) * np.clip((d - 0.07) / 0.1, 0, 1)
    for a, b, tall in RIDGE:
        h = np.maximum(h, tall / 44 * np.exp(-(((px - a) / 5.5) ** 2 + ((pz - b) / 5.6) ** 2)))
    e = np.hypot((px - POND["x"]) / POND["a"], (pz - POND["z"]) / POND["b"])
    h = np.where(e < 1.6, h * np.clip((e - 1.0) / 0.6, 0, 1) - 0.010 * np.clip((1.12 - e) / 0.12, 0, 1), h)
    # along the edge it comes down to the line's own bed
    x0, y0, x1, _ = TABLE
    edge = np.minimum(np.minimum(x - x0, x1 - x), y - y0)
    k = np.clip((edge - 0.125) / 0.08, 0, 1)
    return GROUND - 0.0015 + h * k


def ground(p: Mesh) -> None:
    x0, y0, x1, y1 = TABLE
    nx, ny = 46, 56
    gx, gy = np.meshgrid(np.linspace(x0 + 0.004, x1 - 0.004, nx + 1), np.linspace(y0 + 0.004, y1, ny + 1))
    z = land(gx.ravel(), gy.ravel())
    n = nx + 1
    p.add(np.c_[gx.ravel(), gy.ravel(), z], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(ny) for i in range(nx)], "snow", SNOW, np.c_[gx.ravel(), gy.ravel()], True)


def strip(p: Mesh, q: np.ndarray, u0: float, u1: float, up: float, mat: str, tint: Tint, shut: bool = False) -> None:
    """A band on the ground along points (x, y), from u0 to u1 left of them, `up` over the snow."""
    q = np.vstack([q, q[:1]]) if shut else q
    c = np.c_[q, np.zeros(len(q))]
    e = sideways(c)
    if shut:
        e[0] = e[-1] = (e[0] + e[-1]) / 2
    a, b = c + e * u0, c + e * u1
    for w in (a, b):
        w[:, 2] = land(w[:, 0], w[:, 1]) + up
    n, first = len(q), len(p.faces)
    p.add(np.vstack([a, b]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], mat, tint, smooth=True)
    for i in range(first, len(p.faces)):  # its stones ground as small as the rest
        p.uvs[i] = p.uvs[i] * 22


def road(p: Mesh) -> None:
    """Ploughed once: grey, two pairs of tracks in it, a bank of snow on either side, open where a drive comes out."""
    q = ROAD[::6]
    strip(p, q, -0.058, 0.058, 0.0020, "asphalt", (0.50, 0.52, 0.56, 0.1), True)
    for u0, u1, k in ((-0.058, -0.046, 0.40), (-0.006, 0.006, 0.36), (0.046, 0.058, 0.40)):  # what the plough left: thin, trodden, grey
        strip(p, q, u0, u1, 0.0025, "snow", (k, k * 1.02, k * 1.05, 0), True)
    gaps = []
    for lot in PLAN["lots"]:
        gaps.append(np.array(on_lot(lot, lot["drive"], -11.5)[:2]))
    for u in (-0.063, 0.063):
        c = np.c_[np.vstack([ROAD[::13], ROAD[:1]]), np.zeros(len(ROAD[::13]) + 1)]
        c = c + sideways(c) * u
        n = len(c)
        tall = np.array([0.0065 + 0.0018 * math.sin(i * 1.9) - (0.0075 if min(np.hypot(*(g - c[i, :2])) for g in gaps) < 0.045 else 0) for i in range(n)])
        s = sideways(c)
        z = land(c[:, 0], c[:, 1])
        rows = [np.c_[(c + s * w)[:, :2], z + np.maximum(tall, 0) * h - (0.003 if h == 0 else 0)] for w, h in ((-0.009, 0), (-0.0045, 0.75), (0.0, 1.0), (0.0045, 0.75), (0.009, 0))]
        p.add(np.vstack(rows), [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i) for k in range(4) for i in range(n - 1)], "snow", SNOW, smooth=True)


def on_lot(lot: dict, x: float, y: float) -> tuple[float, float, float]:
    """A place in a house's own kit axes, metres of the real one, on the table; and the way the house is turned."""
    cx, cy = spot(lot["x"], lot["z"])
    t = math.radians(turned(lot["yaw"]))
    return cx + (x * math.cos(t) - y * math.sin(t)) * NEAR, cy + (x * math.sin(t) + y * math.cos(t)) * NEAR, math.degrees(t)


# --- Houses. In the frame of one, everything is metres of the real house: x along its street front, -y the street, z over its floor of snow.
WARM = ("#ffb45a", "#ffa648", "#ffc27a", "#ff9c40", "#ffd09a")
COLOURS = {"red": (1.0, 0.045, 0.012), "green": (0.10, 0.85, 0.12), "blue": (0.05, 0.16, 1.0), "amber": (1.0, 0.36, 0.03), "orange": (1.0, 0.15, 0.01), "white": (1.0, 0.55, 0.20)}
MIXED = ("red", "blue", "green", "orange", "amber")


def roof(p: Mesh, x0: float, x1: float, y0: float, y1: float, z: float, pitch: float, wall: tuple[str, Tint], trim: Tint, hips: bool = False, deep: float = 0.30) -> None:
    """Snow on a gabled roof whose ridge runs along x, a dark edge under it, and the gables below."""
    m, e, g = (y0 + y1) / 2, 0.5, 0.35
    top = z + pitch * (m - y0 + e)
    prof = [(y0 - e, z - 0.14), (y0 - e - 0.06, z + 0.04), (y0 - e + 0.02, z + 0.04 + deep * 0.8), (y0 - e + 0.45, z + pitch * 0.45 + deep * 1.05), (m, top + deep), (y1 + e - 0.45, z + pitch * 0.45 + deep * 1.05), (y1 + e - 0.02, z + 0.04 + deep * 0.8), (y1 + e + 0.06, z + 0.04), (y1 + e, z - 0.14)]
    n = len(prof)
    if hips:
        run = m - y0 + e
        ends = [(x0 - g + (h / (run) * min(run, q)), x1 + g - (h / run * min(run, q))) for h, q in ((0, 0),)]
        inset = [max(0.0, min(abs(y - (y0 - e)), abs(y1 + e - y))) for y, _ in prof]
        a = np.array([(x0 - e + i, y, w) for i, (y, w) in zip(inset, prof, strict=True)])
        b = np.array([(x1 + e - i, y, w) for i, (y, w) in zip(inset, prof, strict=True)])
        _ = ends
    else:
        a, b = (np.array([(x, y, w) for y, w in prof]) for x in (x0 - g, x1 + g))
    p.add(np.vstack([a, b]), [(i, n + i, n + i + 1, i + 1) for i in range(1, n - 2)], "snow", SNOW, smooth=False)
    p.add(np.vstack([a, b]), [(0, n, n + 1, 1), (n - 2, 2 * n - 2, 2 * n - 1, n - 1)], "trim", trim)
    p.add(np.vstack([a, b]), [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))], "snow", dim(SNOW, 0.96))
    if not hips:
        low = lambda x, s: [(x, y0 - e, z - 0.14), (x, m, top - 0.14), (x, y1 + e, z - 0.14), (x, y1 + e, z + 0.05), (x, m, top + 0.05), (x, y0 - e, z + 0.05)][::s]
        p.poly(low(x0 - g - 0.02, 1)[::-1], "trim", trim)
        p.poly(low(x1 + g + 0.02, 1), "trim", trim)
        for x, s in ((x0, 1), (x1, -1)):
            p.poly([(x, y0, z - 0.1), (x, y1, z - 0.1), (x, m, z + pitch * (m - y0))][::s], *wall)
    p.poly([(x0 - g, y0 - e, z - 0.14), (x0 - g, y1 + e, z - 0.14), (x1 + g, y1 + e, z - 0.14), (x1 + g, y0 - e, z - 0.14)], "trim", dim(trim, 0.6))


def pane(p: Mesh, x: float, z: float, w: float, h: float, tone: str | float, y: float = 0.0, shutter: Tint | None = None) -> None:
    """A window in a wall at y, seen from -y: a white frame, a lit pane with a cross in it. tone: a colour from the lamp behind, "" for a dark one, a number for a warm one that bright."""
    white = srgb("#e4e0d4", "trim")
    if shutter:
        for s in (-1, 1):
            quad(p, x + s * (w / 2 + 0.33) - 0.2, z - 0.05, x + s * (w / 2 + 0.33) + 0.2, z + h + 0.05, "trim", shutter, y - 0.05)
    p.box((x - w / 2 - 0.13, y - 0.08, z - 0.13), (x + w / 2 + 0.13, y, z + h + 0.13), "trim", white, skip="k")
    if tone == "":
        quad(p, x - w / 2, z, x + w / 2, z + h, "glass_dark", PLAIN, y - 0.1)
    else:
        c = tone if isinstance(tone, str) else WARM[int(x * 7 + z * 3) % 5]
        quad(p, x - w / 2, z, x + w / 2, z + h, "lit", glow(c, 0.75 if isinstance(tone, str) else tone), y - 0.1)
    for q in ((x - 0.04, z, x + 0.04, z + h), (x - w / 2, z + h / 2 - 0.04, x + w / 2, z + h / 2 + 0.04)):
        quad(p, *q, "trim", white, y - 0.12)


def dots(p: Mesh, a: Sequence[float], b: Sequence[float], every: float, colours: Sequence[str], much: float = 2.2, r: float = 0.11, seed: int = 0) -> None:
    """A string of bulbs along an eave: each a grain of glass, three-cornered and a little askew."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    n = max(1, round(float(np.linalg.norm(b_ - a_)) / every))
    for i in range(n):
        c = a_ + (b_ - a_) * (i + 0.5) / n
        col = COLOURS[colours[(i * 3 + i // 5 + seed) % len(colours)]]
        v = c + np.array([(-r * 0.75, 0, 0), (0, -r, 0), (r * 0.75, 0, 0), (0, 0, -r * 1.7), (0, 0, r)])
        p.add(v, [(0, 3, 1), (1, 3, 2), (0, 1, 4), (1, 2, 4)], "lit", (*col, min(1.0, much / 8)), smooth=True)
    p.tube([a_ + (0, 0, r), b_ + (0, 0, r)], 0.03, "paint", 3, (0.03, 0.05, 0.035, 0), caps=False)


CLAD = {"siding": 40, "siding_wide": 40, "brick": 34, "brick_old": 34, "brick_tan": 34}
"""How much finer a wall's boards and bricks are laid than on the real house: half again as coarse as true to scale, so that one sees them."""


def side(hex_: str, mat: str = "siding") -> tuple[str, Tint]:
    return mat, srgb(hex_, mat)


def clad(p: Mesh, first: int) -> None:
    for i in range(first, len(p.faces)):
        if k := CLAD.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


VOL = Sequence[tuple[str, float, float, float, float, float, float]]


def body(p: Mesh, vol: VOL, wall: tuple[str, Tint], trim: Tint, foot: tuple[str, Tint] | None = None, band: float = 0.0, hips: bool = False) -> None:
    """Walls and roofs of a house from its blocks: ("side" the ridge along the street, "front" its gable to it), x0, x1, y0, y1, eaves, pitch."""
    for kind, x0, x1, y0, y1, z, pitch in vol:
        p.box((x0, y0, -0.4), (x1, y1, z), *wall, skip="bt")
        if foot and band:
            p.box((x0 - 0.05, y0 - 0.05, -0.4), (x1 + 0.05, y1 + 0.05, band), *foot, skip="b")
        if kind == "front":
            with at(p, (0, 0, 0), 90):
                roof(p, y0, y1, -x1, -x0, z, pitch, wall, trim)
        else:
            roof(p, x0, x1, y0, y1, z, pitch, wall, trim, hips)


def stack(p: Mesh, x: float, y: float, z0: float, z1: float, w: float = 0.9, d: float = 0.7) -> None:
    p.box((x - w / 2, y - d / 2, z0), (x + w / 2, y + d / 2, z1), "brick_old", PLAIN, skip="b")
    p.box((x - w / 2 - 0.06, y - d / 2 - 0.06, z1), (x + w / 2 + 0.06, y + d / 2 + 0.06, z1 + 0.22), "snow", SNOW, skip="b")


def door(p: Mesh, x: float, z: float, hue: str, y: float = 0.0, lamp: bool = True) -> None:
    quad(p, x - 0.62, z - 0.1, x + 0.62, z + 2.3, "trim", srgb("#e4e0d4", "trim"), y - 0.06)
    quad(p, x - 0.46, z, x + 0.46, z + 2.08, "paint", srgb(hue), y - 0.1)
    p.box((x - 0.9, y - 1.3, -0.4), (x + 0.9, y, z), "concrete", srgb("#8a867c", "concrete"), skip="bk")
    p.box((x - 0.9, y - 1.3, z), (x + 0.9, y, z + 0.1), "snow", SNOW, skip="bk")
    p.box((x - 0.9, y - 1.8, -0.4), (x + 0.9, y - 1.3, z * 0.5), "snow", SNOW, skip="bk")
    if lamp:
        quad(p, x + 0.75, z + 1.5, x + 0.95, z + 1.85, "lit", glow("#ffc070", 2.4), y - 0.12)


def garage(p: Mesh, x: float, w: float, y: float, hue: str = "#d9d5c8") -> None:
    quad(p, x - w / 2 - 0.12, -0.2, x + w / 2 + 0.12, 2.28, "trim", srgb("#e4e0d4", "trim"), y - 0.05)
    t = srgb(hue, "trim")
    for i in range(4):  # its panels, each in the shadow of the one over it
        quad(p, x - w / 2, 0.02 + 0.53 * i, x + w / 2, 0.02 + 0.53 * i + 0.49, "trim", dim(t, 0.95), y - 0.09)
        quad(p, x - w / 2, 0.51 + 0.53 * i, x + w / 2, 0.55 + 0.53 * i, "trim", dim(t, 0.4), y - 0.088)


def rest(p: Mesh, x0: float, x1: float, y0: float, y1: float, rows: Sequence[float], tones: Sequence[str | float], seed: int) -> None:
    """Windows on the sides and at the back, as they come."""
    k = seed
    for yaw, w, ox, oy in ((90, y1 - y0, x1, y0), (180, x1 - x0, x1, y1), (-90, y1 - y0, x0, y1)):
        with at(p, (ox, oy, 0), yaw):
            n = max(1, round(w / 4.2))
            for z in rows:
                for i in range(n):
                    k += 1
                    pane(p, w * (i + 0.5) / n + 0.3 * math.sin(k * 2.1), z, 0.95, 1.2, tones[(k * 5) % len(tones)])


def homes(p: Mesh, lot: dict) -> None:
    """One of the thirteen: what one would know it by."""
    h = lambda s: srgb(s, "trim")
    white, name = h("#dedacd"), lot["name"]
    if name == "show":
        body(p, (("side", -7.4, 7.9, 0, 8.2, 5.02, 0.36),), side("#d6cdb4"), h("#5e4035"), ("brick", PLAIN), 2.3)
        for x in (-5.6, -2.6):
            pane(p, x, 3.0, 1.5, 1.25, 0.9)
        pane(p, 4.4, 2.9, 2.6, 1.5, 1.2)
        door(p, 0.4, 0.9, "#7a2a20")
        for x in (3.0, 6.2):
            garage(p, x, 2.5, -0.05, "#c4b18c")
        dots(p, (-7.6, -0.62, 5.1), (8.1, -0.62, 5.1), 0.8, MIXED)
        rest(p, -7.4, 7.9, 0, 8.2, (3.0,), (0.7, "", 0.9), 2)
        for x, y, c, r in ((-7.6, -3.4, "#ff4030", 0.42), (-2.4, -3.0, "#ffe8c0", 0.40), (-5.0, -4.6, "#c88a4a", 0.32), (-4.0, -5.0, "#c88a4a", 0.32), (-1.2, -1.6, "#ff7a30", 0.26), (1.4, -1.6, "#ff7a30", 0.26), (-8.6, -6.6, "#7aa0ff", 0.42), (-3.0, -6.4, "#ff5040", 0.22), (-6.6, -6.4, "#ff5040", 0.22)):
            p.lathe([(r * 0.8, -0.1), (r, r * 0.8), (r * 0.62, r * 1.9), (r * 0.7, r * 2.4), (0.001, r * 3.1)], "lit", 6, (x, y, 0.1), glow(c, 1.3))
    elif name == "couple":
        body(p, (("side", -9.4, 6.9, 0, 7.8, 3.12, 0.3),), ("brick_tan", PLAIN), white, hips=True)
        body(p, (("side", 6.9, 10.2, 0.62, 6.8, 2.92, 0.24),), ("brick_tan", PLAIN), white)
        for x, w in ((-7.0, 1.6), (-3.8, 1.6), (4.4, 1.8)):
            pane(p, x, 1.3, w, 1.35, 0.8 if x > 0 else "")
        door(p, 0.4, 0.5, "#4a6a5a")
        garage(p, 8.6, 2.5, 0.60)
        dots(p, (0.5, -0.8, 3.2), (6.9, -0.8, 3.2), 0.7, ("white",), 1.6)
        rest(p, -9.4, 6.9, 0, 7.8, (1.3,), ("", 0.7, ""), 5)
        stack(p, 5.7, 4.4, 3.6, 5.5)
    elif name == "icicles":
        body(p, (("side", -7.0, 4.6, 0, 8.4, 5.95, 0.62), ("side", 4.6, 10.05, -1.0, 5.3, 3.02, 0.5), ("front", -1.9, 1.9, -0.55, 4, 5.95, 0.92)), side("#c2b28f"), white)
        for x in (-5.2, 3.3):
            pane(p, x, 1.2, 1.7, 1.5, 1.1, 0, h("#63383a"))
            pane(p, x, 4.1, 1.2, 1.35, 0.7, 0, h("#63383a"))
        pane(p, 0, 4.2, 1.5, 1.6, 0.9, -0.55)
        door(p, 0, 0.5, "#63383a", -0.55)
        garage(p, 7.4, 4.8, -1.0)
        for a, b, y, z in ((-7.3, -2.3, -0.55, 5.9), (2.3, 4.9, -0.55, 5.9), (4.6, 10.3, -1.55, 2.95)):
            dots(p, (a, y, z), (b, y, z), 0.42, ("white",), 1.5, 0.09)
        rest(p, -7.0, 4.6, 0, 8.4, (1.2, 4.1), (0.8, 0.6, ""), 1)
    elif name == "dark":
        body(p, (("side", -7.0, 7.9, 0, 7.4, 2.98, 0.32),), side("#888a80", "siding_wide"), h("#a9a698"))
        for x, w in ((-4.9, 1.7), (-2.2, 1.0), (3.0, 1.6)):
            pane(p, x, 1.2, w, 1.3, 0.35 if x == 3.0 else "", 0, h("#55675f"))
        door(p, 0.4, 0.42, "#4a4038", lamp=False)
        garage(p, 6.2, 2.7, 0, "#b2ae9e")
        rest(p, -7.0, 7.9, 0, 7.4, (1.2,), ("",), 1)
        stack(p, -4.25, 4.25, 4.0, 5.0)
    elif name == "candles":
        body(p, (("side", -6.4, 6.6, 0, 8.0, 6.08, 0.52), ("side", 6.6, 10.1, 1.4, 7.5, 3.0, 0.52), ("front", -1.35, 1.35, -2.02, 0.1, 3.56, 0.34)), side("#a3b2ba"), white)
        for x in (-5.1, -2.9, 0, 2.9, 5.1):
            for z in (1.4, 4.2):
                if x or z > 2:
                    pane(p, x, z, 0.95, 1.5, 0.45, 0, h("#3d4f66"))
                    if (x, z) != (2.9, 4.2):  # a candle in every window but one
                        quad(p, x - 0.07, z + 0.12, x + 0.07, z + 0.52, "lit", glow("#ffd890", 5), -0.14)
        door(p, 0, 0.75, "#8a2a24", -2.02)
        garage(p, 8.8, 2.4, 1.4)
        rest(p, -6.4, 6.6, 0, 8.0, (1.4, 4.2), (0.5, 0.45), 3)
        stack(p, -5.8, 4.0, 7.0, 9.2)
    elif name == "kids":
        body(p, (("side", -2.7, 9.0, 0, 7.8, 3.12, 0.34), ("front", -9.3, -2.7, -0.35, 7.8, 5.05, 0.36)), side("#c9ba84", "siding_wide"), h("#2c4433"))
        pane(p, -6.0, 3.2, 2.0, 1.3, 1.2, -0.35)
        pane(p, 3.2, 1.2, 2.6, 1.4, 1.3)
        pane(p, 7.0, 1.4, 1.2, 1.1, 0.8)
        door(p, -1.3, 0.6, "#a8382a")
        garage(p, -6.4, 4.8, -0.35, "#d8ceb0")
        dots(p, (-2.4, -0.72, 3.25), (9.2, -0.72, 3.0), 0.6, MIXED, 2.6, 0.13, 1)
        dots(p, (-9.7, -1.0, 5.0), (-6.0, -1.0, 6.4), 0.6, MIXED, 2.6, 0.13, 3)
        dots(p, (-6.0, -1.0, 6.4), (-2.3, -1.0, 5.0), 0.6, MIXED, 2.6, 0.13, 2)
        rest(p, -2.7, 9.0, 0, 7.8, (1.3,), (0.9, 0.7), 1)
    elif name == "blue":
        body(p, (("side", -4.9, 4.8, 0, 7.3, 3.06, 0.95), ("front", 5.85, 8.95, 2.0, 7.4, 2.62, 0.6)), side("#a6aaa6", "siding_wide"), white)
        for x, t in ((-3.55, 0.3), (-1.65, 0.6)):
            pane(p, x, 1.15, 0.92, 1.4, t, 0, h("#4a5a6c"))
        pane(p, 2.65, 1.15, 1.7, 1.4, 0.7, 0, h("#4a5a6c"))
        door(p, 0, 0.45, "#1c2c4c")
        garage(p, 7.4, 2.4, 2.0, "#c0c3c0")
        dots(p, (-5.0, -0.62, 3.1), (4.9, -0.62, 3.1), 0.5, ("blue",), 5, 0.12)
        dots(p, (-4.6, -0.7, 0.7), (-1.2, -0.7, 0.8), 0.35, ("blue",), 5, 0.12)
        dots(p, (1.2, -0.7, 0.7), (4.2, -0.7, 0.8), 0.35, ("blue",), 5, 0.12)
        rest(p, -4.9, 4.8, 0, 7.3, (1.2,), ("", 0.4), 1)
        stack(p, 0.55, 3.65, 6.0, 7.4)
    elif name == "party":
        body(p, (("side", -10.2, 9.4, 0, 7.8, 2.96, 0.29),), side("#c9c5b8", "siding_wide"), h("#6a5a48"))
        for x, w, t in ((-4.4, 1.6, 1.3), (-1.6, 1.4, 1.5), (3.4, 3.0, 1.7), (7.2, 1.6, 1.4)):
            pane(p, x, 1.0, w, 1.4, t)
        door(p, 0.6, 0.35, "#a04a20")
        garage(p, -8.4, 3.1, 0)
        dots(p, (-10.5, -0.72, 3.0), (9.7, -0.72, 3.0), 0.55, MIXED, 2.6, 0.12, 4)
        rest(p, -10.2, 9.4, 0, 7.8, (1.1,), (1.2, 1.0), 1)
        stack(p, 7.0, 4.05, 3.6, 5.3)
    elif name == "grandmother":
        body(p, (("side", -4.7, 5.1, 0, 7.3, 3.05, 0.92), ("front", -9.05, -6.15, 2.6, 7.8, 2.6, 0.62)), side("#dbd8cc"), white)
        green = h("#41694f")
        for x in (-3.45, -1.5):
            pane(p, x, 1.18, 0.92, 1.4, 0.6, 0, green)
        pane(p, 2.9, 1.05, 1.9, 1.5, 1.0, 0, green)
        for x in (-2.35, 2.75):
            p.box((x - 0.68, 0.7, 3.4), (x + 0.68, 3.4, 5.1), *side("#dbd8cc"), skip="bt")
            with at(p, (0, 0, 0), 90):
                roof(p, 0.7, 3.8, -x - 0.68, -x + 0.68, 5.1, 0.75, side("#dbd8cc"), white, deep=0.2)
            pane(p, x, 4.0, 0.78, 1.0, 0.7, 0.7)
        door(p, 0, 0.48, "#7a2020")
        garage(p, -7.6, 2.4, 2.6)
        dots(p, (-4.8, -0.6, 3.1), (5.2, -0.6, 3.1), 0.7, ("red", "green", "amber", "white"), 1.8)
        rest(p, -4.7, 5.1, 0, 7.3, (1.2,), (0.6, ""), 1)
        stack(p, 5.4, 3.6, 0.0, 7.5, 0.55, 1.3)
    elif name == "den":
        body(p, (("side", -7.6, 1.9, 0, 7.6, 4.35, 0.36), ("side", 1.9, 8.2, 0.5, 6.7, 2.98, 0.36)), side("#7d6c54", "siding_wide"), h("#a89a80"))
        for x in (-5.8, -3.0):
            pane(p, x, 2.6, 1.7, 1.2, 0.5 if x < -4 else "")
            pane(p, x, 0.3, 1.7, 0.9, "#7aa0e0" if x > -4 else 0.6)
        door(p, 0.4, 0.8, "#a08a40")
        garage(p, 5.0, 4.8, 0.5, "#a3937a")
        dots(p, (-7.9, -0.62, 4.4), (-1.5, -0.62, 4.1), 0.8, ("red", "green"), 1.8)
        rest(p, -7.6, 1.9, 0, 7.6, (2.6,), ("", 0.6, ""), 1)
    elif name == "dinner":
        body(p, (("side", -6.7, 7.0, 0, 8.4, 6.35, 0.55),), ("brick", PLAIN), white, hips=True)
        for x in (-5.2, -2.7, 0, 2.7, 5.2):
            for z in (1.35, 4.35):
                if x or z > 2:
                    pane(p, x, z, 1.0, 1.7, 1.2 if z < 2 and x > 0 else 0.6, 0, h("#2b3236"))
        door(p, 0, 0.72, "#2b3236")
        dots(p, (-7.1, -0.55, 6.3), (7.4, -0.55, 6.3), 0.6, ("white",), 1.6)
        rest(p, -6.7, 7.0, 0, 8.4, (1.35, 4.35), (0.7, 0.5, ""), 1)
        for x in (-6.2, 6.5):
            stack(p, x, 4.35, 6.4, 9.2)
    elif name == "ladder":
        body(p, (("side", -9.0, 3.9, 0, 7.6, 2.98, 0.33), ("front", 3.9, 9.6, -1.1, 7.3, 2.92, 0.48)), side("#a5b092"), white)
        for x, w, t in ((-6.9, 1.5, 0.6), (-3.6, 2.6, 1.3), (2.5, 1.0, 0.8)):
            pane(p, x, 1.0, w, 1.45, t, 0, h("#46262a"))
        door(p, 0, 0.38, "#46262a")
        garage(p, 6.8, 4.6, -1.1)
        dots(p, (-3.6, -0.72, 3.05), (3.6, -0.72, 3.05), 0.5, MIXED, 2.6, 0.12, 2)  # as far as he came
        for s in (-0.22, 0.22):
            p.tube([(-3.7 + s, -1.6, 0.0), (-3.7 + s, -0.62, 3.6)], 0.045, "metal", 4, STEEL, caps=False)
        for i in range(9):
            f = (i + 0.7) / 9.5
            p.tube([(-3.92, -1.6 + 0.98 * f, 3.6 * f), (-3.48, -1.6 + 0.98 * f, 3.6 * f)], 0.035, "metal", 3, STEEL, caps=False)
        rest(p, -9.0, 3.9, 0, 7.6, (1.2,), (0.7, 0.5), 1)


def own(p: Mesh, a: Asset) -> None:
    """1516: the only one he has finished to the last sash. Its front door stands open, and there is light in the hall."""
    tan, white, slate = side("#b9b19c"), srgb("#e4e0d4", "trim"), srgb("#5a6972", "trim")
    old = ("brick_old", PLAIN)
    L, R, D, f = -3.9, 8.6, 8.2, 0.45
    lay(p, -0.4, [(L, 5.95), (R, 5.95)], [(-0.455, f, 0.455, f + 2.05), (3.35, f + 0.55, 6.05, f + 2.10)], [(-1e9, -1e9, 1e9, 1e9, *tan), (L, -0.4, R, 3.05, *old)])
    p.box((L, 0, -0.4), (R, D, 5.95), *tan, skip="btf")
    roof(p, L, R, 0, D, 5.95, 0.5, tan, white)
    body(p, (("front", -9.45, -3.85, -1.2, 6.0, 3.0, 0.55),), tan, white, old, 1.0)
    garage(p, -6.6, 4.88, -1.2, "#d6d2c6")
    # The hall behind the open door: a floor, warm walls, a stair
    warm = lambda k: glow("#ffb25e", k)
    for q, k in (([(-0.455, 1.6, f), (0.455, 1.6, f), (0.455, 1.6, f + 2.05), (-0.455, 1.6, f + 2.05)], 1.1), ([(-0.455, 0, f), (-0.455, 1.6, f), (-0.455, 1.6, f + 2.05), (-0.455, 0, f + 2.05)][::-1], 0.8), ([(0.455, 1.6, f), (0.455, 0, f), (0.455, 0, f + 2.05), (0.455, 1.6, f + 2.05)][::-1], 0.8), ([(-0.455, 0, f), (0.455, 0, f), (0.455, 1.6, f), (-0.455, 1.6, f)], 0.5)):
        p.poly(q, "lit", warm(k))
    for s in (-1, 1):
        quad(p, min(s * 0.455, s * 0.6), f, max(s * 0.455, s * 0.6), f + 2.2, "trim", white, -0.06)
    quad(p, -0.6, f + 2.05, 0.6, f + 2.2, "trim", white, -0.06)
    with at(p, (-0.44, 0.1, f), 84):
        p.box((0, -0.03, 0), (0.88, 0.03, 2.0), "paint", srgb("#23303c"), skip="b")
    quad(p, 0.62, f + 0.55, 0.9, f + 2.05, "lit", warm(1.0), -0.08)
    pane(p, -2.45, f + 0.62, 1.1, 1.5, 1.4)
    smaller(p, f, white, slate)
    for x, t in ((-2.3, 0.35), (0.4, 0.3), (3.5, 0.5), (6.5, "")):
        pane(p, x, 4.15, 1.0, 1.35, t, 0, slate)
    # Once somebody has come home (endeeds.py): the door shut, and in the window that was dark the lamp of whoever sleeps there
    with piece(a, "small_door", "comes", "home"), at(p, (-0.44, -0.14, f + 0.03)):
        p.box((0, -0.03, 0), (0.88, 0.0, 1.98), "paint", srgb("#23303c"), skip="k")
        for x in (0.11, 0.48):
            for z0, z1 in ((0.2, 0.75), (0.93, 1.57)):
                quad(p, x, z0, x + 0.29, z1, "paint", srgb("#2e3e4e"), -0.034)
    with piece(a, "small_window", "comes", "home"):
        quad(p, 6.03, 4.19, 6.97, 5.46, "lit", warm(1.0), -0.20)
        for q in ((6.46, 4.19, 6.54, 5.46), (6.03, 4.785, 6.97, 4.865)):
            quad(p, *q, "trim", white, -0.23)
    # Porch: a shed roof on two posts, a lantern
    with at(p, (0, 0, 0)):
        p.add(np.array([(-1.8, -1.9, 3.0), (2.2, -1.9, 3.0), (2.2, 0, 3.6), (-1.8, 0, 3.6), (-1.8, -1.9, 3.3), (2.2, -1.9, 3.3), (2.2, 0, 3.9), (-1.8, 0, 3.9)]), [(4, 5, 6, 7), (0, 1, 5, 4), (3, 0, 4, 7), (1, 2, 6, 5)], "snow", SNOW)
        p.box((-1.75, -1.85, 2.78), (2.15, -0.02, 3.02), "trim", white, skip="k")
    for x in (-1.4, 1.8):
        p.box((x - 0.07, -1.49, f), (x + 0.07, -1.35, 2.8), "trim", white, skip="bt")
    p.box((-1.55, -1.5, -0.4), (1.95, 0, f), *old, skip="bk")
    p.box((-0.75, -1.8, -0.4), (0.85, -1.5, f * 0.66), *old, skip="bk")
    p.box((-0.75, -2.1, -0.4), (0.85, -1.8, f * 0.33), *old, skip="bk")
    quad(p, -0.92, f + 1.6, -0.72, f + 1.95, "lit", glow("#ffc070", 3), -0.1)
    stack(p, 8.9, 4.3, -0.3, 9.0, 0.62, 1.4)
    dots(p, (L - 0.2, -0.62, 6.0), (R + 0.2, -0.62, 6.0), 0.55, MIXED, 2.6)
    dots(p, (L - 0.2, D / 2 - 0.1, 8.75), (R + 0.2, D / 2 - 0.1, 8.75), 0.55, MIXED, 2.6)
    dots(p, (-1.6, -1.95, 3.0), (2.0, -1.95, 3.0), 0.45, MIXED, 2.6, seed=2)
    for lo, hi in (((-9.7, -1.75, 2.95), (-6.65, -1.75, 4.6)), ((-6.65, -1.75, 4.6), (-3.6, -1.75, 2.95))):
        dots(p, lo, hi, 0.55, MIXED, 2.6, seed=1)
    for x in (3.0, 4.4, 5.8, 7.2, -2.55):
        ball(p, (x, -0.7, 0.4), 0.55, "snow", SNOW, 8, 4)
    rest(p, L, R, 0, D, (1.4, 4.15), (0.5, "", 0.6, 0.35), 7)


def smaller(p: Mesh, f: float, white: Tint, slate: Tint) -> None:
    """The room behind the wide window of 1516 in small: there is a table in it, and on the table a road goes round. In metres of the real one."""
    x0, x1, z0, z1, back = 3.35, 6.05, f + 0.55, f + 2.10, 5.2
    for s in (-1, 1):  # shutters, casing, sashes
        quad(p, 4.7 + s * 1.68 - 0.2, z0 - 0.05, 4.7 + s * 1.68 + 0.2, z1 + 0.05, "trim", slate, -0.05)
        p.box((min(4.7 + s * 1.35, 4.7 + s * 1.48), -0.08, z0 - 0.13), (max(4.7 + s * 1.35, 4.7 + s * 1.48), 0.05, z1 + 0.13), "trim", white, skip="k")
        quad(p, 4.7 + s * 0.68 - 0.045, z0, 4.7 + s * 0.68 + 0.045, z1, "trim", white, -0.02)
    for a, b in ((z0 - 0.13, z0), (z1, z1 + 0.13)):
        p.box((x0, -0.08, a), (x1, 0.05, b), "trim", white, skip="klr")
    wall = lambda k: glow("#ffb868", k)
    u0, u1, top = 1.35, 8.42, f + 2.44
    p.poly([(u0, back, f), (u1, back, f), (u1, back, top), (u0, back, top)], "lit", wall(0.25))
    p.poly([(u0, 0.1, f), (u0, back, f), (u0, back, top), (u0, 0.1, top)], "lit", wall(0.21))
    p.poly([(u1, back, f), (u1, 0.1, f), (u1, 0.1, top), (u1, back, top)], "lit", wall(0.23))
    p.poly([(u0, 0.1, f), (u1, 0.1, f), (u1, back, f), (u0, back, f)], "lit", glow("#a05a28", 0.125))
    p.poly([(u0, back, top), (u1, back, top), (u1, 0.1, top), (u0, 0.1, top)], "lit", wall(0.15))
    quad(p, 2.75, f + 1.12, 5.05, f + 1.95, "lit", glow("#16264e", 0.2), back - 0.02)  # his painted night
    for i in range(6):  # six clocks
        n = np.arange(8) * math.pi / 4
        p.poly([(5.72 + 0.43 * i + 0.13 * math.cos(q), back - 0.03, f + 1.9 + 0.13 * math.sin(q)) for q in n], "lit", glow("#fff0d0", 0.45))
    t0, t1, v0, h = 2.75, 5.05, 2.30, f + 1.10
    p.poly([(t0, v0, h), (t1, v0, h), (t1, back, h), (t0, back, h)], "lit", glow("#ffe6cc", 0.31))
    p.poly([(t0, v0, h - 0.3), (t1, v0, h - 0.3), (t1, v0, h), (t0, v0, h)], "lit", glow("#1c3c2c", 0.15))
    c, d, n = np.array((3.9, 3.72)), np.array((0.62, 0.92)), 20
    ring = lambda k, z: np.c_[c[0] + d[0] * k * np.cos(np.arange(n) * 2 * math.pi / n), c[1] + d[1] * k * np.sin(np.arange(n) * 2 * math.pi / n), np.full(n, h + z)]
    p.add(np.vstack([ring(1.0, 0.012), ring(0.84, 0.012)]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "lit", glow("#3a3a42", 0.15))
    for i in range(13):  # thirteen houses, a lamp in each; and before one of them a green light
        q = (i + 0.3) * 2 * math.pi / 13
        x, y = c + d * 1.22 * np.array((math.cos(q), math.sin(q)))
        p.box((x - 0.075, y - 0.05, h), (x + 0.075, y + 0.05, h + 0.07), "lit", glow("#ff9c3c", 0.65), skip="bk")
        p.poly([(x - 0.09, y - 0.07, h + 0.07), (x + 0.09, y - 0.07, h + 0.07), (x + 0.07, y + 0.03, h + 0.12), (x - 0.07, y + 0.03, h + 0.12)], "lit", glow("#fff2e2", 0.4))
    x, y = 4.42, 4.38
    ball(p, (x, y - 0.05, h + 0.16), 0.034, "lit", glow("#30ff70", 6), 6, 4)


def signal(p: Mesh, a: Asset, x: float, y: float) -> None:
    """207 in small, on his small lawn, where it stands outside: mast, target, hoods, ladder, relay box; its green burns by a grain of wheat. In metres of the real one."""
    black, silver = srgb("#131315", "metal"), srgb("#8e9294", "metal")
    with at(p, (x, y, 0.0), 7):
        p.tube([(0, 0, -0.1), (0, 0, 3.42)], 0.065, "metal", 8, silver)
        t = np.linspace(0, 2 * math.pi, 19)[:-1]
        o = np.stack([0.28 * np.cos(t), 2.82 + 0.28 * np.sin(t) + np.where(np.sin(t) > 0, 0.17, -0.17)], -1)
        for v, s in ((-0.12, 1), (-0.07, -1)):
            p.poly([(u, v, w) for u, w in o][::s], "metal", black)
        k = len(o)
        p.add(np.array([(u, v, w) for v in (-0.12, -0.07) for u, w in o]), [(i, k + i, k + (i + 1) % k, (i + 1) % k)[::-1] for i in range(k)], "metal", silver)
        for z in (3.0, 2.64):
            u = np.linspace(-0.4, math.pi + 0.4, 9)
            hood = np.array([(0.115 * math.cos(q), -0.12 - 0.24 * f, z + 0.115 * math.sin(q)) for f in (0.0, 1.0) for q in u])
            fs = [(i, i + 1, 10 + i, 9 + i) for i in range(8)]
            p.add(hood, fs, "metal", black, smooth=True)
            p.add(hood, [q[::-1] for q in fs], "metal", black, smooth=True)
        with at(p, (0, -0.125, 2.64), pitch=90):
            p.lathe([(0.09, 0), (0.0004, 0.02)], "glass_dark", 8, tint=(1.0, 0.16, 0.1, 0))
        p.box((-0.1, -0.075, 2.5), (0.1, 0.1, 3.12), "metal", black, skip="f")
        p.box((-0.15, -0.09, 2.18), (0.15, -0.07, 2.33), "metal", srgb("#c9c5b6", "metal"))
        for s in (-1, 1):
            p.tube([(s * 0.14, 0.55, 0), (s * 0.12, 0.14, 3.0)], 0.022, "metal", 4, silver, caps=False)
        for i in range(8):
            f = (i + 0.6) / 8
            p.tube([(-0.13, 0.55 - 0.41 * f, 3.0 * f), (0.13, 0.55 - 0.41 * f, 3.0 * f)], 0.018, "metal", 3, silver, caps=False)
        p.box((0.36, -0.1, -0.05), (0.72, 0.18, 0.66), "metal", srgb("#7d8584", "metal"), skip="b")
        p.box((0.35, -0.11, 0.66), (0.73, 0.19, 0.74), "snow", SNOW, skip="b")
        ball(p, (0, -0.17, 3.0), 0.10, "lit", (0.10, 1.0, 0.30, 0.95), 10, 6)
        a.lamp("figure", (0, -0.6, 2.9), 0.0016, (0.10, 1.0, 0.30), 0.004, room="living")
        a.bulb("mini", "green", (0, -0.12, 3.0), (0, -1, 0), string=61, clear=True)


# --- What stands in it
def spruce(p: Mesh, x: float, y: float, tall: float, seed: int, snowy: float = 0.75, sides: int = 6) -> None:
    """Wire and bristle, rolled in glue and then in snow: tier over tier of sprays that droop, pale where the flour caught, dark at their tips; on them the snow in lumps, no two alike, and a cap at the top."""
    rng = np.random.default_rng(seed)
    z0 = float(land(x, y)[0]) - 0.002
    near = tall > 0.2 or sides > 6
    levels, h, wide = [], 0.12, 1.0  # each tier begins where the one below it stops hiding the stem
    while h < 0.92:
        levels.append((tall * h, tall * 0.235 * wide))
        h += (0.62 if near else 0.80 if sides > 5 else 0.98) * 0.235 * wide
        wide = 1 - 0.88 * (h - 0.12) / 0.82
    r = tall * 0.235
    green = float(rng.uniform(0.8, 1.15))
    u0, v0, u1, v1 = 0.29, 0.73, 0.71, 0.94
    """The small spray on the sheet: its stem at the right."""
    with at(p, (x, y, z0), float(rng.uniform(0, 360)), pitch=float(rng.normal(0, 1.6)), roll=float(rng.normal(0, 1.6))):
        fine = sides > 5
        p.lathe([(tall * 0.016, 0), (tall * 0.014, tall * 0.13)], "wood_raw", 5 if fine else 3, tint=srgb("#4a3626", "wood_raw"))
        p.lathe([(r * 0.12, tall * 0.11), (r * 0.40, tall * 0.13), (tall * 0.003, tall * 0.96)][0 if fine else 1 :], "needles", 5 if fine else 4, tint=(0.20 * green, 0.24 * green, 0.20 * green, 0))
        for i, (lo, wide) in enumerate(levels):
            around = max(4 if sides > 4 else 3, round(sides * (0.55 + 0.45 * wide / r)))
            a = np.arange(around) / around * 2 * math.pi + i * 2.4 + rng.uniform(-0.16, 0.16, around)
            for t in a:
                c, q = math.cos(t), math.sin(t)
                half, out = wide * math.sin(math.pi / around) * float(rng.uniform(1.15, 1.4)), wide * float(rng.uniform(1.0, 1.24))
                r0, z_in, z_out = wide * 0.06, lo + wide * float(rng.uniform(0.85, 1.05)), lo - wide * float(rng.uniform(0.04, 0.16))
                spot_ = lambda d, w, up=0.0, c=c, q=q, r0=r0, z_in=z_in, z_out=z_out, out=out: (d * c + w * q, d * q - w * c, z_in + (z_out - z_in) * (d - r0) / (out - r0) + up)
                g = green * float(rng.uniform(0.85, 1.15))
                pale, dark = (min(1.0, 0.80 * g), min(1.0, 0.86 * g), min(1.0, 0.84 * g), 0), (0.44 * g, 0.54 * g, 0.44 * g, 0)
                p.add(np.array([spot_(r0, half), spot_(out, half), spot_(out, -half), spot_(r0, -half)]), [(0, 1, 2, 3)], "sprig", np.array([pale, dark, dark, pale]), np.array([(u1, v0), (u0, v0), (u0, v1), (u1, v1)]))
                if rng.random() < snowy:  # a lump of snow on it, five-cornered, thicker toward the stem
                    m, w = wide * float(rng.uniform(0.46, 0.66)), half * float(rng.uniform(0.52, 0.86))
                    k = rng.uniform(0.75, 1.2, 5)
                    o = [spot_(m + wide * 0.36 * k[e] * math.cos(h), w * k[e] * math.sin(h), 0.0009 + wide * 0.035 * (1 - math.cos(h)) / 2) for e, h in enumerate(np.arange(5) * 1.2566 + 0.3)]
                    p.poly(o[::-1], "snow", SNOW)
        p.lathe([(r * 0.085, tall * 0.945), (r * 0.06, tall * 0.98), (0.0003, tall * 1.005)][0 if fine else 1 :], "snow", 4 if fine else 3, tint=SNOW)


def bare_tree(p: Mesh, x: float, y: float, tall: float, seed: int) -> None:
    """A maple out of a twig from the hedge: trunk, five boughs, two forks each, snow along the upper side of the thick ones."""
    rng = np.random.default_rng(seed)
    z0 = float(land(x, y)[0]) - 0.003
    bark = dim(srgb("#5a4a3e", "wood_raw"), float(rng.uniform(0.8, 1.3)))
    base, top = np.array([x, y, z0]), np.array([x + rng.normal(0, tall * 0.05), y + rng.normal(0, tall * 0.05), z0 + tall * 0.62])
    p.tube([base, (base + top) / 2 + (rng.normal(0, tall * 0.012), 0, 0), top], [tall * 0.030, tall * 0.022, tall * 0.012], "wood_raw", 5, bark, caps=False)
    for i in range(5):
        f = rng.uniform(0.45, 1.0)
        s = base + (top - base) * f
        t = i * 1.05 + rng.uniform(-0.4, 0.4)
        way = np.array([math.cos(t), math.sin(t), rng.uniform(0.7, 1.4)])
        way /= np.linalg.norm(way)
        e = s + way * tall * rng.uniform(0.28, 0.42)
        m = (s + e) / 2
        p.tube([s, e], [tall * 0.010, tall * 0.0025], "wood_raw", 3, bark, caps=False)
        for k in (-1, 1):
            w2 = way + np.array([-way[1], way[0], 0]) * k * 0.7 + (0, 0, 0.15)
            p.tube([m, m + w2 / np.linalg.norm(w2) * tall * rng.uniform(0.14, 0.24)], [tall * 0.006, tall * 0.002], "wood_raw", 3, bark, caps=False)


def woods(p: Mesh) -> None:
    """All of the plan's trees that fall on the table, and more along the edge, thick as he could get them; none on the line, in a house, on the road."""
    lots = [on_lot(lot, 0.3, 4.0)[:2] for lot in PLAN["lots"]]
    x0, y0, x1, y1 = TABLE
    line = course()[:, :2]
    line = line[(line[:, 1] < y1) & (line[:, 0] > x0 - 0.1) & (line[:, 0] < x1 + 0.4) & (line[:, 1] > y0 - 0.1)]
    street = stretch("street", 0, 99)[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(street, axis=0).T))]
    fine = np.stack([np.interp(np.arange(0, s[-1], 0.03), s, street[:, k]) for k in (0, 1)], -1)
    been: list[tuple[float, float, float]] = []

    def free(x: float, y: float, r: float, yard: bool) -> bool:
        if not (x0 + 0.015 < x < x1 - 0.015 and y0 + 0.015 < y < y1 - 0.012):
            return False
        if x > x1 - 0.40 and y < y0 + 0.14:  # the slate stands there
            return False
        if np.hypot(*(fine - (x, y)).T).min() < 0.034 + r * 0.75 or float(near_road(np.array(x), np.array(y))) < 0.075 + r * 0.5:
            return False
        for (a, b), lot in zip(lots, PLAN["lots"], strict=True):  # not in its walls
            t = math.radians(turned(lot["yaw"]))
            u, v = (x - a) * math.cos(t) + (y - b) * math.sin(t), -(x - a) * math.sin(t) + (y - b) * math.cos(t)
            if abs(u) < 0.195 + r * 0.4 and abs(v) < 0.078 + r * 0.5:
                return False
            if not yard and abs(u) < 0.17 and -0.24 < v < 0:
                return False
        return all(math.hypot(x - a, y - b) > (r + c) * 0.62 for a, b, c in been)
    rng = np.random.default_rng(16)
    todo = [(*spot(t["x"], t["z"]), t["kind"], t["where"] in ("yard", "street", "park", "ridge")) for t in PLAN["trees"] if abs(t["x"]) < 100 and abs(t["z"]) < 82 and t["where"] != "under"]
    todo += [(float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)), str(rng.choice(["spruce", "spruce", "spruce", "maple"])), False) for _ in range(230)]
    pane_ = np.array(on_lot(next(q for q in PLAN["lots"] if q["name"] == "engineer"), 4.7, 0)[:2])

    def hides(x: float, y: float, r: float) -> bool:
        """Before the wide window of his own he has left a gap toward wherever one can stand and look in."""
        for eye in ((3.0, 2.0), (3.9, 2.0), (4.7, 2.0), (5.4, 2.6), (5.4, 3.5)):
            d = np.array(eye) - pane_
            d /= np.hypot(*d)
            t = float(np.clip((np.array((x, y)) - pane_) @ d, 0, 0.75))
            if math.hypot(*(np.array((x, y)) - pane_ - d * t)) < 0.03 + r * 0.8:
                return True
        return False
    many = 0
    twigs = 0
    for i, (x, y, kind, yard) in enumerate(todo):
        conifer = kind.startswith("spruce")
        inside = np.hypot((x - MID[0]) / 0.62, (y - MID[1]) / 0.92) < 1
        if not yard and inside:
            continue
        tall = float(rng.uniform(0.10, 0.175)) if conifer else float(rng.uniform(0.11, 0.17))
        r = tall * (0.24 if conifer else 0.16)
        if hides(x, y, r) or not free(x, y, r, yard):
            continue
        if not conifer:
            twigs += 1
            if twigs > 58:
                continue
        been.append((x, y, r))
        many += 1
        rim = min(x - x0, x1 - x, y - y0) < 0.30  # what one can bend down to
        if conifer:
            spruce(p, x, y, tall, i, sides=6 if rim else 4)
        else:
            bare_tree(p, x, y, tall, i)
    print("  trees on the table", many, flush=True)


def great(p: Mesh, a: Asset) -> None:
    """The great tree in the park, hung with bulbs that burn: grains of wheat off a string of the year he began."""
    x, y = spot(8.5, 8.0)
    spruce(p, x, y, 0.235, 3, 0.6, 8)
    z0 = float(land(x, y)[0])
    rng = np.random.default_rng(2)
    n = 44
    for i in range(n):
        f = (i + 0.5) / n
        t = i * 2.399
        r = 0.062 * (1 - f) + 0.004
        a.bulb("mini", MIXED[(i * 3 + i // 5) % 5], (x + r * math.cos(t), y + r * math.sin(t), z0 + 0.03 + 0.195 * f + float(rng.normal(0, 0.002))), (math.cos(t), math.sin(t), 0.2), string=60)
    with at(p, (x, y, z0 + 0.237)):
        for k in range(4):
            with at(p, yaw=k * 45):
                p.poly([(-0.011, 0, 0.004), (0, 0, -0.004), (0.011, 0, 0.004), (0, 0, 0.018)], "lit", glow("#ffd080", 3))
                p.poly([(-0.011, 0, 0.004), (0, 0, 0.018), (0.011, 0, 0.004), (0, 0, -0.004)], "lit", glow("#ffd080", 3))
    a.lamp("figure", (x, y - 0.03, z0 + 0.13), 0.012, (1.0, 0.36, 0.16), 0.03, room="living")


def park(p: Mesh) -> None:
    """The pond, swept for skating; the warming hut; two benches of matchwood."""
    t = np.linspace(0, 2 * math.pi, 41)[:-1]
    k = 1 + 0.09 * np.sin(3 * t + 0.6) + 0.05 * np.sin(5 * t)
    q = [spot(POND["x"] + POND["a"] * 1.03 * r * math.cos(u), POND["z"] + POND["b"] * 1.03 * r * math.sin(u)) for r, u in zip(k, t, strict=True)]
    z = GROUND - 0.0095
    p.poly([(x, y, z + 0.003) for x, y in q], "ice", (0.42, 0.5, 0.58, 0))
    for i in range(9):  # what skates have written on it
        u, r = i * 0.7, 0.35 + 0.05 * (i % 4)
        c = np.array([spot(POND["x"] + POND["a"] * r * math.cos(v), POND["z"] + POND["b"] * r * math.sin(v) + 0.6 * (i % 3)) for v in np.linspace(u, u + 1.6, 9)])
        e = np.gradient(c, axis=0)
        e = np.c_[-e[:, 1], e[:, 0]] / np.maximum(np.hypot(*e.T), 1e-9)[:, None] * 0.0005
        n = len(c)
        p.add(np.vstack([raise_(c + e, z + 0.0034), raise_(c - e, z + 0.0034)]), [(j, j + 1, n + j + 1, n + j)[::-1] for j in range(n - 1)], "snow", dim(SNOW, 0.9))
    hx, hy = spot(-35.5, 5.5)
    with at(p, (hx, hy, float(land(hx, hy)[0])), turned(1.35), scale=NEAR):
        body(p, (("side", -2.0, 2.0, -1.4, 1.4, 2.3, 0.55),), side("#6a3a26", "siding_wide"), srgb("#e4e0d4", "trim"))
        pane(p, 1.0, 1.0, 0.8, 0.8, 1.2, -1.4)
        quad(p, -1.1, 0, -0.2, 1.95, "paint", srgb("#2c4433"), -1.45)
        stack(p, 1.3, 0.5, 2.6, 4.0, 0.3, 0.3)


def things(p: Mesh, a: Asset) -> None:
    """What stands along the road and on the lawns in the plan, as far as one would make it at that size."""
    lots = {lot["name"]: lot for lot in PLAN["lots"]}
    cars = ("van", "wagon", "sedan_old", "sedan_new", "pickup", "sedan_buried")
    for t in PLAN["things"]:
        name, (x, y) = t["asset"], spot(t["x"], t["z"])
        if t.get("lot"):
            lot = lots[t["lot"]]
            c, s = math.cos(lot["yaw"]), math.sin(lot["yaw"])
            dx, dz = t["x"] - lot["x"], t["z"] - lot["z"]
            x, y, _ = on_lot(lot, dx * c - dz * s, -(dx * s + dz * c))
        z = float(land(x, y)[0])
        with at(p, (x, y, z), turned(t["yaw"]), scale=NEAR):
            if name in cars:
                small(p, name, 420)
            elif name == "streetlamp":
                p.tube([(0, 0, -0.2), (0, 0, 6.6), (0, -0.4, 7.1), (0, -1.6, 7.3)], [0.10, 0.075, 0.06, 0.05], "metal", 6, srgb("#6a6e6c", "metal"))
                p.box((-0.2, -2.3, 7.2), (0.2, -1.5, 7.42), "metal", srgb("#6a6e6c", "metal"))
                quad_ = [(-0.17, -1.55, 7.19), (0.17, -1.55, 7.19), (0.17, -2.25, 7.19), (-0.17, -2.25, 7.19)]
                p.poly(quad_, "lit", (1.0, 0.36, 0.05, 0.9))
                ball(p, (0, -1.9, 7.14), 0.17, "lit", (1.0, 0.40, 0.07, 0.9), 8, 4)
                a.lamp("figure", (0, -1.9, 6.6), 0.0060, (1.0, 0.42, 0.10), 0.006, room="living")
            elif name.startswith("snowman"):
                k = 0.6 if name == "snowman_small" else 1.0
                for h, r in ((0.35, 0.42), (0.95, 0.31), (1.42, 0.21)):
                    ball(p, (0, 0, h * k), r * k, "snow", SNOW, 8, 5)
                p.lathe([(0.24 * k, 1.58 * k), (0.15 * k, 1.6 * k), (0.15 * k, 1.85 * k), (0.0004, 1.86 * k)], "paint", 8, tint=srgb("#1c1c20"))
            elif name.startswith("mailbox"):
                p.box((-0.05, -0.05, -0.1), (0.05, 0.05, 1.0), "wood_raw", srgb("#6a5040", "wood_raw"), skip="b")
                p.box((-0.1, -0.28, 1.0), (0.1, 0.22, 1.25), "metal", srgb("#3a3e42", "metal"))
                p.box((-0.11, -0.29, 1.25), (0.11, 0.23, 1.33), "snow", SNOW, skip="b")
            elif name == "bus_shelter":
                p.box((-1.6, 0.6, 0), (1.6, 0.7, 2.3), "glass_dark", PLAIN)
                p.box((-1.7, -0.7, 2.3), (1.7, 0.8, 2.6), "snow", SNOW)
            elif name == "snowfort":
                for i in range(7):
                    u = i * 0.45
                    p.box((1.3 * math.cos(u) - 0.25, 1.3 * math.sin(u) - 0.25, 0), (1.3 * math.cos(u) + 0.25, 1.3 * math.sin(u) + 0.25, 0.7), "snow", SNOW, skip="b")


def drives(p: Mesh) -> None:
    """A drive to every garage, cleared more or less; a walk to every door."""
    for lot in PLAN["lots"]:
        for x, w, k in ((lot["drive"], lot["wide"] * 0.46, 0.62), (0.0 if lot["name"] != "show" else 0.4, 0.55, 0.8)):
            q = np.array([on_lot(lot, x, y)[:2] for y in np.linspace(-0.6 if w > 1 else -1.6, -10.45, 6)])
            strip(p, q, -w * NEAR, w * NEAR, 0.0016, "asphalt" if lot["name"] != "dark" else "snow", (k, k * 1.03, k * 1.1, 0.1) if lot["name"] != "dark" else dim(SNOW, 0.94))


def prints(p: Mesh) -> None:
    """Out of the woods behind the houses on the left, down between two of them, over the road, and up the walk of 1516. A quarter of a millimetre deep. Nobody has asked him whose."""
    lots = {lot["name"]: lot for lot in PLAN["lots"]}
    me = lots["engineer"]
    road_ = on_lot(me, 0.1, -14.5)[:2]
    way = [(TABLE[0] + 0.30, MID[1] - 0.12), spot(-16.0, 36.0), spot(-24.0, 27.5), spot(-33.0, 12.0), spot(-44.0, -6.0), spot(-49.0, -17.0), road_, on_lot(me, 0.1, -9.0)[:2], on_lot(me, 0.05, -2.3)[:2]]
    q = np.array(way)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.arange(0, s[-1], 0.0105)
    c = np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], -1)
    c = np.stack([np.convolve(np.pad(c[:, k], 6, mode="edge"), np.ones(13) / 13, "valid") for k in (0, 1)], -1)
    d = np.gradient(c, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    e = np.c_[-d[:, 1], d[:, 0]]
    z = land(c[:, 0], c[:, 1])
    on_road = near_road(c[:, 0], c[:, 1]) < 0.062
    for i in range(len(c)):
        m = c[i] + e[i] * (0.0016 if i % 2 else -0.0016)
        a, b = d[i] * 0.0026, e[i] * 0.0011
        v = [(*(m - a - b * 0.8), z[i]), (*(m + a - b), z[i]), (*(m + a + b), z[i]), (*(m - a + b * 0.8), z[i])]
        p.poly([(u, w, h + (0.0031 if on_road[i] else 0.0021)) for u, w, h in v][::-1] if np.cross(a, b) < 0 else [(u, w, h + (0.0031 if on_road[i] else 0.0021)) for u, w, h in v], "snow", (0.17, 0.19, 0.25, 0) if not on_road[i] else (0.5, 0.5, 0.52, 0))


# --- What carries it
def frame(a: Asset) -> None:
    """Two-by-fours, screwed, not nailed; green boards round it with a cap of oak; below, on a shelf, boxes, each with a tag."""
    p = a.near
    x0, y0, x1, y1 = TABLE
    pine: Tint = (0.62, 0.56, 0.48, 0.05)
    top = GROUND - 0.006
    for (ax, ay), (bx, by) in (((x0, y1), (x0, y0)), ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1))):
        yaw = math.degrees(math.atan2(by - ay, bx - ax))
        long = math.hypot(bx - ax, by - ay)
        with at(p, (ax, ay, 0), yaw):
            p.box((0, -0.018, 0.90), (long, 0, top), "paint", GREEN, skip="kt")
            p.box((-0.018 if ay != y1 else 0, -0.024, top - 0.002), (long + 0.018 if by != y1 else long, 0.006, top + 0.010), "oak", WOOD, skip="b")
            p.box((0, 0, 0.90), (long, 0.02, 0.902), "wood_raw", pine)
            for u in (0.0, long):  # rubbed down to the wood where one goes round the corner, and all along under the cap
                p.box((u - 0.0045, -0.0186, 0.90), (u + 0.0045, 0.0045, top - 0.002), "wood_raw", (0.75, 0.68, 0.56, 0.1), skip="kbt")
            n = round(long / 0.72)
            for i in range(1, n):  # a batten over every joint
                p.box((long * i / n - 0.02, -0.026, 0.90), (long * i / n + 0.02, -0.018, top - 0.002), "paint", dim(GREEN, 1.1), skip="k")
    p.poly([(x0, y1, 0.905), (x1, y1, 0.905), (x1, y0, 0.905), (x0, y0, 0.905)], "wood_raw", dim(pine, 0.7))
    for x in (x0 + 0.06, (x0 + x1) / 2, x1 - 0.06):
        for y in (y0 + 0.08, (y0 + y1) / 2, y1 - 0.06):
            p.box((x - 0.044, y - 0.019, 0), (x + 0.044, y + 0.019, 0.905), "wood_raw", dim(pine, 0.9 + 0.1 * math.sin(x * 7 + y * 5)), skip="bt")
        p.box((x - 0.019, y0 + 0.06, 0.80), (x + 0.019, y1, 0.89), "wood_raw", pine, skip="k")
    # The shelf below, and what is kept there
    p.box((x0 + 0.05, y0 + 0.12, 0.20), (x1 - 0.05, y1 - 0.02, 0.222), "wood_raw", dim(pine, 0.95), skip="b")
    rng = np.random.default_rng(8)
    sides = ([(x0 + 0.09, y, -90) for y in np.arange(y0 + 0.78, y1 - 0.2, 0.47)], [(x1 - 0.09, y, 90) for y in np.arange(y0 + 0.78, y1 - 0.2, 0.47)], [(x, y0 + 0.16, 0) for x in np.arange(x0 + 0.42, x1 - 0.3, 0.47)])
    k = 0
    for row in sides:
        for x, y, yaw in row:
            k += 1
            w, h = float(rng.uniform(0.32, 0.42)), float(rng.uniform(0.18, 0.30))
            with at(p, (float(x), float(y), 0.222), yaw + float(rng.normal(0, 2))):
                box_of(p, w, 0.34, h, k)
    a.solid_box(x0, y0, x1, y1, 1.2)


def box_of(p: Mesh, w: float, d: float, h: float, k: int) -> None:
    """A carton as they come from the paper merchant's, front at y 0, standing on z 0, its lid put on, its label typed and pasted square."""
    t = dim(srgb(("#9a7850", "#8a6a48", "#6f7a72", "#a4865c")[k % 4], "paper"), 0.92 + 0.05 * (k % 3))
    p.box((-w / 2, 0, 0), (w / 2, d, h - 0.045), "paper", t, skip="bt")
    p.box((-w / 2 - 0.004, -0.004, h - 0.055), (w / 2 + 0.004, d + 0.004, h), "paper", dim(t, 0.92), skip="b")
    if k % 5 == 3:
        return
    lx = 0.0 if k % 3 else -w * 0.18
    quad(p, lx - 0.055, h * 0.32, lx + 0.055, h * 0.32 + 0.06, "paper", (0.95, 0.92, 0.82, 0), -0.0012)
    for z, u in ((0.044, 0.045), (0.028, 0.03 + 0.01 * (k % 3)), (0.014, 0.038 - 0.012 * (k % 2))):  # typed: one sees that it is a list, not what
        quad(p, lx - 0.045, h * 0.32 + z, lx - 0.045 + 2 * u, h * 0.32 + z + 0.0042, "paper", ink("#26282e"), -0.002)
    quad(p, lx - 0.055, h * 0.32 + 0.054, lx + 0.055, h * 0.32 + 0.06, "paper", ink("#8a2a24"), -0.0018)


def sky(p: Mesh) -> None:
    """Behind it on the wall a sheet of hardboard: a winter night, painted by him, hills by her, and a moon somebody small was allowed to do."""
    x0, x1, z0, z1 = TABLE[0], 5.33, GROUND, 1.80
    ports = [(HOLES[n].a - 0.036, 0.0, HOLES[n].b + 0.036, HOLES[n].z1 + 0.026) for n in ("p_out", "p_back")]
    y = TABLE[3] - 0.012
    tone = lambda z, x: (0.016 + 0.014 * (1 - z) ** 2, 0.026 + 0.022 * (1 - z) ** 1.6, 0.075 + 0.045 * (1 - z) + 0.004 * math.sin(x * 5), 0.0)
    xs = sorted({x0, x1, *(v for q in ports for v in (q[0], q[2])), *np.linspace(x0, x1, 9)})
    zs = sorted({z0, z1, ports[0][3], *np.linspace(z0, z1, 7)})
    for (a, b) in pairwise(xs):
        for (c, d) in pairwise(zs):
            if any(q[0] - 1e-6 < (a + b) / 2 < q[2] and (c + d) / 2 < q[3] for q in ports):
                continue
            v = [(a, y, c), (b, y, c), (b, y, d), (a, y, d)]
            p.add(np.array(v), [range(4)], "plaster", np.array([tone((k[2] - z0) / (z1 - z0), k[0]) for k in v]))
    cut = lambda u, z: not any(q[0] < u < q[2] and z < q[3] for q in ports)
    for k, (base, amp, col) in enumerate(((0.30, 0.055, (0.055, 0.078, 0.145, 0)), (0.22, 0.045, (0.036, 0.055, 0.090, 0)), (0.17, 0.02, (0.012, 0.021, 0.023, 0)))):  # hills, nearer hills, the wood's edge
        u = np.linspace(x0, x1, 47)
        h = z0 + base + amp * np.sin(u * 2.3 + k * 2) + amp * 0.5 * np.sin(u * 5.1 + k) + (0.018 * np.where(np.arange(47) % 2, 1, -1) if k == 2 else 0)
        yy = y - 0.0012 * (k + 1)
        for i in range(46):
            lo = max(z0, *(q[3] for q in ports if q[0] < (u[i] + u[i + 1]) / 2 < q[2]), z0)
            if min(h[i], h[i + 1]) > lo:
                p.poly([(u[i], yy, lo), (u[i + 1], yy, lo), (u[i + 1], yy, h[i + 1]), (u[i], yy, h[i])], "plaster", col)
    rng = np.random.default_rng(12)
    for _ in range(46):  # stars, each with the point of a brush
        u, z, r = float(rng.uniform(x0 + 0.03, x1 - 0.03)), float(rng.uniform(z0 + 0.36, z1 - 0.02)), float(rng.uniform(0.0011, 0.0026))
        if cut(u, z):
            p.poly([(u - r, y - 0.0008, z), (u, y - 0.0008, z - r), (u + r, y - 0.0008, z), (u, y - 0.0008, z + r)], "trim", (0.55, 0.55, 0.48, 0))
    t = np.arange(18) / 18 * 2 * math.pi
    wob = 0.045 * (1 + 0.06 * np.sin(3 * t + 1) + 0.04 * np.sin(5 * t))
    p.poly([(3.35 + r * math.cos(q), y - 0.001, z0 + 0.565 + r * math.sin(q)) for r, q in zip(wob, t, strict=True)], "trim", srgb("#e0c878", "trim"))
    for dx, dz, r in ((-0.014, 0.012, 0.005), (0.014, 0.014, 0.0045)):
        p.poly([(3.35 + dx + r * math.cos(q), y - 0.0016, z0 + 0.565 + dz + r * math.sin(q)) for q in t[::2]], "paint", (0.12, 0.1, 0.05, 0))
    m = np.linspace(-2.6, -0.5, 9)
    for a_, b_ in pairwise(m):
        p.poly([(3.35 + r * math.cos(q), y - 0.0016, z0 + 0.565 + r * math.sin(q)) for r, q in ((0.026, a_), (0.026, b_), (0.0225, b_), (0.0225, a_))], "paint", (0.12, 0.1, 0.05, 0))
    p.box((x0 - 0.012, y - 0.004, z0), (x0, TABLE[3], z1 + 0.012), "oak", WOOD, skip="k")
    p.box((x1, y - 0.004, z0), (x1 + 0.012, TABLE[3], z1 + 0.012), "oak", WOOD, skip="k")
    p.box((x0 - 0.012, y - 0.008, z1), (x1 + 0.012, TABLE[3], z1 + 0.012), "oak", WOOD, skip="k")


def the_line(p: Mesh) -> None:
    """The street's part of it: stone dust under the sleepers, poles beside it, a gusset where it leaves the table for the wall."""
    out, back = reach("street", 1, TABLE[3], 0), reach("street", 1, TABLE[3], -1)
    for q in (stretch("street", 0.0, out), stretch("street", back, 10.54)):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        t = np.unique(np.r_[np.arange(0, s[-1], 0.045), s[-1]])
        fine = np.stack([np.interp(t, s, q[:, k]) for k in range(3)], -1)
        ribbon(p, fine - (0, 0, BED - 0.0012), -0.021, 0.021, -0.002, 0, "concrete", srgb("#6e6a64", "concrete"), "t")
        rails(p, q, 0.0235, 9)
    # Off the table's corner on to the shelf along the wall
    x1, y1 = TABLE[2], TABLE[3]
    top = GROUND - 0.0012
    v = [(x1, 4.70), (5.42, y1 - 0.215), (5.42, y1), (x1, y1)]
    p.poly([(x, y, top) for x, y in v], "oak", WOOD)
    p.poly([(x, y, top - 0.02) for x, y in v][::-1], "oak", dim(WOOD, 0.7))
    p.poly([(v[0][0], v[0][1], top - 0.02), (v[1][0], v[1][1], top - 0.02), (v[1][0], v[1][1], top), (v[0][0], v[0][1], top)], "oak", WOOD)
    fork(p, (5.34, 5.07, LOW_), 180)
    # Poles: crossarm, four beads of glass, wires one does not see
    q = stretch("street", 0.5, out - 0.12)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    e = sideways(q)
    for t in np.arange(0.12, s[-1], 0.36):
        c = np.array([np.interp(t, s, q[:, k]) for k in range(3)])
        w = np.array([np.interp(t, s, e[:, k]) for k in range(3)])
        x, y = (c + w * 0.045)[:2]
        if not (TABLE[0] + 0.01 < x < TABLE[2] - 0.01):
            x, y = (c - w * 0.045)[:2]
        z = GROUND - 0.004
        with at(p, (x, y, z), math.degrees(math.atan2(w[1], w[0]))):
            p.tube([(0, 0, 0), (0, 0, 0.118)], [0.0022, 0.0015], "wood_raw", 6, srgb("#4a3626", "wood_raw"))
            for h in (0.104, 0.093):
                p.box((-0.015, -0.0011, h), (0.015, 0.0011, h + 0.0022), "wood_raw", srgb("#4a3626", "wood_raw"))
                for u in (-0.0125, -0.006, 0.006, 0.0125):
                    p.box((u - 0.0009, -0.0009, h + 0.0022), (u + 0.0009, 0.0009, h + 0.0052), "glaze", srgb("#5aa09a", "glaze"), skip="b")


# --- The desk, and the wires
def desk(a: Asset) -> None:
    """At the window side, where he stands: a desk of green steel with a sloping face. On it the plan of the whole line in white, a lens in each stretch, five levers with brass handles and a latch each, a row of labels."""
    p = a.near
    x0, x1, y1 = 3.20, 4.30, TABLE[1] - 0.018
    y0, z0, z1 = y1 - 0.30, 0.875, 1.03
    side = [(y1, 0.72), (y0, 0.76), (y0, z0), (y1 - 0.02, z1), (y1, z1)]
    for x, s in ((x0, 1), (x1, -1)):
        p.poly([(x, y, z) for y, z in side][::s], "paint", GREEN)
    v = np.array([(x, y, z) for x in (x0, x1) for y, z in side])
    p.add(v, [(i, i + 1, 6 + i, 5 + i)[::-1] for i in range(4)], "paint", GREEN)
    for y, z in (side[1], side[2]):  # its edges, bright where hands and hips have been
        p.tube([(x0 - 0.0005, y - 0.0005, z), (x1 + 0.0005, y - 0.0005, z)], 0.0022, "metal", 6, srgb("#7a7c74", "metal"))
    pitch = math.degrees(math.atan2(z1 - z0, y1 - 0.02 - y0))
    long = math.hypot(z1 - z0, y1 - 0.02 - y0)
    with at(p, ((x0 + x1) / 2, y0, z0), pitch=pitch):  # x across, y up the slope, z out of it
        wide = (x1 - x0) / 2
        for u0, u1, w0, w1 in ((-wide, wide, 0, 0.012), (-wide, wide, long - 0.012, long), (-wide, -wide + 0.012, 0, long), (wide - 0.012, wide, 0, long)):
            p.box((u0, w0, 0), (u1, w1, 0.006), "chrome", BRASS, skip="b")
        level(p, -wide + 0.012, 0.12, wide - 0.012, long - 0.012, 0.0012, "paint", (0.018, 0.022, 0.020, 0))
        # The line as it runs through the house, to scale
        q = course()[::9, :2]
        q = np.vstack([q, q[:1]])
        k = 0.0715
        c = (q - ((q[:, 0].min() + q[:, 0].max()) / 2, (q[:, 1].min() + q[:, 1].max()) / 2)) * (k, k * 0.52) + (0, 0.12 + (long - 0.132) / 2)
        e = np.gradient(c, axis=0)
        e = np.c_[-e[:, 1], e[:, 0]] / np.maximum(np.hypot(*e.T), 1e-9)[:, None] * 0.0014
        n = len(c)
        p.add(np.vstack([raise_(c - e, 0.0022), raise_(c + e, 0.0022)]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "trim", (0.52, 0.5, 0.44, 0))
        for i, on in ((3, 0), (20, 0), (38, 0), (52, 0), (64, 0), (78, 0), (88, 1), (97, 0), (118, 0), (146, 0)):
            u, w = c[i % n]
            p.lathe([(0.0062, 0.0012), (0.0062, 0.004), (0.0048, 0.0045)], "chrome", 12, (u, w, 0), BRASS)
            tint = (0.10, 1.0, 0.30, 0.42) if on else (0.45, 0.07, 0.05, 0)
            p.lathe([(0.0047, 0.004), (0.003, 0.0062), (0.0003, 0.007)], "lit" if on else "glass_dark", 10, (u, w, 0), tint)
        for i in range(5):  # levers in their quadrants: the third one lies the other way
            with at(p, (-0.36 + 0.115 * i, 0.062, 0)):
                p.box((-0.008, -0.045, 0), (0.008, 0.045, 0.004), "metal", IRON, skip="b")
                with at(p, (0, 0, 0.002), pitch=-24 if i == 2 else 24):
                    p.tube([(0, 0, 0), (0, 0, 0.075)], [0.0042, 0.0032], "metal", 8, STEEL)
                    p.lathe([(0.0032, 0.072), (0.0062, 0.08), (0.0068, 0.095), (0.0056, 0.108), (0.0025, 0.113), (0.0003, 0.1135)], "chrome", 14, tint=BRASS)
                    p.tube([(0, 0.004, 0.03), (0, 0.010, 0.055), (0, 0.011, 0.088)], 0.0013, "metal", 5, STEEL)
                quad_ = [(-0.03, -0.058, 0.0016), (0.03, -0.058, 0.0016), (0.03, -0.047, 0.0016), (-0.03, -0.047, 0.0016)]
                p.poly(quad_, "trim", (0.52, 0.5, 0.42, 0))
                level(p, -0.022, -0.0545, 0.010 + 0.004 * (i % 3), -0.0505, 0.0022, "paint", (0.02, 0.02, 0.025, 0))
        with at(p, (0.27, 0.062, 0)):  # the knob the trains go by
            p.lathe([(0.034, 0), (0.034, 0.003), (0.030, 0.004)], "paint", 28, tint=(0.02, 0.022, 0.02, 0))
            for i in range(11):
                t = math.radians(225 - 27 * i)
                p.poly([(math.cos(t + s) * r, math.sin(t + s) * r, 0.0046) for r, s in ((0.025, -0.03), (0.031, -0.025), (0.031, 0.025), (0.025, 0.03))], "trim", (0.52, 0.5, 0.44, 0))
            p.lathe([(0.021, 0.004), (0.0205, 0.016), (0.018, 0.019), (0.0003, 0.0195)], "plastic", 20, tint=srgb("#17171a", "plastic"))
            with at(p, yaw=-50):
                p.box((-0.0012, 0.004, 0.0195), (0.0012, 0.020, 0.0203), "trim", (0.55, 0.53, 0.46, 0), skip="b")
        with at(p, (0.42, 0.062, 0)):  # a bell from a tower: one beat, two beats
            p.lathe([(0.040, 0), (0.040, 0.006), (0.034, 0.012)], "oak", 24, tint=(0.3, 0.28, 0.28, 0.05))
            p.lathe([(0.012, 0.012), (0.012, 0.02), (0.035, 0.021), (0.0365, 0.026), (0.031, 0.038), (0.018, 0.047), (0.004, 0.05), (0.004, 0.054), (0.0003, 0.056)], "chrome", 24, tint=BRASS)
    a.solid_box(x0, y0, x1, TABLE[1], 1.0)
    # Every wire he ever laid comes out of the desk's bottom in a comb and goes up under the table
    for i in range(12):
        u = 3.36 + 0.07 * i
        cable(p, [(u, y0 + 0.10, 0.765), (u + 0.01, y0 + 0.13, 0.70 - 0.004 * (i % 3)), (u + 0.02, y1 + 0.05, 0.70), (u + 0.03, y1 + 0.12, 0.80)], 0.0016, srgb(("#a83020", "#2a4a9a", "#c8a020", "#1c1c20", "#2f7a3a", "#d8d4c8")[i % 6], "plastic"), 4, 3)


def wires(a: Asset) -> None:
    """The pair from the signal in the lawn. In through the window's frame on two insulators, across over one's head, on to two more at the table's corner, down the post in porcelain cleats toward a slate with ten brass posts. Eight have a wire each,
    tied and tagged. The two that are meant for these are empty, and the pair stops a hand short of them."""
    p = a.near
    patina = srgb("#5f8f7c", "metal")
    bare = srgb("#c87a4a", "chrome")
    # Where they come in: a board beside the window, at the height of its head
    wx, wz = 6.62, 1.98
    with at(p, (wx, Y0, wz), 180):  # the room lies toward +y here
        p.bevel_box((-0.13, -0.022, -0.045), (0.13, 0.0, 0.045), 0.004, "oak", (0.33, 0.32, 0.32, 0.08))
    pins = []
    for s in (-1, 1):
        with at(p, (wx + s * 0.075, Y0 + 0.022, wz), pitch=-62):
            insulator(p, 0.62)
        g = (wx + s * 0.075, Y0 + 0.022 + 0.040 * math.sin(math.radians(62)), wz + 0.040 * math.cos(math.radians(62)))
        pins.append(g)
        cable(p, [(wx + s * 0.075 + s * 0.012, Y0 + 0.001, wz - 0.075), (wx + s * 0.09, Y0 + 0.03, wz - 0.06), (g[0] + s * 0.016, g[1] - 0.004, g[2] - 0.006), (g[0], g[1] + 0.017, g[2] + 0.002)], 0.0021, patina, 4, 4, "metal")
        with at(p, (wx + s * 0.087, Y0, wz - 0.075), pitch=-90):  # a porcelain tube through the wall
            p.lathe([(0.0125, 0), (0.0125, 0.006), (0.009, 0.010), (0.0035, 0.0102)], "glaze", 12, tint=(0.6, 0.59, 0.56, 0))
    # The post at the corner
    cx, cy, top = TABLE[2] - 0.045, TABLE[1] + 0.040, 1.985
    way = math.degrees(math.atan2(Y0 - cy, wx - cx))
    p.bevel_box((cx - 0.016, cy - 0.016, GROUND - 0.004), (cx + 0.016, cy + 0.016, top + 0.05), 0.003, "oak", (0.36, 0.34, 0.33, 0.08))
    tops = []
    with at(p, (cx, cy, top), way + 90):  # the arm lies across the way the wires come
        p.bevel_box((-0.13, -0.013, -0.016), (0.13, 0.013, 0.016), 0.003, "oak", (0.36, 0.34, 0.33, 0.08))
        for s in (-1, 1):
            with at(p, (s * 0.095, 0, 0.014)):
                insulator(p, 0.62)
            tops.append(p.world((s * 0.095, 0, 0.014 + 0.062 * 0.62)) - (0, 0, p.frames[1][2, 3]))
        for s in (-1, 1):
            p.tube([(s * 0.075, 0.0, -0.014), (0, 0.0, -0.105)], 0.003, "metal", 6, IRON, caps=False)
    pair = sorted(tops, key=lambda v: v[0]), sorted(pins, key=lambda v: v[0])
    for g, t in zip(pair[1], pair[0], strict=True):
        pole_wire(p, g, t, 0.055, 0.0019, patina, 6)
    # Down the post, and the end of it
    bx, bz, by = cx - 0.155, 1.215, cy - 0.022
    end = []
    for i, t in enumerate(pair[0]):
        s = -1 if i == 0 else 1
        x = cx + s * 0.009
        stop = 1.43 + 0.022 * i
        q = [t, t + (0.0, -0.010, -0.020), (x + s * 0.004, cy - 0.024, top - 0.10), (x, cy - 0.0225, top - 0.17), (x, cy - 0.0225, 1.62), (x, cy - 0.0225, stop + 0.045), (x + s * 0.010, cy - 0.028, stop + 0.018), (x + s * 0.024, cy - 0.040, stop + 0.002)]
        cable(p, q, 0.0019, patina, 4, 3, "metal")
        e = np.array(q[-1])
        end.append(e)
        cable(p, [e, e + (s * 0.007, -0.006, -0.007), e + (s * 0.010, -0.010, -0.018), e + (s * 0.0095, -0.0105, -0.024)], 0.0012, bare, 4, 3, "chrome")
    for z in (1.80, 1.62):  # cleats
        p.bevel_box((cx - 0.021, cy - 0.030, z - 0.008), (cx + 0.021, cy - 0.016, z + 0.008), 0.003, "glaze", (0.6, 0.59, 0.56, 0))
        with at(p, (cx, cy - 0.030, z), pitch=90):
            p.lathe([(0.0035, 0), (0.0028, 0.0014), (0.0003, 0.0018)], "chrome", 8, tint=BRASS)
    # The slate
    with at(p, (bx, by, bz)):
        soft(p, (-0.175, -0.016, -0.085), (0.175, 0.004, 0.085), 0.004, "concrete", (0.11, 0.12, 0.135, 0.02))
        for u in (-0.163, 0.163):
            for w in (-0.073, 0.073):
                with at(p, (u, -0.016, w), pitch=90):
                    p.lathe([(0.0052, 0), (0.0045, 0.002), (0.0003, 0.0026)], "chrome", 10, tint=BRASS)
        for r, z in ((0, 0.036), (1, -0.030)):
            for i in range(5):
                x = -0.126 + 0.063 * i
                empty = r == 0 and i >= 3
                with at(p, (x, -0.016, z), pitch=90):
                    p.lathe([(0.010, 0), (0.010, 0.0022), (0.0034, 0.0026), (0.0034, 0.021), (0.0003, 0.0215)], "chrome", 11, tint=BRASS)
                    if not empty:
                        p.lathe([(0.0034, 0.0052), (0.0085, 0.0052), (0.0092, 0.0068), (0.0092, 0.0125), (0.0082, 0.0138), (0.0034, 0.0138)], "chrome", 12, tint=BRASS)
                quad(p, x - 0.019, z + 0.0165, x + 0.019, z + 0.0275, "trim", (0.53, 0.51, 0.43, 0), -0.0166)
                quad(p, x - 0.014, z + 0.0200, x + (0.004 + 0.003 * ((i + r) % 3)), z + 0.0232, "paint", (0.02, 0.02, 0.03, 0), -0.0172)
                if not empty:
                    c = srgb(("#a83020", "#c8a020", "#2a4a9a", "#1c1c20", "#2f7a3a", "#b8b4a8", "#7a4a9a", "#c06a20")[(i + r * 3) % 8], "plastic")
                    t = np.linspace(0.6, 5.6, 9)
                    p.tube([(x + 0.0056 * math.cos(q), -0.0196, z + 0.0056 * math.sin(q)) for q in t], 0.0011, "chrome", 5, bare)
                    y1 = -0.016
                    cable(p, [(x + 0.0056 * math.cos(5.6), -0.0196, z + 0.0056 * math.sin(5.6)), (x + 0.012, y1 - 0.006, z - 0.02), (x * 0.92 + 0.012, y1 - 0.004, -0.075), (x * 0.86 + 0.010, y1 - 0.002, -0.105), (x * 0.84, 0.018, -0.118)], 0.0016, c, 5, 3)
        for u, w in ((0.045, 0.0), (0.098, -0.004)):  # the two nuts, put down on the slate's upper edge
            with at(p, (u, -0.006, 0.0850)):
                p.lathe([(0.0034, 0.0), (0.0088, 0.0), (0.0092, 0.0015), (0.0092, 0.0070), (0.0082, 0.0084), (0.0034, 0.0084)], "chrome", 14, tint=BRASS)
            _ = w
    # A tag on each of the pair, tied on, with nothing written on it
    for e, s in zip(end, (-1, 1), strict=True):
        q = e + (-s * 0.022, 0.012, 0.055)
        with at(p, q, 12 * s, roll=9 * s):
            for f in (1, -1):
                p.poly([(-0.0125, -0.0052 * 1.0, -0.052), (0.0125, -0.0052, -0.052), (0.0125, -0.0052, -0.012), (0.006, -0.0052, -0.004), (-0.006, -0.0052, -0.004), (-0.0125, -0.0052, -0.012)][::f], "paper", (0.86, 0.72, 0.48, 0))
            p.tube([(0, -0.0052, -0.009), (0.0015, -0.006, 0.0), (0, -0.002, 0.004)], 0.0005, "wool", 4, (0.7, 0.66, 0.55, 0), caps=False)


def half_done(p: Mesh) -> None:
    """At the edge by the window: a lamp post for the fifth corner lies on its side by the hole it goes into; tweezers, a tube of glue, a saucer with grit, a box with spruces to come."""
    x, y = 4.60, TABLE[1] - 0.10
    p.box((x - 0.17, TABLE[1] - 0.20, 0.985), (x + 0.22, TABLE[1] - 0.018, 1.0), "oak", WOOD)  # a flap on two stays
    for u in (x - 0.13, x + 0.18):
        p.tube([(u, TABLE[1] - 0.17, 0.985), (u, TABLE[1] - 0.02, 0.915)], 0.004, "metal", 6, IRON, caps=False)
    z = 1.0
    with at(p, (x - 0.06, y + 0.02, z + 0.002), 24, pitch=-88, scale=NEAR):
        p.tube([(0, 0, -0.2), (0, 0, 6.6), (0, -0.4, 7.1), (0, -1.6, 7.3)], [0.10, 0.075, 0.06, 0.05], "metal", 8, srgb("#6a6e6c", "metal"))
        p.box((-0.2, -2.3, 7.2), (0.2, -1.5, 7.42), "metal", srgb("#6a6e6c", "metal"))
    for s in (-1, 1):  # tweezers
        p.tube([(x + 0.03, y - 0.055, z + 0.003), (x + 0.07, y - 0.055 + s * 0.006, z + 0.003), (x + 0.125, y - 0.050 + s * 0.0012, z + 0.003)], [0.0022, 0.0028, 0.0008], "chrome", 6)
    with at(p, (x + 0.12, y + 0.035, z)):
        p.lathe([(0.026, 0), (0.040, 0.008), (0.043, 0.013), (0.0405, 0.0125), (0.028, 0.006), (0.0004, 0.005)], "glaze", 24, tint=(0.6, 0.59, 0.55, 0))
        disc(p, (0, 0, 0.0085), 0.032, "snow", SNOW, 20)
    with at(p, (x - 0.12, y - 0.045, z), 70):
        p.tube([(-0.04, 0, 0.008), (0.02, 0, 0.0085), (0.034, 0, 0.0085)], [0.0105, 0.0085, 0.004], "metal", 12, srgb("#c8b040", "metal"))
        p.tube([(0.034, 0, 0.0085), (0.05, 0, 0.0085)], [0.0055, 0.0038], "plastic", 10, srgb("#a82a20", "plastic"))


def number(p: Mesh) -> None:
    """On the table's green boards by the hall, where one comes in: the plate of the tower he kept, white letters on enamel, chipped at a corner."""
    with at(p, (TABLE[0] - 0.018, 3.35, 1.0), -90):
        soft(p, (-0.17, -0.006, -0.05), (0.17, 0, 0.05), 0.003, "enamel", srgb("#1f3a2c", "enamel"), "k")
        for q in ((-0.162, -0.042, 0.162, -0.039), (-0.162, 0.039, 0.162, 0.042), (-0.162, -0.042, -0.159, 0.042), (0.159, -0.042, 0.162, 0.042)):
            quad(p, *q, "enamel", (0.55, 0.54, 0.5, 0), -0.0066)
        write(p, "TOWER 20", 0, -0.021, 0.042, (0.58, 0.57, 0.53, 0), -0.0064, 0.17, mat="enamel", middle=True)


def town(a: Asset) -> None:
    p = a.near
    frame(a)
    begin = len(p.faces)
    ground(p)
    road(p)
    drives(p)
    the_line(p)
    park(p)
    great(p, a)
    for lot in PLAN["lots"]:
        x, y, yaw = on_lot(lot, 0, 0)
        z = float(land(np.array([on_lot(lot, 0, 3)[0]]), np.array([on_lot(lot, 0, 3)[1]]))[0])
        with at(p, (x, y, z), yaw, scale=NEAR):
            if lot["name"] == "engineer":
                own(p, a)
                signal(p, a, 9.6, -3.2)
            else:
                homes(p, lot)
    for name, back, much in (("party", 3.0, 0.004), ("ladder", 3.0, 0.004), ("engineer", 4.2, 0.0014), ("kids", 3.0, 0.004), ("dinner", 3.0, 0.004), ("icicles", 3.0, 0.004), ("show", 3.0, 0.005)):  # what falls out of their windows on to the snow
        lot = next(q for q in PLAN["lots"] if q["name"] == name)
        x, y, _ = on_lot(lot, 2.0, -back)
        a.lamp("figure", (x, y, GROUND + 0.055), much, (1.0, 0.50, 0.18), 0.02, room="living")
    x, y, _ = on_lot(next(q for q in PLAN["lots"] if q["name"] == "blue"), 0, -2.5)
    a.lamp("figure", (x, y, GROUND + 0.06), 0.004, (0.08, 0.2, 1.0), 0.02, room="living")
    things(p, a)
    prints(p)
    woods(p)
    clad(p, begin)
    for i in range(begin, len(p.faces)):  # snow that size is flour and salt: its grain is ground with it
        if p.mats[i] == "snow":
            p.uvs[i] = p.uvs[i] * 9
    sky(p)
    desk(a)
    wires(a)
    half_done(p)
    number(p)
    a.sound("railway", (3.9, 3.2, 1.2))


Fn = Callable[[Asset], None]
__all__ = ["GAUGE", "MID", "NEAR", "land", "on_lot", "spot", "spruce", "town"]
