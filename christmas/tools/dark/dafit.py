"""What belongs to the walls of the house whose people are away: blinds, radiators gone cold, kitchen units, sink, stove and refrigerator, tub, basin and water closet, switches, sockets, lamps on ceilings that nobody has on, the bulb and
its timer, the hatch, and the nails of what hung here. A function for each room of daplan.ROOMS; build_dark.py calls each after the room's walls. What tells of the two of them is in daday.py and danight.py."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from bfit import oval, rings
from daplan import CEIL, DROP, EAST, HOLES, X0, X1, Y0, Y1
from dawalls import PALE, STEEL, TRIM
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import lay
from small import plugged, write
from things import at, dim, disc, level, quad
from walls import on, outlet, switch

DARK = srgb("#1c1b1a", "metal")
CREAM: Tint = srgb("#cbc3a8", "trim")
"""Kitchen units, brushed on, and once more every ten years."""
WHITE_E = srgb("#cfccc0", "enamel")
SLATS = srgb("#c9c2ac", "enamel")
SILVER = srgb("#a5a196", "metal")
NICKEL = srgb("#c4c0b4", "metal")
"""Taps: as a mirror they showed nothing but the dark."""
"""Radiator paint."""
MILK: Tint = (0.6, 0.59, 0.53, 0)
HIGH, DEEP = 0.90, 0.61
"""The worktop: how high, how far out."""
EYE = 1.40
"""Where the cupboards over it begin."""
BULB = (3.10, 1.72, 1.90)
"""The one that burns: where its glass is, over the floor."""
SEEN = {"S": 1, "N": -1, "W": 1, "E": -1}


# --- Pieces
def blind(p: Mesh, name: str, down: float = 1.0, tilt: float = 30, seed: int = 0, lean: float = 0.0, bent: Sequence[int] = (), pitch: float = 0.044) -> None:
    """Slats of two inches, bowed, on ladders of cloth tape, as they were made until the sixties, set into the window. down: how much of it they cover; tilt: 90 is shut; lean: how much lower its right end hangs; bent: slats somebody has looked out under."""
    h, rng = HOLES[name], np.random.default_rng(seed)
    front = h.lo < Y0 if h.along == "x" else h.lo < X0
    side = ("S" if front else "N") if h.along == "x" else ("W" if front else "E")
    face, m, w = (h.hi if front else h.lo), (h.a + h.b) / 2, (h.b - h.a) / 2 - 0.008
    with on(p, side, *((m, face) if h.along == "x" else (face, m))), at(p, (0, 0.062, 0)):
        top = h.z1 - 0.004
        soft(p, (-w, -0.027, top - 0.042), (w, 0.024, top), 0.004, "enamel", SLATS)
        n = round((h.z1 - h.z0 - 0.06) / pitch)
        shown = max(3, round(n * down))
        lay_ = [top - 0.052 - pitch * (i + 0.5) for i in range(shown)]
        if down < 0.95:  # the rest lies in a stack on the rail
            lay_ += [lay_[-1] - pitch - 0.0042 * k for k in range(n - shown)]
        r = math.radians(tilt)
        for i, z in enumerate(lay_):
            loose, turn = i < shown, (r + rng.normal(0, 0.02)) if i < shown else 0.06
            u = np.array([-1, -0.35, 0.35, 1]) * 0.025
            crown = 0.0036 * (1 - (u / 0.025) ** 2)
            y, dz = u * math.cos(turn) - crown * math.sin(turn), u * math.sin(turn) + crown * math.cos(turn)
            xs, drop = np.array([-w + 0.004, w - 0.004]), np.zeros(2)
            if loose and i in bent:
                c = w * float(rng.uniform(-0.3, 0.3))
                xs, drop = np.array([xs[0], c - 0.11, c, c + 0.09, xs[1]]), np.array([0, 0.003, 0.034, 0.003, 0])
            t = dim(SLATS, float(rng.uniform(0.9, 1.04)))
            for g, thick in ((1, 0.0006), (-1, -0.0006)):
                v = np.array([(x, a, z + b + thick - q * (0.6 + 0.4 * k / 3) - lean * (x + w) / (2 * w) * min(1, (i + 1) / shown)) for x, q in zip(xs, drop, strict=True) for k, (a, b) in enumerate(zip(y, dz, strict=True))])
                f = [(j * 4 + k, j * 4 + 4 + k, j * 4 + 5 + k, j * 4 + 1 + k) for j in range(len(xs) - 1) for k in range(3)]
                p.add(v, f if g > 0 else [q[::-1] for q in f], "enamel", dim(t, 0.72) if g < 0 else (*t[:3], 0.12), smooth=True)
        low = lay_[-1] - 0.02
        tip = lambda x: lean * (x + w) / (2 * w)
        for x in ((-w * 0.68, 0.0, w * 0.68) if w > 0.8 else (-w * 0.6, w * 0.6)):
            for y in (-0.0285, 0.0285):
                p.box((x - 0.016, y - 0.0005, low - tip(x)), (x + 0.016, y + 0.0005, top - 0.04), "cloth_plain", srgb("#a89d80", "cloth_plain"), skip="tblr")
        v = np.array([(x, y, low + z - tip(x)) for x in (-w, w) for y, z in ((-0.026, 0), (-0.026, 0.012), (0.026, 0.012), (0.026, 0))])
        p.add(v, [(0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0), (0, 1, 2, 3), (7, 6, 5, 4)], "enamel", SLATS)
        for x, long in ((w - 0.07, 0.62), (w - 0.085, 0.58)):
            z = max(top - (h.z1 - h.z0) * long, h.z0 + 0.09)
            p.tube([(x, -0.03, top - 0.03), (x, -0.034, z)], 0.0014, "cloth_plain", 5, srgb("#a89d80", "cloth_plain"), caps=False)
            p.lathe([(0.0015, 0.024), (0.0055, 0.014), (0.0062, 0.003), (0.0005, 0)], "plastic", 10, (x, -0.034, z - 0.022), srgb("#b7ab8c", "plastic"))


def radiator(a: Asset, side: str, x: float, y: float, sections: int, h: float) -> None:
    """Cast iron, three slim columns to a section, a hand off the wall; the valve is shut, a drop has dried under it."""
    p, pitch = a.near, 0.052
    with on(p, side, x, y):
        w = sections * pitch
        a.solid_box(-w / 2 - 0.02, -0.18, w / 2 + 0.09, 0)
        t = np.arange(8) / 8 * 2 * math.pi
        for i in range(sections):
            cx, shade = -w / 2 + pitch * (i + 0.5), dim(SILVER, 1 + 0.03 * math.sin(i * 2.3))
            for y_ in (-0.155, -0.107, -0.059):
                r = lambda z, k, y_=y_, cx=cx: np.c_[cx + 0.0155 * k * np.cos(t), y_ + 0.0185 * k * np.sin(t), np.full(8, z)]
                loops(p, [r(0.12, 1), r(h - 0.075, 1)], "metal", shade)
            for z0, z1, up in ((0.075, 0.125, -1), (h - 0.08, h, 1)):  # what joins the three, above and below
                out = lambda g, z, cx=cx: raise_(oblong(cx - 0.0235 + g, -0.178 + g, cx + 0.0235 - g, -0.036 - g, 0.02 - g * 0.5, 2), z)
                rows = [out(0.012, z0), out(0.002, z0 + 0.012), out(0, z0 + 0.03), out(0.003, z1 - 0.012), out(0.013, z1)]
                loops(p, rows, "metal", shade, cap=up > 0, first=up < 0)
        for cx in (-w / 2 + pitch / 2, w / 2 - pitch / 2):
            for y_ in (-0.15, -0.064):
                p.tube([(cx, y_, 0), (cx, y_, 0.012), (cx, y_, 0.09)], [0.017, 0.013, 0.012], "metal", 8, SILVER, caps=False)
        p.tube([(w / 2 - 0.02, -0.107, 0.1), (w / 2 + 0.05, -0.107, 0.1)], 0.012, "metal", 10, SILVER, caps=False)
        p.tube([(w / 2 + 0.05, -0.107, 0.0), (w / 2 + 0.05, -0.107, 0.125)], [0.0115, 0.013], "metal", 10, SILVER)
        p.lathe([(0.02, 0.0), (0.02, 0.006), (0.009, 0.01), (0.008, 0.03), (0.025, 0.036), (0.027, 0.046), (0.02, 0.054), (0.0005, 0.056)], "plastic", 14, (w / 2 + 0.05, -0.107, 0.12), srgb("#2c2622", "plastic"))
        p.lathe([(0.026, 0), (0.024, 0.004), (0.013, 0.007)], "metal", 14, (w / 2 + 0.05, -0.107, 0), SILVER)


def globe(p: Mesh, x: float, y: float, r: float = 0.13) -> None:
    """A lamp on the ceiling: milk glass on a steel ring, off."""
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(r * 0.62, 0), (r * 0.62, 0.016), (r * 0.56, 0.022)], "metal", 20, tint=STEEL)
        p.lathe([(r * 0.55, 0.018), *((r * (0.62 + 0.38 * math.sin(q)) if q < math.pi / 2 else r * math.sin(q), 0.068 - 0.05 * math.cos(q)) for q in np.linspace(0.25, math.pi - 0.002, 13))], "glaze", 30, tint=MILK)


def nails(p: Mesh, name: str, sides: dict[str, tuple[float, float]]) -> None:
    """In the upper middle of everything that is paler: a nail each, and beside it a number. sides: which walls, and where their left end lies in the plan."""
    number = 0
    for side, (x, y) in sides.items():
        for a, _, b, d in PALE.get(name, {}).get(side, ()):
            number += 1
            with on(p, side, x, y):  # in pencil, small, so that they would hang in the same order there
                write(p, str(number), (a + b) / 2 + 0.022, d - 0.052, 0.013, srgb("#6f6b66", "paper"), -0.0008, 0.12, 0.05)
            with on(p, side, x, y), at(p, ((a + b) / 2 + 0.006, 0, d - 0.045)), at(p, pitch=78):
                p.lathe([(0.0011, 0), (0.0011, 0.014), (0.0036, 0.0145), (0.0034, 0.0158), (0.0005, 0.0162)], "metal", 8, tint=dim(STEEL, 0.7))


# --- Kitchen units
def pull(p: Mesh, x: float, y: float, z: float) -> None:
    with at(p, (x, y, z), pitch=90):
        p.lathe([(0.016, 0), (0.0145, 0.003), (0.0062, 0.006), (0.0062, 0.016), (0.0155, 0.022), (0.0165, 0.027), (0.012, 0.0305), (0.0005, 0.0315)], "chrome", 14, tint=(0.44, 0.44, 0.43, 0.15))


def door(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, knob: int = 0, low: bool = False) -> None:
    """Plywood, flush, its edges rounded by paint. knob: 1 at its right, -1 left, 0 in the middle (a drawer). low: the knob is at its lower end."""
    soft(p, (x0 + 0.004, y - 0.0195, z0 + 0.004), (x1 - 0.004, y, z1 - 0.004), 0.004, "trim", CREAM, "k")
    pull(p, (x0 + x1) / 2 if not knob else x1 - 0.045 if knob > 0 else x0 + 0.045, y - 0.0195, (z0 + z1) / 2 if not knob else z0 + 0.07 if low else z1 - 0.07)


def base(p: Mesh, x0: float, x1: float, fronts: Sequence[tuple[float, float, str]], open_: str = "") -> None:
    """Cupboards under a worktop, on y 0. fronts: from, to, and d (a drawer and a door), s (two doors, a blind panel over them), 4 (four drawers). open_: ends that stand free, l and r."""
    f, top = -DEEP + 0.03, HIGH - 0.038
    p.box((x0, f, 0.095), (x1, -0.002, top), "trim", dim(CREAM, 0.94), skip="kbt")
    p.box((x0, f + 0.065, 0), (x1, -0.002, 0.096), "rubber", (0.7, 0.7, 0.7, 0.2), skip="kbt")
    p.poly([(x0, f, 0.095), (x0, f + 0.065, 0.095), (x1, f + 0.065, 0.095), (x1, f, 0.095)], "trim", dim(CREAM, 0.6))
    for a, b, what in fronts:
        m = (a + b) / 2
        if what == "4":
            for z0, z1 in ((0.105, 0.33), (0.33, 0.52), (0.52, 0.69), (0.69, top)):
                door(p, a, z0, b, z1, f)
        elif what == "d":
            door(p, a, 0.69, b, top, f)
            door(p, a, 0.105, b, 0.69, f, 1)
        else:
            soft(p, (a + 0.004, f - 0.0195, 0.694), (b - 0.004, f, top - 0.004), 0.004, "trim", CREAM, "k")
            door(p, a, 0.105, m, 0.69, f, 1)
            door(p, m, 0.105, b, 0.69, f, -1)


def worktop(p: Mesh, x0: float, x1: float, hole: tuple[float, float, float, float] | None = None, deep: float = DEEP) -> None:
    """Grey linoleum in a band of ribbed steel, a strip of both up the wall. Dust on it."""
    grey = (*srgb("#8f9186", "linoleum")[:3], 0.18)
    u0, v0, u1, v1 = hole or (x1, -0.1, x1, -0.1)
    for a, b, c, d in ((x0, -deep, u0, -0.012), (u0, -deep, u1, v0), (u0, v1, u1, -0.012), (u1, -deep, x1, -0.012)):
        if c - a > 1e-4:
            level(p, a, b, c, d, HIGH, "linoleum", grey)
    band = [(-deep, HIGH), (-deep - 0.004, HIGH + 0.0012), (-deep - 0.0065, HIGH - 0.004), (-deep - 0.0045, HIGH - 0.012), (-deep - 0.0065, HIGH - 0.02), (-deep - 0.0045, HIGH - 0.028), (-deep - 0.0065, HIGH - 0.036), (-deep + 0.02, HIGH - 0.038)]
    n = len(band)
    p.add(np.array([(x, y, z) for x in (x0, x1) for y, z in band]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "chrome", (0.42, 0.42, 0.41, 0.2), smooth=True)
    for x, s in ((x0, -1), (x1, 1)):
        p.poly([(x, 0, HIGH), *((x, y, z) for y, z in band), (x, 0, HIGH - 0.038)][::s], "chrome", (0.4, 0.4, 0.39, 0.2))
    p.box((x0, -0.012, HIGH), (x1, 0, HIGH + 0.1), "linoleum", grey, skip="kb")
    p.box((x0, -0.0145, HIGH + 0.092), (x1, 0, HIGH + 0.104), "chrome", (0.42, 0.42, 0.41, 0.2), skip="k")


def upper(p: Mesh, x0: float, x1: float, z0: float, z1: float, doors: int, deep: float = 0.32) -> None:
    p.box((x0, -deep, z0), (x1, -0.002, z1), "trim", dim(CREAM, 0.95), skip="k")
    w = (x1 - x0) / doors
    for i in range(doors):
        door(p, x0 + i * w, z0 + 0.002, x0 + (i + 1) * w, z1 - 0.012, -deep, 1 if doors == 1 or i % 2 == 0 else -1, low=True)


AJAR = (2.382, 2.768, 66)
"""The cupboard with the cups: from where to where its door goes along the back wall, and how far it stands open. He took one out tonight."""


def cupboard(p: Mesh) -> None:
    """The same cupboard, its door open: whitewashed inside, a shelf, paper on it with a scalloped edge. What stands in it is in daday.py."""
    x0, x1, turn = AJAR
    z0, z1, deep, inner = EYE, 2.12, 0.31, dim(CREAM, 0.86)
    p.box((x0 - 0.002, -deep, z0), (x1 + 0.004, -0.002, z1), "trim", dim(CREAM, 0.95), skip="kf")
    lay(p, z0, [(x0 - 0.002, z1), (x1 + 0.004, z1)], [(x0 + 0.018, z0 + 0.018, x1 - 0.014, z1 - 0.03)], [(-1e9, -1e9, 1e9, 1e9, "trim", CREAM)], y=-deep)
    a, b, c, d = x0 + 0.018, z0 + 0.018, x1 - 0.014, z1 - 0.03
    for q in ([(a, -0.012, b), (c, -0.012, b), (c, -0.012, d), (a, -0.012, d)], [(a, -deep, b), (a, -0.012, b), (a, -0.012, d), (a, -deep, d)], [(c, -0.012, b), (c, -deep, b), (c, -deep, d), (c, -0.012, d)], [(a, -deep, b), (c, -deep, b), (c, -0.012, b), (a, -0.012, b)], [(a, -0.012, d), (c, -0.012, d), (c, -deep, d), (a, -deep, d)]):
        p.poly(q, "trim", inner)
    p.box((a, -deep + 0.012, z0 + 0.335), (c, -0.012, z0 + 0.35), "trim", CREAM, skip="klr")
    with at(p, (x0, -deep, 0), -turn):
        soft(p, (0.002, -0.0195, z0 + 0.006), (x1 - x0 - 0.002, 0, z1 - 0.016), 0.004, "trim", CREAM)
        pull(p, x1 - x0 - 0.045, -0.0195, z0 + 0.072)
        for z in (z0 + 0.1, z1 - 0.12):
            p.tube([(-0.003, -0.002, z), (-0.003, -0.002, z + 0.05)], 0.0042, "metal", 10, STEEL)


def bowls(p: Mesh, x0: float, y0: float, x1: float, y1: float) -> None:
    """White enamel over iron, two bowls, a chip at the edge of the left one; a tap with a long neck, a handle on either side."""
    r_, m, n = HIGH + 0.008, (x0 + x1) / 2, 8
    big = lambda g, r: oblong(x0 + g, y0 + g, x1 - g, y1 - g, r, n)
    loops(p, [raise_(big(0, 0.03), HIGH + 0.0004), raise_(big(0.002, 0.03), HIGH + 0.006), raise_(big(0.01, 0.024), r_)], "enamel", WHITE_E)
    for s in (-1, 1):
        a, b = (x0 + 0.01, m) if s < 0 else (m, x1 - 0.01)
        out = oblong(a, y0 + 0.01, b, y1 - 0.01, (0, 0, 0.024, 0.024) if s < 0 else (0.024, 0.024, 0, 0), n)
        q = (a + 0.022 if s < 0 else a + 0.012, y0 + 0.034, b - 0.012 if s < 0 else b - 0.022, y1 - 0.085)
        into = lambda g, z, r, q=q: raise_(oblong(q[0] + g, q[1] + g, q[2] - g, q[3] - g, r, n), z)
        loops(p, [raise_(out, r_), into(0, r_, 0.05)], "enamel", WHITE_E, smooth=False)
        c = np.array([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2])
        d = into(0, 0, 0.05)[:, :2] - c
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        loops(p, [into(0, r_, 0.05), into(0.004, r_ - 0.003, 0.05), into(0.009, r_ - 0.015, 0.05), into(0.013, HIGH - 0.125, 0.05), into(0.0155, HIGH - 0.145, 0.05), into(0.022, HIGH - 0.159, 0.05), into(0.033, HIGH - 0.168, 0.05), into(0.052, HIGH - 0.172, 0.05), raise_(d * 0.045 + c, HIGH - 0.176)], "enamel", dim(WHITE_E, 0.94))
        with at(p, (*c, HIGH - 0.1765)):
            p.lathe([(0.046, 0.0005), (0.042, 0.003), (0.032, 0.0), (0.0005, 0.001)], "chrome", 18)
            disc(p, (0, 0, 0.0014), 0.02, "metal", DARK, 14)
    y = y1 - 0.042
    soft(p, (m - 0.1, y - 0.024, r_ - 0.001), (m + 0.1, y + 0.024, r_ + 0.014), 0.006, "chrome", PLAIN, "b")
    p.lathe([(0.02, 0), (0.019, 0.02), (0.0145, 0.03)], "chrome", 16, (m, y, r_ + 0.013))
    p.tube(bend([(m, y, r_ + 0.03), (m, y - 0.004, r_ + 0.13), (m, y - 0.03, r_ + 0.175), (m, y - 0.1, r_ + 0.185), (m, y - 0.165, r_ + 0.16), (m, y - 0.178, r_ + 0.13)], 3), 0.0098, "chrome", 12, caps=True)
    for s in (-1, 1):
        with at(p, (m + s * 0.075, y, r_ + 0.013), 14 * s):
            p.lathe([(0.018, 0), (0.017, 0.014), (0.0235, 0.02), (0.0225, 0.036), (0.016, 0.041), (0.0005, 0.042)], "chrome", 16)


def fair(rx: float, ry: float, e: float, n: int) -> np.ndarray:
    """The angles at which an oval of bfit.oval is cut so that every flat of it turns by as much as the next: many at its corners, few along its sides."""
    t = np.linspace(0, 2 * math.pi, 1441)
    q = oval(0, 0, rx, ry, 0, e, t)[:, :2]
    d = np.diff(q, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    run = np.r_[0, np.cumsum(np.abs(np.diff(np.r_[a, a[0] + 2 * math.pi])) / (2 * math.pi) + 0.35 * np.hypot(*d.T) / np.hypot(*d.T).sum())]
    return np.interp(np.arange(n) / n * run[-1], run, t)


def refrigerator(a: Asset, ajar: float = 34) -> None:
    """Of 1955, round at every edge, one door, against a wall at y 0, its middle at x 0. It has been off for a year: scrubbed, dry, its door held open by a towel, so that it does not smell when they come back."""
    p, w, deep, h = a.near, 0.37, 0.60, 1.52
    turn = [(q, 0.055 * (1 - math.cos(q)), 0.055 * math.sin(q)) for q in np.linspace(0, math.pi / 2, 7)]
    white, inner = srgb("#d2cfc2", "enamel"), srgb("#b9c2bd", "enamel")
    n, r = 10, 0.075
    ring = lambda g, y: np.array([(q[0], y, q[1]) for q in oblong(-w + g, 0.06 + g, w - g, h - g, r - g * 0.6, n)])
    loops(p, [ring(0, -0.03), *(ring(0.014 * (1 - math.cos(q)), -deep + 0.014 * (1 - math.sin(q))) for q in np.linspace(0, math.pi / 2, 5)), ring(0.045, -deep)], "enamel", white)
    p.box((-w + 0.04, -deep + 0.06, 0), (w - 0.04, -0.05, 0.064), "metal", DARK, skip="tb")
    g, back = 0.045, -0.12
    loops(p, [ring(g, -deep), ring(g + 0.006, -deep + 0.012), ring(g + 0.012, back - 0.03), ring(g + 0.035, back)], "enamel", inner, cap=True)
    t = srgb("#a9aaa4", "chrome")
    for z in (0.42, 0.68, 0.93, 1.16):  # shelves of wire, empty
        x, y0, y1 = w - g - 0.016, -deep + 0.07, back - 0.03
        p.tube([(-x, y0, z), (x, y0, z), (x, y1, z), (-x, y1, z), (-x, y0, z)], 0.0032, "chrome", 6, t, caps=False)
        for i in range(11):
            u = -x + 2 * x * (i + 1) / 12
            p.tube([(u, y0, z + 0.002), (u, y1, z + 0.002)], 0.0016, "chrome", 4, t, caps=False)
    soft(p, (-0.2, -deep + 0.09, 1.24), (0.2, back - 0.01, 1.40), 0.012, "enamel", dim(inner, 1.05))  # where the ice was
    quad(p, -0.18, 1.262, 0.18, 1.378, "metal", srgb("#8f9690", "metal"), -deep + 0.0885)
    soft(p, (-0.27, -deep + 0.075, 0.125), (0.27, back - 0.03, 0.29), 0.012, "enamel", dim(inner, 0.95))
    # The door, hinged at its left as one looks at it
    with at(p, (-w + 0.012, -deep - 0.006, 0), -ajar):
        o = lambda g, y: np.array([(q[0], y, q[1]) for q in oblong(-0.012 + g, 0.075 + g, 2 * w - 0.012 - g, h - g, max(r - g * 0.55, 0.012), n)])
        loops(p, [o(0.004, 0), o(0, -0.006), *(o(g, -0.024 - z) for _, g, z in turn), o(0.10, -0.0805), o(0.17, -0.081)], "enamel", white, cap=True)
        loops(p, [o(0.004, 0)[::-1], o(0.02, 0.006)[::-1], o(0.036, 0.0)[::-1]], "rubber", (0.95, 0.93, 0.86, 0))
        loops(p, [o(0.036, 0.0)[::-1], o(0.05, -0.02)[::-1], o(0.07, -0.026)[::-1]], "enamel", inner, cap=True)
        for z in (0.38, 0.72, 1.05):
            p.box((0.07, -0.024, z), (2 * w - 0.095, 0.048, z + 0.012), "enamel", inner, skip="f")
            p.tube([(0.07, 0.0, z + 0.07), (0.07, 0.046, z + 0.07), (2 * w - 0.095, 0.046, z + 0.07), (2 * w - 0.095, 0.0, z + 0.07)], 0.003, "chrome", 6, t, caps=False)
        x = 2 * w - 0.095  # the long latch
        p.tube(bend([(x, -0.078, 0.80), (x, -0.104, 0.83), (x, -0.112, 0.94), (x, -0.106, 1.05), (x, -0.078, 1.09)], 3), [0.008, *[0.0125] * 11, 0.008], "chrome", 12)
        a.solid_box(0.0, -0.08, 2 * w - 0.02, 0.0)
    a.solid_box(-w, -deep, w, 0)


def stove(p: Mesh, w: float = 0.76) -> None:
    """Gas, white, four burners, against a wall at y 0, its middle at x 0. The tap behind it is shut."""
    f, h, white = -0.625, w / 2, srgb("#cfccbe", "enamel")
    soft(p, (-h + 0.002, f, 0.06), (h - 0.002, -0.02, HIGH - 0.03), 0.004, "enamel", white, "kbt")
    p.box((-h + 0.02, f + 0.05, 0), (h - 0.02, -0.02, 0.065), "metal", DARK, skip="kbt")
    soft(p, (-h, f - 0.022, HIGH - 0.034), (h, -0.02, HIGH + 0.004), 0.008, "enamel", white, "kb")
    soft(p, (-h + 0.006, f - 0.02, 0.075), (h - 0.006, f, 0.225), 0.006, "enamel", white, "k")
    soft(p, (-h + 0.006, f - 0.032, 0.235), (h - 0.006, f, 0.755), 0.009, "enamel", white, "k")
    soft(p, (-h + 0.006, f - 0.02, 0.765), (h - 0.006, f, 0.862), 0.006, "enamel", white, "k")
    for x in (-0.28, -0.14, 0.14, 0.28):
        with at(p, (x, f - 0.02, 0.813), pitch=90):
            p.lathe([(0.026, 0), (0.024, 0.006), (0.019, 0.01), (0.0175, 0.026), (0.0005, 0.0275)], "plastic", 16, tint=srgb("#26231f", "plastic"))
        p.box((x - 0.0022, f - 0.0485, 0.813), (x + 0.0022, f - 0.04, 0.829), "plastic", srgb("#c8c2ae", "plastic"), skip="k")
    for z, out in ((0.70, 0.04), (0.185, 0.026)):
        p.tube([(-0.27, f - 0.034, z), (-0.27, f - 0.034 - out, z), (0.27, f - 0.034 - out, z), (0.27, f - 0.034, z)], 0.0085, "chrome", 10)
    iron = srgb("#26262a", "metal")
    for x in (-0.185, 0.185):
        for y in (-0.455, -0.19):
            with at(p, (x, y, HIGH + 0.004)):
                p.lathe([(0.095, 0.0005), (0.088, -0.003), (0.052, -0.004), (0.045, 0.008), (0.0005, 0.011)], "chrome", 20, tint=(0.3, 0.3, 0.3, 0.2))
                p.lathe([(0.033, 0.006), (0.036, 0.013), (0.034, 0.019), (0.0005, 0.021)], "metal", 18, tint=iron)
        for y0, y1 in ((-0.575, -0.335), (-0.31, -0.07)):  # grates
            c = (y0 + y1) / 2
            o = oblong(x - 0.115, y0, x + 0.115, y1, 0.02, 2)
            p.tube([*raise_(o, HIGH + 0.027), (*o[0], HIGH + 0.027)], 0.0045, "metal", 6, iron, caps=False)
            for k in range(4):
                u = np.array([math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)])
                p.tube([(x + u[0] * 0.115, c + u[1] * 0.12, HIGH + 0.027), (x + u[0] * 0.03, c + u[1] * 0.03, HIGH + 0.029)], 0.0042, "metal", 6, iron)
                q = o[(k * 3 + 1) % len(o)]
                p.tube([(*q, HIGH + 0.027), (*q, HIGH + 0.003)], 0.004, "metal", 6, iron, caps=False)
    soft(p, (-h, -0.075, HIGH), (h, -0.02, HIGH + 0.19), 0.01, "enamel", white, "b")


def bulb(a: Asset) -> None:
    """A bare one on its cord, not quite plumb; a flat white wire goes from it along the ceiling and down beside the door to the back room, into a clockwork timer that sits in the socket there. It has kept going for a year."""
    p, (x, y, z) = a.near, BULB
    wire, ivory = srgb("#b8b09a", "plastic"), srgb("#cbbf9f", "plastic")
    p.lathe([(0.055, 0), (0.054, -0.006), (0.03, -0.02), (0.008, -0.026)][::-1], "plastic", 20, (x, y, CEIL), ivory)
    p.tube(bend([(x, y, CEIL - 0.02), (x + 0.002, y, CEIL - 0.12), (x + 0.001, y - 0.001, CEIL - 0.25), (x, y, z + 0.145)], 3), 0.0032, "cloth_plain", 8, srgb("#7a6a50", "cloth_plain"), caps=False)
    p.lathe([(0.0205, 0.066), (0.0215, 0.072), (0.0215, 0.105), (0.0185, 0.118), (0.01, 0.136), (0.006, 0.146)], "plastic", 18, (x, y, z), srgb("#1f1a17", "plastic"))
    # Clear glass turned from the socket down, hottest low where the wire is
    prof = [(0.0005, -0.0325), (0.012, -0.0312), (0.022, -0.0245), (0.0285, -0.012), (0.03, 0.0), (0.0275, 0.014), (0.0205, 0.031), (0.0155, 0.046), (0.0145, 0.066)]
    hot = np.array([0.75, 0.85, 0.95, 1.0, 1.0, 0.85, 0.55, 0.32, 0.2])
    p.lathe(prof, "lit", 20, (x, y, z), np.array([(1.0, 0.63 + 0.06 * k, 0.27 + 0.1 * k, k * 0.62) for k in np.repeat(hot, 21)]))
    a.lamp("ceiling", (x, y, z), 0.60, room="kitchen", size=0.028)
    end = 2.26  # beside the opening to the back room
    line = [(x - 0.05, y + 0.012, CEIL - 0.004), (x - 0.3, y + 0.35, CEIL - 0.004), (end, 3.2, CEIL - 0.004), (end, 3.5, CEIL - 0.004), (end, 3.5445, CEIL - 0.03), (end, 3.546, 1.6), (end, 3.546, 0.42)]
    p.tube(line, 0.0036, "plastic", 6, wire, caps=False)
    for q in ((x - 0.18, y + 0.19), (2.5, 2.62), (end, 3.3)):  # staples, somebody who does things properly
        with at(p, (q[0], q[1], CEIL - 0.006), 40):
            p.box((-0.007, -0.003, -0.002), (0.007, 0.003, 0.006), "metal", STEEL, skip="t")
    for zz in (2.1, 1.7, 1.3, 0.9, 0.55):
        p.box((end - 0.007, 3.54, zz - 0.003), (end + 0.007, 3.55, zz + 0.003), "metal", STEEL, skip="k")
    outlet(p, "N", end, 3.55, 0.3)
    with on(p, "N", end, 3.55, 0.3):
        soft(p, (-0.036, -0.052, -0.056), (0.036, -0.0065, 0.04), 0.007, "plastic", ivory)
        with at(p, (0, -0.052, -0.004), pitch=90):  # its dial, turning; a red pin and a green
            p.lathe([(0.03, 0), (0.0295, 0.006), (0.027, 0.0075), (0.012, 0.0078), (0.0105, 0.012), (0.0005, 0.0125)], "plastic", 28, tint=srgb("#d9d2bc", "plastic"))
            for i in range(24):
                q = i * math.pi / 12
                with at(p, (0.0238 * math.cos(q), 0.0238 * math.sin(q), 0.0077), math.degrees(q)):
                    p.poly([(-0.0025 if i % 6 else -0.0045, -0.0004, 0.0001), (0.002, -0.0004, 0.0001), (0.002, 0.0004, 0.0001), (-0.0025 if i % 6 else -0.0045, 0.0004, 0.0001)], "plastic", srgb("#1c1a18", "plastic"))
            for q, c in ((0.7, "#a02a20"), (2.35, "#2f6a3c")):
                p.lathe([(0.0028, 0.005), (0.0028, 0.012), (0.0005, 0.0125)], "plastic", 10, (0.0275 * math.cos(q), 0.0275 * math.sin(q), 0), srgb(c, "plastic"))
        p.box((-0.0085, -0.034, 0.039), (0.0085, -0.016, 0.066), "plastic", wire, skip="b")
        p.tube(bend([(0, -0.025, 0.064), (0, -0.022, 0.09), (0, -0.006, 0.125)], 3), 0.0036, "plastic", 6, wire, caps=False)
    a.sound("clock", (end, 3.5, 0.3))


# --- Rooms
def living(a: Asset) -> None:
    p = a.near
    blind(p, "w_living", 0.62, 38, 3, 0.012, bent=(5,))
    radiator(a, "S", -2.65, Y0, 26, 0.50)
    nails(p, "living", {"W": (-4.0, Y0), "N": (-4.0, 3.55)})
    for side, x, y in (("W", -4.0, 1.2), ("N", -3.3, 3.55), ("E", 0.95, 3.2), ("S", -0.95, Y0)):
        outlet(p, side, x, y)
    switch(p, "S", -0.6, Y0, 2, (-1, -1))
    globe(p, 0.1, 1.9, 0.12)


def kitchen(a: Asset) -> None:
    p = a.near
    blind(p, "w_sink", 0.30, 30, 5, 0.02)
    with on(p, "S", 0, Y0):
        x0, x1, s0, s1 = -EAST, -2.04, -3.14, -2.36
        base(p, x0, x1, ((x0 + 0.62, -3.24, "d"), (-3.24, -2.26, "s"), (-2.26, x1, "4")))
        worktop(p, x0, x1 + 0.012, (s0 + 0.012, -0.53, s1 - 0.012, -0.075))
        bowls(p, s0, -0.54, s1, -0.065)
        a.solid_box(x0, -DEEP, x1 + 0.012, 0)
    with on(p, "E", EAST, 0):
        base(p, -1.42, -Y0 - 0.60, ((-1.42, -Y0 - 0.62, "d"),))
        worktop(p, -1.42, -Y0 - DEEP - 0.002)
        a.solid_box(-1.42, -DEEP, -Y0, 0)
        upper(p, -1.42, -Y0 - 0.01, EYE, 2.12, 3, 0.31)
        with at(p, (-1.81, 0, 0)):
            stove(p)
            a.solid_box(-0.385, -0.655, 0.385, 0)
        base(p, -2.585, -2.205, ((-2.585, -2.205, "d"),))
        worktop(p, -2.585, -2.205)
        a.solid_box(-2.585, -DEEP, -2.205, 0)
        soft(p, (-2.19, -0.46, 1.55), (-1.43, 0, 1.66), 0.012, "enamel", WHITE_E, "k")  # a hood, its lamp off
        level_ = [(-2.17, -0.44, 1.549), (-2.17, -0.02, 1.549), (-1.45, -0.02, 1.549), (-1.45, -0.44, 1.549)]
        p.poly(level_, "metal", dim(STEEL, 0.6))
        upper(p, -2.19, -1.43, 1.66, 2.12, 2, 0.31)
        with at(p, (-2.98, -0.02, 0)):
            refrigerator(a)
    with on(p, "N", 0, 3.55):
        base(p, 2.38, 3.16, ((2.38, 3.16, "s"),))
        worktop(p, 2.37, 3.17)
        a.solid_box(2.37, -DEEP, 3.17, 0)
        cupboard(p)
        upper(p, 2.772, 3.16, EYE, 2.12, 1, 0.31)
    p.box((2.36, 3.24, 2.12), (3.18, 3.55, CEIL), "plaster", srgb("#a9ad93", "plaster"), skip="tk")  # boxed in over the cupboards
    p.box((EAST - 0.31, Y0, 2.12), (EAST, 2.2, CEIL), "plaster", srgb("#a9ad93", "plaster"), skip="trf")
    outlet(p, "W", 1.05, 0.5, 1.12)
    switch(p, "W", 1.05, 2.52, 1, (-1,))
    bulb(a)


def back(a: Asset) -> None:
    p = a.near
    radiator(a, "E", EAST, 5.9, 18, 0.56)
    globe(p, 2.5, 5.2, 0.14)
    for side, x, y in (("W", 0.55, 5.0), ("N", 2.45, Y1), ("E", EAST, 5.12)):
        outlet(p, side, x, y)
    switch(p, "E", EAST, 5.02, 1, (-1,))
    switch(p, "N", 2.14, Y1, 1, (-1,))


def hall(a: Asset) -> None:
    p = a.near
    globe(p, -1.9, 4.18, 0.11)
    blind_ = HOLES["w_hall"]  # a roller, let down by a hand's breadth or three; the rest is glass
    with on(p, "W", X0, (blind_.a + blind_.b) / 2), at(p, (0, 0.06, 0)):
        w, top, low = 0.43, blind_.z1 - 0.02, blind_.z1 - 0.34
        linen = srgb("#b9a777", "curtain")
        p.tube([(-w, 0, top), (w, 0, top)], 0.017, "wood_raw", 14, srgb("#8a7450", "wood_raw"))
        for s in (-1, 1):
            p.box((s * w - 0.004, -0.02, top - 0.022), (s * w + 0.004, 0.03, top + 0.02), "metal", STEEL)
        n = 10
        u = np.linspace(-1, 1, n + 1)
        hem = low + 0.012 * u + 0.004 * np.sin(u * 5)
        for y, g in ((-0.018, 1), (-0.0165, -1)):
            v = np.vstack([np.c_[u * (w - 0.012), y - 0.006 * np.cos(u * 1.5), hem], np.c_[u * (w - 0.012), np.full(n + 1, y), np.full(n + 1, top)]])
            f = [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
            p.add(v, f if g > 0 else [q[::-1] for q in f], "curtain", linen, smooth=True)
        p.tube(np.c_[u * (w - 0.012), np.full(n + 1, -0.0195) - 0.006 * np.cos(u * 1.5), hem], 0.006, "curtain", 8, dim(linen, 0.9))
        p.tube([(0, -0.024, low), (0, -0.026, low - 0.075)], 0.001, "cloth_plain", 4, srgb("#c8c0a4", "cloth_plain"), caps=False)
        t = np.linspace(0, 2 * math.pi, 17)
        p.tube(np.c_[0.012 * np.cos(t), np.full(17, -0.026), low - 0.087 + 0.012 * np.sin(t)], 0.0022, "cloth_plain", 6, srgb("#b0a684", "cloth_plain"), caps=False)
    # The hatch: a lid in a frame, a ring in it, one side a finger's breadth dirty where hands have pushed
    with at(p, (-5.98, 4.18, CEIL), pitch=180):
        o = lambda g, z: raise_(oblong(-0.34 + g, -0.34 + g, 0.34 - g, 0.34 - g, 0.004, 1), z)
        loops(p, [o(0, 0), o(0, 0.012), o(0.008, 0.016), o(0.05, 0.016), o(0.052, 0.004)], "trim", TRIM, smooth=False)
        p.poly(o(0.052, 0.004), "trim", dim(TRIM, 0.8))
        t = np.linspace(0, 2 * math.pi, 17)
        p.tube(np.c_[0.02 * np.cos(t), np.full(17, 0.2), 0.012 + 0.02 * (1 + np.sin(t)) * 0.9], 0.0022, "metal", 6, dim(STEEL, 0.8), caps=False)
    switch(p, "N", 0.40, 4.72, 1, (-1,))
    switch(p, "N", -2.52, 4.72, 1, (-1,))
    for side, x, y in (("S", -2.6, 3.65), ("N", -2.1, 4.72)):
        outlet(p, side, x, y)
    nails(p, "hall", {"N": (X0, 4.72)})


def hers(a: Asset) -> None:
    p = a.near
    blind(p, "w_hers", 1.0, 27, 11, 0.0, bent=(9,))
    radiator(a, "S", -5.45, Y0, 14, 0.56)
    nails(p, "hers", {"N": (X0, 3.55), "W": (X0, Y0), "E": (-4.1, 3.55)})
    for side, x, y in (("W", X0, 2.55), ("E", -4.1, 2.45)):
        outlet(p, side, x, y)
    switch(p, "N", -5.32, 3.55, 1, (-1,))
    globe(p, -5.45, 1.9, 0.13)


def bedroom(a: Asset) -> None:
    p = a.near
    blind(p, "w_bed", 0.40, 14, 17, 0.012)
    radiator(a, "N", -5.05, Y1, 14, 0.56)
    nails(p, "bedroom", {"W": (X0, 4.82)})
    for side, x, y in (("W", X0, 4.98), ("N", -4.25, Y1)):
        outlet(p, side, x, y)
    switch(p, "S", -3.64, 4.82, 1, (-1,))
    globe(p, -4.4, 6.0, 0.13)


def tub(a: Asset, x0: float, y0: float, x1: float, y1: float) -> None:
    """White, along the gable side; built in, tiled at its foot. Dry."""
    p, z = a.near, 0.42
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    with at(p, (cx, cy, 0), 90):  # its length along x here, the open side toward -y
        w, d = (y1 - y0) / 2, (x1 - x0) / 2
        t = np.sort(np.r_[fair(0.665, 0.297, 5.0, 68), [math.atan2(b, c) % (2 * math.pi) for b in (-d + 0.008, d) for c in (-w, w)]])
        k = np.minimum(w / np.maximum(np.abs(np.cos(t)), 1e-9), np.where(np.sin(t) > 0, d, d - 0.008) / np.maximum(np.abs(np.sin(t)), 1e-9))
        edge = np.c_[np.cos(t) * k, np.sin(t) * k, np.full(len(t), z)]
        inner = [oval(s, 0, rx * w / 0.72, ry * d / 0.36, h, e, t) for s, rx, ry, h, e in ((0, 0.665, 0.297, z, 5.5), (0, 0.653, 0.285, z - 0.004, 5.2), (0, 0.643, 0.275, z - 0.016, 5), (0.002, 0.632, 0.265, z - 0.05, 4.6), (-0.012, 0.605, 0.246, 0.27, 4.2), (-0.018, 0.59, 0.236, 0.17, 3.95), (-0.02, 0.575, 0.226, 0.125, 3.75), (-0.02, 0.548, 0.207, 0.098, 3.5), (-0.02, 0.505, 0.18, 0.084, 3.2), (-0.02, 0.44, 0.15, 0.079, 3.0), (-0.02, 0.3, 0.1, 0.078, 2.6))]
        n = len(t)
        p.add(np.vstack([edge, inner[0]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "enamel", WHITE_E)
        rings(p, inner, "enamel", WHITE_E, close=True)
        way = [(-d + 0.008, z), (-d - 0.004, z - 0.003), (-d - 0.011, z - 0.012), (-d - 0.012, z - 0.026), (-d - 0.008, z - 0.04), (-d, z - 0.05), (-d, 0.02), (-d + 0.01, 0.0)]
        m = len(way)
        p.add(np.array([(x, y, q) for x in (-w, w) for y, q in way]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "enamel", WHITE_E, smooth=True)
        with at(p, (0.42, 0.0, 0.0815)):
            p.lathe([(0.026, 0), (0.023, 0.002), (0.0005, 0.0024)], "metal", 18, tint=NICKEL)
    a.solid_box(x0, y0, x1 + 0.01, y1, 0.46)


def water_closet(p: Mesh) -> None:
    """Its tank at the wall on y 0; the lid is down."""
    t = np.arange(44) / 44 * 2 * math.pi
    tank = fair(0.205, 0.088, 7, 40)
    rings(p, [oval(0, -0.1, rx, ry, z, 7, tank) for rx, ry, z in ((0.165, 0.064, 0.365), (0.187, 0.078, 0.375), (0.198, 0.084, 0.42), (0.205, 0.0885, 0.69))], "enamel", WHITE_E)
    rings(p, [oval(0, -0.1, rx, ry, z, 7, tank) for rx, ry, z in ((0.208, 0.092, 0.691), (0.217, 0.0985, 0.697), (0.219, 0.0995, 0.717), (0.211, 0.0935, 0.728), (0.18, 0.066, 0.731))], "enamel", WHITE_E, close=True)
    with at(p, (-0.145, -0.1865, 0.635), pitch=90):
        p.lathe([(0.014, 0), (0.013, 0.007), (0.007, 0.01), (0.0065, 0.02)], "metal", 14, tint=NICKEL)
    p.tube([(-0.146, -0.206, 0.635), (-0.12, -0.21, 0.633), (-0.085, -0.212, 0.625)], [0.0065, 0.0055, 0.0085], "metal", 10, NICKEL)
    prof = ((0.118, 0.225, 0.0, -0.27, 3.2), (0.116, 0.222, 0.018, -0.27, 3.2), (0.102, 0.205, 0.04, -0.272, 3), (0.092, 0.19, 0.11, -0.28, 2.8), (0.102, 0.2, 0.19, -0.305, 2.6), (0.138, 0.225, 0.27, -0.355, 2.4), (0.172, 0.242, 0.335, -0.39, 2.2), (0.181, 0.246, 0.372, -0.396, 2.15), (0.179, 0.244, 0.386, -0.396, 2.15))
    rings(p, [oval(0, cy, rx, ry, z, e, t) for rx, ry, z, cy, e in prof], "enamel", WHITE_E)
    soft(p, (-0.12, -0.24, 0.26), (0.12, -0.03, 0.372), 0.02, "enamel", WHITE_E, "tbk")
    seat = srgb("#c9c4b4", "plastic")
    rings(p, [oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.239, 0.386), (0.186, 0.246, 0.391), (0.186, 0.246, 0.402), (0.18, 0.241, 0.405))], "plastic", seat)
    rings(p, [oval(0, -0.4, rx, ry, z, 2.2, t) for rx, ry, z in ((0.178, 0.238, 0.407), (0.185, 0.245, 0.411), (0.185, 0.245, 0.419), (0.172, 0.23, 0.427), (0.1, 0.14, 0.431))], "plastic", seat, close=True)
    for s in (-1, 1):
        p.tube([(s * 0.075 - 0.018, -0.178, 0.402), (s * 0.075 + 0.018, -0.178, 0.402)], 0.0095, "plastic", 10, seat)
    p.tube([(-0.18, -0.008, 0.17), (-0.18, -0.05, 0.17)], [0.011, 0.009], "metal", 10, NICKEL)
    with at(p, (-0.18, -0.05, 0.17), pitch=90):
        p.lathe([(0.006, 0), (0.017, 0.006), (0.017, 0.014), (0.004, 0.018)], "metal", 14, tint=NICKEL)
    p.tube([(-0.18, -0.042, 0.178), (-0.183, -0.05, 0.25), (-0.16, -0.075, 0.31), (-0.145, -0.09, 0.372)], 0.0045, "metal", 8, NICKEL, caps=False)


def basin(p: Mesh) -> None:
    """On a foot, white; against a wall at y 0. Its taps' tops are in danight.py: he painted them."""
    w, d, h = 0.27, 0.44, 0.80
    t = fair(w, d / 2, 4.6, 56)
    cy = -d / 2
    body = [oval(0, cy + s, rx, ry, z, e, t) for s, rx, ry, z, e in ((0.03, 0.09, 0.08, h - 0.21, 2.2), (0.02, 0.17, 0.14, h - 0.17, 2.4), (0.008, 0.235, 0.195, h - 0.1, 3.2), (0, w - 0.004, d / 2 - 0.004, h - 0.04, 4.5), (0, w, d / 2, h - 0.025, 5), (0, w - 0.002, d / 2 - 0.002, h - 0.006, 5), (0, w - 0.012, d / 2 - 0.012, h, 5))]
    rings(p, body, "enamel", WHITE_E)
    bowl = [oval(0, cy - 0.025, rx, ry, z, e, t) for rx, ry, z, e in ((0.2, 0.145, h, 2.5), (0.192, 0.137, h - 0.005, 2.5), (0.184, 0.13, h - 0.022, 2.5), (0.155, 0.107, h - 0.09, 2.3), (0.1, 0.07, h - 0.125, 2.1), (0.024, 0.022, h - 0.135, 2.0))]
    rings(p, [body[-1], bowl[0]], "enamel", WHITE_E)
    rings(p, bowl, "enamel", WHITE_E, close=True)
    disc(p, (0, cy - 0.025, h - 0.134), 0.02, "metal", NICKEL, 16)
    with at(p, (0, cy + 0.03, 0)):
        rings(p, [oval(0, 0, rx, ry, z, 2.6, t) for rx, ry, z in ((0.125, 0.11, 0), (0.123, 0.108, 0.02), (0.095, 0.085, 0.06), (0.075, 0.07, 0.3), (0.085, 0.078, 0.58), (0.1, 0.09, 0.62))], "enamel", WHITE_E)
    y = -0.055
    p.tube(bend([(0, y, h), (0, y - 0.004, h + 0.05), (0, y - 0.04, h + 0.07), (0, y - 0.095, h + 0.052)], 3), [0.015, 0.0145, 0.013, 0.012, 0.0118, 0.0115, 0.011, 0.0105, 0.01, 0.0098], "metal", 14, NICKEL)


def bath(a: Asset) -> None:
    p = a.near
    blind(p, "w_bath", 1.0, 12, 23, 0.03)
    tub(a, -2.45, 5.54, -1.76, Y1)
    with on(p, "E", -0.65, 6.05):
        basin(p)
        a.solid_box(-0.27, -0.45, 0.27, 0)
    with on(p, "N", -1.02, Y1):
        water_closet(p)
        a.solid_box(-0.22, -0.65, 0.22, 0)
    with on(p, "W", -2.45, 6.38):  # over the tub
        with at(p, (0, 0, 0.62), pitch=90):
            p.lathe([(0.03, 0), (0.026, 0.006), (0.021, 0.01)], "chrome", 18)
        p.tube([(0, -0.004, 0.62), (0, -0.09, 0.62), (0, -0.125, 0.612), (0, -0.135, 0.59)], [0.021, 0.021, 0.019, 0.016], "chrome", 14)
        for x in (-0.1, 0.1):
            with at(p, (x, 0, 0.80), pitch=90):
                p.lathe([(0.033, 0), (0.028, 0.01), (0.013, 0.014), (0.012, 0.034), (0.025, 0.04), (0.027, 0.056), (0.02, 0.063), (0.0005, 0.064)], "chrome", 16)
    globe(p, -1.5, 6.0, 0.11)
    switch(p, "S", -1.66, 4.82, 1, (-1,))


def garage(a: Asset) -> None:
    """Its walls are blocks; one step down; a tube of light over the bench, off."""
    p = a.near
    with at(p, (0, 0, DROP)):
        soft(p, (EAST + 0.1, 4.0, 0), (EAST + 0.46, 5.0, 0.18), 0.012, "concrete", srgb("#98958c", "concrete"), "lb")
    a.floor([(EAST + 0.1, 4.0), (EAST + 0.46, 4.0), (EAST + 0.46, 5.0), (EAST + 0.1, 5.0)], DROP + 0.18, "concrete")
    line = srgb("#5f5c55", "concrete")
    # Joints of the blocks, on the two long walls and the back, no deeper than a line: eight inches high, sixteen long
    for side, x, y, wide, gap in (("W", EAST + 0.1, Y0, Y1 - Y0, (3.86, 4.78)), ("E", X1, Y1, Y1 - Y0, (1.25, 2.19)), ("N", EAST + 0.1, Y1, X1 - EAST - 0.1, None)):
        with on(p, side, x, y):
            for j in range(1, 14):
                z = DROP + 0.2 * j
                if z > CEIL - 0.02:
                    break
                inside = gap and (z < 2.1 if side == "W" else 0.95 < z < 1.7)
                for u0, u1 in ((0, gap[0]), (gap[1], wide)) if inside else ((0, wide),):
                    quad(p, u0, z - 0.004, u1, z + 0.004, "concrete", line, -0.0012)
                for i in range(int(wide / 0.4) + 1):
                    u = 0.4 * i + (0.2 if j % 2 else 0)
                    if 0.02 < u < wide - 0.02 and not (gap and gap[0] - 0.02 < u < gap[1] + 0.02 and (z - 0.1 < 2.1 if side == "W" else 0.85 < z - 0.1 < 1.75)):
                        quad(p, u - 0.004, z - 0.196, u + 0.004, z - 0.004, "concrete", line, -0.001)
    with at(p, (7.05, 5.5, CEIL), 90, pitch=180):
        soft(p, (-0.62, -0.055, 0), (0.62, 0.055, 0.05), 0.008, "enamel", dim(WHITE_E, 0.9), "b")
        p.tube([(-0.59, 0, 0.072), (0.59, 0, 0.072)], 0.018, "glaze", 14, MILK)
        for s in (-1, 1):
            p.box((s * 0.6 - 0.012, -0.018, 0.045), (s * 0.6 + 0.012, 0.018, 0.092), "plastic", srgb("#c8c2ae", "plastic"))
    switch(p, "W", EAST + 0.1, 5.08, 2, (-1, -1))
    outlet(p, "E", X1, 4.86, 0.98)


def bare(a: Asset) -> None:
    """For looking at the empty house: nothing. It has its lamp."""


__all__ = ["BULB", "EYE", "HIGH", "back", "bare", "basin", "bath", "bedroom", "garage", "hall", "hers", "kitchen", "lay", "living", "plugged"]
