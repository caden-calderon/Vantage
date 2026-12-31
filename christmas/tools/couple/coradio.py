"""What one stays for in the young couple's kitchen: a radio that was his in school, its dial the warmest thing in the room, and the hood over the stove. And how the house answers: `answering` puts what is drawn inside of it into a box of its own."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from cofit import ENAMEL, HIGH, SOFFIT
from coplan import BACK, Y1
from cothings import (
    BLUETAPE,
    NICKEL,
    PAGE,
    PAINT,
    Pen,
    hers,
    layered,
    lead,
    lying_flat,
    mug,
    upright,
)
from cowalls import PAPER
from forms import bend, loops, oblong, soft
from kit import Asset, Mesh, Tint, srgb
from things import at, dim, disc, quad
from walls import on

BLACK, GREY = srgb("#232326", "plastic"), srgb("#6f7073", "plastic")
RADIO = (5.56, Y1 - 0.27, -24.0)
"""On the worktop right of the stove, turned toward whoever comes in."""


@contextmanager
def answering(a: Asset, name: str, does: str, when: str, until: str = "", grow: float = 0.001, takes: float = 0.0) -> Iterator[None]:
    """Whatever is drawn in here is one piece that answers to a deed: its box is measured, not guessed."""
    j = len(a.near.verts)
    yield
    v = np.vstack(a.near.verts[j:])
    a.piece(name, tuple(float(q) for q in v.min(0) - grow), tuple(float(q) for q in v.max(0) + grow), does, when, until=until, takes=takes)


def ring(x0: float, z0: float, x1: float, z1: float, r: float, y: float, n: int = 6) -> np.ndarray:
    return np.array([(x, y, z) for x, z in oblong(x0, z0, x1, z1, r, n)])


def speaker(p: Mesh, x: float, z: float, r: float, y: float) -> None:
    """Pressed tin in rings over a paper cone, a bright rim."""
    with at(p, (x, y, z), pitch=90):
        p.lathe([(r + 0.005, 0.0), (r + 0.0045, 0.0025), (r + 0.002, 0.0038), (r, 0.0030), (r - 0.001, 0.0005)], "chrome", 36, tint=NICKEL)
        prof = []
        for i in range(7):
            q = (r - 0.002) * (1 - i / 7)
            prof += [(q, 0.0008), (q - r * 0.045, 0.0026)]
        p.lathe([*prof, (0.0005, 0.0030)], "metal", 32, tint=srgb("#2c2d30", "metal"))


def cassette(p: Mesh, shell: str, label: str, seed: int) -> None:
    """Lying on its back; what is on it, in her hand."""
    soft(p, (-0.050, -0.032, 0), (0.050, 0.032, 0.0088), 0.0025, "plastic", srgb(shell, "plastic"), "b")
    p.poly([(-0.044, -0.014, 0.0091), (0.044, -0.014, 0.0091), (0.044, 0.027, 0.0091), (-0.044, 0.027, 0.0091)], "paper", PAGE)
    p.poly([(-0.044, 0.008, 0.0093), (0.044, 0.008, 0.0093), (0.044, 0.0115, 0.0093), (-0.044, 0.0115, 0.0093)], "paper", srgb("#c98a3a", "paper"))
    o = [(x, y - 0.001, 0.0094) for x, y in oblong(-0.031, -0.0085, 0.031, 0.0065, 0.007, 4)]
    p.poly(o, "plastic", srgb("#19191b", "plastic"))
    for s in (-1, 1):
        p.lathe([(0.0055, 0.0095), (0.0050, 0.0102), (0.0028, 0.0102), (0.0026, 0.0095)], "plastic", 14, (s * 0.021, -0.002, 0), srgb("#d8d5cb", "plastic"))
    pen = Pen(lying_flat(0.0095))
    pen.word(label, -0.040, 0.0155, 0.0072, 0.0009, 0.26, seed)
    layered(p, pen, srgb("#2c4a8c", "paper"), way=(0, 0, 1))


def radio(a: Asset) -> None:
    """Black, of plastic, a cassette in it, the paint gone from its corners; its aerial broke once and is mended with their blue tape. They had it on while they painted: a yellow thumb on the knob."""
    p, w, d, h = a.near, 0.185, 0.056, 0.182
    with on(p, "N", 0, 0), at(p, (RADIO[0], RADIO[1], HIGH + 0.0005), RADIO[2]):
        f = -d
        for s in (-1, 1):
            for y in (-0.036, 0.036):
                p.lathe([(0.011, 0.0), (0.011, 0.007)], "rubber", 14, (s * 0.14, y, 0), srgb("#151515", "rubber"))
        z0 = 0.006
        rows = [ring(-w + g, z0 + g, w - g, h - g, 0.026 - g * 0.5, y) for g, y in ((0.012, d), (0.004, d - 0.002), (0.0, d - 0.008), (0.0, f + 0.012), (0.0025, f + 0.004), (0.008, f))]
        loops(p, rows, "plastic", BLACK, cap=True, first=True)
        # The seam its two halves meet in, and a band of brushed tin across the front
        r_ = ring(-w - 0.0005, z0 - 0.0005, w + 0.0005, h + 0.0005, 0.026, 0.004)
        p.tube([*r_, r_[0]], 0.0008, "plastic", 4, dim(BLACK, 0.4), caps=False)
        band = ring(-w + 0.012, 0.018, w - 0.012, 0.128, 0.010, f - 0.0008)
        p.poly([tuple(q) for q in band], "metal", srgb("#8b8b8a", "metal"))
        speaker(p, -0.106, 0.073, 0.047, f - 0.0010)
        # The dial: a slot of light, a scale, a red needle
        soft(p, (-w + 0.014, f - 0.0035, 0.134), (w - 0.014, f, 0.169), 0.003, "plastic", srgb("#101012", "plastic"), "k")
        g0, g1, n = -w + 0.021, w - 0.021, 12
        x = np.linspace(g0, g1, n + 1)
        warm = 0.55 + 0.45 * np.exp(-(((np.linspace(-1, 1, n + 1) + 0.25) / 0.7) ** 2))
        v = np.r_[np.c_[x, np.full(n + 1, f - 0.0040), np.full(n + 1, 0.1385)], np.c_[x, np.full(n + 1, f - 0.0040), np.full(n + 1, 0.1650)]]
        hot = np.r_[warm, warm * 0.8]
        p.add(v, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "lit", np.c_[np.ones(len(v)), 0.60 + 0.05 * hot, 0.15 + 0.05 * hot, 0.018 * hot], smooth=True)
        pen = Pen(upright(f - 0.0044))
        for i, word in enumerate(("88", "92", "96", "100", "104", "108")):
            pen.word(word, g0 + 0.010 + 0.0525 * i, 0.1555, 0.0066, 0.0010, 0, i)
        for i in range(51):
            q = g0 + 0.010 + (g1 - g0 - 0.020) * i / 50
            pen.line([(q, 0.1500), (q, 0.1530 if i % 5 else 0.1545)], 0.0006 if i % 5 else 0.0009)
        pen.line([(g0 + 0.006, 0.1475), (g1 - 0.006, 0.1475)], 0.0007)
        layered(p, pen, srgb("#1c0f06", "paper"))
        p.box((-0.0395, f - 0.0062, 0.1390), (-0.0380, f - 0.0050, 0.1646), "plastic", srgb("#c22418", "plastic"), skip="k")
        # The cassette's door
        soft(p, (-0.040, f - 0.0085, 0.030), (0.105, f, 0.120), 0.0035, "plastic", srgb("#2b2b2e", "plastic"), "k")
        win = ring(-0.018, 0.052, 0.083, 0.100, 0.006, f - 0.0089)
        p.poly([tuple(q) for q in win], "glass_dark")
        for s in (-1, 1):
            with at(p, (0.0325 + s * 0.022, f - 0.0091, 0.076), pitch=90):
                p.lathe([(0.0092, 0.0), (0.0088, 0.0006), (0.0042, 0.0006), (0.0040, 0.0)], "plastic", 20, tint=srgb("#c9c5b8", "plastic"))
        with at(p, (0.142, f - 0.001, 0.090), pitch=90):  # tuning; a thumb of yellow on it
            p.lathe([(0.0215, 0.0), (0.0215, 0.0115), (0.0195, 0.0145), (0.0165, 0.0152), (0.0150, 0.0142), (0.0005, 0.0142)], "chrome", 40, tint=srgb("#a5a39c", "chrome"))
            disc(p, (0.006, 0.009, 0.0146), 0.0062, "enamel", PAINT, 14)
        with at(p, (0.142, f - 0.001, 0.045), pitch=90):
            p.lathe([(0.0125, 0.0), (0.0122, 0.0100), (0.0105, 0.0122), (0.0005, 0.0122)], "chrome", 32, tint=srgb("#a5a39c", "chrome"))
        with at(p, (-0.045, f - 0.0012, 0.0275), pitch=90):  # it runs
            p.lathe([(0.0022, 0.0), (0.0018, 0.0012), (0.0003, 0.0016)], "lit", 12, tint=(1.0, 0.06, 0.03, 0.20))
        for i in range(5):  # keys, the first of them red
            x0 = -0.036 + 0.028 * i
            soft(p, (x0, f + 0.008, h - 0.002), (x0 + 0.0255, f + 0.034, h + (0.0065 if i != 1 else 0.0025)), 0.0026, "plastic", srgb("#9a2a20" if i == 0 else "#8d8e90", "plastic"), "b")
        way = bend([(-w - 0.004, 0.012, 0.142), (-w - 0.006, 0.012, 0.176), (-w + 0.004, 0.012, 0.212), (-w + 0.035, 0.012, 0.2275), (0, 0.012, 0.2300), (w - 0.035, 0.012, 0.2275), (w - 0.004, 0.012, 0.212), (w + 0.006, 0.012, 0.176), (w + 0.004, 0.012, 0.142)], 5)
        p.tube(way, np.interp(np.linspace(0, 1, len(way)), (0, 0.2, 0.32, 0.68, 0.8, 1), (0.006, 0.006, 0.0085, 0.0085, 0.006, 0.006)), "plastic", 16, BLACK)
        # Its aerial, in five lengths, one of them mended
        a0, way_ = np.array([w - 0.030, 0.040, h - 0.004]), np.array([-0.40, 0.06, 0.91])
        way_ = way_ / np.linalg.norm(way_)
        p.lathe([(0.0085, 0.0), (0.0080, 0.007), (0.0045, 0.011)], "chrome", 16, tuple(a0), NICKEL)
        s0 = 0.006
        for i, long in enumerate((0.10, 0.095, 0.09, 0.085)):
            p.tube([a0 + way_ * s0, a0 + way_ * (s0 + long)], 0.0032 - 0.0006 * i, "chrome", 12, NICKEL)
            s0 += long - 0.001
        p.tube([a0 + way_ * s0, a0 + way_ * (s0 + 0.002), a0 + way_ * (s0 + 0.007), a0 + way_ * (s0 + 0.009)], [0.0016, 0.0034, 0.0034, 0.0014], "chrome", 12, NICKEL)
        p.tube([a0 + way_ * 0.186, a0 + way_ * 0.194, a0 + way_ * 0.206, a0 + way_ * 0.214], [0.0036, 0.0045, 0.0043, 0.0035], "paper", 12, BLUETAPE)
        with at(p, tuple(a0 + way_ * 0.200), 20):
            for s in (1, -1):
                p.poly([(0.003, -0.0003 * s, -0.008), (0.022, -0.0003 * s, -0.007), (0.020, -0.0003 * s, 0.008), (0.003, -0.0003 * s, 0.008)][::s], "paper", BLUETAPE)
        back = p.world((0.10, d + 0.001, 0.035))
        a.lamp("table", (-0.02, f - 0.045, 0.150), 0.022, (1, 0.50, 0.14), size=0.05, room="kitchen")
        a.sound("nightradio", (0, f - 0.02, 0.09))
    x, y = float(back[0]), float(back[1])
    lead(p, "N", 5.62, Y1 - 0.007, [(5.645, Y1 - 0.050, 1.08), (5.70, Y1 - 0.045, 0.97), (5.74, Y1 - 0.07, HIGH + 0.004), (x + 0.05, y + 0.05, HIGH + 0.004), (x, y, HIGH + 0.036)], z=1.17, lower=False, hue="#1b1b1d")
    with on(p, "N", 0, Y1, HIGH + 0.0005):
        with at(p, (5.715, -0.475, 0), 12):
            cassette(p, "#d8d5cb", "FOR PAINTING", 3)
        with at(p, (5.700, -0.478, 0.0104), -11):
            cassette(p, "#2b2b2e", "JUNE 8  SLOW ONES", 5)


def hood(a: Asset) -> None:
    """Over the stove, white enamel, 1958: a slope of tin with a lip, a grease filter, one bulb behind milk glass. It is on, for the cocoa."""
    p, x0, x1, z0, z1 = a.near, 4.527, 5.293, 1.605, 1.7185
    with on(p, "N", 0, Y1):
        prof = [(-0.0075, z0), (-0.480, z0), (-0.487, z0 + 0.003), (-0.490, z0 + 0.010), (-0.490, z0 + 0.034), (-0.487, z0 + 0.041), (-0.480, z0 + 0.046), (-0.345, z1 - 0.010), (-0.332, z1 - 0.002), (-0.322, z1), (-0.0075, z1)]
        n = len(prof)
        v = np.array([(x, y, z) for x in (x0, x1) for y, z in prof])
        p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(1, n - 1)], "enamel", ENAMEL, smooth=True)
        p.poly([tuple(q) for q in v[:n]], "enamel", ENAMEL)
        p.poly([tuple(q) for q in v[n:][::-1]], "enamel", ENAMEL)
        low = lambda a_, b_, c_, d_, z, mat, t: p.poly([(a_, b_, z), (a_, d_, z), (c_, d_, z), (c_, b_, z)], mat, t)
        low(x0, -0.480, x1, -0.0075, z0, "enamel", dim(ENAMEL, 0.92))
        low(x0 + 0.05, -0.40, x0 + 0.40, -0.10, z0 - 0.0008, "metal", srgb("#77756e", "metal"))
        for i in range(14):
            q = x0 + 0.062 + 0.025 * i
            low(q, -0.39, q + 0.010, -0.11, z0 - 0.0014, "metal", srgb("#3c3a36", "metal"))
        lens = [np.array([(x, y, z) for x, y in oblong(4.985 + g, -0.33 + g, 5.225 - g, -0.17 - g, 0.03, 5)][::-1]) for g, z in ((0.0, z0 - 0.0006), (0.002, z0 - 0.012), (0.014, z0 - 0.022), (0.04, z0 - 0.026))]
        loops(p, lens, "lit", (1.0, 0.66, 0.34, 0.10), cap=True)
        for i, x in enumerate((4.60, 4.655)):  # fan and lamp
            with at(p, (x, -0.4895, z0 + 0.022), pitch=90):
                p.lathe([(0.0135, 0.0), (0.0130, 0.0075), (0.0105, 0.0100), (0.0005, 0.0100)], "plastic", 24, tint=srgb("#2a2a2c", "plastic"))
                p.box((-0.0012, -0.011, 0.0098), (0.0012, 0.011, 0.0112), "plastic", srgb("#d8d4c6", "plastic"), skip="b")
            del i
        a.lamp("table", (5.105, -0.34, z0 - 0.075), 0.040, (1, 0.58, 0.25), size=0.06, room="kitchen")


def poured(a: Asset, yolk: Tint, ware: Tint) -> None:
    """The mug that waited: once one has stood by the radio and gone, it stands there, full. Baked where it will stand it threw its shadow there all evening; so it waits in the furnace's closet, which is shut, in a box of its own under
    a lamp that hangs over it as the hood's hangs over the worktop, and the deed swings it across about a hinge so far off that it hardly turns (as her_plate in tools/home/tonight.py)."""
    p = a.near
    b, c, z = np.array((5.83, 4.42)), np.array((5.375, Y1 - 0.455)), HIGH + 0.0015
    x0, y0, x1, y1, z0, z1 = 5.40, 4.285, 6.08, 4.70, z - 0.0008, 1.68
    corner = lambda i, j, k: ((x0, x1)[i], (y0, y1)[j], (z0, z1)[k])
    for q in (((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)), ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)), ((1, 1, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0)), ((0, 1, 1), (0, 0, 1), (0, 0, 0), (0, 1, 0)), ((1, 0, 1), (1, 1, 1), (1, 1, 0), (1, 0, 0))):
        p.poly([corner(*k) for k in q], "plaster", (0.42, 0.39, 0.31, 0))
    a.lamp("table", (float(b[0] + 5.105 - c[0]), float(b[1] + Y1 - 0.34 - c[1]), 1.53), 0.055, (1, 0.58, 0.25), size=0.06, room="kitchen")
    for _ in range(6):  # light is worked out finely only where somebody could stand; the bake must think so here
        a.floor([(x0 + 0.03, y0 + 0.03), (x1 - 0.03, y0 + 0.03), (x1 - 0.03, y1 - 0.03), (x0 + 0.03, y1 - 0.03)], 0, "lino")
    j = len(p.verts)
    with at(p, (*b, z), 200):
        mug(p, yolk, full=0.078, drink="#5a3520", inside=ware)
    v = np.vstack(p.verts[j:])
    d, far = c - b, 20.0
    long = float(np.hypot(*d))
    hinge = (b + c) / 2 + np.array((-d[1], d[0])) / long * math.sqrt(far**2 - long**2 / 4)
    turn = 2 * math.degrees(math.asin(long / 2 / far))
    w = math.radians(turn)
    got = hinge + np.array(((math.cos(w), -math.sin(w)), (math.sin(w), math.cos(w)))) @ (b - hinge)
    assert np.hypot(*(got - c)) < 1e-6, "the mug would miss the worktop"
    a.piece("full_mug", tuple(v.min(0) - 0.0003), tuple(v.max(0) + 0.0003), "swings", "poured", hinge=(float(hinge[0]), float(hinge[1])), turn=turn, takes=0.05)


def deeds(a: Asset) -> None:
    a.deed("listen", (4.7, 5.55, X_SIDE, 7.1))
    for box in ((-0.9, 0.3, 6.6, 3.9), (-2.4, 4.4, 0.35, 7.5), (-5.4, 3.25, -1.2, 4.1)):
        a.deed("poured", box, after="listen")


X_SIDE = 6.7


def bare_wall(p: Mesh) -> None:
    """Over the place of their table: where a clock hung, round, large, and in it the young ones' own, much too small, as their refrigerator is; and the oblong of a calendar, its year's nail beside last year's, thirty-eight of them."""
    clean, dirt = PAPER["kitchen"][2], dim(PAPER["kitchen"][1], 0.80)
    with on(p, "S", 0, BACK):
        cx, cz, r = -2.95, 1.98, 0.172
        t = np.linspace(0, 2 * math.pi, 49)
        v = np.vstack([np.c_[cx + q * np.cos(t), np.full(49, y), cz + q * np.sin(t)] for q, y in ((r + 0.022, -0.0004), (r + 0.002, -0.0009), (r - 0.002, -0.0010))])
        c = np.vstack([np.tile(np.array(k), (49, 1)) for k in (PAPER["kitchen"][1], dirt, clean)])
        p.add(v, [(k * 49 + i, k * 49 + i + 1, (k + 1) * 49 + i + 1, (k + 1) * 49 + i) for k in range(2) for i in range(48)], "plaster", c, smooth=True)
        p.poly([tuple(q) for q in v[98:146]], "plaster", clean)
        x0, z0, x1, z1 = -2.32, 1.33, -2.00, 1.80
        for g, y, tint in ((0.012, -0.0006, dirt), (0.0, -0.0011, clean)):
            quad(p, x0 - g, z0 - g, x1 + g, z1 + g, "plaster", tint, y)
        rng = np.random.default_rng(38)
        for i in range(38):
            q = (-2.16 + float(rng.normal(0, 0.011)), 1.822 + float(rng.normal(0, 0.007)))
            k = 0.0011 + 0.0006 * (i % 3 == 0)
            p.poly([(q[0] + k * math.cos(b), -0.0014, q[1] + k * math.sin(b)) for b in np.arange(8) / 8 * 2 * math.pi], "plaster", srgb("#4a4234", "plaster"))
        with at(p, (cx + 0.004, -0.001, cz + 0.03), roll=-3), at(p, pitch=90):
            p.lathe([(0.088, 0.0), (0.098, 0.004), (0.101, 0.014), (0.098, 0.024), (0.091, 0.027), (0.087, 0.024), (0.086, 0.016)], "plastic", 56, tint=srgb("#d9b03a", "plastic"))
            p.lathe([(0.0862, 0.0162), (0.0005, 0.0162)], "paper", 48, tint=srgb("#dedbd0", "paper"))
        with at(p, (cx + 0.004, -0.001, cz + 0.03), roll=-3):
            pen = Pen(upright(-0.0172))
            for i in range(12):
                b = math.pi / 2 - i * math.pi / 6
                pen.line([(k * math.cos(b), k * math.sin(b)) for k in ((0.062 if i % 3 == 0 else 0.069), 0.077)], 0.0042 if i % 3 == 0 else 0.0022)
            b0, b1 = math.pi / 2 - 2 * math.pi * (11 + 53 / 60) / 12, math.pi / 2 - 2 * math.pi * 53 / 60
            layered(p, pen, srgb("#2a2a2c", "paper"))
            hands = Pen(upright(-0.0190))
            hands.line([(-0.010 * math.cos(b0), -0.010 * math.sin(b0)), (0.042 * math.cos(b0), 0.042 * math.sin(b0))], 0.0050)
            hands.line([(-0.012 * math.cos(b1), -0.012 * math.sin(b1)), (0.066 * math.cos(b1), 0.066 * math.sin(b1))], 0.0034)
            layered(p, hands, srgb("#1a1a1c", "paper"))
            with at(p, (0, -0.0175, 0), pitch=90):
                p.lathe([(0.005, 0.0), (0.0045, 0.0030), (0.0005, 0.0035)], "plastic", 14, tint=srgb("#1a1a1c", "plastic"))


__all__ = ["SOFFIT", "answering", "bare_wall", "deeds", "hers", "hood", "poured", "radio"]
