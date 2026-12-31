"""The hall: a lamp that has been left on for whoever comes, the school's hand bell, the tall clock, two pairs of slippers with their heels to the lowest step. Up the stairs the class photographs, 1953 to 1992, one a year, the same steps, the same
door, the same two teachers growing older at both ends; beside one small face in each a pencil has made a tick."""

from __future__ import annotations

import math

import numpy as np
from cahand import penned
from calibrary import raised_flat
from caplan import FOOT, HEAD, LEFT, SIDE
from casmall import PENCIL, table_lamp
from castairs import slope
from cawalls import BRASS, BRASS_C
from kit import Asset, Mesh, Tint, srgb
from living import woven
from prints import SNAPS, framed
from small import aimed, cable, plugged
from things import at, dim, level, quad, rounded
from things import lean as lean_
from walls import on, outlet, switch
from wear import hanging

CLOCKWOOD: Tint = (0.50, 0.42, 0.38, 0.12)
EAST, NORTH = 1.15, 4.0
YEARS = tuple(range(1953, 1993))
OLD = ("class53", "class61", "class68", "class74", "class82", "class90")


def hall(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    photographs(p)
    clock(a)
    hall_table(a)
    coats(p)
    with at(p, (LEFT + 0.52, FOOT - 0.20, 0.0005), 184):
        slippers(p, srgb("#7a3a30", "wool"), 0.98)
    with at(p, (LEFT + 0.26, FOOT - 0.22, 0.0005), 176):
        slippers(p, srgb("#3c4a5a", "wool"), 1.06)
    runner(p)
    switch(p, "E", EAST, 0.86, 2, (1, 0))
    woven(p, first)
    a.sound("tallclock", (-0.29, 3.85, 1.6))


# --- Forty years
def yearly(year: int) -> tuple[str, bool]:
    """The picture of a year, and whether it is turned over to be another one."""
    if f"y{year}" in SNAPS:
        return f"y{year}", False
    k = min(range(6), key=lambda i: abs(int(OLD[i][-2:]) + 1900 - year))
    return OLD[k], bool(year % 2)


def photographs(p: Mesh) -> None:
    """Three rows that climb with the steps, thirteen in each and one more: the years run up in threes. They stand, for the round window over the school's door belongs in the picture."""
    rng = np.random.default_rng(1931)
    w, h = 0.176, 0.226
    for k, year in enumerate(YEARS):
        i, r = divmod(k, 3)
        y = 1.93 + 0.2325 * i
        z = slope(y) + 1.02 + 0.262 * r
        name, flip = yearly(year)
        with on(p, "W", LEFT, y, z, float(rng.normal(0, 0.35))):
            framed(p, "snaps", name, w, h, "walnut", dim((0.50, 0.43, 0.38, 0.1), float(rng.uniform(0.9, 1.1))), 0.013, thick=0.012, flip=flip)
            u, v = SPOT.get(year, (float(rng.uniform(-0.28, 0.28)), float(rng.choice([0.05, -0.07, -0.19]))))
            with at(p, (u * (w - 0.026), -0.0046, v * (h - 0.026))):
                check(p, 0.0085)


SPOT: dict[int, tuple[float, float]] = {}
"""Beside whose face the tick is, in shares of the picture from its middle; where nothing is said, somewhere among the rows."""


def check(p: Mesh, tall: float) -> None:
    """A tick in soft pencil."""
    o = np.array([(-0.45, 0.05), (-0.22, -0.28), (-0.08, -0.40), (0.10, -0.05), (0.32, 0.38), (0.52, 0.62)]) * tall
    half = np.array([0.045, 0.07, 0.075, 0.06, 0.05, 0.025]) * tall
    d = np.gradient(o, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    v = np.vstack([o - n * half[:, None], o + n * half[:, None]])
    p.add(np.c_[v[:, 0], np.zeros(12), v[:, 1]], [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "paper", (*(c * 0.8 for c in PENCIL[:3]), 0.0))


# --- The clock
def clock(a: Asset) -> None:
    """Cherry, from his father: a painted dial, brass weights behind a narrow door, two minutes to twelve. It stands against the end wall, and is heard on the other side of it."""
    p = a.near
    wood = CLOCKWOOD
    with on(p, "N", -0.29, NORTH):
        def block(w: float, d: float, z0: float, z1: float, r: float = 0.004) -> None:
            p.bevel_box((-w / 2, -d, z0), (w / 2, -0.002, z1), r, "walnut", wood)

        def mould(w: float, d: float, prof: list[tuple[float, float]]) -> None:
            """A profile that goes round front and sides: (how far out, height)."""
            o = [(-w / 2, 0.0, -1, 0), (-w / 2, -d, -1, -1), (w / 2, -d, 1, -1), (w / 2, 0.0, 1, 0)]
            m = len(prof)
            v = np.array([(x + sx * q, y + sy * q, z) for x, y, sx, sy in o for q, z in prof])
            p.add(v, [(k * m + i, (k + 1) * m + i, (k + 1) * m + i + 1, k * m + i + 1) for k in range(3) for i in range(m - 1)], "walnut", wood)

        for x in (-0.185, 0.185):
            for y in (-0.20, -0.045):
                p.lathe([(0.016, 0.0), (0.024, 0.012), (0.026, 0.028), (0.018, 0.042), (0.024, 0.055)], "walnut", 14, (x, y, 0), wood)
        block(0.46, 0.235, 0.05, 0.075, 0.006)
        block(0.43, 0.220, 0.07, 0.50)
        with at(p, (0, -0.2205, 0)):
            v = [(x, -d, z) for q, d in ((0.0, 0.0), (0.006, 0.006), (0.016, 0.006), (0.024, -0.0005)) for x, z in ((-0.165 + q, 0.125 + q), (0.165 - q, 0.125 + q), (0.165 - q, 0.45 - q), (-0.165 + q, 0.45 - q))]
            p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(3) for i in range(4)], "walnut", wood)
        mould(0.43, 0.220, [(0.004, 0.485), (0.012, 0.492), (0.012, 0.504), (0.002, 0.516), (-0.030, 0.545), (-0.044, 0.552)])
        block(0.335, 0.176, 0.54, 1.49)
        # Its narrow door: a round-headed pane, the weights and the pendulum behind
        with at(p, (0, -0.1765, 0)):
            t = np.linspace(0, math.pi, 13)
            o = [(-0.098, 0.64), (0.098, 0.64), *((0.098 * math.cos(q), 1.31 + 0.075 * math.sin(q)) for q in t)]
            n = len(o)
            c = np.array([0, 1.0])
            rings = [np.array(o) + (np.array(o) - c) / np.maximum(np.linalg.norm(np.array(o) - c, axis=1), 1e-9)[:, None] * g for g in (0.028, 0.024, 0.006, 0.0)]
            v = np.array([(x, -d, z) for r, d in zip(rings, (0.0, 0.010, 0.010, 0.004), strict=True) for x, z in r])
            p.add(v, [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(3) for i in range(n)], "walnut", dim(wood, 1.05))
            p.poly([(x, 0.0005 - 0.001, z) for x, z in o], "rubber", (0.42, 0.38, 0.34, 0))
            for x, z in ((-0.045, 0.98), (0.045, 0.90)):
                p.tube([(x, -0.0045, z + 0.22), (x, -0.0045, 1.36)], 0.0008, "chrome", 4, BRASS_C, caps=False)
                half_round(p, x, z, 0.020, 0.20)
            p.tube([(0.0, -0.0030, 0.80), (0.002, -0.0030, 1.36)], 0.0016, "chrome", 5, BRASS_C, caps=False)
            p.poly([(0.0 + 0.042 * math.cos(q), -0.0042, 0.775 + 0.042 * math.sin(q)) for q in np.arange(28) / 28 * 2 * math.pi], "chrome", BRASS_C)
            p.clear(points=[(x, -0.0062, z) for x, z in o])
            p.tube([(0.112, -0.010, 1.02), (0.112, -0.018, 1.02)], 0.006, "chrome", 12, BRASS_C)
        mould(0.335, 0.176, [(0.002, 1.475), (0.012, 1.486), (0.020, 1.508), (0.044, 1.534), (0.058, 1.540)])
        # The hood: turned pillars, the dial, a broken scroll over it with three brass balls
        block(0.455, 0.232, 1.535, 1.565, 0.005)
        block(0.40, 0.205, 1.56, 2.00)
        for x in (-0.205, 0.205):
            p.lathe(lean_(rounded([(0.0145, 1.565), (0.0165, 1.572), (0.0125, 1.584), (0.0115, 1.60), (0.0135, 1.70), (0.0120, 1.90), (0.0105, 1.955), (0.0155, 1.968), (0.0125, 1.978), (0.0165, 1.992)], 2), 0.0004), "walnut", 16, (x, -0.212, 0), wood)
        with at(p, (0, -0.2055, 1.765)):
            face(p)
        mould(0.40, 0.205, [(0.004, 1.985), (0.014, 1.992), (0.018, 2.006), (0.034, 2.020), (0.046, 2.034), (0.048, 2.042), (0.0, 2.044)])
        block(0.40, 0.205, 2.0, 2.046, 0.002)
        for s in (-1, 1):  # swan's necks
            q = np.linspace(0, 1, 15)
            x, z = 0.225 - 0.165 * q, 2.046 + 0.115 * np.sin(q * math.pi / 2) ** 2.2
            top = np.c_[s * x, z]
            low = np.c_[s * x, np.full(15, 2.044)]
            v = np.array([(u, y, w) for y in (-0.225, -0.205) for o in (top, low) for u, w in o])
            f = [(15 + i, 16 + i, 1 + i, i) for i in range(14)]
            p.add(v[:30], [g if s < 0 else g[::-1] for g in f], "walnut", wood)
            p.add(v[30:], [g[::-1] if s < 0 else g for g in f], "walnut", wood)
            p.tube([(s * (a_ + 0.004), -0.222, b_ + 0.004) for a_, b_ in zip(x, z, strict=True)], 0.0095, "walnut", 10, dim(wood, 1.1))
            p.tube([(s * 0.052, -0.236, 2.158), (s * 0.052, -0.205, 2.158)], 0.020, "walnut", 18, wood)
            p.tube([(s * 0.052, -0.238, 2.158), (s * 0.052, -0.236, 2.158)], 0.008, "chrome", 14, BRASS_C)
        for x, z, k in ((0.0, 2.06, 1.0), (-0.212, 2.052, 0.8), (0.212, 2.052, 0.8)):
            p.bevel_box((x - 0.016 * k, -0.226, z - 0.012), (x + 0.016 * k, -0.194, z + 0.020 * k), 0.003, "walnut", wood)
            p.lathe(lean_(rounded([(0.008 * k, 0.018 * k), (0.005 * k, 0.026 * k), (0.016 * k, 0.040 * k), (0.018 * k, 0.052 * k), (0.011 * k, 0.066 * k), (0.004 * k, 0.074 * k), (0.0004, 0.100 * k)], 3), 0.0003), "chrome", 16, (x, -0.21, z), BRASS_C)
        a.solid_box(-0.23, -0.235, 0.23, 0, 2.1)


def half_round(p: Mesh, x: float, z: float, r: float, tall: float) -> None:
    """A brass weight, the half of it one sees."""
    q = np.linspace(-math.pi, 0, 9)
    prof = ((0.3, tall + 0.012), (0.9, tall), (1.0, tall - 0.008), (1.0, 0.008), (0.9, 0.0), (0.0, 0.0))
    v = np.array([(x + r * k * math.cos(t), -0.0008 + 0.24 * r * k * math.sin(t), z + h) for k, h in prof for t in q])
    p.add(v, [(i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j + 1, (i + 1) * 9 + j)[::-1] for i in range(len(prof) - 1) for j in range(8)], "chrome", BRASS_C, smooth=True)


def face(p: Mesh) -> None:
    """Painted on iron: roses in the corners, a landscape in the arch, black figures; two minutes to twelve."""
    r, cream = 0.128, srgb("#ddd2b4", "trim")
    p.bevel_box((-0.156, -0.006, -0.160), (0.156, 0.0, 0.205), 0.003, "walnut", dim(CLOCKWOOD, 0.9))
    y = -0.0066
    t = np.linspace(0, math.pi, 17)
    o = [(-0.140, -0.142), (0.140, -0.142), (0.140, 0.140), *((0.095 * math.cos(q), 0.140 + 0.052 * math.sin(q)) for q in t), (-0.140, 0.140)]
    p.poly([(x, y, z) for x, z in o], "trim", cream)
    n = 48
    for q0, q1, c, d in ((r, r - 0.0012, "#2a2622", 1), (r - 0.022, r - 0.0228, "#2a2622", 1)):
        w = np.arange(n + 1) / n * 2 * math.pi
        v = np.array([(q * math.cos(s), y - 0.0004 * d, q * math.sin(s)) for q in (q0, q1) for s in w])
        p.add(v, [(n + 1 + i, n + 2 + i, i + 1, i)[::-1] for i in range(n)], "paper", srgb(c, "paper"))
    ink = srgb("#221e1a", "paper")
    for k in range(60):  # minutes; at the hours a wedge
        s = math.pi / 2 - k * math.pi / 30
        u, w = np.array([math.cos(s), math.sin(s)]), np.array([-math.sin(s), math.cos(s)])
        lo, hi, e = (r - 0.0222, r - 0.012, 0.0011) if k % 5 == 0 else (r - 0.0222, r - 0.0185, 0.0004)
        q = [u * lo - w * e, u * lo + w * e, u * hi + w * e, u * hi - w * e]
        p.poly([(a, y - 0.0006, b) for a, b in q][::-1], "paper", ink)
    strokes = {1: "I", 2: "II", 3: "III", 4: "IIII", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII"}
    for k, text in strokes.items():
        s = math.pi / 2 - k * math.pi / 6
        with at(p, ((r - 0.040) * math.cos(s), y - 0.0008, (r - 0.040) * math.sin(s)), roll=k * 30):
            wide = sum(0.0058 if c == "I" else 0.0120 for c in text)
            x = -wide / 2
            for c in text:
                w = 0.0058 if c == "I" else 0.0120
                m = x + w / 2
                if c == "I":
                    quad(p, m - 0.0011, -0.0115, m + 0.0011, 0.0115, "paper", ink)
                else:
                    legs = (((m - 0.0046, 0.0115), (m, -0.0115)), ((m + 0.0046, 0.0115), (m, -0.0115))) if c == "V" else (((m - 0.0046, 0.0115), (m + 0.0046, -0.0115)), ((m + 0.0046, 0.0115), (m - 0.0046, -0.0115)))
                    for i, ((x0, z0), (x1, z1)) in enumerate(legs):
                        e = 0.0013 if i == 0 else 0.0006
                        p.poly([(x0 - e, -0.0001 * i, z0), (x1 - e, -0.0001 * i, z1), (x1 + e, -0.0001 * i, z1), (x0 + e, -0.0001 * i, z0)], "paper", ink)
                x += w
    rose, leaf = srgb("#a8483e", "paper"), srgb("#5a7048", "paper")
    for sx in (-1, 1):
        for sz in (-1, 1):
            c = np.array([sx * 0.114, sz * 0.114 + (0.0 if sz < 0 else -0.002)])
            for q in range(4):
                s = q * 1.57 + 0.5
                p.poly([(c[0] + 0.016 * math.cos(s) + a, y - 0.0005, c[1] + 0.016 * math.sin(s) + b) for a, b in ((0.007 * math.cos(w), 0.005 * math.sin(w)) for w in np.arange(6) * 1.0472)], "paper", leaf)
            p.poly([(c[0] + 0.0105 * math.cos(w), y - 0.0008, c[1] + 0.0105 * math.sin(w)) for w in np.arange(10) / 10 * 6.283], "paper", rose)
            p.poly([(c[0] + 0.005 * math.cos(w), y - 0.0010, c[1] + 0.001 + 0.005 * math.sin(w)) for w in np.arange(8) / 8 * 6.283], "paper", dim(rose, 1.5))
    # In the arch a hill, a house with one window, a moon
    p.poly([(-0.090, y - 0.0004, 0.143), (0.090, y - 0.0004, 0.143), *((0.090 * math.cos(q), y - 0.0004, 0.143 + 0.046 * math.sin(q)) for q in t)], "paper", srgb("#5a7a92", "paper"))
    p.poly([(-0.088, y - 0.0006, 0.143), (0.088, y - 0.0006, 0.143), (0.05, y - 0.0006, 0.160), (0.01, y - 0.0006, 0.168), (-0.04, y - 0.0006, 0.158)], "trim", (0.55, 0.57, 0.60, 0))
    p.poly([(-0.010, y - 0.0008, 0.158), (0.014, y - 0.0008, 0.158), (0.014, y - 0.0008, 0.170), (0.002, y - 0.0008, 0.179), (-0.010, y - 0.0008, 0.170)], "paper", srgb("#8a3a30", "paper"))
    p.poly([(-0.002, y - 0.0010, 0.161), (0.005, y - 0.0010, 0.161), (0.005, y - 0.0010, 0.168), (-0.002, y - 0.0010, 0.168)], "trim", srgb("#e8c878", "trim"))
    p.poly([(0.045 + 0.006 * math.cos(w), y - 0.0008, 0.178 + 0.006 * math.sin(w)) for w in np.arange(12) / 12 * 6.283], "trim", (0.62, 0.6, 0.5, 0))
    iron = srgb("#1c1a18", "metal")
    for turn, long, wide, d in ((-0.98 * 30 * 0.0 - 1.0, 0.068, 0.0046, 0.0024), (-(58 * 6 - 360), 0.104, 0.0034, 0.0044)):  # hour, minute
        with at(p, (0, y - d, 0), roll=-turn):
            o = [(-0.0014, -0.014), (0.0014, -0.014), (0.0016, long * 0.55), (wide, long * 0.68), (0.0014, long * 0.80), (0, long), (-0.0014, long * 0.80), (-wide, long * 0.68), (-0.0016, long * 0.55)]
            p.poly([(x, 0, z) for x, z in o], "metal", iron)
    p.tube([(0, y, 0), (0, y - 0.0075, 0)], 0.0042, "chrome", 12, BRASS_C)
    p.clear(points=[(x, -0.0125, z) for x, z in ((-0.146, -0.148), (0.146, -0.148), (0.146, 0.196), (-0.146, 0.196))])
    raised_flat_wood(p)


def raised_flat_wood(p: Mesh) -> None:
    """The hood's own door frame round the dial."""
    v = [(x, -d, z) for q, d in ((0.0, 0.006), (0.0, 0.014), (0.004, 0.016), (0.012, 0.014), (0.014, 0.006)) for x, z in ((-0.158 + q, -0.162 + q), (0.158 - q, -0.162 + q), (0.158 - q, 0.208 - q), (-0.158 + q, 0.208 - q))]
    p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(4) for i in range(4)], "walnut", dim(CLOCKWOOD, 1.08))


# --- The table
def hall_table(a: Asset) -> None:
    p, h = a.near, 0.77
    wood: Tint = (0.55, 0.48, 0.44, 0.12)
    y = 2.92
    with on(p, "E", EAST, y):
        w, d = 0.47, 0.335
        p.bevel_box((-w, -d, h - 0.022), (w, -0.022, h), 0.007, "walnut", wood)
        p.box((-w + 0.035, -d + 0.030, h - 0.125), (w - 0.035, -0.030, h - 0.022), "walnut", wood, skip="bt")
        with at(p, (0, -d + 0.030, h - 0.074)):
            p.bevel_box((-0.19, -0.007, -0.040), (0.19, 0.002, 0.040), 0.003, "walnut", dim(wood, 1.06))
            for x in (-0.10, 0.10):
                p.tube([(x - 0.022, -0.008, 0.004), (x - 0.020, -0.017, -0.006), (x, -0.020, -0.011), (x + 0.020, -0.017, -0.006), (x + 0.022, -0.008, 0.004)], 0.0028, "chrome", 8, BRASS_C)
                for s in (-0.022, 0.022):
                    p.tube([(x + s, -0.006, 0.005), (x + s, -0.0115, 0.005)], 0.0062, "chrome", 12, BRASS_C)
        for x in (-w + 0.055, w - 0.055):
            for q in (-d + 0.050, -0.050):
                p.box((x - 0.020, q - 0.020, h - 0.16), (x + 0.020, q + 0.020, h - 0.03), "walnut", wood, skip="t")
                p.lathe(lean_(rounded([(0.0125, 0.0), (0.017, 0.012), (0.0125, 0.026), (0.0155, 0.10), (0.0205, 0.36), (0.0165, 0.50), (0.022, 0.53), (0.0165, 0.56), (0.020, h - 0.158)], 3), 0.0005), "walnut", 16, (x, q, 0), wood)
        a.solid_box(-w, -d, w, -0.01, h)
        with at(p, (-0.20, -0.185, h)):
            table_lamp(a, "hall", 0.20, body="china", tall=0.60, r=0.175, bright=0.9)
        with at(p, (0.185, -0.20, h), 14):
            hand_bell(p)
        with at(p, (0.02, -0.235, h)):  # keys
            p.lathe(lean_(rounded([(0.028, 0.0), (0.030, 0.004), (0.046, 0.014), (0.058, 0.026), (0.056, 0.0268), (0.042, 0.016), (0.0004, 0.010)], 3), 0.0004), "walnut", 26, tint=(0.75, 0.62, 0.52, 0.1))
            for k, q in enumerate((0.3, 1.5, 2.9, 4.4)):
                with at(p, (0.012 * math.cos(q), 0.012 * math.sin(q), 0.0135 + 0.003 * k), math.degrees(q) + 40):
                    ring = np.linspace(0, 2 * math.pi, 13)
                    p.tube(np.c_[-0.012 + 0.0085 * np.cos(ring), 0.0085 * np.sin(ring), 0 * ring], 0.0013, "chrome", 6, BRASS_C if k % 2 else (0.45, 0.45, 0.45, 0.1), caps=False)
                    p.box((-0.0036, -0.0014, -0.0009), (0.030, 0.0014, 0.0009), "chrome", BRASS_C if k % 2 else (0.45, 0.45, 0.45, 0.1))
                    p.box((0.021, -0.006, -0.0009), (0.029, -0.0014, 0.0009), "chrome", BRASS_C if k % 2 else (0.45, 0.45, 0.45, 0.1))
        with at(p, (0.36, -0.11, h)):
            greens(p)
        with at(p, (-0.375, -0.13, h), -18):  # the school, the autumn it was shut
            framed(p, "snaps", "schoolsteps", 0.135, 0.165, "walnut", (0.5, 0.43, 0.38, 0.1), 0.012, stand=True)
        with at(p, (0.03, -0.006, 1.54), roll=0.4):
            alphabet(p)
    # Its flex, along the wall to the socket
    outlet(p, "E", EAST, 3.66, 0.30)
    with on(p, "E", EAST, 3.66, 0.30):
        plugged(p, hue="#5a4632")
    yl = y + 0.20
    cable(p, [(EAST - 0.185, yl + 0.045, h + 0.008), (EAST - 0.11, yl + 0.14, h + 0.004), (EAST - 0.024, yl + 0.20, h + 0.003), (EAST - 0.012, yl + 0.215, h - 0.03), (EAST - 0.026, yl + 0.25, 0.40), (EAST - 0.030, yl + 0.32, 0.20), (EAST - 0.030, 3.62, 0.17), (EAST - 0.024, 3.66, 0.255)], 0.0026, srgb("#5a4632", "plastic"), 6, 3)


def hand_bell(p: Mesh) -> None:
    """The school's: brass, dented at its lip, a handle of black wood that two hands have polished for forty years."""
    prof = [(0.066, 0.0), (0.069, 0.003), (0.066, 0.008), (0.057, 0.022), (0.049, 0.045), (0.044, 0.068), (0.034, 0.084), (0.018, 0.092), (0.012, 0.094)]
    p.lathe(lean_(rounded(prof, 3), 0.0003), "chrome", 34, tint=BRASS_C)
    p.lathe([(0.066, 0.0), (0.060, 0.004), (0.050, 0.030), (0.0004, 0.034)][::-1], "chrome", 24, tint=dim(BRASS_C, 0.5))
    for z, r in ((0.014, 0.0625), (0.019, 0.0595)):
        q = np.linspace(0, 2 * math.pi, 35)
        p.tube(np.c_[r * np.cos(q), r * np.sin(q), np.full(35, z)], 0.0009, "chrome", 5, dim(BRASS_C, 0.7), caps=False)
    p.lathe(lean_(rounded([(0.014, 0.092), (0.016, 0.097), (0.009, 0.104), (0.010, 0.120), (0.0155, 0.150), (0.0165, 0.180), (0.0125, 0.205), (0.0150, 0.218), (0.0110, 0.232), (0.0004, 0.236)], 3), 0.0003), "walnut", 20, tint=(0.22, 0.18, 0.17, 0.3))


def greens(p: Mesh) -> None:
    """A stone jug with spruce and hips out of the garden."""
    p.lathe(lean_(rounded([(0.036, 0), (0.040, 0.006), (0.050, 0.040), (0.052, 0.080), (0.042, 0.115), (0.032, 0.132), (0.036, 0.150), (0.033, 0.151), (0.029, 0.132), (0.0004, 0.10)], 3), 0.0004), "glaze", 26, tint=srgb("#b9ab90", "glaze"))
    q = np.linspace(-0.4 * math.pi, 0.5 * math.pi, 10)
    p.tube(np.c_[0.046 + 0.030 * np.cos(q), 0 * q, 0.086 + 0.040 * np.sin(q)], [0.0075, 0.0068, *[0.0060] * 6, 0.0066, 0.0075], "glaze", 9, srgb("#b9ab90", "glaze"), caps=False)
    from trees import spray

    rng = np.random.default_rng(21)
    for k in range(11):
        t, up = k * 2.4, 0.55 + 0.5 * float(rng.random())
        way = np.array([math.cos(t) * (1 - up * 0.6), math.sin(t) * (1 - up * 0.6) - 0.15, up])
        spray(p, np.array([0.012 * math.cos(t), 0.012 * math.sin(t), 0.125]), way / np.linalg.norm(way), float(rng.uniform(0.15, 0.24)), (0.55, 0.85, 0.55, 0), np.array([-0.2, -1.4, 0.9]), "middle" if k % 2 else "small", both=True)
    red = srgb("#a82a1c", "car")
    for k in range(4):
        t = k * 1.7 + 0.4
        top = np.array([0.05 * math.cos(t), 0.05 * math.sin(t) - 0.02, 0.27 + 0.03 * (k % 2)])
        p.tube([(0.006 * math.cos(t), 0.006 * math.sin(t), 0.12), (0.03 * math.cos(t), 0.03 * math.sin(t), 0.21), tuple(top)], [0.0018, 0.0014, 0.0009], "walnut", 6, (0.6, 0.45, 0.4, 0))
        for j in range(3):
            c = top - (0.0, 0.0, 0.022 * j) + rng.normal(0, 0.008, 3)
            with aimed(p, c, (float(rng.normal(0, 0.6)), -0.6, 0.6)):
                p.lathe([(0.0004, -0.0085), (0.0050, -0.006), (0.0064, 0.0), (0.0048, 0.006), (0.0016, 0.0085), (0.0004, 0.0095)], "car", 10, tint=red)


# --- By the door
def alphabet(p: Mesh) -> None:
    """The slate that hung over the blackboard of the first grade: her own letters, the large and the small, as thirteen hundred children copied them."""
    w, h, b = 0.60, 0.50, 0.026
    slate, chalk = srgb("#2c3430", "trim"), srgb("#cfccc0", "paper")
    quad(p, -w / 2 + b, -h / 2 + b, w / 2 - b, h / 2 - b, "trim", slate, -0.010)
    for x0, z0, x1, z1 in ((-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
        p.bevel_box((x0, -0.020, z0), (x1, 0, z1), 0.003, "walnut", (0.6, 0.5, 0.42, 0.1))
    rng = np.random.default_rng(31)
    pairs = [c.upper() + c for c in "abcdefghijklmnopqrstuvwxyz"]
    rows = [pairs[i : i + 5] for i in range(0, 25, 5)]
    rows[-1].append(pairs[-1])
    for r, row in enumerate(rows):
        z = h / 2 - b - 0.070 - 0.084 * r
        for dz in (0.0, 0.0365):
            quad(p, -w / 2 + b + 0.012, z + dz - 0.0004, w / 2 - b - 0.012, z + dz + 0.0004, "trim", dim(slate, 1.7), -0.0104)
        for k, pair in enumerate(row):
            penned(p, pair, (k - (len(row) - 1) / 2) * (0.107 if len(row) == 5 else 0.090), z, 0.038 if len(row) == 5 else 0.034, chalk, -0.0108, 0.085, 0.02, rng, "paper", True)


def coats(p: Mesh) -> None:
    """Two hooks, two coats, two scarves in their sleeves; snow has long dripped off them onto the rug."""
    with on(p, "E", EAST, 0.50):
        p.bevel_box((-0.21, -0.020, 1.66), (0.21, 0.0, 1.745), 0.005, "walnut", (0.52, 0.45, 0.42, 0.1))
        for x in (-0.11, 0.11):
            p.tube([(x, -0.018, 1.715), (x, -0.045, 1.71), (x, -0.066, 1.722), (x, -0.074, 1.748)], [0.0055, 0.0045, 0.0042, 0.0046], "chrome", 10, BRASS)
            p.tube([(x, -0.018, 1.69), (x, -0.036, 1.676), (x, -0.046, 1.690)], [0.005, 0.0042, 0.0042], "chrome", 10, BRASS)
        for x, long, c, seed in ((-0.11, 1.02, "#4a4640", 3), (0.11, 0.96, "#38503f", 6)):
            with at(p, (x, -0.075, 1.745), 88 if x < 0 else 94):
                hanging(p, 0.42, long, srgb(c, "wool"), seed, "wool", arm=0.60)


def slippers(p: Mesh, tint: Tint, k: float) -> None:
    """Stepped out of backwards: they point at whoever comes down."""
    from things import slippers as pair

    with at(p, scale=k):
        pair(p, tint)


def runner(p: Mesh) -> None:
    """From the front door to the kitchen: the stairs' own weave, a little wider."""
    x0, x1, y0, y1, h = -0.20, 0.70, 0.62, 3.86, 0.007
    wine, band, gold = srgb("#5a2a2a", "carpet"), srgb("#3a2428", "carpet"), srgb("#8c7650", "carpet")
    xs = (x0, x0 + 0.075, x0 + 0.095, x0 + 0.30, x1 - 0.30, x1 - 0.095, x1 - 0.075, x1)
    ys = np.r_[y0, y0 + 0.075, y0 + 0.095, np.linspace(y0 + 0.3, y1 - 0.3, 9), y1 - 0.095, y1 - 0.075, y1]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            rim = i in (0, 6) or j in (0, len(ys) - 2)
            line = i in (1, 5) or j in (1, len(ys) - 3)
            c = band if rim else gold if line and 0 < i < 6 and 0 < j < len(ys) - 2 else wine
            q = [(xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
            worn = [0.30 * math.exp(-(((x - 0.3) / 0.22) ** 2)) * (0.0 if rim else 1.0) for x, _ in q]
            p.add(np.array([(x, y, h) for x, y in q]), [range(4)], "carpet", np.array([(*(c[k] * (1 + (0.55, 0.62, 0.6)[k] * w) for k in range(3)), 0.3 * w) for w in worn]))
    p.box((x0, y0, 0.0005), (x1, y1, h), "carpet", band, skip="bt")
    # The mat inside the door, and what boots have left on it
    p.bevel_box((-0.36, 0.22, 0.0), (0.42, 0.60, 0.012), 0.004, "wool", srgb("#4a4236", "wool"))
    level(p, -0.30, 0.255, 0.36, 0.565, 0.0125, "wool", srgb("#5a5140", "wool"))


__all__ = ["HEAD", "SIDE", "hall", "raised_flat", "yearly"]
