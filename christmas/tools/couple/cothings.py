"""Things more than one room of the young couple's house has: moving boxes written on by two hands, blue tape, folding chairs from the church hall, cups, wedding presents, paint. On z 0, front toward -y, unless said otherwise."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from bnight import Pen, lying_flat, upright
from forms import bend, loops, oblong, raise_, soft
from kit import PLAIN, Asset, Mesh, Tint, srgb
from lying import crushed, scrap, stamp, torn
from shape import Fine
from small import WEAVE, flex, ink, plugged
from things import at, dim, disc, grained, level, quad, rounded
from walls import on

BLACKPEN, BLUEPEN, HARD = srgb("#1b1a1c", "paper"), srgb("#2c4a8c", "paper"), srgb("#5f5e62", "paper")
"""His marker, her ball-point, the old man's pencil."""
CARD: Tint = srgb("#b0885c", "paper")
BLUETAPE = srgb("#5b86a6", "paper")
PAINT = srgb("#e6c468", "enamel")
"""The yellow, wet or new."""
PAGE: Tint = (0.98, 0.95, 0.86, 0)
NICKEL = srgb("#a9a498", "chrome")
IRON = srgb("#5c5a57", "metal")


def woven(p: Mesh, first: int) -> None:
    grained(p, first)
    for i in range(first, len(p.faces)):
        if k := WEAVE.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k


# --- Writing
def his(p: Mesh, text: str, x: float, z: float, tall: float, y: float = -0.001, seed: int = 0) -> None:
    """Thick black capitals, in a hurry, from x on the line z."""
    pen = Pen(upright(y))
    pen.word(text, x, z, tall, tall * 0.15, 0.04, seed)
    layered(p, pen, BLACKPEN)


def hers(p: Mesh, text: str, x: float, z: float, tall: float, y: float = -0.001, seed: int = 0, under: bool = False) -> None:
    """Small and leaning, blue."""
    pen = Pen(upright(y))
    e = pen.word(text, x, z, tall, max(0.0011, tall * 0.075), 0.26, seed)
    if under:
        pen.line([(x, z - tall * 0.3), (e - tall * 0.3, z - tall * 0.22)], max(0.0011, tall * 0.07))
    layered(p, pen, BLUEPEN)


def layered(p: Mesh, pen: Pen, tint: Tint, mat: str = "paper", way: Sequence[float] = (0, -1, 0)) -> None:
    """Each stroke a hair over the one before: two faces in one place are black."""
    for i, v in enumerate(pen.v):
        pen.v[i] = v + np.asarray(way, float) * 0.00003 * (i % 11)
    pen.into(p, tint, mat)


def wide_of(text: str, tall: float) -> float:
    return sum(5.6 * (0.75 if ch in "I' .!1" else 1) for ch in text) * tall / 6


# --- Boxes
def moving_box(p: Mesh, w: float, d: float, h: float, he: str = "", she: Sequence[str] = (), seed: int = 0, tint: Tint = CARD, side: str = "f") -> None:
    """Shut and taped: edges a little crushed, the flaps' joint under the tape, a hole for a hand at both ends. he: his word; she: what she wrote under it. side: f in front, l or r at an end."""
    own = np.random.default_rng(seed + 11)
    t = dim(tint, float(own.uniform(0.92, 1.1)))
    n = 6
    sag = lambda u: 0.006 * np.sin(u * math.pi) * own.uniform(0.4, 1.0)
    for x, y, yaw, wide in ((0, -d / 2, 0, w), (w / 2, 0, 90, d), (0, d / 2, 180, w), (-w / 2, 0, -90, d)):
        with at(p, (x, y, 0), yaw):  # its sides belly out a little, as a full box does
            k = float(sag(0.5))
            p.grid(lambda u, v, wide=wide, k=k: np.c_[(u - 0.5) * wide, -k * np.sin(u * math.pi) * np.sin(v * math.pi), v * h], n, 4, "paper", t)
    dip = 0.006
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, 7), [-0.5, -0.25, -0.004 / d, 0.004 / d, 0.25, 0.5])
    z = h - dip * np.cos(u * math.pi) * np.interp(np.abs(v), (0, 0.5), (1, 0)) + 0.0004
    ink_ = np.where(np.abs(v) < 0.01, 0.35, 1.0).ravel()
    p.add(np.c_[(u * w).ravel(), (v * d).ravel(), z.ravel()], [(j * 7 + i, j * 7 + i + 1, (j + 1) * 7 + i + 1, (j + 1) * 7 + i) for j in range(5) for i in range(6)], "paper", np.c_[np.outer(ink_, t[:3]), np.zeros(42)], smooth=True)
    tape_ = srgb("#c4a06c", "plastic")
    q = np.linspace(-0.5, 0.5, 7)
    line = [(-w / 2 - 0.0012, h - 0.075), *((a * w * 1.004, h - dip * math.cos(a * math.pi) + 0.0018) for a in q), (w / 2 + 0.0012, h - 0.075)]
    m = len(line)
    p.add(np.array([(x, y, z) for y in (-0.024, 0.024) for x, z in line]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "plastic", tape_)
    for s in (-1, 1):
        with at(p, (s * w / 2, 0, h * 0.72), 90 * s):
            r = oblong(-0.042, -0.014, 0.042, 0.014, 0.0138, 2)
            bulge = 0.0075
            p.poly([(a, -bulge, b) for a, b in r], "rubber", (0.42, 0.34, 0.26, 0))
            p.tube([(a, -bulge + 0.0004, b) for a, b in [*r, r[0]]], 0.0016, "paper", 3, dim(t, 1.15), caps=False)
    if not he:
        return
    with at(p) if side == "f" else at(p, (w / 2 if side == "r" else -w / 2, 0, 0), 90 if side == "r" else -90):
        room = (w if side == "f" else d) * 0.82
        tall = min(h * 0.17, room / max(1e-6, wide_of(he, 1.0)))
        y = -(d / 2 if side == "f" else 0) - 0.0072
        with at(p, (0, y, h * (0.60 if side == "f" else 0.40)), roll=float(own.uniform(-3, 3))):
            his(p, he, -room / 2, 0, tall, 0, seed)
            small = min(h * 0.062, 0.026)
            for i, text in enumerate(she):
                hers(p, text, -room / 2 + 0.01, -small * (1.9 + 1.55 * i), small, 0, seed + i)


def strip(p: Mesh, a: Sequence[float], b: Sequence[float], z: float = 0.0012, wide: float = 0.024, tint: Tint = BLUETAPE, seed: int = 0) -> None:
    """Masking tape on a floor, from a to b (x, y), its ends torn off."""
    own = np.random.default_rng(seed)
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    d = (b_ - a_) / np.linalg.norm(b_ - a_)
    n = np.array([-d[1], d[0]]) * wide / 2
    e = [d * own.uniform(-0.005, 0.005) for _ in range(6)]
    q = [a_ - n + e[0], b_ - n + e[1], b_ - n * 0.3 + e[2], b_ + n + e[3], a_ + n + e[4], a_ + n * 0.2 + e[5]]
    p.poly([(*v, z) for v in q], "paper", tint)


def film(p: Mesh, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int) -> None:
    """Clear plastic: a sheet the page draws as it draws glass, for what it throws back alone."""
    if p.through is not None:
        p.through.frames.append(p.frames[-1])
        p.through.grid(fn, nu, nv, "glass_dark")
        p.through.frames.pop()


def roll_of_tape(p: Mesh, r: float = 0.052, wide: float = 0.024, tint: Tint = BLUETAPE) -> None:
    """Lying on its side."""
    p.lathe([(0.038, 0.0005), (r, 0.0005), (r, wide), (0.038, wide)], "paper", 32, tint=tint)
    p.lathe([(0.038, wide), (0.0355, wide), (0.0355, 0.0005), (0.038, 0.0005)], "paper", 32, tint=CARD)


def crumpled(p: Mesh, wide: float, seed: int, tint: Tint = PAGE, sink: float = 0.0) -> None:
    """A sheet that was round a plate: torn off a newspaper, pressed into a ball and opened again."""
    rng, m = np.random.default_rng(seed), Mesh()
    scrap(m, crushed(torn(rng, wide, wide * 0.8, 0.006, 2), 7, rng, (30, 95), wild=0.4), "paper", tint, dim(tint, 0.92), sink=sink)
    v = np.vstack(m.verts)
    with at(p, (0, 0, 0.0008 - float(v[:, 2].min()))):
        stamp(p, m)


# --- Hardware
def screw(p: Mesh, x: float, y: float, z: float, yaw: float, long: float, r: float = 0.0021, tint: Tint = PLAIN, tip: float = 6) -> None:
    """Lying: a head with its slot, a thread that is a coil in the light, a point."""
    with at(p, (x, y, z + r * 1.7), yaw, 0, 90 + tip):
        p.lathe([(0.0004, -0.0005), (r * 1.7, 0.0), (r * 2.0, 0.0012), (r, 0.0034), (r * 0.8, 0.006)], "chrome", 8, tint=tint)
        k = 4
        prof = [(r * (1.0 if i % 2 else 0.7), 0.006 + (long - 0.010) * i / (2 * k)) for i in range(2 * k + 1)]
        p.lathe([*prof, (0.0003, long)], "chrome", 5, tint=dim(tint, 0.9))


def screwdriver(p: Mesh, dye: str, long: float = 0.12) -> None:
    """Lying along x, its blade to the right: a fluted handle one sees a little into."""
    t = np.arange(16) / 16 * 2 * math.pi
    ring = lambda x, r, f: np.c_[np.full(16, x), r * (1 + f * np.cos(8 * t)) * np.cos(t), 0.0152 + r * (1 + f * np.cos(8 * t)) * np.sin(t)]
    loops(p, [ring(x, r, f) for x, r, f in ((-0.105, 0.007, 0), (-0.102, 0.012, 0.0), (-0.09, 0.0142, 0.05), (-0.04, 0.0142, 0.05), (-0.022, 0.0115, 0.02), (-0.012, 0.0105, 0), (-0.004, 0.013, 0), (0.0, 0.0125, 0))], "glaze", srgb(dye, "glaze"), cap=True, first=True)
    p.tube([(0.0, 0, 0.0152), (long - 0.012, 0, 0.0085)], 0.0032, "chrome", 10)
    p.poly([(long - 0.012, -0.0036, 0.0085), (long, -0.0042, 0.0072), (long, 0.0042, 0.0072), (long - 0.012, 0.0036, 0.0085)], "chrome")
    p.poly([(long - 0.012, 0.0036, 0.0115), (long, 0.0042, 0.008), (long, -0.0042, 0.008), (long - 0.012, -0.0036, 0.0115)][::-1], "chrome")


def lead(p: Mesh, side: str, x: float, y: float, way: Sequence[Sequence[float]], z: float = 0.3, lower: bool = True, hue: str = "#d2cab6", r: float = 0.0026, fine: int = 4) -> None:
    """A flex from its plug in the socket at x, y of the wall `side` through points of the plan to whatever it feeds."""
    with on(p, side, x, y, z):
        start = plugged(p, lower, hue)
    flex(p, [start, *way], hue, r, 5, min(fine, 3))


# --- What they own
def folding_chair(p: Mesh, tint: Tint) -> None:
    """Pressed steel and tube, from the church hall, enamel worn where it folds. Front toward -y, seat at 0.445."""
    for s in (-1, 1):
        x = s * 0.205
        p.tube(bend([(x, -0.235, 0.012), (x, -0.10, 0.28), (x, 0.02, 0.50), (x, 0.13, 0.72), (x * 0.985, 0.158, 0.80)], 3), 0.0108, "metal", 10, tint)
        p.tube(bend([(x * 0.9, 0.235, 0.012), (x * 0.9, 0.05, 0.24), (x * 0.9, -0.09, 0.415)], 3), 0.0108, "metal", 10, tint)
        for q, y in ((x, -0.235), (x * 0.9, 0.235)):
            p.lathe([(0.0148, 0), (0.0155, 0.004), (0.0135, 0.03), (0.0112, 0.033)], "rubber", 14, (q, y, 0))
        with at(p, (x + s * 0.0105, 0.012, 0.485), roll=90 * s):  # what it turns on
            p.lathe([(0.0085, 0), (0.008, 0.0035), (0.0005, 0.005)], "metal", 12, tint=IRON)
    p.tube([(-0.2, -0.17, 0.142), (0.2, -0.17, 0.142)], 0.0085, "metal", 10, tint, caps=False)
    p.tube([(-0.185, 0.16, 0.107), (0.185, 0.16, 0.107)], 0.0085, "metal", 10, tint, caps=False)
    # The seat: one sheet, dished, its rim rolled under
    rim = lambda g, z, r=0.05: raise_(oblong(-0.192 + g, -0.205 + g, 0.192 - g, 0.185 - g, max(r - g, 0.01), 5), z)
    loops(p, [rim(0.006, 0.424), rim(0.0, 0.430), rim(0.0, 0.440), rim(0.006, 0.4455), rim(0.028, 0.4445), rim(0.05, 0.4365), rim(0.10, 0.434), rim(0.15, 0.433)], "enamel", tint, cap=True)
    p.poly(rim(0.006, 0.424)[::-1], "enamel", dim(tint, 0.6))
    # The back: a panel bowed to the shoulders
    n, m = 14, 6
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(0, 1, m + 1))
    face = np.stack([u * 0.197, 0.128 + 0.030 * v + 0.026 * (1 - u**2), 0.615 + 0.185 * v + 0.012 * (1 - u**2) * (v - 0.5) * 2], -1)
    roll_ = np.interp(v, (0, 0.12, 0.88, 1), (0.006, 0, 0, 0.006))
    for off, turn in ((-0.0035, 1), (0.0035, -1)):
        q = face + np.stack([0 * u, off + roll_ * (1 if off < 0 else -0.6), 0 * u], -1)
        f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)[::turn] for j in range(m) for i in range(n)]
        p.add(q.reshape(-1, 3), f, "enamel", tint, smooth=True)
    for j in (0, m):  # its edges are rolled round a wire
        p.tube(face[j] + (0, 0.001, 0.004 if j == 0 else -0.004), 0.0068, "enamel", 10, tint)


def mug(p: Mesh, tint: Tint, r: float = 0.041, h: float = 0.092, full: float = 0.0, drink: str = "#4a2a18", inside: Tint | None = None) -> None:
    """Thrown thick, a handle for three fingers (toward +x). full: how high there is something in it."""
    p.lathe([(r * 0.72, 0.0), (r * 0.78, 0.002), (r * 0.94, 0.008), (r, 0.02), (r, h * 0.7), (r * 0.99, h - 0.004), (r * 0.965, h - 0.0005), (r * 0.93, h - 0.001), (r * 0.905, h - 0.006)], "glaze", 28, tint=tint)
    lining = inside or tint
    p.lathe([(r * 0.905, h - 0.006), (r * 0.90, h * 0.5), (r * 0.86, 0.012), (0.0005, 0.008)], "glaze", 28, tint=lining)
    if full:
        t = srgb(drink, "glaze")
        p.lathe([(r * 0.899, full + 0.0012), (r * 0.87, full), (0.0005, full)], "glaze", 28, tint=t)
    way = bend([(r * 0.93, 0, h * 0.80), (r * 1.35, 0, h * 0.85), (r * 1.72, 0, h * 0.62), (r * 1.55, 0, h * 0.33), (r * 0.94, 0, h * 0.20)], 4)
    p.tube(way, np.interp(np.linspace(0, 1, len(way)), (0, 0.15, 0.85, 1), (0.0068, 0.0052, 0.0052, 0.0066)), "glaze", 10, tint)


def glass_of(p: Mesh, r: float, h: float, full: float, drink: Tint, film: float = 0.0) -> None:
    """A tumbler, something in it; film: how high it stood before somebody drank."""
    p.clear([(0.0005, 0.0), (r * 0.80, 0.0006), (r * 0.84, 0.004), (r, h), (r * 0.955, h), (r * 0.80, 0.011), (0.0005, 0.010)], 24)
    edge = srgb("#a9bcc4", "glaze")
    p.lathe([(r * 0.985, h - 0.0012), (r * 1.004, h - 0.0002), (r * 0.99, h + 0.001), (r * 0.955, h - 0.0008)], "glaze", 24, tint=edge)
    k = lambda z: r * (0.80 + 0.155 * (z - 0.011) / (h - 0.011)) - 0.0008
    if full:
        p.lathe([(k(0.0115), 0.0115), (k(full), full), (k(full) - 0.0015, full - 0.0009), (0.0005, full - 0.0011)], "glaze", 24, tint=drink)
    if film:
        n = 24
        t = np.arange(n + 1) / n * 2 * math.pi
        z = full + (film - full) * (0.6 + 0.4 * np.sin(t * 2 + 1) * np.sin(t * 3.0))
        v = np.vstack([np.c_[k(full) * np.cos(t), k(full) * np.sin(t), np.full(n + 1, full)], np.c_[k(z) * np.cos(t), k(z) * np.sin(t), z]])
        p.add(v, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "glaze", dim(drink, 0.8), smooth=True)


FLOWERS = ("#d8c690", "#c89a92", "#a9b7a0")


def wedding_paper(p: Mesh, w: float, d: float, h: float, seed: int = 0, ribbon: bool = True, base: str = "#d9d4c6") -> None:
    """A present nobody has opened, in white paper with silver bells of the shop's own; folded in at its ends, a ribbon flattened by what has stood on it since June."""
    white = srgb(base, "paper")
    soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.006, "paper", white, "b")
    own = np.random.default_rng(seed)
    silver = srgb("#a5a49e", "chrome")
    marks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ex, ey, ez = np.eye(3)
    for o, a, b, la, lb in ((np.array([-w / 2, -d / 2 - 0.0008, 0]), ex, ez, w, h), (np.array([-w / 2, -d / 2, h + 0.0008]), ex, ey, w, d), (np.array([w / 2 + 0.0008, -d / 2, 0]), ey, ez, d, h), (np.array([-w / 2 - 0.0008, d / 2, 0]), -ey, ez, d, h)):
        nx, ny = max(1, round(la / 0.085)), max(1, round(lb / 0.075))
        for i in range(nx):
            for j in range(ny):
                u, v = (i + 0.5 + 0.25 * (-1) ** j) / nx * la, (j + 0.5) / ny * lb
                if 0.02 < u < la - 0.02 and 0.02 < v < lb - 0.02:
                    marks.append((o + a * u + b * v, a, b))
    bell = [(-0.011, -0.007), (0.011, -0.007), (0.0075, -0.002), (0.0062, 0.006), (0.0025, 0.010), (-0.0025, 0.010), (-0.0062, 0.006), (-0.0075, -0.002)]
    for c, a, b in marks:
        r = own.uniform(-0.3, 0.3)
        ca, sa = math.cos(r), math.sin(r)
        p.poly([tuple(c + a * (x * ca - y * sa) + b * (x * sa + y * ca)) for x, y in bell], "chrome", silver)
    if ribbon:
        t = srgb("#e4e0d4", "cloth_plain")
        for along_ in (0, 1):
            m = w / 2 if along_ else d / 2
            q = 0.012
            line = [(-m - 0.0016, 0.001), (-m - 0.0016, h), (-m + 0.006, h + 0.0018 + 0.0004 * along_), (m - 0.006, h + 0.0018 + 0.0004 * along_), (m + 0.0016, h), (m + 0.0016, 0.001)]
            v = [(u, s * q, z) if along_ else (-s * q, u, z) for s in (-1, 1) for u, z in line]
            p.add(np.array(v), [(i, i + 1, 7 + i, 6 + i) for i in range(5)], "cloth_plain", t)
        for k in range(4):  # the bow, pressed flat
            g = k * math.pi / 2 + 0.5
            c, s = math.cos(g), math.sin(g)
            loop = np.array([(0, 0), (0.028, 0.012), (0.055, 0.011), (0.062, 0.0), (0.055, -0.011), (0.028, -0.012)])
            p.add(np.array([(x * c - y * s, x * s + y * c, h + 0.0045 + 0.0016 * k + 0.0008 * (i % 3)) for i, (x, y) in enumerate(loop)]), [range(6)], "cloth_plain", dim(t, 0.92 + 0.05 * (k % 2)))


def paint_tin(p: Mesh, r: float = 0.083, h: float = 0.19, full: float = 0.55) -> None:
    """A gallon less what is on the wall: runs down its side, a skin of light on what is left, its wire handle down."""
    tin_ = srgb("#9c9a95", "metal")
    p.lathe([(r * 0.97, 0.0), (r, 0.003), (r, 0.008), (r * 0.985, 0.012), (r * 0.985, h - 0.012), (r * 1.01, h - 0.006), (r * 1.01, h), (r * 0.97, h + 0.001), (r * 0.955, h - 0.006), (r * 0.90, h - 0.008), (r * 0.895, h - 0.02)], "metal", 36, tint=tin_)
    p.lathe([(r * 0.97, h - 0.02), (r * 0.97, h * full)], "enamel", 36, tint=dim(PAINT, 0.9))
    p.lathe([(r * 0.965, h * full), (0.0005, h * full)], "enamel", 36, tint=PAINT)
    p.lathe([(r * 0.988, 0.035), (r * 0.988, h - 0.035)], "paper", 36, tint=srgb("#cfc8b4", "paper"))
    own = np.random.default_rng(3)
    for a, low, wide in ((-1.9, 0.02, 0.016), (-1.65, 0.07, 0.009), (-2.25, 0.105, 0.007), (-1.2, 0.12, 0.006)):  # where he poured
        zs = np.linspace(h + 0.001, low, 9)
        w = wide * np.interp(np.linspace(0, 1, 9), (0, 0.2, 0.8, 0.95, 1), (2.6, 1.0, 0.8, 1.05, 0.5)) * (1 + 0.1 * own.normal(0, 1, 9))
        out = r * 1.012 + 0.0015
        v = [(out * math.cos(a + s * k / r / 2), out * math.sin(a + s * k / r / 2), z) for s in (-1, 1) for z, k in zip(zs, w, strict=True)]
        p.add(np.array(v), [(i + 1, 10 + i, 9 + i, i) for i in range(8)], "enamel", PAINT, smooth=True)
    t = np.linspace(0, math.pi, 19)
    p.tube(np.c_[r * 1.02 * np.cos(t), -r * 1.06 * np.sin(t) - 0.002, h - 0.028 - 0.085 * np.sin(t)], 0.0015, "metal", 7, IRON, caps=False)


def newsprint(p: Mesh, w: float, d: float, seed: int = 0, z: float = 0.0008) -> None:
    """One double page opened on the floor, columns, a photograph, an advertisement; its fold stands up a little."""
    own = np.random.default_rng(seed)
    grey = srgb("#c9c3b2", "paper")
    nx, ny = 10, 5
    lift = lambda x, y: z + 0.006 * np.exp(-((x / 0.05) ** 2)) + 0.0025 * np.clip((np.abs(x) - w * 0.42) / (w * 0.08), 0, 1) * (1 + np.sin(y * 9 + seed))
    gx, gy = np.meshgrid(np.linspace(-w / 2, w / 2, nx * 2 + 1), np.linspace(-d / 2, d / 2, ny + 1))
    n = nx * 2 + 1
    p.add(np.c_[gx.ravel(), gy.ravel(), lift(gx, gy).ravel()], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(ny) for i in range(n - 1)], "paper", grey, smooth=True)
    pen = Pen(lambda x, y: np.c_[x, y, lift(x, y) + 0.0006])
    for s in (-1, 1):
        x0, x1 = sorted((s * w * 0.035, s * w * 0.475))
        pen.line([(x0, d * 0.43), ((x0 + x1) / 2, d * 0.43), (x1, d * 0.43)], 0.018)
        cols = 4
        cw = (x1 - x0) / cols
        for c in range(cols):
            y = d * 0.37
            while y > -d * 0.46:
                if own.random() < 0.05 and y > -d * 0.2:
                    y -= 0.02
                pen.line([(x0 + c * cw + 0.004, y), (x0 + (c + 1) * cw - 0.004 - cw * 0.5 * (own.random() < 0.12), y)], 0.0026)
                y -= 0.0085
    pen.into(p, srgb("#8c8980", "paper"))
    for x, y, a, b, c in ((-w * 0.26, d * 0.16, 0.11, 0.08, "#5a5854"), (w * 0.33, -d * 0.24, 0.10, 0.12, "#77746c")):
        q = np.array([(x - a / 2, y - b / 2), (x + a / 2, y - b / 2), (x + a / 2, y + b / 2), (x - a / 2, y + b / 2)])
        p.poly([(u, v, float(lift(np.array(u), np.array(v))) + 0.001) for u, v in q], "paper", srgb(c, "paper"))


def socket_lamp(a: Asset, x: float, y: float, z: float, much: float, room: str, up: bool = False) -> None:
    """A bulb of a hundred watts with nothing round it, hanging from (or standing on) its porcelain."""
    p = a.near
    with at(p, (x, y, z), pitch=0 if up else 180):
        p.lathe([(0.026, 0.0), (0.0255, 0.018), (0.0215, 0.024), (0.0205, 0.036), (0.0165, 0.038)], "glaze", 24, tint=srgb("#e2ded2", "glaze"))
        p.lathe([(0.0145, 0.034), (0.0145, 0.044)], "chrome", 18, tint=srgb("#a98d4e", "chrome"))
        prof = rounded([(0.0145, 0.044), (0.018, 0.058), (0.0262, 0.080), (0.0302, 0.100), (0.0272, 0.120), (0.0150, 0.1325), (0.0004, 0.1355)], 2)
        hot = np.repeat(np.clip([0.35 + 0.65 * math.exp(-(((q[1] - 0.10) / 0.028) ** 2)) for q in prof], 0, 1), 25)
        p.lathe(prof, "lit", 24, tint=np.array([(1.0, 0.70 + 0.12 * k, 0.36 + 0.22 * k, 0.35 + 0.6 * k) for k in hot]))  # type: ignore[arg-type]
    a.lamp("ceiling", (x, y, z + (0.10 if up else -0.10)), much, size=0.032, room=room)


__all__ = ["BLACKPEN", "BLUEPEN", "BLUETAPE", "CARD", "HARD", "IRON", "NICKEL", "PAGE", "PAINT", "Fine", "Pen", "crumpled", "disc", "film", "folding_chair", "glass_of", "hers", "his", "ink", "layered", "lead", "level", "lying_flat", "moving_box",
           "mug", "newsprint", "paint_tin", "quad", "roll_of_tape", "screw", "screwdriver", "socket_lamp", "strip", "upright", "wedding_paper", "wide_of", "woven"]
