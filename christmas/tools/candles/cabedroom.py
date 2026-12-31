"""The bedroom of the two teachers. Two beds pushed together under one quilt, which was two as well; everything in twos but the lamp that burns, the clock and the photograph: two children in one school bench, 1931.
The thing half done: her covers are thrown back. She lay down, went through them once more on a slip of paper, came to twelve, and got up again. His slippers are there, hers are not."""

from __future__ import annotations

import itertools
import math

import numpy as np
from cabooks import CLOTH
from caplan import FLOOR, UP, X0, Y0
from casmall import CREAM_, INK, LACE, PAGE, cloth_panel, electric_candle
from caspare import drop, eyes, seat
from cawalls import BRASS, BRASS_C
from forms import bend, loops, oblong
from gbedroom import creases, cushion, ground, lying
from gcloth import body, bulk, layer, mattress, outward, spot
from girl import garment, in_sight, sleeve
from kit import Asset, Mesh, Tint, srgb
from living import woven
from prints import framed
from small import aimed, cable, loft, pencil, plugged
from things import at, dim, glow, lean, level, quad, rounded, slippers
from walls import on, outlet

ROOM = "bedroom"
EAST, NORTH = -1.75, 4.00
BED = (-3.80, 3.965)
"""The middle of both heads, against the back wall; her side is that of the door (+x), his that of the chimney."""
HALF, LONG, TOP = 0.93, 1.92, 0.53
"""Half of the two together; how long, how high one lies."""
MAPLE: Tint = (0.56, 0.52, 0.52, 0.10)
NUT: Tint = (0.60, 0.50, 0.45, 0.12)
LINEN: Tint = (0.95, 0.93, 0.87, 0.0)
CORD = "#5a4632"


def bedroom(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    windows(a)
    inside = len(p.faces)
    beds(a)
    her_side(a)
    his_side(a)
    wardrobe(a)
    chest(a)
    chair(a)
    mats(p)
    with on(p, "E", EAST, 2.46, 1.50):  # the only one: a square print, a little brown
        framed(p, "snaps", "bench31", 0.31, 0.31, "walnut", (0.52, 0.44, 0.40, 0.12), 0.018, 0.035)
    woven(p, first)
    candles = [{"at": (x, 0.16, FLOOR + UP + 0.95)} for x in (-5.05, -2.55)]
    in_sight(p, inside, eyes(-5.85, 0.35, -1.95, 1.90), eyes(-5.55, 1.90, -4.85, 3.80), eyes(-2.70, 1.90, -1.90, 3.80), eyes(-1.55, 0.95, 0.60, 1.75), lamps=[*(q for q in a.lamps if q["room"] == ROOM), *candles])



def windows(a: Asset) -> None:
    p = a.near
    for k, x in enumerate((-5.05, -2.55)):
        lace(p, x, 31 + k)
        s = 1 if k == 0 else -1  # the socket is on the side of the chest
        sx = x + s * 0.60
        outlet(p, "S", sx, Y0, 0.36)
        with on(p, "S", sx, Y0, 0.36):
            plugged(p, hue="#d8cfb8")
        way = [(x + s * 0.18, Y0 - 0.02, 0.778), (x + s * 0.39, Y0 + 0.045, 0.782), (x + s * 0.47, Y0 + 0.072, 0.745), (x + s * 0.51, Y0 + 0.034, 0.52), (sx - s * 0.012, Y0 + 0.024, 0.312), (sx, Y0 + 0.0225, 0.322)]
        electric_candle(a, x, Y0 - 0.023, 0.773, way, 175 + k)


def lace(p: Mesh, x: float, seed: int) -> None:
    """As on all the windows to the street: thin white cotton, tied back at the sides, on a rod of walnut."""
    half, wide, z0, z1, tied = 0.43, 0.53, 0.75, 2.285, 1.28
    wood: Tint = (0.5, 0.42, 0.4, 0.1)
    with on(p, "S", x, Y0), at(p, (0, -0.075, 0)):
        for s in (-1, 1):
            a, b = sorted((s * wide, -s * 0.02))
            cloth_panel(p, a, b, z0, z1 - 0.030, "curtain", LACE, tied=tied, tie_to=s * (half + 0.070), seed=seed * 2 + (s > 0), full=1.40, mm=6.5, cell=0.088, fold=0.10)
            q = np.linspace(0, 2 * math.pi, 11)
            p.tube(np.c_[s * (half + 0.070) + 0.056 * np.cos(q), -0.026 + 0.036 * np.sin(q), tied - 0.006 - 0.010 * s * np.cos(q)], 0.0055, "cloth_plain", 5, dim(LACE, 0.8), caps=False)
            with aimed(p, (s * (wide + 0.03), 0, z1), (s, 0, 0)):
                p.lathe([(0.0105, 0), (0.0150, 0.004), (0.0105, 0.009), (0.0172, 0.019), (0.0150, 0.029), (0.0004, 0.037)], "walnut", 10, tint=wood)
            p.tube([(s * wide, 0.073, z1 - 0.012), (s * wide, 0.002, z1 - 0.010)], 0.0055, "metal", 6, BRASS, caps=False)
        p.tube([(-wide - 0.03, 0, z1), (wide + 0.03, 0, z1)], 0.0105, "walnut", 10, wood, caps=False)


# --- The beds
def turned_down(s: np.ndarray | float) -> np.ndarray:
    """How far up the quilt lies, across both: on his side to the pillow, on hers thrown back on a slant."""
    return -0.475 - 0.81 * np.clip(np.asarray(s, float) - 0.02, 0, 1.17)


def beds(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    with at(p, (*BED, 0)):
        for s in (-1, 1):
            with at(p, (s * (HALF / 2 + 0.004), 0, 0)):
                frame(p)
        covers(p)
    drop(p, first, lambda c: c[1] > NORTH - 0.004 or (c[2] < 0.40 and abs(c[0] - BED[0]) < 0.10))
    a.solid_box(BED[0] - HALF - 0.03, BED[1] - LONG - 0.07, BED[0] + HALF + 0.03, NORTH, 0.62)


def frame(p: Mesh) -> None:
    """One of a pair: maple, four turned posts, a board with a low arch at the head, a plain one at the foot."""
    x = HALF / 2 - 0.022
    for y, tall, low, n in ((-0.018, 0.90, 0.50, 9), (-LONG - 0.055, 0.62, 0.34, 5)):
        for s in (-1, 1):
            p.lathe([(0.015, 0.0), (0.0215, 0.25), (0.0225, 0.42 * tall / 0.9), (0.017, tall - 0.135), (0.0225, tall - 0.115), (0.0215, tall - 0.050), (0.013, tall - 0.036), (0.0215, tall - 0.018), (0.016, tall), (0.0004, tall + 0.005)], "oak", 9, (s * x, y, 0), MAPLE)
        u = np.linspace(-1, 1, n)
        top = tall - 0.155 + (0.085 if n > 5 else 0.0) * np.cos(u * math.pi / 2) ** 1.4
        rows = [np.c_[u * (x - 0.012), np.full(n, y + d), z] for d, z in ((-0.009, np.full(n, low)), (-0.011, top - 0.006), (-0.005, top), (0.005, top), (0.011, top - 0.006), (0.009, np.full(n, low)))]
        p.add(np.vstack(rows), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(5) for i in range(n - 1)], "oak", dim(MAPLE, 0.97), smooth=True)
        p.bevel_box((-x + 0.01, y - 0.012, 0.25), (x - 0.01, y + 0.012, 0.31), 0.005, "oak", dim(MAPLE, 0.92))
    for s in (-1, 1):
        p.box((s * x - 0.010, -LONG - 0.05, 0.25), (s * x + 0.010, -0.02, 0.345), "oak", MAPLE, skip="fk")


def covers(p: Mesh) -> None:
    soft, hard, seed = [], Mesh(), 8
    for s in (-1, 1):
        m = mattress(HALF - 0.02, LONG, 0.30, TOP)
        v = m.verts[0]
        v[:, 2] -= (v[:, 2] > 0.46) * 0.012 * np.exp(-((v[:, 0] / 0.26) ** 4) - (((v[:, 1] + 0.24) / 0.18) ** 4))
        v[:, 0] += s * (HALF / 2 + 0.004)
        soft.append(m)
        hard.box((s * HALF - 0.012, -LONG - 0.05, 0.2), (s * HALF + 0.012, -0.03, 0.345), "oak")
    hard.box((-HALF - 0.03, -LONG - 0.09, 0.2), (HALF + 0.03, -LONG - 0.035, 0.48), "oak")
    w0 = HALF + 0.12
    under, rest = lying(lambda u, w: np.c_[-w0 + 2 * w0 * u, -1.56 + 1.51 * w, TOP + 0.022 + 0.01 * np.sin(u * 14 + w * 6)], 28, 20, bulk(*soft, hard), slack=1.02, seconds=1.3, stiff=0.25, rub=0.75, thick=0.004, seed=seed)
    a_, b_ = under[..., 0], under[..., 1]
    slept = np.exp(-(((a_ - 0.46) / 0.22) ** 4) - (((b_ + 0.85) / 0.45) ** 4))  # where she lay for a quarter of an hour
    under = under + (0, 0, 1) * (creases(under, 0.0030, seed) * (1 + 2.2 * slept * (a_ > 0)) - 0.020 * slept - 0.006 * np.exp(-((a_ / 0.03) ** 2)))[..., None]
    layer(p, under, rest, "cloth_plain", LINEN, 0.0, lambda i, j: under[j + 1, i, 1] > turned_down(under[j, i, 0]) - 0.08, rims="rlt", mm=2.0)
    high = ground(under)
    cushion(p, high, -0.465, -0.262, -1.5, 0.66, 0.42, 0.090, LINEN, None, 3, fine=(10, 7))
    cushion(p, high, 0.445, -0.272, 4.0, 0.66, 0.42, 0.084, dim(LINEN, 0.98), (0.02, -0.01, 0.19, 0.155), 6, fine=(12, 9))
    x0, x1, y0, nu, nv = -HALF - 0.24, HALF + 0.24, -LONG - 0.03, 30, 24
    place = lambda u, w: (x0 + (x1 - x0) * u, y0 + (turned_down(x0 + (x1 - x0) * u) - y0) * w)

    def start(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        s, y = place(u, w)
        return np.c_[s, y, TOP + 0.045 + 0.012 * np.sin(s * 8 + y * 6 + 2) * np.sin(y * 8 - s * 5)]
    lies, _ = lying(start, nu, nv, bulk(*soft, hard, body(under)), flat=lambda u, w: np.c_[place(u, w)], slack=1.025, seconds=1.5, stiff=0.3, rub=0.72, thick=0.012, seed=seed)
    lies[..., 2] -= 0.007 * np.exp(-((lies[..., 0] / 0.035) ** 2))
    quilt(p, lies, (x0, x1, y0))
    thrown(p, lies, (x0, x1, y0))


def quilt(p: Mesh, lies: np.ndarray, span: tuple[float, float, float]) -> None:
    """Two that were for one bed each, his of shirts and hers of aprons, sewn together down the middle with a strip of red when the beds were. Squares, four and four; the seam is his work, and dead straight."""
    (x0, x1, y0), out, step = span, outward(lies), 0.125
    nv, nu = lies.shape[0] - 1, lies.shape[1] - 1
    half = [0.016 + step * k for k in range(1, 10)]
    cols = sorted({-0.016, 0.016, x0, x1, *(s * q for q in half if q < x1 - 0.02 for s in (-1, 1)), *(s * q for q in (0.95, 1.005) for s in (-1, 1))})
    rows = [y0 + step * k for k in range(13)]
    his_ = [srgb(c, "cloth_plain") for c in ("#4a5c76", "#a8a08a", "#6c7a86", "#8c8468", "#36465e")]
    hers_ = [srgb(c, "cloth_plain") for c in ("#a06a64", "#cbbca0", "#b48c82", "#a8a07c", "#8a4a48")]
    seam = lambda s: any(abs(abs(s) - q) < 1e-6 for q in (0.016, *half))
    where = np.zeros((len(rows), len(cols), 3))
    for j, y in enumerate(rows):
        for i, s in enumerate(cols):
            a_, b_ = np.array([(s - x0) / (x1 - x0) * nu]), np.array([min(1.0, (y - y0) / (float(turned_down(s)) - y0)) * nv])
            where[j, i] = (spot(lies, a_, b_) + spot(out, a_, b_) * (0.004 if seam(s) else 0.0075))[0]
    n = len(cols)
    f, dyes = [], []
    for j in range(len(rows) - 1):
        for i in range(n - 1):
            if all(rows[j] >= float(turned_down(s)) - 0.004 for s in cols[i : i + 2]):
                continue
            mid = (cols[i] + cols[i + 1]) / 2
            k = int((abs(mid) - 0.016) // step)
            some = his_ if mid < 0 else hers_
            pick = 0 if (k + j) % 2 == 0 else 1
            if pick == 0:
                pick = (0, 2, 4)[(k * 3 + j * 5 + (k * j) % 7) % 3]
            elif (k * 7 + j * 3) % 5 == 0:
                pick = 3
            f.append((j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i))
            dyes.append(srgb("#8c2f2a", "cloth_plain") if abs(mid) < 0.016 else some[pick])
    first = len(p.faces)
    uv = np.array([(s, y) for y in rows for s in cols])
    p.add(where.reshape(-1, 3), f, "cloth_plain", LINEN, uv, True)
    for k, dye in enumerate(dyes):
        p.tints[first + k] = np.tile(np.asarray(dye, float), (len(p.tints[first + k]), 1))
    last = [max(j for j in range(len(rows)) if rows[j - 1] < float(turned_down(s)) - 0.004) for s in (x0, x1)]
    for line in (where[0], where[: last[0] + 1, 0][::-1], where[: last[1] + 1, -1]):
        m = len(line)
        p.add(np.vstack([line, line - (0, 0, 0.012)]), [(k, m + k, m + k + 1, k + 1) for k in range(m - 1)], "cloth_plain", srgb("#5a4a44", "cloth_plain"), smooth=True)


def thrown(p: Mesh, lies: np.ndarray, span: tuple[float, float, float]) -> None:
    """Her corner, as an arm throws it: turned over along the slant, the sheet uppermost, past its hem the blanket; in folds that run from the turn to the tip."""
    (x0, x1, y0), out = span, outward(lies)
    nv, nu = lies.shape[0] - 1, lies.shape[1] - 1
    a, b = np.array([0.02, -0.475]), np.array([x1, float(turned_down(x1))])
    far = np.linalg.norm(b - a)
    way = (b - a) / far
    off = np.array([way[1], -way[0]])  # away from the pillows
    off = -off if off[1] > 0 else off
    corner = np.array([x1, -0.40]) - a
    tip, high = float(corner @ way) / far, abs(float(corner @ off)) * 0.86
    t = np.r_[0.0, 0.03, np.linspace(0.09, 0.95, 17), 1.0]
    tall = high * np.minimum(t / tip, (1 - t) / (1 - tip)) ** 0.93
    tall = np.maximum(tall - 0.05 * np.exp(-(((t - tip) / 0.06) ** 2)), 0.004)
    share = np.array([1.0, 0.955, 0.80, 0.62, 0.45, 0.30, 0.17, 0.07, 0.0])

    def put(q: np.ndarray, lift: np.ndarray, back: float = 0.0) -> np.ndarray:
        i, j = (q[..., 0] - x0) / (x1 - x0) * nu, (q[..., 1] - y0) / (turned_down(q[..., 0]) - y0) * nv
        return spot(lies, i, j) + spot(out, i, j) * np.asarray(lift)[..., None] - np.array([*(off * back), 0.0])
    rows, flat = [], []
    for g in share:
        d = tall * g
        q = a + way * (t * far)[:, None] + off * d[:, None]
        fold = 0.5 + 0.5 * np.sin(t * 27 + 2.6 * np.sin(g * 2.1) + 0.8)
        lift = 0.0145 + 0.026 * fold**2 * np.clip(d / 0.10, 0, 1) * (1 - 0.45 * g) + 0.010 * math.exp(-(((g - 0.12) / 0.12) ** 2))
        rows.append(put(q, lift))
        flat.append(np.c_[t * far, d])
    for back, lift in ((0.012, 0.0195), (0.016, 0.009), (0.007, 0.001)):  # round the turn, and under
        rows.append(put(a + way * (t * far)[:, None], np.full(len(t), lift), back))
        flat.append(np.c_[t * far, np.full(len(t), -back)])
    x, rest = np.array(rows), np.array(flat)
    core = x + outward(x) * (creases(np.concatenate([rest, x[..., 2:]], -1), 0.003, 5) * 1.0)[..., None]
    layer(p, core, rest, "cloth_plain", LINEN, 0.0, lambda i, j: j >= 1, rims="b", mm=2.0)
    layer(p, x, rest, "wool", srgb("#8c7a72", "wool"), -0.001, lambda i, j: j < 1, 0.010, "b", mm=2.0)


# --- On either side of them
def stand(p: Mesh, w: float = 0.40, d: float = 0.34, h: float = 0.60) -> None:
    """A table for the night with one drawer, its back at y 0: one of two."""
    p.bevel_box((-w / 2, -d, h - 0.020), (w / 2, 0.0, h), 0.006, "walnut", NUT)
    p.box((-w / 2 + 0.018, -d + 0.018, h - 0.135), (w / 2 - 0.018, -0.008, h - 0.020), "walnut", dim(NUT, 0.94), skip="kt")
    p.bevel_box((-w / 2 + 0.036, -d + 0.008, h - 0.122), (w / 2 - 0.036, -d + 0.020, h - 0.034), 0.004, "walnut", dim(NUT, 1.06))
    with at(p, (0, -d + 0.008, h - 0.078), pitch=90):
        p.lathe([(0.006, 0), (0.005, 0.006), (0.0115, 0.013), (0.0100, 0.021), (0.0004, 0.023)], "chrome", 12, tint=BRASS_C)
    for s in (-1, 1):
        for y in (-d + 0.036, -0.028):
            v = [(s * (w / 2 - 0.034) + e * k, y + g * k, z) for z, k in ((0.0, 0.0095), (h - 0.135, 0.0165)) for e, g in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "walnut", NUT)
    p.bevel_box((-w / 2 + 0.030, -d + 0.035, 0.165), (w / 2 - 0.030, -0.025, 0.180), 0.004, "walnut", dim(NUT, 0.92))


def volume(p: Mesh, w: float, d: float, t: float, cloth: int, mark: bool = True) -> None:
    """A book lying, its spine to -x; a slip of paper in it."""
    dye = srgb(CLOTH[cloth], "paper")
    for z0, z1 in ((0, 0.0024), (t - 0.0024, t)):
        p.box((-w / 2, -d / 2, z0), (w / 2, d / 2, z1), "paper", dye, skip="b" if z0 else "")
    p.box((-w / 2 + 0.002, -d / 2 + 0.003, 0.0024), (w / 2 - 0.003, d / 2 - 0.003, t - 0.0024), "paper", (0.80, 0.73, 0.57, 0), skip="bt")
    u = np.linspace(-1, 1, 5)
    v = np.array([(-w / 2 - 0.004 * (1 - e * e), y, t / 2 + t / 2 * e) for y in (-d / 2, d / 2) for e in u])
    p.add(v, [(5 + i, i, i + 1, 6 + i) for i in range(4)], "paper", dye, smooth=True)
    if mark:
        for turn in (1, -1):
            p.poly([(0.01, -d / 2 - 0.022, t * 0.55), (0.026, -d / 2 - 0.022, t * 0.55), (0.026, -d / 2 + 0.01, t * 0.62), (0.01, -d / 2 + 0.01, t * 0.62)][::turn], "trim", CREAM_)


def water(p: Mesh, full: float) -> None:
    r, h = 0.031, 0.105
    p.clear([(r * 0.84, 0.0), (r, h)], 18)
    p.lathe([(0.0004, 0.004), (r * 0.83, 0.0045), (r * (0.84 + 0.16 * full), h * full), (0.0004, h * full)], "ice", 18, tint=(0.52, 0.56, 0.56, 0))
    q = np.linspace(0, 2 * math.pi, 15)
    p.tube(np.c_[r * np.cos(q), r * np.sin(q), np.full(15, h)], 0.0007, "chrome", 3, (0.6, 0.6, 0.6, 0), caps=False)


def case(p: Mesh, dye: Tint) -> None:
    """For spectacles, along x, shut: leather gone smooth, a snap in front."""
    n = 12
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda x, k: np.c_[np.full(n, x), 0.029 * k * np.cos(t), 0.0135 + 0.0135 * k**0.7 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8]
    loops(p, [ring(x, k) for x, k in ((-0.080, 0.42), (-0.076, 0.76), (-0.062, 0.97), (0.0, 1.0), (0.062, 0.97), (0.076, 0.76), (0.080, 0.42))], "plastic", dye, cap=True, first=True)
    with aimed(p, (0, -0.0285, 0.0145), (0, -1, 0)):
        p.lathe([(0.0045, 0), (0.0040, 0.0018), (0.0004, 0.0022)], "chrome", 8, tint=BRASS_C)


def her_side(a: Asset) -> None:
    """The lamp is on. The book lies shut; under the pencil a slip with strokes in bundles of five, as one counts a class: twelve."""
    p, h = a.near, 0.60
    x, y = BED[0] + HALF + 0.27, NORTH - 0.022
    with at(p, (x, y, 0)):
        stand(p)
        a.solid_box(-0.19, -0.33, 0.19, 0.02, h)
        with at(p, (0.075, -0.115, h)):
            lamp(a)
        with at(p, (-0.115, -0.105, h), 8):
            volume(p, 0.130, 0.190, 0.031, 6)
            with at(p, (0.004, -0.010, 0.0312), 9):
                case(p, srgb("#6a2c30", "plastic"))
        with at(p, (0.140, -0.262, h)):
            water(p, 0.55)
        with at(p, (-0.030, -0.268, h + 0.0009), 11):
            level(p, -0.052, -0.036, 0.052, 0.036, 0, "trim", PAGE)
            for k in range(12):  # four and one across, twice; two more
                b, i = divmod(k, 5)
                u = -0.041 + 0.034 * b + 0.0056 * i
                q = [(u, -0.010, 0.0004), (u + 0.0012, -0.010, 0.0004), (u + 0.0020, 0.013, 0.0004), (u + 0.0008, 0.013, 0.0004)] if i < 4 else [(u - 0.0265, -0.0060, 0.0005), (u - 0.0262, -0.0072, 0.0005), (u - 0.0020, 0.0085, 0.0005), (u - 0.0023, 0.0097, 0.0005)]
                p.poly(q, "paper", INK)
        pencil(p, 0.030, -0.302, -14, "#22305a", 0.13, h + 0.0046)
    sx = x + 0.31
    outlet(p, "N", sx, NORTH, 0.36)
    with on(p, "N", sx, NORTH, 0.36):
        plugged(p, hue=CORD)
    cable(p, [(x + 0.128, y - 0.100, h + 0.006), (x + 0.175, y - 0.060, h + 0.005), (x + 0.206, y - 0.030, h - 0.006), (x + 0.225, y - 0.012, 0.42), (x + 0.262, y - 0.008, 0.25), (sx - 0.006, y - 0.002, 0.275), (sx, NORTH - 0.0225, 0.322)], 0.0023, srgb(CORD, "plastic"), 5, 3)


def lamp(a: Asset) -> None:
    """White china on a wooden foot, a small shade: one reads by it without waking the other."""
    p, hue, tall = a.near, "#ffbd6a", 0.235
    p.lathe(lean(rounded([(0.050, 0.0), (0.052, 0.006), (0.046, 0.014), (0.036, 0.017)], 1)), "walnut", 18, tint=NUT)
    p.lathe(lean(rounded([(0.034, 0.016), (0.047, 0.045), (0.056, 0.085), (0.048, 0.125), (0.026, 0.160), (0.018, 0.178), (0.022, 0.186)], 2), 0.0016), "glaze", 18, tint=srgb("#d9d6ca", "glaze"))
    p.lathe([(0.0135, 0.186), (0.0135, tall)], "metal", 10, tint=BRASS)
    p.lathe(lean(rounded([(0.012, tall), (0.020, tall + 0.030), (0.026, tall + 0.055), (0.020, tall + 0.075), (0.0004, tall + 0.084)], 1), 0.001), "lit", 10, tint=glow("#ffd9a0", 6.0))
    r0, r1, z0, high, n = 0.112, 0.068, tall - 0.020, 0.140, 30
    q = np.arange(n + 1) / n * 2 * math.pi
    fold = np.where(np.arange(n + 1) % 2, 1.0, -1.0)
    rgb = np.array(glow(hue, 1)[:3])
    v, t = [], []
    for h in (0.0, 0.22, 0.50, 1.0):
        r = r0 + (r1 - r0) * h - 0.004 * math.sin(h * math.pi) + 0.0014 * fold
        m = (1 / (1 + ((h - 0.40) * 1.5) ** 2 * 2.2)) ** 1.3
        v.append(np.c_[r * np.cos(q), r * np.sin(q), np.full(n + 1, z0 + high * h)])
        t.append(np.c_[np.tile(rgb * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], (n + 1, 1)), 1.25 * m * (0.95 + 0.10 * fold) / 8])
    m_ = n + 1
    f = [(j * m_ + i, j * m_ + i + 1, (j + 1) * m_ + i + 1, (j + 1) * m_ + i) for j in range(3) for i in range(n)]
    p.add(np.vstack(v), f, "lit", np.vstack(t), smooth=True)
    p.add(np.vstack(v) * (0.985, 0.985, 1), [(i + 1, i, 3 * m_ + i, 3 * m_ + i + 1) for i in range(n)], "lit", np.vstack(t), smooth=True)
    for h, r in ((0.0, r0), (1.0, r1)):
        p.tube([(r * math.cos(k), r * math.sin(k), z0 + high * h) for k in q[::2]], 0.0018, "cloth_plain", 3, srgb("#b89a64", "cloth_plain"), caps=False)
    for k in (0.4, 2.5, 4.6):
        p.tube([(0.013 * math.cos(k), 0.013 * math.sin(k), z0 + 0.016), (0.107 * math.cos(k), 0.107 * math.sin(k), z0 + 0.016)], 0.0011, "metal", 4, BRASS, caps=False)
    a.lamp("table", (0, 0, tall + 0.050), 0.10, room=ROOM, size=0.03)


def his_side(a: Asset) -> None:
    """The clock is his: it is set for ten past eight, so that there are five minutes until the bell. A book of sums for pleasure, his case on it."""
    p, h = a.near, 0.60
    x, y = BED[0] - HALF - 0.27, NORTH - 0.022
    with at(p, (x, y, 0)):
        stand(p)
        a.solid_box(-0.19, -0.33, 0.19, 0.02, h)
        with at(p, (0.085, -0.150, h), 14):
            alarm(p)
        with at(p, (-0.095, -0.130, h), -7):
            volume(p, 0.140, 0.205, 0.024, 1)
            with at(p, (0, 0.012, 0.0242), -12):
                case(p, srgb("#241e1a", "plastic"))
        with at(p, (0.015, -0.280, h)):
            water(p, 0.80)
    with at(p, (x + 0.05, 2.92, 0.004), -94):  # heels to the bed, as he stepped out of them; hers have gone downstairs
        slippers(p, srgb("#4a3a34", "wool"))


def alarm(p: Mesh) -> None:
    """Nickel and black, on two feet; a third small hand, red, for when it is to ring."""
    r, z = 0.044, 0.056
    nickel, black = (0.52, 0.50, 0.46, 0.0), srgb("#26262a", "paint")
    with at(p, (0, 0, z), pitch=90):  # its face to -y
        p.lathe([(0.030, -0.030), (r * 0.94, -0.026), (r, -0.016), (r, 0.014)], "paint", 28, tint=black)
        p.lathe([(r, 0.014), (r * 1.04, 0.017), (r * 1.04, 0.021), (r * 0.93, 0.024), (r * 0.91, 0.019)], "chrome", 28, tint=nickel)
        p.lathe([(r * 0.92, 0.0185), (0.0004, 0.0185)], "trim", 28, tint=PAGE)
        p.lathe([(0.0030, 0.018), (0.0026, 0.0225), (0.0004, 0.023)], "chrome", 8, tint=BRASS_C)
    dark, y = srgb("#201e1c", "paper"), -0.0192

    def hand(turn: float, r0: float, r1: float, w0: float, w1: float, d: float, dye: Tint) -> None:
        c, s = math.sin(turn * 2 * math.pi), math.cos(turn * 2 * math.pi)
        p.poly([(r0 * c + s * w0, d, z + r0 * s - c * w0), (r1 * c + s * w1, d, z + r1 * s - c * w1), (r1 * c - s * w1, d, z + r1 * s + c * w1), (r0 * c - s * w0, d, z + r0 * s + c * w0)][::-1], "paper", dye)
    for k in range(12):
        hand(k / 12, 0.0285 if k % 3 == 0 else 0.032, 0.0365, 0.0010 if k % 3 == 0 else 0.0006, 0.0010 if k % 3 == 0 else 0.0006, y, dark)
    hand((8 + 10 / 60) / 12, -0.004, 0.0165, 0.0007, 0.0004, y - 0.0005, srgb("#a8281e", "paper"))
    hand((11 + 58 / 60) / 12, -0.005, 0.0200, 0.0019, 0.0008, y - 0.0010, dark)
    hand(58 / 60, -0.006, 0.0310, 0.0014, 0.0005, y - 0.0015, dark)
    for s in (-1, 1):
        p.tube([(s * 0.022, 0.0, z - 0.036), (s * 0.034, 0.0, 0.0)], [0.0040, 0.0050], "chrome", 9, nickel)
    p.tube(bend([(-0.016, 0, z + 0.041), (-0.012, 0, z + 0.058), (0.012, 0, z + 0.058), (0.016, 0, z + 0.041)], 3), 0.0020, "chrome", 7, nickel, caps=False)
    p.lathe([(0.0040, z + 0.043), (0.0040, z + 0.050), (0.0004, z + 0.0515)], "chrome", 9, tint=nickel)


# --- What stands against the walls
def wardrobe(a: Asset) -> None:
    """From her mother, 1928: burr walnut, a mirror in the one door, drawers under the other. One suitcase on it, for two."""
    p, w, d, h = a.near, 1.08, 0.52, 1.93
    with on(p, "W", X0, 2.46):
        a.solid_box(-w / 2, -d, w / 2, 0, h)
        p.box((-w / 2 + 0.015, -d + 0.022, 0.09), (w / 2 - 0.015, 0, h - 0.07), "walnut", dim(NUT, 0.92), skip="kbt")
        p.bevel_box((-w / 2, -d, 0.0), (w / 2, 0, 0.095), 0.006, "walnut", dim(NUT, 0.86))
        prof = ((0.0, h - 0.085), (0.010, h - 0.078), (0.012, h - 0.060), (0.028, h - 0.040), (0.040, h - 0.030), (0.040, h - 0.008), (0.034, h), (-0.03, h))
        rows = [np.array([(-w / 2 - o + 0.015, 0, z), (-w / 2 - o + 0.015, -d - o + 0.022, z), (w / 2 + o - 0.015, -d - o + 0.022, z), (w / 2 + o - 0.015, 0, z)]) for o, z in prof]
        for i in range(3):
            v = np.vstack([r[i : i + 2] for r in rows])
            p.add(v, [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(len(rows) - 1)], "walnut", NUT, smooth=True)
        p.poly([tuple(q) for q in rows[-1]], "walnut", dim(NUT, 0.7))
        y, z0, z1 = -d + 0.022, 0.110, h - 0.100
        gap = lambda x0, c0, x1, c1: p.box((x0 - 0.003, y - 0.0012, c0 - 0.003), (x1 + 0.003, y, c1 + 0.003), "walnut", dim(NUT, 0.25), skip="k")

        def door(x0: float, c0: float, x1: float, c1: float, tint: Tint, b: float) -> None:  # a frame with rounded inner edges
            gap(x0, c0, x1, c1)
            pr = ((0.0, 0.0), (0.0, 0.016), (0.003, 0.019), (b - 0.010, 0.019), (b, 0.009))
            v = np.array([(x, y - t, z) for e, t in pr for x, z in ((x0 + e, c0 + e), (x1 - e, c0 + e), (x1 - e, c1 - e), (x0 + e, c1 - e))])
            p.add(v, [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(4) for i in range(4)], "walnut", tint, smooth=False)
        # Right: the mirror, its silver gone at one corner
        x0, x1, b = 0.012, w / 2 - 0.028, 0.062
        door(x0, z0, x1, z1, NUT, b)
        m = [(x0 + b, z0 + b), (x1 - b, z0 + b), (x1 - b, z1 - b), (x0 + b, z1 - b)]
        in_ = [(x + (0.012 if k in (0, 3) else -0.012), z + (0.012 if k < 2 else -0.012)) for k, (x, z) in enumerate(m)]
        v = np.array([(x, y - 0.0095, z) for x, z in (*m, *in_)])
        clear, dull = (0.42, 0.42, 0.41, 0), (0.30, 0.295, 0.275, 0)
        p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "chrome", dull)
        quad(p, *in_[0], *in_[2], "chrome", clear, y - 0.0095)
        # Left: a door over two drawers, veneer laid so that its figure mirrors
        x2, x3 = -w / 2 + 0.028, -0.012
        door(x2, 0.560, x3, z1, NUT, 0.052)
        mid = (x2 + x3) / 2
        for s, (u0, u1) in ((1, (x2 + 0.052, mid)), (-1, (mid, x3 - 0.052))):
            c0, c1 = 0.612, z1 - 0.052
            uv = np.array([(z * 1.0, s * (x - mid)) for x, z in ((u0, c0), (u1, c0), (u1, c1), (u0, c1))])
            p.poly([(u0, y - 0.0095, c0), (u1, y - 0.0095, c0), (u1, y - 0.0095, c1), (u0, y - 0.0095, c1)], "walnut", dim(NUT, 1.22), uv)
        for c0, c1 in ((0.112, 0.325), (0.337, 0.548)):
            gap(x2, c0, x3, c1)
            p.bevel_box((x2, y - 0.019, c0), (x3, y, c1), 0.004, "walnut", dim(NUT, 1.08))
            for s in (-1, 1):
                pull(p, mid + s * 0.13, y - 0.019, (c0 + c1) / 2 + 0.01)
        for x in (x0 + 0.024, x3 - 0.022):  # keyholes, a key in hers
            p.poly([(x + 0.007 * math.cos(q), y - 0.0196, 1.02 + 0.014 * math.sin(q)) for q in np.arange(10) / 10 * 2 * math.pi], "chrome", BRASS_C)
        p.tube([(x0 + 0.024, y - 0.018, 1.02), (x0 + 0.024, y - 0.042, 1.02)], 0.0022, "metal", 6, BRASS)
        q = np.linspace(0, 2 * math.pi, 11)
        p.tube(np.c_[np.full(11, x0 + 0.024), y - 0.052 + 0.0095 * np.cos(q), 1.02 + 0.0095 * np.sin(q)], 0.0016, "metal", 5, BRASS, caps=False)
        with at(p, (-0.02, -0.27, h), 3):  # the suitcase
            hide = srgb("#6a4428", "plastic")
            ring = lambda z, e: np.c_[oblong(-0.33 + e, -0.20 + e, 0.33 - e, 0.20 - e, 0.035, 2), np.full(12, z)]
            loops(p, [ring(0.0, 0.006), ring(0.006, 0.0), ring(0.103, 0.0), ring(0.105, 0.003), ring(0.109, 0.003), ring(0.111, 0.0), ring(0.150, 0.0), ring(0.158, 0.008)], "plastic", [hide, hide, hide, dim(hide, 0.4), dim(hide, 0.4), hide, hide, hide], cap=True)
            for s in (-1, 1):
                p.bevel_box((s * 0.20 - 0.018, -0.204, 0.088), (s * 0.20 + 0.018, -0.198, 0.124), 0.002, "chrome", BRASS_C)
            p.tube(bend([(-0.065, -0.202, 0.070), (-0.058, -0.222, 0.068), (0.058, -0.222, 0.068), (0.065, -0.202, 0.070)], 3), 0.0068, "plastic", 8, dim(hide, 0.7))


def pull(p: Mesh, x: float, y: float, z: float) -> None:
    """A brass bail between two rosettes."""
    for s in (-1, 1):
        with at(p, (x + s * 0.034, y, z), pitch=90):
            p.lathe([(0.0095, 0), (0.0045, 0.0035), (0.0004, 0.0085)], "chrome", 7, tint=BRASS_C)
    p.tube(bend([(x - 0.034, y - 0.0065, z), (x - 0.032, y - 0.010, z - 0.016), (x, y - 0.012, z - 0.023), (x + 0.032, y - 0.010, z - 0.016), (x + 0.034, y - 0.0065, z)], 1), 0.0028, "chrome", 5, BRASS_C, caps=False)


def chest(a: Asset) -> None:
    """Between the windows, under no picture: four drawers. At one end what he empties out of his pockets, in the middle her brushes, at the other the box."""
    p, w, d, h = a.near, 1.02, 0.45, 0.86
    with on(p, "S", -3.80, Y0 + 0.020):
        a.solid_box(-w / 2, -d, w / 2, 0, h)
        p.bevel_box((-w / 2, -d, h - 0.024), (w / 2, 0, h), 0.007, "walnut", NUT)
        p.box((-w / 2 + 0.020, -d + 0.024, 0.085), (w / 2 - 0.020, 0, h - 0.024), "walnut", dim(NUT, 0.92), skip="kbt")
        for s in (-1, 1):
            p.lathe(lean(rounded([(0.015, 0.0), (0.024, 0.020), (0.030, 0.050), (0.022, 0.075), (0.032, 0.088)], 1)), "walnut", 11, (s * (w / 2 - 0.055), -d + 0.060, 0), dim(NUT, 0.9))
        y = -d + 0.024
        for x0, z0, x1, z1 in ((-0.480, 0.668, -0.006, 0.824), (0.006, 0.668, 0.480, 0.824), (-0.480, 0.390, 0.480, 0.655), (-0.480, 0.105, 0.480, 0.377)):
            p.box((x0 - 0.003, y - 0.001, z0 - 0.003), (x1 + 0.003, y, z1 + 0.003), "walnut", dim(NUT, 0.25), skip="k")
            p.bevel_box((x0, y - 0.018, z0), (x1, y, z1), 0.005, "walnut", dim(NUT, 1.08))
            for x in ((x0 + x1) / 2,) if x1 - x0 < 0.6 else (-0.27, 0.27):
                pull(p, x, y - 0.018, (z0 + z1) / 2 + 0.010)
        # A runner, plain, hemmed by hand with a blue thread
        r0, r1, r2 = -w / 2 - 0.004, w / 2 + 0.004, 0.105
        path = [(r0, h - r2), (r0, h - 0.004), (r0 + 0.006, h + 0.0018), (r1 - 0.006, h + 0.0018), (r1, h - 0.004), (r1, h - r2)]
        for (xa, za), (xb, zb) in itertools.pairwise(path):
            p.poly([(xa, -0.355, za), (xb, -0.355, zb), (xb, -0.095, zb), (xa, -0.095, za)], "cloth_plain", (0.90, 0.87, 0.78, 0))
        for y0 in (-0.347, -0.108):
            level(p, r0 + 0.006, y0, r1 - 0.006, y0 + 0.0030, h + 0.0024, "cloth_plain", srgb("#4a5c7c", "cloth_plain"))
        z = h + 0.0022
        with at(p, (0.285, -0.225, z), 7):
            brooches(p)
        with at(p, (-0.005, -0.215, z)):
            brushes(p)
        with at(p, (-0.335, -0.225, z), -5):
            pockets(p)


def brooches(p: Mesh) -> None:
    """A cigar box lined with blue velvet; on it what children pin on a teacher at the end of a year, forty years of it: glass flowers, a tin butterfly, three apples, one of dried dough."""
    w, d, h, wood = 0.250, 0.170, 0.042, (0.66, 0.58, 0.52, 0.1)
    for lo, hi in (((-w / 2, -d / 2, 0), (w / 2, -d / 2 + 0.006, h)), ((-w / 2, d / 2 - 0.006, 0), (w / 2, d / 2, h)), ((-w / 2, -d / 2 + 0.006, 0), (-w / 2 + 0.006, d / 2 - 0.006, h)), ((w / 2 - 0.006, -d / 2 + 0.006, 0), (w / 2, d / 2 - 0.006, h))):
        p.box(lo, hi, "walnut", wood, skip="b")
    velvet = srgb("#2c3658", "cloth_plain")
    level(p, -w / 2 + 0.006, -d / 2 + 0.006, w / 2 - 0.006, d / 2 - 0.006, h - 0.014, "cloth_plain", velvet)
    with at(p, (0, d / 2 - 0.002, h), pitch=-12):  # its lid, leaning back on the hinge
        p.box((-w / 2, -0.004, 0.0), (w / 2, 0.004, d - 0.004), "walnut", wood, skip="b")
        quad(p, -w / 2 + 0.008, 0.006, w / 2 - 0.008, d - 0.012, "cloth_plain", dim(velvet, 1.15), -0.0046)
    rng = np.random.default_rng(40)
    dyes = ("#a83a34", "#d0a03a", "#3f7a6a", "#c9c2ae", "#5a6fa8", "#b8607a", "#7a4a8a", "#8aa04a")
    for k in range(28):
        i, j = k % 7, k // 7
        x, y = -0.102 + 0.034 * i + float(rng.normal(0, 0.0022)), -0.058 + 0.0375 * j + float(rng.normal(0, 0.002))
        c, r = srgb(dyes[int(rng.integers(8))], "enamel"), float(rng.uniform(0.0095, 0.0135))
        with at(p, (x, y, h - 0.0138), float(rng.uniform(-35, 35))):
            flat = lambda pts, dye, z=0.0030, mat="enamel": p.poly([(a_, b_, z) for a_, b_ in pts], mat, dye)
            round_ = lambda q, n=7: [(q * math.cos(e), q * math.sin(e)) for e in np.arange(n) / n * 2 * math.pi]
            kind = (0, 1, 2, 3, 0, 4, 2)[(k * 3 + j) % 7]
            if kind == 0:  # a flower
                flat([(r * (1.0 if e % 2 else 0.62) * math.cos(e * math.pi / 5), r * (1.0 if e % 2 else 0.62) * math.sin(e * math.pi / 5)) for e in range(10)], c)
                p.lathe([(r * 0.36, 0.003), (0.0003, 0.0062)], "chrome", 6, tint=BRASS_C)
            elif kind == 1:  # a butterfly
                for s in (-1, 1):
                    flat([(0, -0.0015), (s * r * 0.8, -r * 0.8), (s * r * 0.95, -r * 0.1), (s * r * 1.15, r * 0.75), (0, 0.003)][::s], c, 0.0035)
                p.tube([(0, -r * 0.7, 0.0042), (0, r * 0.75, 0.0042)], 0.0011, "chrome", 5, BRASS_C)
            elif kind == 2:  # a stone in a rim
                p.lathe([(r, 0.001), (r * 0.80, 0.0036)], "chrome", 9, tint=BRASS_C)
                p.lathe([(r * 0.80, 0.0034), (r * 0.50, 0.0064), (0.0003, 0.0070)], "glaze", 9, tint=srgb(dyes[k % 8], "glaze"))
            elif kind == 3:  # an apple
                red = srgb("#a8302a" if k % 2 else "#b88a4a", "enamel")
                flat([(r * 0.92 * math.cos(e), r * 0.85 * math.sin(e) - (0.0016 if abs(e - math.pi / 2) < 0.3 else 0)) for e in np.arange(11) / 11 * 2 * math.pi], red, 0.0040)
                flat([(0.0, r * 0.6), (r * 0.7, r * 0.9), (r * 0.35, r * 1.25)], srgb("#4a7a3a", "enamel"), 0.0042)
            else:  # a leaf of brass, or a bar
                flat([(-r * 1.3, 0), (-r * 0.4, -r * 0.42), (r * 0.6, -r * 0.34), (r * 1.3, 0), (r * 0.6, r * 0.34), (-r * 0.4, r * 0.42)], BRASS_C, 0.0034, "chrome")
                flat(round_(r * 0.24), c, 0.0038)


def brushes(p: Mesh) -> None:
    """Ebony with a silver letter that one can no longer read: a brush on its back, a hand glass, a comb."""
    ebony, silver = srgb("#2a2220", "plastic"), (0.52, 0.51, 0.49, 0)
    n = 18
    t = np.arange(n) / n * 2 * math.pi
    oval = lambda a_, b_, z, y=0.0: np.c_[a_ * np.cos(t), y + b_ * np.sin(t), np.full(n, z)]
    with at(p, (-0.070, 0.012, 0.0), 12):  # bristles up
        loops(p, [oval(0.026, 0.044, 0.0), oval(0.031, 0.050, 0.004), oval(0.030, 0.049, 0.011), oval(0.026, 0.045, 0.013)], "plastic", ebony, cap=True)
        loft(p, [(0, -0.044, 0.006), (0, -0.075, 0.0065), (0, -0.115, 0.0065), (0, -0.138, 0.006)], [0.013, 0.0075, 0.0100, 0.0050], [0.010, 0.010, 0.010, 0.007], "plastic", ebony, sides=8, fine=2)
        for a_, b_ in ((0.7, 0.72), (0.35, 0.36)):  # its hair, in two rounds
            q = np.arange(14) / 14 * 2 * math.pi
            for e in q[:: 1 if a_ > 0.5 else 2]:
                x, y = 0.029 * a_ * math.cos(e), 0.049 * b_ * math.sin(e)
                p.tube([(x, y, 0.012), (x * 1.08, y * 1.05, 0.0245)], [0.0030, 0.0022], "cloth_plain", 4, srgb("#c8b48c", "cloth_plain"))
    with at(p, (0.052, 0.030, 0.0), -16):
        loops(p, [oval(0.040, 0.052, 0.0), oval(0.045, 0.058, 0.003), oval(0.045, 0.058, 0.007), oval(0.040, 0.052, 0.0095)], "plastic", ebony)
        p.poly(oval(0.040, 0.052, 0.0088), "chrome", (0.42, 0.42, 0.41, 0))
        loft(p, [(0, -0.052, 0.005), (0, -0.085, 0.0055), (0, -0.130, 0.0055), (0, -0.155, 0.005)], [0.013, 0.0072, 0.0098, 0.0045], [0.009, 0.009, 0.009, 0.006], "plastic", ebony, sides=8, fine=2)
        with aimed(p, (0, -0.075, 0.0100), (0, 0, 1)):
            p.lathe([(0.0055, 0), (0.0048, 0.0008), (0.0003, 0.0010)], "chrome", 9, tint=silver)
    with at(p, (-0.012, -0.082, 0.0), 74):
        shell = srgb("#5a3018", "plastic")
        p.bevel_box((-0.068, 0.004, 0.0), (0.068, 0.018, 0.0042), 0.0015, "plastic", shell)
        for k in range(21):
            x = -0.066 + 0.0062 * k
            p.poly([(x, -0.022, 0.0030), (x + 0.0034, -0.022, 0.0030), (x + 0.0040, 0.005, 0.0038), (x, 0.005, 0.0038)], "plastic", shell)


def pockets(p: Mesh) -> None:
    """A tin lid, the size of a saucer: collar studs, coppers, a stub of chalk that he still carries. His tie beside it, rolled; a handkerchief, ironed in four."""
    p.lathe([(0.0625, 0.0), (0.0625, 0.0115), (0.0610, 0.0110), (0.0590, 0.0015), (0.0004, 0.0012)], "metal", 22, tint=srgb("#8a7a52", "metal"))
    for k, (x, y) in enumerate(((-0.025, 0.018), (-0.008, 0.030), (0.016, 0.022), (-0.030, -0.012))):
        p.lathe([(0.0100, 0.0014), (0.0098, 0.0030), (0.0004, 0.0031)], "metal", 10, (x, y, 0.0012 * (k == 1)), srgb(("#8a4a2a", "#8a8478")[k % 2], "metal"))
    for x, y in ((0.030, -0.010), (0.022, -0.026)):
        p.lathe([(0.0050, 0.0014), (0.0018, 0.0034), (0.0018, 0.0072), (0.0032, 0.0085), (0.0004, 0.0100)], "chrome", 7, (x, y, 0), BRASS_C)
    with aimed(p, (-0.004, -0.018, 0.0066), (0.9, 0.35, 0)):
        p.lathe([(0.0044, -0.014), (0.0050, -0.012), (0.0050, 0.010), (0.0034, 0.013), (0.0004, 0.0135)], "trim", 10, tint=(0.60, 0.60, 0.58, 0))
    with at(p, (0.110, 0.030, 0), 8):
        for k in range(3):
            p.bevel_box((-0.040 + 0.001 * k, -0.040, 0.0042 * k), (0.040, 0.040 - 0.0015 * k, 0.0042 * (k + 1)), 0.0018, "cloth_plain", dim((0.94, 0.93, 0.90, 0), 0.94 + 0.03 * k))
        level(p, -0.036, -0.034, 0.036, -0.0325, 0.0129, "cloth_plain", srgb("#6a7a94", "cloth_plain"))
    with aimed(p, (0.100, -0.058, 0.0235), (0.30, 1.0, 0)):  # the tie: a spiral, its end free
        t = np.linspace(0, 5.2 * math.pi, 30)
        r = 0.0055 + 0.0175 * t / t[-1]
        o = np.c_[r * np.cos(t), r * np.sin(t)]
        v = np.vstack([np.c_[o, np.full(30, z)] for z in (-0.021, 0.021)])
        f = [(i, i + 1, 31 + i, 30 + i) for i in range(29)]
        wine = srgb("#5a2630", "cloth_plain")
        p.add(v, f, "cloth_plain", wine, smooth=True)
        p.add(v, [g[::-1] for g in f], "cloth_plain", dim(wine, 0.8), smooth=True)
        p.poly([(0.0225 * math.cos(q), 0.0225 * math.sin(q), 0.0190) for q in np.arange(14) / 14 * 2 * math.pi], "cloth_plain", dim(wine, 0.45))


def chair(a: Asset) -> None:
    """By the window on his side. Both cardigans hang over its back: his under, the elbows patched, hers over it."""
    p = a.near
    with at(p, (-5.50, 1.16, 0), 72):
        seat(p)
        a.solid_box(-0.19, -0.19, 0.19, 0.24, 0.85)
        his_, hers_ = srgb("#87937a", "wool"), srgb("#bd878c", "wool")
        cardigan(p, his_, 0.846, 0.285, 0.0, 4)
        with at(p, (0.012, 0.0, 0.0), roll=2.2):
            cardigan(p, hers_, 0.866, 0.400, 0.013, 9)


def cardigan(p: Mesh, wool: Tint, top: float, low: float, over: float, seed: int) -> None:
    """Hung over the back of that chair by whoever took it off: the rail holds it up in the middle, past its ends the shoulders sag, the hem goes in folds. One sleeve hangs free, the other of the upper one lies on the seat. over: how much thicker, for the one on top."""
    mid = lambda z: 0.205 + (z - top + 0.2) * 0.19
    rows = [(top + 0.026, 0.050, 0.013, 0.0), (top + 0.016, 0.100, 0.018, 0.0), (top - 0.004, 0.150, 0.021, 0.001), (top - 0.036, 0.182, 0.024, 0.002), (top - 0.090, 0.206, 0.026, 0.004), (top - 0.165, 0.213, 0.026, 0.007),
            (top - 0.62 * (top - low), 0.203, 0.027, 0.013), (low + 0.045, 0.194, 0.028, 0.017), (low, 0.186, 0.026, 0.017)]
    garment(p, [(z, w + over, d + over if over else d * 0.72, k if over else k * 0.35, mid(z)) for z, w, d, k in rows], "wool", wool, n=28, fine=2, seed=seed, drapes=6)
    cuff, a, s = dim(wool, 0.84), top - 0.075, 1 if seed % 2 else -1
    free = [(s * (0.165 + over), mid(a), a + 0.012), (s * (0.212 + over), mid(a) - 0.004, a - 0.045), (s * (0.232 + over), mid(a - 0.2) + 0.004, a - 0.215), (s * (0.222 + over), mid(a - 0.4) + 0.026, a - 0.395), (s * (0.228 + over), mid(a - 0.5) + 0.030, a - 0.470)]
    lies = [(-s * (0.165 + over), mid(a), a + 0.012), (-s * (0.205 + over), mid(a) - 0.030, a - 0.060), (-s * (0.196 + over), 0.105, a - 0.215), (-s * 0.150, 0.045, 0.485 + over), (-s * 0.060, -0.020, 0.466 + over), (s * 0.020, -0.052, 0.460 + over)]
    other = [(-x + s * 0.014, y + 0.010, z - 0.012) for x, y, z in free]  # under hers both of his hang
    for k, way in enumerate((free, lies if over else other)):
        sleeve(p, way, [0.026, 0.046, 0.043, 0.038, 0.034, 0.032][: len(way)], "wool", dim(wool, 0.95), seed + k, 12, 3, 0.55, shut=True)
        e = np.array(way[-1]) - way[-2]
        e = e / np.linalg.norm(e)
        sleeve(p, [way[-1] - e * 0.012, way[-1] + e * 0.042], [0.030, 0.027], "wool", cuff, 0, 11, 1, 0.6, shut=True)


def mats(p: Mesh) -> None:
    """A strip on either side, the same, bought together."""
    h = 0.0065
    grey, wine, sand = srgb("#6a6a64", "carpet"), srgb("#6c3a34", "carpet"), srgb("#a8987a", "carpet")
    for x, y0, y1 in ((BED[0] - HALF - 0.36, 2.06, 3.36), (BED[0] + HALF + 0.38, 2.06, 3.36)):
        for d, c in ((0.0, grey), (0.045, wine), (0.065, grey), (0.085, sand)):
            z = h + d * 0.004
            level(p, x - 0.29 + d, y0 + d, x + 0.29 - d, y1 - d, z, "carpet", c)
        lo, hi = np.array([(x - 0.294, y0 - 0.004), (x + 0.294, y0 - 0.004), (x + 0.294, y1 + 0.004), (x - 0.294, y1 + 0.004)]), np.array([(x - 0.29, y0), (x + 0.29, y0), (x + 0.29, y1), (x - 0.29, y1)])
        v = np.vstack([np.c_[lo, np.full(4, 0.0004)], np.c_[hi, np.full(4, h)]])
        p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "carpet", dim(grey, 0.7))




__all__ = ["bedroom"]
