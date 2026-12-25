"""Windows nobody looks through into a real room: cloth with folds and hems, what stands on the sill before it, and the slice of a room that shows where the cloth leaves off.

All of it is cheap (a window in 250 to 700 triangles) and drawn twice: `fine` for close by, coarse for the street, where a thing on a sill is its outline cut from card.
Frames: x along the wall, -y out to the street, z up. Used by House.behind in tools/houses/shell.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import PRINTS, framed
from things import at, ball, dim, disc, glow, quad, star_points

Outline = list[tuple[float, float]]


# --- Cloth

def sheet(m: Mesh, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], us: np.ndarray, vs: np.ndarray, mat: str, tint: Callable[[np.ndarray, np.ndarray], np.ndarray], weave: float = 3.0) -> None:
    """A sheet over uneven steps, coloured corner by corner. The outside is where u crossed with v points."""
    u, v = (q.ravel() for q in np.meshgrid(us, vs))
    p = np.asarray(fn(u, v), float)
    nu, nv = len(us), len(vs)
    q = p.reshape(nv, nu, 3)
    across = np.concatenate([np.zeros((nv, 1)), np.cumsum(np.linalg.norm(np.diff(q, axis=1), axis=-1), axis=1)], 1)
    up = np.concatenate([np.zeros((1, nu)), np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=-1), axis=0)], 0)
    # Every row as long as the middle one: a map that fans out would lie over itself.
    across = np.broadcast_to(across[nv // 2], across.shape)
    uv = np.stack([across.ravel(), np.broadcast_to(up[:, :1], up.shape).ravel()], -1) * weave
    m.add(p, [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)], mat, np.clip(tint(u, v), 0, 1), uv, smooth=True)


def cloth(m: Mesh, fine: bool, x0: float, x1: float, z0: float, z1: float, y: float, tint: Tint, seed: float = 0.0, fold: float = 0.1, deep: float = 0.03, tie: int = 0, hem: Tint | None = None, sag: float = 0.0, mat: str = "curtain",
          hold: float = 0.36, keep: float = 0.62) -> None:
    """Cloth hanging in folds, gathered at the top and wider at the foot, where it is turned up and twice as thick. fold: from one to the next; tie: -1 or 1, held back to that side at `hold` of its height;
    sag: how far the top edge hangs between its nails."""
    w, tall = x1 - x0, z1 - z0
    n = max(2, round(w / fold))
    s = seed * 2.399
    low = min(0.09, tall * 0.12) / tall

    def wave(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        lean = 0.5 * np.sin(u * 7.3 + s) + (0.35 * np.sin(v * 2.1 + s) + 0.8 * (1 - v) * np.sin(u * 4.1 + s * 1.7)) * (0 if tie else 1)
        return 2 * np.pi * u * n + s + lean

    def shape(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        much = deep * (0.72 + 0.28 * np.sin(u * 9 + s)) * np.interp(v, [0, 0.93, 1], [1.12, 0.8, 0.45]) * (0.62 if tie else 1)
        a = wave(u, v)
        x = x0 + u * w + 0.22 * fold * np.cos(a) * np.interp(v, [0, 1], [0.9, 0.35])
        if tie:
            pull = 1 - keep * np.where(v > hold, np.exp(-((np.abs(v - hold) / 0.36) ** 1.7)), 0.55 + 0.45 * np.exp(-(((v - hold) / 0.15) ** 2)))  # it swings in to the band in one long curve, and out again below it
            x = np.where(tie < 0, x0 + (x - x0) * pull, x1 - (x1 - x) * pull)
        z = z0 + tall * v - sag * np.sin(np.pi * np.clip(u, 0, 1)) * v ** 6 + 0.012 * np.sin(u * 5 + s) * (1 - v) ** 4
        return np.stack([x, y - much * (np.sin(a) + 0.22 * np.sin(2 * a + 0.6)), z], -1)

    def shade(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # Light comes through once on a ridge and slantwise, through more of it, in the valleys; the hem and the heading are double.
        k = 0.74 + 0.26 * np.sin(wave(u, v) + 0.5)
        k = k * np.interp(v, [0, low * 0.98, low, 0.93, 1], [0.7, 0.7, 1, 1, 0.6])
        c = np.outer(k, tint[:3])
        if hem:
            c = np.where((v < low * 0.99)[:, None], np.outer(k * 1.3, hem[:3]), c)
        return np.c_[c, np.zeros(len(u))]

    if fine:
        us = np.linspace(0, 1, n * (4 if tie else 5) + 1)
        vs = np.r_[0, low * 0.97, low * 1.03, hold - 0.16, hold - 0.07, hold, hold + 0.07, hold + 0.17, hold + 0.3, 0.83, 0.94, 1] if tie else np.r_[0, low * 0.97, low * 1.03, 0.5, 0.93, 1]
        sheet(m, shape, us, vs, mat, shade)
        if tie:  # the band that holds it
            q = shape(np.linspace(0, 1, 9), np.full(9, hold))
            c, wide = (q[:, 0].min() + q[:, 0].max()) / 2, np.ptp(q[:, 0]) / 2 + 0.006
            e = np.linspace(math.pi, 2 * math.pi, 7)
            m.tube(np.c_[c + wide * np.cos(e), y + (deep * 0.9 + 0.012) * np.sin(e), z0 + tall * hold - 0.012 * np.sin(e) * -1 + 0.012 * np.cos(e) * tie], 0.011, "cloth_plain", 4, dim(tint, 0.9), caps=False)
    else:
        us, vs = np.linspace(0, 1, max(3, min(10, n)) + 1), np.array([0, low * 1.5, hold - 0.13, hold, hold + 0.13, hold + 0.3, 1] if tie else [0, low * 1.5, 1])
        flat = lambda u, v: np.where(np.array([0, 1, 0], bool), y, shape(u, v))
        sheet(m, flat, us, vs, mat, lambda u, v: np.c_[np.outer((0.82 + 0.13 * np.sin(u * max(3, min(10, n)) * np.pi + s)) * np.interp(v, [0, low, low * 1.5, 1], [0.72, 0.72, 1, 0.95]), tint[:3]), u * 0])


def valance(m: Mesh, fine: bool, x0: float, x1: float, z: float, tall: float, y: float, tint: Tint, seed: float = 0, hem: Tint | None = None) -> None:
    """A short gathered frill along the top."""
    n = max(4, round((x1 - x0) / 0.07))
    s = seed * 1.7
    f = lambda u, v: np.stack([x0 + (x1 - x0) * u, y - 0.018 * np.sin(u * n * 2 * np.pi + s) * (1.2 - 0.7 * v), z - tall * (1 - v) + 0.012 * np.abs(np.sin(u * n * np.pi * 0.25 + s)) * (1 - v)], -1)
    dye = lambda u, v: np.c_[np.where((v < 0.2)[:, None] & (hem is not None), np.outer(0.9 + 0 * u, (hem or tint)[:3]), np.outer((0.8 + 0.2 * np.sin(u * n * 2 * np.pi + s + 0.5)) * np.interp(v, [0, 0.85, 1], [1, 1, 0.6]), tint[:3])), u * 0]
    sheet(m, f, np.linspace(0, 1, n * 4 + 1 if fine else 5), np.array([0, 0.19, 0.21, 1.0]) if fine else np.array([0, 1.0]), "curtain", dye)


def slats(m: Mesh, fine: bool, x0: float, x1: float, z0: float, z1: float, y: float, tint: Tint, tilt: float = 62, seed: int = 0, bent: int = 2, lean: float = 0.0, pitch: float = 0.036) -> None:
    """A venetian blind. tilt: 90 is shut, 0 lies flat. Some slats are bent down where somebody always looked out; lean: how much lower its right end hangs."""
    rng = np.random.default_rng(seed)
    n = max(3, round((z1 - z0 - 0.05) / pitch))
    m.box((x0, y - 0.018, z1 - 0.045), (x1, y + 0.02, z1), "trim", tint, skip="k")
    if not fine:  # as seen from the street: a bright sheet with a few darker lines, thinner the further it is open
        k = 0.62 + 0.38 * math.sin(math.radians(tilt))
        rows = max(4, min(14, n // 3))
        for i in range(rows):
            a, b = z0 + (z1 - 0.045 - z0) * i / rows, z0 + (z1 - 0.045 - z0) * (i + 0.8) / rows
            m.poly([(x0, y, a), (x1, y, a), (x1, y, b), (x0, y, b)], "curtain", dim(tint, k))
        return
    mid, r = float(rng.uniform(0.3, 0.7)), math.radians(tilt)
    hit = int(n * rng.uniform(0.42, 0.6))
    dy, dz = math.cos(r) * pitch * 0.58, math.sin(r) * pitch * 0.58
    for i in range(n):
        z = z1 - 0.045 - (z1 - 0.045 - z0) * (i + 0.5) / n
        tip = lean * (i + 1) / n
        near = max(0.0, 1 - abs(i - hit) / (bent + 0.5)) if bent else 0.0
        t = dim(tint, float(rng.uniform(0.9, 1.05)))
        if near:  # pushed apart by two fingers: a kink, not a bow
            xs = [x0, x0 + (x1 - x0) * (mid - 0.1), x0 + (x1 - x0) * mid, x0 + (x1 - x0) * (mid + 0.08), x1]
            drop = [0, 0.004, (0.03 if i >= hit else -0.022) * near, 0.004, 0]
        else:
            xs, drop = [x0, x1], [0, 0]
        v = []
        for x, d in zip(xs, drop):
            zz = z - d - tip * (x - x0) / (x1 - x0)
            v += [(x, y - dy, zz - dz), (x, y + dy, zz + dz)]
        k = len(xs)
        m.add(np.array(v), [(j * 2, j * 2 + 2, j * 2 + 3, j * 2 + 1) for j in range(k - 1)], "curtain", t)
    for x in (x0 + 0.12, x1 - 0.12):  # its tapes
        m.poly([(x - 0.008, y - 0.021, z0), (x + 0.008, y - 0.021, z0 - lean * 0.5), (x + 0.008, y - 0.021, z1), (x - 0.008, y - 0.021, z1)], "cloth_plain", dim(tint, 0.8))
    m.tube([(x1 - 0.05, y - 0.022, z1 - 0.04), (x1 - 0.055, y - 0.022, z0 + (z1 - z0) * 0.35)], 0.0025, "plastic", 3, caps=False)
    m.box((x0, y - 0.012, z0 - 0.012 - lean), (x1, y + 0.012, z0 + 0.004 - lean), "trim", tint, skip="k")


def roller(m: Mesh, fine: bool, x0: float, x1: float, z: float, z1: float, y: float, tint: Tint, lean: float = 0.008) -> None:
    """A paper shade on its roller, not quite straight, a scalloped edge with a ring to pull it by."""
    if not fine:
        m.poly([(x0, y, z), (x1, y, z), (x1, y, z1), (x0, y, z1)], "curtain", tint)
        return
    m.tube([(x0, y + 0.012, z1 - 0.012), (x1, y + 0.012, z1 - 0.012)], 0.014, "curtain", 6, tint, caps=False)
    f = lambda u, v: np.stack([x0 + (x1 - x0) * u, y - 0.006 * np.sin(u * 8 + v * 3) * (1 - v) - 0.008 * np.sin(np.pi * u) * (1 - v), z + (z1 - z) * v + lean * (u - 0.5) * (1 - v)], -1)
    dye = lambda u, v: np.c_[np.outer(np.interp(v, [0, 0.06, 0.07, 1], [0.7, 0.7, 1, 0.95]) * (0.96 + 0.05 * np.sin(u * 13 + v * 7)), tint[:3]), u * 0]
    sheet(m, f, np.linspace(0, 1, 7), np.array([0, 0.055, 0.075, 0.5, 1]), "curtain", dye)
    k = max(3, round((x1 - x0) / 0.14))
    for i in range(k):
        a, b = x0 + (x1 - x0) * i / k, x0 + (x1 - x0) * (i + 1) / k
        zz = z + lean * ((i + 0.5) / k - 0.5)
        m.poly([(a, y, zz), (a + (b - a) * 0.25, y, zz - 0.02), ((a + b) / 2, y, zz - 0.028), (a + (b - a) * 0.75, y, zz - 0.02), (b, y, zz)], "curtain", dim(tint, 0.72))
    xm = (x0 + x1) / 2
    m.tube([(xm, y - 0.004, z - 0.02), (xm, y - 0.004, z - 0.075)], 0.002, "cloth_plain", 3, caps=False)
    m.tube([(xm + 0.013 * math.cos(q), y - 0.004, z - 0.088 + 0.013 * math.sin(q)) for q in np.linspace(0, 2 * np.pi, 7)], 0.0028, "plastic", 3, srgb("#e8e0c8", "plastic"), caps=False)


# --- What stands on the sill, a hand deep. Origin on the sill, middle of its foot. Dark against the light behind it, so its outline is what counts.

def card(m: Mesh, outline: Outline, tint: Tint, mat: str = "paint", y: float = 0.0) -> None:
    m.poly([(x, y, z) for x, z in outline], mat, tint)


CAT: Outline = [(-0.085, 0), (0.085, 0), (0.1, 0.05), (0.085, 0.13), (0.05, 0.2), (0.052, 0.27), (0.045, 0.325), (0.025, 0.295), (-0.015, 0.295), (-0.036, 0.325), (-0.042, 0.27), (-0.045, 0.21), (-0.08, 0.12)]
PLANT: Outline = [(-0.05, 0), (0.05, 0), (0.065, 0.1), (0.17, 0.12), (0.12, 0.2), (0.19, 0.27), (0.08, 0.3), (0.06, 0.4), (-0.02, 0.33), (-0.1, 0.38), (-0.1, 0.27), (-0.19, 0.24), (-0.11, 0.17), (-0.17, 0.1), (-0.065, 0.1)]
FIR: Outline = [(-0.02, 0), (0.02, 0), (0.02, 0.06), (0.13, 0.06), (0.08, 0.17), (0.1, 0.17), (0.055, 0.28), (0.07, 0.28), (0, 0.45), (-0.07, 0.28), (-0.055, 0.28), (-0.1, 0.17), (-0.08, 0.17), (-0.13, 0.06), (-0.02, 0.06)]


def cat(m: Mesh, fine: bool, seed: int, tint: Tint = (0.07, 0.055, 0.045, 0)) -> None:
    """Sitting with its back to the room, looking out at whoever stands there."""
    if not fine:
        return card(m, CAT, tint, "wool")
    white = dim(tint, 2.4)
    with at(m, scale=(1, 0.62, 1)):  # haunches, a back that narrows toward the shoulders
        m.lathe([(0.082, 0.0), (0.104, 0.02), (0.108, 0.055), (0.094, 0.11), (0.069, 0.165), (0.054, 0.205), (0.046, 0.23), (0.0005, 0.25)], "wool", 14, tint=tint)
    m.poly([(0.0, -0.047, 0.2), (-0.022, -0.049, 0.18), (-0.014, -0.0575, 0.13), (0.0, -0.06, 0.115), (0.016, -0.0575, 0.13), (0.023, -0.049, 0.18)], "wool", white)
    with at(m, (0.004, -0.025, 0.262), roll=5):
        ball(m, (0, 0, 0), 0.05, "wool", tint, 13, 8, 0.86)
        for s in (-1, 1):
            ball(m, (s * 0.0095, -0.042, -0.014), 0.0135, "wool", white, 7, 4, 0.8)
            v = np.array([(s * 0.046, -0.002, 0.018), (s * 0.012, -0.01, 0.038), (s * 0.028, 0.012, 0.03), (s * 0.038, -0.002, 0.077)])  # an ear, hollow in front
            m.add(v, [f[::s] for f in ((0, 1, 3), (1, 2, 3), (2, 0, 3))], "wool", tint)
            m.poly([(s * 0.0415, -0.0068, 0.027), (s * 0.018, -0.0108, 0.0405), (s * 0.036, -0.0058, 0.066)][::s], "wool", dim(tint, 1.9))
            m.add(np.vstack([[(s * 0.0195, -0.0492, 0.008)], [(s * 0.0195 + 0.0088 * math.cos(q), -0.0462 + 0.002 * abs(math.cos(q)), 0.008 + 0.0068 * math.sin(q)) for q in np.arange(10) * math.pi / 5]]), [(0, 1 + i, 1 + (i + 1) % 10) for i in range(10)], "glaze", srgb("#a8b040", "glaze"), smooth=True)
            m.poly([(s * 0.0195, -0.0498, 0.0015), (s * 0.0195 + 0.0019, -0.0497, 0.008), (s * 0.0195, -0.0498, 0.0145), (s * 0.0195 - 0.0019, -0.0497, 0.008)], "plastic", (0.02, 0.02, 0.02, 0))
            for i in range(3):  # whiskers
                m.tube([(s * 0.014, -0.053, -0.012 - 0.003 * i), (s * 0.055, -0.056, -0.006 - 0.009 * i)], 0.0004, "plastic", 3, (0.7, 0.68, 0.62, 0), caps=False)
        m.poly([(-0.0042, -0.0562, -0.0065), (0.0, -0.0566, -0.0115), (0.0042, -0.0562, -0.0065)], "paint", srgb("#b06a68"))
    for s in (-1, 1):  # forepaws
        m.tube([(s * 0.03, -0.034, 0.18), (s * 0.028, -0.052, 0.12), (s * 0.026, -0.064, 0.05), (s * 0.027, -0.067, 0.014)], [0.024, 0.021, 0.0155, 0.0165], "wool", 8, tint, caps=False)
        ball(m, (s * 0.027, -0.076, 0.0105), 0.0165, "wool", white if s > 0 else tint, 8, 4, 0.66)
        ball(m, (s * 0.07, -0.035, 0.02), 0.03, "wool", tint, 9, 5, 0.75)
    t = np.linspace(0, 1, 8)
    m.tube(np.c_[0.075 + 0.115 * np.sin(t * 2.2), 0.03 - 0.1 * t, 0.018 + 0.004 * np.sin(t * 6)], np.interp(t, [0, 0.8, 1], [0.018, 0.0145, 0.008]), "wool", 8, tint)


def disc_(m: Mesh, x: float, y: float, z: float, r: float, mat: str, tint: Tint, sides: int = 6) -> None:
    m.poly([(x + r * math.cos(t), y, z + r * math.sin(t)) for t in np.arange(sides) / sides * 2 * math.pi], mat, tint)


def leaf(m: Mesh, p: np.ndarray, way: np.ndarray, long: float, wide: float, sag: float, tint: Tint) -> None:
    """Folded along its middle, seen from both sides."""
    way = way / np.linalg.norm(way)
    side = np.cross(way, (0.0, 0.6, 0.8))
    side /= max(np.linalg.norm(side), 1e-6)
    a, b = p + way * long * 0.5 + (0, 0, 0.1 * long), p + way * long - (0, 0, sag * long)
    q = np.array([p, a - side * wide / 2, b, a + side * wide / 2])
    m.add(q, [(0, 1, 2, 3), (3, 2, 1, 0)], "paint", np.array([dim(tint, 0.6), tint, dim(tint, 1.2), tint]), smooth=True)


def plant(m: Mesh, fine: bool, seed: int, kind: str = "") -> None:
    """kind: poinsettia, spider (long blades over the pot's edge), violet, rubber (tall, broad leaves), cactus, amaryllis (one tall stem, three red trumpets)."""
    rng = np.random.default_rng(seed)
    kind = kind or ("poinsettia", "spider", "rubber", "violet", "amaryllis", "cactus")[seed % 6]
    green = srgb("#2c4c28")
    if not fine:
        k = {"rubber": 1.35, "violet": 0.62, "cactus": 0.6, "amaryllis": 1.2}.get(kind, 1.0)
        return card(m, [(x * min(k, 1.05), z * k) for x, z in PLANT], dim(green, 0.8))
    pot = (srgb("#8a4a30"), srgb("#c8bca0"), srgb("#2f4f74"), srgb("#a8262a"))[seed % 4]
    m.lathe([(0.045, 0), (0.062, 0.085), (0.068, 0.087), (0.068, 0.1), (0.056, 0.1)], "paint", 8, tint=pot)
    disc(m, (0, 0, 0.094), 0.058, "paint", srgb("#1e140e"), 7)
    top = np.array([0, 0, 0.095])
    flat = np.array([1.0, 0.42, 1.0])  # between glass and cloth there is little room
    if kind == "poinsettia":
        for h in range(4):
            c = np.array([(-0.07, 0.06, 0.0, 0.03)[h], 0, (0.24, 0.26, 0.33, 0.2)[h]])
            m.tube([top, c], 0.004, "paint", 3, green, caps=False)
            for i in range(5):
                t = i * 1.257 + h
                leaf(m, c, np.array([math.cos(t), math.sin(t) * 0.6 - 0.3, 0.25]) * flat, 0.085, 0.045, 0.2, srgb("#a8161a"))
            for i in range(2):
                leaf(m, c - (0, 0, 0.06), np.array([math.cos(i * 3.1 + h), -0.2, 0.0]), 0.11, 0.05, 0.35, green)
    elif kind == "spider":
        for i in range(16):
            q = rng.uniform(-1.4, 1.4)
            leaf(m, top, np.array([math.sin(q), rng.uniform(-0.5, 0.2), rng.uniform(0.5, 1.3)]) * flat, rng.uniform(0.16, 0.3), 0.017, rng.uniform(0.3, 0.8), dim(srgb("#6a8a48"), rng.uniform(0.7, 1.2)))
    elif kind == "violet":
        for i in range(9):
            q = i * 2.4
            leaf(m, top, np.array([math.cos(q), math.sin(q), 0.35]) * flat, 0.085, 0.05, 0.3, dim(green, rng.uniform(0.8, 1.2)))
        for i in range(6):
            ball(m, top + (rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.01), rng.uniform(0.04, 0.075)), 0.012, "paint", srgb("#6a4a9a"), 5, 2)
    elif kind == "rubber":
        m.tube([top, (0.01, 0, 0.28), (-0.01, 0, 0.5)], [0.007, 0.005, 0.003], "paint", 4, srgb("#4a3a28"), caps=False)
        for i in range(9):
            z = 0.14 + i * 0.042
            q = i * 2.6
            leaf(m, np.array([0, 0, z]), np.array([math.cos(q), -0.15, 0.55]) * flat, 0.17 - 0.006 * i, 0.075, 0.25, dim(green, rng.uniform(0.6, 1.0)))
    elif kind == "amaryllis":
        m.tube([top, (0.012, 0, 0.42)], [0.009, 0.007], "paint", 5, srgb("#5a7a40"), caps=False)
        for s in (-1, 1):
            leaf(m, top, np.array([s, 0, 1.6]) * flat, 0.32, 0.03, 0.5, srgb("#4a6a38"))
        for k, w in enumerate(((-1, -0.3, 0.2), (1, -0.4, 0.3), (0.1, -1, 0.5))):
            for i in range(4):
                q = i * 1.57 + k
                leaf(m, np.array([0.012, 0, 0.42]), np.array(w) * flat + 0.55 * np.array([0.3 * math.cos(q), 0.2, math.sin(q)]), 0.1, 0.045, 0.1, srgb("#b02018"))
    else:
        for dx, r, tall in ((0, 0.036, 0.17), (-0.03, 0.02, 0.09), (0.034, 0.018, 0.07)):
            m.lathe([(r * 0.8, 0), (r, tall * 0.4), (r * 0.9, tall * 0.8), (0.001, tall)], "paint", 7, (dx, 0, 0.09), srgb("#4a6a40"))


def fir(m: Mesh, fine: bool, seed: int, a: Asset | None = None, string: int = 0) -> None:
    """A tree a foot and a half high, bottle-brush needles, its own six bulbs."""
    green = srgb("#1e3a22")
    if not fine:
        return card(m, FIR, green)
    m.lathe([(0.045, 0), (0.045, 0.045), (0.012, 0.05), (0.01, 0.09)], "paint", 7, tint=srgb("#8c1a1c"))
    for i in range(6):
        z, r = 0.07 + 0.062 * i, 0.135 - 0.02 * i
        n = 9
        ang = np.arange(n * 2) / (n * 2) * 2 * math.pi + i
        rr = np.where(np.arange(n * 2) % 2, r, r * 0.68)
        v = np.c_[rr * np.cos(ang), rr * np.sin(ang) * 0.6, z - 0.018 * (np.arange(n * 2) % 2)]
        m.add(np.vstack([v, [(0, 0, z + 0.085)]]), [(k, (k + 1) % (n * 2), n * 2) for k in range(n * 2)], "needles", np.vstack([np.tile(dim(PLAIN, 1.0), (n * 2, 1)), [dim(PLAIN, 0.5)]]))
    m.poly([(x, 0, 0.462 + z) for x, z in star_points(0.026)], "chrome", srgb("#c8a040", "chrome"))
    if a:
        for i in range(8):
            q, z = i * 2.4 + seed, 0.08 + 0.043 * i
            r = 0.125 - 0.014 * i
            a.bulb("mini", ("red", "amber", "green", "blue", "pink")[(i + seed) % 5], (r * math.cos(q), -abs(r * math.sin(q)) * 0.6, z), (0.2, -0.7, 0.3), string=string)


def stack(m: Mesh, fine: bool, seed: int, n: int = 5) -> None:
    """Books lying on each other, the last one open on its face on top."""
    rng = np.random.default_rng(seed)
    z = 0.0
    dyes = ("#5a2420", "#23384f", "#7a6a48", "#2e4632", "#8a7a5c", "#9a4030")
    for i in range(n if fine else 3):
        h, w = float(rng.uniform(0.02, 0.045)) * (1 if fine else 1.7), float(rng.uniform(0.17, 0.24))
        with at(m, (float(rng.uniform(-0.015, 0.015)), 0, z), float(rng.uniform(-9, 9)) if fine else 0):
            m.box((-w / 2, -0.06, 0), (w / 2, 0.055, h - 0.001), "paper", srgb(dyes[int(rng.integers(6))], "paper"), skip="b" if fine else "bkt")
            if fine:
                quad(m, -w / 2 + 0.02, h * 0.3, -w / 2 + 0.035, h * 0.7, "paper", srgb("#b89a50", "paper"), -0.061)
                quad(m, w * 0.05, h * 0.35, w * 0.38, h * 0.62, "paper", srgb("#b89a50", "paper"), -0.061)
        z += h
    if fine:
        for s in (-1, 1):
            m.poly([(0, -0.055, z + 0.035), (0, 0.05, z + 0.035), (s * 0.09, 0.05, z), (s * 0.09, -0.055, z)][::-s], "paper", srgb("#8a2a28", "paper"))


def bear(m: Mesh, fine: bool, seed: int) -> None:
    t = (srgb("#6a4526", "wool"), srgb("#a8906a", "wool"), srgb("#4a3020", "wool"))[seed % 3]
    if not fine:
        return card(m, [(-0.09, 0), (0.09, 0), (0.1, 0.06), (0.065, 0.12), (0.09, 0.15), (0.06, 0.2), (0.07, 0.25), (0.045, 0.29), (0, 0.3), (-0.045, 0.29), (-0.07, 0.25), (-0.06, 0.2), (-0.09, 0.15), (-0.065, 0.12), (-0.1, 0.06)], t, "wool")
    with at(m, scale=(1, 0.75, 1)):
        ball(m, (0, 0, 0.085), 0.078, "wool", t, 7, 4, 1.1)
        ball(m, (0, -0.01, 0.215), 0.06, "wool", t, 7, 4)
        ball(m, (0, -0.062, 0.202), 0.026, "wool", dim(t, 1.7), 5, 3)
        ball(m, (0, -0.088, 0.21), 0.008, "plastic", srgb("#101010", "plastic"), 4, 2)
        for s in (-1, 1):
            ball(m, (s * 0.048, 0, 0.263), 0.022, "wool", t, 5, 3)
            ball(m, (s * 0.022, -0.064, 0.232), 0.006, "plastic", srgb("#0a0a0a", "plastic"), 4, 2)
            m.tube([(s * 0.06, 0, 0.135), (s * 0.095, -0.04, 0.08)], [0.026, 0.021], "wool", 5, t)
            m.tube([(s * 0.045, -0.03, 0.03), (s * 0.075, -0.12, 0.03)], [0.034, 0.03], "wool", 5, t)


def jars(m: Mesh, fine: bool, seed: int) -> None:
    """What collects over a sink or in a bathroom: bottles, a jar, a glass with brushes."""
    rng = np.random.default_rng(seed)
    x = -0.19
    for i in range(6 if fine else 4):
        r, tall = float(rng.uniform(0.017, 0.032)), float(rng.uniform(0.09, 0.21))
        t = srgb(("#5a7a48", "#c8a048", "#8a2a28", "#48708a", "#d0c8b0", "#6a4a2a")[int(rng.integers(6))])
        x += r
        neck = r * float(rng.choice([0.35, 0.95]))
        if fine:
            m.lathe([(r, 0), (r, tall * 0.68), (neck, tall * 0.82), (neck, tall), (0.001, tall)], "paint", 7, (x, 0, 0), t)
        else:
            card(m, [(x - r, 0), (x + r, 0), (x + r, tall * 0.68), (x + neck, tall * 0.82), (x + neck, tall), (x - neck, tall), (x - neck, tall * 0.82), (x - r, tall * 0.68)], t)
        x += r + float(rng.uniform(0.006, 0.05))


def globe(m: Mesh, fine: bool, seed: int) -> None:
    """A snow globe with a house in it, and the tin soldier beside it who has fallen over."""
    if not fine:
        return card(m, [(-0.05, 0), (0.05, 0), (0.045, 0.035), (0.055, 0.08), (0.03, 0.12), (-0.03, 0.12), (-0.055, 0.08), (-0.045, 0.035)], srgb("#8a9aa8"))
    m.lathe([(0.052, 0), (0.05, 0.03), (0.04, 0.036)], "walnut", 9)
    disc(m, (0, 0, 0.037), 0.044, "snow", (0.5, 0.5, 0.5, 0), 9)
    m.box((-0.016, -0.012, 0.037), (0.016, 0.012, 0.062), "paint", srgb("#8a3a28"), skip="b")
    m.poly([(-0.02, -0.013, 0.062), (0.02, -0.013, 0.062), (0, -0.013, 0.08)], "snow")
    for q in np.arange(7) / 7 * 2 * math.pi:  # clear glass: a few bright lines
        arc = [(0.055 * math.sin(t) * math.cos(q), 0.055 * math.sin(t) * math.sin(q), 0.08 - 0.055 * math.cos(t)) for t in np.linspace(0.75, math.pi, 6)]
        m.tube(arc, 0.0011, "chrome", 3, caps=False)
    with at(m, (0.13, 0, 0.012), roll=84):
        m.lathe([(0.012, 0), (0.012, 0.05), (0.016, 0.055), (0.012, 0.09)], "paint", 5, tint=srgb("#a8262a"))
        m.lathe([(0.01, 0.09), (0.011, 0.105), (0.013, 0.106), (0.013, 0.135)], "paint", 5, tint=srgb("#17171a"))


def ship(m: Mesh, fine: bool, seed: int) -> None:
    """A model under sail, glued by somebody who had the patience."""
    wood, sail = srgb("#4a2a1a"), srgb("#d8ccb0", "cloth_plain")
    hull = [(-0.14, 0.05), (-0.11, 0.02), (0.1, 0.02), (0.15, 0.06), (0.13, 0.062), (-0.12, 0.058)]
    card(m, hull, wood, y=-0.012)
    if fine:
        m.box((-0.09, -0.03, 0), (0.08, 0.03, 0.012), "walnut", skip="b")
        for x in (-0.06, 0.05):
            m.box((x - 0.005, -0.01, 0.012), (x + 0.005, 0.01, 0.024), "walnut", skip="bt")
        m.tube([(0.13, 0, 0.062), (0.2, 0, 0.095)], 0.0022, "walnut", 3, caps=False)
    for x, tall in ((-0.07, 0.2), (0.0, 0.26), (0.07, 0.21)):
        m.box((x - 0.002, -0.002, 0.05), (x + 0.002, 0.002, 0.05 + tall), "walnut", skip="bk")
        for k in range(3 if fine else 1):
            a, b = (0.03 + k * 0.066, 0.088 + k * 0.066) if fine else (0.03, tall * 0.92)
            w = 0.036 - 0.006 * k
            if b < tall:
                m.poly([(x - w, -0.012, 0.05 + a), (x + w, -0.012, 0.05 + a), (x + w * 0.85, -0.004, 0.05 + b), (x - w * 0.85, -0.004, 0.05 + b)], "cloth_plain", sail)


def clock(m: Mesh, fine: bool, seed: int) -> None:
    """An alarm clock with two bells."""
    red = srgb("#8a2220")
    disc_(m, 0, -0.022, 0.075, 0.06, "paint", red, 20 if fine else 8)
    disc_(m, 0, -0.0235, 0.075, 0.051, "trim", PLAIN, 18 if fine else 8)
    if not fine:
        return
    with at(m, (0, 0.02, 0.075), pitch=90):
        m.lathe([(0.052, 0), (0.06, 0.012), (0.06, 0.04)], "paint", 18, tint=red)
    for a, long in ((2.1 + seed, 0.028), (0.4 + seed * 1.7, 0.04)):
        m.poly([(0.003 * math.sin(a), -0.0245, 0.075 - 0.003 * math.cos(a)), (long * math.cos(a), -0.0245, 0.075 + long * math.sin(a)), (-0.003 * math.sin(a), -0.0245, 0.075 + 0.003 * math.cos(a))], "plastic", (0.03, 0.03, 0.03, 0))
    for s in (-1, 1):
        ball(m, (s * 0.032, 0, 0.142), 0.021, "chrome", PLAIN, 10, 5, 0.7)
        m.tube([(s * 0.03, 0, 0.025), (s * 0.045, 0, 0)], 0.005, "chrome", 4, caps=False)


def vase(m: Mesh, fine: bool, seed: int) -> None:
    """Holly twigs in a jug."""
    rng = np.random.default_rng(seed)
    if not fine:
        return card(m, [(-0.04, 0), (0.04, 0), (0.05, 0.08), (0.025, 0.15), (0.14, 0.33), (0.03, 0.27), (0.02, 0.42), (-0.03, 0.28), (-0.13, 0.36), (-0.025, 0.15), (-0.05, 0.08)], srgb("#3a4a38"))
    m.lathe([(0.036, 0), (0.052, 0.05), (0.048, 0.09), (0.024, 0.13), (0.03, 0.155)], "paint", 14, tint=(srgb("#d0c8b0"), srgb("#48708a"))[seed % 2])
    for i in range(6):
        way = np.array([(-0.5, -0.28, -0.05, 0.12, 0.34, 0.55)[i], rng.uniform(-0.12, 0.12), 1.0])
        long = float(rng.uniform(0.18, 0.3))
        tip = np.array([0, 0, 0.14]) + way * long
        m.tube([(0, 0, 0.12), tip], 0.0025, "paint", 3, srgb("#3a2a1c"), caps=False)
        for k in range(4):
            p = np.array([0, 0, 0.14]) + way * long * (0.45 + 0.17 * k)
            leaf(m, p, np.array([(-1) ** k, -0.4, 0.5]), 0.05, 0.026, 0.1, srgb("#28482a"))
            if k % 2:
                ball(m, p + (0.008, -0.012, 0), 0.008, "paint", srgb("#b01c1c"), 4, 2)


def radio(m: Mesh, fine: bool, seed: int) -> None:
    body = (srgb("#c8bca0", "plastic"), srgb("#5a2a20", "plastic"), srgb("#2f4f44", "plastic"))[seed % 3]
    m.box((-0.14, -0.045, 0), (0.14, 0.04, 0.16), "plastic", body, skip="bk")
    if fine:
        disc_(m, -0.07, -0.0465, 0.08, 0.056, "cloth_plain", srgb("#3a3028", "cloth_plain"), 18)
        quad(m, 0.005, 0.09, 0.125, 0.135, "lit", glow("#ffb050", 0.7), -0.0465)
        for x in (0.04, 0.095):
            disc_(m, x, -0.048, 0.045, 0.018, "chrome", srgb("#b08a40", "chrome"), 12)
        m.tube([(0.12, 0.02, 0.16), (0.2, 0.02, 0.42)], 0.002, "chrome", 3, caps=False)


def bowl(m: Mesh, fine: bool, seed: int) -> None:
    """A goldfish, awake."""
    if not fine:
        return card(m, [(-0.05, 0), (0.05, 0), (0.09, 0.05), (0.09, 0.1), (0.06, 0.15), (-0.06, 0.15), (-0.09, 0.1), (-0.09, 0.05)], srgb("#5a7a80"))
    m.lathe([(0.05, 0.004), (0.082, 0.035), (0.05, 0.03), (0.001, 0.032)], "paint", 16, tint=srgb("#8a7a5a"))
    for q in np.arange(9) / 9 * 2 * math.pi:
        m.tube([(r * math.cos(q), r * math.sin(q) * 0.75, z) for r, z in ((0.05, 0), (0.088, 0.04), (0.094, 0.08), (0.08, 0.125), (0.062, 0.145))], 0.0012, "chrome", 3, caps=False)
    m.lathe([(0.062, 0.143), (0.066, 0.147)], "chrome", 20)
    for z in (0.118,):
        m.lathe([(0.082, z), (0.0815, z + 0.002)], "chrome", 20, tint=(0.4, 0.45, 0.5, 0))
    with at(m, (0.02, -0.02, 0.078), 14):
        ball(m, (0, 0, 0), 0.017, "paint", srgb("#d0601c"), 9, 6, 0.75)
        for s in (1, -1):
            m.poly([(-0.012, 0, 0), (-0.045, 0, 0.018), (-0.038, 0, 0), (-0.045, 0, -0.018)][::s], "paint", srgb("#d0601c"))


def phone(m: Mesh, fine: bool, seed: int) -> None:
    """The telephone, receiver on, pulled as close to the window as its cord goes."""
    t = srgb("#17171a", "plastic") if seed % 2 else srgb("#a8906a", "plastic")
    m.poly([(-0.09, -0.05, 0), (0.09, -0.05, 0), (0.065, 0.02, 0.075), (-0.065, 0.02, 0.075)], "plastic", t)
    if fine:
        for s in (-1, 1):
            m.poly([(s * 0.09, -0.05, 0), (s * 0.09, 0.05, 0), (s * 0.065, 0.03, 0.075), (s * 0.065, 0.02, 0.075)][::s], "plastic", dim(t, 0.8))
        with at(m, (0, -0.018, 0.036), pitch=43):
            disc(m, (0, 0, 0.004), 0.036, "plastic", dim(t, 2.2), 12)
            for i in range(9):
                q = i * 0.6 + 0.4
                disc(m, (0.026 * math.cos(q), 0.026 * math.sin(q), 0.0055), 0.0052, "paper", (0.9, 0.87, 0.8, 0), 5)
    m.tube([(-0.1, 0.02, 0.085), (-0.075, 0.02, 0.105), (0.075, 0.02, 0.105), (0.1, 0.02, 0.085)], [0.024, 0.015, 0.015, 0.024], "plastic", 7 if fine else 4, t)


def frame(m: Mesh, fine: bool, seed: int) -> None:
    """Photographs standing with their backs to the street: easel legs and brown card. Whoever lives here looks at them from the other side."""
    for x, w, h in ((-0.12, 0.12, 0.17), (0.03, 0.09, 0.12), (0.14, 0.1, 0.15)):
        with at(m, (x, 0, 0), 6 * math.sin(x * 40 + seed), pitch=8):
            quad(m, -w / 2, 0, w / 2, h, "paper", srgb("#4a3420", "paper"))
            if fine:
                m.box((-w / 2 - 0.006, -0.003, 0), (-w / 2, 0.006, h), "metal", srgb("#a8843c", "metal"), skip="b")
                m.box((w / 2, -0.003, 0), (w / 2 + 0.006, 0.006, h), "metal", srgb("#a8843c", "metal"), skip="b")
                m.poly([(-0.014, -0.035, 0), (0.014, -0.035, 0), (0.007, -0.001, h * 0.7), (-0.007, -0.001, h * 0.7)], "paper", srgb("#33241a", "paper"))


ON_SILL: dict[str, Callable] = {"cat": cat, "books": stack, "bear": bear, "jars": jars, "globe": globe, "ship": ship, "clock": clock, "vase": vase, "radio": radio, "bowl": bowl, "phone": phone, "frames": frame}
PLANTS = ("poinsettia", "spider", "violet", "rubber", "cactus", "amaryllis")


def stand(a: Asset, m: Mesh, fine: bool, what: str, seed: int, string: Callable[[], int]) -> None:
    """One thing, by name, at the origin: a key of ON_SILL, a name of PLANTS, or tree."""
    if what in PLANTS:
        plant(m, fine, seed, what)
    elif what == "tree":
        fir(m, fine, seed, a if fine else None, string() if fine else 0)
    else:
        ON_SILL[what](m, fine, seed)


# --- The slice of a room behind the cloth

def lampshade(m: Mesh, fine: bool, much: float, tall: float = 0.2, r: float = 0.13, foot: float = 0.24, hue: str = "#ffb860", pot: Tint | None = None) -> None:
    """Middle of the shade at the origin, foot below it. Hot where its bulb is, a little below the middle, and redder toward its rims."""
    n = 16 if fine else 6
    a = np.arange(n + 1) / n * 2 * math.pi
    v, t = [], []
    c = np.array(glow(hue, 1)[:3])
    for s, e in ((-0.5, 0.62), (-0.3, 0.92), (-0.08, 1.15), (0.2, 0.88), (0.5, 0.48)) if fine else ((-0.5, 0.8), (0.5, 0.7)):
        rr = r * (0.8 - 0.4 * s)
        k = min(1.0, e)
        v.append(np.c_[rr * np.cos(a), rr * np.sin(a), np.full(n + 1, s * tall)])
        t.append(np.c_[np.tile(c * [1, 0.82 + 0.18 * k, 0.55 + 0.45 * k], (n + 1, 1)), np.clip(much * e * (1 + (0.09 * np.cos(a * n / 2) if fine else 0 * a)) / 8, 0, 1)])
    k = n + 1
    m.add(np.vstack(v), [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(v) - 1) for i in range(n)], "lit", np.vstack(t), smooth=True)
    if foot > 0.36:  # no lamp is that tall: it stands on a small round table, of which one sees the top and the post
        z, low = -tall / 2 - 0.3, -tall / 2 - foot
        m.lathe([(0.012, low), (0.022, low + (z - low) * 0.5), (0.03, z - 0.04), (0.115, z - 0.022), (0.125, z - 0.016), (0.125, z - 0.004), (0.118, z), (0.0005, z)] if fine else [(0.02, low), (0.125, z - 0.02), (0.0005, z)], "walnut", 14 if fine else 5, tint=(0.62, 0.5, 0.42, 0))
        foot = 0.3
    if foot:
        z0, z1 = -tall / 2 - foot, -tall / 2 + 0.02
        at_ = lambda q: z0 + (z1 - z0) * q
        if foot > 0.2:  # a jar, and a neck of brass over it
            prof = [(0.05, z0), (0.052, z0 + 0.012), (0.04, z0 + 0.02), (0.068, at_(0.26)), (0.074, at_(0.42)), (0.058, at_(0.6)), (0.024, at_(0.74)), (0.011, at_(0.8)), (0.009, z1)]
        else:
            prof = [(0.05, z0), (0.05, z0 + 0.01), (0.018, z0 + 0.022), (0.03, at_(0.45)), (0.012, at_(0.75)), (0.009, z1)]
        m.lathe(prof if fine else prof[::3], "glaze", 10 if fine else 4, tint=pot or srgb("#8a6a40", "glaze"))


def slice_of(m: Mesh, fine: bool, what: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, seed: int, tint: Tint) -> None:
    """Furnishes the shallow box between x0 and x1, back wall at y1, from a little below the sill z0 up to its ceiling z1. what: see SLICES."""
    rng = np.random.default_rng(seed)
    w, side = x1 - x0, -1 if seed % 2 else 1
    edge = x0 if side < 0 else x1
    wood = (0.42, 0.33, 0.26, 0)

    if what == "gallery" and m.__dict__.get("house") == "dinner" and z0 < 2.5:
        return parlour(m, fine, x0, x1, y1, z0, z1)

    def hung(x: float, z: float, wide: float, i: int, frame: str = "walnut") -> None:
        """One of the prints on the back wall, and from afar its paper in its frame."""
        name = HUNG[(seed + i) % len(HUNG)]
        k = min(1.0, PRINTS[name].aspect)
        with at(m, (x, y1 - 0.002, z)):
            if fine:
                framed(m, "prints", name, wide * (0.72 + 0.28 * k), None, frame, srgb("#a8843c", "metal") if frame == "metal" else PLAIN, 0.018)
            else:
                e = wide * (0.36 + 0.14 * k)
                quad(m, -e, -e / PRINTS[name].aspect, e, e / PRINTS[name].aspect, "paper", srgb("#8a7a5c", "paper"), -0.012)

    if what in ("wardrobe", "bedroom"):
        a, b = sorted((edge, edge - side * min(0.62, w * 0.42)))
        m.box((a, y1 - 0.42, z0 - 0.3), (b, y1, min(z1 - 0.12, z0 + 1.25)), "oak", wood, skip="kb")
        if fine:
            xm, yy, top = (a + b) / 2, y1 - 0.421, min(z1 - 0.12, z0 + 1.25)
            quad(m, xm - 0.004, z0 - 0.3, xm + 0.004, top - 0.03, "paint", (0.05, 0.035, 0.03, 0), yy)
            for s in (-1, 1):
                quad(m, xm + s * (b - a) / 4 - (b - a) * 0.17, z0 + 0.1, xm + s * (b - a) / 4 + (b - a) * 0.17, top - 0.12, "oak", dim(wood, 0.7), yy)
                ball(m, (xm + s * 0.03, yy - 0.012, z0 + 0.35), 0.012, "chrome", srgb("#b08a40", "chrome"), 5, 3)
            # a suitcase and a hatbox up there
            m.box((a + 0.04, y1 - 0.36, top), (a + (b - a) * 0.7, y1 - 0.06, top + 0.09), "plastic", srgb("#5a3a28", "plastic"), skip="b")
            with at(m, (xm, y1 - 0.44, z0 + 0.95)):  # a shirt on its hanger, on the door
                m.poly([(-0.16, 0, -0.62), (0.16, 0, -0.62), (0.15, 0, -0.12), (0.22, 0, -0.34), (0.26, 0, -0.3), (0.17, 0, -0.03), (0.05, 0, 0.02), (-0.05, 0, 0.02), (-0.17, 0, -0.03), (-0.26, 0, -0.3), (-0.22, 0, -0.34), (-0.15, 0, -0.12)], "cloth_plain", srgb(("#8aa0b8", "#c8b8a0", "#7a3a3a")[seed % 3], "cloth_plain"))
        hung(edge - side * w * 0.7, z0 + 0.75, 0.36, 0)
    elif what == "shelf":  # books, a trophy, boxes of games
        for k, z in enumerate((z0 + 0.35, z0 + 0.72, z0 + 1.08)):
            if z > z1 - 0.2:
                break
            m.box((x0 + 0.04, y1 - 0.2, z - 0.02), (x1 - 0.04, y1, z), "oak", wood, skip="kb")
            x = x0 + 0.08
            while x < x1 - 0.1:
                if rng.random() < 0.16:
                    x += 0.12
                    continue
                t, h = float(rng.uniform(0.025, 0.05)) * (1 if fine else 4), float(rng.uniform(0.17, 0.26))
                quad(m, x, z, min(x + t * 0.93, x1 - 0.05), z + h, "paper", srgb(("#5a2420", "#23384f", "#7a6a48", "#2e4632", "#8a7a5c", "#9a4030", "#c8b890")[int(rng.integers(7))], "paper"), y1 - 0.17)
                x += t
    elif what == "poster":
        x, z = (x0 + x1) / 2 - side * w * 0.16, z0 + 0.72
        ground, disc1, disc2 = (("#1c1430", "#c87838", "#e0a868"), ("#14203a", "#d8d0c0", "#b02820"), ("#4a2438", "#e0a030", "#c04a28"))[seed % 3]
        quad(m, x - 0.24, z - 0.33, x + 0.24, z + 0.33, "paper", srgb(ground, "paper"), y1 - 0.006)
        disc_(m, x, y1 - 0.009, z + 0.04, 0.15, "paper", srgb(disc1, "paper"), 14 if fine else 7)
        m.poly([(x - 0.2, y1 - 0.011, z - 0.05), (x + 0.2, y1 - 0.011, z + 0.12), (x + 0.2, y1 - 0.011, z + 0.16), (x - 0.2, y1 - 0.011, z - 0.01)], "paper", srgb(disc2, "paper"))
        quad(m, x - 0.17, z - 0.28, x + 0.17, z - 0.22, "paper", srgb(disc2, "paper"), y1 - 0.009)
        for i in range(4 if fine else 0):  # smaller ones round it, pinned at a slant
            with at(m, (x + (0.37, 0.4, -0.35, -0.38)[i], y1 - 0.006, z + (0.2, -0.12, 0.15, -0.2)[i]), roll=(5, -8, -4, 9)[i]):
                quad(m, -0.07, -0.1, 0.07, 0.1, "paper", srgb(("#a83a30", "#3a5a8a", "#c8b890", "#2e4632")[(i + seed) % 4], "paper"))
    elif what == "door":  # ajar, and the landing's light behind it
        x = edge - side * 0.5
        quad(m, x - 0.36, z0 - 0.35, x + 0.36, min(z1, z0 + 1.2), "trim", PLAIN, y1 - 0.01)
        quad(m, x - 0.3, z0 - 0.35, x + 0.3, min(z1, z0 + 1.14), "plaster", dim(tint, 0.55), y1 - 0.014)  # a passage with some light in it: left black, from the street it is somebody standing there
        quad(m, x - 0.3 if side > 0 else x + 0.2, z0 - 0.35, x - 0.2 if side > 0 else x + 0.3, min(z1, z0 + 1.14), "lit", glow("#ffb058", 0.5), y1 - 0.016)
        with at(m, (x + side * 0.3, y1 - 0.02, 0), side * -24):
            a, b = sorted((0.0, -side * 0.56))
            m.box((a, -0.035, z0 - 0.35), (b, 0, min(z1, z0 + 1.12)), "trim", dim(PLAIN, 0.9), skip="kb")
    elif what == "tiles":  # a bathroom: tiles to shoulder height, a mirror cupboard, a towel
        top = min(z1, z0 + 0.62)
        t = (srgb("#9ab4a8", "trim"), srgb("#c8a0a0", "trim"), srgb("#a8b8c8", "trim"))[seed % 3]
        quad(m, x0, z0 - 0.35, x1, top, "trim", t, y1 - 0.004)
        if fine:
            for i in range(1, round(w / 0.15)):
                quad(m, x0 + i * 0.15 - 0.003, z0 - 0.35, x0 + i * 0.15 + 0.003, top, "trim", dim(t, 0.6), y1 - 0.006)
            for z in np.arange(z0 - 0.2, top, 0.15):
                quad(m, x0, z - 0.003, x1, z + 0.003, "trim", dim(t, 0.6), y1 - 0.0065)
        quad(m, x0, top - 0.02, x1, top + 0.03, "trim", srgb("#4a5a68", "trim"), y1 - 0.01)
        x = (x0 + x1) / 2 - side * w * 0.12
        m.box((x - 0.22, y1 - 0.13, z0 + 0.28), (x + 0.22, y1, z0 + 0.88), "trim", PLAIN, skip="k")
        quad(m, x - 0.19, z0 + 0.31, x + 0.19, z0 + 0.85, "chrome", (0.42, 0.44, 0.46, 0), y1 - 0.132)
        tx = edge - side * 0.2
        quad(m, tx - 0.13, z0 - 0.3, tx + 0.13, z0 + 0.42, "wool", srgb(("#a83a34", "#d0c8b0", "#48708a")[seed % 3], "wool"), y1 - 0.05)
        m.tube([(tx - 0.18, y1 - 0.045, z0 + 0.42), (tx + 0.18, y1 - 0.045, z0 + 0.42)], 0.008, "chrome", 4, caps=False)
    elif what == "cupboards":  # a kitchen's upper row, plates standing, mugs on hooks
        z = min(z0 + 0.42, z1 - 0.45)
        t = ((0.46, 0.4, 0.34, 0), (0.5, 0.48, 0.44, 0))[seed % 2]
        mat = ("oak", "trim")[seed % 2]
        a, b = sorted((edge, edge - side * w * 0.62))
        m.box((a, y1 - 0.32, z), (b, y1, min(z1 - 0.04, z + 0.72)), mat, t, skip="k")
        n = max(1, round((b - a) / 0.36))
        for i in range(n):
            p, q = a + (b - a) * i / n + 0.02, a + (b - a) * (i + 1) / n - 0.02
            quad(m, p, z + 0.02, q, min(z1 - 0.06, z + 0.7), mat, dim(t, 1.15), y1 - 0.322)
            if fine:
                quad(m, p + 0.05, z + 0.07, q - 0.05, min(z1 - 0.11, z + 0.65), mat, dim(t, 0.7), y1 - 0.323)
                ball(m, (q - 0.025 if i % 2 == 0 else p + 0.025, y1 - 0.335, z + 0.08), 0.011, "chrome", srgb("#b08a40", "chrome"), 5, 3)
        if fine:
            for i in range(4):
                x = a + (b - a) * (i + 0.6) / 4.4
                m.lathe([(0.03, -0.1), (0.036, -0.03)], "paint", 7, (x, y1 - 0.2, z), srgb(("#a8262a", "#2f5a80", "#c8b890", "#2f6a4a")[i]))
        x = edge - side * w * 0.82
        quad(m, x - 0.1, z0 + 0.45, x + 0.1, z0 + 0.8, "paper", (1, 0.97, 0.9, 0), y1 - 0.006)  # the calendar
        quad(m, x - 0.1, z0 + 0.64, x + 0.1, z0 + 0.8, "paper", srgb("#5a7a94", "paper"), y1 - 0.008)
    elif what == "gallery":  # pictures climbing a wall
        for i in range(4):
            x, z = x0 + w * (0.16 + 0.235 * i), z0 + 0.55 + 0.11 * i * side * -1 + (0.36 if side > 0 else 0)
            if z + 0.16 < z1:
                hung(x, z, 0.24 + 0.05 * (i % 2), i, ("walnut", "metal")[i % 2])
    elif what == "coats":
        m.box((x0 + 0.05, y1 - 0.025, z0 + 0.86), (x1 - 0.05, y1, z0 + 0.95), "oak", wood, skip="k")
        n = max(2, round(w / 0.32))
        for i in range(n):
            x, t = x0 + w * (i + 0.5) / n, srgb(("#8a1c20", "#24406e", "#3a4a34", "#6a5a44", "#b0702a")[(i + seed) % 5], "cloth_plain")
            y = y1 - 0.045 * (i % 2)
            m.poly([(x - 0.15, y - 0.09, z0 - 0.3), (x + 0.15, y - 0.09, z0 - 0.3), (x + 0.12, y - 0.08, z0 + 0.7), (x + 0.04, y - 0.05, z0 + 0.88), (x - 0.04, y - 0.05, z0 + 0.88), (x - 0.12, y - 0.08, z0 + 0.7)], "cloth_plain", t)
            if fine:
                quad(m, x - 0.006, z0 - 0.3, x + 0.006, z0 + 0.8, "cloth_plain", dim(t, 0.4), y - 0.092)
                for s in (-1, 1):
                    m.tube([(x + s * 0.12, y - 0.09, z0 + 0.72), (x + s * 0.17, y - 0.1, z0 + 0.1)], [0.04, 0.034], "cloth_plain", 5, dim(t, 0.85), caps=False)
    elif what == "sheets":  # furniture under dust sheets, the ghost of a picture on the wall
        pale = (0.62, 0.61, 0.58, 0)
        x = edge - side * w * 0.36
        lump = lambda u, v: np.stack([x + (u - 0.5) * w * 0.62 * (1.1 - 0.25 * v), y1 - 0.45 + 0.05 * np.sin(u * 17) * (1 - v) + 0.2 * v, z0 - 0.35 + v * (0.62 + 0.2 * np.sin(u * 3.0 + 0.4) ** 2 - 0.09 * np.cos(u * 12))], -1)
        sheet(m, lump, np.linspace(0, 1, 15 if fine else 6), np.linspace(0, 1, 5 if fine else 3), "cloth_plain", lambda u, v: np.c_[np.outer(0.85 + 0.15 * np.sin(u * 17 + 1), pale[:3]), u * 0])
        quad(m, edge - side * w * 0.78 - 0.17, z0 + 0.45, edge - side * w * 0.78 + 0.17, z0 + 0.9, "plaster", dim(tint, 1.35), y1 - 0.004)
        if fine:
            m.tube([(edge - side * w * 0.78, y1 - 0.02, z0 + 0.93), (edge - side * w * 0.78, y1, z0 + 0.93)], 0.004, "metal", 4)
    elif what == "boxes":  # a cellar or a box room
        z = z0 - 0.3
        for i, (x, bw, h) in enumerate(((0.2, 0.42, 0.42), (0.62, 0.38, 0.34), (0.26, 0.34, 0.26), (0.66, 0.3, 0.22))):
            low = z if i < 2 else z + (0.42, 0.34)[i - 2]
            cx = x0 + w * x
            m.box((cx - bw / 2, y1 - 0.4 + 0.05 * i, low), (cx + bw / 2, y1 - 0.02, low + h), "paper", dim(srgb("#a88454", "paper"), 0.8 + 0.12 * i), skip="kb")
            if fine:
                quad(m, cx - 0.03, low, cx + 0.03, low + h, "paper", srgb("#c8b080", "paper"), y1 - 0.401 + 0.05 * i)
                quad(m, cx - bw * 0.36, low + h * 0.3, cx - 0.05, low + h * 0.6, "paper", (0.9, 0.88, 0.8, 0), y1 - 0.402 + 0.05 * i)
        m.tube([(x0, y1 - 0.12, z1 - 0.1), (x1, y1 - 0.12, z1 - 0.13)], 0.03, "metal", 6 if fine else 3, caps=False)
    elif what == "form":  # a sewing room: the dressmaker's dummy with half a dress on it
        with at(m, ((x0 + x1) / 2 + side * w * 0.14, y1 - 0.3, z0 - 0.3)):
            m.tube([(0, 0, 0), (0, 0, 0.36)], 0.012, "walnut", 4, caps=False)
            m.lathe([(0.24, 0.12), (0.16, 0.42), (0.115, 0.5), (0.145, 0.66), (0.15, 0.74), (0.09, 0.84), (0.045, 0.87), (0.045, 0.93), (0.001, 0.94)], "cloth_plain", 12 if fine else 6, tint=srgb("#7a2f44", "cloth_plain"))
        quad(m, x0 + 0.05, z0 + 0.6, x0 + 0.35, z0 + 0.95, "paper", (0.9, 0.86, 0.74, 0), y1 - 0.006)
    if what in ("poster", "gallery", "shelf") and fine:  # nothing hangs over a bare floor: the back of a chair
        x = edge - side * 0.28
        for k in (-0.17, 0.17):
            m.box((x + k - 0.015, y1 - 0.5, z0 - 0.35), (x + k + 0.015, y1 - 0.47, z0 + 0.12), "oak", wood, skip="b")
        for z in (z0 - 0.08, z0 + 0.05):
            m.box((x - 0.17, y1 - 0.495, z), (x + 0.17, y1 - 0.475, z + 0.05), "oak", wood)


def parlour(m: Mesh, fine: bool, x0: float, x1: float, y1: float, z0: float, z1: float) -> None:
    """dinner, beside the dining room: the good sideboard under its long white cloth. Two silver frames, the coffee service set out for afterwards, blue plates on the wall round the one real painting they own."""
    dark: Tint = (0.95, 0.8, 0.68, 0)
    a, b, xm, top, front = x0 + 0.1, x1 - 0.1, (x0 + x1) / 2, z0 + 0.2, y1 - 0.38
    m.box((a, front, z0 - 0.35), (b, y1, top - 0.03), "walnut", dark, skip="kb")
    gold, silver, white, blue = srgb("#a8843c", "metal"), (0.5, 0.5, 0.52, 0), (1, 1, 0.97, 0), srgb("#3f5f94", "glaze")
    if not fine:
        m.box((a - 0.03, front - 0.03, top - 0.03), (b + 0.03, y1, top), "walnut", dark, skip="kb")
        quad(m, xm - 0.42, z0 + 0.62, xm + 0.42, z0 + 1.22, "metal", gold, y1 - 0.02)
        quad(m, xm - 0.36, z0 + 0.68, xm + 0.36, z0 + 1.16, "paper", srgb("#8a7a5c", "paper"), y1 - 0.024)
        for x in (xm - 0.6, xm + 0.6):
            disc_(m, x, y1 - 0.02, z0 + 0.95, 0.12, "glaze", white, 8)
        for x, r, h in ((xm - 0.52, 0.09, 0.24), (xm - 0.24, 0.07, 0.2), (xm + 0.18, 0.08, 0.2)):
            quad(m, x - r, top, x + r, top + h, "paper", srgb("#a89a80", "paper"), y1 - 0.2)
        return
    m.bevel_box((a - 0.03, front - 0.03, top - 0.03), (b + 0.03, y1, top), 0.009, "walnut", dark)
    # the long cloth, in soft folds to below the sill, its hem in points
    k = 41
    u = np.linspace(a - xm + 0.05, b - xm - 0.05, k)
    fold = 0.5 + 0.5 * np.sin(u * 31 + 0.8 * np.sin(u * 9))
    rows = [(y1 - 0.06, top + 0.002, 0), (front - 0.032, top + 0.003, 0), (front - 0.038, top - 0.012, 0.004), (front - 0.034, top - 0.12, 0.02), (front - 0.034, top - 0.34, 0.036)]
    v = np.vstack([np.c_[xm + u, y - f_ * fold, np.full(k, z) - (0.02 * np.abs(np.sin(np.arange(k) * math.pi / 2)) if r_ == 4 else 0)] for r_, (y, z, f_) in enumerate(rows)])
    tone = np.concatenate([np.full(2 * k, 1.0), *(0.84 + 0.2 * fold for _ in range(3))])
    m.add(v, [(j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1) for j in range(4) for i in range(k - 1)], "plaster", np.c_[np.outer(tone, (0.56, 0.54, 0.49)), np.zeros(5 * k)], smooth=True)
    with at(m, (xm, y1 - 0.002, z0 + 0.92)):
        framed(m, "prints", "roses", 0.8, None, "metal", gold, 0.055, thick=0.035)
    for i, (x, z, r) in enumerate(((xm - 0.58, z0 + 1.1, 0.115), (xm - 0.6, z0 + 0.8, 0.09), (xm + 0.58, z0 + 1.08, 0.115), (xm + 0.61, z0 + 0.79, 0.09))):
        with at(m, (x, y1 - 0.004, z), pitch=90):
            m.lathe([(r, 0.016), (r * 0.93, 0.015), (r * 0.62, 0.004)], "glaze", 16, tint=blue)
            disc(m, (0, 0, 0.0045), r * 0.63, "glaze", white, 16)
            disc(m, (0, 0, 0.0055), r * 0.26, "glaze", dim(blue, 1.2), 8 + i % 2)
    with at(m, (xm - 0.5, y1 - 0.2, top), 10):
        framed(m, "snaps", "golden", 0.2, None, "metal", silver, 0.014, stand=True)
    with at(m, (xm - 0.24, y1 - 0.14, top), -4):
        framed(m, "snaps", "threegen", 0.24, None, "metal", gold, 0.014, stand=True)
    with at(m, (xm + 0.2, y1 - 0.21, top + 0.004)):  # the pot, its spout to the left
        m.lathe([(0.04, 0), (0.044, 0.008), (0.062, 0.05), (0.066, 0.085), (0.05, 0.135), (0.036, 0.16), (0.04, 0.17), (0.03, 0.185), (0.008, 0.196), (0.011, 0.208), (0.0005, 0.215)], "glaze", 16, tint=white)
        m.lathe([(0.0665, 0.08), (0.0668, 0.092), (0.0625, 0.104)], "glaze", 16, tint=blue)
        m.tube([(-0.055, 0, 0.05), (-0.09, 0, 0.09), (-0.105, 0, 0.15)], [0.016, 0.011, 0.008], "glaze", 7, white)
        m.tube([(0.045, 0, 0.145), (0.09, 0, 0.14), (0.098, 0, 0.09), (0.06, 0, 0.055)], 0.0065, "glaze", 6, white)
    for i in range(4):  # and cups, upside down in their saucers till they are wanted
        with at(m, (xm + 0.36 + 0.105 * (i % 2), y1 - 0.27 + 0.11 * (i // 2), top + 0.004)):
            m.lathe([(0.03, 0.001), (0.058, 0.008), (0.059, 0.01), (0.03, 0.005)], "glaze", 12, tint=blue)
            m.lathe([(0.04, 0.007), (0.037, 0.03), (0.02, 0.05), (0.02, 0.056), (0.0005, 0.054)], "glaze", 12, tint=white)
    for s in (-1, 1):  # candlesticks, not lit in here
        with at(m, (xm + s * 0.62, y1 - 0.12, top)):
            m.lathe([(0.045, 0), (0.046, 0.006), (0.014, 0.022), (0.011, 0.04), (0.019, 0.06), (0.01, 0.09), (0.021, 0.125), (0.021, 0.132), (0.0005, 0.132)], "chrome", 12, tint=silver)
            m.tube([(0, 0, 0.13), (0, 0, 0.3)], 0.0105, "plastic", 8, srgb("#c8bca0", "plastic"))


HUNG = ("cardinal", "skaters", "botanical", "cottage", "cows", "lighthouse", "express", "ducks")
"""What hangs in rooms one only gets a glimpse of."""

SLICES = ("wardrobe", "shelf", "poster", "door", "tiles", "cupboards", "gallery", "coats", "sheets", "boxes", "form")

# Wall behind the cloth: material and tint, and what goes well with it.
PAPERS: dict[str, tuple[str, Tint]] = {
    "cream": ("plaster", (0.35, 0.315, 0.255, 0)), "rose": ("wallpaper", (0.42, 0.3, 0.32, 0)), "sage": ("wallpaper", (0.34, 0.42, 0.32, 0)), "blue": ("plaster", (0.25, 0.32, 0.43, 0)),
    "mustard": ("wallpaper", (0.5, 0.39, 0.2, 0)), "white": ("plaster", (0.4, 0.4, 0.37, 0)), "panel": ("panelling", (0.5, 0.47, 0.42, 0)), "green": ("plaster", (0.2, 0.3, 0.22, 0)),
}
