"""Behind the house where the party is always next door: here it is. A fire in an iron ring, thirteen seats round it that somebody has just got up from, and one that nobody has sat on yet. Twenty lines of prints lead to it.
From here one looks back at the house and in at its low window: fourteen chairs in three rows, and a small red lamp.

Kit axes: x as in the lot, y away from the street. An asset stands level on the ground of its own origin. The white crown and the fresh mug on the free seat come with the flash: they are pieces of `party_in` (tools/party/papicture.py)."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "party"))
import numpy as np
from by_ladder import over, rim
from kit import Mesh, Tint, srgb
from shape import Asset, Fine, both, clay, plain
from things import heap, log

FIRE = (-1.65, 13.40)
"""Its middle in the lot: right, back."""
IRON: Tint = (0.10, 0.082, 0.072, 0.1)


def turned(m: Mesh, prof: Sequence[tuple[float, float]], mat: str, sides: int, at: Sequence[float] = (0, 0, 0), tint: Tint = (0.5, 0.5, 0.5, 0)) -> None:
    m.lathe(prof, mat, sides, tuple(at), tint)


def block(m: Fine, r: float, h: float, far: bool, turn: float = 0.0) -> None:
    """A length of a thick trunk, stood on end to split wood on: bark in ridges, a saw's cut with its rings, two cracks from the heart, the marks of an axe."""
    n = 18 if far else 48
    t = np.arange(n) / n * 2 * math.pi
    lump = 1 + 0.045 * np.sin(3 * t + turn) + 0.025 * np.sin(8 * t + 1 + turn)
    ridge = 0 if far else 0.020 * np.abs(np.sin(9.5 * t + turn)) + 0.012 * np.sin(23 * t)
    ring = lambda q, z, k=0.0: np.c_[q * (lump + k * ridge) * np.cos(t), q * (lump + k * ridge) * np.sin(t), np.full(n, z)]
    foot = lambda q, k, z: np.c_[(q * (lump + ridge + k * np.cos(5 * t + 1)))[:, None] * np.c_[np.cos(t), np.sin(t)], np.full(n, z)]
    rows = [foot(1.22 * r, 0.12, -0.03), foot(1.07 * r, 0.05, 0.07), ring(r, 0.55 * h, 1.0), ring(0.99 * r, h - 0.012, 1.0), ring(0.965 * r, h - 0.002, 0.8), ring(0.94 * r, h)]
    dark = np.repeat(np.array([(0.40, 0.37, 0.34, 0)]), n, 0) * np.c_[(0.8 + 14 * ridge)[:, None] * np.ones((1, 3)), np.zeros(n)] if not far else (0.46, 0.42, 0.38, 0)
    ink = np.vstack([dark] * 6) if not far else dark
    m.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(5) for i in range(n)], "bark_maple", ink, smooth=True)
    shares = (0.94, 0.90, 0.80, 0.77, 0.66, 0.62, 0.50, 0.47, 0.35, 0.31, 0.19, 0.16, 0.05)
    cut = [ring(r * q, h + 0.0003 * k) for k, q in enumerate(shares)]
    wood = ((0.40, 0.29, 0.18), (0.66, 0.53, 0.37), (0.44, 0.32, 0.20))
    for k in range(len(cut) - 1):
        m.add(np.vstack([cut[k], cut[k + 1]]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "paper", (*wood[0 if k == 0 else 1 + (k % 2)], 0))
    m.poly([tuple(q) for q in cut[-1]], "paper", (*wood[2], 0))
    if not far:
        for q, long, wide in ((0.7 + turn, 0.86, 0.007), (3.3 + turn, 0.62, 0.005), (1.9 + turn, 0.30, 0.004)):  # cracks, and where the axe stuck
            d, s = np.array((math.cos(q), math.sin(q))), np.array((-math.sin(q), math.cos(q)))
            a_ = 0.02 if long > 0.4 else 0.45
            v = [(*(d * r * a_ + s * wide), h + 0.0052), (*(d * r * (a_ + long) * 0.6 + s * wide * 0.8), h + 0.0050), (*(d * r * min(a_ + long, 0.9)), h + 0.0048), (*(d * r * (a_ + long) * 0.6 - s * wide * 0.8), h + 0.0050), (*(d * r * a_ - s * wide), h + 0.0052)]
            m.poly(v[::-1], "paper", (0.09, 0.06, 0.04, 0))


def back_party_fire() -> Asset:
    """Made by the man with the railways out of the rim of a boiler: a band of iron a hand high, holes round its foot for the draught, thick with rust. The snow has gone back from it as far as one's knees; the ground is black and wet. Split logs, half of them embers.
    Beside it, on two bricks, a blue pot of cocoa, a ladle over its rim, and an armful of wood. The flames are the page's."""
    a = Asset("back_party_fire")

    def draw(m: Fine, far: bool) -> None:
        own = np.random.default_rng(1996)
        n = 14 if far else 56
        t = np.arange(n) / n * 2 * math.pi
        wob = 1 + 0.06 * np.sin(3 * t + 1) + 0.035 * np.sin(7 * t) + 0.02 * np.sin(17 * t + 2)
        ground = [np.c_[r * wob * np.cos(t), r * wob * np.sin(t), np.full(n, z)] for r, z in ((1.24, 0.045), (1.08, 0.030), (0.72, 0.026), (0.30, 0.030))]
        dye = np.repeat(np.array([(0.34, 0.33, 0.32, 0), (0.17, 0.145, 0.115, 0.25), (0.10, 0.082, 0.066, 0.4), (0.07, 0.06, 0.055, 0)]), n, 0)
        m.add(np.vstack(ground), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)] + [tuple(range(3 * n, 4 * n))], "concrete", dye, smooth=True)
        rim(m, (0, 0), 1.26, 0.075, 0.28, far, 4)
        k = 18 if far else 48
        out, inn = [(0.470, 0.02), (0.470, 0.235), (0.486, 0.243), (0.486, 0.262)], [(0.458, 0.262), (0.458, 0.03)]
        turned(m, [*out, *inn], "metal", k, tint=IRON)
        if not far:
            for i in range(9):  # the draught holes, with light in them
                q = 2 * math.pi * i / 9 + 0.2
                c = np.array((math.cos(q), math.sin(q), 0))
                s = np.array((-math.sin(q), math.cos(q), 0))
                b = np.arange(10) / 10 * 2 * math.pi
                m.poly([tuple(c * 0.4722 + s * 0.022 * math.cos(e) + (0, 0, 0.075 + 0.022 * math.sin(e))) for e in b], "lit", (1.0, 0.20, 0.03, 0.10))
            for i in range(6):  # rivets
                q = 2 * math.pi * i / 6
                m.lathe([(0.011, 0.0), (0.008, 0.005), (0.0005, 0.007)], "metal", 8, (0.471 * math.cos(q), 0.471 * math.sin(q), 0.20), IRON)
        # Embers: a bed that swells to the middle, hottest in its cracks
        e = 8 if far else 16
        g = np.linspace(-1, 1, e + 1)
        gx, gy = np.meshgrid(g, g)
        r = np.hypot(gx, gy)
        z = 0.06 + 0.075 * np.clip(1 - r**2, 0, 1) + own.normal(0, 0.007, gx.shape)
        hot = np.clip(own.uniform(-0.35, 1.0, gx.shape), 0, 1) ** 1.5 * np.clip(1.15 - r, 0, 1)
        ink = np.stack([np.ones(gx.shape), 0.06 + 0.26 * hot, 0.006 + 0.03 * hot, np.clip((0.05 + 2.2 * hot) / 8, 0, 1)], -1).reshape(-1, 4)
        f = [(j * (e + 1) + i, j * (e + 1) + i + 1, (j + 1) * (e + 1) + i + 1, (j + 1) * (e + 1) + i) for j in range(e) for i in range(e) if abs(g[i] + 1 / e) ** 2 + abs(g[j] + 1 / e) ** 2 < 1.02]
        m.add(np.c_[gx.ravel() * 0.45, gy.ravel() * 0.45, z.ravel()], f, "lit", ink, smooth=True)
        for i in range(4 if far else 7):  # split logs leaning in on one another
            q = 2 * math.pi * i / 7 + 0.3 * math.sin(i * 5)
            foot, top = np.array((0.36 * math.cos(q), 0.36 * math.sin(q), 0.10)), np.array((0.07 * math.cos(q + 0.9), 0.07 * math.sin(q + 0.9), 0.43 + 0.05 * math.sin(i * 3)))
            stick(m, foot, top, 0.045 + 0.008 * math.sin(i * 2), 5 if far else 10, i, own)
        # Cocoa, and wood for the rest of the night
        for x, y in ((-0.72, -0.62), (-0.52, -0.80)):
            m.box((x - 0.10, y - 0.05, 0.02), (x + 0.10, y + 0.05, 0.085), "brick", skip="b")
        blue = plain("#2c4a7a", "enamel")
        at_ = (-0.62, -0.71, 0.086)
        turned(m, [(0.115, 0.0), (0.128, 0.006), (0.134, 0.03), (0.134, 0.185), (0.141, 0.192), (0.140, 0.199), (0.131, 0.197), (0.128, 0.16), (0.0005, 0.158)], "enamel", 12 if far else 36, at_, blue)
        turned(m, [(0.1285, 0.1605), (0.0005, 0.1605)], "glaze", 12 if far else 36, at_, plain("#3a2014", "glaze"))
        if not far:
            for s in (-1, 1):
                m.tube([(at_[0] + s * 0.133, at_[1] - 0.045, 0.235), (at_[0] + s * 0.170, at_[1] - 0.030, 0.240), (at_[0] + s * 0.170, at_[1] + 0.030, 0.240), (at_[0] + s * 0.133, at_[1] + 0.045, 0.235)], 0.0065, "enamel", 9, blue)
            m.tube([(at_[0] + 0.03, at_[1], 0.262), (at_[0] + 0.10, at_[1] - 0.05, 0.30), (at_[0] + 0.21, at_[1] - 0.12, 0.365), (at_[0] + 0.225, at_[1] - 0.128, 0.355)], [0.005, 0.0042, 0.005, 0.005], "chrome", 9)
        m.push((0.74, 0.80, 0.0), 20)
        block(m, 0.185, 0.40, far, 2.0)
        m.pop()
        for i, (x, y, turn) in enumerate(((0.50, 1.05, 0.5), (0.62, 1.12, 0.2), (0.57, 1.09, 0.8))):  # and three more for the night, thrown down behind it
            c, s_ = 0.19 * math.cos(turn), 0.19 * math.sin(turn)
            log(m, (x - c, y - s_, 0.080 + (0.088 if i == 2 else 0)), (x + c, y + s_, 0.080 + (0.088 if i == 2 else 0)), 0.050 + 0.004 * i, far, i)
        if not far:
            a.lamp("fire", (0, 0, 0.52), 0.85, (1, 0.30, 0.05), 0.20)
            a.sound("fire", (0, 0, 0.3))
            a.solid_circle((0, 0), 0.62)
            a.solid_circle((0.74, 0.80), 0.20)
    return both(a, draw)


def stick(m: Fine, foot: np.ndarray, top: np.ndarray, r: float, sides: int, i: int, own: np.random.Generator) -> None:
    """A log that burns: charred at its upper end, ash on its back, light where it splits low down."""
    s = np.linspace(0, 1, 6)
    line = foot + (top - foot) * s[:, None]
    d = (top - foot) / np.linalg.norm(top - foot)
    u = np.cross(d, (0, 0, 1.0))
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    t = np.arange(sides + 1) / sides * 2 * math.pi
    rough = r * own.uniform(0.88, 1.1, (6, sides + 1))
    rough[:, -1] = rough[:, 0]
    v = np.vstack([line[k] + np.outer(rough[k] * np.cos(t), u) + np.outer(rough[k] * np.sin(t), w) for k in range(6)])
    n = sides + 1
    cells = [(k * n + j, k * n + j + 1, (k + 1) * n + j + 1, (k + 1) * n + j) for k in range(5) for j in range(sides)]
    # All of it gives light, most of it none to speak of: so the glow has no edges
    hot = np.clip(own.uniform(-0.9, 1.0, (6, n)) + np.linspace(0.45, -0.75, 6)[:, None], 0, 1) ** 1.3
    hot[:, -1] = hot[:, 0]
    hot = hot.ravel()
    m.add(v, cells, "lit", np.c_[0.35 + 0.65 * np.clip(hot * 4, 0, 1), 0.20 * (1 - np.clip(hot * 4, 0, 1)) + 0.06 + 0.24 * hot, 0.10 * (1 - np.clip(hot * 4, 0, 1)) + 0.007 + 0.03 * hot, np.clip((0.0035 + 1.7 * hot) / 8, 0, 1)], smooth=True)
    m.add(np.vstack([v[-n:-1], line[-1:]]), [(j, (j + 1) % sides, sides) for j in range(sides)], "wood_raw", (0.09, 0.075, 0.065, 0))


def cup(m: Fine, x: float, y: float, z: float, dye: str, full: float, far: bool, turn: float = 0.0) -> None:
    """A mug pushed into the snow, still warm enough to have made itself a hollow."""
    n = 8 if far else 18
    t = plain(dye, "glaze")
    m.lathe([(0.034, -0.02), (0.0405, 0.0), (0.0405, 0.066), (0.0385, 0.069), (0.0365, 0.065), (0.036, full)], "glaze", n, (x, y, z), t)
    m.lathe([(0.036, full), (0.0005, full)], "glaze", n, (x, y, z), plain("#3a2014", "glaze"))
    if not far:
        c, s = math.cos(turn), math.sin(turn)
        m.tube([(x + c * q, y + s * q, z + h) for q, h in ((0.039, 0.054), (0.058, 0.055), (0.066, 0.036), (0.056, 0.016), (0.039, 0.014))], 0.0052, "glaze", 8, t, caps=False)


def bench(m: Fine, long: float, r: float, far: bool, seed: int, cloths: Sequence[tuple[float, str, str]]) -> None:
    """A trunk along x, flat on top where the bark has gone, on two short pieces so that it does not roll; snow at its foot. cloths: what is folded on it to sit on: where, material, colour."""
    rng = np.random.default_rng(seed)
    n, k = (8, 3) if far else (18, 9)
    s = np.linspace(-long / 2, long / 2, k)
    t = np.arange(n + 1) / n * 2 * math.pi
    top = 0.17 + r
    rings = []
    for x in s:
        q = r * (1 + 0.035 * np.sin(3 * t + x * 2) + 0.02 * rng.normal(0, 1, n + 1))
        q[-1] = q[0]
        z = np.minimum(0.17 + q * np.sin(t), top - 0.018)
        rings.append(np.c_[np.full(n + 1, x), -q * np.cos(t), z])
    m.add(np.vstack(rings), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)[::-1] for j in range(k - 1) for i in range(n)], "bark_maple", (0.50, 0.46, 0.42, 0), smooth=True)
    for x, turn in ((s[0], 1), (s[-1], -1)):
        ring = rings[0 if turn > 0 else -1][:-1]
        m.add(np.vstack([ring, [(x - turn * 0.004, 0, 0.17)]]), [(i, (i + 1) % n, n)[::turn] for i in range(n)], "wood_raw", np.vstack([np.tile((0.62, 0.52, 0.40, 0), (n, 1)), [(0.86, 0.74, 0.56, 0)]]))
    for x in (-long * 0.32, long * 0.32):
        log(m, (x, -0.24, 0.03), (x + 0.02, 0.24, 0.03), 0.055, far, seed + 3)
    for x, mat, dye in cloths:
        c = plain(dye, mat)
        for h in range(1 if far else 2):
            q = top - 0.02 + 0.022 * h
            from pieces import soft_box
            soft_box(m, (x - 0.19 + 0.006 * h, -0.155, q), (x + 0.19 - 0.004 * h, 0.15 - 0.012 * h, q + 0.0225), 0.010, mat, tuple(v * (0.88 + 0.12 * h) for v in c[:3]) + (0,), far)
    if not far:
        for x in (-long * 0.42, -long * 0.05, long * 0.3):
            heap(m, (x, 0.17 + r * 0.5, -0.02), (0.22, 0.09), 0.07, far, seed + int(x * 10))


def back_party_log_a() -> Asset:
    """The long one: three sat on it, a plaid rug, a lady's folded cardigan, a newspaper. Their mugs before them. Along x, the fire toward -y."""
    a = Asset("back_party_log_a")

    def draw(m: Fine, far: bool) -> None:
        bench(m, 1.80, 0.155, far, 3, ((-0.55, "plaid", "#8c4a40"), (0.05, "wool", "#6e1428"), (0.60, "wool", "#4a5a3c")))
        for x, dye, full in ((-0.62, "#c8b890", 0.040), (0.16, "#7a2a28", 0.020), (0.52, "#3a5a7a", 0.050)):
            cup(m, x, -0.36, 0.012, dye, full, far, 2.4 + x)
    a = both(a, draw)
    a.solid_box(-0.9, -0.15, 0.9, 0.15, 0.6)
    return a


def back_party_log_b() -> Asset:
    """The other: two or three sat on it, close together under one blanket, which lies as they threw it off."""
    a = Asset("back_party_log_b")

    def draw(m: Fine, far: bool) -> None:
        bench(m, 1.42, 0.165, far, 8, ((-0.44, "wool", "#2a56b4"),))
        n, k = (6, 8) if far else (18, 26)
        gx, gy = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, k + 1))
        # Over the trunk, down on both sides and out on the snow, longer toward the back, where they threw it
        road = np.array([(-0.30, 0.022), (-0.235, 0.030), (-0.198, 0.085), (-0.190, 0.17), (-0.166, 0.245), (-0.095, 0.318), (0.0, 0.334), (0.095, 0.318), (0.166, 0.245), (0.190, 0.17), (0.200, 0.085), (0.26, 0.028), (0.40, 0.020), (0.52, 0.020)])
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(road, axis=0).T))]
        u = gy * run[-1]
        loose = np.interp(u, run, (0.8, 0.9, 1, 1, 0.6, 0.15, 0.1, 0.15, 0.6, 1, 1, 0.9, 0.8, 0.7))
        fold = 0.011 * np.sin(gx * 17 + 1.3 * np.sin(gy * 5)) + 0.006 * np.sin(gx * 31 + 2)
        y = np.interp(u, run, road[:, 0]) + np.where(gy < 0.45, -1, 1) * (0.011 + fold) * loose
        z = np.interp(u, run, road[:, 1]) + 0.012 * np.clip(fold / 0.011, 0, 1) * loose * (np.interp(u, run, road[:, 1]) < 0.05)
        x = 0.28 + (gx - 0.5) * (0.92 + 0.10 * np.sin(gy * 4)) + 0.02 * np.sin(gy * 9)
        v = np.c_[x.ravel(), y.ravel(), z.ravel()]
        f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(k) for i in range(n)]
        dyes = np.array([plain(c, "wool")[:3] for c in ("#d8ccb0", "#6d1f24", "#c89a40", "#2f5a48")])
        ink = np.c_[dyes[(np.arange(k + 1) * 11 // (k + 1)) % 4].repeat(n + 1, 0), np.zeros(len(v))]
        m.add(v, f, "wool", ink, smooth=True)
        m.add(v - (0, 0, 0.004), [q[::-1] for q in f], "wool", ink * (0.6, 0.6, 0.6, 1), smooth=True)
        for x_, dye, full in ((-0.50, "#e0d8c4", 0.030), (0.12, "#4a7a5a", 0.045)):
            cup(m, x_, -0.44, 0.012, dye, full, far, 0.6 + x_)
    a = both(a, draw)
    a.solid_box(-0.71, -0.16, 0.71, 0.16, 0.6)
    return a


def back_party_chair() -> Asset:
    """The lawn chairs of the man with the figures: he brought both, and set them where one sees his own roof. It faces -y."""
    from palawn import lawn_chair
    a = Asset("back_party_chair")

    def draw(m: Fine, far: bool) -> None:
        if far:
            t = plain("#b4b6b6", "metal")
            for s in (-0.25, 0.25):
                m.tube([(s, 0.27, 0), (s, -0.25, 0.6), (s, 0.17, 0.645)], 0.014, "metal", 3, t)
                m.tube([(s, -0.25, 0), (s, 0.33, 0.9)], 0.014, "metal", 3, t)
            m.poly([(-0.23, -0.21, 0.40), (0.23, -0.21, 0.40), (0.23, 0.16, 0.38), (-0.23, 0.16, 0.38)], "plastic", plain("#d89058"))
            m.poly([(-0.23, 0.13, 0.45), (0.23, 0.13, 0.45), (0.23, 0.33, 0.9), (-0.23, 0.33, 0.9)], "plastic", plain("#d89058"))
            return
        lawn_chair(m, 8, 3)
        for x in (-0.255, 0.255):
            for y in (-0.255, 0.27):
                heap(m, (x, y, -0.02), 0.045, 0.045, far, int(100 * (x + y)))
        cup(m, 0.37, -0.12, 0.012, "#d8661e", 0.035, far, 1.0)
    a = both(a, draw)
    a.solid_box(-0.27, -0.26, 0.27, 0.3, 0.9)
    return a


def back_party_sled() -> Asset:
    """A child's sled with a cushion on it: the best seat, low and close. Two runners, five slats, a rope. Along x."""
    a = Asset("back_party_sled")

    def draw(m: Fine, far: bool) -> None:
        wood, iron = plain("#a8783c", "oak"), plain("#8c2420", "metal")
        n = 4 if far else 10
        for y in (-0.16, 0.16):
            line = [(-0.48, y, 0.02), (0.30, y, 0.02), (0.44, y, 0.05), (0.52, y, 0.13), (0.50, y, 0.20)]
            m.tube(clay.smooth(line, 5 if far else 17), 0.0095, "metal", n, iron)
            for x in (-0.36, 0.0, 0.30):
                m.tube([(x, y, 0.025), (x, y * 0.92, 0.165)], 0.008, "metal", max(3, n - 2), iron, caps=False)
        for i in range(3 if far else 5):
            y = -0.17 + 0.34 * i / (2 if far else 4)
            m.bevel_box((-0.50, y - 0.030, 0.165), (0.46, y + 0.030, 0.181), 0.004, "oak", tuple(c * (0.9 + 0.05 * (i % 3)) for c in wood[:3]) + (0.1,))
        from pieces import soft_box
        soft_box(m, (-0.36, -0.17, 0.181), (0.02, 0.17, 0.235), 0.024, "cloth_plain", plain("#b8202a", "cloth_plain"), far)
        if not far:
            m.tube(clay.smooth([(0.50, -0.16, 0.19), (0.62, -0.13, 0.06), (0.74, 0.02, 0.022), (0.62, 0.14, 0.05), (0.50, 0.16, 0.19)], 21), 0.0045, "cloth_plain", 7, plain("#d8d0b8", "cloth_plain"), caps=False)
        cup(m, -0.12, -0.33, 0.012, "#c8322e", 0.055, far, 3.0)
    a = both(a, draw)
    a.solid_box(-0.5, -0.17, 0.5, 0.17, 0.5)
    return a


def back_party_crates() -> Asset:
    """Two milk crates of wire and wood, upside down, a folded sack on each: his, from the round. They face -y."""
    a = Asset("back_party_crates")

    def draw(m: Fine, far: bool) -> None:
        for k, (x, turn) in enumerate(((-0.30, 8), (0.32, -14))):
            m.push((x, 0.05 * k, 0), yaw=turn)
            wood = plain(("#a07c50", "#8c6a44")[k], "oak")
            for z in (0.0, 0.10, 0.20, 0.295):
                for lo, hi in (((-0.20, -0.16, z), (0.20, -0.146, z + 0.068)), ((-0.20, 0.146, z), (0.20, 0.16, z + 0.068)), ((-0.20, -0.146, z), (-0.186, 0.146, z + 0.068)), ((0.186, -0.146, z), (0.20, 0.146, z + 0.068))) if not far or z == 0.2 else ():
                    m.box(lo, hi, "oak", tuple(c * (0.85 + 0.6 * z) for c in wood[:3]) + (0.1,))
            for i in range(5):
                y = -0.16 + 0.066 * i
                m.box((-0.203, y, 0.363), (0.203, y + 0.056, 0.375), "oak", tuple(c * (0.95 + 0.05 * (i % 2)) for c in wood[:3]) + (0.1,))
            from pieces import soft_box
            soft_box(m, (-0.17, -0.15, 0.375), (0.17, 0.14, 0.403), 0.012, "wool", plain(("#8cb832", "#a89468")[k], "wool"), far)
            m.pop()
            cup(m, x + 0.05, -0.36, 0.012, ("#8cb832", "#e0d8c4")[k], 0.03 + 0.02 * k, far, 2.0 * k)
    a = both(a, draw)
    a.solid_box(-0.5, -0.17, 0.53, 0.22, 0.5)
    return a


def back_party_stump() -> Asset:
    """The free seat: the block he splits wood on, snow wiped off it with a sleeve, a clean board beside it for a mug."""
    a = Asset("back_party_stump")

    def draw(m: Fine, far: bool) -> None:
        block(m, 0.212, 0.432, far)
        heap(m, (0.10, 0.27, -0.03), (0.26, 0.12), 0.13, far, 5)
        heap(m, (-0.30, 0.02, -0.03), (0.13, 0.2), 0.09, far, 7)
        m.bevel_box((0.24, -0.27, 0.0), (0.50, -0.09, 0.022), 0.003, "oak", plain("#a8885c", "oak"))
    a = both(a, draw)
    a.solid_circle((0, 0), 0.22, 0.6)
    return a


def back_party_sticks() -> Asset:
    """Round the fire: sticks pushed into the snow so that they lean over it, a marshmallow on each; one is white, one brown, one black, and one has just caught. The origin is the fire's middle."""
    a = Asset("back_party_sticks")
    lump = [(0.0005, -0.013), (0.0125, -0.0125), (0.0155, -0.008), (0.0158, 0.006), (0.0140, 0.0125), (0.0005, 0.013)]

    def draw(m: Fine, far: bool) -> None:
        low = over("party", FIRE[0], -FIRE[1])
        for k, (deg, dye, r) in enumerate(((200, "#e8dcc4", 0.0), (152, "#b88444", 0.0), (96, "#1c1512", 0.0), (28, "#8a5a2c", 1.0), (318, "#d8b888", 0.0))):
            q = math.radians(deg)
            c = np.array((math.cos(q), math.sin(q), 0.0))
            foot = c * 1.42
            foot[2] = float(low(foot[0], foot[1])) - 0.05
            tip = c * 0.24 + np.array((0.05 * math.sin(k * 3), 0.05 * math.cos(k * 3), 0.62 + 0.05 * math.sin(k * 2)))
            line = clay.smooth([foot, (foot + tip) / 2 + (0, 0, 0.055), tip], 3 if far else 9)
            m.tube(line, np.linspace(0.0085, 0.0036, len(line)), "oak", 4 if far else 8, plain("#b8a078" if k % 2 else "#6a5438", "oak"))
            d = line[-1] - line[-2]
            d /= np.linalg.norm(d)
            m.push(tuple(tip - d * 0.030), yaw=deg + 90, pitch=math.degrees(math.atan2(math.hypot(d[0], d[1]), d[2])))
            m.lathe(lump, "cloth_plain", 6 if far else 16, tint=plain(dye, "cloth_plain"))
            if r and not far:  # it burns: a small flame that licks up round it, blue where it begins
                m.lathe([(0.0162, -0.012), (0.0185, 0.0), (0.0160, 0.013), (0.0005, 0.0165)], "lit", 14, tint=(1.0, 0.36, 0.06, 0.16))
            m.pop()
            if r and not far:
                a.lamp("candle", tuple(tip + (0, 0, 0.03)), 0.03, (1, 0.36, 0.06), 0.01)
    return both(a, draw)


def grow(rng: np.random.Generator, foot: np.ndarray, way: np.ndarray, r: float, long: float, deep: int, out: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """One bough of an old apple tree and what grows from it: it bends, goes up where it can, and ends in short crooked spurs."""
    n = 6 if deep < 2 else 4
    p, d = [foot], way / np.linalg.norm(way)
    for _ in range(n - 1):
        d = d + rng.normal(0, 0.17, 3) + np.array((0, 0, 0.10 if d[2] < 0.75 else -0.02))
        d /= np.linalg.norm(d)
        p.append(p[-1] + d * long / (n - 1))
    line = np.array(p)
    rad = np.linspace(r, r * 0.58, n)
    out.append((line, rad))
    if deep >= 4:
        return
    kids = (4, 3, 3, 2)[deep]
    for k in range(kids):
        s = (0.45 + 0.55 * (k + 1) / kids) if deep else 0.8 + 0.2 * k / kids
        at_ = np.array([np.interp(s, np.linspace(0, 1, n), line[:, i]) for i in range(3)])
        turn = rng.uniform(0, 6.28) if deep else 2 * math.pi * k / kids + rng.uniform(-0.3, 0.3)
        side = np.array((math.cos(turn), math.sin(turn), rng.uniform(0.15, 0.6)))
        grow(rng, at_, d * (0.55 if deep else 0.35) + side, float(np.interp(s, (0, 1), (r, r * 0.58))) * rng.uniform(0.56, 0.74), long * rng.uniform(0.60, 0.80), deep + 1, out)


def back_party_tree() -> Asset:
    """The old apple tree by the fire, bare, snow along its boughs, and in it as many coloured bulbs as he had string; the lead hangs down its trunk and goes over the snow to the socket beside the garden door."""
    a = Asset("back_party_tree")
    where = (1.05, 15.05)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(59)
        boughs: list[tuple[np.ndarray, np.ndarray]] = []
        if not far:  # its foot spreads into four roots before it goes under
            n = 20
            t = np.arange(n) / n * 2 * math.pi
            rows = [np.c_[r * (1 + k * np.cos(4 * t + 0.6) + 0.4 * k * np.sin(3 * t)) * np.cos(t), r * (1 + k * np.cos(4 * t + 0.6) + 0.4 * k * np.sin(3 * t)) * np.sin(t), np.full(n, z)] for r, k, z in ((0.27, 0.32, -0.06), (0.195, 0.22, 0.05), (0.145, 0.10, 0.18), (0.112, 0.02, 0.36))]
            m.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)], "bark_maple", (0.44, 0.40, 0.37, 0), smooth=True)
        grow(rng, np.array((0.0, 0.0, -0.1)), np.array((0.10, -0.06, 1.0)), 0.115, 1.35, 0, boughs)
        bark: Tint = (0.44, 0.40, 0.37, 0)
        for line, rad in boughs:
            if far and rad[0] < 0.012:
                continue
            m.tube(line, rad, "bark_maple", (4 if rad[0] > 0.03 else 3) if far else 14 if rad[0] > 0.06 else 9 if rad[0] > 0.025 else 5 if rad[0] > 0.011 else 3, bark)
            if not far and rad[0] > 0.011:  # snow on their backs where they lie flat enough
                d = np.gradient(line, axis=0)
                flat = np.linalg.norm(d[:, :2], axis=1) / np.linalg.norm(d, axis=1)
                for i in range(len(line) - 1):
                    if min(flat[i], flat[i + 1]) > 0.55 and rng.random() < 0.8:
                        q = np.array([line[i], (line[i] + line[i + 1]) / 2, line[i + 1]]) + (0, 0, rad[i] * 0.75)
                        m.tube(q, [rad[i] * 0.25, rad[i] * 0.8, rad[i] * 0.25], "snow", 5, caps=False)
        heap(m, (0, 0, -0.06), 0.42, 0.13, far, 2)
        green = plain("#12301c", "plastic")
        hues = ("red", "blue", "green", "orange", "amber")
        ends = [(line, rad) for line, rad in boughs if 0.012 < rad[0] < 0.062]
        count = 0
        last = None
        for i, (line, rad) in enumerate(ends):
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            t = np.linspace(0, run[-1], 5)
            under = np.stack([np.interp(t, run, line[:, k]) for k in range(3)], -1) - np.c_[0 * t, 0 * t, np.interp(t, run, rad) + 0.004 + 0.02 * np.sin(t / run[-1] * math.pi)]
            if not far:
                m.tube(under, 0.0034, "plastic", 4, green, caps=False)
                if last is not None and np.linalg.norm(under[0] - last) < 0.9:
                    m.tube(clay.smooth([last, (last + under[0]) / 2 - (0, 0, 0.05), under[0]], 5), 0.0034, "plastic", 4, green, caps=False)
            last = under[-1]
            for s in np.arange(0.12, run[-1] - 0.04, 0.27):
                c = np.array([np.interp(s, t, under[:, k]) for k in range(3)])
                way = np.array((rng.normal(0, 0.35), rng.normal(0, 0.35), -1.0))
                way /= np.linalg.norm(way)
                if not far:
                    m.push(tuple(c), yaw=math.degrees(math.atan2(way[0], -way[1])), pitch=math.degrees(math.acos(way[2])))
                    m.lathe([(0.0095, -0.002), (0.0105, 0.010), (0.0128, 0.027), (0.0108, 0.0295)], "plastic", 7, tint=green)
                    m.pop()
                    a.bulb("c9", hues[count % 5], tuple(c + way * 0.028), tuple(way), string=0, dead=bool(rng.random() < 0.06))
                count += 1
        if not far:  # its lead
            low = over("party", where[0], -where[1])
            spots = [(0.0, -0.13), (0.05, -0.6), (-0.10, -2.0), (0.02, -3.6), (-0.15, -5.2), (-0.30, -6.6), (-0.42, -7.16)]
            line = [(0.02, -0.11, 1.10), (0.03, -0.13, 0.55), *((x, y, float(low(x, y)) + 0.016) for x, y in spots), (-0.44, -7.19, 0.55), (-0.44, -7.21, 0.72)]
            m.tube(clay.smooth(line, 61), 0.0048, "rubber", 6, plain("#17351f", "rubber"), caps=False)
            m.bevel_box((-0.475, -7.25, 0.70), (-0.405, -7.205, 0.82), 0.006, "metal", plain("#9a9c98", "metal"))
            a.solid_circle((0, 0), 0.16)
    return both(a, draw)


ASSETS: list[Callable[[], Asset]] = [back_party_fire, back_party_log_a, back_party_log_b, back_party_chair, back_party_sled, back_party_crates, back_party_stump, back_party_sticks, back_party_tree]
_ = srgb
