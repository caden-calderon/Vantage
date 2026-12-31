"""Behind the grandmother's house: the sled run her husband built, made ready as on every Christmas Eve, for four who are grown up. Steps swept and ashed as far as the third, the run iced, a lantern of ice for each of them, a sled for each of them,
their bows in the colours of the mittens at the front. She has laid the birds' table for four as well. Axes and helpers: by_ladder.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from by_ladder import crumbs, over, rim
from handtools import loft
from pieces import bow
from shape import Array, Asset, Fine, both, clay, np, plain
from things import icicle, line, ridge

COLOURS = ("#9c2a2c", "#2c4f80", "#386a44", "#c79a34")
"""Of the four largest pairs on the line at the front."""
HIGH, HALF = 1.25, 0.50
"""The deck over the snow, and half the inner width of all of it."""
TREAD, RISE = 0.30, HIGH / 5
FRONT, BACK = -0.25, 0.90
"""The deck, from and to."""
WOOD, GREY = (1.0, 0.95, 0.84, 0.2), (1.0, 0.97, 0.92, 0.2)


def grain(m: Fine, first: int, at: Array, way: Array) -> None:
    """Turns the wood of all faces since `first` so that it runs along `way`, each piece out of another part of the tree."""
    v, off = np.vstack(m.verts), np.abs(at * (3.7, 2.9, 5.3)).sum() % 1.0
    for i in range(first, len(m.faces)):
        p = v[list(m.faces[i])]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        w = np.cross(n, way)
        if np.linalg.norm(w) < 1e-9:  # an end
            continue
        w /= np.linalg.norm(w)
        m.uvs[i] = np.stack([(p - at) @ w + off + 0.13 * int(abs(n).argmax()), (p - at) @ way + 1.7 * off], -1)


def beam(m: Fine, a: Sequence[float], b: Sequence[float], w: float, d: float, far: bool, tint: tuple[float, ...] = WOOD, up: Sequence[float] = (0, 0, 1), mat: str = "wood_raw") -> None:
    """A sawn piece from a to b, w across and d along `up`, its edges broken."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = (b - a) / np.linalg.norm(b - a)
    x = np.cross(y, up)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    fr = np.eye(4)
    fr[:3, :3], fr[:3, 3] = np.stack([x, y, z], -1), a
    m.frames.append(m.frames[-1] @ fr)
    size = (-w / 2, 0, -d / 2), (w / 2, float(np.linalg.norm(b - a)), d / 2)
    first, x0 = len(m.faces), m.world((0, 0, 0))
    m.box(*size, mat, tint) if far or min(w, d) < 0.02 else m.bevel_box(*size, 0.005, mat, tint)
    grain(m, first, x0, m.turned((0, 1, 0)))
    m.pop()


def nail(m: Fine, at: Sequence[float], out: Sequence[float], r: float = 0.0055) -> None:
    """The head of one, its rust run a little into the grain."""
    o = np.asarray(out, float)
    u = np.cross(o, (0.31, 0.9, 0.29))
    u /= np.linalg.norm(u)
    w, t = np.cross(o, u), np.arange(7) * 0.8976
    m.add(np.asarray(at, float) + o * 0.0012 + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w), [range(7)], "metal", (0.20, 0.16, 0.13, 0))


def slide(y: Array) -> Array:
    """How high the chute's boards lie at y: off the deck in a curve, down, and out flat."""
    pts = np.array([(BACK, HIGH), (1.15, 1.215), (1.5, 1.075), (3.3, 0.33), (3.9, 0.125), (4.4, 0.045), (4.8, 0.03)])
    p = clay.smooth(pts, 60)
    return np.interp(y, p[:, 0], p[:, 1])


def bed(m: Fine, x0: float, x1: float, y0: float, y1: float, z: float, thick: float, far: bool, seed: int) -> None:
    """Snow on boards: thin, its corners round, its edge drawn back here more and there less, where it ends in crumbs on the wood."""
    ph = np.random.default_rng(seed).uniform(0, 6.28, 8)
    n = 20 if far else 72
    t = np.arange(n + 1) / n * 2 * np.pi
    c, s = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.42, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.42
    w, d = (x1 - x0) / 2, (y1 - y0) / 2
    back = 0.020 + 0.012 * np.sin(3 * t + ph[0]) + 0.009 * np.sin(7 * t + ph[1]) + 0.006 * np.sin(13 * t + ph[2]) + 0.004 * np.sin(29 * t + ph[3])
    rows, blue = [], []
    for e, h, b in ((0, 0.0, 0.0), (0.05, 0.6, 0.5), (0.12, 0.9, 0.5), (1, 1.0, 0.5)) if far else ((0, 0.02, 0.0), (0.012, 0.26, 0.16), (0.030, 0.55, 0.36), (0.060, 0.80, 0.5), (0.105, 0.95, 0.5), (0.5, 1.0, 0.5), (1, 1.0, 0.5)):
        # Inward by e metres; the last rows by a share of what is left, down to a line along the middle.
        k = e if e < 0.2 else min(w, d) * (0.88 if e < 1 else 1.0)
        inset = back * (1 - min(k / min(w, d), 1)) + k
        x, y = np.maximum(w - inset, 0) * c, np.maximum(d - inset, 0) * s
        lump = 1 + 0.17 * np.sin(x * 7.3 + ph[4] + 1.5 * np.sin(y * 5 + ph[5])) + 0.11 * np.sin(y * 13 + ph[6] + x * 3) + 0.06 * np.sin(x * 27 + ph[7])
        rows.append(np.stack([(x0 + x1) / 2 + x, (y0 + y1) / 2 + y, z + 0.001 + thick * h * lump], -1))
        blue.append(np.full(n + 1, b))
    v, b = np.vstack(rows), np.concatenate(blue)
    m.add(v, [(i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j) for i in range(len(rows) - 1) for j in range(n)], "snow", np.c_[np.full((len(v), 2), 0.5), b, np.zeros(len(v))], v[:, :2], smooth=True)


def back_grandmother_ramp() -> Asset:
    """Five steps, a deck with a rail, a chute between boards and a run beyond it that goes off among the trees, all of it iced with the watering can and not a scratch in it. A pail of ash on the third step, the broom against the rail, two steps still to do."""
    a = Asset("back_grandmother_ramp")
    low = over("grandmother", -1.4, -12.0)
    bend = lambda y: 0.10 * np.sin(np.clip((y - 4.5) / 7, 0, 1.2) * 2.6)
    """Where the run's middle is: it leaves the straight a little."""

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(12)
        foot = FRONT - 5 * TREAD
        o = HALF + 0.055  # middle of the posts
        # Posts, from below the snow up to the rail; those of the chute only as high as it is
        for s in (-1, 1):
            for y in (FRONT + 0.05, BACK - 0.05):
                beam(m, (s * o, y, float(low(s * o, y)) - 0.12), (s * o, y, HIGH + 0.86), 0.09, 0.09, far, GREY, (0, 1, 0))
            for y in (2.05, 3.05):
                beam(m, (s * o, y, float(low(s * o, y)) - 0.12), (s * o, y, float(slide(y)) + 0.10), 0.09, 0.09, far, GREY, (0, 1, 0))
            beam(m, (s * o, foot + 0.12, -0.1), (s * o, foot + 0.12, RISE + 0.84), 0.09, 0.09, far, GREY, (0, 1, 0))
            # Rails: along the deck twice, down beside the steps once
            x = s * (o - 0.06)
            for z in (0.80, 0.42):
                beam(m, (x, FRONT, HIGH + z), (x, BACK, HIGH + z), 0.028, 0.09, far)
            beam(m, (x, foot + 0.06, RISE + 0.76), (x, FRONT + 0.08, HIGH + 0.80), 0.028, 0.09, far)
            beam(m, (s * o, FRONT + 0.02, 0.16), (s * o, BACK - 0.02, HIGH - 0.14), 0.026, 0.09, far, GREY)  # what keeps it from leaning
            # Stringer and side boards
            beam(m, (s * (o - 0.03), foot + 0.02, RISE - 0.22), (s * (o - 0.03), FRONT + 0.02, HIGH - 0.13), 0.036, 0.21, far, GREY)
            q = np.array([BACK, 1.5, 2.4, 3.3, 4.35]) if far else np.array([BACK, 1.05, 1.25, 1.5, 2.1, 2.7, 3.3, 3.7, 4.05, 4.35])
            z = slide(q)
            for k in ((s * (HALF + 0.026), 1), (s * HALF, -1)):  # a board seen from outside and from within
                v = np.vstack([np.c_[np.full(len(q), k[0]), q, z - 0.07], np.c_[np.full(len(q), k[0]), q, z + 0.15]])
                n = len(q)
                f = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
                m.add(v, f if k[1] * s > 0 else [w[::-1] for w in f], "planks", WOOD, np.c_[v[:, 2] - np.tile(z, 2) + 0.3, v[:, 1]])
            n = len(q)
            v = np.vstack([np.c_[np.full(n, x_), q, z + 0.15] for x_ in (s * HALF, s * (HALF + 0.026))])
            m.add(v, [(i, i + 1, n + i + 1, n + i)[:: -s] for i in range(n - 1)], "planks", WOOD)
            # Snow on what nobody has wiped: rails and side boards, gaps where a hand went up with the broom
            if not far:
                ridge(m, [(x, y, HIGH + 0.845) for y in np.linspace(FRONT + 0.02, BACK - 0.02, 8)], 0.036, 0.045, far, 3 + s)
                ridge(m, [(s * (HALF + 0.013), y, float(slide(y)) + 0.15) for y in np.linspace(BACK + 0.06, 4.3, 20)], 0.034, 0.038, far, 5 + s)
                ridge(m, [(x, y, RISE + 0.805 + (y - foot - 0.06) * (HIGH + 0.04 - RISE) / (FRONT + 0.02 - foot)) for y in (np.linspace(FRONT - 0.62, FRONT, 7) if s > 0 else np.linspace(foot + 0.1, FRONT, 13))], 0.034, 0.036, far, 8 + s)
                for y in (FRONT + 0.05, BACK - 0.05):
                    ridge(m, [(s * o, y + d, HIGH + 0.862) for d in np.linspace(-0.045, 0.045, 5)], 0.092, 0.055, far, 9)
                rim(m, (s * o, foot + 0.12), 0.09, 0.05, 0.10, far, 4 + s, 14)
            if not far:  # Nailed two by two
                e = o + 0.0455
                for y in (FRONT + 0.05, BACK - 0.05):
                    for z in (HIGH - 0.02, HIGH + 0.41, HIGH + 0.79):
                        for d in (-0.018, 0.018):
                            nail(m, (s * e, y + d, z + 0.6 * d), (s, 0, 0))
                for y in (1.02, 2.05, 3.05, 4.1):
                    for d in (-0.03, 0.05):
                        nail(m, (s * (HALF + 0.026), y + 0.05, float(slide(y + 0.05)) + d), (s, 0, 0))
        # Steps
        for k in range(5):
            y, z = foot + k * TREAD, (k + 1) * RISE
            if not far and k < 3:
                for x_ in (-HALF + 0.03, HALF - 0.03):
                    for d in (0.05, 0.10, 0.19, 0.25):
                        nail(m, (x_, y + d, z), (0, 0, 1))
            for d in (0.0, 0.145):
                beam(m, (-HALF, y + 0.07 + d, z - 0.02), (HALF, y + 0.07 + d, z - 0.02), 0.138, 0.04, far, WOOD, (0, 0, 1))
            if k > 2:  # not yet
                bed(m, -HALF + 0.005, HALF - 0.005, y - 0.012, y + 0.298, z, 0.044, far, k)
            elif not far:
                for _ in range(26):  # ash, thrown from a scoop: it lies in dabs and thins out
                    u, w, r = float(rng.normal(0.02, 0.2)), float(rng.uniform(0.02, 0.26)), float(rng.uniform(0.006, 0.030))
                    if abs(u) > HALF - 0.05:
                        continue
                    t = np.arange(7) * 0.898 + rng.uniform(0, 1)
                    q = r * rng.uniform(0.55, 1.2, 7)
                    m.add(np.c_[u + 1.5 * q * np.cos(t), y + np.clip(w + q * np.sin(t), 0.004, 0.278), np.full(7, z + 0.0012)], [range(7)], "concrete", (0.085, 0.08, 0.078, 0))
        # The deck, planks across, snow over all of it, and the lip where one sits down
        for i in range(4 if far else 8):
            d = (BACK - FRONT) / (4 if far else 8)
            beam(m, (-HALF - 0.01, FRONT + (i + 0.5) * d, HIGH - 0.02), (HALF + 0.01, FRONT + (i + 0.5) * d, HIGH - 0.02), d - 0.008, 0.04, far, WOOD)
        bed(m, -HALF + 0.015, HALF - 0.015, FRONT - 0.005, BACK - 0.13, HIGH, 0.055, far, 21)
        # Ice: poured from the lip down, over the chute and out over the snow, dished, thicker at the sides
        y = np.r_[np.linspace(BACK - 0.14, 1.5, 3 if far else 7), np.linspace(1.5, 4.8, 5 if far else 12)[1:], np.linspace(4.8, 11.6, 6 if far else 20)[1:]]
        u = np.linspace(-1, 1, 4 if far else 9)
        U, Y = np.meshgrid(u, y)
        out = np.clip((Y - 4.4) / 0.8, 0, 1)
        end = np.clip((Y - 9.8) / 1.8, 0, 1)
        X = U * (HALF - 0.012 + 0.05 * out - 0.26 * end) + bend(Y)
        base = np.maximum(slide(np.minimum(Y, 4.8)) + 0.012, 0) * (1 - out) + (low(bend(Y) + 0 * X, Y) + 0.035) * out
        Z = base + 0.036 * U**4 + 0.004 * np.sin(Y * 3.1) * (1 - np.abs(U))
        Z = np.where(Y < BACK + 0.02, HIGH + 0.012 + 0.036 * U**4, Z) - 0.10 * end**1.5
        n = len(u)
        m.add(np.stack([X, Y, Z], -1).reshape(-1, 3), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(y) - 1) for i in range(n - 1)], "ice", np.c_[np.repeat((0.80 + 0.20 * U**2 + 0.05 * np.sin(Y * 2.3 + 2 * U)).reshape(-1, 1), 3, 1) * (1.0, 0.98, 0.95), np.zeros(U.size)], np.stack([X, Y], -1).reshape(-1, 2), smooth=True)
        # Banks of the run, patted with a shovel, lower and lower
        for s in (-1, 1):
            y = np.linspace(4.15, 11.9, 8 if far else 30)
            tall = 0.13 * np.clip((12.1 - y) / 5, 0.12, 1) * (1 + 0.14 * np.sin(y * 3.7 + s) + 0.08 * np.sin(y * 9.1))
            rows = ((-0.07, 0.03), (0.0, 0.70), (0.08, 1.0), (0.20, 0.72), (0.40, -0.55)) if not far else ((-0.07, 0.0), (0.08, 1.0), (0.40, -0.55))
            wide = HALF + 0.055 - 0.16 * np.clip((y - 9.8) / 1.8, 0, 1)
            v = np.vstack([np.c_[bend(y) + s * (wide + d + 0.02 * np.sin(y * 5 + 9 * d)), y, low(bend(y) + s * (wide + d), y) + np.where(h < 0, -0.06, h * tall + 0.03)] for d, h in rows])
            n = len(y)
            m.add(v, [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j)[:: -s] for i in range(len(rows) - 1) for j in range(n - 1)], "snow", uv=v[:, :2], smooth=True)
        if far:
            return
        for t in ((-0.32, 0.17), (-0.1, 0.1), (0.21, 0.2), (0.38, 0.11)):  # where the can dripped over the lip of the deck's boards
            icicle(m, (t[0], BACK - 0.01, HIGH - 0.04), t[1], 0.009, 6)
        # The pail, a third full, its scoop in it
        m.push((0.27, foot + 2 * TREAD + 0.15, 3 * RISE), yaw=30)
        tin = plain("#a8acac", "metal")
        m.lathe([(0.095, 0.0), (0.098, 0.004), (0.098, 0.018), (0.095, 0.022), (0.122, 0.225), (0.127, 0.229), (0.127, 0.236), (0.121, 0.238), (0.118, 0.23), (0.103, 0.09)], "metal", 26, tint=tin)
        t = np.linspace(0, 2 * np.pi, 23)[:-1]
        rows = np.vstack([np.c_[0.1035 * np.cos(t), 0.1035 * np.sin(t), 0.095 + 0.012 * np.sin(2 * t)], np.c_[0.05 * np.cos(t), 0.05 * np.sin(t), 0.125 + 0.01 * np.sin(3 * t)], [(0.01, 0, 0.13)]])
        k = len(t)
        m.add(rows, [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [(k + i, k + (i + 1) % k, 2 * k) for i in range(k)], "concrete", (0.15, 0.145, 0.14, 0), smooth=True)
        m.tube(clay.smooth([(0.124, 0, 0.21), (0.128, 0.05, 0.19), (0.09, 0.128, 0.165), (0, 0.158, 0.15), (-0.09, 0.128, 0.165), (-0.128, 0.05, 0.19), (-0.124, 0, 0.21)], 17), 0.003, "metal", 6, tin)
        m.push((-0.02, -0.02, 0.115), yaw=200, pitch=62)  # it stands in the ash by itself
        loft(m, [((0, 0.02, 0), (0.032, 0, 0), (0, 0, 0.012), 3), ((0, 0.10, 0), (0.036, 0, 0), (0, 0, 0.016), 3), ((0, 0.13, 0.004), (0.02, 0, 0), (0, 0, 0.012), 2), ((0, 0.15, 0.006), (0.008, 0, 0), (0, 0, 0.007), 2), ((0, 0.27, 0.012), (0.0085, 0, 0), (0, 0, 0.0085), 2)], "metal", tin, 14)
        m.pop()
        m.pop()
        # The broom, let go of for a moment
        m.push((-0.31, foot + 3 * TREAD - 0.02, 3 * RISE), yaw=0, pitch=-6, roll=-13.5)
        m.tube([(0, 0, 0.26), (0, 0, 1.36)], 0.0125, "paint", 12, plain("#c0a276", "paint"))
        straw = plain("#cdb273", "cloth_plain")
        loft(m, [((0, 0, z), (w_, 0, 0), (0, d_, 0), 2.6) for z, w_, d_ in ((0.004, 0.17, 0.030), (0.12, 0.152, 0.036), (0.22, 0.108, 0.036), (0.29, 0.045, 0.028), (0.35, 0.018, 0.018))], "cloth_plain", straw, 20)
        for z, w_ in ((0.185, 0.128), (0.225, 0.108)):
            m.tube([(w_ * math.cos(q), 0.0375 * math.sin(q), z) for q in np.linspace(0, 2 * np.pi, 19)], 0.0028, "cloth_plain", 5, plain("#a8483a", "cloth_plain"), caps=False)
        m.pop()
    both(a, draw, 0)
    foot = FRONT - 5 * TREAD
    for s in (-1, 1):
        a.solid_box(min(s * 0.45, s * 0.6), foot, max(s * 0.45, s * 0.6), 4.3, 2.0)
    for k in range(5):
        a.solid_box(-0.5, foot + k * TREAD, 0.5, foot + (k + 1) * TREAD, (k + 1) * RISE)
    a.solid_box(-0.5, FRONT, 0.5, 1.6, HIGH)
    a.solid_box(-0.5, 1.6, 0.5, 3.0, 0.9)
    return a


def sled(m: Fine, k: float, hue: str, far: bool, seed: int) -> None:
    """Ash slats on steel runners, turned up in front; his make, each a size smaller than the last. Lies along y, nose toward -y, 1.16 m at k 1."""
    steel, slat = plain("#6a6e72", "metal"), (0.66, 0.74, 0.86, 0)
    m.push(scale=k)
    for x, w, y0 in ((0, 0.092, -0.50), (-0.108, 0.082, -0.47), (0.108, 0.082, -0.47)):
        path = [(x, 0.55, 0.166), (x, -0.30, 0.166), (x, y0 + 0.07, 0.19), (x, y0 - 0.05, 0.25)]  # steamed and bent up at the nose
        p = np.array(path) if far else clay.smooth(path, 9)
        v = np.vstack([p + (d * w / 2, 0, h) for d, h in ((-1, 0), (-0.86, 0.013), (0.86, 0.013), (1, 0))])
        n = len(p)
        m.add(v, [(i * n + j, i * n + j + 1, ((i + 1) % 4) * n + j + 1, ((i + 1) % 4) * n + j) for i in range(4) for j in range(n - 1)], "oak", slat, smooth=False)
        m.add(v[[n * i + n - 1 for i in range(4)]], [range(4)], "oak", slat)
    if not far:
        for y in (-0.36, -0.335):  # two lines of the colour that is hers, or his
            m.box((-0.148, y, 0.1805), (0.148, y + 0.014, 0.1815), "paint", plain(hue, "paint"), skip="b")
        for y in (-0.22, 0.14, 0.46):
            for x in (-0.108, 0, 0.108):
                nail(m, (x, y, 0.1795), (0, 0, 1), 0.0065)
    for y in (-0.22, 0.14, 0.46):
        m.box((-0.175, y - 0.02, 0.138), (0.175, y + 0.02, 0.166), "oak", (0.56, 0.62, 0.72, 0))
    for s in (-1, 1):
        path = [(s * 0.165, 0.60, 0.05), (s * 0.165, 0.52, 0.012), (s * 0.165, -0.30, 0.012), (s * 0.165, -0.50, 0.05), (s * 0.163, -0.575, 0.13), (s * 0.158, -0.555, 0.222), (s * 0.15, -0.50, 0.246)]
        m.tube(clay.smooth(path, 7 if far else 22), 0.0085, "metal", 4 if far else 9, steel)
        for y in (-0.22, 0.14, 0.46):
            m.tube([(s * 0.165, y - 0.04, 0.014), (s * 0.158, y, 0.142), (s * 0.165, y + 0.04, 0.014)] if not far else [(s * 0.165, y, 0.014), (s * 0.158, y, 0.142)], 0.0065, "metal", 3 if far else 7, steel, caps=False)
    m.tube([(-0.16, -0.553, 0.222), (0.16, -0.553, 0.222)], 0.011, "oak", 5 if far else 10, slat)
    m.pop()


def back_grandmother_sleds() -> Asset:
    """Four of them against a rail he put up for them, the largest first, tails in the snow, brushed clean, a new bow on each."""
    a = Asset("back_grandmother_sleds")
    sizes = (1.0, 0.89, 0.78, 0.66)
    xs = (-0.86, -0.30, 0.22, 0.68)

    def draw(m: Fine, far: bool) -> None:
        for x in (-1.12, 0.96):
            beam(m, (x, 0.30, -0.15), (x, 0.30, 0.80), 0.09, 0.09, far, GREY, (0, 1, 0))
        beam(m, (-1.24, 0.24, 0.62), (1.08, 0.24, 0.62), 0.035, 0.10, far)
        if not far:
            ridge(m, line((-1.22, 0.24, 0.67), (1.06, 0.24, 0.67), 24), 0.045, 0.05, far, 2)
            for x in (-1.12, 0.96):
                rim(m, (x, 0.30), 0.075, 0.05, 0.1, far, 3, 13)
                ridge(m, [(x + d, 0.30, 0.80) for d in np.linspace(-0.045, 0.045, 5)], 0.09, 0.05, far, 5)
        for i, (x, k, hue) in enumerate(zip(xs, sizes, COLOURS)):
            lean = (15, 13.5, 16, 14)[i]
            m.push((x, 0.0, -0.045), yaw=180 + (2, -3, 1.5, -2)[i])  # its deck toward the house, its back on the rail
            # Runners behind, on the rail: how far its foot stands out follows from the lean.
            z = 0.60 / math.cos(math.radians(lean))
            m.push((0, -0.224 + z * math.sin(math.radians(lean)) + 0.012 * k, 0), pitch=-90 + lean)
            m.push((0, -0.60 * k, -0.012 * k))
            sled(m, k, hue, far, i)
            m.pop()
            m.pop()
            m.pop()
            if not far:
                # The bow sits on its crossbar, where one takes hold of it
                t = math.radians(lean)
                h = (0.60 + 0.553) * k
                m.push((x + (0.01, -0.008, 0.006, 0)[i], 0.224 - z * math.sin(t) - 0.012 * k + math.sin(t) * h - math.cos(t) * 0.236 * k, -0.045 + h * math.cos(t) + math.sin(t) * 0.236 * k), pitch=-lean, yaw=(2, -3, 1.5, -2)[i])
                bow(m, 0.125 * (0.8 + 0.2 * k), "cloth_plain", plain(hue, "cloth_plain"), 0.036, (0.20 * k, 0.24 * k))
                m.pop()
                rim(m, (x, 0.05), 0.17 * k, 0.035, 0.09, far, i + 6, 20)
    both(a, draw, 0)
    a.solid_box(-1.2, -0.1, 1.05, 0.36, 1.1)
    return a


def back_grandmother_light() -> Asset:
    """A lantern of ice: a pail of water left out until its wall was as thick as two fingers, tipped out, the water poured off, a candle set in it."""
    a = Asset("back_grandmother_light")

    def draw(m: Fine, far: bool) -> None:
        n = 10 if far else 36
        t = np.arange(n + 1) / n * 2 * np.pi
        prof = ((0.150, -0.03), (0.150, 0.0), (0.1475, 0.04), (0.145, 0.075), (0.1425, 0.11), (0.1395, 0.15), (0.136, 0.195), (0.131, 0.243), (0.121, 0.266)) if not far else ((0.150, -0.03), (0.143, 0.10), (0.131, 0.262))
        z = np.array([q for _, q in prof])
        T, Z = np.meshgrid(t, z)
        crack = np.sin(3 * T + 1 + 9 * Z) * np.sin(7 * T + 2) + 0.6 * np.sin(13 * T + 11 * Z)
        R = np.array([q for q, _ in prof])[:, None] * (1 + 0.010 * np.sin(4 * T + 5 * Z) + (0 if far else 0.006) * np.sin(11 * T))
        v = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
        # Clear ice, bubbles in it, a candle behind: nearly white low round the flame, paler and blue toward the top, every crack a line of light, and one where the rim turns over.
        flame = np.exp(-(((Z - 0.085) / 0.062) ** 2))
        grain = np.random.default_rng(15).uniform(0.78, 1.22, Z.shape) if not far else 1.0
        up = np.clip((Z - 0.12) / 0.13, 0, 1)
        much = np.clip(0.20 + 0.80 * flame + 0.20 * (Z > 0.25), 0, 1) * np.clip(0.88 + 0.34 * np.clip(crack, -0.4, 1.4), 0.5, 1.5) * grain
        up = up[..., None]
        c = np.array((1.0, 0.74, 0.40)) * (1 - up) + np.array((0.62, 0.72, 0.84)) * up
        j = n + 1
        faces = [(i * j + k, i * j + k + 1, (i + 1) * j + k + 1, (i + 1) * j + k) for i in range(len(prof) - 1) for k in range(n)]
        m.add(v, faces, "lit", np.c_[c.reshape(-1, 3), 0.155 * much.ravel()], smooth=True)
        # The rim, and down inside it
        rows = ((0.121, 0.266, 0.030), (0.104, 0.264, 0.045), (0.094, 0.250, 0.085), (0.088, 0.16, 0.16), (0.085, 0.045, 0.10)) if not far else ((0.131, 0.262, 0.03), (0.09, 0.25, 0.08), (0.08, 0.1, 0.12))
        v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, h)] for r, h, _ in rows])
        a_ = np.repeat([g for *_, g in rows], n + 1)
        m.add(v, [(i * j + k, i * j + k + 1, (i + 1) * j + k + 1, (i + 1) * j + k) for i in range(len(rows) - 1) for k in range(n)], "lit", np.c_[np.tile((1.0, 0.76, 0.44), (len(v), 1)), a_ * 1.5], smooth=True)
        m.add(np.c_[0.086 * np.cos(t[:-1]), 0.086 * np.sin(t[:-1]), np.full(n, 0.045)], [range(n)], "lit", (1.0, 0.72, 0.38, 0.22))
        if far:
            return
        m.lathe([(0.0205, 0.045), (0.021, 0.05), (0.0205, 0.108), (0.017, 0.111), (0.004, 0.105)], "lit", 16, tint=(1.0, 0.62, 0.28, 0.16))
        m.tube([(0, 0, 0.105), (0.001, 0, 0.117)], 0.0012, "cloth_plain", 5, (0.05, 0.04, 0.04, 0))
        m.lathe([(0.0005, 0.113), (0.0055, 0.121), (0.0066, 0.130), (0.0045, 0.144), (0.0018, 0.156), (0.0002, 0.163)], "lit", 12, tint=(1.0, 0.66, 0.26, 0.95))
        # It has sunk in a little: a wet rim round its foot
        rim(m, (0, 0), 0.215, 0.026, 0.09, far, 7, 36)
        for k in range(12):
            q = k / 12 * 2 * np.pi
            m.add(np.array([(r * math.cos(q + e), r * math.sin(q + e), 0.006) for r, e in ((0.148, 0), (0.185, 0), (0.185, 0.5236), (0.148, 0.5236))]), [(0, 1, 2, 3)], "ice", (0.6, 0.62, 0.64, 0), smooth=True)
    both(a, draw, 0)
    a.lamp("candle", (0, 0, 0.20), 0.085, (1, 0.45, 0.13), 0.09)
    a.sound("back_ice", (0, 0, 0.2))
    return a


def back_grandmother_table() -> Asset:
    """The birds' table, a small house without walls on a post, a tin collar on it against the cats she feeds as well. It is laid: a crocheted round, four saucers from the dolls' house service, each with the same on it."""
    a = Asset("back_grandmother_table")
    top = 1.30

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(6)
        beam(m, (0, 0, -0.2), (0, 0, top - 0.03), 0.075, 0.075, far, GREY, (0, 1, 0))
        if not far:
            m.lathe([(0.165, 0.74), (0.168, 0.745), (0.055, 0.87), (0.052, 0.875)], "metal", 26, tint=plain("#a8acac", "metal"))
            m.lathe([(0.052, 0.872), (0.165, 0.742)], "metal", 26, tint=plain("#6a6c6c", "metal"))
            for s in (-1, 1):
                beam(m, (s * 0.03, 0, top - 0.26), (s * 0.19, 0, top - 0.035), 0.03, 0.045, far, GREY, (0, 1, 0))
            rim(m, (0, 0), 0.075, 0.07, 0.12, far, 2, 16)
        w, d = 0.31, 0.245
        m.box((-w, -d, top - 0.025), (w, d, top), "planks", WOOD)
        for s in (-1, 1):
            beam(m, (-w - 0.01, s * d, top + 0.008), (w + 0.01, s * d, top + 0.008), 0.02, 0.05, far)
            beam(m, (s * w, -d, top + 0.008), (s * w, d, top + 0.008), 0.02, 0.05, far)
            for q in (-1, 1):
                beam(m, (s * (w - 0.03), q * (d - 0.03), top), (s * (w - 0.03), q * (d - 0.03), top + 0.30), 0.028, 0.028, far, WOOD, (0, 1, 0))
        # Roof: two boards on the slant, snow on them
        e, h, g = d + 0.09, 0.27, 0.45
        for s in (-1, 1):
            lo, hi = np.array((0, s * e, top + h)), np.array((0, 0, top + g))
            q = [lo + (-w - 0.07, 0, 0), lo + (w + 0.07, 0, 0), hi + (w + 0.07, 0, 0), hi + (-w - 0.07, 0, 0)]
            m.poly([tuple(v) for v in (q if s < 0 else q[::-1])], "planks", GREY)
            m.poly([tuple(v - (0, 0, 0.018)) for v in (q[::-1] if s < 0 else q)], "planks", GREY)
            m.poly([tuple(v) for v in ([q[0] - (0, 0, 0.018), q[1] - (0, 0, 0.018), q[1], q[0]] if s < 0 else [q[1] - (0, 0, 0.018), q[0] - (0, 0, 0.018), q[0], q[1]])], "planks", WOOD)
            m.snow([tuple(v) for v in (q if s < 0 else (q[1], q[0], q[3], q[2]))], 0.075, 0.02, 0.5 if far else 0.14, 0.01, 4 + s)
        for s in (-1, 1):
            q = [(s * (w + 0.0), -e + 0.03, top + h + 0.0), (s * (w + 0.0), e - 0.03, top + h + 0.0), (s * (w + 0.0), 0, top + g - 0.02)]
            m.poly(q if s > 0 else q[::-1], "planks", WOOD)
            m.poly(q[::-1] if s > 0 else q, "planks", WOOD)
        if far:
            return
        # The cloth: the crochet's rounds are cut out of the picture, so it is one flat round lying on the board
        t = np.arange(28) / 28 * 2 * np.pi
        r = 0.195 * (1 + 0.035 * np.cos(14 * t))
        m.add(np.c_[1.15 * r * np.cos(t), r * np.sin(t), np.full(28, top + 0.0022)], [range(28)], "lace", (0.6, 0.59, 0.56, 0))
        for x, y in ((-0.145, -0.095), (0.14, -0.09), (-0.135, 0.095), (0.145, 0.1)):
            m.push((x, y, top + 0.003))
            m.lathe([(0.021, 0), (0.024, 0.001), (0.042, 0.0085), (0.0445, 0.0095), (0.043, 0.0108), (0.026, 0.0045), (0.0004, 0.004)], "glaze", 24, tint=plain("#dcd8cc", "glaze"))
            m.lathe([(0.0405, 0.0101), (0.0432, 0.0112)], "glaze", 24, tint=plain("#a84a50", "glaze"))
            for i in range(13):  # sunflower seeds, a crumb of suet, half a nut
                q, e_ = rng.uniform(0, 6.28), 0.021 * math.sqrt(rng.uniform())
                m.push((e_ * math.cos(q), e_ * math.sin(q), 0.0065 + 0.0035 * (i > 7)), yaw=float(rng.uniform(0, 360)), pitch=float(rng.uniform(-14, 14)))
                m.lathe([(0.0004, -0.0055), (0.0028, -0.001), (0.0004, 0.006)], "plastic", 6, tint=plain("#2a2420" if i % 5 else "#c89a5a"))
                m.pop()
            m.pop()
        m.push((0.0, 0.01, top + 0.003))  # in the middle the half of an apple, on its back
        m.lathe([(0.0004, 0.0), (0.02, 0.003), (0.034, 0.018), (0.036, 0.030)], "plastic", 20, tint=plain("#a83a28"))
        m.lathe([(0.036, 0.030), (0.0345, 0.0312), (0.012, 0.0305), (0.0004, 0.029)], "plastic", 20, tint=plain("#dcd0a0"))
        m.pop()
        # A ball of suet on a string from the ridge's end
        m.tube([(w + 0.05, 0, top + g - 0.03), (w + 0.05, 0, top + 0.235)], 0.0016, "cloth_plain", 5, plain("#b8a888", "cloth_plain"), caps=False)
        m.push((w + 0.05, 0, top + 0.20))
        m.lathe([(0.0005, -0.036), (0.020, -0.031), (0.033, -0.013), (0.036, 0.004), (0.028, 0.022), (0.012, 0.034), (0.0005, 0.036)], "wool", 16, tint=plain("#b8a27c", "wool"))
        m.pop()
        crumbs(m, np.array([(0.2, -0.33, 0.0), (0.26, -0.28, 0.004), (0.05, -0.36, 0.0)]), np.array((0.014, 0.02, 0.012)), 3)
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.10, 1.7)
    return a


ASSETS: list[Callable[[], Asset]] = [back_grandmother_ramp, back_grandmother_sleds, back_grandmother_light, back_grandmother_table]
