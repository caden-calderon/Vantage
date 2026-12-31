"""Steps, rails, posts, ironwork, and the small boxes screwed to a house."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from kit import PLAIN
from roof import Roof, heap
from shell import BLACK, WHITE, House, Tint, hue, square


def stoop(h: House, x0: float, x1: float, back: float, deep: float, z: float, risers: int, tread: float = 0.28, steps: tuple[float, float] | None = None, mat: str = "brick", tint: Tint = PLAIN, top: str = "concrete",
          top_tint: Tint = PLAIN, snow: float = 0.055, solid: bool = True, closed: bool = False) -> list[tuple[float, float]]:
    """A platform against the wall at y = back and steps down from its front. Gives the (y, z) of every nosing, from the platform down."""
    m, front = h.m, back - deep
    a, b = steps or (x0, x1)
    m.box((x0, front, -0.3), (x1, back, z - 0.06), mat, tint, skip="bt" if closed else "kbt")
    m.box((x0 - 0.02, front - 0.025, z - 0.06), (x1 + 0.02, back, z), top, top_tint, skip="k" if h.fine else "kb")
    heap(h, x0 - 0.02, x1 + 0.02, front - 0.025, back - 0.01, z, snow, 0.012, 0.45, coarse=True, seed=1.1)
    if solid and h.fine:
        h.a.solid_box(x0, front, x1, back, z + snow * 0.6)
    noses = [(front, z)]
    for k in range(1, risers):
        t, y = z * (risers - k) / risers, front - k * tread
        m.box((a, y, -0.3), (b, y + tread, t - 0.04), mat, tint, skip="kbt")
        m.box((a - 0.015, y - 0.02, t - 0.04), (b + 0.015, y + tread, t), top, top_tint, skip="kb")
        # The middle has been walked on since: thinner there.
        heap(h, a - 0.01, b + 0.01, y - 0.02, y + tread, t, snow * 0.9, 0.01, 0.5, coarse=True, seed=k * 0.7)
        if solid and h.fine:
            h.a.solid_box(a, y, b, y + tread, t + snow * 0.6)
        noses.append((y, t))
    return noses


def back_stoop(h: House, x0: float, x1: float, wall: float, z: float, risers: int, snow: float = 0.1, rails: Sequence[int] = (), used: bool = False) -> None:
    """The kitchen door's step, behind the house: nobody has been out there today. rails: -1 and or 1, left and right as one comes to it. used: the door stands open, and one walks down it."""
    with h.at((0, wall, 0), 180):
        noses = stoop(h, -x1, -x0, 0, 1.0, z, risers, mat="concrete", snow=0.03 if used else snow, solid=not used)
        if used and h.fine:
            for k in range(risers):
                h.a.floor([(-x1, -1.0 - 0.3 * k), (-x0, -1.0 - 0.3 * k), (-x0, 0.0 if k == 0 else -0.7 - 0.3 * k), (-x1, 0.0 if k == 0 else -0.7 - 0.3 * k)], z * (risers - k) / risers + 0.02, "snow")
        for s in rails:
            x = -x1 + 0.06 if s < 0 else -x0 - 0.06
            rail(h, [(x, -0.03, z), (x, noses[0][0] + 0.04, z), (x, noses[-1][0] + 0.06, noses[-1][1])], snow=0.06)


def bar(h: House, a: Sequence[float], b: Sequence[float], w: float, mat: str, tint: Tint) -> None:
    """A thin square bar."""
    square(h.m, [a, b], w * 0.72, mat, tint, 4 if h.fine else 3)


def rail(h: House, path: Sequence[Sequence[float]], tall: float = 0.86, kind: str = "iron", snow: float = 0.05, tint: Tint | None = None, posts: bool = True, solid: bool = True) -> None:
    """Along the floor line `path`: posts at its corners, balusters between, a snowed-over hand rail."""
    m = h.m
    wood = kind == "wood"
    t = tint or (WHITE if wood else BLACK)
    mat = "trim" if wood else "metal"
    p = [np.asarray(q, float) for q in path]
    for a, b in itertools.pairwise(p):
        long = float(np.linalg.norm(b - a))
        up = np.array([0, 0, 1.0])
        if wood:
            square(m, [a + up * tall, b + up * tall], 0.045, mat, t)
            square(m, [a + up * 0.1, b + up * 0.1], 0.035, mat, t)
        else:
            m.tube([a + up * tall, b + up * tall], 0.021, mat, 5 if h.fine else 3, t, caps=False)
            m.tube([a + up * 0.1, b + up * 0.1], 0.013, mat, 4 if h.fine else 3, t, caps=False)
        n = max(2, round(long / ((0.125 if wood else 0.115) * (1 if h.fine else 2.2))))
        for k in range(1, n):
            q = a + (b - a) * k / n
            w = 0.032 if wood else 0.013
            square(m, [q + up * 0.1, q + up * tall], w * (0.72 if h.fine else 1.2), mat, t, 4 if h.fine else 3)
        if snow:
            top = tall + (0.03 if wood else 0.018)
            h.snow_bar([a + up * top, b + up * top], 0.075 if wood else 0.046, snow, 0.16, f"rail{a[0]:.2f}{a[1]:.2f}", gaps=0.1 if not wood else 0)
        if solid and h.fine:
            d = (b - a)[:2]
            n2 = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6) * 0.05
            h.a.solid_poly([tuple(a[:2] - n2), tuple(b[:2] - n2), tuple(b[:2] + n2), tuple(a[:2] + n2)])
    if posts:
        for q in p:
            if wood:
                m.box((q[0] - 0.05, q[1] - 0.05, q[2] - 0.1), (q[0] + 0.05, q[1] + 0.05, q[2] + tall + 0.12), mat, t, skip="b")
                if h.fine:
                    heap(h, q[0] - 0.055, q[0] + 0.055, q[1] - 0.055, q[1] + 0.055, q[2] + tall + 0.12, 0.07, 0.01, 0.1, coarse=True)
            else:
                m.tube([q - (0, 0, 0.1), q + (0, 0, tall + 0.03)], 0.019, mat, 5 if h.fine else 3, t)


def iron_post(h: House, x: float, y: float, z0: float, z1: float, w: float = 0.26, turn: float = 0, tint: Tint = BLACK) -> None:
    """The wrought-iron column of a 1960s porch: two bars and scrolls between."""
    m = h.m
    with h.at((x, y, z0), turn):
        tall = z1 - z0
        for s in (-1, 1):
            bar(h, (s * w / 2, 0, 0), (s * w / 2, 0, tall), 0.022, "metal", tint)
        n = max(2, round(tall / 0.52))
        for k in range(n + 1):
            bar(h, (-w / 2, 0, 0.04 + (tall - 0.08) * k / n), (w / 2, 0, 0.04 + (tall - 0.08) * k / n), 0.014, "metal", tint)
        for k in range(n):
            c, step = 0.04 + (tall - 0.08) * (k + 0.5) / n, (tall - 0.08) / n
            s = 1 if k % 2 else -1
            t = np.linspace(-1, 1, 15 if h.fine else 5)
            # An S whose ends curl in.
            bend = np.sign(t) * np.abs(t) ** 1.0
            px = s * w * 0.3 * np.sin(bend * 4.3) * (1 - 0.35 * np.abs(t))
            pz = c + step * 0.40 * np.sin(bend * 2.0) / np.sin(2.0) * (1 - 0.0 * t)
            m.tube(np.stack([px, 0 * t, pz], -1), 0.0085, "metal", 3, tint, caps=False)
            if h.fine:
                m.tube(np.stack([-px * 0.55, 0 * t + 0.004, c + (pz - c) * 0.55], -1), 0.007, "metal", 3, tint, caps=False)


def post(h: House, x: float, y: float, z0: float, z1: float, w: float = 0.11, round_: bool = False, tint: Tint = WHITE) -> None:
    """A white porch post with a base and a cap."""
    m = h.m
    b = w * 1.35
    m.box((x - b / 2, y - b / 2, z0), (x + b / 2, y + b / 2, z0 + 0.12), "trim", tint, skip="b")
    m.box((x - b / 2, y - b / 2, z1 - 0.1), (x + b / 2, y + b / 2, z1), "trim", tint, skip="t")
    if round_:
        shaft = [(w * 0.5, z0 + 0.17), (w * 0.5, z0 + (z1 - z0) * 0.4), (w * 0.42, z1 - 0.16)]
        if h.fine:  # a swelling between two fillets at its foot, a ring and a cushion under its cap
            foot = [(w * 0.6, z0 + 0.12), (w * 0.635, z0 + 0.128), (w * 0.645, z0 + 0.139), (w * 0.625, z0 + 0.15), (w * 0.575, z0 + 0.156), (w * 0.56, z0 + 0.162), (w * 0.515, z0 + 0.172), (w * 0.5, z0 + 0.19)]
            head = [(w * 0.42, z1 - 0.2), (w * 0.455, z1 - 0.193), (w * 0.455, z1 - 0.183), (w * 0.42, z1 - 0.176), (w * 0.42, z1 - 0.15), (w * 0.47, z1 - 0.135), (w * 0.525, z1 - 0.112), (w * 0.53, z1 - 0.1)]
            m.lathe([*foot, shaft[1], *head], "trim", 28, (x, y, 0), tint)
        else:
            m.lathe([(w * 0.56, z0 + 0.12), *shaft, (w * 0.52, z1 - 0.1)], "trim", 6, (x, y, 0), tint)
    else:
        m.box((x - w / 2, y - w / 2, z0 + 0.12), (x + w / 2, y + w / 2, z1 - 0.1), "trim", tint, skip="bt")
    if h.fine:
        h.a.solid_circle((x, y), w * 0.7)


DIGITS = {
    "0": [[(0.5, 1), (0.15, 0.85), (0, 0.5), (0.15, 0.15), (0.5, 0), (0.85, 0.15), (1, 0.5), (0.85, 0.85), (0.5, 1)]],
    "1": [[(0.2, 0.8), (0.55, 1), (0.55, 0)]],
    "2": [[(0.05, 0.8), (0.3, 1), (0.75, 0.97), (0.92, 0.72), (0.6, 0.4), (0.05, 0), (1, 0)]],
    "3": [[(0.05, 0.9), (0.5, 1), (0.9, 0.78), (0.45, 0.54), (0.95, 0.28), (0.5, 0), (0.03, 0.12)]],
    "4": [[(0.75, 0), (0.75, 1), (0.02, 0.32), (1, 0.32)]],
    "5": [[(0.9, 1), (0.2, 1), (0.1, 0.55), (0.55, 0.62), (0.95, 0.35), (0.6, 0.02), (0.05, 0.1)]],
    "6": [[(0.8, 0.97), (0.25, 0.7), (0.04, 0.3), (0.3, 0.02), (0.75, 0.04), (0.95, 0.3), (0.7, 0.55), (0.1, 0.42)]],
    "7": [[(0, 1), (1, 1), (0.35, 0)]],
    "8": [[(0.5, 0.54), (0.12, 0.78), (0.5, 1), (0.88, 0.78), (0.5, 0.54), (0.04, 0.26), (0.5, 0), (0.96, 0.26), (0.5, 0.54)]],
}


def number(h: House, text: str, x: float, z: float, tall: float = 0.1, y: float = -0.007, tint: Tint | None = None, down: bool = False) -> None:
    """House number, screwed on one digit at a time and not quite level."""
    if not h.fine:
        return
    from fittings import digits

    rng = h.rand("number")
    t = tint or hue("#b98a35", "metal")
    for k, c in enumerate(text):
        ox, oz = (x + k * tall * 0.78, z + rng.uniform(-0.004, 0.004)) if not down else (x, z - k * tall * 1.25)
        for line in DIGITS[c]:
            p = np.array(line, float)
            if len(p) > 3 and c not in "14":  # cast in a curve
                q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]) if (p[0] != p[-1]).any() else np.vstack([p[-2], p, p[1]])
                f = np.linspace(0, 1, 5)[:-1, None]
                p = np.vstack([*(0.5 * (2 * b + (e - a) * f + (2 * a - 5 * b + 4 * e - d) * f**2 + (3 * b - a - 3 * e + d) * f**3) for a, b, e, d in zip(q, q[1:], q[2:], q[3:])), p[-1:]])
            digits(h, np.array([(ox + a * tall * 0.52, y, oz + b * tall) for a, b in p]), tall, t)


def louvre(h: House, x: float, z: float, w: float = 0.5, tall: float = 0.62, tint: Tint = WHITE, peak: float = 0.0) -> None:
    """The attic's vent, x and z its middle: a frame, slats that shed the rain, the dark behind them. peak: how much higher its top is in the middle than at the sides, under a steep roof."""
    m = h.m
    x0, x1, z0, z1, f = x - w / 2, x + w / 2, z - tall / 2, z + tall / 2, 0.05
    rim = [(x0, z0), (x1, z0), (x1, z1 - peak), *([(x, z1)] if peak else []), (x0, z1 - peak)]
    k = 1 - 2 * f / w
    hole = [(x + (u - x) * k, v + (f if v == z0 else -f * (1.15 if peak else 1))) for u, v in rim]
    n = len(rim)
    v = [(u, -0.034, q) for u, q in rim] + [(u, -0.034, q) for u, q in hole] + [(u, 0.0, q) for u, q in rim] + [(u, -0.004, q) for u, q in hole]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [(i, 2 * n + i, 2 * n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    if h.fine:
        faces += [(n + i, n + (i + 1) % n, 3 * n + (i + 1) % n, 3 * n + i) for i in range(n)]
    m.add(np.array(v), faces, "trim", tint)
    m.poly([(u, -0.005, q) for u, q in hole], "rubber")
    a, b, top = hole[0][0], hole[1][0], hole[2][1]
    slats = round((z1 - f - hole[0][1]) / 0.052) if h.fine else 0
    for i in range(slats):
        p, q = hole[0][1] + 0.052 * i, hole[0][1] + 0.052 * i + 0.036
        s = min(1.0, max(0.0, (hole[3][1] - q - 0.004) / max(hole[3][1] - top, 1e-6))) if peak else 1.0
        if s < 0.12 or q > z1 - f:
            continue
        l, r = x + (a - x) * s, x + (b - x) * s
        m.poly([(l, -0.03, p), (r, -0.03, p), (r, -0.007, q), (l, -0.007, q)], "trim", tint)
        m.poly([(l, -0.007, p + 0.002), (r, -0.007, p + 0.002), (r, -0.03, p), (l, -0.03, p)], "trim", (*(c * 0.7 for c in tint[:3]), tint[3]))
    if not h.fine:  # from the street: stripes
        for i in range(4):
            c = hole[0][1] + (top - hole[0][1]) * (i + 0.5) / 4
            m.poly([(a, -0.012, c - 0.035), (b, -0.012, c - 0.035), (b, -0.012, c + 0.02), (a, -0.012, c + 0.02)], "trim", (*(c_ * 0.8 for c_ in tint[:3]), tint[3]))
    else:
        h.snow_bar([(x0 + 0.02, -0.018, z0 + f), (x1 - 0.02, -0.018, z0 + f)], 0.03, 0.02, 0.1, f"louvre{x:.2f}{z:.2f}")


def attic(h: House, r: Roof, x: float, w: float = 0.5, tall: float = 0.6) -> None:
    """The vent of a gable, as high under its ridge as it goes; x: below the ridge, on the wall being built."""
    steep = r.pitch > 0.7
    louvre(h, x, r.ridge - r.fascia - 0.2 - (0 if steep else r.pitch * w / 2) - tall / 2, w, tall, peak=r.pitch * w / 2 if steep else 0)


def meter(h: House, x: float, z: float = 1.5) -> None:
    """Electricity comes out of the ground in a pipe, into a grey box with a glass jar; beside it the telephone's box."""
    m, g = h.m, hue("#8f9496", "metal")
    pipe = hue("#a5a8a8", "metal")
    if not h.fine:
        m.box((x - 0.12, -0.1, z - 0.22), (x + 0.12, 0, z + 0.17), "metal", g, skip="k")
        m.box((x - 0.03, -0.07, -0.2), (x + 0.03, -0.01, z - 0.22), "metal", pipe, skip="kbt")
        return
    m.box((x - 0.12, -0.1, z - 0.22), (x + 0.12, 0, z + 0.17), "metal", g, skip="k")
    m.box((x - 0.128, -0.112, z + 0.17), (x + 0.128, 0, z + 0.182), "metal", g, skip="k")  # its lid
    m.box((x - 0.112, -0.106, z - 0.205), (x + 0.112, -0.1, z - 0.115), "metal", (*(c * 0.86 for c in g[:3]), 0.1), skip="k")
    m.box((x - 0.012, -0.118, z - 0.2), (x + 0.012, -0.106, z - 0.17), "metal", hue("#b8a878", "metal"), skip="k")  # the seal
    m.tube([(x, -0.05, z - 0.22), (x, -0.05, -0.2)], 0.027, "metal", 12, pipe, caps=False)
    m.tube([(x, -0.05, z - 0.22), (x, -0.05, z - 0.27)], 0.036, "metal", 12, g)
    for q in (0.42, z - 0.42):
        m.box((x - 0.062, -0.082, q), (x + 0.062, 0, q + 0.022), "metal", pipe, skip="k")
    with h.at((x, -0.1, z + 0.03), 0, 90):
        m.lathe([(0.096, 0), (0.096, 0.022), (0.088, 0.03), (0.08, 0.03)], "metal", 20, tint=pipe)
        m.lathe([(0.08, 0.03), (0.079, 0.075), (0.068, 0.096), (0.04, 0.108), (0, 0.111)], "glass_dark", 20)
    h.snow_bar([(x - 0.115, -0.055, z + 0.182), (x + 0.115, -0.055, z + 0.182)], 0.1, 0.05, 0.06, "meter")
    q, c = x + 0.34, hue("#a9a79c", "plastic")
    m.bevel_box((q - 0.09, -0.07, z - 0.3), (q + 0.09, 0.012, z - 0.06), 0.012, "plastic", c)
    m.tube([(q, -0.02, z - 0.3), (q, -0.02, -0.1)], 0.006, "plastic", 5, hue("#26272a", "plastic"), caps=False)
    m.tube([(q + 0.05, -0.03, z - 0.3), (q + 0.05, -0.03, z - 0.36), (q + 0.05, 0.004, z - 0.4)], 0.005, "plastic", 5, hue("#26272a", "plastic"), caps=False)


def vents(h: House, x: float, z: float = 0.55, sound: bool = True) -> None:
    """Two white plastic pipes of a furnace, and the dryer's flap: warm, so the snow stays off."""
    m, w = h.m, hue("#d9d8d2", "plastic")
    n = 14 if h.fine else 4
    for dx, path in ((0, [(0.0, 0), (-0.13, 0), (-0.175, 0.008), (-0.24, 0.012)]), (0.22, [(0.0, 0), (-0.1, 0), (-0.13, -0.008), (-0.152, -0.03), (-0.16, -0.062), (-0.16, -0.13)])):
        p = [(x + dx, y, z + q) for y, q in (path if h.fine else (path[0], path[-1]))]
        m.tube(p, 0.031, "plastic", n, w, caps=False)
        if h.fine:
            e, d = np.array(p[-1]), np.array(p[-1]) - np.array(p[-2])
            m.tube([e - d * 0.02, e], [0.0265, 0.0265], "rubber", n)  # the dark in its mouth
            m.tube([(x + dx, 0.0, z), (x + dx, -0.012, z)], 0.052, "plastic", n, w)
    c = x + 0.69
    if not h.fine:
        m.box((c - 0.08, -0.08, z - 0.08), (c + 0.08, 0, z + 0.08), "plastic", w, skip="k")
        return
    # A hood over the dryer's mouth: a sloping back, cheeks, flaps in its front.
    m.box((c - 0.1, -0.012, z - 0.1), (c + 0.1, 0, z + 0.1), "plastic", w, skip="k")
    v = [(c - 0.078, -0.012, z + 0.085), (c + 0.078, -0.012, z + 0.085), (c + 0.078, -0.095, z + 0.03), (c - 0.078, -0.095, z + 0.03), (c - 0.078, -0.012, z - 0.085), (c + 0.078, -0.012, z - 0.085), (c + 0.078, -0.095, z - 0.06), (c - 0.078, -0.095, z - 0.06)]
    m.add(np.array(v), [(3, 2, 1, 0), (0, 4, 7, 3), (1, 2, 6, 5), (4, 5, 6, 7)], "plastic", w)
    for k in range(3):
        a = z - 0.06 + k * 0.03
        m.poly([(c - 0.078, -0.097, a), (c + 0.078, -0.097, a), (c + 0.078, -0.088, a + 0.0285), (c - 0.078, -0.088, a + 0.0285)], "plastic", w)
    m.poly([(c - 0.078, -0.086, z - 0.06), (c + 0.078, -0.086, z - 0.06), (c + 0.078, -0.086, z + 0.03), (c - 0.078, -0.086, z + 0.03)], "rubber")
    if sound:
        h.a.sound("furnace", (x, -0.25, z))


def cooler(h: House, x: float, y: float, w: float = 0.72) -> None:
    """The air conditioner, asleep till May under its own loaf of snow."""
    m, g = h.m, hue("#b7b19f", "metal")
    m.box((x - w / 2 - 0.08, y - w / 2 - 0.08, -0.2), (x + w / 2 + 0.08, y + w / 2 + 0.08, 0.05), "concrete", skip="b")
    m.box((x - w / 2, y - w / 2, 0.05), (x + w / 2, y + w / 2, 0.72), "metal", g, skip="b")
    if h.fine:
        for k in range(9):
            z = 0.12 + k * 0.06
            m.box((x - w / 2 - 0.006, y - w / 2 - 0.006, z), (x + w / 2 + 0.006, y + w / 2 + 0.006, z + 0.022), "metal", hue("#8f8a7a", "metal"), skip="bt")
        h.a.solid_box(x - w / 2, y - w / 2, x + w / 2, y + w / 2, 0.8)
    heap(h, x - w / 2, x + w / 2, y - w / 2, y + w / 2, 0.72, 0.15, 0.03, 0.25)


def tap(h: House, x: float, z: float = 0.6) -> None:
    """Where the garden hose goes on: a flange, a brass body, a nose with a thread, a wheel."""
    if not h.fine:
        return
    m, brass = h.m, hue("#a08040", "metal")
    with h.at((x, 0, z), 0, 90):
        m.lathe([(0.03, 0), (0.03, 0.006), (0.016, 0.01), (0.014, 0.045), (0.02, 0.05), (0.02, 0.078), (0.0, 0.084)], "metal", 12, tint=brass)
    m.tube([(x, -0.062, z), (x, -0.082, z - 0.03), (x, -0.088, z - 0.062)], [0.012, 0.012, 0.015], "metal", 10, brass)
    m.tube([(x, -0.062, z), (x, -0.045, z + 0.055)], 0.0055, "metal", 6, brass)
    with h.at((x, -0.045, z + 0.055), 0, 17):
        a = np.linspace(0, 2 * math.pi, 17)
        r = 0.026 + 0.003 * np.cos(a * 4)
        red = hue("#8a2018", "metal")
        m.tube(np.stack([r * np.cos(a), r * np.sin(a), 0 * a], -1), 0.0045, "metal", 6, red, caps=False)
        for q in (0, math.pi / 2):
            m.tube([(-0.025 * math.cos(q), -0.025 * math.sin(q), 0), (0.025 * math.cos(q), 0.025 * math.sin(q), 0)], 0.0035, "metal", 5, red, caps=False)


def mat(h: House, x: float, y: float, z: float, w: float = 0.7, d: float = 0.42, tint: Tint | None = None, under: bool = False) -> None:
    """A door mat, swept once. under: snowed over again; half through the snow it would look like a hole in it."""
    if not h.fine:
        return
    if under:
        h.m.box((x - w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z + 0.02), "snow", PLAIN, skip="b")
        return
    m, t, rng = h.m, tint or hue("#5a4028", "wool"), h.rand(f"mat{x:.2f}")
    m.bevel_box((x - w / 2, y - d / 2, z - 0.01), (x + w / 2, y + d / 2, z + 0.013), 0.006, "rubber")
    # Coir, trodden down where feet stand and frayed along its rim.
    nu, nv, a, b = 20, 12, w / 2 - 0.014, d / 2 - 0.014
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(-1, 1, nv + 1))
    rim = np.clip(np.minimum((1 - np.abs(u)) * a, (1 - np.abs(v)) * b) / 0.012, 0, 1)
    worn = np.exp(-((np.abs(u) - 0.32) ** 2) / 0.03 - (v + 0.1) ** 2 / 0.35)
    p = np.stack([x + u * a + rng.normal(0, 0.0018, u.shape) * (rim < 0.5), y + v * b + rng.normal(0, 0.0018, u.shape) * (rim < 0.5), z + 0.012 + 0.012 * np.sqrt(rim) - 0.005 * worn * rim + rng.normal(0, 0.0007, u.shape)], -1).reshape(-1, 3)
    stripe = np.where((np.abs(np.abs(v) - 0.78) < 0.07) & (np.abs(u) < 0.9) | (np.abs(np.abs(u) - 0.88) < 0.035) & (np.abs(v) < 0.84), 0.45, 1.0) * (1 - 0.25 * worn) * rng.uniform(0.86, 1.12, u.shape)
    k = nu + 1
    m.add(p, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(nv) for i in range(nu)], "wool", np.c_[np.clip(np.outer(stripe.ravel(), t[:3]), 0, 1), np.full(p.shape[0], t[3])], p[:, :2] * 1.6, smooth=True)


def newspaper_box(h: House, x: float, z: float) -> None:
    """A letter box by the door: black tin with a lid and hooks for the paper."""
    m = h.m
    if not h.fine:
        m.box((x - 0.18, -0.09, z), (x + 0.18, 0, z + 0.2), "metal", BLACK, skip="k")
        return
    from fittings import dimmer, hinge, screw

    dull = dimmer(BLACK, 1.5)
    m.bevel_box((x - 0.18, -0.09, z), (x + 0.18, 0.004, z + 0.2), 0.007, "metal", BLACK)
    m.bevel_box((x - 0.16, -0.0925, z + 0.03), (x + 0.16, -0.086, z + 0.125), 0.003, "metal", dull)  # a field pressed into its front
    # The lid: from its hinge down over the front, its lip rolled.
    prof = np.array([(0.0, 0.236), (-0.03, 0.232), (-0.07, 0.219), (-0.098, 0.203), (-0.106, 0.193), (-0.1075, 0.178), (-0.106, 0.166), (-0.1015, 0.1645), (-0.1, 0.169)])
    k = len(prof)
    v = np.array([(q, a, z + b) for q in (x - 0.19, x + 0.19) for a, b in prof])
    m.add(v, [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)], "metal", dimmer(BLACK, 1.15), smooth=True)
    for q, s in ((x - 0.19, -1), (x + 0.19, 1)):
        side = [(q, a, z + b) for a, b in prof[:7]] + [(q, 0.0, z + 0.19)]
        m.poly(side if s > 0 else side[::-1], "metal", BLACK)
    for s in (-1, 1):
        hinge(h, x + s * 0.12, -0.002, z + 0.226, 0.026, "metal", dull, s)
        screw(h, x + s * 0.163, -0.0905, z + 0.018, 0.0036)
    m.tube([(x - 0.02, -0.108, z + 0.176), (x - 0.017, -0.119, z + 0.171), (x + 0.017, -0.119, z + 0.171), (x + 0.02, -0.108, z + 0.176)], 0.0028, "metal", 8, dull)
    for s in (-0.12, 0.12):  # scrolls below for the paper
        t = np.linspace(0, 1, 17)
        a, r = 1.5 * math.pi * 1.35 * t - 0.5 * math.pi, 0.042 - 0.02 * np.clip(t - 0.55, 0, 1) / 0.45
        m.tube(np.stack([0 * t + x + s, -0.05 - r * np.cos(a + 0.5 * math.pi) * -1 * 0.95, z - 0.036 - r * np.sin(a + 0.5 * math.pi) * -1 * 1.0], -1), 0.0042, "metal", 8, BLACK)
    h.snow_bar([(x - 0.17, -0.05, z + 0.224), (x + 0.17, -0.05, z + 0.224)], 0.09, 0.05, 0.07, "box")
