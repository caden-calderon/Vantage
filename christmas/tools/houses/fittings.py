"""What a hand takes hold of or a face comes close to on the outside of a house: knobs and bolts, a storm door's catch and closer, coach lanterns, garage handles, gutters' ends and fluted pipes.
Each is drawn in the frame that is current: the wall or door at y 0 or where told, -y toward us."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from shell import BLACK, House, Tint, hue

STEEL = hue("#a9aba8", "metal")
IVORY = hue("#e6dcc4", "plastic")


def dimmer(t: Tint, k: float) -> Tint:
    return (*(min(1.0, c * k) for c in t[:3]), t[3])


def screw(h: House, x: float, y: float, z: float, r: float = 0.0042, tint: Tint = STEEL, turn: float = 30, slot: bool = True) -> None:
    """An oval head with its slot."""
    with h.at((x, y, z), 0, 90):
        h.m.lathe([(r, 0), (r * 0.8, r * 0.36), (0, r * 0.5)] if slot else [(r, 0), (0, r * 0.5)], "metal", 8, tint=tint)
        if not slot:
            return
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        a, b, up = r * 0.8, r * 0.13, r * 0.53
        h.m.poly([(a * c + b * s, a * s - b * c, up), (a * c - b * s, a * s + b * c, up), (-a * c - b * s, -a * s + b * c, up), (-a * c + b * s, -a * s - b * c, up)], "rubber")


def knob(h: House, x: float, y: float, z: float, gold: Tint, bolt: float = 0.18, out: int = 1) -> None:
    """A brass knob on its rose, worn bright where hands go, and a bolt with a keyhole over it. out: the side the door's edge is on."""
    m = h.m
    with h.at((x, y, z), 0, 90):
        m.lathe([(0.0335, 0), (0.0332, 0.003), (0.031, 0.0062), (0.024, 0.0098), (0.0145, 0.0125)], "metal", 22, tint=dimmer(gold, 0.82))
        m.lathe([(0.0135, 0.0118), (0.0112, 0.018), (0.0112, 0.026), (0.0135, 0.031)], "metal", 14, tint=dimmer(gold, 0.7))
        m.lathe([(0.0135, 0.031), (0.0205, 0.0335), (0.0258, 0.0395), (0.0277, 0.0475), (0.0265, 0.0555), (0.0215, 0.0622), (0.0125, 0.0662), (0, 0.0672)], "metal", 22, tint=dimmer(gold, 1.12))
    for s in (-1, 1):
        screw(h, x + s * 0.0235, y - 0.0098, z, 0.0032, dimmer(gold, 0.9), 40 * s)
    if bolt:
        with h.at((x, y, z + bolt), 0, 90):
            m.lathe([(0.0305, 0), (0.0302, 0.004), (0.0262, 0.0165), (0.0245, 0.0185), (0.0165, 0.0178)], "metal", 22, tint=dimmer(gold, 0.9))
            m.lathe([(0.0165, 0.0178), (0.0158, 0.0192), (0, 0.0195)], "metal", 16, tint=dimmer(gold, 0.66))
        for w, z0, z1 in ((0.0011, -0.0066, 0.0058), (0.0022, 0.0008, 0.0052)):
            m.box((x - w, y - 0.0201, z + bolt + z0), (x + w, y - 0.0194, z + bolt + z1), "rubber", skip="k")
    e = x + out * 0.0615
    m.box((min(e, e + out * 0.006), y - 0.0012, z - 0.03), (max(e, e + out * 0.006), y, z + 0.03), "metal", dimmer(gold, 0.75), skip="k")  # the latch's plate round the edge


def hinge(h: House, x: float, y: float, z: float, tall: float, mat: str, tint: Tint, out: int) -> None:
    """The knuckles of a hinge, in five, a pin with a button at either end; a sliver of its leaf."""
    m, r = h.m, 0.0062
    for k in range(5):
        a, b = z + tall * k / 5 + 0.0006, z + tall * (k + 1) / 5 - 0.0006
        m.tube([(x, y - r, a), (x, y - r, b)], r, mat, 6, tint if k % 2 else dimmer(tint, 0.86), caps=False)
    m.lathe([(0, -0.004), (0.0045, -0.002), (0.0045, 0), (0.0, 0.0002)], mat, 8, (x, y - r, z), tint)
    m.lathe([(0.0045, 0), (0.0045, 0.002), (0, 0.004)], mat, 8, (x, y - r, z + tall), tint)
    m.box((min(x, x + out * 0.019), y - 0.0018, z + 0.002), (max(x, x + out * 0.019), y, z + tall - 0.002), mat, tint, skip="k")


def catch(h: House, x: float, y: float, z: float, tint: Tint | None = None) -> None:
    """A storm door's handle: a cast pull on a plate, its push button, z the middle."""
    m, t = h.m, tint or hue("#8f918e", "metal")
    m.bevel_box((x - 0.0145, y - 0.0045, z - 0.088), (x + 0.0145, y + 0.001, z + 0.088), 0.003, "metal", dimmer(t, 0.85))
    # The pull stands off the plate at both ends, thumb room behind it.
    p = np.array([(x, y - 0.003, z - 0.062), (x, y - 0.018, z - 0.056), (x, y - 0.0305, z - 0.042), (x, y - 0.0335, z - 0.012), (x, y - 0.0325, z + 0.02), (x, y - 0.026, z + 0.042), (x, y - 0.006, z + 0.055)])
    wide, deep = np.array([0.0105, 0.0105, 0.0112, 0.0118, 0.0125, 0.0128, 0.012]), np.array([0.005, 0.006, 0.0056, 0.0048, 0.0056, 0.0085, 0.008])
    n, d = 12, np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.arange(n) / n * 2 * math.pi
    v = np.vstack([q + np.outer(w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7, (1, 0, 0)) + np.outer(k * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7, np.cross((1, 0, 0), e)) for q, w, k, e in zip(p, wide, deep, d, strict=True)])
    m.add(v, [(i * n + k, i * n + n + k, i * n + n + (k + 1) % n, i * n + (k + 1) % n) for i in range(len(p) - 1) for k in range(n)], "metal", t, smooth=True)
    with h.at((x, y - 0.0325, z + 0.027), 0, 90):
        m.lathe([(0.0088, -0.002), (0.0088, 0.0036), (0.0074, 0.0052), (0, 0.006)], "metal", 14, tint=dimmer(t, 1.35))
    for s in (-1, 1):
        screw(h, x, y - 0.0045, z + s * 0.077, 0.0036, dimmer(t, 1.2), 70 * s)


def closer(h: House, x0: float, x1: float, y: float, z: float, tint: Tint) -> None:
    """The pump that shuts a storm door, from its bracket on the frame (x0) to the one on the door (x1), its rod with the washer that holds the door open."""
    m, s = h.m, 1 if x1 > x0 else -1
    a, b = x0 + s * 0.055, x0 + s * 0.055 + (x1 - x0 - s * 0.055) * 0.62
    m.tube([(a - s * 0.004, y, z), (a, y, z), (a + s * 0.003, y, z), (b - s * 0.01, y, z), (b - s * 0.004, y, z), (b, y, z)], [0.009, 0.0125, 0.0148, 0.0148, 0.0135, 0.009], "trim", 16, tint)
    m.tube([(b, y, z), (x1 - s * 0.02, y, z)], 0.0042, "metal", 10, hue("#b9bbbb", "metal"), caps=False)
    m.tube([(x0 + s * 0.01, y, z), (a, y, z)], 0.0042, "metal", 10, hue("#b9bbbb", "metal"), caps=False)
    w = b + s * 0.045
    m.tube([(w, y, z), (w + s * 0.0018, y, z)], 0.0125, "metal", 12, STEEL)
    for q in (x0, x1):
        m.bevel_box((q - 0.017, y - 0.007, z - 0.02), (q + 0.017, y + 0.012, z + 0.02), 0.0025, "metal", dimmer(STEEL, 0.85))
        m.tube([(q + (s if q == x0 else -s) * 0.012, y, z - 0.011), (q + (s if q == x0 else -s) * 0.012, y, z + 0.024)], 0.0042, "metal", 8, STEEL)


def faceted(m: object, profile: Sequence[tuple[float, float]], n: int, mat: str, tint: Tint, turn: float = 0.0) -> None:
    """Folded of sheet: as `lathe`, but with n flat sides and a crease at each."""
    a = np.arange(n + 1) / n * 2 * math.pi + turn
    for (r0, z0), (r1, z1) in itertools.pairwise(profile):
        for p, q in itertools.pairwise(a):
            v = [(r0 * math.cos(p), r0 * math.sin(p), z0), (r0 * math.cos(q), r0 * math.sin(q), z0), (r1 * math.cos(q), r1 * math.sin(q), z1), (r1 * math.cos(p), r1 * math.sin(p), z1)]
            v = [c for k, c in enumerate(v) if math.dist(c, v[k - 1]) > 1e-6]
            if len(v) > 2:
                m.poly(v, mat, tint)  # type: ignore[attr-defined]


def shield(h: House, y: float, w: float, tall: float, thick: float, tint: Tint, inset: float = 0.009) -> None:
    """A back plate with its corners cut and a bevel all round, in two steps."""
    def outline(g: float, y_: float) -> list[tuple[float, float, float]]:
        a, b, c = w / 2 - g, tall / 2 - g, 0.3 * w
        return [(-a + c, y_, -b), (a - c, y_, -b), (a, y_, -b + c), (a, y_, b - c), (a - c, y_, b), (-a + c, y_, b), (-a, y_, b - c), (-a, y_, -b + c)]

    steps = [outline(0, y), outline(0, y - thick * 0.4), outline(inset * 0.6, y - thick * 0.62), outline(inset, y - thick * 0.62), outline(inset * 1.7, y - thick)]
    n = 8
    f = [(j * n + k, j * n + (k + 1) % n, j * n + n + (k + 1) % n, j * n + n + k) for j in range(len(steps) - 1) for k in range(n)]
    h.m.add(np.array([p for s in steps for p in s]), [*f, tuple(range(n * (len(steps) - 1), n * len(steps)))], "metal", tint)


def coach(h: House, x: float, z: float, y: float, s: float, t: Tint, glow: Tint, lit: bool, hang: bool, arm: float = 0.13) -> None:
    """A coach lantern as they were cast in the sixties, six-sided: plate, arm, tray, bars, panes, hood and finial, an old frosted bulb on an ivory sleeve. x, y, z: where `lights.lantern` puts it, s its size."""
    m, n = h.m, 6
    c, base = (y if hang else y - arm), z - 0.12 * s
    old, worn = dimmer(t, 0.78), dimmer(t, 1.15)
    top, low = 0.083 * s, 0.053 * s
    if not hang:
        with h.at((x, 0, z - 0.02 * s)):
            shield(h, y, 0.1 * min(s, 1.1), 0.2 * s, 0.017, t)
        for q in (-1, 1):
            screw(h, x, y - 0.0165, z - 0.02 * s + q * 0.068 * s, 0.0045, worn, 25 * q)
        # The arm leaves the plate in a boss, dips and comes up under the tray.
        out, foot = c - y, base - 0.062 * s
        with h.at((x, y - 0.016, z - 0.012 * s), 0, 90):
            m.lathe([(0.017, 0), (0.0155, 0.005), (0.0105, 0.009)], "metal", 16, tint=worn)
        u = np.linspace(0, 1, 9)
        bow = np.stack([np.full(9, x), y - 0.02 + (out + 0.02) * (u + 0.13 * np.sin(math.pi * u)), z - 0.012 * s + (foot - z + 0.012 * s) * (3 * u**2 - 2 * u**3) - 0.018 * s * np.sin(math.pi * u) ** 2], -1)
        m.tube(bow, 0.0078 * min(s, 1.1), "metal", 8, t, caps=False)
    with h.at((x, c, base)):
        # Tray and what hangs under it.
        faceted(m, [(low * 0.62, -0.02 * s), (low + 0.006, -0.008 * s), (low + 0.009, -0.004 * s), (low + 0.009, 0.004 * s), (low + 0.002, 0.007 * s), (low - 0.006, 0.007 * s), (0, 0.005 * s)], n, "metal", t)
        m.lathe([(0, -0.104 * s), (0.0055 * s, -0.1 * s), (0.0085 * s, -0.092 * s), (0.005 * s, -0.083 * s), (0.0095 * s, -0.078 * s), (0.0125 * s, -0.066 * s), (0.0125 * s, -0.056 * s), (0.0095 * s, -0.05 * s), (0.015 * s, -0.04 * s), (0.027 * s, -0.026 * s), (0.034 * s, -0.018 * s)], "metal", 12, tint=t)
        # Bars, and a hoop above them.
        a = np.arange(n) / n * 2 * math.pi
        for q in a:
            m.tube([(low * math.cos(q), low * math.sin(q), 0.004 * s), (top * math.cos(q), top * math.sin(q), 0.2 * s)], 0.0046, "metal", 5, old, caps=False)
            r = q + 2 * math.pi / n
            h.a.pane.poly([(low * math.cos(q), low * math.sin(q), 0), (low * math.cos(r), low * math.sin(r), 0), (top * math.cos(r), top * math.sin(r), 0.2 * s), (top * math.cos(q), top * math.sin(q), 0.2 * s)], "glass_dark")
        # Hood in two flights, dark within.
        faceted(m, [(0.02 * s, 0.232 * s), (top - 0.004, 0.2 * s), (top - 0.004, 0.193 * s), (top + 0.006, 0.193 * s), (0.104 * s, 0.2 * s), (0.106 * s, 0.206 * s), (0.099 * s, 0.211 * s), (0.056 * s, 0.252 * s), (0.049 * s, 0.257 * s), (0.055 * s, 0.262 * s), (0.055 * s, 0.267 * s), (0.044 * s, 0.273 * s), (0.017 * s, 0.293 * s)], n, "metal", t)
        m.lathe([(0.017 * s, 0.291 * s), (0.011 * s, 0.297 * s), (0.0085 * s, 0.304 * s), (0.0145 * s, 0.31 * s), (0.0175 * s, 0.319 * s), (0.0155 * s, 0.329 * s), (0.008 * s, 0.336 * s), (0.0065 * s, 0.34 * s), (0.0075 * s, 0.345 * s), (0.004 * s, 0.353 * s), (0, 0.355 * s)], "metal", 12, tint=worn)
        # Sleeve, a brass cup below it, the bulb.
        m.lathe([(0.02 * s, 0.006 * s), (0.021 * s, 0.013 * s), (0.0135, 0.016 * s)], "metal", 14, tint=old)
        m.lathe([(0.0125, 0.012 * s), (0.0125, 0.05 * s), (0.0105, 0.052 * s)], "plastic", 14, tint=IVORY)
        k = min(s, 1.1)
        bulb = [(0.0105, 0.0), (0.0118, 0.008), (0.0155, 0.02), (0.0225, 0.033), (0.0272, 0.045), (0.0286, 0.056), (0.0268, 0.067), (0.0212, 0.0765), (0.0115, 0.0828), (0, 0.0846)]
        m.lathe([(r * k, 0.05 * s + q * k) for r, q in bulb], "lit" if lit else "plastic", 18, tint=glow)
        if hang:
            u = np.linspace(0, 2 * math.pi, 13)
            m.tube(np.stack([0.014 * np.cos(u), 0 * u, 0.366 * s + 0.014 * np.sin(u)], -1), 0.0025, "metal", 6, worn, caps=False)


def section(m: object, x0: float, x1: float, y: float, z: float, tint: Tint, grow: float = 0.0, ends: str = "") -> None:
    """Five-inch K-profile along a fascia at y, its rim at z: flat below, an ogee up its front, the lip rolled in. ends: l, r: closed there with a crimped cap."""
    front = np.array([(-0.076, -0.088), (-0.0805, -0.079), (-0.082, -0.064), (-0.0865, -0.052), (-0.097, -0.043), (-0.109, -0.036), (-0.117, -0.026), (-0.1195, -0.015), (-0.1235, -0.013), (-0.1245, -0.002), (-0.121, 0.001), (-0.115, 0.0), (-0.1145, -0.007)])
    if grow:
        front = front + np.array([(-grow, 0)]) + np.outer(np.linspace(-1, 1, len(front)), (0, grow))
    low = -0.088 - grow
    n = len(front)
    v = np.array([(x, y + a, z + b) for x in (x0, x1) for a, b in front])
    m.add(v, [(k + 1, k, n + k, n + k + 1) for k in range(n - 1)], "trim", tint, smooth=True)  # type: ignore[attr-defined]
    m.poly([(x0, y, z + low), (x1, y, z + low), (x1, y - 0.076 - grow, z + low), (x0, y - 0.076 - grow, z + low)], "trim", tint)  # type: ignore[attr-defined]
    for end, x, s in (("l", x0, -1), ("r", x1, 1)):
        if end not in ends:
            continue
        rim = [(0.0, -0.091), (-0.0785, -0.091), *(np.array(front[1:9]) + (-0.0022, -0.0015)).tolist(), (-0.127, 0.0025), (0.0, 0.0025)]
        a, b = [(x - s * 0.007, y + p, z + q) for p, q in rim], [(x + s * 0.0022, y + p, z + q) for p, q in rim]
        k = len(rim)
        f = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
        m.add(np.array(a + b), f if s < 0 else [q[::-1] for q in f], "trim", dimmer(tint, 0.95))  # type: ignore[attr-defined]
        m.poly(b[::-1] if s < 0 else b, "trim", dimmer(tint, 0.95))  # type: ignore[attr-defined]


def trough(h: House, x0: float, x1: float, y: float, z: float, tint: Tint) -> None:
    """A gutter close by: the run, sleeves where two lengths meet, caps on its ends, hangers' screws."""
    m = h.m
    section(m, x0, x1, y, z, tint, ends="lr")
    n = max(1, round((x1 - x0) / 3.05))
    for k in range(1, n):
        x = x0 + (x1 - x0) * k / n
        section(m, x - 0.028, x + 0.028, y, z, dimmer(tint, 0.93), 0.0016)
    m.poly([(x0, y - 0.115, z - 0.03), (x1, y - 0.115, z - 0.03), (x1, y, z - 0.03), (x0, y, z - 0.03)], "snow")


FLUTED = [(-0.036, -0.022), (-0.034, -0.025), (-0.0265, -0.025), (-0.0235, -0.0218), (-0.0165, -0.0218), (-0.0135, -0.025), (-0.0065, -0.025), (-0.0035, -0.0218), (0.0035, -0.0218), (0.0065, -0.025), (0.0135, -0.025), (0.0165, -0.0218), (0.0235, -0.0218), (0.0265, -0.025),
          (0.034, -0.025), (0.036, -0.022), (0.036, 0.023), (-0.036, 0.023)]


def spout(h: House, points: Sequence[Sequence[float]], tint: Tint) -> None:
    """Fluted pipe of folded aluminium along the points, which run in one upright plane: its bends are elbows of three crimps, longer lengths pushed into one another."""
    p = [np.asarray(q, float) for q in points]
    line, crimp = [p[0]], [False]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, w = a - b, c - b
        k, j = np.linalg.norm(u), np.linalg.norm(w)
        cos = float(np.clip(-(u @ w) / k / j, -1, 1))
        if cos > 0.985:
            line.append(b)
            crimp.append(False)
            continue
        t = min(0.05, 0.45 * k, 0.45 * j)
        q0, q1 = b + u / k * t, b + w / j * t
        line += [(1 - s) ** 2 * q0 + 2 * s * (1 - s) * b + s**2 * q1 for s in (0, 1)]
        crimp += [True, True]
    line.append(p[-1])
    crimp.append(False)
    q = np.array(line)
    s, n = np.array(FLUTED), len(FLUTED)
    side = np.array([1.0, 0, 0])
    d = np.diff(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    run = 0.0
    for k in range(len(q) - 1):  # each length by itself, so that its bends stay crisp
        cut = []
        for i in (k, k + 1):
            near = [d[j] for j in (i - 1, i) if 0 <= j < len(d)]
            plane = np.sum(near, axis=0)
            plane /= np.linalg.norm(plane)
            up = np.cross(side, d[k])
            grow = 0.965 if crimp[i] else 1.0
            ring = q[i] + np.outer(s[:, 0] * grow, side) + np.outer(s[:, 1] * grow, up / np.linalg.norm(up))
            cut.append(ring - np.outer((ring - q[i]) @ plane / (d[k] @ plane), d[k]))
        far = float(np.linalg.norm(q[k + 1] - q[k]))
        uv = np.array([(i * 0.012, run + e * far) for e in (0, 1) for i in range(n)])
        run += far
        f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        v = np.vstack(cut)
        if np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][3]] - v[f[0][0]]) @ (v[f[0][0]] - q[k]) < 0:
            f = [g[::-1] for g in f]
        h.m.add(v, f, "trim", tint, uv)
    end = q[-1] + np.outer(s[:, 0] * 0.93, side) + np.outer(s[:, 1] * 0.93, np.cross(side, d[-1])) - d[-1] * 0.012
    f = tuple(range(n))
    h.m.poly([tuple(end[i]) for i in (f if np.cross(end[1] - end[0], end[n // 2] - end[0]) @ d[-1] > 0 else f[::-1])], "rubber")  # the dark in its mouth


def strap(h: House, x: float, y: float, z: float, tint: Tint) -> None:
    """What holds a downspout to the wall: a band across its front, an ear on each side with a screw. y: the pipe's middle; the wall is 4.5 cm behind it."""
    m, back = h.m, y + 0.045
    m.box((x - 0.039, y - 0.0275, z - 0.013), (x + 0.039, y - 0.026, z + 0.013), "trim", tint, skip="k")
    for s in (-1, 1):
        a, b = sorted((x + s * 0.0375, x + s * 0.0392))
        m.box((a, y - 0.0275, z - 0.013), (b, back, z + 0.013), "trim", tint, skip="k")
        a, b = sorted((x + s * 0.0375, x + s * 0.061))
        m.box((a, back - 0.0016, z - 0.013), (b, back, z + 0.013), "trim", tint, skip="k")
        screw(h, x + s * 0.051, back - 0.0016, z, 0.0036, slot=False)


def lift(h: House, x: float, y: float, z: float, steel: bool = True) -> None:
    """A garage door's handle: a T on a round plate, a keyhole in its middle; z its middle."""
    m, t = h.m, STEEL if steel else BLACK
    with h.at((x, y, z), 0, 90):
        m.lathe([(0.031, 0), (0.0305, 0.003), (0.027, 0.0055), (0.014, 0.0075), (0.011, 0.012), (0.0105, 0.03)], "metal", 20, tint=dimmer(t, 0.9))
        m.lathe([(0.0125, 0.03), (0.0128, 0.045), (0.0105, 0.0485), (0, 0.049)], "metal", 14, tint=dimmer(t, 1.2))
    u = np.linspace(-1, 1, 9)
    m.tube(np.stack([x + 0.052 * u, y - 0.036 + 0.004 * u**2, np.full(9, z)], -1), 0.0082 * np.sqrt(np.clip(1.06 - np.abs(u) ** 5, 0.05, 1)), "metal", 10, t)
    m.box((x - 0.001, y - 0.0495, z - 0.005), (x + 0.001, y - 0.0488, z + 0.005), "rubber", skip="k")


def grip(h: House, x: float, y: float, z: float) -> None:
    """Folded steel to lift a garage door by, low on it."""
    m, t = h.m, dimmer(STEEL, 0.8)
    p = [(x - 0.075, y - 0.001, z), (x - 0.052, y - 0.001, z), (x - 0.044, y - 0.02, z), (x - 0.032, y - 0.028, z), (x + 0.032, y - 0.028, z), (x + 0.044, y - 0.02, z), (x + 0.052, y - 0.001, z), (x + 0.075, y - 0.001, z)]
    v = np.array([(a, b, c + s * 0.0125) for s in (-1, 1) for a, b, c in p])
    k = len(p)
    f = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
    m.add(v, f, "metal", t)
    m.add(v + (0, 0.0014, 0), [q[::-1] for q in f], "metal", dimmer(t, 0.6))
    for s, o in ((0, -1), (1, 1)):
        e = np.vstack([v[s * k : s * k + k], v[s * k : s * k + k] + (0, 0.0014, 0)])
        m.add(e, [q[::o] for q in f], "metal", t)
    for s in (-1, 1):
        screw(h, x + s * 0.0635, y - 0.0015, z, 0.0042, STEEL, 50 * s)


def digits(h: House, line: np.ndarray, tall: float, tint: Tint) -> None:
    """One cast numeral along its middle line: broad and flat, its edges sloped, a little brighter on its face; it stands off the wall by its pins."""
    m, p = h.m, np.asarray(line, float)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    side = np.cross(d, (0, -1.0, 0))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    w = 0.082 * tall
    if np.linalg.norm(p[0] - p[-1]) < 1e-6:
        side[0] = side[-1] = (side[0] + side[-1]) / np.linalg.norm(side[0] + side[-1])
    rows = [p - side * w + (0, 0.004, 0), p - side * w * 0.96 - (0, 0.0005, 0), p - side * w * 0.55 - (0, 0.0035, 0), p + side * w * 0.55 - (0, 0.0035, 0), p + side * w * 0.96 - (0, 0.0005, 0), p + side * w + (0, 0.004, 0)]
    k = len(p)
    for j, (a, b) in enumerate(itertools.pairwise(rows)):
        v = np.vstack([a, b])
        f = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
        out = np.cross(v[1] - v[0], v[k] - v[0])
        want = (0, -1.0, 0) if j == 2 else (side[0] * (j - 2) - (0, 0.3, 0))
        m.add(v, f if out @ np.asarray(want) > 0 else [q[::-1] for q in f], "metal", dimmer(tint, (0.6, 0.85, 1.15, 0.85, 0.6)[j]), smooth=True)
    for e, s in ((0, -1), (-1, 1)):
        q = [r[e] for r in rows]
        n = np.cross(q[1] - q[0], q[-1] - q[0])
        m.poly([tuple(c) for c in (q if n @ (d[e] * s) > 0 else q[::-1])], "metal", dimmer(tint, 0.7))


__all__ = ["catch", "closer", "coach", "digits", "faceted", "grip", "hinge", "knob", "lift", "screw", "section", "spout", "strap", "trough"]
