"""What the four of them wear out of doors: coats on pegs, scarves, mittens, boots, his shoes; what hangs in the closet. Metres, z up, the wall at y 0 and the room toward -y; what stands is on z 0 with its toe toward -y."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from drape import fall
from forms import bend, loops, oblong
from kit import PLAIN, Mesh, Tint, srgb
from things import at, ball, dim


def tubed(p: Mesh, path: Sequence[Sequence[float]], size: Sequence[tuple[float, float]], mat: str, tint: Tint, sides: int = 12, fine: int = 3, wrinkle: float = 0.0, seed: int = 0, shade: float = 0.0) -> np.ndarray:
    """A sleeve: a soft tube through the points, size (across, front to back) at each, creased round about where an arm would bend. Gives its line."""
    q = bend(path, fine)
    s = np.linspace(0, len(path) - 1, len(q))
    a, b = (np.interp(s, range(len(path)), np.array(size)[:, k]) for k in (0, 1))
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    y = np.array([0.0, 1, 0])
    out, tone = [], []
    t = np.arange(sides) / sides * 2 * math.pi
    for i in range(len(q)):
        x = np.cross(y, d[i])
        x /= np.linalg.norm(x)
        w = np.cross(d[i], x)
        k = 1 + wrinkle * np.sin(i * 2.3 + seed + 1.2 * np.sin(t + seed))
        out.append(q[i] + (a[i] * k * np.cos(t))[:, None] * x + (b[i] * k * np.sin(t))[:, None] * w)
        tone.append(np.c_[np.outer(1 - shade * (0.5 + 0.5 * np.sin(i * 2.3 + seed + 1.2 * np.sin(t + seed + 0.6))), tint[:3]), np.zeros(sides)])
    v, n = np.vstack(out), sides
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(q) - 1) for i in range(n)], mat, np.vstack(tone), smooth=True)
    return q


def parka(p: Mesh, tint: Tint, long: float, wide: float, seed: int = 0, lining: Tint | None = None, fur: Tint | None = None, rolls: int = 7, hang: bool = True) -> np.ndarray:
    """A quilted winter coat hung by the loop in its collar, its shoulders sloped from there: sewn across in rolls, a zip that is open at the top, pockets, a hood behind. Gives where its cuffs end."""
    lining = lining or dim(tint, 0.45)
    nu, nv = 16, rolls * 2
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    a = u * 2 - 1
    half = wide / 2 * np.interp(v, [0, 0.35, 0.72, 0.88, 0.96, 1], [1.06, 1.0, 1.0, 0.9, 0.56, 0.3])
    belly = np.interp(v, [0, 0.5, 0.85, 1], [0.105, 0.115, 0.1, 0.055])
    round_ = np.sqrt(np.clip(1 - np.abs(a) ** 2.6, 0, 1))
    puffed = 0.014 * np.abs(np.sin(v * rolls * math.pi)) ** 0.6 * (v < 0.93)
    fold = 0.012 * np.sin(a * 7 + seed) * (1 - v) + 0.007 * np.sin(a * 17 + seed * 2 + v * 3) * (1 - v)
    y = -(0.014 + belly * round_ * 1.0 + puffed * (0.35 + 0.65 * round_) + fold * round_)
    z = -long * (1 - v) - 0.05 * np.abs(a) ** 1.5 * (v > 0.9) * (v - 0.9) * 10 + 0.012 * np.sin(a * 5 + seed) * (1 - v)
    x = a * (half + puffed * 0.8)
    gap = 0.02 * np.clip((v - 0.62) / 0.3, 0, 1)  # open above, one side a little lower than the other
    x = x + np.sign(a + 1e-9) * gap * np.exp(-((a / 0.3) ** 2)) * 1.1
    z = z - 0.006 * (a > 0)
    seam = np.abs(np.sin(v * rolls * math.pi)) < 0.35
    tone = (0.72 + 0.34 * (~seam)) * (0.9 + 0.1 * round_) * np.where(v == 0, 0.8, 1)
    q = np.stack([x, y, z], -1).reshape(-1, 3)
    k = nu + 1
    mid = nu // 2
    faces = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(nv) for i in range(nu) if not (i in (mid - 1, mid) and j > nv * 0.66)]
    t = np.c_[np.clip(np.outer(tone.ravel(), tint[:3]), 0, 1), np.zeros(q.shape[0])]
    p.add(q, faces, "cloth_plain", t, np.c_[(u * wide * 1.3).ravel(), (v * long).ravel()], True)
    # What one sees in the opening: the lining, the loop, the back of the collar
    top = -0.004
    p.add(np.array([(-0.075, -0.018, top - 0.36), (0.075, -0.018, top - 0.36), (0.07, -0.016, top), (-0.07, -0.016, top)]), [(0, 1, 2, 3)], "cloth_plain", lining)
    # The zip, down both edges and closed below
    j0 = int(nv * 0.66)
    line = lambda i: np.array([q[j * k + i] + (0, -0.004, 0) for j in range(nv)])
    for i in (mid - 1, mid + 1):
        w = line(i)
        w[:j0, 0] = np.sign(i - mid) * 0.005 + q[mid, 0]
        w[:j0, 1] = [q[n * k + mid, 1] - 0.005 for n in range(j0)]
        p.tube(w, 0.0042, "plastic", 4, srgb("#26262a", "plastic"), caps=False)
    pull = q[(j0 - 1) * k + mid] + (0, -0.012, 0)
    p.bevel_box(pull + (-0.004, -0.002, -0.028), pull + (0.004, 0.002, 0.004), 0.0015, "chrome", (0.4, 0.4, 0.4, 0))
    # A stand-up collar: thick, open in front; the hood lies behind it
    s = np.linspace(-0.42, math.pi + 0.42, 13)
    c = np.c_[0.082 * np.cos(s), -0.052 + 0.045 * np.sin(s), -0.012 - 0.022 * np.clip(-np.sin(s), 0, 1)]
    p.tube(c, [0.012, *[0.024] * 11, 0.012], "cloth_plain", 8, dim(tint, 1.06))
    if fur:
        s = np.linspace(-0.2, math.pi + 0.2, 16)
        c = np.c_[0.12 * np.cos(s), -0.035 - 0.012 * np.sin(s), -0.03 + 0.05 * np.sin(s)]
        p.tube(c + 0.003 * np.sin(np.arange(16) * 2.1)[:, None], [0.012, *[0.024 + 0.004 * (i % 2) for i in range(14)], 0.012], "wool", 7, fur)
    for sx in (-1, 1):  # pockets on the slant, where hands go in
        r0, r1 = round(nv * 0.27), round(nv * 0.44)
        i0, i1 = (mid + sx * round(nu * 0.24), mid + sx * round(nu * 0.33))
        p.tube(np.array([q[r0 * k + i1], q[(r0 + r1) // 2 * k + (i0 + i1) // 2], q[r1 * k + i0]]) + (0, -0.006, 0), [0.006, 0.0075, 0.006], "cloth_plain", 5, dim(tint, 0.6))
    ends = []
    arm = min(long * 0.8, 0.6) if long > 0.5 else long * 0.92
    for sx in (-1, 1):
        r = wide * 0.155
        path = [(sx * wide * 0.27, -0.045, -0.05), (sx * wide * 0.43, -0.06, -0.12), (sx * wide * 0.545, -0.068, -arm * 0.5), (sx * wide * 0.57, -0.085, -arm * 0.8), (sx * wide * 0.545, -0.1, -arm)]
        line_ = tubed(p, path, [(r * 0.75, r * 0.7), (r * 1.08, r), (r * 1.05, r), (r, r), (r * 0.82, r * 0.82)], "cloth_plain", tint, 9, 3, 0.055, seed + sx, 0.22)
        tip, way = line_[-1], line_[-1] - line_[-2]
        way /= np.linalg.norm(way)
        n = 10  # the knitted cuff, turned in, dark within
        t_ = np.arange(n) / n * 2 * math.pi
        ex = np.cross((0.0, 1, 0), way)
        ex /= np.linalg.norm(ex)
        ey = np.cross(way, ex)
        ring = lambda f, g, tip=tip, ex=ex, ey=ey, way=way, r=r, t_=t_: tip + way * g + r * f * (np.cos(t_)[:, None] * ex + np.sin(t_)[:, None] * ey)
        loops(p, [ring(0.8, -0.012), ring(0.66, 0.004), ring(0.66, 0.042), ring(0.56, 0.044), ring(0.52, 0.01)], "wool", [dim(tint, 0.62), dim(tint, 0.7), dim(tint, 0.7), dim(tint, 0.4), dim(tint, 0.12)], cap=True)
        ends.append(tip + way * 0.04)
    if hang:
        p.tube([(-0.02, -0.02, -0.03), (-0.012, -0.034, 0.012), (0.012, -0.034, 0.012), (0.02, -0.02, -0.03)], 0.003, "cloth_plain", 4, lining, caps=False)
    return np.array(ends)


def mitten(p: Mesh, tint: Tint, k: float = 1.0, cuff: Tint | None = None) -> None:
    """Knitted, hanging by its cuff from the origin, flat side toward the room, thumb toward +x."""
    n = 12
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda x, z, a, b: np.c_[x + a * np.cos(t), b * np.sin(t), np.full(n, z)] * k
    # From its round tip up to the ribs
    hand = [ring(-0.001, -0.128, 0.008, 0.005), ring(-0.001, -0.124, 0.022, 0.011), ring(-0.001, -0.11, 0.031, 0.015), ring(0, -0.085, 0.035, 0.0165), ring(0, -0.06, 0.034, 0.0165), ring(0, -0.045, 0.027, 0.0145)]
    loops(p, hand, "wool", tint, first=True)
    loops(p, [ring(0, -0.045, 0.0275, 0.015), ring(0, -0.03, 0.0285, 0.0155), ring(0, -0.015, 0.028, 0.0155), ring(0, 0.0, 0.0295, 0.016), ring(0, 0.001, 0.024, 0.012), ring(0, -0.02, 0.02, 0.01)], "wool", [cuff or tint, dim(cuff or tint, 0.8), cuff or tint, dim(cuff or tint, 0.8), dim(tint, 0.6), dim(tint, 0.2)], cap=True)
    tubed(p, np.array([(0.02, 0, -0.058), (0.038, 0, -0.068), (0.046, 0, -0.084), (0.047, 0, -0.096)]) * k, np.array([(0.012, 0.012), (0.0135, 0.0125), (0.0115, 0.011), (0.004, 0.004)]) * k, "wool", tint, 8, 2)


def scarf(p: Mesh, dyes: Sequence[Tint], ends: tuple[float, float], wide: float = 0.15, seed: int = 0) -> None:
    """Long and knitted, thrown over a peg at the origin that sticks out toward -y: both ends hang, one longer, striped near the fringe."""
    for s, long in ((-1, ends[0]), (1, ends[1])):
        nu, nv = 6, max(8, round(long / 0.055))
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        narrow = np.interp(v, [0, 0.55, 0.9, 1], [1, 0.86, 0.5, 0.36])
        q = np.stack([(u - 0.5) * wide * narrow + s * 0.024 * (1 - v * 0.6) + 0.006 * np.sin(v * 9 + seed), -0.035 - 0.012 * (s > 0) - 0.012 * np.sin(u * 9 + seed + s) * (0.4 + 0.6 * v), 0.008 - long * (1 - v)], -1)
        rest = np.stack([u * wide, v * long], -1)
        x = fall(q, rest, v > 1 - 0.06 / long, wall=-0.008 - 0.012 * (s > 0), seconds=1.0, stiff=0.25, rounds=10, seed=seed + s)
        n = nu + 1
        rows = [dyes[1 + (j // 2) % (len(dyes) - 1)] if 1 < j < 8 and j % 4 < 2 else dyes[0] for j in range(nv)]
        a, b = np.gradient(x, axis=1), np.gradient(x, axis=0)
        way = np.cross(a, b)
        way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
        for j in range(nv):
            for side in (1, -1):
                w = (x + way * 0.004 * side)[j : j + 2].reshape(-1, 3)
                f = [(i, i + 1, n + i + 1, n + i)[::side] for i in range(nu)]
                p.add(w, f, "wool", rows[j], rest[j : j + 2].reshape(-1, 2), True)
        for i in range(9):  # its fringe
            c = x[0, 0] + (x[0, -1] - x[0, 0]) * (i + 0.5) / 9
            p.tube([c + (0, 0, 0.004), c + (0.002 * math.sin(i * 2), 0, -0.022), c + (0.006 * math.sin(i * 2.7), 0.002, -0.05)], [0.0042, 0.0034, 0.0022], "wool", 3, dyes[0], caps=False)
    s = np.linspace(-1, 1, 7)  # over the peg
    p.tube(np.c_[0.04 * s, np.full(7, -0.044), 0.018 - 0.035 * s**2], [0.02, 0.024, 0.026, 0.026, 0.026, 0.024, 0.02], "wool", 8, dyes[0])


def foot(k: float = 1.0, n: int = 16, left: bool = False) -> np.ndarray:
    """The outline of a sole, toe toward -y, counterclockwise: a right one, 0.29 long."""
    line = [(0.0, 0.145), (0.024, 0.138), (0.034, 0.112), (0.034, 0.07), (0.031, 0.02), (0.038, -0.03), (0.047, -0.075), (0.044, -0.115), (0.024, -0.14), (-0.004, -0.146), (-0.03, -0.128), (-0.041, -0.09), (-0.039, -0.045), (-0.029, 0.01), (-0.031, 0.07), (-0.031, 0.115)]
    q = np.array(line)[::-1] * k
    if left:
        q = (q * (-1, 1))[::-1]
    return q


def boot(p: Mesh, t: Tint, tall: float = 0.28, k: float = 0.72, left: bool = False, fleece: Tint = (0.8, 0.77, 0.7, 0), lean: float = 0.0) -> None:
    """A child's snow boot: a shell of rubber with a ridge round it, cleats, a shaft of quilted nylon that has sunk a little, a cord at the top, fleece. k: against a man's foot."""
    o = foot(1.0, left=left)
    n = len(o)
    mid = np.array([0.0, 0.055])
    a = np.arctan2(o[:, 1] - mid[1], o[:, 0] - mid[0])
    with at(p, scale=k):
        z3 = lambda ring, z: np.c_[ring, np.full(n, z) if np.ndim(z) == 0 else z]
        toe = 0.012 * np.clip((-o[:, 1] - 0.08) / 0.06, 0, 1)  # it curls up in front
        grow = lambda g: o * (1 + g) + (0, 0.002)
        cleat = 0.006 * (np.arange(n) % 2)
        loops(p, [z3(grow(-0.02), toe + cleat), z3(grow(0.03), toe + 0.006), z3(grow(0.05), toe + 0.024), z3(grow(0.05), toe + 0.031), z3(grow(0.0), toe + 0.034)], "rubber", PLAIN, first=True)
        # The foot closes over the instep into the ankle, whose middle lies behind
        ank = np.c_[0.0 + 0.052 * np.cos(a), mid[1] + 0.056 * np.sin(a)]
        rows, tone = [], []
        for z, s, g in ((0.033, 0.0, 0.0), (0.05, 0.03, 0.01), (0.072, 0.16, 0.0), (0.09, 0.42, 0.0), (0.105, 0.75, 0.0), (0.122, 1.0, -0.02)):
            q = o * (1 - s) * (1 + g) + ank * s * (1 + g)
            rows.append(z3(q, z + toe * (1 - s)))
            tone.append(dim(t, 0.85 + 0.15 * (z > 0.04)))
        loops(p, rows, "plastic", tone)
        loops(p, [z3(o * 1.03, 0.048 + toe), z3(o * 1.05, 0.052 + toe), z3(o * 1.02, 0.057 + toe)], "plastic", dim(t, 1.25))
        up, tone = [], []
        m = 4 if k > 0.6 else 2
        for i in range(m * 2 + 1):  # the shaft in soft rolls, fallen in on itself
            f = i / (m * 2)
            z = 0.12 + (tall / k - 0.14) * f
            r = 0.98 + 0.13 * f + 0.05 * (i % 2)
            up.append(np.c_[lean * f**2 + 0.052 * r * np.cos(a), mid[1] + 0.012 * f + 0.057 * r * np.sin(a), np.full(n, z) + 0.006 * np.sin(a * 2 + i) * f])
            tone.append(dim(t, 1.06 if i % 2 else 0.62))
        loops(p, up, "cloth_plain", tone)
        top = up[-1]
        c = top.mean(0)
        ring = lambda g, dz: c + (top - c) * (g, g, 1) + (0, 0, dz)
        loops(p, [ring(0.98, -0.004), ring(1.12, 0.008), ring(1.04, 0.025), ring(0.86, 0.02), ring(0.74, -0.08)], "wool", [fleece] * 3 + [dim(fleece, 0.8), dim(fleece, 0.1)], cap=True)
        for s in (-1, 1):  # the cord that draws it shut
            e = c + np.array([s * 0.008, -0.068, -0.028])
            p.tube([e, e + (s * 0.004, -0.006, -0.03), e + (s * 0.01, -0.003, -0.06)], 0.0032, "cloth_plain", 4, dim(fleece, 0.9), caps=False)
        ball(p, c + (0, -0.072, -0.026), 0.0085, "plastic", srgb("#1c1c20", "plastic"), 7, 4)


def shoe(p: Mesh, t: Tint, left: bool = False) -> None:
    """His, of brown leather, for work that is not dirty: welt, heel, a cap over the toes, tongue, laces still tied, trodden down a little at the back where he slips in."""
    o = foot(1.0, left=left)
    n = len(o)
    toe = 0.007 * np.clip((-o[:, 1] - 0.09) / 0.05, 0, 1)
    z3 = lambda ring, z: np.c_[ring, np.full(n, z) if np.ndim(z) == 0 else z]
    heel = np.where(o[:, 1] > 0.06, 0.0, 0.012)  # daylight under the arch
    loops(p, [z3(o * 0.99, heel + toe), z3(o * 1.0, 0.024 + toe), z3(o * 1.045, 0.026 + toe), z3(o * 1.045, 0.032 + toe), z3(o * 0.98, 0.0335 + toe)], "rubber", [PLAIN, PLAIN, dim(srgb("#6a4a30", "rubber"), 1), dim(srgb("#6a4a30", "rubber"), 1), PLAIN], first=True)
    # The upper: rings that draw in from the welt to the opening, which lies behind the laces
    a = np.arctan2(o[:, 1] - 0.045, o[:, 0])
    top = np.c_[0.027 * np.cos(a), 0.068 + 0.062 * np.sin(a)]
    back = np.clip((o[:, 1] - 0.03) / 0.1, 0, 1)
    rows, tone = [], []
    for s, z, g in ((0.0, 0.033, 0.0), (0.02, 0.044, 0.02), (0.1, 0.058, 0.0), (0.3, 0.07, -0.02), (0.6, 0.08, -0.03), (1.0, 0.0, 0.0)):
        q = (o * (1 - s) + top * s) * (1 + g)
        front = np.clip((-q[:, 1] - 0.02) / 0.12, 0, 1)
        high = z + toe * (1 - s) - 0.012 * front * s * 2 if s < 1 else 0.088 + 0.012 * back - 0.004 * np.abs(np.cos(a))
        if s < 1:
            high = high + 0.012 * back * s
        rows.append(z3(q, high))
        crease = 0.12 * np.exp(-(((q[:, 1] + 0.055) / 0.014) ** 2)) + 0.1 * np.exp(-(((q[:, 1] + 0.032) / 0.01) ** 2))
        rub = 0.25 * np.clip((-q[:, 1] - 0.1) / 0.04, 0, 1)
        tone.append(np.c_[np.outer((0.92 + 0.08 * (s > 0.05)) * (1 - crease + rub), t[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(5) for i in range(n)], "plastic", np.vstack(tone), smooth=True)
    rim = rows[-1]
    p.tube(np.vstack([rim, rim[:1]]), 0.0034, "plastic", 5, dim(t, 0.7), caps=False)
    c = rim.mean(0)
    loops(p, [rim, c + (rim - c) * (0.86, 0.9, 1) + (0, 0, -0.012), c + (rim - c) * (0.95, 0.97, 1) + (0, -0.004, -0.045)], "cloth_plain", [dim(t, 0.5), srgb("#8a7050", "cloth_plain"), dim(srgb("#5a4630", "cloth_plain"), 0.5)], cap=True)
    q = bend([(0, 0.022, 0.108), (0, 0.0, 0.092), (0, -0.03, 0.078), (0, -0.06, 0.066)], 2)  # the tongue between its two flaps
    p.add(np.vstack([q + (s * 0.017, 0, -0.002) for s in (-1, 1)]), [(i, i + 1, 8 + i, 7 + i) for i in range(6)], "plastic", dim(t, 0.85), smooth=True)
    lace = srgb("#2a1c12", "cloth_plain")
    for i in range(4):
        y, z = 0.0 - 0.0155 * i, 0.0955 - 0.0062 * i
        p.tube([(-0.02, y, z - 0.005), (0, y - 0.003, z + 0.0015), (0.02, y, z - 0.005)], 0.0019, "cloth_plain", 4, lace, caps=False)
    for s in (-1, 1):
        p.tube(bend([(0, 0.0, 0.098), (s * 0.018, 0.006, 0.106), (s * 0.034, -0.006, 0.092), (s * 0.018, -0.008, 0.094), (0, 0.0, 0.098)], 2), 0.0017, "cloth_plain", 4, lace, caps=False)
        p.tube([(0, 0.0, 0.098), (s * 0.014, -0.02, 0.092), (s * 0.03, -0.034, 0.07)], 0.0017, "cloth_plain", 4, lace, caps=False)


def hanging(p: Mesh, wide: float, long: float, tint: Tint, seed: int, mat: str = "cloth_plain", open_: bool = True, arm: float = 0.58) -> None:
    """A coat on its hanger, seen from its side as often as from in front: hook at the origin, its shoulders across x; front toward -y. Lapels, a vent of dark between them."""
    steel: Tint = (0.4, 0.4, 0.42, 0)
    p.tube(bend([(0.0, 0, -0.085), (0, 0, -0.03), (0.016, 0, 0.0), (0.0, 0, 0.016), (-0.013, 0, 0.004)], 2), 0.0021, "metal", 4, steel, caps=False)
    p.tube(bend([(-wide * 0.43, 0, -0.135), (-wide * 0.2, 0, -0.1), (0, 0, -0.085), (wide * 0.2, 0, -0.1), (wide * 0.43, 0, -0.135)], 2), [0.007, *[0.009] * 7, 0.007], "oak", 6, (0.5, 0.4, 0.3, 0))
    n, m = 12, 6
    t = np.arange(n) / n * 2 * math.pi
    rows, tone = [], []
    for j in range(m + 1):
        f = j / m
        z = -0.1 - 0.02 * (f == 0) * 0 - long * (1 - f)
        half = wide / 2 * np.interp(f, [0, 0.5, 0.86, 0.95, 1], [0.98, 0.9, 1.0, 0.86, 0.28])
        deep = np.interp(f, [0, 0.8, 0.95, 1], [0.075, 0.07, 0.05, 0.035])
        fold = 1 + 0.16 * (1 - f) ** 1.2 * np.sin(t * 5 + seed) + 0.07 * (1 - f) * np.sin(t * 9 + seed * 2)
        rows.append(np.c_[half * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8, deep * np.sin(t) * fold, z - 0.035 * np.abs(np.cos(t)) * (f > 0.9) * 0.6 + 0.006 * np.sin(t * 3 + seed) * (f == 0)])
        tone.append(np.c_[np.outer(np.clip(0.95 + 0.16 * (fold - 1) / 0.16 * (1 if f < 0.9 else 0), 0.7, 1.15), tint[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m) for i in range(n)], mat, np.vstack(tone), smooth=True)
    p.poly(rows[0][::-1], mat, dim(tint, 0.15))
    ring = rows[-1]  # the collar, turned down
    c = ring.mean(0)
    p.tube(np.vstack([ring, ring[:1]]) + (0, 0, 0.004), 0.014, mat, 6, dim(tint, 1.08), caps=False)
    p.poly(ring + (0, 0, 0.002), mat, dim(tint, 0.2))
    if open_:
        for s in (-1, 1):
            f_ = [(s * 0.004, -0.083, -0.1 - long * 0.42), (s * 0.052, -0.081, -0.1 - long * 0.17), (s * 0.075, -0.074, -0.1 - long * 0.1), (s * 0.05, -0.058, -0.1), (s * 0.03, -0.054, -0.098)]
            p.poly(f_[::s], mat, dim(tint, 1.12)), p.poly([(x, y + 0.004, z) for x, y, z in f_][::-s], mat, dim(tint, 0.6))
        for i in range(3):
            ball(p, (0.014, -0.0825, c[2] - long * (0.47 + 0.15 * i)), 0.0095, "plastic", srgb("#1c1610", "plastic"), 7, 3, 0.9)
    for s in (-1, 1):
        path = [(s * wide * 0.42, 0, -0.15), (s * wide * 0.52, 0, -0.24), (s * wide * 0.545, -0.012, -0.1 - arm * 0.6), (s * wide * 0.53, -0.035, -0.1 - arm)]
        line = tubed(p, path, [(0.05, 0.056), (0.05, 0.06), (0.046, 0.054), (0.04, 0.047)], mat, dim(tint, 0.97), 8, 2, 0.04, seed + s, 0.18)
        q = np.arange(10) / 10 * 2 * math.pi
        p.poly(np.c_[line[-1][0] + 0.036 * np.cos(q), line[-1][1] + 0.042 * np.sin(q), np.full(10, line[-1][2] + 0.006)][::-1], mat, dim(tint, 0.12))


def sweeper(p: Mesh) -> None:
    """An upright of 1980: hood with a lamp and a bumper, its handle locked, the bag slack on its spring, the flex wound on two hooks. Front toward -y."""
    red, grey = srgb("#8a2c24", "plastic"), srgb("#2a2a2c", "plastic")
    o = lambda x0, y0, x1, y1, r, z, dz=0.0: np.c_[(q := oblong(x0, y0, x1, y1, r, 3)), z + dz * np.clip((q[:, 1] - y0) / (y1 - y0), 0, 1)]
    loops(p, [o(-0.172, -0.172, 0.172, 0.13, 0.05, 0.018), o(-0.178, -0.178, 0.178, 0.135, 0.055, 0.026), o(-0.178, -0.178, 0.178, 0.135, 0.055, 0.044), o(-0.168, -0.168, 0.168, 0.13, 0.05, 0.05)], "rubber", PLAIN, first=True)
    loops(p, [o(-0.168, -0.168, 0.168, 0.13, 0.05, 0.05), o(-0.165, -0.165, 0.165, 0.128, 0.05, 0.07), o(-0.15, -0.14, 0.15, 0.12, 0.05, 0.092, 0.012), o(-0.1, -0.08, 0.1, 0.1, 0.045, 0.112, 0.03), o(-0.07, -0.03, 0.07, 0.085, 0.04, 0.145, 0.02)], "plastic", [dim(red, 0.8), red, red, red, dim(red, 0.9)], cap=True)
    p.bevel_box((-0.055, -0.158, 0.071), (0.055, -0.138, 0.091), 0.006, "enamel", (0.62, 0.6, 0.52, 0))
    for s in (-1, 1):
        with at(p, (s * 0.165, 0.09, 0.034), roll=90):
            p.lathe([(0.0005, -0.014), (0.03, -0.012), (0.033, -0.006), (0.033, 0.006), (0.03, 0.012), (0.0005, 0.014)], "rubber", 14)
    p.tube(bend([(0, 0.06, 0.13), (0, 0.095, 0.4), (0, 0.115, 0.9), (0, 0.11, 1.08), (0, 0.065, 1.16), (0, 0.0, 1.165)], 2), [0.013, 0.012, *[0.0115] * 5, 0.0125, *[0.0155] * 3], "chrome", 8, (0.46, 0.45, 0.43, 0))
    p.tube(bend([(0, 0.105, 1.09), (0, 0.065, 1.16), (0, 0.0, 1.165)], 2), 0.0165, "rubber", 9)
    # The bag: cloth, full below, hanging in from its clip
    n = 16
    t = np.arange(n) / n * 2 * math.pi
    rows, tone, bag = [], [], srgb("#4f4a40", "cloth_plain")
    for z, w, d, y in ((0.15, 0.03, 0.025, 0.02), (0.17, 0.06, 0.045, 0.0), (0.24, 0.088, 0.07, -0.012), (0.34, 0.092, 0.07, -0.005), (0.46, 0.08, 0.05, 0.02), (0.6, 0.074, 0.034, 0.045), (0.74, 0.07, 0.024, 0.062), (0.84, 0.066, 0.016, 0.075), (0.86, 0.06, 0.008, 0.078)):
        k = 1 + 0.1 * np.sin(t * 4 + z * 14) * (z < 0.7)
        rows.append(np.c_[w * np.cos(t) * (1 + 0.04 * np.sin(z * 40)), y + d * np.sin(t) * k, z + 0.006 * np.sin(t * 3 + z * 20)])
        tone.append(np.c_[np.outer(0.95 + 0.14 * np.sin(t * 4 + z * 14), bag[:3]), np.zeros(n)])
    v = np.vstack(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(8) for i in range(n)], "cloth_plain", np.vstack(tone), smooth=True)
    p.bevel_box((-0.068, 0.062, 0.848), (0.068, 0.09, 0.872), 0.005, "plastic", grey)
    p.tube([(0, 0.078, 0.87), (0, 0.1, 0.96)], 0.005, "chrome", 5, caps=False)
    for z in (0.56, 0.93):  # its flex, a loop too short left hanging
        p.tube([(0, 0.12, z), (0, 0.15, z), (0, 0.155, z + 0.014 * (1 if z > 0.8 else -1))], 0.006, "plastic", 5, grey)
    for i in range(3):
        x = 0.011 + 0.0065 * i
        p.tube(bend([(x, 0.135, 0.94), (x + 0.008, 0.139, 0.75), (x, 0.135, 0.55), (0, 0.14, 0.535 - 0.004 * i), (-x, 0.135, 0.55), (-x - 0.008, 0.139, 0.75), (-x, 0.135, 0.94), (0, 0.14, 0.95 + 0.004 * i), (x, 0.135, 0.94)], 1), 0.0032, "plastic", 4, grey, caps=False)



def robe(p: Mesh, tint: Tint, long: float, half: Sequence[tuple[float, float]], deep: Sequence[tuple[float, float]], mat: str = "cloth_plain", folds: float = 0.012, waves: int = 5, seed: int = 0, n: int = 26, m: int = 10, wall: float = -0.004) -> np.ndarray:
    """What is cut long and hangs against a door, whole all round: from the neck at the origin down. half, deep: (how far down, metres; half its width, its depth there); its folds grow toward the hem. Gives its rows, (m + 1, n, 3), from
    the hem up; corner n * 3 // 4 of a row is the middle of its front."""
    t = np.arange(n) / n * 2 * math.pi
    down = np.unique(np.r_[np.linspace(0, long, m - 3), [q for q, _ in half if q > 0.001]])[::-1]
    rows, tone = [], []
    for z in down:
        a, b = np.interp(z, *np.array(half).T), np.interp(z, *np.array(deep).T)
        f = z / long
        w = folds * f**0.8 * (np.sin(t * waves + seed) + 0.5 * np.sin(t * (waves * 2 - 1) + seed * 1.7 + z * 2))
        x = (a + w) * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.85
        y = -b / 2 + (b / 2 + w * 1.3) * np.sin(t)
        rows.append(np.c_[x, np.minimum(y - 0.004, wall), -z + 0.03 * np.abs(np.cos(t)) * (z < 0.05) * 0 - 0.008 * np.sin(t * 2 + seed) * (f == 1)])
        tone.append(np.c_[np.outer(np.clip(0.98 + 7 * w, 0.72, 1.12), tint[:3]), np.zeros(n)])
    v, k = np.vstack(rows), len(rows)
    p.add(v, [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(k - 1) for i in range(n)], mat, np.vstack(tone), smooth=True)
    p.poly(rows[0][::-1], mat, dim(tint, 0.2))
    return np.array(rows)


def front(rows: np.ndarray, x: float, z: float, off: float = 0.003) -> np.ndarray:
    """The place on a robe's front at x and height z."""
    n = rows.shape[1]
    half = rows[:, n // 2 :, :]
    zs = half[..., 2].mean(1)
    y = [float(np.interp(x, r[:, 0], r[:, 1])) for r in half]
    return np.array([x, float(np.interp(z, zs, y)) - off, z])


def uniform(p: Mesh, white: Tint) -> None:
    """A nurse's, short sleeves and buttons all the way, on a wire hanger whose hook is at the origin."""
    p.tube(bend([(0, -0.018, -0.068), (0, -0.018, -0.02), (0.018, -0.018, 0.002), (0.012, -0.012, 0.03), (0.0, 0.012, 0.115)], 2), 0.0024, "metal", 5, caps=False)
    p.tube(bend([(-0.19, -0.035, -0.128), (-0.05, -0.02, -0.08), (0, -0.018, -0.068), (0.05, -0.02, -0.08), (0.19, -0.035, -0.128)], 2), 0.0045, "metal", 5, caps=False)
    with at(p, (0, 0, -0.082)):
        rows = robe(p, white, 1.0, ((0, 0.055), (0.012, 0.09), (0.05, 0.19), (0.12, 0.196), (0.2, 0.19), (0.39, 0.158), (0.44, 0.16), (0.58, 0.195), (1.0, 0.235)), ((0, 0.035), (0.06, 0.07), (0.2, 0.095), (0.4, 0.075), (0.6, 0.085), (1.0, 0.1)), "cloth_plain", 0.011, 6, 2)
        on_ = lambda x, z, off=0.003: front(rows, x, z, off)
        for s in (-1, 1):
            path = [(s * 0.15, -0.045, -0.06), (s * 0.21, -0.05, -0.11), (s * 0.245, -0.052, -0.19), (s * 0.258, -0.054, -0.245)]
            line = tubed(p, path, [(0.05, 0.036), (0.062, 0.042), (0.066, 0.045), (0.068, 0.046)], "cloth_plain", dim(white, 0.97), 12, 2, 0.03, s, 0.1)
            way = line[-1] - line[-2]
            tubed(p, [line[-1] - way * 0.9, line[-1], line[-1] + way * 0.15], [(0.072, 0.049), (0.073, 0.05), (0.066, 0.045)], "cloth_plain", dim(white, 1.05), 12, 1)
            t = np.arange(12) / 12 * 2 * math.pi
            p.poly(np.c_[line[-1][0] + 0.066 * np.cos(t), line[-1][1] + 0.044 * np.sin(t), np.full(12, line[-1][2] + 0.008)][::-1], "cloth_plain", dim(white, 0.2))
            o = [on_(s * 0.004, -0.115, 0.007), on_(s * 0.05, -0.1, 0.013), on_(s * 0.088, -0.062, 0.012), (s * 0.058, -0.03, 0.006), (s * 0.03, -0.045, -0.004), on_(s * 0.022, -0.05, 0.008)]  # a pointed collar
            p.poly(o[::s], "cloth_plain", dim(white, 1.1))
        p.add(np.array([on_(-0.03, -0.052, 0.002), on_(0.0, -0.11, 0.002), on_(0.03, -0.052, 0.002), (0.034, -0.02, 0.0), (-0.034, -0.02, 0.0)]), [(0, 1, 2, 3, 4)], "cloth_plain", dim(white, 0.45))
        zs = np.linspace(-0.12, -0.985, 9)
        p.tube([on_(0.012, z, 0.0012) for z in zs], 0.0016, "cloth_plain", 4, dim(white, 0.62), caps=False)  # the edge that buttons over
        for i in range(8):
            c = on_(0.0, -0.15 - 0.095 * i, 0.0035)
            with at(p, c, pitch=90):
                p.lathe([(0.0062, 0), (0.0058, 0.0016), (0.0004, 0.0012)], "plastic", 9, tint=dim(white, 0.72))
        for z, k in ((-0.395, 0.6), (-0.43, 0.6)):  # its belt, sewn on
            ring = [on_(x, z, 0.001) for x in np.linspace(-0.15, 0.15, 9)]
            p.tube(ring, 0.0017, "cloth_plain", 4, dim(white, k), caps=False)
        for x, z, w, h in ((0.095, -0.24, 0.075, 0.085), (-0.105, -0.6, 0.11, 0.13), (0.105, -0.6, 0.11, 0.13)):  # pockets
            q = [on_(x + a * w / 2, z + b * h / 2, 0.0035) for b in (-1, 1) for a in (-1, 0, 1)]
            p.add(np.array([*q, *(np.array(c) + (0, -0.0008, 0.016 * (1 if i > 2 else 0) * 0) for i, c in enumerate(q))]), [(0, 1, 4, 3), (1, 2, 5, 4)], "cloth_plain", dim(white, 0.93), smooth=True)
            p.tube([q[3], q[4], q[5]], 0.0022, "cloth_plain", 4, dim(white, 0.7), caps=False)
        for x, hue in ((0.08, "#24407a"), (0.096, "#b01c1c")):  # what she writes with
            c = on_(x, -0.2, 0.004)
            p.tube([c + (0, 0, -0.02), c + (0, -0.002, 0.03)], 0.0036, "plastic", 7, srgb(hue, "plastic"))
        c = on_(-0.09, -0.19, 0.006)
        with at(p, c, 10, roll=3):  # a badge without a name
            p.bevel_box((-0.032, -0.002, -0.02), (0.032, 0.001, 0.02), 0.001, "plastic", (0.62, 0.62, 0.6, 0))
            p.poly([(-0.03, -0.0024, 0.008), (0.03, -0.0024, 0.008), (0.03, -0.0024, 0.0175), (-0.03, -0.0024, 0.0175)], "plastic", srgb("#2a6a7a", "plastic"))
            p.poly([(-0.027, -0.0024, -0.016), (-0.01, -0.0024, -0.016), (-0.01, -0.0024, 0.004), (-0.027, -0.0024, 0.004)], "paper", srgb("#8a6a50", "paper"))
            for z in (-0.002, -0.01):
                p.poly([(-0.004, -0.0024, z), (0.026, -0.0024, z), (0.026, -0.0024, z + 0.003), (-0.004, -0.0024, z + 0.003)], "paper", srgb("#3a3a3a", "paper"))


def gown(p: Mesh, t: Tint) -> None:
    """A dressing gown on a hook at the origin, by the loop in its collar: all its cloth falls from one spot; quilted shawl collar, turned-up sleeves, its belt still through one loop."""
    pale = dim(t, 1.3)
    with at(p, (0, 0, -0.01)):
        rows = robe(p, t, 1.16, ((0, 0.05), (0.03, 0.1), (0.1, 0.165), (0.25, 0.19), (0.5, 0.19), (0.8, 0.215), (1.16, 0.25)), ((0, 0.05), (0.1, 0.12), (0.3, 0.13), (0.6, 0.105), (1.16, 0.115)), "wool", 0.017, 5, 4)
        on_ = lambda x, z, off=0.003: front(rows, x, z, off)
        for s in (-1, 1):
            path = [(s * 0.1, -0.06, -0.075), (s * 0.18, -0.068, -0.17), (s * 0.225, -0.072, -0.34), (s * 0.232, -0.082, -0.52), (s * 0.222, -0.092, -0.63)]
            line = tubed(p, path, [(0.05, 0.042), (0.064, 0.05), (0.064, 0.052), (0.066, 0.054), (0.068, 0.056)], "wool", dim(t, 0.95), 12, 2, 0.05, s + 3, 0.2)
            way = (line[-1] - line[-2]) / np.linalg.norm(line[-1] - line[-2])
            c = line[-1]
            tubed(p, [c - way * 0.075, c - way * 0.07, c - way * 0.03, c + way * 0.004, c + way * 0.008], [(0.068, 0.056), (0.077, 0.064), (0.079, 0.066), (0.077, 0.064), (0.06, 0.05)], "wool", pale, 12, 1, 0.02, s)
            a = np.arange(12) / 12 * 2 * math.pi
            p.poly(np.c_[c[0] + 0.062 * np.cos(a), c[1] + 0.052 * np.sin(a), np.full(12, c[2] - 0.004)][::-1], "wool", dim(t, 0.2))
            zs, xs = (0.0, -0.06, -0.16, -0.3, -0.46, -0.58), (0.03, 0.062, 0.075, 0.056, 0.03, 0.012)
            q = [(s * 0.045, -0.035, 0.006), *(on_(s * x, z, 0.007) for x, z in zip(xs[1:], zs[1:]))]
            p.tube(bend(q, 2), [0.016, 0.02, 0.024, 0.026, 0.027, 0.026, 0.024, 0.021, 0.018, 0.015, 0.01], "wool", 8, pale, caps=False)
        q = np.linspace(0, math.pi, 6)
        p.tube(np.c_[0.047 * np.cos(q), -0.035 + 0.02 * np.sin(q), 0.006 + 0.006 * np.sin(q)], 0.017, "wool", 8, pale, caps=False)
        zs = np.array([-0.05, -0.12, -0.2, -0.3, -0.4, -0.5])
        ws = np.array([0.05, 0.066, 0.066, 0.05, 0.03, 0.006])
        p.add(np.array([on_(e * a, z, 0.006) for z, a in zip(zs, ws) for e in (-1, 0, 1)]), [(3 * j + i, 3 * j + 3 + i, 3 * j + 4 + i, 3 * j + 1 + i) for j in range(5) for i in (0, 1)], "wool", dim(t, 0.38), smooth=True)  # the lining, in the dark between
        for x, z1, seed in ((-0.02, -1.0, 0.0), (0.03, -0.86, 1.0)):  # both ends of its belt
            zs = np.linspace(-0.5, z1, 5)
            line = np.array([on_(x * (1 + 0.6 * i / 4) + 0.006 * math.sin(i * 2 + seed), z, 0.007) for i, z in enumerate(zs)])
            p.tube(line, [0.008, 0.0085, 0.0085, 0.0085, 0.0075], "wool", 6, dim(t, 1.18))
        for s in (-1, 1):  # the loops for it, and two patch pockets
            c = on_(s * 0.17, -0.5, 0.002)
            p.tube([c + (0, 0, 0.03), c + (0, -0.008, 0.015), c + (0, -0.008, -0.015), c + (0, 0, -0.03)], 0.0025, "wool", 4, dim(t, 0.8), caps=False)
            p.tube([on_(s * 0.06, -0.655, 0.004), on_(s * 0.115, -0.65, 0.005), on_(s * 0.17, -0.655, 0.004)], 0.0075, "wool", 6, pale)
    p.tube(bend([(0, -0.004, -0.012), (0, -0.04, -0.018), (0, -0.06, -0.004), (0, -0.064, 0.018)], 1), 0.0048, "chrome", 6, srgb("#b08a40", "chrome"))
    p.tube([(-0.02, -0.03, -0.012), (-0.008, -0.05, 0.004), (0.008, -0.05, 0.004), (0.02, -0.03, -0.012)], 0.0028, "wool", 4, dim(t, 0.7), caps=False)
