"""Behind the quiet man's house: her garden, and what he hears there. He took the iron frame out of an old piano and set it up for her climbing rose, its strings still in it; the wind plays them. Nine rose bushes sit before it in burlap, in two arcs
he measured. On the bench in the first row one place is brushed clear, and beside it the snow has the shape of a coat: hers, that hangs indoors with snow on its shoulders. Axes and helpers: by_ladder.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from by_grandmother import beam
from by_ladder import lead, over, rim
from handtools import loft
from kit import Mesh, Tint
from shape import Array, Asset, Fine, both, clay, np, plain
from things import heap, ridge
from yards import strung

HARP = (-2.4, -15.4)
UP = 0.44
"""How high the frame's foot hangs over the snow."""
TOP, SIDE = 1.30, 0.72
BRONZE, RUST = (0.92, 0.62, 0.27, 0.0), plain("#6e4630", "metal")


def bow_at(x: Array) -> Array:
    """The lower rail of the frame, from the long strings at the left up to the short ones at the right."""
    p = clay.smooth([(-0.72, 0.075), (-0.42, 0.06), (-0.12, 0.12), (0.18, 0.30), (0.46, 0.55), (0.72, 0.84)], 40)
    return np.interp(x, p[:, 0], p[:, 1])


def band(m: Mesh, path: Sequence[Sequence[float]], wide: float, y0: float, y1: float, tint: Tint, far: bool, soft: float = 0.006, mat: str = "metal") -> None:
    """Cast iron along a line in the plane x, z: `wide` across it, from y0 (the front) to y1, its front edges rounded."""
    p = np.asarray(path, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], -1)
    w = wide / 2
    sec = [(-w, y1), (-w, y0), (w, y0), (w, y1)] if far else [(-w, y1), (-w, y0 + soft), (-w + 0.3 * soft, y0 + 0.3 * soft), (-w + soft, y0), (w - soft, y0), (w - 0.3 * soft, y0 + 0.3 * soft), (w, y0 + soft), (w, y1)]
    k, r = len(p), len(sec)
    v = np.array([[q[0] + e * a[0], y, q[1] + e * a[1]] for q, a in zip(p, n) for e, y in sec])
    f = [(i * r + j, i * r + (j + 1) % r, (i + 1) * r + (j + 1) % r, (i + 1) * r + j) for i in range(k - 1) for j in range(r)]
    a, b, c = v[f[0][0]], v[f[0][1]], v[f[0][2]]
    if np.cross(b - a, c - a) @ ((a + c) / 2 - np.array([p[0][0], (y0 + y1) / 2, p[0][1]])) < 0:
        f = [q[::-1] for q in f]
    m.add(v, f, mat, tint, smooth=not far)
    for i in (0, k - 1):
        q = list(range(i * r, i * r + r))
        side = np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[0]]) @ np.array([d[i][0], 0, d[i][1]]) * (1 if i else -1)
        m.add(v[q], [range(r) if side > 0 else range(r)[::-1]], mat, tint)


def back_blue_harp() -> Asset:
    """The frame on its two posts, strings, pins, red felt woven through the middle ones, a climbing rose in and out of it, a string of blue bulbs round its outline and its lead to the house."""
    a = Asset("back_blue_harp")
    low = over("blue", *HARP)
    rng = np.random.default_rng(17)
    xs = np.linspace(-SIDE, SIDE, 26)
    outline = [(-SIDE - 0.055, UP + 0.03), (-SIDE - 0.055, UP + 0.6), (-SIDE - 0.05, UP + TOP + 0.02), (-SIDE + 0.03, UP + TOP + 0.045), (0, UP + TOP + 0.05), (SIDE - 0.03, UP + TOP + 0.045), (SIDE + 0.05, UP + TOP + 0.01), (SIDE + 0.055, UP + 1.1),
               (SIDE + 0.045, UP + 0.80), *((float(x) + 0.03, UP + float(bow_at(x)) - 0.055) for x in (0.46, 0.18, -0.12, -0.42)), (-SIDE - 0.02, UP + 0.005)]
    way = clay.smooth([(x, -0.040, z) for x, z in outline], 190)
    run = float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum())

    def draw(m: Fine, far: bool) -> None:
        for s in (-1, 1):  # posts, and the straps that hold it to them
            x = s * (SIDE + 0.135)
            beam(m, (x, 0.03, float(low(x, 0)) - 0.2), (x, 0.03, UP + TOP + 0.24), 0.09, 0.09, far, (1.0, 0.96, 0.88, 0.2), (0, 1, 0))
            if not far:
                for z in (UP + 0.16 if s < 0 else UP + 0.92, UP + TOP - 0.07):
                    m.bevel_box((min(x - s * 0.10, x + s * 0.045), -0.022, z - 0.02), (max(x - s * 0.10, x + s * 0.045), -0.015, z + 0.02), 0.002, "metal", RUST)
                    m.push((x, -0.022, z), pitch=90)
                    m.lathe([(0.011, 0.0), (0.0105, 0.005), (0.0004, 0.006)], "metal", 8, tint=RUST)
                    m.pop()
                heap(m, (x, 0.03, UP + TOP + 0.24), 0.052, 0.05, far, 3 + s, 0.55, 14)
                rim(m, (x, 0.03), 0.085, 0.08, 0.13, far, 6 + s, 16)
        m.push((0, 0, UP))
        # The casting: flange for the pins, two sides, the long curve below, ribs
        band(m, [(-SIDE - 0.03, TOP - 0.085), (SIDE + 0.03, TOP - 0.085)], 0.17, -0.004, 0.022, BRONZE, far)
        band(m, [(-SIDE - 0.03, TOP - 0.012), (SIDE + 0.03, TOP - 0.012)], 0.034, -0.026, 0.022, BRONZE, far)
        band(m, [(-SIDE, 0.05), (-SIDE, TOP - 0.02)], 0.062, -0.026, 0.022, BRONZE, far)
        band(m, [(SIDE, 0.82), (SIDE, TOP - 0.02)], 0.062, -0.026, 0.022, BRONZE, far)
        q = xs if not far else xs[::5]
        band(m, np.c_[q, bow_at(q)], 0.085, -0.006, 0.022, BRONZE, far)
        band(m, np.c_[q, bow_at(q) - 0.030], 0.026, -0.026, 0.022, BRONZE, far)
        for x0, x1 in ((-0.36, -0.40), (0.0, -0.02), (0.36, 0.36)):
            band(m, [(x1, float(bow_at(x1)) + 0.02), (x0, TOP - 0.15)], 0.036, -0.030, 0.014, BRONZE, far)
        if not far:
            for x in (-0.54, -0.18, 0.18, 0.54):  # the founder's round holes, dark behind
                t = np.arange(18) / 18 * 2 * np.pi
                m.add(np.c_[x + 0.026 * np.cos(t), np.full(18, -0.0048), TOP - 0.062 + 0.026 * np.sin(t)], [range(18)], "metal", (0.05, 0.05, 0.055, 0))
                m.tube([(x + 0.0275 * math.cos(q_), -0.0055, TOP - 0.062 + 0.0275 * math.sin(q_)) for q_ in np.linspace(0, 2 * np.pi, 19)], 0.003, "metal", 5, BRONZE, caps=False)
            # Strings, each from its pin to its hook; five are gone
            steel, copper = (0.95, 0.95, 0.98, 0), plain("#b06a3a", "metal")
            gone = (31, 38, 39, 43)
            u = np.linspace(-0.30, 0.665, 46)
            for i, x in enumerate(u):
                if min(abs(x - 0.0), abs(x - 0.36), abs(x + 0.36)) < 0.022:
                    continue
                zt, zb = TOP - (0.108 if i % 2 else 0.134), float(bow_at(x)) + 0.012
                m.tube([(x, -0.006, zt), (x, -0.024, zt)], 0.0036, "metal", 4, (0.62, 0.62, 0.66, 0))
                if i in gone:
                    continue
                m.tube([(x + 0.0036, -0.017, zt), (x - 0.001, -0.012, zb)], 0.0009, "chrome", 3, steel, caps=False)
            for i in range(13):  # the bass, wound with copper, crosses over the others
                x0, x1 = -0.665 + 0.036 * i, -0.30 + 0.034 * i
                zt, zb = TOP - (0.105 if i % 2 else 0.138), float(bow_at(x1)) + 0.02
                m.tube([(x0, -0.006, zt), (x0, -0.034, zt)], 0.0036, "metal", 4, (0.62, 0.62, 0.66, 0))
                m.tube([(x0 + 0.004, -0.030, zt), (x1, -0.036, zb)], 0.0019 - 0.00006 * i, "metal", 4, copper, caps=False)
                m.tube([(x1, -0.006, zb), (x1, -0.039, zb)], 0.0024, "metal", 5, RUST)
            # Red felt, over one string and under the next, as he does it indoors
            x = np.linspace(0.055, 0.345, 53)
            y = -0.014 + 0.0045 * np.cos((x - 0.0) / (u[1] - u[0]) * np.pi)
            red = plain("#a02420", "wool")
            for s, y_ in ((1, y - 0.0012), (-1, y + 0.0012)):
                v = np.vstack([np.c_[x, y_, 0.845 + 0.018 * (x - 0.2) - 0.019 * np.ones(53)], np.c_[x, y_, 0.845 + 0.018 * (x - 0.2) + 0.019 * np.ones(53)]])
                m.add(v, [(i, i + 1, 54 + i, 53 + i)[::s] for i in range(52)], "wool", red, smooth=True)
            # Snow where it finds a ledge
            ridge(m, [(x_, 0.0, TOP + 0.004) for x_ in np.linspace(-SIDE - 0.03, SIDE + 0.03, 30)], 0.046, 0.042, far, 4)
            ridge(m, [(x_, -0.006, float(bow_at(x_)) + 0.043) for x_ in np.linspace(-SIDE + 0.05, 0.30, 24)], 0.022, 0.016, far, 6)
        m.pop()
        # The rose: canes older than the frame's stay here, thorns, hips; tied in with blue twine
        cane, hip = plain("#6a5a40", "paint"), plain("#a82a1c")
        roads = ([(-1.02, 0.14, -0.1), (-0.93, 0.02, 0.5), (-0.80, -0.055, 0.95), (-0.60, 0.05, 1.30), (-0.36, -0.06, 1.62), (-0.05, -0.05, 1.83), (0.26, 0.03, 1.86), (0.52, 0.02, 1.74)],
                 [(-1.05, 0.10, -0.1), (-0.98, -0.02, 0.62), (-0.90, -0.05, 1.22), (-0.74, 0.04, 1.72), (-0.52, 0.03, 1.94), (-0.27, -0.02, 1.98), (-0.08, -0.07, 1.90)],
                 [(-0.98, 0.16, -0.1), (-0.80, 0.09, 0.36), (-0.52, 0.055, 0.60), (-0.22, -0.055, 0.72), (0.10, 0.05, 0.88), (0.34, 0.05, 1.10)],
                 [(-0.90, -0.055, 1.22), (-1.06, -0.09, 1.46), (-1.16, -0.05, 1.62), (-1.19, 0.02, 1.52)], [(0.26, 0.03, 1.86), (0.44, -0.05, 1.98), (0.64, -0.03, 1.97)], [(-0.22, -0.055, 0.72), (-0.08, -0.10, 0.62), (0.06, -0.10, 0.63)])
        for i, road in enumerate(roads if not far else roads[:3]):
            p = clay.smooth(road, 5 if far else 4 * len(road))
            if not far:
                p[1:-1] += rng.normal(0, 0.0022, p[1:-1].shape)
            r = np.linspace(0.0095 if i < 3 else 0.005, 0.0032, len(p))
            m.tube(p, r, "paint", 4 if far else 7, cane, caps=not far)
            if far:
                continue
            for k in range(2, len(p) - 1, 2):  # thorns
                d = rng.normal(0, 1, 3)
                d /= np.linalg.norm(d)
                m.tube([p[k], p[k] + d * (r[k] + 0.009)], [0.0028, 0.0003], "paint", 3, cane, caps=False)
            for k in range(len(p) // 2, len(p), 4):
                e = p[k] + (rng.normal(0, 0.02), rng.normal(0, 0.012) - 0.012, 0.03)
                m.tube([p[k], (p[k] + e) / 2 + (0, -0.004, 0), e], 0.0016, "paint", 3, cane, caps=False)
                m.push(tuple(e))
                m.lathe([(0.0004, -0.002), (0.0062, 0.002), (0.0080, 0.009), (0.0056, 0.016), (0.0024, 0.018), (0.0036, 0.021)], "plastic", 8, tint=hip)
                m.pop()
        if not far:
            for x, z in ((-0.915, 0.62), (-0.80, 0.98), (-0.70, 1.76)):
                m.tube([(x + 0.05 * math.cos(q_), 0.0 + 0.052 * math.sin(q_), z + 0.0015 * q_) for q_ in np.linspace(0, 4 * np.pi, 25)], 0.0016, "cloth_plain", 4, plain("#3a5a9a", "cloth_plain"), caps=False)
        # The string of lights, clipped on; its lead goes down the left post and home along his own way, a straight one
        m.tube(way[:: 10 if far else 3], 0.0042 if far else 0.0032, "rubber", 3 if far else 4, plain("#16301c", "rubber"), caps=False)
        end = way[-1]
        m.tube(clay.smooth([tuple(end), (-0.835, -0.035, 0.36), (-0.835, -0.045, 0.16), (-0.84, -0.12, float(low(-0.84, -0.12)) + 0.01)], 9), 0.0038, "rubber", 3 if far else 5, plain("#2a4a34", "rubber"), caps=False)
        lead(m, [(-0.84, -0.12), (-0.55, -1.0), (1.05, -2.6), (1.5, -5.0), (1.55, -7.3), (1.70, -8.02)], low, far, "#2a4a34", 0.0038, 0.015, 3)
        wall = 7.3 + HARP[1]
        base = float(low(1.70, -8.0))
        m.tube([(1.70, -8.03, base + 0.008), (1.70, wall - 0.035, base + 0.03), (1.70, wall - 0.032, base + 0.20), (1.70, wall - 0.035, base + 0.36)], 0.0038, "rubber", 3 if far else 5, plain("#2a4a34", "rubber"), caps=False)
        if not far:
            m.bevel_box((1.70 - 0.036, wall - 0.03, base + 0.33), (1.70 + 0.036, wall + 0.05, base + 0.45), 0.004, "metal", plain("#a8acac", "metal"))
            m.bevel_box((1.70 - 0.014, wall - 0.055, base + 0.355), (1.70 + 0.014, wall - 0.028, base + 0.395), 0.004, "rubber", plain("#2a4a34", "rubber"))
    both(a, draw, 0)
    strung(a, way, np.arange(0.07, run - 0.05, 0.155), "c7", np.random.default_rng(8), 0, 0, (13,), up=0.0, mix=("blue",))
    a.solid_box(-SIDE - 0.18, -0.06, SIDE + 0.18, 0.08, 1.9)
    a.sound("back_harp", (0, 0, 1.1))
    return a


def wrapped(name: str, tall: float, fat: float, seed: int, lean: float) -> Asset:
    """A rose bush tied up for the winter: burlap up to two thirds of it, string round it in two places, a knot in front; out of the top stand its bare canes, cut back in autumn. Its label stands before it."""
    a = Asset(name)
    ph = np.random.default_rng(seed).uniform(0, 6.28, 9)
    sack = np.array(plain("#d2b98c", "cloth_plain"))  # paler than sacking is: by snow light alone the true colour is a hole
    prof = clay.smooth([(1.04, -0.02), (0.92, 0.05), (0.84, 0.13), (0.68, 0.225), (0.84, 0.32), (0.97, 0.43), (0.90, 0.54), (0.58, 0.635), (0.44, 0.665), (0.60, 0.71), (0.72, 0.755), (0.80, 0.785)], 13)
    ties = (0.225, 0.665)

    def skin(t: Array, z: Array, r: Array) -> Array:
        pull = sum(np.exp(-(((z - q) / 0.06) ** 2)) for q in ties)
        fold = 0.055 * np.sin(6 * t + ph[0] + 2.2 * z) + 0.040 * np.sin(11 * t + ph[1] - 3 * z) + (0.05 * pull + 0.012) * np.sin(17 * t + ph[2])
        out = r * fat * (1 + fold * (0.7 + 0.6 * pull) + 0.07 * np.cos(t - ph[3]) * np.sin(np.pi * np.clip(z, 0, 1)) + 0.05 * np.cos(2 * t + ph[4]))
        x = out * np.cos(t) + lean * z**1.6
        y = out * 0.92 * np.sin(t) + 0.02 * np.sin(3 * z + ph[5])
        return np.stack([x, y, tall * (z + 0.012 * np.sin(5 * t + ph[6]) * (z > 0.74) + 0.03 * np.sin(2 * t + ph[7]) * (z > 0.74))], -1)

    def draw(m: Fine, far: bool) -> None:
        n, rows = (9, prof[::2]) if far else (22, prof)
        t = np.arange(n + 1) / n * 2 * np.pi
        T, R = np.meshgrid(t, rows[:, 0])
        _, Z = np.meshgrid(t, rows[:, 1])
        v = skin(T.ravel(), Z.ravel(), R.ravel())
        c = np.c_[np.clip(sack[None, :3] * (0.86 + 0.16 * np.sin(11 * T + ph[1] - 3 * Z) + 0.10 * np.sin(4 * Z * 6 + ph[8])).reshape(-1, 1), 0, 1), np.zeros(T.size)]
        k = n + 1
        f = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(len(rows) - 1) for j in range(n)]
        uv = np.stack([T.ravel() * fat, Z.ravel() * tall], -1)
        m.add(v, f, "cloth_plain", c, uv, smooth=True)
        if not far:
            m.add(v[(len(rows) - 3) * k :], [q[::-1] for q in f[: 2 * n]], "cloth_plain", c[(len(rows) - 3) * k :] * (0.7, 0.7, 0.7, 1), smooth=True)
            top = v[-k:-1].mean(0)
            q = len(rows) - 3
            m.add(np.vstack([v[q * k : q * k + n], [top - (0, 0, 0.05 * tall)]]), [(j, (j + 1) % n, n) for j in range(n)], "cloth_plain", (0.12, 0.09, 0.05, 0))
            rope = plain("#c8b48a", "cloth_plain")
            for q, turns in zip(ties, (1, 2)):
                w = np.linspace(0, turns * 2 * np.pi, turns * 10 + 1)
                r = np.interp(q, prof[:, 1], prof[:, 0])
                p = skin(w, np.full(len(w), q), np.full(len(w), r)) + np.c_[0.006 * np.cos(w), 0.006 * np.sin(w), 0.0085 * w / 6.28 - 0.0065]
                m.tube(p, 0.0036, "cloth_plain", 3, rope, caps=False)
            knot = skin(np.array([-1.5]), np.array([ties[1]]), np.array([np.interp(ties[1], prof[:, 1], prof[:, 0])]))[0] + (0, -0.010, 0.006)
            for s in (-1, 1):  # both loops of one size
                m.tube(clay.smooth([tuple(knot), tuple(knot + (s * 0.028, -0.010, 0.012)), tuple(knot + (s * 0.050, -0.006, -0.006)), tuple(knot + (s * 0.026, -0.008, -0.012)), tuple(knot)], 9), 0.0030, "cloth_plain", 3, rope, caps=False)
                m.tube(clay.smooth([tuple(knot), tuple(knot + (s * 0.018, -0.010, -0.032)), tuple(knot + (s * 0.024, -0.002, -0.075))], 4), 0.0030, "cloth_plain", 3, rope, caps=False)
        # The canes, two years old and older, brown, each cut slanting over a bud; and what grew from them last summer
        own = np.random.default_rng(seed + 40)
        bark = np.array(plain("#8a6248", "wood_raw"))
        for i in range(3 if far else 6):
            q = i * 2.4 + ph[0] + float(own.uniform(-0.3, 0.3))
            out, up = fat * float(own.uniform(0.55, 1.25)), float(own.uniform(0.98, 1.22)) * (1.0 if i else 1.06)
            foot = np.array([lean * 0.6 + 0.22 * fat * math.cos(q), 0.22 * fat * math.sin(q), 0.64 * tall])
            tip = np.array([lean + out * math.cos(q), out * math.sin(q), up * tall])
            bow = np.array([math.cos(q + 1.4), math.sin(q + 1.4), 0]) * float(own.uniform(-0.04, 0.04))
            path = np.array([foot + (tip - foot) * s * np.array((s**0.6, s**0.6, 1.0)) + bow * math.sin(s * 5.2) for s in ((0, 0.5, 1) if far else (0, 0.28, 0.52, 0.76, 1))])
            m.tube(path, np.linspace(0.0062, 0.0036, len(path)) * (1.5 if far else 1), "wood_raw", 3 if far else 4, tuple(bark * (1, 1, 1, 0) * float(own.uniform(0.75, 1.1))), caps=not far)
            if not far:
                a_, w = path[2 + i % 2], q + (1.1, -1.2)[i % 2]
                e = a_ + np.array([0.42 * fat * math.cos(w), 0.42 * fat * math.sin(w), 0.15 * tall])
                m.tube([tuple(a_), tuple((a_ + e) / 2 + (0, 0, -0.012)), tuple(e)], [0.0036, 0.0031, 0.0024], "wood_raw", 3, tuple(bark * (1.05, 0.95, 0.85, 0)))
        # Snow on its shoulders and in the open top
        if far:
            heap(m, (lean * 0.7, 0, tall * 0.74), fat * 0.62, 0.05, far, seed)
        else:
            # On its shoulders, up to where it is tied, more on the lee side; a little in the tuft
            w = np.linspace(0, 2 * np.pi, 14)
            rows_ = []
            for q, lift in ((0.0, -0.010), (0.10, 0.013), (0.35, 0.022), (0.70, 0.026), (1.0, 0.010)):
                low_ = 0.525 + 0.035 * np.sin(w + ph[3]) + 0.018 * np.sin(3 * w + ph[2])
                z = low_ + (0.640 - low_) * q
                r = np.interp(z, prof[:, 1], prof[:, 0])
                p = skin(w, z, r)
                out = p[:, :2] - (lean * z**1.6)[:, None] * np.array((1.0, 0.0))
                out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
                p[:, :2] += out * (lift + 0.004) * (0.9 if q < 0.9 else 0.4)
                p[:, 2] += max(lift, 0) * 0.9 + (0.0 if q else -0.006)
                rows_.append(p)
            v = np.vstack(rows_)
            m.add(v, [(i * 14 + j, i * 14 + j + 1, (i + 1) * 14 + j + 1, (i + 1) * 14 + j) for i in range(4) for j in range(13)], "snow", uv=v[:, :2], smooth=True)
            heap(m, (lean * 0.68, 0, tall * 0.735), fat * 0.60, 0.030, far, seed, 1.0, 11)
            rim(m, (0, 0), fat * 0.98, 0.055, 0.15, far, seed, 13)
            label(m, 0.10, -fat - 0.16, seed)
    both(a, draw, 0)
    a.solid_circle((0, 0), fat * 0.85, tall)
    return a


def label(m: Fine, x: float, y: float, seed: int) -> None:
    """Zinc on two legs of wire, the name scratched into it in his square hand and gone grey."""
    m.push((x, y, 0), yaw=(-4, 5, -2, 3)[seed % 4])
    zinc = plain("#b4b8b8", "metal")
    m.tube([(-0.026, 0.004, -0.06), (-0.026, 0.004, 0.115), (-0.022, 0.004, 0.121), (0.022, 0.004, 0.121), (0.026, 0.004, 0.115), (0.026, 0.004, -0.06)][::1], 0.0016, "metal", 3, zinc, caps=False)
    m.push((0, 0, 0.118), pitch=-24)
    m.box((-0.040, -0.0012, -0.022), (0.040, 0.0, 0.022), "metal", zinc, skip="lrb")
    rng, u = np.random.default_rng(seed + 50), -0.032
    while u < 0.028:
        w = float(rng.uniform(0.004, 0.011))
        m.box((u, -0.0016, 0.001), (min(u + w, 0.033), -0.0012, 0.0065), "metal", (0.12, 0.12, 0.13, 0), skip="klrbt")
        u += w + 0.003
    m.box((-0.032, -0.0016, -0.0105), (0.012, -0.0012, -0.0085), "metal", (0.14, 0.14, 0.15, 0), skip="klrbt")
    m.pop()
    m.pop()


def back_blue_rose_a() -> Asset:
    """The tall one."""
    return wrapped("back_blue_rose_a", 1.16, 0.180, 1, 0.05)


def back_blue_rose_b() -> Asset:
    """A broad one."""
    return wrapped("back_blue_rose_b", 0.92, 0.195, 2, -0.04)


def back_blue_rose_c() -> Asset:
    """The smallest."""
    return wrapped("back_blue_rose_c", 0.78, 0.155, 3, 0.02)


LONG, SEAT = 0.68, 0.43
"""Half the bench, and how high one sits."""


def coat(x: Array, y: Array) -> Array:
    """1 where her coat has lain on the seat: skirts that widen toward the front and hang over it, a sleeve at each side."""
    side = lambda d, w: np.clip(0.5 - d / w, 0, 1)
    c = -0.325
    body = side(np.abs(x - c) - (0.108 + 0.052 * np.clip((y + 0.2) / 0.42, 0, 1) ** 1.4 + 0.004 * np.sin(23 * y)), 0.014)
    arms = np.zeros_like(x)
    for s in (-1, 1):
        mid = c + s * (0.198 + 0.018 * np.sin(np.clip((y + 0.2) / 0.36, 0, 1) * np.pi))
        arms = np.maximum(arms, side(np.maximum(np.abs(x - mid) - 0.027, y - 0.10), 0.014))
    return np.maximum(body, arms)


def storm_lantern(m: Fine, x: float, y: float, z: float, far: bool) -> None:
    """Tin, painted blue once: a tank, two tubes up its sides, a glass in a cage of wire, a chimney with a cap, a bail that lies over to the back. Of the glass one sees the rims and one line of light."""
    tin, bare = plain("#5b7391", "metal"), plain("#8d9294", "metal")
    m.push((x, y, z), yaw=18)
    n = 8 if far else 28
    m.lathe([(0.0005, 0.0), (0.070, 0.0), (0.076, 0.004), (0.077, 0.012), (0.077, 0.034), (0.074, 0.043), (0.060, 0.050), (0.036, 0.055), (0.034, 0.066), (0.040, 0.070), (0.041, 0.078), (0.0005, 0.079)], "metal", n, tint=tin)
    m.lathe([(0.040, 0.205), (0.043, 0.209), (0.043, 0.219), (0.030, 0.226), (0.029, 0.244), (0.046, 0.250), (0.047, 0.255), (0.026, 0.274), (0.0005, 0.277)], "metal", n, tint=tin)
    m.lathe([(0.0005, 0.2045), (0.040, 0.205)][::-1], "metal", n, tint=(0.06, 0.05, 0.05, 0))
    for s in (-1, 1):
        m.tube(clay.smooth([(s * 0.066, 0, 0.040), (s * 0.083, 0, 0.066), (s * 0.086, 0, 0.13), (s * 0.084, 0, 0.215), (s * 0.066, 0, 0.247), (s * 0.028, 0, 0.250)], 5 if far else 18), 0.0068, "metal", 4 if far else 10, tin, caps=False)
    if not far:
        for h, r in ((0.082, 0.0335), (0.198, 0.0335)):  # the glass, by its rims
            m.lathe([(r - 0.0012, h - 0.001), (r + 0.0006, h), (r - 0.0012, h + 0.0012)], "chrome", 28, tint=(0.75, 0.7, 0.6, 0))
        q = np.linspace(0, 2 * np.pi, 33)
        for h, r in ((0.115, 0.0515), (0.160, 0.0510)):
            m.tube(np.c_[r * np.cos(q), r * np.sin(q), np.full(33, h)], 0.0013, "metal", 5, bare, caps=False)
        for k in range(4):
            c, e = math.cos(0.78 + k * 1.571), math.sin(0.78 + k * 1.571)
            m.tube(clay.smooth([(0.037 * c, 0.037 * e, 0.078), (0.050 * c, 0.050 * e, 0.108), (0.052 * c, 0.052 * e, 0.14), (0.049 * c, 0.049 * e, 0.175), (0.040 * c, 0.040 * e, 0.207)], 14), 0.0012, "metal", 5, bare, caps=False)
        m.lathe([(0.0125, 0.078), (0.0125, 0.086), (0.0085, 0.091), (0.0005, 0.092)], "chrome", 16, tint=plain("#a08648", "chrome"))
        m.tube(clay.smooth([(-0.084, 0, 0.214), (-0.082, 0.055, 0.262), (-0.045, 0.098, 0.300), (0.0, 0.112, 0.312), (0.045, 0.098, 0.300), (0.082, 0.055, 0.262), (0.084, 0, 0.214)], 30), 0.0017, "metal", 6, bare, caps=False)
        with_wood = [(-0.026, 0.107, 0.308), (0.0, 0.112, 0.312), (0.026, 0.107, 0.308)]
        m.tube(with_wood, 0.0062, "wood_raw", 10, plain("#7a5636", "wood_raw"))
    m.pop()


def honey_jar(m: Fine, x: float, y: float, z: float, far: bool) -> None:
    """One of his jars, a hand high, a finger of honey-coloured wax in it and a flame; its glass by foot, shoulder and rim. A string round the neck, for carrying."""
    m.push((x, y, z))
    n = 8 if far else 28
    hot = [(1.0, 0.44, 0.08, 0.05), (1.0, 0.46, 0.09, 0.09), (1.0, 0.50, 0.12, 0.17), (1.0, 0.52, 0.13, 0.20)]
    rows = [(0.034, 0.002), (0.0375, 0.008), (0.0378, 0.030), (0.0372, 0.036)]
    t = np.arange(n + 1) / n * 2 * np.pi
    v = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, h)] for r, h in rows])
    j = n + 1
    m.add(v, [(i * j + k, i * j + k + 1, (i + 1) * j + k + 1, (i + 1) * j + k) for i in range(3) for k in range(n)], "lit", np.repeat(np.array(hot), j, 0), smooth=True)
    m.add(np.c_[0.0372 * np.cos(t[:-1]), 0.0372 * np.sin(t[:-1]), np.full(n, 0.036)], [range(n)], "lit", (1.0, 0.56, 0.16, 0.30))
    if not far:
        for prof in ([(0.0385, 0.0), (0.0400, 0.002), (0.0385, 0.0045)], [(0.0398, 0.074), (0.0385, 0.079), (0.0345, 0.084)], [(0.0335, 0.094), (0.0352, 0.0955), (0.0352, 0.0985), (0.0330, 0.0995)]):
            m.lathe(prof, "chrome", 28, tint=(0.78, 0.62, 0.36, 0))
        q = np.linspace(0, 2 * np.pi, 29)
        m.tube(np.c_[0.0362 * np.cos(q), 0.0362 * np.sin(q), np.full(29, 0.089)], 0.0014, "cloth_plain", 5, plain("#c8b48a", "cloth_plain"), caps=False)
    m.pop()


def back_blue_bench() -> Asset:
    """Teak, his make, square to the harp, its back to the house. Snow lies on it as deep as a hand; at the right a place has been brushed clear to the wood for one, at the left it is pressed flat by a coat that sat there with its arms at its sides."""
    a = Asset("back_blue_bench")
    teak = (1.0, 0.90, 0.74, 0.1)
    snow = 0.098

    def deep(x: Array, y: Array) -> Array:
        lump = 1 + 0.09 * np.sin(5.3 * x + 1) * np.sin(9 * y + 2) + 0.05 * np.sin(17 * x)
        e = np.minimum(np.minimum(LONG - 0.075 - np.abs(x), y + 0.215), 0.232 - y)
        t = snow * lump * np.sqrt(np.clip(1 - (1 - np.clip(e / 0.075, 0, 1)) ** 2, 0, 1))
        c = coat(x, y)
        cloth = 0.012 + 0.004 * np.sin(31 * (x + 0.325) * (1 - 0.8 * y) + 1) + 0.003 * np.sin(12 * y + 9 * x)
        t = t * (1 - c) + np.minimum(t, cloth * np.clip(e / 0.012, 0, 1)) * c
        # His place, swept with one arm from right to left and back
        his = np.clip(0.5 - np.maximum(np.abs(x - 0.335 - 0.02 * np.sin(19 * y)) - 0.235, 0) / 0.03, 0, 0.5) * 2
        warm = np.clip((np.hypot(x - 0.03, y - 0.03) - 0.088) / 0.03, 0, 1)  # it has thawed round the lantern's foot
        return t * (1 - his) * warm

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, 0))
        for s in (-1, 1):
            x = s * (LONG - 0.04)
            beam(m, (x, 0.225, -0.12), (x, 0.225, 0.64), 0.055, 0.055, far, teak, (0, 1, 0))
            beam(m, (x, -0.235, -0.12), (x, -0.235, SEAT), 0.055, 0.055, far, teak, (0, 1, 0))
            beam(m, (x, -0.235, SEAT - 0.02), (x, -0.315, 0.93), 0.055, 0.050, far, teak, (0, 1, 0))
            beam(m, (x, -0.30, 0.655), (x, 0.275, 0.655), 0.065, 0.028, far, teak)
            beam(m, (x, -0.21, SEAT - 0.065), (x, 0.20, SEAT - 0.065), 0.032, 0.07, far, teak)
        for y in (0.205, 0.105, 0.005, -0.095, -0.19):
            beam(m, (-LONG + 0.015, y, SEAT - 0.012), (LONG - 0.015, y, SEAT - 0.012), 0.082, 0.024, far, teak)
        for z in (0.56, 0.67, 0.78, 0.89):
            y = -0.235 - 0.08 * (z - SEAT) / 0.5 + 0.034
            beam(m, (-LONG + 0.06, y, z), (LONG - 0.06, y, z), 0.022, 0.078, far, teak)
        m.pop()
        storm_lantern(m, 0.03, 0.03, SEAT + 0.0005, far)
        if far:
            m.snow([(-LONG + 0.08, -0.2, SEAT), (0.06, -0.2, SEAT), (0.06, 0.2, SEAT), (-LONG + 0.08, 0.2, SEAT)], 0.05, 0.01, 0.4, 0.01, 1)
            return
        # On the seat: fine where the coat's edge runs, nothing where he sat
        x, y = np.linspace(-LONG + 0.075, 0.70 * LONG + 0.13, 66), np.linspace(-0.215, 0.232, 25)
        X, Y = np.meshgrid(x, y)
        d = deep(X, Y)
        v = np.stack([X, Y, SEAT + d - 0.004], -1).reshape(-1, 3)
        k = len(x)
        f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(y) - 1) for i in range(k - 1) if d[j : j + 2, i : i + 2].max() > 1e-5]
        m.add(v, f, "snow", uv=v[:, :2], smooth=True)
        x = np.linspace(0.572, LONG - 0.075, 5)  # what he left at the arm
        # On the back's upper edge: gone where the coat's shoulders hung over it, and where he leant
        for x0, x1 in ((-LONG + 0.07, -0.565), (-0.10, 0.10), (0.56, LONG - 0.07)):
            ridge(m, [(q, -0.276, 0.928) for q in np.linspace(x0, x1, 7)], 0.030, 0.055, far, int(100 * x1) % 9)
        for s in (-1, 1):
            q0, q1 = (-0.26, 0.26) if s < 0 else (-0.26, -0.02)  # his arm lay on the right one
            ridge(m, [(s * (LONG - 0.04), q, 0.669) for q in np.linspace(q0, q1, 12 if s < 0 else 7)], 0.062, 0.060, far, 5 + s)
            for y_ in (-0.235, 0.225):
                rim(m, (s * (LONG - 0.04), y_), 0.045, 0.045, 0.09, far, 7, 12)
        # Two soles stood before his place; before hers the snow is as it fell
    both(a, draw, 0)
    a.solid_box(-LONG, -0.33, LONG, 0.27, 0.9)
    a.lamp("candle", (0.03, 0.03, SEAT + 0.128), 0.17, (1, 0.47, 0.14), 0.05)
    return a


def petal(m: Fine, r: float, wide: float, up: float, turn: float, curl: float, tint: Tint) -> None:
    """One petal of a bloom at the origin, z its axis: it rises out of the cup, bellies, and its lip rolls out and down."""
    m.push(yaw=turn)

    def fn(u: Array, v: Array) -> Array:
        e = (u - 0.5) * 2
        half = wide * np.sin(np.pi * (0.13 + 0.66 * v)) * (1 - 0.10 * v * np.abs(e))
        out = 0.004 + (r - 0.004) * np.sin(np.pi / 2 * np.clip(v / 0.8, 0, 1)) ** 0.8 + curl * np.clip(v - 0.62, 0, 1) * 2.0
        # Bent round the middle as a hand is round a cup
        a = e * half / np.maximum(out, 0.6 * wide)
        z = up * (v - 0.30 * np.clip(v - 0.62, 0, 1) * curl / 0.006 * (0.7 + 0.5 * np.abs(e))) - 0.10 * up * e**2 * v
        return np.stack([out * np.sin(a), -out * np.cos(a), z], -1)
    m.grid(fn, 4, 4, "trim", tint)
    m.grid(lambda u, v: fn(1 - u, v) * (0.965, 0.965, 1.0), 4, 4, "trim", tuple(q * 0.90 for q in tint[:3]) + (0.0,))
    m.pop()


def back_blue_last() -> Asset:
    """The tenth, not wrapped: one white rose is on it, open, frozen through, a cap of snow in it. On an upturned box, square to the bench, the burlap folded in four, four strings of one length side by side, her shears."""
    a = Asset("back_blue_last")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(23)
        green, old = plain("#6e6a44", "paint"), plain("#6a5a40", "paint")
        n = 5 if far else 9
        for i in range(n):
            t = i / n * 2 * np.pi + 0.3
            h, out = float(rng.uniform(0.50, 0.74)), float(rng.uniform(0.10, 0.24))
            if i == 2:
                h, out = 0.90, 0.07
            p = clay.smooth([(0.02 * math.cos(t), 0.02 * math.sin(t), -0.06), (0.6 * out * math.cos(t), 0.6 * out * math.sin(t), 0.45 * h), (out * math.cos(t + 0.3), out * math.sin(t + 0.3), h)], 4 if far else 11)
            m.tube(p, np.linspace(0.0085, 0.0042, len(p)), "paint", 4 if far else 6, green if i % 2 else old)
            if far:
                continue
            for k in range(2, 10, 2):
                d = rng.normal(0, 1, 3)
                d /= np.linalg.norm(d)
                m.tube([p[k], p[k] + d * 0.014], [0.0028, 0.0003], "paint", 3, old, caps=False)
            if i != 2:
                q = p[7]
                d = np.array((math.cos(t + 1.4), math.sin(t + 1.4), 1.1)) * float(rng.uniform(0.07, 0.13))
                m.tube(clay.smooth([tuple(q), tuple(q + d * 0.55 + (0, 0, -0.008)), tuple(q + d)], 6), np.linspace(0.0045, 0.0028, 6), "paint", 5, green)
                ridge(m, [tuple(p[8] + (p[10] - p[8]) * w + (0, 0, 0.003)) for w in np.linspace(0, 1, 4)], 0.010, 0.009, far, i)
        if not far:
            t = 2 / n * 2 * np.pi + 0.3
            top = np.array((0.07 * math.cos(t + 0.3), 0.07 * math.sin(t + 0.3), 0.90))
            m.push(tuple(top), yaw=-20, pitch=26, roll=-8, scale=1.3)
            white = (0.70, 0.69, 0.66, 0.0)
            m.lathe([(0.003, -0.016), (0.0075, -0.009), (0.0085, 0.0), (0.006, 0.004)], "paint", 10, tint=green)
            for r, wide, up, many, off, curl in ((0.036, 0.027, 0.030, 5, 0, 0.0085), (0.028, 0.025, 0.038, 5, 36, 0.0060), (0.019, 0.021, 0.043, 4, 12, 0.0032), (0.0115, 0.0150, 0.046, 3, 50, 0.0012), (0.0055, 0.0085, 0.046, 2, 20, 0.0)):
                for k in range(many):
                    petal(m, r * (1 + 0.05 * math.sin(3 * k + off)), wide, up, k * 360 / many + off, curl, tuple(q * (0.90 + 0.10 * math.sin(k * 2 + off)) for q in white[:3]) + (0.0,))
            for k in range(5):  # sepals
                m.push(yaw=72 * k + 20)
                m.poly([(-0.004, -0.006, 0.0), (0.004, -0.006, 0.0), (0.0, -0.034, -0.006)][::-1], "paint", green)
                m.poly([(-0.004, -0.006, 0.0), (0.004, -0.006, 0.0), (0.0, -0.034, -0.006)], "paint", green)
                m.pop()
            for k in (0, 1, 3):  # what fell since lies in the lap of the outer ones
                heap(m, (0.034 * math.sin(math.radians(72 * k)), -0.034 * math.cos(math.radians(72 * k)), 0.0225), 0.0105, 0.007, far, k, 1.0, 9)
            m.pop()
            for k, (h, s) in enumerate(((0.30, 1), (0.52, -1), (0.70, 1))):  # leaves it has kept, folded by the frost
                m.push((0.05 * math.cos(t) * h, 0.05 * math.sin(t) * h, h), yaw=140 * k, pitch=-24)
                m.tube([(0, 0, 0), (0, -0.05, 0.004)], 0.0014, "paint", 4, green, caps=False)
                for y, w in ((-0.035, 58), (-0.035, -58), (-0.062, 0)):
                    m.push((0, y, 0.003), yaw=w)
                    q = [(0, 0, 0), (0.011, -0.013, 0.006), (0.009, -0.030, 0.006), (0, -0.040, -0.002), (-0.009, -0.030, 0.006), (-0.011, -0.013, 0.006)]
                    for tri in ((0, 3, 2, 1), (0, 5, 4, 3)):
                        for side in (tri, tri[::-1]):
                            m.add(np.array(q), [side], "paint", plain("#4a5a3a", "paint"))
                    m.pop()
                m.pop()
            rim(m, (0, 0), 0.16, 0.05, 0.16, far, 9, 20)
            label(m, 0.10, -0.36, 3)
        # The box
        m.push((0.70, -0.10, -0.02), yaw=0)
        slat = (0.78, 0.66, 0.50, 0.2)
        w, d, h = 0.21, 0.145, 0.235
        if far:
            m.box((-w, -d, 0), (w, d, h), "planks", slat, skip="b")
            m.box((-0.15, -0.11, h), (0.09, 0.11, h + 0.05), "cloth_plain", plain("#a88a5c", "cloth_plain"), skip="b")
            m.pop()
            return
        for s in (-1, 1):
            for k in range(3):
                beam(m, (-w, s * d, 0.04 + 0.078 * k), (w, s * d, 0.04 + 0.078 * k), 0.010, 0.070, far, slat)
            beam(m, (s * (w - 0.006), -d + 0.005, 0.118), (s * (w - 0.006), d - 0.005, 0.118), 0.014, 0.225, far, slat)
        for k in range(4):
            beam(m, (-w, -d + 0.036 + 0.0725 * k, h), (w, -d + 0.036 + 0.0725 * k, h), 0.068, 0.010, far, slat)
        z = h + 0.0055
        # Burlap in four, its folds toward him, each layer drawn by hand
        sack = plain("#d2b98c", "cloth_plain")
        for k in range(4):
            e = 0.002 * math.sin(k * 2.1)
            loft(m, [((-0.045 + x, 0, z + 0.0065 + 0.0125 * k + 0.002 * math.sin(9 * x + k)), (0, 0.118 + e, 0), (0, 0, 0.0070), 5) for x in np.linspace(-0.13 + e, 0.13 - e, 5)], "cloth_plain", tuple(c * (0.92 + 0.05 * k) for c in sack[:3]) + (0.0,), 12)
        z1 = z + 0.0125 * 4 + 0.004
        for k in range(4):
            y = -0.045 + 0.03 * k
            m.tube([(-0.045 + x, y + 0.0015 * math.sin(20 * x + k), z1 + 0.002 * math.sin(9 * x + 3)) for x in np.linspace(-0.112, 0.112, 6)], 0.0030, "cloth_plain", 5, plain("#c8b48a", "cloth_plain"))
        m.push((0.158, -0.01, z + 0.006), yaw=4)  # shears, shut
        steel, grip = plain("#a8acb0", "metal"), plain("#9a2c24")
        for s in (-1, 1):
            m.tube(clay.smooth([(s * 0.004, 0.0, 0), (s * 0.016, -0.03, 0.001), (s * 0.019, -0.075, 0.001), (s * 0.010, -0.115, 0.0)], 9), [0.0055, 0.006, 0.0066, 0.007, 0.007, 0.0068, 0.0064, 0.006, 0.0045], "plastic", 9, grip)
            loft(m, [((s * 0.002, y, 0.0005 * s), (w_, 0, 0), (0, 0, 0.0026), 3) for y, w_ in ((-0.004, 0.008), (0.012, 0.011), (0.03, 0.0095), (0.05, 0.005), (0.062, 0.0008))], "metal", steel, 10)
        m.lathe([(0.0065, 0.0), (0.0065, 0.005), (0.004, 0.0065), (0.0004, 0.0065)], "metal", 12, tint=steel)
        m.pop()
        m.pop()
    both(a, draw, 0)
    a.solid_circle((0, 0), 0.2, 0.9)
    a.solid_box(0.48, -0.26, 0.92, 0.06, 0.3)
    return a


def back_blue_hive() -> Asset:
    """For bees he has not got yet: two boxes, a lid with tin over it, on a stand, painted the blue she mixed, turned to where the lindens would be."""
    a = Asset("back_blue_hive")

    def draw(m: Fine, far: bool) -> None:
        blue = plain("#7c96b4", "paint")
        for x in (-0.19, 0.19):
            for y in (-0.21, 0.21):
                beam(m, (x, y, -0.12), (x * 0.92, y * 0.92, 0.36), 0.05, 0.05, far, (0.7, 0.62, 0.5, 0.2), (0, 1, 0))
        m.box((-0.215, -0.345, 0.36), (0.215, 0.255, 0.385), "paint", blue) if far else m.bevel_box((-0.215, -0.345, 0.36), (0.215, 0.255, 0.385), 0.004, "paint", blue)
        for z in (0.385, 0.632):
            w, d = (0.205, 0.25)
            (m.box if far else lambda lo, hi, *q: m.bevel_box(lo, hi, 0.005, *q))((-w, -d, z), (w, d, z + 0.243), "paint", blue)
            if not far:
                for s in (-1, 1):
                    m.push((0, s * (d + 0.0006), z + 0.155), yaw=0 if s < 0 else 180)
                    t = np.linspace(0, np.pi, 9)
                    m.add(np.array([(0.055 * math.cos(q), 0, 0.020 * math.sin(q)) for q in t]), [range(9)], "paint", (0.10, 0.12, 0.15, 0))
                    m.pop()
        if not far:
            m.box((-0.19, -0.2512, 0.386), (0.06, -0.2502, 0.400), "paint", (0.03, 0.03, 0.035, 0), skip="k")
            m.bevel_box((0.06, -0.262, 0.386), (0.20, -0.250, 0.404), 0.003, "oak", (0.7, 0.55, 0.36, 0))
        (m.box if far else lambda lo, hi, *q: m.bevel_box(lo, hi, 0.004, *q))((-0.235, -0.28, 0.835), (0.235, 0.28, 0.915), "metal", plain("#a8acac", "metal"))
        m.snow([(-0.235, -0.28, 0.915), (0.235, -0.28, 0.915), (0.235, 0.28, 0.915), (-0.235, 0.28, 0.915)], 0.13, 0.025, 0.4 if far else 0.12, 0.012, 6)
        honey_jar(m, 0.11, -0.283, 0.386, far)
        if not far:
            m.snow([(-0.21, -0.31, 0.385), (0.05, -0.31, 0.385), (0.05, -0.255, 0.385), (-0.21, -0.255, 0.385)], 0.035, 0.006, 0.12, 0.004, 7)
            for x in (-0.19, 0.19):
                for y in (-0.21, 0.21):
                    rim(m, (x, y), 0.045, 0.045, 0.09, far, 7, 12)
    both(a, draw, 0)
    a.lamp("candle", (0.11, -0.283, 0.386 + 0.054), 0.11, (1, 0.42, 0.09), 0.04)
    a.solid_box(-0.24, -0.34, 0.24, 0.28, 1.0)
    return a


ASSETS: list[Callable[[], Asset]] = [back_blue_harp, back_blue_rose_a, back_blue_rose_b, back_blue_rose_c, back_blue_bench, back_blue_last, back_blue_hive]
