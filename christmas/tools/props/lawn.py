"""Low things that stand or lie in a lawn under snow and keep it from being a sheet: cheap (under 400 triangles) and small, meant to be strewn. All of them reach a hand's breadth below the ground's height,
so a slope does not lift them off it. Nothing here stops a walker."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from drape import shapes
from lying import settle
from pieces import soft_box
from shape import Array, Asset, Fine, Vec, both, plain
from things import drift, leaf_lines, turned


def leaf(m: Fine, at: Vec, size: float, yaw: float, colour: Array, rng: np.random.Generator, lift: float = 0.9) -> None:
    """A maple's, brown and dry: five points curled up off the snow, seen from above and, where it stands up, from below."""
    x, y, up = leaf_lines(rng)
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.stack([x * c - y * s, x * s + y * c, up * lift + 0.05], -1) * size + np.asarray(at, float)
    v = np.vstack([p, [np.asarray(at, float) + (0, 0, 0.002)]])
    f = [((i + 1) % 12, i, 12) for i in range(12)]
    t = (*(colour * rng.uniform(0.75, 1.2)), 0.4)
    m.add(v, f, "cloth_plain", t, smooth=True)
    m.add(v - (0, 0, 0.0015), [q[::-1] for q in f], "cloth_plain", tuple(x * 0.7 for x in t[:3]) + (0.4,), smooth=True)


def blades(m: Fine, spots: Array, long: Array, lean: Array, wide: float, colours: Array, steps: int) -> None:
    """Grass: each blade a strip that narrows to its tip and bows over, drawn from both sides."""
    s = np.linspace(0, 1, steps + 1)
    for at, tall, way, colour in zip(spots, long, lean, colours):
        out = np.array([way[0], way[1], 0.0])
        much = float(np.linalg.norm(out))
        side = np.array([-out[1], out[0], 0]) / max(much, 1e-6)
        line = at + (s * tall)[:, None] * (0, 0, 1.0) * (1 - 0.45 * min(much, 1.4) * s[:, None]) + (s**1.6 * tall)[:, None] * out
        half = (wide * (1 - 0.92 * s**1.5) / 2)[:, None]
        n = steps + 1
        for k in (1, -1):
            v = np.vstack([line - side * half * k, line + side * half * k])
            shade = np.r_[0.6 + 0.5 * s, 0.6 + 0.5 * s][:, None]
            m.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(steps)], "cloth_plain", np.c_[np.clip(colour * shade, 0, 1), np.full(2 * n, 0.3)], smooth=True)


def lawn_tuft() -> Asset:
    """A clump nobody mowed: straw and a little green, bowed by the snow that slid off it, standing in the hollow it has kept open."""
    a = Asset("lawn_tuft")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(3)
        n = 14 if far else 34
        t = rng.uniform(0, 2 * np.pi, n)
        spots = np.stack([np.cos(t) * 0.085 * rng.random(n), np.sin(t) * 0.055 * rng.random(n), np.full(n, -0.05)], -1)
        lean = np.stack([np.cos(t), np.sin(t)], -1) * (0.12 + 0.75 * rng.random(n) ** 2)[:, None] + (0.52, 0.2)
        green = (rng.random(n) < 0.25)[:, None]
        colours = np.where(green, (0.24, 0.31, 0.11), (0.68, 0.54, 0.29)) * rng.uniform(0.65, 1.2, n)[:, None]
        blades(m, spots, rng.uniform(0.12, 0.33, n), lean, 0.012 if far else 0.0075, colours, 1 if far else 2)
        if not far:
            drift(m, (0.055, 0.05), 0.22, 0.03, False, 5, at=(0.03, 0.01, 0))
    return both(a, draw)


def lawn_leaves() -> Asset:
    """Under the maples and oaks: the last leaves to come down, some on edge, and two twigs the wind broke off."""
    a = Asset("lawn_leaves")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(8)
        for k in range(5 if far else 9):
            t, r = k * 2.4 + rng.uniform(-0.4, 0.4), 0.14 + 0.75 * np.sqrt(rng.random())
            leaf(m, (r * np.cos(t), r * np.sin(t), 0.012), rng.uniform(0.045, 0.07), rng.uniform(0, 6), np.array([(0.30, 0.155, 0.07), (0.36, 0.21, 0.09), (0.22, 0.10, 0.06)][k % 3]), rng, 1.6 if k % 4 == 1 else 0.9)
        for at, yaw, long in (((-0.25, 0.2, 0.012), 0.6, 0.34), ((0.35, -0.25, 0.01), 2.3, 0.22)):
            d = np.array([np.cos(yaw), np.sin(yaw), 0.03])
            e = np.array([-d[1], d[0], 0.12])
            p = np.array([np.asarray(at) + d * long * s + e * 0.02 * np.sin(s * 7) for s in ((0, 1) if far else (0, 0.35, 0.7, 1))])
            m.tube(p, np.linspace(0.0055, 0.002, len(p)), "bark_maple", 3, (0.4, 0.34, 0.3, 0), caps=False)
            if not far:
                m.tube([p[1], p[1] + (d + e) * long * 0.28], [0.0035, 0.0015], "bark_maple", 3, (0.4, 0.34, 0.3, 0), caps=False)
    return both(a, draw)


def lawn_border() -> Asset:
    """A folding border of white wire, two feet of hoops lapped over each other, pushed in round a flower bed in May: rusted at the feet, one hoop trodden down, snow along the top of two."""
    a = Asset("lawn_border")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(13)
        white, rust = np.array(plain("#cfccc0")[:3]), np.array(plain("#6b4630")[:3])
        for k in range(5):
            x, down = -0.62 + 0.31 * k, 62 if k == 3 else rng.normal(4, 5)
            m.push((x, rng.normal(0, 0.012), -0.02), yaw=rng.normal(0, 5), pitch=float(down))
            t = np.linspace(0, np.pi, 4 if far else 7)
            p = np.vstack([[(-0.19, 0, -0.09)], np.stack([-0.19 * np.cos(t), 0 * t, 0.11 + 0.17 * np.sin(t)], -1), [(0.19, 0, -0.09)]])
            first = len(m.faces)
            m.tube(p, 0.006 if far else 0.0042, "metal", 3, (*white, 0.3), caps=False)
            z = np.vstack(m.verts)[:, 2]
            for i in range(first, len(m.faces)):
                low = np.clip((0.07 - z[list(m.faces[i])]) / 0.08, 0, 1)[:, None]
                m.tints[i] = np.c_[white * (1 - low) + rust * low, np.full(len(low), 0.4)]
            if not far and k in (0, 2):
                m.tube([(-0.1, 0, 0.262), (-0.02, 0, 0.291), (0.09, 0, 0.27)], [0.002, 0.0095, 0.002], "snow", 4, caps=False)
            m.pop()
    return both(a, draw)


def lawn_toy() -> Asset:
    """A yellow dump truck of pressed tin, forgotten since the first snow: its bed and its bonnet full of it, nose down in a drift, two wheels out."""
    a = Asset("lawn_toy")
    yellow, dark, red = plain("#d49a1c", "car"), plain("#26262a", "rubber"), plain("#a5281e", "car")
    tin = (0.42, 0.42, 0.44, 0.2)

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, -0.028), yaw=24, pitch=8, roll=9)
        if far:
            m.box((-0.08, -0.06, 0.07), (0.08, 0.17, 0.16), "car", yellow, skip="b")
            m.box((-0.06, -0.21, 0.04), (0.06, -0.075, 0.15), "car", yellow, skip="b")
            m.box((-0.075, -0.05, 0.16), (0.075, 0.16, 0.175), "snow", skip="b")
        else:
            first = len(m.faces)
            m.bevel_box((-0.032, -0.20, 0.040), (0.032, 0.17, 0.062), 0.006, "metal", tin)
            # Cab: a shell with holes for windows, one can look through it; bonnet, grille, lamps, a bumper.
            x, y0, y1, z0, z1 = 0.056, -0.135, -0.070, 0.062, 0.168
            for lo, hi in (((-x, y0, z0), (x, y1, 0.108)), ((-x, y0, 0.155), (x, y1, z1))):
                soft_box(m, lo, hi, 0.009, "car", yellow, steps=1)
            for sx in (-1, 1):
                for y in (y0 + 0.006, y1 - 0.006):
                    m.box((sx * x - 0.005 - 0.004 * sx, y - 0.005, 0.104), (sx * x + 0.005 - 0.004 * sx, y + 0.005, 0.158), "car", yellow, skip="bt")
            soft_box(m, (-0.048, -0.205, 0.052), (0.048, -0.130, 0.104), 0.012, "car", yellow)
            for k in range(5):
                m.box((-0.030 + 0.0135 * k, -0.2065, 0.062), (-0.0235 + 0.0135 * k, -0.2045, 0.090), "metal", (0.2, 0.2, 0.21, 0.2), skip="k")
            soft_box(m, (-0.066, -0.218, 0.040), (0.066, -0.203, 0.056), 0.005, "metal", tin, steps=1)
            for sx in (-1, 1):
                m.push((sx * 0.040, -0.205, 0.078), pitch=90)
                m.lathe([(0.0085, 0.0), (0.0085, 0.005), (0.0, 0.007)], "chrome", 9, tint=(0.8, 0.8, 0.74, 0))
                m.pop()
                # Mudguards over the front wheels.
                t = np.linspace(-0.15, np.pi + 0.15, 7)
                arc = lambda r, w, sx=sx, t=t: np.stack([np.full(7, sx * w), -0.160 + r * np.cos(t), 0.046 + r * np.sin(t)], -1)
                v = np.vstack([arc(0.050, 0.046), arc(0.050, 0.080)])
                q = [(i, i + 1, 8 + i, 7 + i) for i in range(6)]
                for w in (1, -1):
                    m.add(v - (0, 0, 0.0015 * (w * sx < 0)), [g[:: w * sx] for g in q], "car", red, smooth=True)
            # The bed: sheet folded up on three sides and sloping out, ribs outside, a tail board on a hinge.
            lo, hi, b0, b1 = (0.068, -0.050, 0.150), (0.090, -0.064, 0.178), 0.076, 0.156
            low = [(-lo[0], lo[1], b0), (lo[0], lo[1], b0), (lo[0], lo[2], b0), (-lo[0], lo[2], b0)]
            top = [(-hi[0], hi[1], b1), (hi[0], hi[1], b1), (hi[0], hi[2], b1), (-hi[0], hi[2], b1)]
            m.poly(low, "car", yellow)
            m.poly([(x_, y, z - 0.0025) for x_, y, z in low][::-1], "car", yellow)
            mid = np.array((0, 0.055, 0.116))
            for i in range(4):
                p = np.array([low[i], low[(i + 1) % 4], top[(i + 1) % 4], top[i]])
                n = np.cross(p[1] - p[0], p[3] - p[0])
                n /= np.linalg.norm(n) * (1 if n @ (p.mean(0) - mid) > 0 else -1)
                out = p + n * 0.0025
                m.add(out, [(0, 1, 2, 3)], "car", yellow)
                m.add(p, [(3, 2, 1, 0)], "car", tuple(c * 0.85 for c in yellow[:3]) + (0.2,))
                for s in (0.2, 0.5, 0.8) if i % 2 else (0.25, 0.75):
                    g, h = out[0] + (out[1] - out[0]) * s, out[3] + (out[2] - out[3]) * s
                    m.tube([g + n * 0.001, h + n * 0.001], 0.0036, "car", 5, yellow, caps=False)
            m.tube([*(np.array(q) + (0, 0, 0.001) for q in top), np.array(top[0]) + (0, 0, 0.001)], 0.0048, "car", 6, yellow, caps=False)
            m.poly([(-0.074, -0.066, b1 - 0.004), (0.074, -0.066, b1 - 0.004), (0.074, -0.108, b1 + 0.022), (-0.074, -0.108, b1 + 0.022)][::-1], "car", yellow)  # Its lip over the cab.
            m.poly([(-0.074, -0.066, b1 - 0.006), (0.074, -0.066, b1 - 0.006), (0.074, -0.108, b1 + 0.020), (-0.074, -0.108, b1 + 0.020)], "car", yellow)
            v, q = shapes(m, range(first, len(m.faces)))
            # Wheels: a tyre with tread, a red hub.
            for y in (-0.160, 0.030, 0.125):
                for sx in (-1, 1):
                    m.push((sx * 0.050, y, 0.046), roll=90 * sx)
                    turned(m, [(0.012, 0.0), (0.030, 0.0), (0.0385, 0.004), (0.040, 0.012), (0.0385, 0.022), (0.030, 0.027), (0.021, 0.024)], "rubber", 16, lambda t, z, r: np.tile(dark[:3], (len(t), 1)), lambda t, z: 0.0014 * np.where(np.round(t * 8 / np.pi) % 2, 1, -1) * ((z > 0.003) & (z < 0.023)))
                    m.lathe([(0.021, 0.0235), (0.016, 0.0195), (0.008, 0.0205), (0.006, 0.0255), (0.0, 0.0262)], "car", 12, tint=red)
                    m.pop()
            settle(m, v, q, 0.013, 0.013, 0.80, 0.05, 0.026, 9, wide=0.025, wander=0.03)
            # What fell into the bed fills it.
            m.snow([(-0.0755, -0.050, 0.122), (0.0755, -0.050, 0.122), (0.0755, 0.160, 0.122), (-0.0755, 0.160, 0.122)], 0.048, -0.001, 0.07, 0.006, 4)
        m.pop()
        drift(m, (0.10, 0.17), 0.17, 0.06, far, 9, at=(0.02, -0.02, 0))
    return both(a, draw)


ASSETS: list[Callable[[], Asset]] = [lawn_tuft, lawn_leaves, lawn_border, lawn_toy]
