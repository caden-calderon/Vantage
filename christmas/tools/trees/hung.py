"""What hangs on the great spruce within reach of a hand: glass balls, tinsel, and one thing from every child of the neighborhood, at the height that child could reach. Each hangs from the tip of a twig, clear
of the needles, and nothing says whose it is."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from heap import UP, Asset, Heap, dome, tube, unit
from kit import Mesh, srgb

GLASS = ("#9c1c1c", "#a87a24", "#1f4f8a", "#1c6a3c", "#b8b4ac", "#9c1c1c", "#7a2a5c", "#a87a24")


class Rack:
    """Puts things of kit's `Mesh` into a `Heap`, each in its own place: `at` hangs it by its own 0, 0, 0, turned so many radians."""

    def __init__(self, h: Heap) -> None:
        self.h = h

    def put(self, m: Mesh, at: np.ndarray, turn: float) -> None:
        c, s = np.cos(turn), np.sin(turn)
        v = np.vstack(m.verts) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + at
        for mat in dict.fromkeys(m.mats):
            for smooth in (False, True):
                p, f, t, uv = [], [], [], []
                for face, k, tint, tile, soft in zip(m.faces, m.mats, m.tints, m.uvs, m.smooth):
                    if k != mat or bool(soft) != smooth:
                        continue
                    o = sum(len(q) for q in p)
                    p.append(v[list(face)]), t.append(np.asarray(tint)[:, :3]), uv.append(tile)
                    f += [(o, o + i, o + i + 1) for i in range(1, len(face) - 1)]
                if not p:
                    continue
                q, g = np.vstack(p), np.array(f)
                n = np.zeros_like(q)
                cross = np.cross(q[g[:, 1]] - q[g[:, 0]], q[g[:, 2]] - q[g[:, 0]])
                for i in range(3):
                    np.add.at(n, g[:, i], cross)
                if smooth:
                    _, same = np.unique(np.round(q * 1e5), axis=0, return_inverse=True)
                    all_ = np.zeros((same.max() + 1, 3))
                    np.add.at(all_, same.ravel(), n)
                    n = all_[same.ravel()]
                self.h.put(q, g, mat, np.vstack(t), np.vstack(uv), unit(n), wound=True)


def thread(m: Mesh, long: float, mat: str = "wool", colour: str = "#8a8474") -> None:
    m.tube([(0, 0, 0.004), (0.002, 0, -long * 0.5), (0, 0, -long)], 0.0009, mat, 3, srgb(colour, mat), caps=False)


def plate(m: Mesh, outline: Sequence[Sequence[float]], thick: float, mat: str, tint: tuple) -> None:
    """Something cut out flat, x and z, seen from both sides."""
    p = np.asarray(outline, float)
    if (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum() < 0:
        p = p[::-1]
    n, mid = len(p), p.mean(0)
    front, back = np.c_[p[:, 0], np.full(n, -thick / 2), p[:, 1]], np.c_[p[:, 0], np.full(n, thick / 2), p[:, 1]]
    v = np.vstack([front, back, [(mid[0], -thick / 2, mid[1]), (mid[0], thick / 2, mid[1])]])
    k = range(n)
    m.add(v, [(i, (i + 1) % n, 2 * n) for i in k] + [(n + (i + 1) % n, n + i, 2 * n + 1) for i in k] + [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in k], mat, tint)


def ball(m: Mesh, r: float, colour: str, band: str | None, long: float) -> None:
    """Thin glass, its cap of tin and a hook of wire; some have a band of frost round the middle."""
    a = np.linspace(-np.pi / 2, np.pi / 2 - 0.2, 11)
    c = -long - r - 0.008
    red = srgb(colour, "chrome")
    m.lathe([(max(1e-4, r * np.cos(q)), c + r * np.sin(q)) for q in a], "chrome", 18, (0, 0, 0), red)
    top = c + r * np.sin(a[-1])
    m.lathe([(r * 0.22, top - 0.002), (r * 0.22, top + 0.008), (0.0005, top + 0.009)], "metal", 9, (0, 0, 0), srgb("#b09a5c", "metal"))
    m.tube([(0, 0, top + 0.007), (0.004, 0, top + 0.014), (0.001, 0, -0.012), (0, 0, 0.004)], 0.0008, "metal", 3, srgb("#8c8c88", "metal"), caps=False)
    if band:
        m.lathe([((r + 0.0012) * np.cos(q), c + (r + 0.0012) * np.sin(q)) for q in (-0.2, -0.07, 0.07, 0.2)], "paint", 18, (0, 0, 0), srgb(band, "paint"))


def mitten(m: Mesh) -> None:
    """Knitted, red, the left one; a loop at its cuff. Small enough for a child of six."""
    thread(m, 0.05, "wool", "#8f2020")
    red, white = srgb("#9a2222", "wool"), srgb("#cfc6b0", "wool")
    m.lathe([(0.026, -0.098), (0.031, -0.09), (0.031, -0.06), (0.026, -0.052), (0.02, -0.05)], "wool", 12, (0, 0, 0), white)
    for x, z, w, d, long, tip in ((0.0, -0.094, 0.030, 0.017, 0.098, 0.62), (0.026, -0.112, 0.0115, 0.011, 0.045, 0.6)):
        t = np.linspace(0, 1, 7)
        a = np.arange(11) / 10 * 2 * np.pi
        full = np.where(t < tip, 1.0, np.sqrt(np.maximum(0.0, 1 - ((t - tip) / (1 - tip)) ** 2)))
        lean = 0.22 * long if x else 0.0
        v = np.concatenate([np.c_[x + lean * k + w * f * np.cos(a), d * f * np.sin(a), np.full(11, z - long * k)] for k, f in zip(t, full)])
        m.add(v, [(i * 11 + j, (i + 1) * 11 + j, (i + 1) * 11 + j + 1, i * 11 + j + 1) for i in range(6) for j in range(10)], "wool", red, np.c_[np.tile(a * 0.03, 7), np.repeat(t * long, 11)], smooth=True)


def cassette(m: Mesh) -> None:
    """It hangs by its own tape, a few loops of which the wind has pulled out."""
    grey, brown = srgb("#26262a", "plastic"), srgb("#1c120c", "plastic")
    for x in (-0.018, 0.02):
        m.tube([(0, 0, 0.004), (x * 0.4, 0.004, -0.04), (x, 0, -0.082)], 0.0011, "plastic", 3, brown, caps=False)
    m.push((0, 0, -0.112), 0, 0, 9)
    m.bevel_box((-0.05, -0.006, -0.032), (0.05, 0.006, 0.032), 0.002, "plastic", grey)
    for s in (-1, 1):
        m.poly([(-0.044 * s, s * 0.0064, -0.014), (0.044 * s, s * 0.0064, -0.014), (0.044 * s, s * 0.0064, 0.026), (-0.044 * s, s * 0.0064, 0.026)][:: -s], "paper", srgb("#b7a988", "paper"))
        m.poly([(-0.022 * s, s * 0.0068, -0.002), (0.022 * s, s * 0.0068, -0.002), (0.022 * s, s * 0.0068, 0.01), (-0.022 * s, s * 0.0068, 0.01)][:: -s], "plastic", grey)
        for x in (-0.021, 0.021):
            a = np.arange(9) / 9 * 2 * np.pi * s
            m.add(np.c_[x + 0.0062 * np.cos(a), np.full(9, s * 0.0072), 0.004 + 0.0062 * np.sin(a)], [range(9)[::-1]], "paper", srgb("#d8d2c4", "paper"))
    m.pop()
    t = np.linspace(0, 1, 26)
    m.tube(np.c_[0.03 * np.sin(t * 15) * (0.4 + t), 0.012 * np.cos(t * 11), -0.145 - 0.17 * t + 0.03 * np.cos(t * 17)], 0.0012, "plastic", 3, brown)


def chain(m: Mesh) -> None:
    """Rings of coloured paper, cut and pasted by several hands."""
    z = 0.0
    for k, c in enumerate(("#a32a24", "#2f6b3a", "#c9b98e", "#a32a24", "#2f6b3a", "#27508c", "#a32a24", "#c9b98e", "#2f6b3a")):
        r, wide = 0.023 + 0.003 * np.sin(k * 2.3), 0.011
        a = np.arange(13) / 12 * 2 * np.pi
        flat = np.stack([r * np.cos(a), 0 * a, z - r + r * 1.12 * np.sin(a)], -1)
        turn = np.array([1.0, 0, 0]) if k % 2 else np.array([0, 1.0, 0])
        ring = np.c_[np.zeros(13), flat[:, 0], flat[:, 2]] if k % 2 else flat
        v = np.vstack([ring - turn * wide, ring + turn * wide])
        f = [(i, i + 1, 14 + i, 13 + i) for i in range(12)]
        tint = srgb(c, "paper")
        m.add(v, f, "paper", tint, smooth=True)
        m.add(v, [q[::-1] for q in f], "paper", tint, smooth=True)
        z -= r * 1.72


def sticks(m: Mesh) -> None:
    """A star of three crossed ice-cream sticks and glue, painted yellow by somebody in a hurry."""
    thread(m, 0.055)
    for k in range(3):
        m.push((0, 0.0022 * (k - 1), -0.118), 0, 0, 60 * k + 7)
        m.bevel_box((-0.057, -0.001, -0.005), (0.057, 0.001, 0.005), 0.0009, "paint", srgb(("#b8912c", "#a88a3c", "#c09a34")[k], "paint"))
        m.pop()
    m.lathe([(0.0005, -0.010), (0.009, -0.004), (0.011, 0.0), (0.009, 0.004), (0.0005, 0.010)], "glaze", 8, (0, 0, -0.118), srgb("#a32a24", "glaze"))


def hand(m: Mesh) -> None:
    """A small hand pressed into salt dough, baked, a ribbon through it."""
    m.tube([(0, 0, 0.004), (-0.006, 0, -0.03), (0, 0, -0.062), (0.006, 0, -0.03), (0, 0, 0.004)], 0.0016, "cloth_plain", 3, srgb("#7c1c22", "cloth_plain"))
    a = np.arange(18) / 18 * 2 * np.pi
    r = 0.046 * (1 + 0.035 * np.sin(3 * a + 1) + 0.02 * np.sin(5 * a))
    plate(m, np.c_[r * np.cos(a), -0.104 + r * np.sin(a)], 0.009, "plaster", srgb("#c8a878", "plaster"))
    dent = srgb("#8a6a44", "plaster")
    for x, z, w, long, lean in ((0.0, -0.118, 0.014, 0.017, 0), (-0.015, -0.093, 0.0042, 0.013, 0.32), (-0.005, -0.088, 0.0042, 0.016, 0.08), (0.006, -0.089, 0.0042, 0.015, -0.12), (0.0155, -0.095, 0.004, 0.012, -0.34), (-0.021, -0.112, 0.0042, 0.012, 1.0)):
        c = np.array([x, z]) + 0.6 * long * np.array([-np.sin(lean), np.cos(lean)])
        b = np.arange(9) / 9 * 2 * np.pi
        p = np.c_[w * np.cos(b), long * np.sin(b)] @ np.array([[np.cos(lean), np.sin(lean)], [-np.sin(lean), np.cos(lean)]]) + (c if x else [x, z])
        m.add(np.c_[p[:, 0], np.full(9, -0.0049), p[:, 1]], [range(9)], "plaster", dent)


def cone(m: Mesh) -> None:
    """A pine cone with a red ribbon, dipped in white at its tips."""
    m.tube([(0, 0, 0.004), (0.004, 0, -0.03), (0, 0, -0.05)], 0.0016, "cloth_plain", 3, srgb("#8f1f1f", "cloth_plain"))
    m.lathe([(0.0005, -0.128), (0.012, -0.12), (0.017, -0.09), (0.013, -0.06), (0.0005, -0.048)], "bark_spruce", 8, (0, 0, 0), (0.3, 0.25, 0.2, 0))
    for row in range(7):
        z, r = -0.121 + row * 0.0105, 0.024 * np.sin(np.pi * (row + 1.4) / 8.6) ** 0.7
        for k in range(7):
            q = (k + 0.5 * (row % 2)) / 7 * 2 * np.pi
            o, s = np.array([np.cos(q), np.sin(q), 0]), np.array([-np.sin(q), np.cos(q), 0])
            root, tip = o * r * 0.45 + UP * (z + 0.004), o * r * 1.12 + UP * (z - 0.005)
            v = np.array([root - s * 0.005, root + s * 0.005, tip + s * 0.0075, tip + o * 0.0035 - UP * 0.002, tip - s * 0.0075])
            c = np.array([(0.34, 0.24, 0.16, 0)] * 2 + [(0.75, 0.62, 0.5, 0), (1, 1, 1, 0), (0.75, 0.62, 0.5, 0)])
            m.add(v, [(0, 4, 3, 2, 1)], "bark_spruce", c)
            m.add(v - UP * 0.0015, [(0, 1, 2, 3, 4)], "bark_spruce", c * 0.7)


def angel(m: Mesh) -> None:
    """Folded from a page of music paper: a cone, two wings, a bead for its head."""
    thread(m, 0.05)
    white, page = srgb("#d9d2be", "paper"), srgb("#c9c0a6", "paper")
    m.lathe([(0.0092, -0.069), (0.0115, -0.06), (0.0092, -0.051), (0.0005, -0.0485)], "oak", 10, (0, 0, 0), srgb("#c99a68", "oak"))
    m.lathe([(0.0005, -0.0715), (0.0092, -0.069)], "oak", 10, (0, 0, 0), srgb("#c99a68", "oak"))
    m.lathe([(0.032, -0.142), (0.004, -0.068)], "paper", 14, (0, 0, 0), white)
    m.lathe([(0.003, -0.075), (0.030, -0.1415)], "paper", 14, (0, 0, 0), page)
    for s in (-1, 1):
        fold = [(s * 0.004, 0.006, -0.078), (s * 0.05, 0.02, -0.058), (s * 0.056, 0.012, -0.076), (s * 0.05, 0.022, -0.092), (s * 0.036, 0.012, -0.104), (s * 0.006, 0.01, -0.098)]
        m.poly(fold if s > 0 else fold[::-1], "paper", white)
        m.poly([(x, y + 0.0008, z) for x, y, z in (fold[::-1] if s > 0 else fold)], "paper", page)


def film(m: Mesh) -> None:
    """A film canister painted as a snowman, on a curl of the film."""
    t = np.linspace(0, 1, 12)
    m.tube(np.c_[0.012 * np.sin(t * 7), 0.012 * np.cos(t * 7) - 0.012, 0.004 - 0.062 * t], 0.0016, "plastic", 3, srgb("#2c1c10", "plastic"))
    m.lathe([(0.0005, -0.112), (0.0150, -0.111), (0.0158, -0.108), (0.0158, -0.068), (0.0150, -0.066)], "plastic", 16, (0, 0, 0), srgb("#d6d2c6", "plastic"))
    m.lathe([(0.0174, -0.069), (0.0174, -0.060), (0.0165, -0.058), (0.0005, -0.058)], "plastic", 16, (0, 0, 0), srgb("#28282c", "plastic"))
    for x, z, r, c in ((-0.005, -0.077, 0.0018, "#101010"), (0.005, -0.077, 0.0018, "#101010"), (0, -0.095, 0.0016, "#101010"), (0, -0.103, 0.0016, "#101010"), (0.0002, -0.083, 0.0022, "#c4601c")):
        m.push((x, -np.sqrt(0.0158**2 - x**2) - 0.0002, z), 0, 90)
        m.lathe([(r, 0.0), (r * 0.6, 0.0009), (0.0002, 0.001)], "paint", 7, (0, 0, 0), srgb(c, "paint"))
        m.pop()


def bootie(m: Mesh) -> None:
    """Knitted, pale yellow, no longer than a thumb: for somebody who is not there yet."""
    thread(m, 0.045, "wool", "#c8b878")
    wool, a = srgb("#d2c08a", "wool"), np.arange(11) / 10 * 2 * np.pi
    m.lathe([(0.0115, -0.074), (0.0128, -0.06), (0.0148, -0.05), (0.0145, -0.045), (0.011, -0.046)], "wool", 11, (0, 0, 0), wool)
    t = np.linspace(0, 1, 7)
    full = np.sqrt(np.maximum(0.0, 1 - np.abs(2 * t - 1) ** 3))
    v = np.concatenate([np.c_[np.full(11, -0.016 + 0.062 * k), 0.0135 * f * np.cos(a), -0.082 + 0.0125 * f * np.sin(a) * (1.15 - 0.3 * k)] for k, f in zip(t, full)])
    m.add(v, [(i * 11 + j, i * 11 + j + 1, (i + 1) * 11 + j + 1, (i + 1) * 11 + j) for i in range(6) for j in range(10)], "wool", wool, np.c_[np.repeat(t * 0.06, 11), np.tile(a * 0.014, 7)], smooth=True)


THINGS: tuple[tuple[Callable[[Mesh], None], float], ...] = ((film, 1.72), (mitten, 1.62), (chain, 1.75), (hand, 1.52), (cassette, 1.95), (sticks, 1.6), (cone, 1.66), (angel, 1.85), (bootie, 1.8))
"""What, and how high up there is a twig for it."""


def hang(a: Asset, far: Heap, tips: np.ndarray, seed: int, balls: int = 34, tinsel: int = 30) -> None:
    """tips: (n, 6) the ends of the twigs, and which way each points. The page draws one side of a face."""
    rng, rack = np.random.default_rng(seed), Rack(a.near)
    lit = np.array([b["at"] for b in a.bulbs])
    out = np.hypot(tips[:, 0], tips[:, 1])
    turn = np.arctan2(tips[:, 1], tips[:, 0])
    taken: list[np.ndarray] = []

    def free(p: np.ndarray, room: float) -> bool:
        low = p - UP * 0.08
        return all(np.linalg.norm(p - q) > room for q in taken) and np.linalg.norm(lit - low, axis=1).min() > 0.1

    def place(k: int) -> np.ndarray:
        # Just in from the tip, so that it hangs from wood and not from a needle.
        p = tips[k, :3] - tips[k, 3:] * 0.02
        taken.append(p)
        return p

    # One thing in every direction, so that whoever walks round it keeps finding another.
    for i, (make, high) in enumerate(THINGS):
        want = -np.pi / 2 + (i * 4 % len(THINGS)) / len(THINGS) * 2 * np.pi + 0.2
        off = np.abs((turn - want + np.pi) % (2 * np.pi) - np.pi)
        for k in np.argsort(np.abs(tips[:, 2] - high) * 1.6 + off * 0.8 - 0.12 * out):
            if free(tips[k, :3], 0.45):
                break
        m = Mesh()
        make(m)
        p = place(k)
        # Low enough to come out from among the needles.
        tube(a.near, np.array([p, p - UP * 0.13]), np.array([0.0011, 0.0011]), "wool", 3, 0.42)
        p = p - UP * 0.13
        rack.put(m, p, turn[k] + np.pi / 2 + rng.normal(0, 0.25))
        print(f"    {make.__name__} at {p.round(2).tolist()}")
    order = rng.permutation(np.flatnonzero((tips[:, 2] > 1.62) & (tips[:, 2] < 4.6)))
    # Most of them where a hand reaches, a few from the ladder.
    order = order[np.argsort(np.maximum(tips[order, 2] - 2.4, 0) * rng.uniform(0, 1, len(order)), kind="stable")]
    n = 0
    for k in order:
        if n == balls:
            break
        if not free(tips[k, :3], 0.42):
            continue
        r = float(rng.choice([0.03, 0.036, 0.042, 0.052], p=[0.25, 0.3, 0.3, 0.15]))
        m, colour = Mesh(), GLASS[n % len(GLASS)]
        ball(m, r, colour, "#c8c4b8" if rng.uniform() < 0.25 else None, rng.uniform(0.02, 0.04))
        p = place(k)
        tube(a.near, np.array([p, p - UP * 0.07]), np.array([0.0009, 0.0009]), "metal", 3, 0.4)
        p = p - UP * 0.07
        rack.put(m, p, rng.uniform(0, 6))
        if rng.uniform() < 0.6:
            dome(a.near, p - UP * 0.031, UP, r * 0.55, 0.014, rng, 7, 2)
        if tips[k, 2] < 3.4:
            f = Mesh()
            f.lathe([(0.0005, -0.036 - 2 * r), (r * 0.8, -0.036 - 1.6 * r), (r * 0.95, -0.036 - 0.7 * r), (0.0005, -0.036)], "chrome", 6, (0, 0, 0), srgb(colour, "chrome"))
            Rack(far).put(f, p, 0)
        n += 1
    v, f = [], []
    for k in rng.permutation(np.flatnonzero((tips[:, 2] > 1.55) & (tips[:, 2] < 3.6)))[: tinsel]:
        for _ in range(int(rng.integers(4, 9))):
            # Strips of foil thrown on by the handful: over the twig, both ends down, one longer.
            back = rng.uniform(0.02, 0.24)
            top = tips[k, :3] - tips[k, 3:] * back + rng.normal(0, 0.012, 3) * [1, 1, 0.3]
            side = unit(np.cross(tips[k, 3:], UP)) * rng.choice([-1, 1])
            for s, long in ((1, rng.uniform(0.14, 0.32)), (-1, rng.uniform(0.03, 0.12))):
                blow = np.array([0.10, 0.04, 0]) * long * rng.uniform(0.2, 1.4)
                p = np.array([top, top + side * s * 0.014 - UP * long * 0.35 + blow * 0.2, top + side * s * 0.016 - UP * long + blow])
                w = unit(rng.normal(0, 1, 3) * [1, 1, 0]) * 0.0013
                o = len(v) * 6
                v.append(np.vstack([p - w, p + w]))
                g = np.array([(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)])
                f += [g + o, g[:, ::-1] + o]
    v = np.vstack(v)
    a.near.put(np.vstack([v, v]), np.vstack(f) + np.repeat(np.tile([0, len(v)], len(f) // 2), 4)[:, None], "tinsel", 0.75, np.tile(np.random.default_rng(3).uniform(0, 1, (len(v), 2)), (2, 1)), np.tile(unit(rng.normal(0, 1, (len(v), 3)) + UP * 0.6), (2, 1)), wound=True)
    print(f"    {n} balls, {len(THINGS)} things, tinsel on {tinsel} twigs")
