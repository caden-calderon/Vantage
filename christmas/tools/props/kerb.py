"""What the street and the park collect: paper tubes, the trash of an early present, a cat that is looked for, a warm manhole, the school bus's shelter, a noticeboard, and a workshop with its light on."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import handtools as ht
import prints
from car_seen import unseen
from card import KRAFT, arrows, print_bicycle, trodden
from lying import crushed, scrap, settle, torn
from pieces import mitten, rolled
from pressed import adorn, cap, case, screw
from shape import Array, Asset, Fine, both, clay, np, plain, thin
from things import drift, heap, icicle, line, ridge
from yards import bar, dusting, slab

from film import ball, block, sack

GLYPHS = {
    "A": "0008 0828 2820 0424", "B": "0008 0818 1826 2614 1404 1422 2200", "C": "2808 0800 0020", "D": "0008 0818 1826 2622 2210 1000", "E": "2808 0800 0020 0414", "F": "2808 0800 0414", "K": "0008 2804 0420", "X": "0028 0820", "G": "2808 0800 0020 2024 2414", "H": "0008 2028 0424", "I": "1018",
    "L": "0800 0020", "M": "0008 0814 1428 2820", "N": "0008 0820 2028", "O": "0008 0828 2820 2000", "P": "0008 0828 2824 2404", "R": "0008 0828 2824 2404 1420", "S": "2808 0804 0424 2420 2000", "T": "0828 1810", "U": "0800 0020 2028",
    "V": "0810 1028", "W": "0800 0014 1420 2028", "Y": "0814 2814 1410", "0": "0008 0828 2820 2000", "1": "1018 1806", "2": "0828 2824 2404 0400 0020", "7": "0828 2810", " ": "",
}
"""Letters as strokes on a grid of 2 by 8: from x, y to x, y."""


def write(m: Fine, text: str, x: float, z: float, y: float, tall: float, mat: str, tint: tuple[float, ...], bold: float = 0.16, wide: float = 0.62, rng: np.random.Generator | None = None) -> float:
    """Letters laid on a wall at y, seen from -y; returns where the line ends."""
    for ch in text:
        w = tall * wide * (0.35 if ch in "I " else 0.55 if ch == "1" else 1)
        dx, dz, lean = (rng.normal(0, tall * 0.02), rng.normal(0, tall * 0.02), rng.normal(0, 0.03)) if rng is not None else (0, 0, 0)
        for s in GLYPHS[ch].split():
            p, q = (np.array((x + dx + (int(s[k]) / 2 - (0.5 if ch in "I1" else 0)) * tall * wide * 0.72, z + dz + int(s[k + 1]) / 8 * tall)) for k in (0, 2))
            p[0] += lean * (p[1] - z)
            q[0] += lean * (q[1] - z)
            d = (q - p) / max(np.linalg.norm(q - p), 1e-6) * tall * bold / 2
            n = np.array((-d[1], d[0]))
            c = [p - d + n, p - d - n, q + d - n, q + d + n]
            m.poly([(a, y, b) for a, b in c], mat, tint)
        x += w + tall * 0.12
    return x


def panel(m: Fine, a: tuple, b: tuple, c: tuple, nu: int, nv: int, mat: str, tint: tuple[float, ...], across: bool = False) -> None:
    """A flat wall from corner a along b and up c, cut up fine enough to hold a lamp's light on its corners. across: the texture's boards run along b instead of up."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    m.grid(lambda u, v: a + u[:, None] * (b - a) + v[:, None] * (c - a), nu, nv, mat, tint, smooth=False)
    if across:
        shift = float(a @ (0.37, 0.91, 1.73)) % 1.6
        m.uvs[-nu * nv :] = [q[:, ::-1] + shift for q in m.uvs[-nu * nv :]]


def news_tube() -> Asset:
    """The paper's own tube on its own thin post, faded yellow, one paper still in it; it stands beside the mailbox and gets hit by the plough every year."""
    a = Asset("news_tube")

    def draw(m: Fine, far: bool) -> None:
        n = 6 if far else 24
        m.push(roll=5, pitch=-3)
        bar(m, (0, 0.05, -0.1), (0, 0.05, 1.0), 0.016, "metal", plain("#5a5c5e", "metal"), far, 12)
        yellow, dark = plain("#b08a22"), plain("#1c1812")
        m.push((0, 0, 1.06), pitch=2)
        t = np.arange(n + 1) / n * 2 * np.pi
        square = lambda r: np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.7 * r * 1.12, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.7 * r], -1)
        for r, y0, y1, s, col in ((0.085, -0.24, 0.24, 1, yellow), (0.08, -0.24, 0.1, -1, dark)):
            q = square(r)
            v = np.array([(x, y, z) for y in (y0, y1) for x, z in q])
            k = n + 1
            m.add(v, [(i, i + 1, k + i + 1, k + i)[::-s] for i in range(n)], "plastic", col, smooth=True)
        m.poly([(x, 0.24, z) for x, z in square(0.085)[:-1]][::-1], "plastic", yellow)
        m.poly([(x, 0.1, z) for x, z in square(0.08)[:-1]], "plastic", dark)
        if not far:
            o, i_ = square(0.09), square(0.079)
            m.add(np.array([(x, -0.243, z) for q in (o, i_) for x, z in q]), [(i, n + 1 + i, n + 2 + i, i + 1)[::-1] for i in range(n)], "plastic", yellow)
            m.push((0.012, 0.04, -0.038), yaw=3, roll=150)
            rolled(m, 0.036, 0.335)
            m.pop()
            m.box((0.0965, -0.16, -0.012), (0.0975, 0.16, 0.014), "paper", plain("#7a2420", "paper"), skip="l")
        m.pop()
        ridge(m, [(0, y, 1.141) for y in np.linspace(-0.248, 0.245, 4 if far else 15)], 0.135 + 0.018 * np.sin(np.arange(4 if far else 15) * 0.9), 0.078, far, 4)
        drift(m, 0.05, 0.16, 0.1, far, 4, at=(0, 0.05, 0))
        m.pop()
    both(a, draw)
    a.solid_circle((0, 0.05), 0.05, 1.2)
    return a


def trash_bags() -> Asset:
    """Put out early: two black bags, the smaller one split and wrapping paper coming out of it, and the carton a child's bicycle came in, slit, trodden flat and leaned against them. One present has already been opened."""
    a = Asset("trash_bags")
    sunk = 0.03
    # What is in them pushes the film out; the second leans on the first.
    big = [block((0.40, 0.30, 0.24), (-0.04, 0.0, 0.135), 18, 6), block((0.26, 0.22, 0.34), (0.13, -0.03, 0.36), -22, 16, 10), ball((0.18, 0.17, 0.15), (-0.16, -0.06, 0.36)), ball((0.14, 0.13, 0.11), (0.02, 0.13, 0.44)), ball((0.12, 0.12, 0.10), (-0.05, -0.05, 0.49)),
           ball((0.11, 0.11, 0.10), (0.21, 0.1, 0.14)), ball((0.1, 0.11, 0.1), (-0.24, 0.09, 0.17)), ball((0.12, 0.1, 0.1), (0.05, -0.2, 0.14))]
    small = [block((0.30, 0.2, 0.16), (0.03, 0.05, 0.10), -12, 5), ball((0.15, 0.14, 0.12), (-0.09, -0.07, 0.17)), ball((0.14, 0.14, 0.12), (0.12, -0.08, 0.17)), ball((0.13, 0.13, 0.11), (0.02, 0.04, 0.30)), ball((0.1, 0.1, 0.09), (-0.12, 0.08, 0.2))]
    first, second = (-0.30, 0.10), (0.33, 0.05)
    move = lambda many, at: [(v + (*at, 0.0), f) for v, f in many]
    va, fa = sack(move(big, first), (0.345, 0.30), 0.66, first, lean=(0.03, -0.02), slack=1.08, bend=0.3, seed=1)
    vb, fb = sack(move(small, second), (0.265, 0.25), 0.45, second, onto=[(va, [tuple(q) for q in fa])], lean=(-0.05, 0.02), slack=1.1, bend=0.3, seed=2)
    # The carton stands in the snow before them and leans back until it touches: turned so that it lies against both.
    wide, high, over = (0.47, 0.27), 0.44, 0.135
    foot = np.array((-0.30, -0.47))
    both_ = np.vstack([va, vb])

    def meets(yaw: float) -> tuple[float, float, float]:
        """How far it can lean at this turn, and how far it could at its left and its right half alone."""
        c, s = np.cos(yaw), np.sin(yaw)
        d = both_[:, :2] - foot
        x, y, z = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c, both_[:, 2] + 0.02
        ok = (np.abs(x) < sum(wide) / 2) & (np.hypot(y, z) < high + 2 * over) & (z > 0.08)
        g = np.arctan2(y - 0.018, z)
        l, r = (g[ok & q].min() if (ok & q).any() else 1.0 for q in (x < -0.04, x > 0.04))
        return min(l, r), l, r
    turns = np.radians(np.linspace(-24, 24, 49))
    turn = min(turns, key=lambda q: abs(meets(q)[1] - meets(q)[2]) + 0.15 * abs(q))
    lean = np.degrees(meets(turn)[0])
    if not 6 < lean < 48:
        raise SystemExit(f"trash_bags: the carton would lean {lean:.0f} degrees")

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(14)
        black = plain("#1a1b1f")

        def bag(v: Array, f: Array, near: int, split_: bool = False) -> None:
            v, f = thin(v, f, 130 if far else near)
            if split_ and not far:
                # The split; torn film turns outward along it and shows its inside.
                mid = v[f].mean(1)
                off = np.abs((np.arctan2(mid[:, 1] - second[1], mid[:, 0] - second[0]) + 1.05 + 0.5 * (mid[:, 2] - 0.17) + np.pi) % (2 * np.pi) - np.pi)
                gone = off < 0.36 * np.sqrt(np.clip(1 - ((mid[:, 2] - 0.17) / 0.12) ** 2, 0, 1))
                m.add(v, [tuple(q[::-1]) for q in f[(off > 1.6) & ~gone]], "plastic", plain("#0b0b0d"), smooth=True)
                f = f[~gone]
            m.add(v, f.tolist(), "plastic", black, smooth=True)
        m.push((0, 0, -sunk))
        bag(va, fa, 2350)
        bag(vb, fb, 1900, True)
        for v, n in ((va, 48), (vb, 48)):
            if not far:  # A strip of its own plastic round the neck.
                neck = v.reshape(-1, n, 3)[27]
                m.tube(np.vstack([neck[::4], neck[:1]]) * (1, 1, 1), 0.0075, "plastic", 5, plain("#c23a2a"), caps=False)
        for v, f, seed in ((va, fa, 3), (vb, fb, 8)):
            peak = v.reshape(-1, 48, 3)[27].mean(0)
            settle(m, v, f.tolist(), 0.04, 0.085 if far else 0.045, 0.60, 0.2, 0.07, seed, lambda x, y, z, p=peak: np.clip((np.hypot(x - p[0], y - p[1]) - 0.035) / 0.03, 0, 1), wide=0.03 if far else 0.05)
        m.pop()

        # The carton.
        m.push((*foot, -0.02), yaw=np.degrees(turn), pitch=-lean)
        card = plain(KRAFT, "paper")
        wet = lambda q: np.clip(0.55 + 0.45 * np.clip((q[:, 2] - 0.05 - 0.03 * np.sin(q[:, 0] * 11)) / 0.13, 0, 1), 0, 1)
        trodden(m, wide, high, over, card, far, (0.10, -0.9, 0.0, 0.0, 0.0, 0.16, 0.0, 0.0), wet)
        if not far:
            x0 = -sum(wide) / 2
            print_bicycle(m, x0 + 0.235, over + 0.145, 0.215, -0.0012)
            write(m, "20 IN", x0 + 0.04, over + 0.345, -0.0012, 0.055, "paper", plain("#b03024", "paper"), 0.22)
            arrows(m, x0 + wide[0] + 0.135, over + 0.21, 0.13, -0.0012, "#2a4a80")
            write(m, "THIS SIDE UP", x0 + wide[0] + 0.028, over + 0.13, -0.0012, 0.030, "paper", plain("#2a4a80", "paper"), 0.2)
            # What is left of its tape, and a label torn off.
            m.poly([(x0 + 0.02, -0.0011, over + 0.402), (x0 + 0.36, -0.0011, over + 0.405), (x0 + 0.37, -0.0011, over + 0.438), (x0 + 0.02, -0.0011, over + 0.438)], "plastic", (0.95, 0.72, 0.42, 0))
            m.poly([(x0 + 0.385, -0.0013, over + 0.03), (x0 + 0.455, -0.0013, over + 0.025), (x0 + 0.45, -0.0013, over + 0.075), (x0 + 0.42, -0.0013, over + 0.065), (x0 + 0.39, -0.0013, over + 0.09)], "paper", plain("#d2cec4", "paper"))
        m.pop()

        # Paper: a wad still in the split, one piece on its way out, the rest where the wind left it; printed on one side, white on the other.
        red, green, gold, white = (plain(c, "paper") for c in ("#a62822", "#2d6a44", "#b9923a", "#cfcac0"))
        pale = plain("#d8c9a6", "paper")
        stripe = lambda one, other, w: lambda p: one if np.floor(p[0] / w) % 2 else other
        lines = lambda w, size: [(np.array((k * w, 0.0)), np.array((0.0, 1.0))) for k in range(-int(size / w / 2) - 1, int(size / w / 2) + 2)]
        out = np.array((np.cos(-1.05), np.sin(-1.05)))
        heart = np.array(second) + out * 0.17
        scraps = [(*heart, 0.075, 0.24, 0.20, 8, (40, 110), red, None, (0, 0, -1)), (*(heart + out * 0.13), -0.012, 0.42, 0.30, 5, (12, 70), stripe(red, pale, 0.05), lines(0.05, 0.5), (0, 0, -1)), (0.74, -0.18, -0.01, 0.30, 0.24, 4, (12, 60), green, None, (0, 0, -1)),
                  (0.26, -0.58, -0.01, 0.26, 0.20, 5, (20, 90), stripe(gold, pale, 0.07), lines(0.07, 0.3), (0, 0, -1)), (0.62, -0.52, -0.008, 0.17, 0.14, 3, (10, 60), red, None, (0, 0, -1))]
        for k, (x, y, z, w, h, folds, sharp, front, cuts, down) in enumerate(scraps):
            if far and k > 2:
                continue
            m.push((x, y, z), yaw=rng.uniform(0, 360) if k else 0)
            parts = crushed(torn(rng, w, h, 0.014, 2 if far else 5), 1 if far else folds, rng, sharp, None if far else cuts)
            scrap(m, parts, "paper", front(np.zeros(2)) if far and callable(front) else front, white, down)
            m.pop()
        if not far:  # Ribbon, curled with a scissor blade: it lies on the turns of its curl.
            for (x, y), yaw, turns, col in (((0.52, -0.40), 20, 3.5, "#c9a23c"), ((0.05, -0.66), -50, 2.5, "#c43a34")):
                t = np.linspace(0, turns * 2 * np.pi, 30)
                r = 0.017 + 0.0012 * t
                p = np.stack([0.013 * t, r * np.sin(t) * 0.55, 0.003 + r * (1 - np.cos(t)) * 0.8], -1)
                w = np.array((0.0045, 0.002, 0.0))
                m.push((x, y, 0), yaw=yaw)
                v = np.vstack([p - w, p + w])
                for s in (1, -1):
                    m.add(v, [(i, i + 1, 31 + i, 30 + i)[::s] for i in range(29)], "paper", plain(col, "paper"), smooth=True)
                m.pop()
        for x, y, rx, ry, s in ((*first, 0.27, 0.22, 6), (*second, 0.2, 0.18, 7)):
            drift(m, (rx, ry), 0.17, 0.055, far, s, 0.9, (x, y, 0))
        if not far:
            unseen(m, (0.75, 0.62))
    both(a, draw)
    a.solid_circle((first[0], first[1]), 0.27, 0.7)
    a.solid_circle((second[0], second[1]), 0.2, 0.5)
    return a


def manhole() -> Asset:
    """Warm from below: a ring of wet black road round an iron lid, melted out of the packed snow with a soft edge. Steam should rise here."""
    a = Asset("manhole")

    def draw(m: Fine, far: bool) -> None:
        n = 14 if far else 72
        t = np.arange(n + 1) / n * 2 * np.pi
        edge = 0.66 + 0.06 * np.sin(2 * t + 1) + 0.035 * np.sin(5 * t) + 0.02 * np.sin(9 * t + 2)
        # Clear of the packed snow, whose own unevenness would come up through it.
        rings = [(np.zeros(n + 1), 0.09), (np.full(n + 1, 0.33), 0.09), (edge * 0.93, 0.086)]
        v = np.vstack([np.stack([r * np.cos(t), r * np.sin(t), np.full(n + 1, z)], -1) for r, z in rings])
        k = n + 1
        m.add(v[k:], [(i, k + i, k + i + 1, i + 1) for i in range(n)], "asphalt", (0.17, 0.17, 0.19, 0), uv=v[k:, :2], smooth=True)
        # The thawed rim: rounded, thin; toward the iron it is slush, grey with what came off the road, and frays out (the third number of its tint: how far from its end it is).
        frayed = 0.8 + 0.05 * np.sin(7 * t + 1) + 0.035 * np.sin(13 * t) + 0.02 * np.sin(17 * t + 2)
        rim = [(edge * frayed, 0.091, (0.24, 0.23, 0.0)), (edge * 0.9, 0.098, (0.3, 0.29, 0.32)), (edge * 0.96, 0.107, (0.4, 0.4, 0.5)), (edge * 1.08, 0.112, (0.46, 0.46, 0.5)), (edge * 1.4, 0.072, (0.46, 0.46, 0.5)), (edge * 2.0, -0.03, (0.46, 0.46, 0.5))]
        if far:
            rim = [rim[1], rim[3], rim[5]]
        w = np.vstack([np.stack([r * np.cos(t), r * np.sin(t), np.full(n + 1, z) * (1 + (0.25 * np.sin(4 * t) if j > 2 or far else 0))], -1) for j, (r, z, _) in enumerate(rim)])
        ink = np.repeat([(*c, 0) for *_, c in rim], n + 1, 0)
        m.add(w, [(j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1, j * k + i + 1) for j in range(len(rim) - 1) for i in range(n)], "snow", ink, uv=w[:, :2], smooth=True)
        m.push((0, 0, 0.078))
        iron = plain("#3a3835", "metal")
        m.lathe([(0.33, 0.012), (0.33, 0.022), (0.305, 0.022), (0.305, 0.016), (0.0, 0.016)], "metal", n, tint=iron)
        if not far:
            for i in range(-5, 6):  # Raised squares to give a tyre hold.
                for j in range(-5, 6):
                    x, y = i * 0.052 + 0.026 * (j % 2), j * 0.05
                    if 0.07 < np.hypot(x, y) < 0.275:
                        m.box((x - 0.016, y - 0.013, 0.016), (x + 0.016, y + 0.013, 0.0225), "metal", plain("#4a4743", "metal"), skip="b")
            m.lathe([(0.06, 0.016), (0.06, 0.022), (0.05, 0.022), (0.05, 0.016)], "metal", 16, tint=iron)
            for s in (-1, 1):
                m.box((s * 0.285 - 0.012, -0.02, 0.0162), (s * 0.285 + 0.012, 0.02, 0.0166), "rubber", plain("#050505", "rubber"), skip="b")
        m.pop()
    both(a, draw, 0)
    return a


def cat_notice() -> Asset:
    """A child's notice on a stake: a black cat in poster paint, LOST over it, the bottom strips with the number all still there. In front of it a saucer of milk that has frozen, and an old jumper folded into a box."""
    a = Asset("cat_notice")

    def draw(m: Fine, far: bool) -> None:
        m.push(roll=-3, pitch=-4)
        m.box((-0.022, -0.012, -0.15), (0.022, 0.012, 1.12), "wood_raw", (0.7, 0.58, 0.42, 0.2), skip="b")
        w, z0, z1, y = 0.23, 0.6, 1.16, -0.014
        m.box((-w - 0.02, y, z0 - 0.02), (w + 0.02, y + 0.006, z1 + 0.02), "planks", (0.6, 0.52, 0.42, 0.1))
        wave = lambda u, v: np.stack([(u - 0.5) * 2 * w, y - 0.004 - 0.012 * np.clip(np.abs(u - 0.5) * 2 - 0.7, 0, 1) * np.clip(1 - v, 0, 1) * 3, z0 + (z1 - z0) * v], -1)
        m.grid(wave, 1 if far else 6, 1 if far else 4, "paper", plain("#d4cfbf", "paper"))
        y -= 0.0062
        black, red = plain("#1a181a", "paper"), plain("#a8241e", "paper")
        blob = lambda x, z, rx, rz, col, n=10, dy=0.0: m.poly([(x + rx * np.cos(q), y - dy, z + rz * np.sin(q)) for q in np.arange(n) / n * 6.283], "paper", col)
        if far:
            m.poly([(-0.1, y, 0.75), (0.1, y, 0.75), (0.1, y, 0.95), (-0.1, y, 0.95)], "paper", black)
        else:
            write(m, "LOST", -0.155, 1.035, y, 0.09, "paper", red, 0.2, 0.75, np.random.default_rng(5))
            blob(-0.015, 0.785, 0.095, 0.055, black)
            blob(0.085, 0.86, 0.048, 0.043, black)
            for x in (0.055, 0.1):  # Ears, whiskers, four legs, a tail like a question mark.
                m.poly([(x - 0.012, y, 0.885), (x + 0.022, y, 0.885), (x + 0.005, y, 0.935)], "paper", black)
            for x in (-0.085, -0.05, 0.03, 0.06):
                m.poly([(x - 0.009, y, 0.69), (x + 0.009, y, 0.69), (x + 0.009, y, 0.79), (x - 0.009, y, 0.79)], "paper", black)
            tail = clay.smooth([(-0.1, 0.79, 0), (-0.15, 0.83, 0), (-0.155, 0.92, 0), (-0.115, 0.95, 0), (-0.1, 0.915, 0)], 14)
            m.tube([(x, y, z) for x, z, _ in tail], 0.008, "paper", 3, black, caps=False)
            for x in (0.07, 0.102):
                blob(x, 0.868, 0.0085, 0.0085, plain("#c7a02c", "paper"), 7, 0.001)
            for s in (-1, 1):
                for k in (-1, 0, 1):
                    p, q = np.array((0.087 + s * 0.012, 0.846)), np.array((0.087 + s * 0.075, 0.846 + 0.018 * k))
                    m.poly([(p[0], y - 0.001, p[1] - 0.0012), (q[0], y - 0.001, q[1] - 0.0012), (q[0], y - 0.001, q[1] + 0.0012), (p[0], y - 0.001, p[1] + 0.0012)][::s], "paper", plain("#6a645c", "paper"))
            for k in range(8):  # The strips to tear off.
                x = -w + 0.004 + k * (2 * w - 0.004) / 8
                curl = 0.012 * ((k * 5) % 3)
                pts = [(x, y + 0.004, z0 + 0.0), (x + 0.05, y + 0.004, z0 + 0.0), (x + 0.05, y - curl, z0 - 0.075), (x, y - curl, z0 - 0.075)]
                m.poly(pts[::-1], "paper", plain("#cdc8b8", "paper"))
                m.poly(pts, "paper", plain("#b9b4a4", "paper"))
                p = [(x + 0.02, 0.012), (x + 0.028, 0.06)]
                m.poly([(p[0][0], y + 0.002 - curl * 0.2, z0 - p[1][1]), (p[1][0], y + 0.002 - curl * 0.2, z0 - p[1][1]), (p[1][0], y + 0.002, z0 - p[0][1]), (p[0][0], y + 0.002, z0 - p[0][1])], "paper", plain("#4a4642", "paper"))
            for x, z in ((-w + 0.02, z1 - 0.02), (w - 0.02, z1 - 0.02), (0, z0 + 0.02)):
                m.push((x, y, z), pitch=90)
                m.lathe([(0.007, 0.0), (0.005, 0.003), (0, 0.004)], "metal", 7, tint=red)
                m.pop()
        ridge(m, line((-w - 0.02, -0.01, z1 + 0.02), (w + 0.02, -0.01, z1 + 0.02), 4 if far else 9), 0.05, 0.045, far, 2)
        m.pop()
        n = 7 if far else 16
        m.push((-0.24, -0.42, 0.012))
        m.lathe([(0.04, 0.0), (0.075, 0.014), (0.078, 0.017), (0.07, 0.014), (0.05, 0.009), (0.0, 0.008)], "ice", n, tint=plain("#bdc6cc", "ice"))
        m.poly([(0.057 * np.cos(q), 0.057 * np.sin(q), 0.0115) for q in np.arange(n) / n * 6.283], "ice", plain("#d8d8d2", "ice"))
        m.pop()
        # A box on its side with a jumper in it.
        m.push((0.3, -0.2, -0.02), yaw=-20)
        card, dark = plain("#a08058", "paper"), plain("#4e3c26", "paper")
        m.box((-0.2, -0.15, 0), (0.2, 0.17, 0.27), "paper", card, skip="fb")
        for q in ([(-0.195, 0.16, 0.012), (0.195, 0.16, 0.012), (0.195, 0.16, 0.265), (-0.195, 0.16, 0.265)], [(-0.195, -0.15, 0.012), (0.195, -0.15, 0.012), (0.195, 0.16, 0.012), (-0.195, 0.16, 0.012)], [(-0.195, 0.16, 0.265), (0.195, 0.16, 0.265), (0.195, -0.15, 0.265), (-0.195, -0.15, 0.265)],
                  [(-0.195, -0.15, 0.012), (-0.195, 0.16, 0.012), (-0.195, 0.16, 0.265), (-0.195, -0.15, 0.265)], [(0.195, 0.16, 0.012), (0.195, -0.15, 0.012), (0.195, -0.15, 0.265), (0.195, 0.16, 0.265)]):
            m.poly(q, "paper", dark)
        m.grid(lambda u, v: np.stack([(u - 0.5) * 0.37, -0.17 + 0.31 * v, 0.02 + 0.075 * np.sqrt(np.clip(1 - (2 * u - 1) ** 4, 0, 1)) * np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 3, 0, 1)) - 0.03 * np.exp(-(((u - 0.5) / 0.2) ** 2 + ((v - 0.45) / 0.25) ** 2))], -1), 4 if far else 13, 3 if far else 9, "wool", plain("#6a2f3a", "wool"))
        dusting(m, (-0.2, -0.15), (0.2, 0.17), 0.27, 0.07, far, 4)
        drift(m, (0.2, 0.16), 0.12, 0.05, far, 5, 0.3)
        m.pop()
        drift(m, 0.05, 0.16, 0.1, far, 3)
    both(a, draw)
    a.solid_box(-0.27, -0.06, 0.27, 0.06, 1.2)
    return a


def board(m: Fine, a: tuple, b: tuple, c: tuple, nu: int, mat: str, tint: tuple[float, ...], far: bool) -> None:
    """One board of a wall from corner a along b and up c, its long edges broken: where two meet there is a shadow and, above it, a line of light. The grain runs along it."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    along, up = b - a, c - a
    out = np.cross(along, up)
    out /= np.linalg.norm(out)
    tall = np.linalg.norm(up)
    e = up / tall
    r = 0.008
    rows = [(0.0, 0.0, out), (1.0, 0.0, out)] if far else [(0.0, -0.007, out - 0.9 * e), (r / tall, 0.0, out), (1 - r / tall, 0.0, out), (1.0, -0.007, out + 0.9 * e)]
    u = np.linspace(0, 1, nu + 1)
    v = np.vstack([a + u[:, None] * along + up * h + out * o for h, o, _ in rows])
    n = np.vstack([np.tile(q, (nu + 1, 1)) for _, _, q in rows])
    col = np.vstack([np.tile([*(np.array(tint[:3]) * (0.35 if o < 0 else 1.0)), tint[3]], (nu + 1, 1)) for _, o, _ in rows])
    k = nu + 1
    old = len(m.faces)
    adorn(m, v, [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(len(rows) - 1) for i in range(nu)], n, mat, col)
    shift = float(a @ (0.37, 0.91, 1.73)) % 1.6
    long = np.linalg.norm(along)
    uv = np.array([(h * tall, x * long) for h, _, _ in rows for x in u]) + shift
    base = m.count - len(v)
    for f in range(old, len(m.faces)):
        m.uvs[f] = uv[[q - base for q in m.faces[f]]]


def bus_shelter() -> Asset:
    """Where the school bus stops: three walls of boards and a roof, built by the fathers, with one bulb in a cage that has been on since the holidays began. On the bench a lunch box; on a nail one mitten;
    on the back wall the marks of who was how tall, year after year, and a drawing in chalk."""
    a = Asset("bus_shelter")
    w, d, tall = 1.25, 0.62, 2.08
    bulb = (0.0, -0.05, 1.98)

    def draw(m: Fine, far: bool) -> None:
        rng = np.random.default_rng(17)
        green, inner = (0.5, 0.62, 0.5, 0.4), (0.8, 0.74, 0.62, 0.3)
        for x in (-w, w):
            for y in (-d, d):
                (m.box if far else lambda lo, hi, *q, skip: case(m, lo, hi, 0.007, *q, skip=skip))((x - 0.045, y - 0.045, -0.2), (x + 0.045, y + 0.045, tall + (0.16 if y < 0 else 0)), "wood_raw", (0.5, 0.46, 0.4, 0.3), skip="b")
        # Boards, each with its own shade; two layers, so that light falls right on each side.
        k = 3 if far else 9
        for i in range(k):
            z0, z1 = 0.1 + (tall - 0.12) * i / k, 0.1 + (tall - 0.12) * (i + 1) / k
            t = rng.uniform(0.88, 1.12)
            c, e = (*(np.array(green[:3]) * t), 0.4), (*(np.array(inner[:3]) * t), 0.3)
            board(m, (w, d + 0.012, z0), (-w, d + 0.012, z0), (w, d + 0.012, z1), 3, "planks", c, far)
            board(m, (-w, d - 0.012, z0), (w, d - 0.012, z0), (-w, d - 0.012, z1), 2 if far else 4, "planks", e, far)
            for s in (-1, 1):
                if s < 0 and 0.95 < (z0 + z1) / 2 < 1.65:  # A window without glass, toward where the bus comes from.
                    spans = ((-d, -0.33), (0.33, d))
                else:
                    spans = ((-d, d),)
                for y0, y1 in spans:
                    q = 1 if far or len(spans) > 1 else 3
                    board(m, *(((s * (w + 0.012), y0, z0), (s * (w + 0.012), y1, z0), (s * (w + 0.012), y0, z1)) if s > 0 else ((s * (w + 0.012), y1, z0), (s * (w + 0.012), y0, z0), (s * (w + 0.012), y1, z1))), q, "planks", c, far)
                    board(m, *(((s * (w - 0.012), y1, z0), (s * (w - 0.012), y0, z0), (s * (w - 0.012), y1, z1)) if s > 0 else ((s * (w - 0.012), y0, z0), (s * (w - 0.012), y1, z0), (s * (w - 0.012), y0, z1))), q, "planks", e, far)
        # Roof: slopes back; its underside, its edge, the snow on it.
        f, b = -d - 0.28, d + 0.16
        zr = lambda y: tall + 0.02 + 0.13 * (0.5 - y / (2 * d))
        p = [(-w - 0.16, f, zr(f)), (w + 0.16, f, zr(f)), (w + 0.16, b, zr(b)), (-w - 0.16, b, zr(b))]
        panel(m, p[3], p[2], p[0], 3 if far else 9, 1 if far else 4, "planks", inner)
        up = np.array((0, 0, 0.055))
        for q0, q1 in ((p[0], p[1]), (p[1], p[2]), (p[2], p[3]), (p[3], p[0])):
            m.poly([q0, q1, tuple(np.array(q1) + up), tuple(np.array(q0) + up)], "planks", green)
        cap(m, np.array([q[:2] for q in p]), 0.0, 0.15, far, 7, 0.035, (0.0, 0.12), level=lambda q: zr(q[:, 1]) + 0.053)
        if not far:
            # Rafters under it, the frame of the window, heads of nails in pairs.
            for x in (-0.84, -0.28, 0.28, 0.84):
                e, g = np.array((x, -d - 0.2, zr(-d - 0.2) - 0.03)), np.array((x, d + 0.1, zr(d + 0.1) - 0.03))
                bar(m, tuple(e), tuple(g), 0.024, "wood_raw", (0.62, 0.56, 0.46, 0.3), far, 4)
            for lo, hi in (((-0.36, 0.93), (0.36, 0.975)), ((-0.36, 1.615), (0.36, 1.66)), ((-0.36, 0.93), (-0.315, 1.66)), ((0.315, 0.93), (0.36, 1.66))):
                case(m, (-w - 0.026, lo[0], lo[1]), (-w + 0.026, hi[0], hi[1]), 0.005, "wood_raw", (0.62, 0.7, 0.6, 0.4))
            for i in range(9):
                z = 0.1 + (tall - 0.12) * (i + 0.5) / 9
                for x in (-1.17, 1.17):
                    for o in (-0.05, 0.05) if i % 2 else (0.0,):
                        screw(m, x, z + o, d - 0.0125, 0.0055, "metal", (0.20, 0.13, 0.09, 0.4))
            for x in np.sort(rng.uniform(-w, w, 13)):
                icicle(m, (x, f - 0.005, zr(f) + 0.01), rng.uniform(0.03, 0.2), rng.uniform(0.006, 0.011), 5)
        # Bench.
        for y in (0.25, 0.44):
            slab(m, (-w + 0.03, y - 0.085, 0.42), (w - 0.03, y + 0.085, 0.455), 0.008, "planks", (0.6, 0.5, 0.38, 0.3), far)
        for x in (-0.9, 0.0, 0.9):
            (m.box if far else lambda lo, hi, *q, skip: case(m, lo, hi, 0.006, *q, skip=skip))((x - 0.03, 0.17, -0.05), (x + 0.03, 0.54, 0.42), "wood_raw", (0.5, 0.44, 0.36, 0.3), skip="bt")
        m.box((-w, -d - 0.02, -0.06), (w, d, 0.03), "planks", (0.45, 0.4, 0.34, 0.4), skip="b")
        m.snow([(-w + 0.05, -d - 0.03, 0.02), (w - 0.05, -d - 0.03, 0.02), (w - 0.05, -0.05, 0.02), (-w + 0.05, -0.05, 0.02)], 0.045, 0.01, 0.5 if far else 0.14, 0.012, 3)
        # The bulb.
        m.lathe([(0.022, -0.06), (0.022, -0.03), (0.05, -0.025), (0.05, 0.02)], "metal", 5 if far else 18, (bulb[0], bulb[1], bulb[2] + 0.12), plain("#4a4c4c", "metal"))
        m.lathe([(0.0, -0.055), (0.024, -0.045), (0.032, -0.02), (0.024, 0.01), (0.014, 0.035), (0.014, 0.06)], "lit", 6 if far else 12, bulb, (1.0, 0.5, 0.16, 0.75))
        if not far:
            for t in np.arange(5) / 5 * 6.283:
                m.tube([(bulb[0] + 0.045 * np.cos(t), bulb[1] + 0.045 * np.sin(t), bulb[2] + 0.07), (bulb[0] + 0.05 * np.cos(t), bulb[1] + 0.05 * np.sin(t), bulb[2] - 0.03), (bulb[0], bulb[1], bulb[2] - 0.085)], 0.0022, "metal", 3, plain("#5a5c5c", "metal"), caps=False)
            # Lunch box: tin, a handle, a clasp, its flask beside it.
            m.push((0.52, 0.33, 0.455), yaw=-14)
            slab(m, (-0.11, -0.05, 0.0), (0.11, 0.05, 0.16), 0.010, "car", plain("#a8281f", "car"), far)
            m.box((-0.085, -0.0515, 0.02), (0.085, -0.05, 0.14), "paper", plain("#caa93a", "paper"), skip="k")
            m.poly([(0.05 * np.cos(q), -0.053, 0.08 + 0.05 * np.sin(q)) for q in np.arange(12) / 12 * 6.283], "paper", plain("#2c5a8e", "paper"))
            m.poly([(-0.028, -0.0545, 0.05), (0.028, -0.0545, 0.05), (0.0, -0.0545, 0.122)], "paper", plain("#d4cdbc", "paper"))
            m.tube([(-0.04, 0, 0.16), (-0.036, 0, 0.19), (0.036, 0, 0.19), (0.04, 0, 0.16)], 0.006, "plastic", 6, plain("#1c1c1e"))
            m.pop()
            # The mitten on its nail.
            m.push((-0.62, d - 0.03, 1.34), roll=6)
            mitten(m, [(0, 0, 0.0), (0.003, -0.004, -0.10), (0, 0.002, -0.19)], 0.82, plain("#c9a632", "wool"), plain("#a5842a", "wool"), 1, 0.40)
            m.pop()
            # Heights, cut with a knife: three children, some years; the third one's marks stop.
            y = d - 0.0135
            pale = plain("#c9b48a", "paper")
            for c, (x, marks) in enumerate(((0.62, (0.98, 1.05, 1.13, 1.2, 1.29, 1.36)), (0.78, (1.0, 1.09, 1.17, 1.24)), (0.94, (0.97, 1.03)))):
                for zz in marks:
                    m.poly([(x - 0.035, y, zz), (x + 0.035, y, zz + 0.002), (x + 0.035, y, zz + 0.007), (x - 0.035, y, zz + 0.005)], "paper", pale)
                    m.poly([(x + 0.045, y, zz - 0.004), (x + 0.058, y, zz - 0.004), (x + 0.058, y, zz + 0.012), (x + 0.045, y, zz + 0.012)], "paper", pale)
                m.poly([(x - 0.02, y, 0.86), (x + 0.02, y, 0.86), (x + 0.02, y, 0.865 + 0.01 * c), (x - 0.02, y, 0.865 + 0.01 * c)], "paper", pale)
            # Chalk: a house, a sun, a row of people holding hands.
            chalk = plain("#cfccc4", "paper")

            def stroke(pts: list) -> None:
                m.tube([(x, y - 0.001, z) for x, z in pts], 0.0042, "paper", 3, chalk, caps=False)
            stroke([(-0.36, 0.78), (-0.36, 0.96), (-0.26, 1.06), (-0.16, 0.96), (-0.16, 0.78), (-0.36, 0.78)])
            stroke([(-0.28, 0.78), (-0.28, 0.87), (-0.23, 0.87), (-0.23, 0.78)])
            stroke([(0.31 + 0.04 * np.cos(q), 1.2 + 0.04 * np.sin(q)) for q in np.linspace(0, 6.283, 9)])
            for q in np.arange(7) / 7 * 6.283:
                stroke([(0.31 + 0.055 * np.cos(q), 1.2 + 0.055 * np.sin(q)), (0.31 + 0.085 * np.cos(q), 1.2 + 0.085 * np.sin(q))])
            for i, h in enumerate((0.21, 0.19, 0.14, 0.11, 0.08)):
                x = -0.06 + 0.1 * i
                stroke([(x + 0.018 * np.cos(q), 0.78 + h + 0.018 * np.sin(q)) for q in np.linspace(0, 6.283, 6)])
                stroke([(x, 0.76 + h), (x, 0.78 + h * 0.4), (x - 0.02, 0.78)])
                stroke([(x, 0.78 + h * 0.4), (x + 0.02, 0.78)])
                if i < 4:
                    stroke([(x, 0.78 + h * 0.75), (x + 0.05, 0.78 + h * 0.5), (x + 0.1, 0.78 + h * 0.6)])
        # The sign on the corner post: yellow, a bus.
        m.push((w + 0.42, -d + 0.02, 0))  # Clear of the roof and what lies on it.
        bar(m, (0, 0, -0.1), (0, 0, 2.75), 0.02, "metal", plain("#8a8d8e", "metal"), far, 12)
        yellow, black = plain("#c79a1c", "paint"), plain("#151515", "paint")
        r = 0.27
        for y, s in ((-0.026, 1), (-0.022, -1)):
            m.poly([(0, y, 2.5 - r), (r, y, 2.5), (0, y, 2.5 + r), (-r, y, 2.5)][::s], "paint", yellow if s > 0 else plain("#8a8d8e", "paint"))
        # Its rim throws a lamp back: the bus finds it in the dark.
        rim = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        for (x0, z0), (x1, z1) in itertools.pairwise([*rim, rim[0]]):
            m.poly([(x0 * q, -0.0268, 2.5 + z0 * q) if e == 0 else (x1 * q, -0.0268, 2.5 + z1 * q) for e, q in ((0, r - 0.010), (1, r - 0.010), (1, r - 0.030), (0, r - 0.030))], "cat_eye", plain("#d8a41c"))
        y = -0.0275
        m.poly([(-0.13, y, 2.45), (0.13, y, 2.45), (0.13, y, 2.56), (-0.13, y, 2.56)], "paint", black)
        if not far:
            for x in (-0.105, -0.05, 0.005, 0.06):
                m.poly([(x, y - 0.001, 2.505), (x + 0.04, y - 0.001, 2.505), (x + 0.04, y - 0.001, 2.545), (x, y - 0.001, 2.545)], "paint", yellow)
            for x in (-0.08, 0.08):
                m.poly([(x + 0.025 * np.cos(q), y - 0.001, 2.445 + 0.025 * np.sin(q)) for q in np.arange(9) / 9 * 6.283], "paint", black)
            for s in (-1, 1):
                ridge(m, [(s * q, -0.024, 2.5 + r - q + 0.002) for q in np.linspace(0.01, 0.2, 7)], 0.022, 0.018, far, s + 2)
        drift(m, 0.05, 0.2, 0.14, far, 3)
        m.pop()
        for x, y, rx, ry, h in ((-w - 0.12, 0.1, 0.42, 0.85, 0.24), (w + 0.12, 0.2, 0.36, 0.75, 0.18), (0, d + 0.12, 1.5, 0.36, 0.3)):
            heap(m, (x, y, -0.06), (rx, ry), h, far, int(abs(x) * 10) + 1, 0.8)
        if not far:  # One can stand in it, so it is looked at from there too.
            unseen(m, (1.4, 0.8), within=((-0.6, -0.2), (0.6, -0.2), (0.0, -0.35), (0.9, -0.3), (-0.9, -0.3)))
    both(a, draw)
    a.lamp("ceiling", (bulb[0], bulb[1], bulb[2] - 0.03), 0.5, (1.0, 0.42, 0.10), 0.03)
    a.solid_box(-w - 0.05, d - 0.05, w + 0.05, d + 0.05)
    a.solid_box(-w - 0.05, -d - 0.05, -w + 0.05, d)
    a.solid_box(w - 0.05, -d - 0.08, w + 0.05, d)
    a.solid_circle((w + 0.42, -d + 0.02), 0.05)
    a.solid_box(-w, 0.16, w, d, 0.46)
    return a


def noticeboard() -> Asset:
    """The church's board by the park: letters pushed into black felt behind a pane, a lamp over it. The last letter of the last line has fallen down inside the case."""
    a = Asset("noticeboard")

    def draw(m: Fine, far: bool) -> None:
        w, z0, z1 = 0.72, 0.82, 1.86
        wood = plain("#cdc8ba", "trim")
        for s in (-1, 1):
            slab(m, (s * (w + 0.05) - 0.05, -0.05, -0.2), (s * (w + 0.05) + 0.05, 0.05, 2.0), 0.008, "trim", wood, far)
            if not far:
                m.lathe([(0.048, 2.0), (0.058, 2.004), (0.061, 2.013), (0.056, 2.023), (0.038, 2.034), (0.031, 2.046), (0.033, 2.057), (0.042, 2.070), (0.047, 2.087), (0.045, 2.105), (0.036, 2.122), (0.020, 2.134), (0, 2.138)], "trim", 18, (s * (w + 0.05), 0, 0), wood)
            heap(m, (s * (w + 0.05), 0, 2.09 if not far else 2.0), 0.06, 0.06, far, s + 2)
        m.box((-w, -0.035, z0 - 0.02), (w, 0.05, z1 + 0.02), "trim", wood, skip="f")
        for lo, hi in (((-w, z0 - 0.02), (w, z0 + 0.045)), ((-w, z1 - 0.045), (w, z1 + 0.02)), ((-w, z0 + 0.045), (-w + 0.055, z1 - 0.045)), ((w - 0.055, z0 + 0.045), (w, z1 - 0.045))):
            m.box((lo[0], -0.06, lo[1]), (hi[0], 0.0, hi[1]), "trim", wood)
        panel(m, (-w + 0.05, -0.012, z0 + 0.04), (w - 0.05, -0.012, z0 + 0.04), (-w + 0.05, -0.012, z1 - 0.04), 2 if far else 9, 2 if far else 7, "cloth_plain", plain("#1c1a1c", "cloth_plain"))
        white = plain("#d2cec2")
        if far:
            for z, q in ((1.6, 0.5), (1.38, 0.46), (1.08, 0.4)):
                m.box((-q, -0.016, z), (q, -0.0125, z + 0.05), "plastic", tuple(v * 0.6 for v in white), skip="k")
        else:
            rng = np.random.default_rng(9)
            for k in range(15):  # The grooves of the felt.
                z = z0 + 0.08 + k * 0.062
                m.box((-w + 0.055, -0.0135, z), (w - 0.055, -0.012, z + 0.006), "cloth_plain", plain("#0c0b0c", "cloth_plain"), skip="klr")
            for text, z, tall in (("CANDLELIGHT", 1.62, 0.125), ("CHRISTMAS EVE  11", 1.42, 0.085), ("ALL ARE WELCOM", 1.13, 0.1)):
                wide = sum(tall * 0.62 * (0.35 if c in "I " else 0.55 if c == "1" else 1) + tall * 0.12 for c in text)
                write(m, text, -wide / 2 + (-0.03 if tall == 0.1 else 0), z, -0.0175, tall, "plastic", white, 0.15, 0.62, rng)
            m.push((0.37, -0.03, z0 + 0.052), roll=-62)
            write(m, "E", 0, 0, 0.0, 0.1, "plastic", white, 0.15, 0.62)
            m.pop()
            # Swan-neck lamp.
            m.tube(clay.smooth([(0, 0.04, z1 + 0.02), (0, 0.04, z1 + 0.2), (0, -0.08, z1 + 0.32), (0, -0.24, z1 + 0.27)], 18), 0.011, "metal", 10, plain("#26282a", "metal"))
        # A little roof, its snow, the lamp's shade.
        m.box((-w - 0.16, -0.13, z1 + 0.02), (w + 0.16, 0.12, z1 + 0.05), "trim", wood)
        m.snow([(-w - 0.15, -0.12, z1 + 0.05), (w + 0.15, -0.12, z1 + 0.05), (w + 0.15, 0.11, z1 + 0.05), (-w - 0.15, 0.11, z1 + 0.05)], 0.1, 0.02, 0.5 if far else 0.07, 0.012, 3)
        m.push((0, -0.26, z1 + 0.27), pitch=-32)
        m.lathe([(0.105, -0.065), (0.07, -0.02), (0.03, 0.0), (0.0, 0.004)] if far else [(0.108, -0.068), (0.105, -0.063), (0.098, -0.047), (0.084, -0.031), (0.064, -0.017), (0.042, -0.006), (0.022, -0.001), (0.018, 0.010), (0.0, 0.012)], "metal", 7 if far else 24, tint=plain("#28453a", "metal"))
        m.lathe([(0.0, -0.05), (0.095, -0.055)][::-1], "metal", 7 if far else 24, tint=plain("#d8d0bc", "metal"))
        m.lathe([(0.0, -0.085), (0.022, -0.075), (0.028, -0.05)], "lit", 6 if far else 14, tint=(1.0, 0.5, 0.16, 0.9))
        m.pop()
        heap(m, (0, -0.24, z1 + 0.28), 0.06, 0.04, far, 6)
        for s in (-1, 1):
            drift(m, 0.05, 0.24, 0.16, far, s + 4, 0.35, (s * (w + 0.05), 0, 0))
    both(a, draw)
    a.lamp("porch", (0, -0.31, 2.02), 0.22, (1.0, 0.42, 0.10), 0.03)
    a.solid_box(-0.8, -0.08, 0.8, 0.08)
    return a


FLOOR = 0.09
"""How high the workshop's floor lies over the snow."""


def workshop() -> Asset:
    """A one-car garage given over to making things, its door rolled up, the bulb on over the bench and nobody there. On two trestles a sled, one runner still bare wood, the brush across the tin; the radio on
    the shelf, every tool drawn in outline on the pegboard and one outline empty. It was his. She keeps the light on."""
    a = Asset("workshop")
    w, deep, wall, ridge_z = 1.75, 4.6, 2.35, 3.35
    lamp = (0.1, 3.5, 1.92)

    def draw(m: Fine, far: bool) -> None:
        m.push((0, 0, FLOOR))
        rng = np.random.default_rng(33)
        white, inner, dark = (0.46, 0.45, 0.42, 0.3), (0.85, 0.76, 0.62, 0.2), (0.5, 0.42, 0.34, 0.2)
        f = 1 if far else 2
        top = lambda x: wall + (ridge_z - wall) * (1 - abs(x) / w)
        # Outside: siding on the sides and the back, a gable over the door.
        panel(m, (w, 0, -0.2), (w, deep, -0.2), (w, 0, wall), 2 * f, f, "siding", white)
        panel(m, (-w, deep, -0.2), (-w, 0, -0.2), (-w, deep, wall), 2 * f, f, "siding", white)
        m.poly([(w, deep, -0.2), (-w, deep, -0.2), (-w, deep, wall), (0, deep, ridge_z), (w, deep, wall)], "siding", white)
        gw, gh = 1.36, 2.12
        for s in (-1, 1):
            x0, x1 = sorted((s * gw, s * w))
            m.poly([(x0, 0, -0.2), (x1, 0, -0.2), (x1, 0, wall), (x0, 0, wall)], "siding", white)
            m.box((x0 if s > 0 else x1 - 0.09, -0.025, -0.1), (x0 + 0.09 if s > 0 else x1, 0.09, gh + 0.09), "trim", (0.5, 0.5, 0.5, 0.1), skip="b")
            slab(m, (min(s * w, s * (w - 0.08)), -0.02, -0.1), (max(s * w, s * (w - 0.08)), 0.0, wall), 0, "trim", (0.5, 0.5, 0.5, 0.1), far)
        m.poly([(-gw, 0, gh), (gw, 0, gh), (gw, 0, wall), (-gw, 0, wall)], "siding", white)
        m.poly([(-w, 0, wall), (w, 0, wall), (0, 0, ridge_z)], "siding", white)
        m.box((-gw, -0.025, gh), (gw, 0.09, gh + 0.09), "trim", (0.5, 0.5, 0.5, 0.1), skip="lr")
        # Inside: bare studs and boards, a concrete floor. Cut up fine: the lamp's light sits on their corners.
        panel(m, (-w + 0.09, 0, 0.0), (w - 0.09, 0, 0.0), (-w + 0.09, deep - 0.09, 0.0), 3 * f, 5 * f, "concrete", (0.45, 0.43, 0.4, 0.5))
        panel(m, (-w + 0.09, 0, 0), (-w + 0.09, deep - 0.09, 0), (-w + 0.09, 0, wall), 5 * f, 3 * f, "planks", inner)
        panel(m, (w - 0.09, deep - 0.09, 0), (w - 0.09, 0, 0), (w - 0.09, deep - 0.09, wall), 5 * f, 3 * f, "planks", inner)
        panel(m, (-w + 0.09, deep - 0.09, 0), (w - 0.09, deep - 0.09, 0), (-w + 0.09, deep - 0.09, wall), 4 * f, 3 * f, "planks", inner)
        m.poly([(-w + 0.09, deep - 0.09, wall), (w - 0.09, deep - 0.09, wall), (0, deep - 0.09, ridge_z - 0.05)], "planks", inner)
        m.poly([(gw, 0.09, gh), (-gw, 0.09, gh), (-w + 0.09, 0.09, wall), (0, 0.09, ridge_z - 0.05), (w - 0.09, 0.09, wall)], "planks", dark)
        for s in (-1, 1):
            x0, x1 = sorted((s * gw, s * (w - 0.09)))
            m.poly([(x1, 0.09, 0), (x0, 0.09, 0), (x0, 0.09, wall), (x1, 0.09, wall)], "planks", dark)
            # Roof: underside, edge, shingles, snow.
            e, z = s * (w + 0.22), top(w + 0.22)
            lo, hi = np.array((e, -0.25, z)), np.array((0, -0.25, ridge_z + 0.02))
            back = np.array((0, deep + 0.45, 0))
            under = (lo, lo + back, hi) if s < 0 else (lo + back, lo, hi + back)
            panel(m, *under, 4 * f, 2 * f, "planks", dark)
            up = np.array((0, 0, 0.09))
            m.poly([tuple(q) for q in ((lo + up, hi + up, hi + back + up, lo + back + up)[:: -s])], "shingle", (0.5, 0.5, 0.5, 0.2))
            for p, q in (((lo, hi), 1), ((lo + back, hi + back), -1), ((lo + back, lo), 1)):
                c = [p[0], p[1], p[1] + up, p[0] + up]
                if (s > 0) != (q < 0):
                    c = c[::-1]
                m.poly([tuple(v) for v in c], "trim", (0.5, 0.5, 0.5, 0.1))
            snow = [lo + up, lo + back + up, hi + back + up, hi + up]
            m.snow([tuple(v) for v in (snow if s > 0 else [snow[k] for k in (1, 0, 3, 2)])], 0.15, 0.04, 0.8 if far else 0.42, 0.02, 5 + s)
            if not far:
                for y in (0.9, 1.9, 2.9, 3.8):
                    x = s * (w - 0.1)
                    m.box((min(x, x - s * 0.07), y - 0.02, 0), (max(x, x - s * 0.07), y + 0.02, wall), "wood_raw", inner, skip="bt")
        # The door, rolled back under the roof.
        for i in range(1 if far else 4):
            y0 = 0.25 + 0.55 * i
            m.box((-gw, y0, gh + 0.06), (gw, y0 + (2.2 if far else 0.53), gh + 0.1), "paint", plain("#b9b4a4", "paint"))
        if not far:
            for s in (-1, 1):
                m.tube([(s * (gw + 0.03), 0.12, 0.1), (s * (gw + 0.03), 0.12, gh - 0.2), (s * (gw + 0.03), 0.3, gh + 0.04), (s * (gw + 0.03), 2.6, gh + 0.06)], 0.014, "metal", 8, (0.45, 0.45, 0.46, 0.2))
        # The bench along the back.
        by, bz = deep - 0.62, 0.9
        slab(m, (-1.5, by, bz - 0.05), (1.5, deep - 0.1, bz), 0.008, "planks", (1.0, 0.86, 0.66, 0.3), far)
        for x in (-1.42, 0, 1.42):
            for y in (by + 0.05, deep - 0.18):
                m.box((x - 0.04, y - 0.04, 0), (x + 0.04, y + 0.04, bz - 0.05), "wood_raw", (0.55, 0.48, 0.38, 0.2), skip="bt")
        m.box((-1.45, by + 0.06, 0.24), (1.45, deep - 0.14, 0.27), "planks", (0.5, 0.42, 0.33, 0.3))
        for x, c, s in ((-1.1, "#7a5a34", 0.3), (-0.6, "#33505e", 0.22), (0.7, "#5e3a26", 0.34), (1.15, "#6a6a64", 0.24)):
            top_, wide, front = 0.27 + s * 0.8, s / 2, by + 0.1
            slab(m, (x - wide, front, 0.27), (x + wide, by + 0.36, top_ - 0.052), 0.006, "paint", plain(c, "paint"), far)
            slab(m, (x - wide - 0.003, front - 0.003, top_ - 0.05), (x + wide + 0.003, by + 0.363, top_), 0.009, "paint", plain(c, "paint"), far)
            if not far:  # a lid with two catches and a handle that has fallen over
                for e in (-0.6, 0.6):
                    slab(m, (x + e * wide - 0.011, front - 0.008, top_ - 0.075), (x + e * wide + 0.011, front - 0.001, top_ - 0.03), 0.002, "chrome", (0.42, 0.42, 0.43, 0.1), far)
                m.tube(clay.smooth([(x - 0.055, by + 0.23, top_ - 0.002), (x - 0.055, by + 0.215, top_ + 0.007), (x - 0.04, by + 0.18, top_ + 0.008), (x + 0.04, by + 0.18, top_ + 0.008), (x + 0.055, by + 0.215, top_ + 0.007), (x + 0.055, by + 0.23, top_ - 0.002)], 15), 0.0045, "metal", 7, (0.35, 0.35, 0.36, 0.1), caps=False)
        # Pegboard, the tools, their painted shadows.
        yb = deep - 0.105
        m.box((-1.05, yb, 1.12), (1.05, yb + 0.012, 1.86), "planks", (0.75, 0.68, 0.54, 0.1), skip="k")
        if not far:
            y = yb - 0.001
            shade = plain("#3a3026", "paint")

            def peg(x: float, z: float, out: float) -> None:
                """In the board, and not in the doorway four metres before it, where they all stood for a while."""
                m.push((0, y, 0))
                ht.peg(m, x, z, out)
                m.pop()

            @contextmanager
            def hung(x: float, z: float, lean: float = 0.0, out: float = 0.0) -> Iterator[None]:
                m.push((x, y - out, z), roll=lean)
                yield
                m.pop()
            with hung(-0.9, 1.775, 0.8, 0.004):
                ht.hammer(m)
            for dx in (-0.013, 0.013):
                peg(-0.9 + dx, 1.732, 0.05)
            with hung(-0.7, 1.775):  # the outline of the one that is gone, and its two pegs
                ht.shadow(m, ht.HAMMER, shade)
            for dx in (-0.013, 0.013):
                peg(-0.7 + dx, 1.732, 0.05)
            for i in range(6):  # spanners, by size
                x, long = -0.51 + 0.078 * i, 0.265 - 0.028 * i
                with hung(x, 1.79, (0.6, -0.9, 0.3, 1.2, -0.4, 0.5)[i], 0.003):
                    ht.spanner(m, long, 0.0185 - 0.0018 * i)
                peg(x, 1.79 - (0.0185 - 0.0018 * i) * 0.62, 0.022)
            with hung(0.545, 1.79, 1.5, 0.003):
                ht.saw(m, 0.47)
            peg(0.55, 1.774, 0.04)
            peg(0.2, 1.758, 0.03)
            for i, (dye, handle, shaft, cross) in enumerate((("#a82a20", 0.105, 0.13, False), ("#c79a24", 0.1, 0.1, True), ("#2c5a8e", 0.095, 0.085, False), ("#a82a20", 0.085, 0.075, True), ("#1c1c1c", 0.08, 0.055, False))):
                x = 0.7 + 0.066 * i
                with hung(x, 1.74, (0.8, -1.1, 0.4, 0.0, -0.7)[i], 0.002):
                    ht.screwdriver(m, dye, handle, shaft, cross, 1.0 - 0.05 * i)
                for dx in (-0.0085, 0.0085):  # through two wires, up to the swell of its handle
                    peg(x + dx, 1.74 - handle * 0.9, 0.028)
            with hung(0.78, 1.45, -1.0):
                ht.pliers(m, 0.19)
            peg(0.78, 1.376, 0.03)
            with hung(0.9, 1.45, 1.4):
                ht.pliers(m, 0.17, "#2c5a8e", 0.03)
            peg(0.9, 1.372, 0.03)
            with hung(0.32, 1.47, 0.6):
                ht.square(m)
            peg(0.44, 1.428, 0.026)
            for i in range(9):  # jars of screws, hung by their lids under a shelf
                m.push((-0.88 + 0.115 * i, yb - 0.075 + 0.004 * (i % 2), 1.318), yaw=37 * i)
                ht.jar(m, 1.0, ("steel", "brass", "rust")[(i * 5 + 1) % 3], ("#b0282a", "#c9a23a", "#c8c4b8")[i % 3], (0.8, 0.45, 0.95, 0.3, 0.7, 0.15, 0.6, 0.85, 0.5)[i], i + 3)
                m.pop()
            slab(m, (-0.95, yb - 0.14, 1.318), (0.2, yb, 1.337), 0.003, "planks", (0.6, 0.5, 0.38, 0.2), far)
            for x in (-0.86, 0.1):  # what carries the shelf
                m.tube(clay.smooth([(x, yb - 0.002, 1.345 + 0.09), (x, yb - 0.006, 1.342), (x, yb - 0.03, 1.3385), (x, yb - 0.125, 1.3385)], 10), 0.004, "metal", 8, (0.3, 0.3, 0.31, 0.2))
            m.push((-1.1, by, bz))
            ht.vice(m)
            m.pop()
            for x, yy, r, h, c, turn in ((-0.55, by + 0.32, 0.052, 0.12, "#a8281f", 20), (-0.415, by + 0.38, 0.043, 0.098, "#c8c0aa", 150), (-0.46, by + 0.2, 0.034, 0.075, "#28507a", 80)):
                m.push((x, yy, bz), yaw=turn)
                ht.tin(m, r, h, c, handle=(96, 84, None)[(turn // 50) % 3])
                m.pop()
            m.push((-0.24, by + 0.17, bz), yaw=-28)  # a pencil and his square of sandpaper
            m.tube([(-0.075, 0, 0.0036), (0.06, 0, 0.0036)], 0.0036, "paint", 6, plain("#b8862a", "paint"))
            m.tube([(0.06, 0, 0.0036), (0.071, 0, 0.0036), (0.074, 0, 0.0036)], [0.0036, 0.0011, 0.0002], "oak", 6, (0.7, 0.62, 0.5, 0), caps=False)
            m.pop()
            # A coffee can of brushes, handles up as they were washed and put away
            m.push((0.32, by + 0.34, bz))
            m.lathe([(0.049, 0), (0.0505, 0.001), (0.0505, 0.004), (0.049, 0.0055), *((0.049 - 0.0009 * (k % 2), 0.03 + 0.008 * k) for k in range(9)), (0.049, 0.132), (0.0505, 0.1335), (0.0505, 0.1365), (0.0488, 0.138), (0.0475, 0.1365), (0.0475, 0.02), (0.0004, 0.018)], "metal", 22, tint=(0.56, 0.55, 0.52, 0))
            for i in range(6):
                q = i * 1.05 + 0.3
                m.push((0.026 * math.cos(q), 0.026 * math.sin(q), 0.105), yaw=math.degrees(q), pitch=0, roll=0)
                m.push(yaw=(40, -20, 75, 10, -55, 30)[i])
                m.push(roll=90 + (7, -5, 9, 6, -8, 4)[i], scale=(1.0, 0.8, 0.95, 0.7, 0.85, 0.75)[i])
                ht.brush(m, (0.036, 0.022, 0.05, 0.015, 0.025, 0.018)[i], ("#c89a5a", "#8a2a24", "#b88a4a", "#2c4a6a", "#c89a5a", "#d0b070")[i], stuck=True)
                m.pop()
                m.pop()
                m.pop()
            m.pop()
        # The radio, its dial alight, its aerial out.
        m.push((0.82, by + 0.32, bz), yaw=-12)
        slab(m, (-0.17, -0.055, 0.0), (0.17, 0.055, 0.2), 0.014, "plastic", plain("#5a3420"), far)
        m.box((-0.15, -0.058, 0.025), (0.03, -0.055, 0.175), "cloth_plain", plain("#a8956a", "cloth_plain"), skip="k")
        m.box((0.05, -0.059, 0.115), (0.15, -0.055, 0.165), "lit", (1.0, 0.46, 0.12, 0.13), skip="k")
        if not far:
            for x in (0.075, 0.125):
                m.push((x, -0.055, 0.065), pitch=90)
                m.lathe([(0.0195, 0.0), (0.0192, 0.004), (0.0165, 0.0055), (0.0158, 0.0145), (0.0142, 0.016), (0.0003, 0.0156)], "plastic", 22, tint=plain("#c8b88a"))
                m.pop()
            m.box((0.098, -0.0605, 0.117), (0.1005, -0.059, 0.163), "paper", plain("#a8201a", "paper"), skip="k")
            m.tube(clay.smooth([(-0.05, 0, 0.198), (-0.052, 0, 0.215), (-0.042, 0, 0.2265), (0.042, 0, 0.2265), (0.052, 0, 0.215), (0.05, 0, 0.198)], 21), 0.0055, "plastic", 9, plain("#2a1810"))
            bar(m, (0.14, 0.03, 0.2), (0.3, 0.05, 0.62), 0.002, "metal", (0.6, 0.6, 0.62, 0), far, 4)
        m.pop()
        # The sled, bottom up on trestles: slats red, one runner red, one bare.
        m.push((-0.12, 1.75, 0), yaw=12)
        for y in (-0.42, 0.42):
            m.box((-0.42, y - 0.035, 0.56), (0.42, y + 0.035, 0.63), "wood_raw", (0.66, 0.54, 0.38, 0.2))
            for x in (-0.34, 0.34):
                for s in (-1, 1):
                    bar(m, (x, y, 0.57), (x + 0.03 * np.sign(x), y + s * 0.2, 0.0), 0.02, "wood_raw", (0.66, 0.54, 0.38, 0.2), far, 5)
        red, bare = plain("#ad241c", "car"), (0.85, 0.68, 0.46, 0.0)
        for x in np.linspace(-0.2, 0.2, 3 if far else 5):
            if far:
                slab(m, (x - 0.07, -0.6, 0.635), (x + 0.07, 0.6, 0.655), 0.004, "car", red, far)
                continue
            tip = lambda s_, x=x: [(x - 0.04 + 0.04 * (1 - math.cos(t)), 0.045 * math.sin(t) * s_ + s_ * (0.56 - 0.1 * (x / 0.2) ** 2 * (s_ < 0))) for t in np.linspace(0, math.pi, 11)]
            m.push((0, 0, 0.635), pitch=-90)  # a slat, round at both its ends, screwed down with three pairs
            ht.plate(m, [(u, -v) for u, v in [*tip(-1), *reversed(tip(1))]], 0.019, "car", red, 0.004, back=True)
            m.pop()
        for s in (-1, 1):
            p = [(s * 0.21, 0.62, 0.785), (s * 0.21, 0.2, 0.795), (s * 0.21, -0.42, 0.795), (s * 0.21, -0.62, 0.755), (s * 0.21, -0.72, 0.675), (s * 0.21, -0.715, 0.615)]
            mat, ink = ("car", red) if s < 0 else ("wood_raw", bare)
            if far:
                m.tube(p, 0.0175, mat, 4, ink)
            else:
                q = clay.smooth(p, 25)
                d = np.gradient(q, axis=0)
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                ht.loft(m, [(c, (0.0125, 0, 0), np.cross(d_, (1, 0, 0)) * 0.0195, 4) for c, d_ in zip(q, d)], mat, ink, 14)
                m.tube(q[:19] + np.cross(d[:19], (1, 0, 0)) * 0.021 * np.sign(np.cross(d[8], (1, 0, 0))[2]), 0.0045, "metal", 8, (0.5, 0.5, 0.52, 0.1))  # the steel it runs on
            for y in (-0.36, 0.0, 0.36):
                m.box((s * 0.21 - 0.014, y - 0.02, 0.655), (s * 0.21 + 0.014, y + 0.02, 0.79), mat, ink, skip="b") if far else ht.loft(m, [((s * 0.21, y, z), (0.0125, 0, 0), (0, w_, 0), 3.5) for z, w_ in ((0.654, 0.03), (0.668, 0.024), (0.7, 0.0175), (0.75, 0.0175), (0.785, 0.024))], mat, ink, 14, caps=False)
        for y in (-0.36, 0.0, 0.36):
            slab(m, (-0.225, y - 0.018, 0.655), (0.225, y + 0.018, 0.677), 0.003, "car", red, far)
            for x in () if far else np.linspace(-0.2, 0.2, 5):
                m.lathe([(0.0055, 0.0), (0.005, 0.0012), (0.0025, 0.0018), (0.0003, 0.0015)], "chrome", 10, (x, y, 0.677), (0.45, 0.4, 0.3, 0))
        m.pop()
        # On an upturned crate: the tin, the brush across it, a drip.
        m.push((0.68, 1.62, 0), yaw=-20)
        pine = (0.62, 0.5, 0.36, 0.3)
        if far:
            m.box((-0.17, -0.14, 0), (0.17, 0.14, 0.36), "wood_raw", pine, skip="b")
        else:  # boards with gaps between them, nailed to four posts
            for x in (-0.15, 0.15):
                for y in (-0.12, 0.12):
                    m.box((x - 0.013, y - 0.013, 0), (x + 0.013, y + 0.013, 0.348), "wood_raw", ht.dim(pine, 0.7), skip="b")
            for k in range(4):
                tone = ht.dim(pine, (1.0, 0.88, 1.08, 0.94)[k])
                for s in (-1, 1):
                    lo, hi = sorted((s * 0.133, s * 0.142))
                    slab(m, (-0.17, lo, 0.004 + 0.087 * k), (0.17, hi, 0.08 + 0.087 * k), 0.0018, "wood_raw", tone, far)
                    lo, hi = sorted((s * 0.163, s * 0.172))
                    slab(m, (lo, -0.133, 0.002 + 0.087 * k), (hi, 0.133, 0.078 + 0.087 * k), 0.0018, "wood_raw", ht.dim(tone, 0.94), far)
                slab(m, (-0.174, -0.142 + 0.0715 * k, 0.35), (0.174, -0.074 + 0.0715 * k, 0.36), 0.002, "wood_raw", ht.dim(tone, 1.05), far)
        if not far:
            m.push((0, 0, 0.36), yaw=30)
            ht.tin(m, 0.053, 0.112, "#8a8d8e", red, False, "#8a2a24", 78)
            m.pop()
            m.push((0.012, 0.002, 0.4735), yaw=8)
            ht.brush(m, 0.044, "#c89a5a", wet=red)
            m.pop()
            m.push((-0.105, -0.075, 0.3605), yaw=52)  # its lid, face up
            m.lathe([(0.046, 0.0), (0.0475, 0.0008), (0.0475, 0.0045), (0.043, 0.0052), (0.0425, 0.0018), (0.0004, 0.0016)], "metal", 26, tint=(0.56, 0.56, 0.57, 0))
            m.poly([(0.026 * math.cos(q) * (1 + 0.2 * math.sin(3 * q)), 0.022 * math.sin(q) * (1 + 0.2 * math.cos(2 * q)), 0.0021) for q in np.linspace(0, 2 * math.pi, 24, endpoint=False)], "car", red)
            m.pop()
            for x_, y_, r_ in ((0.1, -0.05, 0.013), (0.118, -0.03, 0.005), (0.083, -0.083, 0.0065)):  # drips
                m.lathe([(r_, 0.0), (r_ * 0.93, 0.0008), (r_ * 0.6, 0.0014), (0.0003, 0.0015)], "car", 16, (x_, y_, 0.3602), red)
        m.pop()
        # Newspaper under it all; a stool; his cap on it.
        for k, (x, y, turn) in enumerate(((-0.35, 1.5, 8), (0.1, 1.95, -14), (-0.2, 2.15, 30))):
            m.push((x, y, 0.004 + 0.003 * k), yaw=turn)
            wave = lambda u, v, k=k: np.c_[0.3 * (2 * u - 1), 0.21 * (2 * v - 1), 0.0012 + 0.0011 * np.sin(5 * u + 2 * k) * np.sin(4 * v + k) + 0.0045 * np.exp(-(((u - 0.5) / 0.02) ** 2)) + 0.012 * np.clip(u + v - 1.72, 0, 1) ** 1.3]
            # Two printed pages to a sheet, greyer than the floor they lie on: white paper would leave only its print to be seen.
            for side in (0, 1):
                nu, nv = (1, 1) if far else (10, 9)
                u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
                u0, v0, u1, v1 = prints.where("wares", "newspaper", 0.3, 0.42)
                quads = [(b * (nu + 1) + a_, b * (nu + 1) + a_ + 1, (b + 1) * (nu + 1) + a_ + 1, (b + 1) * (nu + 1) + a_) for b in range(nv) for a_ in range(nu)]
                m.add(wave((side + u) / 2, v), quads, prints.material("wares", "newspaper"), (0.36, 0.34, 0.29, 0.0), np.c_[u0 + (u1 - u0) * u, v0 + (v1 - v0) * v], smooth=True)
            m.pop()
        m.push((-0.95, 2.7, 0))
        m.lathe([(0.0, 0.6), (0.15, 0.6), (0.158, 0.606), (0.16, 0.615), (0.157, 0.6245), (0.148, 0.63), (0.12, 0.6285), (0.0, 0.625)], "oak", 7 if far else 36, tint=(0.5, 0.45, 0.4, 0.3))
        for t in np.arange(4) * 1.571 + 0.5:
            foot = np.array([0.17 * np.cos(t), 0.17 * np.sin(t), 0.0])
            leg = lambda k, foot=foot: tuple(foot * (1 - k) + np.array([foot[0] / 1.7, foot[1] / 1.7, 0.605]) * k)
            if far:
                bar(m, leg(1), leg(0), 0.014, "oak", (0.5, 0.45, 0.4, 0.3), far, 5)
            else:  # turned: slim at the foot, full where the rung goes in
                m.tube([leg(k) for k in (0, 0.02, 0.12, 0.3, 0.45, 0.7, 1)], [0.0095, 0.0115, 0.0135, 0.0165, 0.0165, 0.0145, 0.0115], "oak", 14, (0.5, 0.45, 0.4, 0.3))
                other = np.array([-foot[1], foot[0], 0.0])  # a rung to the next one, two high and two low
                k = 0.34 if round((t - 0.5) / 1.571) % 2 else 0.42
                a_, b_ = np.array(leg(k)), other * (1 - k) + np.array([other[0] / 1.7, other[1] / 1.7, 0.605]) * k
                m.tube([tuple(a_ + (b_ - a_) * e) for e in (0, 0.12, 0.5, 0.88, 1)], [0.0065, 0.008, 0.0105, 0.008, 0.0065], "oak", 10, (0.47, 0.42, 0.37, 0.3), caps=False)
        if not far:
            m.push((0.004, 0.0, 0.6265), yaw=-24)
            ht.cap(m)
            m.pop()
        m.pop()
        # The lamp: an enamel shade on a cord.
        bar(m, (lamp[0], lamp[1], lamp[2] + 0.12), (lamp[0], lamp[1], top(0.1) - 0.05), 0.004, "rubber", plain("#1a1a1a", "rubber"), far, 9)
        n = 8 if far else 40
        shade_ = [(0.18, 0.0), (0.05, 0.09), (0.03, 0.14), (0.0, 0.145)] if far else [(0.18, -0.004), (0.182, 0.0), (0.178, 0.006), (0.16, 0.027), (0.128, 0.052), (0.085, 0.072), (0.052, 0.084), (0.041, 0.096), (0.036, 0.118), (0.031, 0.136), (0.02, 0.144), (0.0, 0.146)]
        m.lathe(shade_, "metal", n, lamp, plain("#2a4a38", "metal"))
        m.lathe([(r * 0.97, z - 0.002) for r, z in shade_[: 2 if far else 7]][::-1], "metal", n, lamp, plain("#d8d4c6", "metal"))
        if far:
            m.lathe([(0.0, -0.035), (0.026, -0.02), (0.032, 0.01), (0.018, 0.05)], "lit", 6, lamp, (1.0, 0.5, 0.16, 0.95))
        else:
            m.push((lamp[0], lamp[1], lamp[2] + 0.076))
            ht.bulb(m)
            m.pop()
        # Snow blown in over the sill.
        m.snow([(-gw + 0.02, -0.1, 0.0), (gw - 0.02, -0.1, 0.0), (gw - 0.02, 0.42, 0.0), (-gw + 0.02, 0.42, 0.0)], 0.035, 0.01, 0.7 if far else 0.22, 0.015, 2)
        for s in (-1, 1):
            heap(m, (s * (w + 0.33), deep / 2, -0.2), (0.32, deep / 2 + 0.2), 0.42, far, s + 5, 0.6)
        # The slab it stands on, and a tongue of snow up to the sill.
        m.box((-w - 0.02, -0.06, -0.35), (w + 0.02, deep + 0.02, -0.004), "concrete", (0.5, 0.5, 0.5, 0.4), skip="b")
        heap(m, (0, -0.42, -FLOOR - 0.06), (1.5, 0.5), FLOOR + 0.045, far, 9, 0.7)
        m.pop()
        del rng
    both(a, draw)
    a.lamp("ceiling", (lamp[0], lamp[1], lamp[2] - 0.05 + FLOOR), 1.3, (1.0, 0.42, 0.10), 0.04)
    a.solid_box(-w - 0.05, -0.05, -w + 0.12, deep)
    a.solid_box(w - 0.12, -0.05, w + 0.05, deep)
    a.solid_box(-w, deep - 0.7, w, deep + 0.05)
    gw = 1.36
    a.solid_box(-w, -0.05, -gw, 0.12)
    a.solid_box(gw, -0.05, w, 0.12)
    a.solid_box(-0.6, 1.05, 0.88, 2.45, 0.85)
    a.solid_circle((-0.95, 2.7), 0.18, 0.7)
    a.sound("music", (0.82, 4.2, 1.0))
    return a



ASSETS: list[Callable[[], Asset]] = [news_tube, trash_bags, manhole, cat_notice, bus_shelter, noticeboard, workshop]

