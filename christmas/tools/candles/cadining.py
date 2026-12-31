"""The dining room: nobody has dined here for years. The table is a post office for the letters of old pupils: a heap that has come, a box that is done, and along the far edge thirteen bundles in ribbon, five, five and three. Two chairs, both on one
side of it, facing the street. On the wall the world, threads from everywhere to one brass pin; thirteen of the threads are red, and go nowhere. Under it an apple of every sort from the garden, thirteen of them.
Half done: her answer, stopped in the middle of a line."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import prints
from cabooks import lying
from calibrary import continent
from caplan import CEIL, X1, Y0, D
from casecret import pen
from casmall import (
    BLUE_,
    CREAM_,
    INK,
    IVORY,
    LACE,
    MANILA,
    PAGE,
    PENCIL,
    cloth_panel,
    envelope,
    hers,
)
from cawalls import BRASS, BRASS_C
from gkitchen import bend, flatwise, loops, oblong
from kit import Asset, Mesh, Tint, srgb
from living import woven
from prints import framed, hang
from small import LETTERS, aimed, cable, flatly, pad, pencil, plugged
from things import (
    at,
    candle,
    chair,
    dim,
    glow,
    grained,
    lean,
    level,
    patch,
    quad,
    rounded,
)
from walls import on, outlet, switch

Rng = np.random.Generator
TABLE = (4.10, 1.72, 0.745)
"""Middle of its top. They sit at its far side and look toward the street."""
LONG, WIDE = 2.10, 1.00
BOARD = (2.80, 5.02, 3.50, 0.90)
"""The sideboard: from, to, its front, its height."""
MAP = (4.45, 1.695, 2.36, 1.18)
"""The world: its middle, its width and height."""
RUG = 0.0098
WALNUT: Tint = (0.60, 0.53, 0.48, 0.10)
CHERRY: Tint = (0.78, 0.60, 0.48, 0.12)
TAPE = srgb("#8a3a30", "cloth_plain")
THREADRED = srgb("#b01c18", "cloth_plain")


def dining(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    windows(a)
    rug(p)
    table(a)
    seats(a)
    sideboard(a)
    world(p)
    bench(a)
    years(a)
    walls_(a)
    woven(p, first)


# --- Windows, seen from the street as those of the library are
def windows(a: Asset) -> None:
    """The library's lace and the library's candles, by fewer triangles: nobody stands as close to these."""
    p = a.near
    for k, x in enumerate((2.75, 5.25)):
        half, tied, z0, z1 = 0.46, 1.18, 0.60, 2.27
        w = half + 0.12
        with on(p, "S", x, Y0), at(p, (0, -0.075, 0)):
            for s in (-1, 1):
                b = (-w, 0.02) if s < 0 else (-0.02, w)
                cloth_panel(p, *b, z0, z1 - 0.035, "curtain", LACE, tied=tied, tie_to=s * (half + 0.075), seed=2 * (11 + k) + (s > 0), full=1.45, fold=0.118, mm=4.0, cell=0.085)
                c = np.linspace(0, 2 * math.pi, 13)
                p.tube(np.c_[s * (half + 0.075) + 0.056 * np.cos(c), -0.026 + 0.036 * np.sin(c), tied - 0.006 + 0.010 * np.cos(c) * -s], 0.0055, "cloth_plain", 5, srgb("#d8ccb0", "cloth_plain"), caps=False)
                with aimed(p, (s * (w + 0.03), 0, z1), (s, 0, 0)):
                    p.lathe([(0.0105, 0), (0.0110, 0.009), (0.0175, 0.022), (0.0120, 0.034), (0.0004, 0.037)], "walnut", 10, tint=(0.5, 0.42, 0.4, 0.1))
                p.tube([(s * w, 0.073, z1 - 0.012), (s * w, 0.002, z1 - 0.010)], 0.0055, "metal", 6, BRASS, caps=False)
            p.tube([(-w - 0.03, 0, z1), (w + 0.03, 0, z1)], 0.0105, "walnut", 10, (0.5, 0.42, 0.4, 0.1), caps=False)
        s = 1 if k else -1  # each flex to its own side
        outlet(p, "S", x + s * 0.55, Y0, 0.36)
        with on(p, "S", x + s * 0.55, Y0, 0.36):
            p.box((-0.0125, -0.030, -0.034), (0.0125, -0.006, -0.010), "plastic", srgb("#d8cfb8", "plastic"), skip="k")
        with at(p, (x, Y0 - 0.023, 0.623)):
            p.lathe([(0.037, 0.0), (0.0375, 0.004), (0.026, 0.0115), (0.0145, 0.022), (0.0112, 0.036), (0.0112, 0.128), (0.0132, 0.140), (0.0125, 0.158), (0.0105, 0.172), (0.0004, 0.1725)], "plastic", 16, tint=IVORY)
            p.tube([(0.0098, 0.0064, 0.152), (0.0106, 0.0068, 0.128), (0.0096, 0.0062, 0.108)], [0.002, 0.0026, 0.0014], "plastic", 5, IVORY, caps=False)
            a.bulb("candle", "white", (0, 0, 0.170), (0, 0, 1), string=173 + k)
        cable(p, [(x + s * 0.035, Y0 - 0.023, 0.629), (x + s * 0.18, Y0 - 0.02, 0.628), (x + s * 0.40, Y0 + 0.045, 0.632), (x + s * 0.475, Y0 + 0.072, 0.60), (x + s * 0.50, Y0 + 0.03, 0.40), (x + s * 0.55, Y0 + 0.032, 0.330)], 0.0021, srgb("#d8cfb8", "plastic"), 4, 2)


# --- The floor
def rug(p: Mesh) -> None:
    """Braided out of forty years of coats, sewn round and round: his greys, her blues, a red one that was the school's curtain. Flat where chairs are pushed."""
    dyes = ("#4a4640", "#6a3a32", "#56616a", "#8a7a5c", "#3a4450", "#7a4238", "#9a8a68", "#4e5a48", "#5a544c", "#7a3a30", "#6a747c", "#a89a78", "#3e4a56", "#80503c", "#8c8468", "#50483f", "#7a3a30")
    rx, ry, k = 1.72, 1.20, len(dyes)
    flat_ = rx - ry
    x0, y0 = TABLE[0], TABLE[1] + 0.12
    w = ry / k
    rng = np.random.default_rng(40)
    v, faces, tints = [], [], []
    for i, dye in enumerate(dyes):
        r = ry - w * i
        round_ = 2 * math.pi * (r - w / 2)
        n = 2 * max(8, round((round_ + 4 * flat_) / 0.38))
        s = np.arange(n) / n
        base = len(v)
        for j, (q, z) in enumerate(((r, 0.0012 if i == 0 else 0.0052), (r - w * 0.5, RUG), (max(r - w, 0.002), 0.0052))):
            on_way = (s + (0.5 / n if j == 1 else 0.0)) * (round_ + 4 * flat_)  # the strands cross: the ridge is set half a stitch on
            for u in on_way % (round_ + 4 * flat_):
                half = round_ / 2
                if u < 2 * flat_:
                    c = (-flat_ + u, -q)
                elif u < 2 * flat_ + half:
                    t = (u - 2 * flat_) / half * math.pi - math.pi / 2
                    c = (flat_ + q * math.cos(t), q * math.sin(t))
                elif u < 4 * flat_ + half:
                    c = (flat_ - (u - 2 * flat_ - half), q)
                else:
                    t = (u - 4 * flat_ - half) / half * math.pi + math.pi / 2
                    c = (-flat_ + q * math.cos(t), q * math.sin(t))
                v.append((x0 + c[0], y0 + c[1], z))
        t0 = srgb(dye, "wool")
        mixed = tuple(0.68 * u + 0.32 * w_ for u, w_ in zip(t0, srgb(dyes[(i + 5) % k], "wool"), strict=True))
        for j in range(2):
            for m in range(n):
                e = (m + 1) % n
                faces.append((base + j * n + m, base + j * n + e, base + (j + 1) * n + e, base + (j + 1) * n + m))
                tints.append(dim(mixed if (m + j) % 3 == 0 else t0, float(rng.uniform(0.90, 1.06)) * (0.94 if j else 1.03)))
    patch(p, np.array(v), faces, "wool", tints, smooth=True)


# --- The table
def table(a: Asset) -> None:
    p = a.near
    x, y, h = TABLE
    first = len(p.faces)
    with at(p, (x, y, RUG)):
        z = h - RUG
        ring = lambda g, u, r=0.035: flatwise(oblong(-LONG / 2 + g, -WIDE / 2 + g, LONG / 2 - g, WIDE / 2 - g, max(r - g, 0.004), 3), u)
        loops(p, [ring(0.030, z - 0.034), ring(0.004, z - 0.030), ring(0.0, z - 0.020), ring(0.0015, z - 0.008), ring(0.006, z - 0.002), ring(0.013, z)], "walnut", [dim(CHERRY, q) for q in (0.85, 0.95, 1.15, 1.45, 1.35, 1.0)])
        xs, ys = np.linspace(-LONG / 2 + 0.013, LONG / 2 - 0.013, 13), np.linspace(-WIDE / 2 + 0.013, WIDE / 2 - 0.013, 6)
        g = np.array([(u, w, z) for w in ys for u in xs])
        # Rubbed pale by two pairs of elbows
        worn = sum(np.exp(-(((g[:, 0] - c) / 0.24) ** 2 + ((g[:, 1] - 0.42) / 0.16) ** 2)) for c in (-0.45, 0.45))
        p.add(g, [(j * 13 + i, j * 13 + i + 1, (j + 1) * 13 + i + 1, (j + 1) * 13 + i) for j in range(5) for i in range(12)], "walnut", np.c_[np.outer(1 + 0.22 * worn, CHERRY[:3]), 0.12 - 0.08 * np.clip(worn, 0, 1)])
        p.box((-LONG / 2 + 0.075, -WIDE / 2 + 0.065, z - 0.125), (LONG / 2 - 0.075, WIDE / 2 - 0.065, z - 0.032), "walnut", dim(CHERRY, 0.9), skip="bt")
        for u in (-0.45, 0.45):  # a drawer each
            p.bevel_box((u - 0.20, WIDE / 2 - 0.068, z - 0.117), (u + 0.20, WIDE / 2 - 0.058, z - 0.045), 0.003, "walnut", dim(CHERRY, 0.98))
            with aimed(p, (u, WIDE / 2 - 0.058, z - 0.081), (0, 1, 0)):
                p.lathe(lean(rounded([(0.007, 0.0), (0.006, 0.006), (0.013, 0.014), (0.012, 0.021), (0.0004, 0.024)], 2)), "walnut", 12, tint=dim(CHERRY, 0.8))
        k = z - 0.034
        leg = lean(rounded([(0.018, 0.0), (0.024, 0.02), (0.017, 0.05), (0.024, 0.08), (0.031, 0.22), (0.034, 0.36), (0.022, 0.44), (0.033, 0.465), (0.022, 0.49), (0.036, 0.52)], 2), 0.0018)
        for sx in (-1, 1):
            for sy in (-1, 1):
                c = (sx * (LONG / 2 - 0.105), sy * (WIDE / 2 - 0.095))
                p.lathe(leg, "walnut", 10, (*c, 0), dim(CHERRY, 0.92))
                p.bevel_box((c[0] - 0.037, c[1] - 0.037, 0.52), (c[0] + 0.037, c[1] + 0.037, k), 0.005, "walnut", dim(CHERRY, 0.95))
        grained(p, first)
        a.solid_box(-LONG / 2, -WIDE / 2, LONG / 2, WIDE / 2, h)
    with at(p, (x, y, h), 180):  # as they see it: x to their right, y away from them
        bundles(p)
        heap(p)
        her_place(p)
        his_place(p)
        done(p)
        tea(a)
        with at(p, (-0.47, 0.245, 0)):
            chamberstick(a)


def ribbon(p: Mesh, w: float, d: float, z: float, seed: int) -> None:
    """Red tape round what is w by d and z high, tied on top in a flat bow. As it lies: x across, y up the envelope."""
    e, t = 0.0045, 0.0009
    for u, long, turn in ((w * 0.08, d / 2 + t, False), (0.0, w / 2 + t, True)):
        way = [(-long, 0.0), (-long, z + t * (1 + turn)), (long, z + t * (1 + turn)), (long, 0.0)]
        v = np.array([((c, u + s, zz) if turn else (u + s, c, zz)) for c, zz in way for s in (-e, e)])
        p.add(v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)[:: -1 if turn else 1] for i in range(3)], "cloth_plain", TAPE)
    rng = np.random.default_rng(seed)
    with at(p, (w * 0.08, 0, z + 2.2 * t), float(rng.uniform(-28, 28))):
        for s in (-1, 1):  # half a bow: the tail runs into the knot, the loop out of it, over itself and back
            long = float(rng.uniform(0.030, 0.045))
            q = [(long, 0.0005, -0.017, 0.0044), (long * 0.6, 0.0010, -0.007, 0.0036), (0.0, 0.0030, 0.0, 0.0024), (0.012, 0.0066, 0.004, 0.0042), (0.026, 0.0056, 0.008, 0.0050), (0.030, 0.0030, 0.0085, 0.0046), (0.020, 0.0016, 0.005, 0.0040)]
            v = np.array([(s * x, (s * m if i > 1 else m) + k * half, h) for i, (x, h, m, half) in enumerate(q) for k in (-1, 1)])
            p.add(v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)[:: (-s if i > 1 else s)] for i in range(6)], "cloth_plain", TAPE, smooth=True)
        p.box((-0.0045, -0.004, 0.0004), (0.0045, 0.004, 0.0052), "cloth_plain", dim(TAPE, 1.05), skip="b")


def lettered(p: Mesh, text: str, x: float, z: float, tall: float, tint: Tint, y: float = -0.0008, pen: float = 0.09, seed: int = 0, middle: bool = False, mat: str = "paper") -> None:
    """His capitals and figures, as small.write has them, but each stroke of the pencil one ribbon from end to end: hundreds of loose scraps are dear in the picture that holds the light."""
    k, rng = tall / 6, np.random.default_rng(seed)
    step = 5.6 * k
    if middle:
        x -= step * len(text) / 2 - 0.8 * k
    v, f = [], []
    for ch in text.upper():
        dz = 0.02 * tall * float(rng.uniform(-1, 1))
        for line in LETTERS.get(ch, ()):
            q = np.array([(x + a * k, z + b * k + dz) for a, b in line])
            d = np.diff(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            m = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 0.35)
            n = np.c_[-m[:, 1], m[:, 0]] * pen * tall / 2
            b, y = len(v), y - 0.00004
            v += [(a, y, c) for a, c in q - n] + [(a, y, c) for a, c in q + n]
            f += [(b + i, b + i + 1, b + len(q) + i + 1, b + len(q) + i) for i in range(len(q) - 1)]
        x += step * (0.62 if ch in "I' .!1" else 1)
    if v:
        p.add(np.array(v), f, mat, tint)


MANY = (5, 3, 5, 4, 1, 3, 6, 3, 4, 6, 5, 4, 7)
"""How many letters lie in each of the thirteen, in the order in which one goes round the street. No stamps on them: nobody had far to go. The fifth is one envelope, and there is no name on it."""


def bundles(p: Mesh) -> None:
    rng = np.random.default_rng(13)
    k = 0
    for row, n in enumerate((5, 5, 3)):
        for i in range(n):
            w, d, m = 0.152, 0.104, MANY[k]
            with at(p, (-0.235 + 0.187 * i, 0.420 - 0.132 * row, 0), float(rng.normal(0, 1.1))):
                # One skin up the sides of the whole pile: out at the edge of a letter, in between two
                z, rings, dyes = 0.0004, [], []
                for j in range(m):
                    t = float(rng.uniform(0.0044, 0.0078)) if m > 1 else 0.0024
                    u, e, g = float(rng.normal(0, 0.0014)), float(rng.normal(0, 0.0012)), float(rng.uniform(0.0, 0.0025))
                    c = dim((PAGE, CREAM_, PAGE, BLUE_)[int(rng.integers(4))], float(rng.uniform(0.9, 1.03)))
                    box = lambda q, zz, u=u, e=e, w=w, d=d: [(u - w / 2 + q, e - d / 2 + q, zz), (u + w / 2 - q, e - d / 2 + q, zz), (u + w / 2 - q, e + d / 2 - q, zz), (u - w / 2 + q, e + d / 2 - q, zz)]
                    rings += [box(g, z), box(g, z + t * 0.80)] if j == m - 1 else [box(g, z + t * 0.4)]
                    dyes += [dim(c, 0.55 if m > 1 and j == m - 1 else 1.0), c][-1 if j < m - 1 else 0 :]
                    z += t
                    if j < m - 1:
                        rings.append(box(g + 0.0022, z))
                        dyes.append(dim(c, 0.45))
                loops(p, [np.array(q) for q in rings], "trim", dyes, smooth=False, cap=True)
                z = rings[-1][0][2]
                if m > 1:  # a name, no more
                    with flatly(p, 0, 0, z):
                        scrawled(p, -0.052, -0.004, 0.018, 1, 0.01, rng)
                ribbon(p, w, d, z, k)
            k += 1


def chevrons(p: Mesh, w: float, h: float, y: float) -> None:
    """Red and blue round an envelope that came by air: four strips, each in one piece."""
    red, blue, bare, b = srgb("#a8322c", "paper"), srgb("#2c4a86", "paper"), srgb("#c8ccd0", "paper"), 0.0055
    for x0, z0, x1, z1, along in ((-w / 2, h / 2 - b, w / 2, h / 2, True), (-w / 2, -h / 2, w / 2, -h / 2 + b, True), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b, False), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b, False)):
        n = 2 * round((x1 - x0 if along else z1 - z0) / 0.017)
        s = np.linspace(0, 1, n + 1)
        lean_ = 0.004 * np.sin(s * math.pi) ** 0.2 * (s > 0) * (s < 1)
        lo = np.c_[x0 + (x1 - x0) * s, np.full(n + 1, y), np.full(n + 1, z0)] if along else np.c_[np.full(n + 1, x1), np.full(n + 1, y), z0 + (z1 - z0) * s]
        hi = np.c_[x0 + (x1 - x0) * s + lean_, np.full(n + 1, y), np.full(n + 1, z1)] if along else np.c_[np.full(n + 1, x0), np.full(n + 1, y), z0 + (z1 - z0) * s + lean_]
        patch(p, np.vstack([lo, hi]), [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "paper", [(red, bare, blue, bare)[i % 4] for i in range(n)], smooth=False)


STAMPS = ("lighthouse", "ducks", "bridge", "ship", "barn", "snow", "fruit", "autumn", "flowers", "botanical")


def posted(p: Mesh, w: float, h: float, rng: Rng, y: float, air: bool, n: int = 1) -> None:
    """The face of an envelope that has come a long way: an address, stamps, a postmark's waves over them."""
    scrawled(p, -w * 0.14, w * 0.26, 0.0, 3, 0.013, rng, (INK, srgb("#2a2826", "paper"), srgb("#4a2a5a", "paper"))[int(rng.integers(3))])
    if air:
        chevrons(p, w, h, y - 0.0003)
    for i in range(n):
        name = STAMPS[int(rng.integers(len(STAMPS)))]
        a, c = (0.028, 0.021) if prints.PRINTS[name].aspect > 1 else (0.020, 0.026)
        with at(p, (w / 2 - 0.022 - 0.030 * i, y - 0.0005, h / 2 - 0.022)):
            quad(p, -a / 2 - 0.0015, -c / 2 - 0.0015, a / 2 + 0.0015, c / 2 + 0.0015, "trim", dim(PAGE, 1.05))
            hang(p, "prints", name, a, c, -0.0003)


def scrawled(p: Mesh, x0: float, x1: float, z: float, n: int, step: float, rng: Rng, tint: Tint = INK) -> None:
    """Handwriting too small to be read, for what one bends over. A line is one ribbon from its first word to its last; between two words it is thinner than a hair, and not seen."""
    for k in range(n):
        x = x0 + (0.012 if k == 0 and n > 3 else 0)
        end = x1 - float(rng.uniform(0, 0.12 if k < n - 1 else 0.4)) * (x1 - x0)
        u, up, half = [], [], []
        while x < end - 0.004:
            w = min(float(rng.choice((0.006, 0.011, 0.016, 0.021))), end - x)
            m = max(2, round(w / 0.0060))
            tall = rng.random(m + 1) < 0.18
            u += [x, *np.linspace(x + 0.0003, x + w - 0.0003, m + 1), x + w]
            up += [0.0, *(np.where(np.arange(m + 1) % 2, 1.0, -1.0) * 0.0009 * rng.uniform(0.6, 1.3, m + 1) + tall * 0.0014), 0.0]
            half += [0.00002, *([0.00045] * (m + 1)), 0.00002]
            x += w + 0.0036
        q, h, b = np.array(u), z - k * step + np.array(up), np.array(half)
        c = len(q)
        p.add(np.vstack([np.c_[q, np.full(c, -0.0005), h - b], np.c_[q, np.full(c, -0.0005), h + b]]), [(i, i + 1, c + i + 1, c + i) for i in range(c - 1)], "paper", tint)


def heap(p: Mesh) -> None:
    """What has come, from everywhere, and what is in it: laid down as it was read, each on whatever lay there before."""
    rng = np.random.default_rng(1996)
    cell, half = 0.01, 0.30
    n = int(2 * half / cell)
    high = np.zeros((n, n))
    gx, gy = np.meshgrid(-half + cell * (np.arange(n) + 0.5), -half + cell * (np.arange(n) + 0.5))
    with at(p, (-0.805, 0.13, 0)):
        for k in range(21):
            open_ = k % 3 == 1
            w, d = ((0.150, 0.205) if k % 2 else (0.140, 0.190)) if open_ else ((0.165, 0.110), (0.185, 0.098), (0.150, 0.105))[int(rng.integers(3))]
            q = 2 * math.pi * float(rng.random())
            r = 0.085 * math.sqrt(float(rng.random())) * (1.25 - k / 36)
            x, y, yaw = r * math.cos(q) * 1.05, r * math.sin(q) * 2.0, float(rng.normal(0, 24))
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            if abs(x) + (abs(c) * w + abs(s) * d) / 2 > 0.215:
                x = math.copysign(0.215 - (abs(c) * w + abs(s) * d) / 2, x)
            u, m = (gx - x) * c + (gy - y) * s, -(gx - x) * s + (gy - y) * c
            under = (np.abs(u) < w / 2) & (np.abs(m) < d / 2)
            t = 0.0012 if open_ else float(rng.uniform(0.0016, 0.0042))
            # It lies on the highest that is under it, and leans on the next: a plane through what is there, lifted until nothing pokes out
            a_ = np.c_[u[under], m[under], np.ones(under.sum())]
            h = high[under]
            plane = np.linalg.lstsq(a_, h, rcond=None)[0]
            plane[:2] = np.clip(plane[:2], -0.09, 0.09)
            plane[2] += (h - a_ @ plane).max() + 0.0002
            high[under] = a_ @ plane + t
            tint = dim((PAGE, CREAM_, BLUE_, PAGE)[int(rng.integers(4))], float(rng.uniform(0.92, 1.04)))
            with at(p, (x, y, float(plane[2])), yaw), at(p, pitch=math.degrees(math.atan(plane[1])), roll=-math.degrees(math.atan(plane[0]))):
                p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, t), "trim", tint)
                if k < 13:
                    continue  # nobody will ever see its face
                with flatly(p, 0, 0, t):
                    if open_:
                        quad(p, -w / 2, -d / 6 - 0.0006, w / 2, -d / 6 + 0.0006, "trim", dim(tint, 0.8), -0.0003)
                        scrawled(p, -w * 0.41, w * 0.41, d / 2 - 0.024, 9, 0.0160, rng, (INK, srgb("#2a2826", "paper"), srgb("#4a2a5a", "paper"))[k % 3 if k % 4 else 1])
                    else:
                        posted(p, w, d, rng, 0.0, k == 20, 1 + (k % 5 == 0))


ANSWER = ("and it is snowing again. You asked about the", "apples: the Baldwin did")


def her_place(p: Mesh) -> None:
    """A blotter with leather corners; on it the second sheet of an answer, which stops in the middle of a line. The pen is uncapped beside it."""
    with at(p, (-0.41, -0.285, 0), 3):
        p.bevel_box((-0.235, -0.165, 0), (0.235, 0.165, 0.004), 0.0015, "paper", srgb("#3c5446", "paper"))
        skin = srgb("#5a2a20", "paper")
        for sx in (-1, 1):
            for sy in (-1, 1):
                q = [(sx * 0.2362, sy * 0.1662, 0.0052), (sx * 0.165, sy * 0.1662, 0.0052), (sx * 0.2362, sy * 0.095, 0.0052)]
                p.poly(q if sx * sy > 0 else q[::-1], "paper", skin)
                p.poly([(q[1][0], q[1][1], 0), (q[0][0], q[0][1], 0), q[0], q[1]][:: 1 if sx * sy > 0 else -1], "paper", skin)
                p.poly([(q[0][0], q[0][1], 0), (q[2][0], q[2][1], 0), q[2], q[0]][:: 1 if sx * sy > 0 else -1], "paper", skin)
        rng = np.random.default_rng(3)
        blot = [(0.17 + 0.012 * math.cos(q) * u, 0.05 + 0.010 * math.sin(q) * u, 0.0044) for q, u in zip(np.arange(7) / 7 * 2 * math.pi, rng.uniform(0.7, 1.2, 7), strict=True)]
        p.poly(blot, "paper", srgb("#26324a", "paper"))
        w, d = 0.185, 0.235
        with at(p, (-0.062, 0.004, 0.0046), 2):  # the first sheet, written full, looks out from under it
            level(p, -w / 2, -d / 2, w / 2, d / 2, 0, "trim", dim(PAGE, 0.94))
            with flatly(p, 0, 0, 0):
                scrawled(p, -w * 0.45, -w * 0.20, d / 2 - 0.022, 12, 0.0170, rng)
        with at(p, (-0.012, -0.004, 0.0058), -4):
            v = [(x, y, 0.0004 + 0.010 * max(0, (x - 0.03) / 0.055) ** 2 * max(0, (y + 0.02) / 0.13) ** 2) for y in np.linspace(-d / 2, d / 2, 6) for x in np.linspace(-w / 2, w / 2, 6)]
            p.add(np.array(v), [(j * 6 + i, j * 6 + i + 1, j * 6 + 7 + i, j * 6 + 6 + i) for j in range(5) for i in range(5)], "trim", dim(PAGE, 1.06), smooth=True)
            with flatly(p, 0, 0, 0.0006):
                hers(p, "2", 0.0, d / 2 - 0.019, 0.0060, -0.0002, 5, middle=True)
                for k, text in enumerate(ANSWER):
                    hers(p, text, -w * 0.43, d / 2 - 0.040 - 0.0135 * k, 0.0067, -0.0002 - 0.0002 * k, k, pen=0.10)
        with at(p, (0.150, -0.050, 0.0105), 62):
            pen(p)
    with at(p, (-0.115, -0.150, 0)):
        inkwell(p)
    with at(p, (-0.128, -0.315, 0.0066), 98), aimed(p, (0, 0, 0), (1, 0, 0)):  # the cap
        p.lathe(lean([(0.0066, 0.0), (0.0066, 0.010), (0.0064, 0.045), (0.0050, 0.056), (0.0004, 0.059)], 0.0002), "car", 14, tint=srgb("#16171c", "car"))
        p.lathe([(0.0069, 0.002), (0.0069, 0.006)], "chrome", 14, tint=BRASS_C)
        p.tube([(0.0, 0.0066, 0.052), (0.0, 0.0086, 0.046), (0.0, 0.0078, 0.018)], [0.0011, 0.0011, 0.0016], "chrome", 6, BRASS_C)


def inkwell(p: Mesh) -> None:
    """A square bottle, two thirds full, its lid beside it, upside down so as not to mark the wood."""
    o = lambda g, z, r=0.006: flatwise(oblong(-0.026 + g, -0.026 + g, 0.026 - g, 0.026 - g, r, 2), z)
    dark = srgb("#141a30", "glaze")
    loops(p, [o(0.0025, 0.0022), o(0.0025, 0.026)], "glaze", dark, cap=True)
    if p.through is not None:
        p.through.frames.append(p.frames[-1])
        loops(p.through, [o(0.001, 0.0), o(0.0, 0.002), o(0.0, 0.036), o(0.004, 0.041), o(0.012, 0.043, 0.012), o(0.012, 0.050, 0.012)], "glass_dark")
        p.through.frames.pop()
    q = np.linspace(0, 2 * math.pi, 17)
    p.tube(np.c_[0.0142 * np.cos(q), 0.0142 * np.sin(q), np.full(17, 0.050)], 0.0010, "chrome", 5, (0.5, 0.5, 0.5, 0), caps=False)
    quad(p, -0.017, 0.008, 0.017, 0.028, "trim", PAGE, -0.0264)
    hers(p, "blue", 0, 0.014, 0.008, -0.0270, 4, middle=True)
    with at(p, (0.050, -0.030, 0)):
        p.lathe([(0.0160, 0.0), (0.0166, 0.002), (0.0166, 0.011), (0.0150, 0.0118), (0.0142, 0.003), (0.0004, 0.0028)], "plastic", 18, tint=srgb("#1a1a1c", "plastic"))


def his_place(p: Mesh) -> None:
    """He does the stamps. A sheet of them, half gone; a wet sponge in a dish; the glass lying over a stamp that has come from far; his tally; a second pen, capped."""
    rng = np.random.default_rng(53)
    with at(p, (0.40, -0.30, 0), -4):
        with flatly(p, 0, 0, 0.0009):
            sheet_ = "stamps" if "stamps" in prints.SHEETS["wares"] else None
            if sheet_:
                quad(p, -0.103, -0.079, 0.103, 0.079, "trim", PAGE, 0.0003)
                hang(p, "wares", sheet_, 0.200, 0.153, 0.0)
        dish(p, (0.165, 0.055))
    for x, y, yaw, name in ((0.335, -0.155, 20, "ship"), (0.375, -0.170, -34, "barn"), (0.300, -0.175, 71, "bridge")):  # torn off, waiting
        with at(p, (x, y, 0.0005), yaw):
            level(p, -0.0150, -0.0118, 0.0150, 0.0118, 0, "trim", dim(PAGE, 1.05))
            with flatly(p, 0, 0, 0):
                hang(p, "prints", name, 0.026, 0.0195, -0.0004)
    # An envelope from the other side of the world, and the glass on it
    with at(p, (0.690, -0.330, 0), 12):
        w, d = 0.185, 0.115
        p.box((-w / 2, -d / 2, 0), (w / 2, d / 2, 0.0028), "trim", BLUE_)
        with flatly(p, 0, 0, 0.0028):
            posted(p, w, d, rng, 0.0, True, 2)
        with at(p, (0.062, 0.036, 0.0030), -118):
            magnifier(p)
    with at(p, (0.195, -0.375, 0), 8):  # his count: strokes, crossed off in fives
        level(p, -0.036, -0.055, 0.036, 0.055, 0.0006, "trim", dim(MANILA, 1.08))
        with flatly(p, 0, 0, 0.0006):
            for k in range(4):  # five to a group, the pencil hardly lifted
                x, z = -0.024 + 0.0125 * (k % 3), 0.026 - 0.026 * (k // 3)
                q = np.array([(x + 0.0024 * m, z + (0.0065 if (m + s_) % 2 else -0.0065)) for m in range(4) for s_ in (0, 1)] + [(x - 0.002, z - 0.004), (x + 0.0095, z + 0.0045)])
                b = 0.00045
                v = np.vstack([np.c_[q[:, 0] - b, np.full(10, -0.0005), q[:, 1]], np.c_[q[:, 0] + b, np.full(10, -0.0005), q[:, 1]]])
                p.add(v, [(m, 10 + m, 11 + m, m + 1) if q[m + 1, 1] > q[m, 1] else (m, m + 1, 11 + m, 10 + m) for m in (0, 2, 4, 6, 8)], "paper", srgb("#4a4844", "paper"))
        pencil(p, 0.052, -0.004, 84, "#b8862a", 0.12, 0.0045)
    with at(p, (0.545, -0.140, 0.0062), 168), aimed(p, (0, 0, 0), (1, 0, 0)):  # his pen, capped
        p.lathe(lean([(0.0004, 0.0), (0.0042, 0.002), (0.0054, 0.012), (0.0057, 0.062), (0.0066, 0.0625), (0.0066, 0.100), (0.0052, 0.118), (0.0004, 0.121)], 0.0002), "car", 14, tint=srgb("#4a1a18", "car"))
        p.lathe([(0.0069, 0.065), (0.0069, 0.069)], "chrome", 14, tint=BRASS_C)
        p.tube([(0.0, 0.0066, 0.114), (0.0, 0.0086, 0.108), (0.0, 0.0078, 0.082)], [0.0011, 0.0011, 0.0016], "chrome", 6, BRASS_C)


def dish(p: Mesh, c: tuple[float, float]) -> None:
    with at(p, (*c, 0)):
        p.lathe(lean(rounded([(0.024, 0.0), (0.030, 0.004), (0.036, 0.014), (0.037, 0.018), (0.035, 0.018), (0.031, 0.008), (0.0004, 0.006)], 1)), "glaze", 14, tint=srgb("#dcd8cc", "glaze"))
        p.bevel_box((-0.021, -0.015, 0.0075), (0.021, 0.015, 0.024), 0.005, "wool", srgb("#b89a4a", "wool"))


def magnifier(p: Mesh) -> None:
    """Brass rim, a turned handle along +x."""
    r, z = 0.042, 0.0056
    q = np.linspace(0, 2 * math.pi, 29)
    for dz, thick in ((0.0, 0.0034),):
        p.tube(np.c_[r * np.cos(q), r * np.sin(q), np.full(29, z + dz)], thick, "chrome", 6, BRASS_C, caps=False)
    p.clear([(0.0004, z + 0.0050), (0.020, z + 0.0040), (0.034, z + 0.0018), (r - 0.002, z)][::-1], 24)
    with aimed(p, (r, 0, z), (1, 0, 0.025)):
        p.lathe(lean(rounded([(0.0040, 0.0), (0.0040, 0.012), (0.0062, 0.016), (0.0062, 0.022)], 1)), "chrome", 10, tint=BRASS_C)
        p.lathe(lean(rounded([(0.0058, 0.022), (0.0078, 0.040), (0.0082, 0.075), (0.0068, 0.100), (0.0078, 0.110), (0.0004, 0.116)], 2), 0.0008), "walnut", 10, tint=(0.4, 0.33, 0.3, 0.15))


def done(p: Mesh) -> None:
    """What is answered stands on edge in a box that once held index cards, in the order of how far it has to go; on the first one an address in her hand and a stamp stuck on dead straight."""
    rng = np.random.default_rng(8)
    with at(p, (0.925, -0.245, 0), -90 + 2):
        w, long, h, t = 0.180, 0.300, 0.078, 0.008
        wood = (0.66, 0.66, 0.68, 0.08)
        with at(p, (0, 0, 0)):
            p.box((-w / 2, -long / 2, 0), (w / 2, long / 2, 0.007), "oak", dim(wood, 0.7), skip="b")
            for s in (-1, 1):
                p.bevel_box((min(s * w / 2, s * (w / 2 + t)), -long / 2, 0), (max(s * w / 2, s * (w / 2 + t)), long / 2, h), 0.0015, "oak", wood)
            for y0 in (-long / 2 - t, long / 2):
                p.bevel_box((-w / 2 - t, y0, 0), (w / 2 + t, y0 + t, h * (0.8 if y0 < 0 else 1.0)), 0.0015, "oak", dim(wood, 0.95))
            y = -long / 2 + 0.012
            for k in range(18):
                tilt = 12 + float(rng.normal(0, 1.6))
                e, hh = 0.158 * float(rng.uniform(0.94, 1.04)), 0.105 * float(rng.uniform(0.92, 1.05))
                with at(p, (float(rng.normal(0, 0.003)), y, 0.0075), float(rng.normal(0, 0.8)), pitch=-tilt), at(p, (0, 0, hh / 2)):
                    if k == 0:
                        envelope(p, e, hh, PAGE, stamp="lighthouse", rng=rng)
                    else:
                        c = dim((PAGE, CREAM_, BLUE_)[int(rng.integers(3))], float(rng.uniform(0.93, 1.04)))
                        p.box((-e / 2, -0.0016, -hh / 2), (e / 2, 0.0016, hh / 2), "trim", c, skip="b")
                y += 0.0132
            for k, x in ((6, -0.055), (12, 0.02)):  # two dividers with a tab: how far
                with at(p, (x, -long / 2 + 0.0172 + 0.0132 * k, 0.0075), pitch=-12):
                    for turn in (1, -1):
                        p.poly([(-0.024, 0, 0.09), (0.024, 0, 0.09), (0.021, 0, 0.128), (-0.021, 0, 0.128)][::turn], "trim", MANILA)
                    lettered(p, "AIR" if k > 6 else "USA", 0, 0.112, 0.010, PENCIL, -0.0008, seed=k, middle=True)


# --- Tea
def tea(a: Asset) -> None:
    p = a.near
    with at(p, (0.86, 0.255, 0), 148):
        p.lathe([(0.098, 0.0), (0.101, 0.004), (0.098, 0.007), (0.0004, 0.0065)], "walnut", 24, tint=(0.75, 0.6, 0.5, 0.05))
        with at(p, (0, 0, 0.007)):
            pot(p)
            cosy(p)
    for x, y, yaw, full in ((-0.05, -0.425, 40, 0.55), (0.80, -0.115, 150, 0.0)):
        with at(p, (x, y, 0), yaw):
            teacup(p, full)


def pot(p: Mesh) -> None:
    """All one sees of it under the wool: brown, a spout, an ear."""
    t = srgb("#4a2416", "glaze")
    way = bend([(0.080, 0, 0.052), (0.118, 0, 0.066), (0.142, 0, 0.098), (0.164, 0, 0.126)], 2)
    p.tube(way, np.linspace(0.0205, 0.0085, len(way)), "glaze", 12, t)
    p.tube(bend([(-0.084, 0, 0.118), (-0.122, 0, 0.128), (-0.150, 0, 0.098), (-0.134, 0, 0.056), (-0.086, 0, 0.040)], 2), 0.0075, "glaze", 8, t, caps=False)


TREE = (0, 4, 3, 2, 3, 2, 1, 2, 1, 0)
"""Half the width of a fir, in stitches, from its trunk up."""


def cosy(p: Mesh) -> None:
    """Knitted for the pot by somebody's mother, in 1961: three firs on oatmeal, two red bands, a bobble. The wool has a slit on either side for spout and ear."""
    n, rows = 36, 18
    prof = np.array(rounded([(0.100, 0.0), (0.109, 0.022), (0.113, 0.055), (0.108, 0.092), (0.092, 0.127), (0.064, 0.153), (0.030, 0.166), (0.009, 0.168)], 4))
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
    s = np.linspace(0, run[-1], rows + 1)
    r, z = np.interp(s, run, prof[:, 0]), np.interp(s, run, prof[:, 1])
    q = np.arange(n) / n * 2 * math.pi
    oat, red, green, bark = (srgb(c, "wool") for c in ("#cbb994", "#8e2a24", "#2f5238", "#5a4030"))
    v = []
    for j in range(rows + 1):
        g = r[j] * (1 + (0.016 * np.cos(q * n / 2) if j < 3 else 0.0)) - 0.004 * np.exp(-((np.minimum(np.abs(q), 2 * math.pi - np.abs(q)) / 0.12) ** 2)) - 0.004 * np.exp(-(((q - math.pi) / 0.10) ** 2))
        g = g + 0.0016 * np.sin(q * 3 + z[j] * 40)
        v.append(np.c_[g * np.cos(q), g * np.sin(q), np.full(n, z[j])])
    f, t = [], []
    for j in range(rows):
        for i in range(n):
            f.append((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))
            c = oat
            m = (i + 0.5) % 12 - 6
            if j in (0, 1, 14, 16):
                c = red
            elif 2 < j < 14 and j - 3 < len(TREE):
                k = TREE[j - 3]
                if j - 3 < 1:
                    c = bark if abs(m) < 0.6 else oat
                elif abs(m) < k + 0.6:
                    c = green
            t.append(dim(c, 0.93 + 0.12 * ((i * 7 + j * 3) % 5) / 4))
    patch(p, np.vstack(v), f, "wool", t, smooth=True)
    rng = np.random.default_rng(61)  # its bobble
    u, w = np.meshgrid(np.arange(11), np.linspace(-1.3, 1.4, 6))
    a_ = u * 2 * math.pi / 11 + (np.arange(6)[:, None] % 2) * 0.28
    g = 0.0215 * (1 + rng.uniform(-0.13, 0.16, a_.shape))
    x = np.stack([g * np.cos(w) * np.cos(a_), g * np.cos(w) * np.sin(a_), 0.184 + g * np.sin(w)], -1).reshape(-1, 3)
    p.add(x, [(j * 11 + i, j * 11 + (i + 1) % 11, (j + 1) * 11 + (i + 1) % 11, (j + 1) * 11 + i) for j in range(5) for i in range(11)] + [tuple(5 * 11 + i for i in range(11))], "wool", red)


def teacup(p: Mesh, full: float) -> None:
    """Thin white china with a blue line, on its saucer; a spoon with hers."""
    china, blue = srgb("#e4dfd2", "glaze"), srgb("#3a5078", "glaze")
    p.lathe([(0.038, 0.0), (0.058, 0.0085), (0.0735, 0.0180), (0.0710, 0.0188), (0.056, 0.0120), (0.030, 0.0065), (0.0004, 0.0062)], "glaze", 20, tint=china)
    with at(p, (0, 0, 0.0062)):
        p.lathe([(0.0210, 0.0), (0.0220, 0.005), (0.0315, 0.0145), (0.0385, 0.032), (0.0413, 0.050)], "glaze", 18, tint=china)
        p.lathe([(0.0413, 0.0500), (0.0418, 0.0535)], "glaze", 18, tint=blue)
        z = 0.012 + 0.040 * full
        r = float(np.interp(z, (0.008, 0.013, 0.032, 0.058), (0.012, 0.0275, 0.0366, 0.0400)))
        p.lathe([(0.0418, 0.0535), (0.0424, 0.058), (0.0405, 0.0578), (0.0370, 0.034), (r, z)], "glaze", 18, tint=china)
        p.poly([(r * math.cos(q), r * math.sin(q), z) for q in np.arange(18) / 18 * 2 * math.pi], "glaze", srgb("#6a3414" if full else "#8a5a30", "glaze"))
        p.tube([(0.0395, 0, 0.049), (0.052, 0, 0.0535), (0.0615, 0, 0.044), (0.057, 0, 0.028), (0.0345, 0, 0.018)], 0.0024, "glaze", 6, china, caps=False)
    if full:
        with at(p, (0.004, 0.052, 0.0215), 12, roll=4):
            p.tube([(-0.055, 0, 0.0), (0.0, 0, 0.0014), (0.045, 0, 0.001)], [0.0022, 0.0013, 0.0018], "chrome", 5, (0.5, 0.49, 0.46, 0))
            with at(p, (0.056, 0, 0.0014), scale=(1.45, 1, 0.35)):
                p.lathe([(0.0065, -0.0028), (0.0098, 0.001), (0.0004, -0.001)], "chrome", 12, tint=(0.5, 0.49, 0.46, 0))


def chamberstick(a: Asset) -> None:
    """Brass, a pan with a ring for one finger; burnt down by a third."""
    p = a.near
    p.lathe(lean(rounded([(0.050, 0.0), (0.056, 0.001), (0.070, 0.010), (0.076, 0.019), (0.0745, 0.0205), (0.067, 0.0115), (0.052, 0.0040), (0.022, 0.0040), (0.0135, 0.0065), (0.0110, 0.016), (0.0145, 0.022), (0.0115, 0.028), (0.0115, 0.044), (0.0185, 0.0475), (0.0185, 0.0500), (0.0110, 0.0500)], 1), 0.0008), "chrome", 20, tint=BRASS_C)
    q = np.linspace(-0.55, 2 * math.pi - 1.1, 12)
    p.tube(np.c_[0.092 + 0.0165 * np.cos(q + math.pi), np.zeros(12), 0.0220 + 0.0165 * np.sin(q + math.pi)], 0.0026, "chrome", 6, BRASS_C)
    with at(p, (0, 0, 0.044)):
        candle(a, "dining", 0.118, 0.0102, srgb("#d8ccb0", "plastic"), 0.016)
    wax = srgb("#cabd9e", "plastic")
    p.tube([(0.0120, -0.003, 0.0500), (0.0190, -0.005, 0.0490), (0.0196, -0.005, 0.0400), (0.0176, -0.005, 0.0310)], [0.0020, 0.0026, 0.0024, 0.0010], "plastic", 6, wax)
    with at(p, (0.040, -0.026, 0.0052), 35):  # the match
        p.box((-0.019, -0.0009, 0), (0.016, 0.0009, 0.0018), "wood_raw", (0.95, 0.8, 0.55, 0))
        p.box((0.016, -0.0008, 0.0001), (0.024, 0.0008, 0.0016), "wood_raw", (0.06, 0.05, 0.05, 0))


# --- Who sits here
def seats(a: Asset) -> None:
    """Windsor chairs. Two stand side by side behind the table, as at a teacher's desk, and look at the street. There were four (casecret.py has another). By the shelves the bag that goes to the post."""
    p = a.near
    x, y, _ = TABLE
    for sx, sy, yaw, dye, seed in ((x + 0.44, y + 0.83, 13, "#4a6078", 3), (x - 0.43, y + 0.66, -3, "#6a5a3c", 5)):
        with at(p, (sx, sy, RUG), yaw):
            chair(p, "windsor", "walnut", WALNUT)
            pad(p, (-0.180, -0.172, 0.440), (0.180, 0.165, 0.474), 0.016, "cloth_plain", srgb(dye, "cloth_plain"), 0.006, (2, 2, 1), k=1, seed=seed)
            a.solid_box(-0.20, -0.20, 0.20, 0.20, 0.9)
    with at(p, (X1 - 0.16, 2.745, -0.448), -84, pitch=-6):  # on the floor beside the shelves, against the wall
        postbag(p)


def postbag(p: Mesh) -> None:
    """A satchel of canvas and leather that has carried exercise books for forty years; now it carries answers."""
    canvas, skin = srgb("#8a7a58", "cloth_plain"), srgb("#5a3420", "cloth_plain")
    with at(p, (0.0, 0.005, 0.452), 4, pitch=-7):
        pad(p, (-0.165, -0.055, 0.0), (0.165, 0.055, 0.225), 0.026, "cloth_plain", canvas, 0.012, (2, 1, 2), k=1, wob=0.003, seed=4, shade=0.2)
        v = np.array([(x, -0.0605 - 0.010 * math.sin(max(0, (z - 0.09) / 0.15) * 2.2) + (0.052 if z > 0.23 else 0), z) for z in (0.095, 0.105, 0.16, 0.215, 0.236) for x in np.linspace(-0.160, 0.160, 7)])
        p.add(v, [(j * 7 + i, j * 7 + i + 1, j * 7 + 8 + i, j * 7 + 7 + i) for j in range(4) for i in range(6)], "cloth_plain", dim(canvas, 1.08), smooth=True)
        for x in (-0.095, 0.095):
            p.bevel_box((x - 0.011, -0.079, 0.060), (x + 0.011, -0.074, 0.200), 0.0015, "cloth_plain", skin)
            q = [(x - 0.015, -0.0815, 0.088), (x + 0.015, -0.0815, 0.088), (x + 0.015, -0.0815, 0.112), (x - 0.015, -0.0815, 0.112), (x - 0.015, -0.0815, 0.088)]
            p.tube(q, 0.0018, "metal", 6, BRASS, caps=False)
        p.tube(bend([(-0.165, 0, 0.19), (-0.185, 0.01, 0.12), (-0.21, -0.02, 0.02), (-0.13, -0.10, 0.008), (0.0, -0.125, 0.006), (0.14, -0.105, 0.008), (0.205, -0.03, 0.02), (0.185, 0.01, 0.12), (0.165, 0, 0.19)], 2), 0.0055, "cloth_plain", 6, skin, caps=False)
        for k, x in enumerate((-0.05, 0.03, 0.06)):
            with at(p, (x, 0.012 + 0.012 * k, 0.215), 3 * k - 2, pitch=-4):
                p.box((-0.07, -0.001, 0.0), (0.07, 0.001, 0.052 - 0.008 * k), "trim", (PAGE, BLUE_, CREAM_)[k], skip="b")


# --- Against the back wall
SORTS: tuple[tuple[str, float, float, str, str, float], ...] = (
    # Name, radius, how tall, ground, cheek, how much cheek. In the order in which the trees stand
    ("BALDWIN", 0.038, 0.92, "#a8542c", "#8a1c18", 0.8), ("SNOW", 0.030, 0.88, "#9a1c20", "#6a0e16", 0.9), ("SPY", 0.041, 0.94, "#b8963c", "#a02a20", 0.7), ("RUSSET", 0.034, 0.84, "#8a6a30", "#9a7a3a", 0.4),
    ("PIPPIN", 0.036, 0.86, "#7a8c34", "#94942e", 0.3), ("JONATHAN", 0.033, 0.96, "#b02418", "#8a1412", 0.6), ("WOLF RIVER", 0.050, 0.80, "#b8924a", "#a83426", 0.8), ("RAMBO", 0.035, 0.80, "#a89a3c", "#a04028", 0.55),
    ("WINESAP", 0.032, 1.00, "#7a1418", "#560c14", 0.8), ("BLUSH", 0.034, 0.74, "#cabc6a", "#c0604a", 0.45), ("GREENING", 0.041, 0.86, "#64802c", "#7e8e30", 0.3), ("BEN DAVIS", 0.036, 1.04, "#b0402c", "#8a1c1c", 0.7), ("SHEEPNOSE", 0.032, 1.22, "#6a1418", "#4a0a12", 0.7),
)
RIND = ((0.40, 0.0), (0.84, 0.17), (1.0, 0.50), (0.92, 0.81), (0.66, 0.975), (0.36, 0.985), (0.04, 0.80))


def apple(p: Mesh, r: float, tall: float, ground: str, cheek: str, much: float, seed: int, sides: int = 13, stalk: bool = True) -> float:
    """From their garden, not from a shop: no two alike, red on the side where the sun was, a little crooked. On z 0; gives how high its top is."""
    rng = np.random.default_rng(seed)
    q = np.arange(sides) / sides * 2 * math.pi
    sun, five = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    a, b = np.array(srgb(ground, "plastic")[:3]), np.array(srgb(cheek, "plastic")[:3])
    v, t = [], []
    streak = rng.uniform(-0.35, 0.35, sides)
    h = 2 * r * tall
    for k, (u, z) in enumerate(RIND):
        g = r * u * (1 + 0.028 * np.cos(5 * q + five) * (1.0 if k < 2 else 0.35))
        v.append(np.c_[g * np.cos(q), g * np.sin(q), h * z + 0.05 * r * np.cos(q - five) * (z > 0.3)])
        w = np.clip(much * (0.62 + 0.55 * np.cos(q - sun) + streak * 0.8) * math.sin(min(1, 0.25 + z) * math.pi / 2), 0, 1)
        if k > 4:  # russet round the stalk
            w = w * 0.3
        c = a + (b - a) * w[:, None]
        t.append(np.c_[c * (0.6 if k in (0, 6) else 1.0), np.zeros(sides)])
    n = sides
    p.add(np.vstack(v), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(RIND) - 1) for i in range(n)], "plastic", np.vstack(t), smooth=True)
    if stalk:
        s = float(rng.uniform(0, 6.28))
        p.tube([(0, 0, h * 0.80), (0.0015 * math.cos(s), 0.0015 * math.sin(s), h * 0.96), (0.006 * math.cos(s), 0.006 * math.sin(s), h * 1.0 + 0.010)], [0.0013, 0.0011, 0.0018], "wood_raw", 4, (0.35, 0.25, 0.18, 0))
    return h


def sideboard(a: Asset) -> None:
    """Oak, four doors under four drawers, plain; he has planed it himself. On it the lamp, and on one long board the harvest: of each sort one."""
    p = a.near
    x0, x1, y0, h = BOARD
    oak: Tint = (0.33, 0.32, 0.34, 0.08)
    first = len(p.faces)
    y1 = D - 4.0 - 0.012
    p.bevel_box((x0 - 0.022, y0 - 0.022, h - 0.026), (x1 + 0.022, y1, h), 0.006, "oak", dim(oak, 1.08))
    p.box((x0, y0 + 0.016, 0.11), (x1, y1, h - 0.026), "oak", oak, skip="fkbt")
    p.poly([(x0, y0 + 0.016, 0.11), (x1, y0 + 0.016, 0.11), (x1, y0 + 0.016, h - 0.026), (x0, y0 + 0.016, h - 0.026)], "oak", dim(oak, 0.32))
    p.poly([(x0, y0 + 0.016, 0.11), (x0, y1, 0.11), (x1, y1, 0.11), (x1, y0 + 0.016, 0.11)], "oak", dim(oak, 0.4))
    n = 4
    w = (x1 - x0 - 0.05) / n
    p.box((x0, y0 - 0.002, 0.11), (x1, y0 + 0.016, 0.145), "oak", oak, skip="k")
    p.box((x0, y0 - 0.002, h - 0.046), (x1, y0 + 0.016, h - 0.026), "oak", oak, skip="kt")
    for x in (x0, x1 - 0.025):
        p.box((x, y0 - 0.002, 0.145), (x + 0.025, y0 + 0.016, h - 0.046), "oak", oak, skip="kbt")
    for i in range(n):
        a0, b0 = x0 + 0.025 + i * w + 0.004, x0 + 0.025 + (i + 1) * w - 0.004
        p.bevel_box((a0, y0 - 0.006, h - 0.196), (b0, y0 + 0.012, h - 0.052), 0.004, "oak", dim(oak, 1.04))
        c0, c1, m = 0.150, h - 0.206, 0.062
        for q in ((a0, c0, a0 + m, c1), (b0 - m, c0, b0, c1), (a0 + m, c0, b0 - m, c0 + m), (a0 + m, c1 - m, b0 - m, c1)):
            p.box((q[0], y0 - 0.006, q[1]), (q[2], y0 + 0.004, q[3]), "oak", dim(oak, 1.0 + 0.05 * math.sin(i * 3 + q[1] * 7)), skip="k")
        quad(p, a0 + m, c0 + m, b0 - m, c1 - m, "oak", dim(oak, 0.93), y0 + 0.004)
        for u, z in (((a0 + b0) / 2, h - 0.124), (b0 - 0.031 if i % 2 == 0 else a0 + 0.031, c1 - 0.13)):
            with aimed(p, (u, y0 - 0.006, z), (0, -1, 0)):
                p.lathe([(0.0070, 0.0), (0.0068, 0.007), (0.0155, 0.017), (0.0125, 0.0245), (0.0004, 0.027)], "oak", 10, tint=dim(oak, 0.75))
    for x in (x0 + 0.045, x1 - 0.045):
        for y in (y0 + 0.045, y1 - 0.045):
            p.bevel_box((x - 0.030, y - 0.030, 0.0), (x + 0.030, y + 0.030, 0.112), 0.006, "oak", dim(oak, 0.9))
    grained(p, first)
    a.solid_box(x0, y0, x1, 4.0, h)
    with at(p, (x0 + 0.21, 3.76, h)):
        vase_lamp(a)
    outlet(p, "N", x0 - 0.19, 4.0, 0.30)
    with on(p, "N", x0 - 0.19, 4.0, 0.30):
        plugged(p, hue="#4a3a28")
    cable(p, [(x0 + 0.15, 3.80, h + 0.012), (x0 + 0.08, 3.84, h + 0.004), (x0 + 0.01, 3.87, h + 0.004), (x0 - 0.026, 3.89, h - 0.012), (x0 - 0.034, 3.91, h - 0.12), (x0 - 0.050, 3.94, 0.45), (x0 - 0.12, 3.962, 0.215), (x0 - 0.19, 3.966, 0.262)], 0.0024, srgb("#5a4632", "plastic"), 6, 3)
    # The board
    bx0, bx1, by = x0 + 0.47, x1 - 0.06, 3.635
    with at(p, (0, 0, h)):
        first = len(p.faces)
        p.bevel_box((bx0, by - 0.075, 0.0), (bx1, by + 0.075, 0.019), 0.005, "oak", (0.80, 0.74, 0.70, 0.03))
        grained(p, first)
        step = (bx1 - bx0) / 13
        for k, (name, r, tall, ground, cheek, much) in enumerate(SORTS):
            with at(p, (bx0 + step * (k + 0.5), by - 0.005 + 0.004 * math.sin(k * 2.3), 0.0186), k * 47.0):
                top = apple(p, r, tall, ground, cheek, much, 100 + k)
            flag(p, (bx0 + step * (k + 0.5) + 0.010, by + 0.004 + 0.004 * math.sin(k * 2.3), 0.0186 + top * 0.90), name, k)


def vase_lamp(a: Asset) -> None:
    """casmall.table_lamp in china, for one that is never nearer than its table: fewer pleats, no harp."""
    p = a.near
    r0, tall, top = 0.175, 0.215, 0.36
    p.lathe([(0.066, 0.0), (0.068, 0.010), (0.050, 0.022)], "walnut", 20, tint=(0.6, 0.5, 0.45, 0.1))
    p.lathe(lean(rounded([(0.044, 0.020), (0.052, 0.045), (0.074, 0.095), (0.084, 0.150), (0.074, 0.205), (0.044, 0.250), (0.028, 0.275), (0.030, 0.292), (0.036, 0.300)], 2), 0.0008), "glaze", 24, tint=srgb("#d8d6cc", "glaze"))
    p.lathe([(0.030, 0.300), (0.010, 0.305), (0.0095, top), (0.0165, top + 0.004), (0.0165, top + 0.050)], "chrome", 12, tint=BRASS_C)
    p.lathe([(0.014, top + 0.050), (0.028, top + 0.090), (0.020, top + 0.115), (0.0004, top + 0.124)], "lit", 12, tint=glow("#ffd9a0", 6.0))
    n, ss = 28, (0.0, 0.40, 0.72, 1.0)
    q = np.arange(n + 1) / n * 2 * math.pi
    fold, rgb = np.where(np.arange(n + 1) % 2, 1.0, -1.0), np.array(glow("#ffbd6a", 1)[:3])
    fold[-1] = fold[0]
    v, t = [], []
    for s in ss:
        r = r0 * (1 - 0.40 * s) - 0.006 * math.sin(s * math.pi) + 0.0022 * fold
        m = (1 / (1 + ((s - 0.42) * tall / (r0 * 0.8)) ** 2 * 2.6)) ** 1.5
        v.append(np.c_[r * np.cos(q), r * np.sin(q), np.full(n + 1, top + 0.015 + tall * s)])
        t.append(np.c_[np.tile(rgb, (n + 1, 1)) * [1, 0.8 + 0.2 * m, 0.55 + 0.45 * m], np.clip(1.1 * m * (0.95 + 0.10 * fold) * (0.75 if s in (0.0, 1.0) else 1) / 8, 0, 1)])
    f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(3) for i in range(n)]
    p.add(np.vstack(v), f, "lit", np.vstack(t), smooth=True)
    p.add(np.vstack(v) * (0.985, 0.985, 1), [g[::-1] for g in f], "lit", np.vstack(t), smooth=True)
    for z, r in ((top + 0.015, r0 + 0.0026), (top + 0.015 + tall, r0 * 0.60 + 0.0026)):  # tape along both rims
        p.lathe([(r, z - 0.001), (r, z + 0.008)], "cloth_plain", n, tint=srgb("#b89a64", "cloth_plain"))
    p.tube([(-r0 * 0.6, 0, top + 0.222), (0, 0, top + 0.226), (r0 * 0.6, 0, top + 0.222)], 0.0014, "chrome", 4, BRASS_C, caps=False)
    p.lathe([(0.0045, top + 0.222), (0.0085, top + 0.248), (0.0004, top + 0.260)], "chrome", 10, tint=BRASS_C)
    a.lamp("table", (0, 0, top + 0.10), 0.20, room="dining", size=0.035)


def flag(p: Mesh, foot: Sequence[float], name: str, k: int) -> None:
    """A tooth pick and a slip of paper, lettered by him, turned a little toward whoever comes by."""
    rng = np.random.default_rng(k)
    with at(p, foot, float(rng.normal(-3, 5)), roll=float(rng.normal(0, 3))):
        p.tube([(0, 0, 0), (0, 0, 0.056)], 0.0009, "wood_raw", 3, (0.95, 0.78, 0.55, 0))
        w = 0.0062 * len(name) + 0.012
        v = np.array([(u * w, (0.0045 if i == 1 else 0) - 0.0012, z) for z in (0.036, 0.054) for i, u in enumerate((0.0, 0.5, 1.0))])
        p.add(v, [(0, 1, 4, 3), (1, 2, 5, 4)], "trim", dim(PAGE, 1.05), smooth=True)
        p.add(v + (0, 0.0005, 0), [(3, 4, 1, 0), (4, 5, 2, 1)], "trim", dim(PAGE, 0.9), smooth=True)
        with at(p, (0, 0, 0)):
            lettered(p, name, 0.0052, 0.0412, 0.0072, PENCIL, -0.0016, 0.11, k)


# --- The world
PLACES: tuple[tuple[int, int], ...] = (
    (247, 288), (330, 285), (346, 343), (441, 350), (115, 160), (344, 394), (87, 398), (452, 556), (547, 672), (606, 624), (828, 238), (845, 262), (880, 234), (893, 296), (884, 182), (946, 672),
    (1000, 522), (846, 478), (969, 360), (1196, 384), (1328, 440), (1431, 452), (1467, 326), (1539, 334), (1578, 700), (1688, 737),
)
"""Where the others live, in pixels of the map as it was drawn (PICTURE wide and high, from its upper left corner): San Francisco, Los Angeles, Denver, Austin ... Tokyo, Sydney, Melbourne, Wellington."""
HOME = (455, 279)
PICTURE = (1774, 887)


def spot(x: float, y: float) -> tuple[float, float]:
    """Where that lies on the map on the wall, from its middle."""
    return (x / PICTURE[0] - 0.5) * MAP[2], (0.5 - y / PICTURE[1]) * MAP[3]


def world(p: Mesh) -> None:
    """A wall map out of a classroom, varnished linen on two rods, forty years out of date. A pin where each of them lives, a thread from there to here. Thirteen threads are red, no longer than a finger's breadth, and end at the pin they begin at."""
    x, z, w, h = MAP
    rng = np.random.default_rng(37)
    with on(p, "N", x, 4.0, z):
        wood = (0.42, 0.36, 0.33, 0.1)
        for s in (-1, 1):
            p.tube([(-w / 2 - 0.018, -0.016, s * (h / 2 + 0.008)), (w / 2 + 0.018, -0.016, s * (h / 2 + 0.008))], 0.0125, "walnut", 12, wood)
            for e in (-1, 1):
                with aimed(p, (e * (w / 2 + 0.018), -0.016, s * (h / 2 + 0.008)), (e, 0, 0)):
                    p.lathe(lean(rounded([(0.010, 0.0), (0.0165, 0.006), (0.0155, 0.016), (0.0004, 0.022)], 2)), "walnut", 14, tint=wood)
        for e in (-0.42, 0.42):  # it hangs from two brass hooks
            p.tube(bend([(e * w, -0.002, h / 2 + 0.040), (e * w, -0.018, h / 2 + 0.042), (e * w, -0.032, h / 2 + 0.022), (e * w, -0.027, h / 2 - 0.004)], 2), 0.0024, "metal", 8, BRASS)
        if "worldmap" in prints.PRINTS:
            hang(p, "prints", "worldmap", w, h, -0.0075)
        else:
            plain(p, w, h)
        with at(p, (0, -0.0078, 0)):
            pins(p, rng)


def plain(p: Mesh, w: float, h: float) -> None:
    """Meanwhile: seas and lands in strips, until the picture is there."""
    b = 0.022
    quad(p, -w / 2, -h / 2, w / 2, h / 2, "trim", srgb("#d8c8a0", "trim"), -0.0070)
    quad(p, -w / 2 + b, -h / 2 + b, w / 2 - b, h / 2 - b, "trim", srgb("#a8b8a8", "trim"), -0.0073)
    hues = [srgb(c, "trim") for c in ("#cbb070", "#b88a6a", "#a0a070", "#c8a890")]
    step = 3.0
    for lat in np.arange(-88.5, 90, step):
        k0, lon0 = -1, -180.0
        for lon in np.arange(-180.0, 180.1, 2.0):
            k = continent(float(lon), float(lat)) if lon < 180 else -1
            if k != k0:
                if k0 >= 0:
                    u0, u1, z0, z1 = (lon0 - 1) / 360 * (w - 2 * b), (float(lon) - 1) / 360 * (w - 2 * b), (lat - step / 2) / 180 * (h - 2 * b), (lat + step / 2) / 180 * (h - 2 * b)
                    quad(p, max(u0, -w / 2 + b), z0, min(u1, w / 2 - b), z1, "trim", hues[k0 % 4], -0.0076)
                k0, lon0 = k, float(lon)


def pin(p: Mesh, c: tuple[float, float], dye: Tint, rng: Rng) -> None:
    """Steel, a head of glass, pushed in by hand."""
    out = 0.0125
    e = (c[0] + float(rng.normal(0, 0.0010)), -out, c[1] + float(rng.normal(0.0008, 0.0010)))
    p.tube([(c[0], 0.0004, c[1]), e], 0.0006, "chrome", 3, caps=False)
    with aimed(p, e, (e[0] - c[0], -out, e[2] - c[1])):
        p.lathe([(0.0012, -0.0008), (0.0044, 0.0018), (0.0039, 0.0056), (0.0003, 0.0078)], "glaze", 7, tint=dye)


def pins(p: Mesh, rng: Rng) -> None:
    hx, hz = spot(*HOME)
    dyes = [srgb(c, "cloth_plain") for c in ("#e6dcc4", "#86a0c0", "#d8b45c", "#8aa886", "#e6dcc4", "#e6dcc4", "#c8bca0")]
    heads = [srgb(c, "glaze") for c in ("#ece6d6", "#3a68a8", "#e0b040", "#3f8a5c", "#ece6d6")]
    for k, q in enumerate(PLACES):
        c = spot(*q)
        pin(p, c, heads[k % 5], rng)
        out = 0.0035 + 0.0062 * ((k * 7) % len(PLACES)) / len(PLACES)  # each lies over the last where they meet
        way = np.array([c[0] - hx, c[1] - hz])
        long = float(np.linalg.norm(way))
        way /= long
        side = np.array([-way[1], way[0]])
        a0, a1 = np.array(c) + way * 0.0010 + side * 0.0007, np.array([hx, hz]) - way * 0.001 + side * 0.0016
        s = np.linspace(0, 1, 3)
        sag = 0.010 * min(1.0, long) * float(rng.uniform(0.3, 1.3)) * 4 * s * (1 - s)
        line = np.c_[a0[0] + (a1[0] - a0[0]) * s, np.full(3, -0.0060) + (0.0060 - out) * s, a0[1] + (a1[1] - a0[1]) * s - sag]
        p.tube(line, 0.00100, "cloth_plain", 3, dyes[k % 7], caps=False)
    # Here. Everything ends at it, and thirteen begin at it as well
    long = 0.046
    p.tube([(hx, 0.0, hz), (hx, -long, hz)], 0.0014, "chrome", 8, BRASS_C, caps=False)
    with aimed(p, (hx, -long, hz), (0, -1, 0)):
        p.lathe(lean(rounded([(0.0014, -0.001), (0.0070, 0.0004), (0.0074, 0.0022), (0.0050, 0.0052), (0.0003, 0.0066)], 2), 0.0002), "chrome", 16, tint=BRASS_C)
    for k in range(13):
        y = -0.0135 - 0.00235 * k
        r = 0.0031 + 0.0005 * math.sin(k * 1.9)
        q = -math.pi / 2 + 0.62 * math.sin(k * 2.399 + 0.4)  # where its two ends hang out
        t = np.linspace(q + 0.35, q + 2 * math.pi - 0.35, 7)
        d = 0.013 + 0.007 * ((k * 5) % 13) / 13
        ring = np.c_[hx + r * np.cos(t), y + 0.0004 * np.sin(t * 2), hz + r * np.sin(t)]
        ends = [np.array([hx + (r + d * g) * math.cos(q + s * a_), y + 0.0003 * s, hz + (r + d * g) * math.sin(q + s * a_) - 0.002 * g]) for s, g, a_ in ((1, 1.0, 0.10), (1, 0.3, 0.16), (-1, 0.3, 0.16), (-1, 0.86, 0.13))]
        p.tube(np.vstack([ends[0], ends[1], ring, ends[2], ends[3]]), 0.0010, "cloth_plain", 3, THREADRED, caps=False)


# --- What else is theirs
def bench(a: Asset) -> None:
    """The bench of the photograph over their beds: two children in it, 1931. Maple and cast iron, two hollows in its seat; it too looks at the street. The book lies open on it where it lay then, its pages as empty.
    The ruler that lay at its right has left a pale place in the varnish (what became of it lies in a pigeonhole)."""
    p = a.near
    wood, iron = (0.42, 0.43, 0.48, 0.15), srgb("#26282a", "metal")
    half = 0.50
    with at(p, (5.80, 3.58, 0)):
        first = len(p.faces)
        with at(p, (0, -0.17, 0.655), pitch=7):  # its top slopes toward whoever sits in it; its corners are round
            ring = lambda g, z: flatwise(oblong(-half + g, -0.19 + g, half - g, 0.17 - g, max(0.03 - g, 0.004), 3), z)
            loops(p, [ring(0.012, -0.024), ring(0.0, -0.018), ring(0.0, -0.006), ring(0.006, 0.0)], "oak", wood, cap=True, first=True)
            p.poly([(0.292, -0.075, 0.0004), (0.330, -0.085, 0.0004), (0.405, 0.115, 0.0004), (0.367, 0.125, 0.0004)], "oak", (0.60, 0.60, 0.62, 0.15))
            for s in (-1, 1):  # what one drop of ink does in sixty years
                rng = np.random.default_rng(s + 5)
                p.poly([(s * 0.36 + 0.022 * math.cos(q) * u, 0.02 * s - 0.09 + 0.016 * math.sin(q) * u, 0.0006) for q, u in zip(np.arange(10) / 10 * 2 * math.pi, rng.uniform(0.5, 1.1, 10), strict=True)], "oak", (0.13, 0.13, 0.20, 0.05))
            blank(p)
        p.bevel_box((-half + 0.05, -0.352, 0.485), (half - 0.05, -0.332, 0.612), 0.004, "oak", dim(wood, 0.95))  # the board before their knees, four rivets
        p.box((-half + 0.05, -0.332, 0.490), (half - 0.05, -0.04, 0.500), "oak", dim(wood, 0.8))
        for s in (-1, 1):
            for z in (0.515, 0.582):
                with aimed(p, (s * (half - 0.075), -0.352, z), (0, -1, 0)):
                    p.lathe([(0.0085, 0.0), (0.0070, 0.0026), (0.0004, 0.0042)], "metal", 8, tint=iron)
        n = 13
        xs = np.linspace(-half + 0.03, half - 0.03, n)
        hollow = 0.010 * sum(np.exp(-(((xs - c) / 0.13) ** 2)) for c in (-0.25, 0.25))
        rows = [(0.100, -0.014, 0), (0.108, -0.002, 0.25), (0.20, 0.0, 1), (0.31, 0.0, 0.8), (0.345, -0.004, 0.1), (0.350, -0.020, 0)]
        v = np.array([(x, y, 0.405 + z - q * k) for y, z, k in rows for x, q in zip(xs, hollow, strict=True)])
        pale = np.array([(*(np.array(wood[:3]) * (1 + 32 * q * k)), 0.15 + 12 * q * k) for _, _, k in rows for q in hollow])
        p.add(v, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(5) for i in range(n - 1)], "oak", pale, smooth=True)
        p.box((-half + 0.03, 0.108, 0.375), (half - 0.03, 0.345, 0.388), "oak", dim(wood, 0.8), skip="t")
        with at(p, (0, 0.375, 0.655), pitch=-8):  # one board to lean on
            o = oblong(-half, -0.085, half, 0.085, (0.004, 0.035, 0.035, 0.004), 3)
            put = lambda g, y: np.c_[o[:, 0] * (1 - g / half), np.full(len(o), y), o[:, 1] * (1 - g / 0.085)]
            loops(p, [put(0.004, 0.010), put(0.0, 0.006), put(0.0, -0.006), put(0.004, -0.010)], "oak", wood, cap=True, first=True)
        grained(p, first)
        for s in (-1, 1):
            x = s * (half - 0.055)
            p.tube(bend([(x, -0.318, 0.030), (x, -0.300, 0.10), (x, -0.275, 0.30), (x, -0.290, 0.47), (x, -0.318, 0.632)], 1), [0.0165, 0.0145, 0.0125, 0.013, 0.018], "metal", 8, iron)
            p.tube(bend([(x, 0.330, 0.030), (x, 0.300, 0.10), (x, 0.262, 0.28), (x, 0.310, 0.42), (x, 0.362, 0.56), (x, 0.388, 0.735)], 1), 0.0125, "metal", 8, iron)
            for way, r in (([(x, -0.278, 0.34), (x, -0.16, 0.225), (x, 0.00, 0.19), (x, 0.15, 0.225), (x, 0.264, 0.31)], 0.0105), ([(x, -0.288, 0.46), (x, -0.20, 0.52), (x, -0.13, 0.60), (x, -0.04, 0.625)], 0.0095), ([(x, 0.10, 0.215), (x, 0.13, 0.30), (x, 0.125, 0.378)], 0.0095)):
                p.tube(bend(way, 1), r, "metal", 7, iron)
            for y in (-0.322, 0.334):  # feet, once screwed to a floor
                p.box((x - 0.034, y - 0.034, 0.0), (x + 0.034, y + 0.034, 0.018), "metal", iron, skip="b")
                p.lathe([(0.026, 0.018), (0.016, 0.050)], "metal", 9, (x, y, 0), iron)
        p.tube([(-half + 0.055, -0.318, 0.050), (half - 0.055, -0.318, 0.050)], 0.0085, "metal", 10, iron, caps=False)
        a.solid_poly([(-half, -0.36), (half, -0.36), (half, 0.40), (-half, 0.40)], 0.72)


def blank(p: Mesh) -> None:
    """A copybook, open in the middle, nothing in it."""
    with at(p, (0.02, -0.01, 0.0)):
        p.box((-0.170, -0.118, 0.0), (0.170, 0.118, 0.004), "paper", srgb("#3a3430", "paper"), skip="b")
        u = np.r_[np.linspace(-1, -0.12, 6), -0.03, 0.03, np.linspace(0.12, 1, 6)]
        z = 0.006 + 0.013 * np.clip(1 - np.abs(u), 0, 1) ** 0.45 * np.clip(np.abs(u) / 0.10, 0, 1) ** 0.6
        n = len(u)
        for y, turn in ((-0.114, 1), (0.114, -1)):
            v = np.array([(0.165 * a_, y, 0.004) for a_ in u] + [(0.165 * a_, y, c) for a_, c in zip(u, z, strict=True)])
            p.add(v, [(i, i + 1, n + i + 1, n + i)[::turn] for i in range(n - 1)], "trim", (0.36, 0.33, 0.27, 0))
        for i, turn in ((0, -1), (n - 1, 1)):
            x = 0.165 * u[i]
            p.poly([(x, -0.114, 0.004), (x, 0.114, 0.004), (x, 0.114, z[i]), (x, -0.114, z[i])][::turn], "trim", (0.36, 0.33, 0.27, 0))
        v = np.array([(0.165 * a_, y, c) for y in (-0.114, 0.114) for a_, c in zip(u, z, strict=True)])
        shade = 1 - 0.25 * np.exp(-((u / 0.06) ** 2))
        p.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "trim", np.tile(np.c_[np.outer(shade, PAGE[:3]), np.zeros(n)], (2, 1)), smooth=True)


def years(a: Asset) -> None:
    """Shoe boxes on three shelves, two years to a box: every letter they were ever sent. The first year's box is not in its place; it stands on top, its lid off."""
    p = a.near
    y0, y1, deep, h = 1.16, 2.50, 0.27, 0.98
    pine = (0.90, 0.72, 0.50, 0.05)
    rng = np.random.default_rng(22)
    with on(p, "E", X1, (y0 + y1) / 2):
        w = (y1 - y0) / 2
        first = len(p.faces)
        for s in (-1, 1):
            p.bevel_box((s * w - 0.011, -deep, 0), (s * w + 0.011, -0.02, h), 0.003, "wood_raw", pine)
        for z in (0.09, 0.385, 0.68):
            p.box((-w + 0.011, -deep + 0.004, z - 0.018), (w - 0.011, -0.02, z), "wood_raw", dim(pine, 0.95), skip="klr")
        p.bevel_box((-w - 0.022, -deep - 0.012, h), (w + 0.022, -0.02, h + 0.022), 0.004, "wood_raw", dim(pine, 1.04))
        p.poly([(-w, -0.021, 0), (w, -0.021, 0), (w, -0.021, h), (-w, -0.021, h)], "wood_raw", dim(pine, 0.55))
        p.box((-w, -deep + 0.03, 0), (w, -deep + 0.034, 0.075), "wood_raw", dim(pine, 0.8), skip="k")
        grained(p, first)
        a.solid_box(-w, -deep, w, 0, h)
        dyes = ("#b8a888", "#8a9a98", "#c8b48c", "#a8886a", "#9aa088", "#b89a90", "#d0c4a4")
        step = (2 * w - 0.03) / 7
        k = 0
        for z in (0.68, 0.385, 0.09):
            for i in range(7):
                year = 53 + 2 * k
                k += 1
                x = -w + 0.015 + step * (i + 0.5)
                if k == 1:
                    continue
                with at(p, (x + float(rng.normal(0, 0.003)), -deep + 0.014 + float(rng.uniform(0, 0.012)), z), float(rng.normal(0, 1.0))):
                    shoebox(p, srgb(dyes[int(rng.integers(7))], "paper"), str(year), k)
        with at(p, (0.36, -0.145, h + 0.022), -14):  # 1953
            shoebox(p, srgb("#8a9a98", "paper"), "53", 1, True)
        with at(p, (-0.08, -0.13, h + 0.022), 6):
            lying(p, np.random.default_rng(9), 3, 0.30, 0.22)


def shoebox(p: Mesh, tint: Tint, year: str, seed: int, open_: bool = False) -> None:
    """Its short end to the front. open_: the lid under it, letters looking out."""
    w, d, h = 0.079, 0.235, 0.112
    if open_:
        p.bevel_box((-w - 0.004, -d / 2 - 0.004, 0), (w + 0.004, d / 2 + 0.004, 0.026), 0.002, "paper", dim(tint, 0.9))
        with at(p, (0, 0, 0.0265)):
            for q in ((-w, -d / 2, -w + 0.003, d / 2), (w - 0.003, -d / 2, w, d / 2), (-w, -d / 2, w, -d / 2 + 0.003), (-w, d / 2 - 0.003, w, d / 2)):
                p.box((q[0], q[1], 0), (q[2], q[3], h), "paper", tint, skip="b")
            rng = np.random.default_rng(seed)
            for k in range(12):
                c = dim((PAGE, CREAM_, CREAM_, BLUE_)[int(rng.integers(4))], float(rng.uniform(0.78, 0.98)))
                with at(p, (float(rng.normal(0, 0.002)), -d / 2 + 0.014 + 0.0170 * k, 0.01), pitch=-9 + float(rng.normal(0, 1.5))):
                    p.box((-w + 0.006, -0.0013, 0), (w - 0.006, 0.0013, float(rng.uniform(0.092, 0.104))), "trim", c, skip="b")
            with at(p, (0, -d / 2, 0)):
                label(p, year, 0.058)
        return
    p.box((-w, 0, 0), (w, d, h), "paper", tint, skip="bk")
    p.box((-w - 0.003, -0.003, h - 0.024), (w + 0.003, d, h + 0.002), "paper", dim(tint, 0.94), skip="k")
    if int(year) < 81:  # what stands lowest says it too, but nobody kneels
        label(p, year, 0.048)


def label(p: Mesh, year: str, z: float) -> None:
    quad(p, -0.030, z - 0.019, 0.030, z + 0.019, "trim", PAGE, -0.0010)
    lettered(p, year, 0, z - 0.011, 0.022, PENCIL, -0.0014, seed=int(year), middle=True)


def winter_sky(p: Mesh) -> None:
    """A chart he drew with white ink on blue paper: the Hunter, the Dog, the Bull, the Seven, the Bears' tail. Low in the middle thirteen small stars lie in a long ring and are joined like the others. No atlas has them."""
    w, h, b = 0.66, 0.47, 0.030
    night, white = srgb("#22304e", "trim"), srgb("#d8d6cc", "paper")
    quad(p, -w / 2 + b, -h / 2 + b, w / 2 - b, h / 2 - b, "trim", night, -0.009)
    for x0, z0, x1, z1 in ((-w / 2, h / 2 - b, w / 2, h / 2), (-w / 2, -h / 2, w / 2, -h / 2 + b), (-w / 2, -h / 2 + b, -w / 2 + b, h / 2 - b), (w / 2 - b, -h / 2 + b, w / 2, h / 2 - b)):
        p.bevel_box((x0, -0.020, z0), (x1, 0, z1), 0.003, "walnut", (0.55, 0.46, 0.40, 0.1))
    ring = [(0.030 + 0.115 * math.cos(q), -0.118 + 0.040 * math.sin(q) + 0.004 * math.sin(3 * q)) for q in (np.arange(13) + 0.35) / 13 * 2 * math.pi]
    figures: tuple[tuple[list[tuple[float, float]], tuple[tuple[int, int], ...], float], ...] = (
        ([(-0.050, 0.100), (0.030, 0.090), (-0.022, 0.034), (-0.008, 0.038), (0.006, 0.042), (-0.040, -0.030), (0.036, -0.026), (-0.004, 0.128)], ((0, 7), (7, 1), (0, 2), (1, 4), (2, 3), (3, 4), (2, 5), (4, 6), (5, 6)), 1.0),
        ([(-0.150, -0.055), (-0.128, -0.082), (-0.168, -0.110), (-0.196, -0.140), (-0.142, -0.142)], ((0, 1), (1, 2), (2, 3), (2, 4)), 1.0),
        ([(0.120, 0.112), (0.098, 0.100), (0.110, 0.084), (0.168, 0.150), (0.182, 0.118)], ((3, 0), (0, 1), (1, 2), (2, 4)), 0.9),
        ([(0.232, 0.132), (0.241, 0.138), (0.249, 0.131), (0.243, 0.122), (0.234, 0.120), (0.227, 0.124), (0.252, 0.140)], (), 0.55),
        ([(-0.262, 0.160), (-0.226, 0.150), (-0.198, 0.134), (-0.170, 0.122), (-0.166, 0.094), (-0.126, 0.090), (-0.122, 0.122)], ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 3)), 0.95),
        (ring, tuple((i, (i + 1) % 13) for i in range(13)), 0.75),
    )

    def star(x: float, z: float, r: float) -> None:
        p.poly([(x + r * math.cos(q), -0.0098, z + r * math.sin(q)) for q in np.arange(7) / 7 * 2 * math.pi], "paper", white)

    rng = np.random.default_rng(13)
    for stars, joined, big in figures:
        for i, j in joined:
            a, e = np.array(stars[i]), np.array(stars[j])
            d = (e - a) / np.linalg.norm(e - a)
            a, e, n = a + d * 0.008, e - d * 0.008, np.array((-d[1], d[0])) * 0.0006
            p.poly([(q[0], -0.0094, q[1]) for q in (a - n, e - n, e + n, a + n)], "paper", dim(white, 0.55))
        for x, z in stars:
            star(x, z, 0.0046 * big * float(rng.uniform(0.8, 1.2)))
    taken = np.array([q for stars, *_ in figures for q in stars])
    for x, z in np.c_[rng.uniform(-0.28, 0.28, 60), rng.uniform(-0.19, 0.19, 60)]:
        if np.hypot(*(taken - (x, z)).T).min() > 0.030 and np.hypot((x - 0.03) / 0.14, (z + 0.118) / 0.06) > 1:
            star(float(x), float(z), float(rng.uniform(0.0011, 0.0020)))


def walls_(a: Asset) -> None:
    """Little: a chart of the winter sky, for whoever has to find the way home; what children drew who can hardly hold a pencil and whose fathers could not either; a lamp of milk glass, off."""
    p = a.near
    with on(p, "E", X1, 1.83, 1.62):
        winter_sky(p)
    with on(p, "S", 4.0, Y0, 1.60):
        framed(p, "prints", "botanical", 0.36, None, "oak", (0.42, 0.40, 0.42, 0.1), 0.024, 0.040, glass=False)
    for x, z, name, sheet, w, turn in ((5.96, 1.50, "crayon_tree", "prints", 0.190, -2.5), (6.21, 1.63, "rocket_crayon", "prints", 0.185, 2.0), (5.99, 1.86, "sleigh_crayon", "prints", 0.250, 1.4)):
        if name not in prints.SHEETS[sheet]:
            continue
        with on(p, "N", x, 4.0, z), at(p, roll=turn):
            h = w / prints.SHEETS[sheet][name].aspect
            quad(p, -w / 2 - 0.006, -h / 2 - 0.006, w / 2 + 0.006, h / 2 + 0.006, "trim", PAGE, -0.0012)
            hang(p, sheet, name, w, h, -0.0018)
            for s in (-1, 1):
                with aimed(p, (s * (w / 2 - 0.004), -0.002, h / 2 - 0.004), (0, -1, 0)):
                    p.lathe([(0.0045, 0.0), (0.0048, 0.0010), (0.0030, 0.0024), (0.0003, 0.0028)], "metal", 9, tint=BRASS)
    switch(p, "W", 1.25, 0.90)
    from gfit import bowl

    bowl(a, TABLE[0], TABLE[1], 0.165, z=CEIL)


__all__ = ["RUG", "SORTS", "apple", "dining", "lettered", "ribbon"]
