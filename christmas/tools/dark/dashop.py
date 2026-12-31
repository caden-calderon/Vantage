"""The garage: no car, a sign painter's shop. He swept it, cleaned every brush and hung them up; one board stands on trestles two letters short, nine cards hang on a line in the order he made them, the tenth stands on the bench, in the light. Built with its floor at 0; the frame puts it down."""

from __future__ import annotations

import math

import dacards as cards
import numpy as np
from daday import PINE, woven
from daplan import DROP, EAST, X1, Y1
from forms import bend, loops, oblong, raise_, soft
from gcloth import show
from kit import Asset, Mesh, Tint, srgb
from small import blob, folded, pencil
from things import at, crumple, dim, disc, level
from walls import on

W0 = EAST + 0.1
STEEL, TIN = srgb("#85837b", "metal"), srgb("#9b9a92", "metal")
TOP = 0.88
"""The bench."""
ENAMELS = ("#1b1a1c", "#a82c22", "#b8892e", "#2f5f93", "#3f6e44", "#c8c4b6", "#c8641e", "#5b2f4a", "#7fa3bc", "#d8a83a")


def runs(p: Mesh, r: float, z: float, dye: str, seed: int) -> None:
    """Paint that ran down a tin from its rim, three tongues of it: as thick as enamel dries, and closed at its edges."""
    rng = np.random.default_rng(seed)
    out = np.array([0.0002, 0.0017, 0.0019, 0.0020, 0.0019, 0.0017, 0.0002])
    for _ in range(3):
        a, w, long = float(rng.uniform(0, 6.28)), float(rng.uniform(0.10, 0.22)), float(rng.uniform(0.2, 0.7)) * z
        t = np.array([-1.12, -1, -0.5, 0, 0.5, 1, 1.12]) * w
        ring = lambda k, much, down, a=a, t=t: np.c_[(r + k) * np.cos(a + t * much), (r + k) * np.sin(a + t * much), z - np.asarray(down) * np.ones(7)]
        low = long * np.array([0.70, 0.72, 0.93, 1.0, 0.93, 0.72, 0.70])
        rows = [ring(0.0002, 0.4, low + 0.0016), ring(out, 0.4, low), ring(out, 0.72, low * 0.3), ring(out, 1.0, 0.0008), ring(0.0002, 1.0, 0.0)]
        p.add(np.vstack(rows), [(7 * j + i, 7 * j + i + 1, 7 * j + 8 + i, 7 * j + 7 + i) for j in range(4) for i in range(6)], "paint", srgb(dye), smooth=True)


def tin(p: Mesh, r: float, h: float, dye: str, seed: int, open_: bool = False) -> None:
    """A tin of enamel, its lid pressed home, a thumb of its colour on it. The metal ends where the label begins: one over the other, a tenth of a millimetre apart, they fought for every dot."""
    n = 22
    a, b = h * 0.2, h * 0.8
    p.lathe([(r * 0.985, 0), (r * 1.01, 0.002), (r * 1.01, 0.005), (r, 0.007), (r, a)], "metal", n, tint=TIN)
    p.lathe([(r, a), (r, b)], "paper", n, tint=srgb("#b9b29c", "paper"))
    p.lathe([(r, b), (r, h - 0.006), (r * 1.012, h - 0.003), (r * 1.01, h), (r * 0.94, h + 0.0005), (r * 0.93, h - 0.004), (r * 0.8, h - 0.0045), (0.0005, h - 0.0045)], "metal", n, tint=TIN)
    q = np.array(blob(0, 0, r * 0.55, seed, 14, 0.9))
    m = len(q)
    rings = np.vstack([np.c_[q * k, np.full(m, h - 0.0045 + z)] for k, z in ((1.0, -0.0003), (0.96, 0.0017), (0.80, 0.0022))])
    p.add(rings, [*((m * j + i, m * j + (i + 1) % m, m * j + m + (i + 1) % m, m * j + m + i) for j in range(2) for i in range(m)), tuple(range(2 * m, 3 * m))], "paint", srgb(dye), smooth=True)
    runs(p, r, h, dye, seed)


def brush(p: Mesh, long: float, w: float, dye: str, hair: str = "#5a4632") -> None:
    """Sign writer's: a long thin handle, a ferrule, hair as long as a finger that ends as if cut with a knife. Upright, hair up, its end on z 0."""
    p.tube([(0, 0, 0), (0, 0, 0.012), (0, 0, long * 0.35), (0, 0, long * 0.8), (0, 0, long)], [0.0016, 0.0024, 0.0044, 0.0032, 0.0027], "paint", 9, srgb(dye))
    n = 10
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda a, b, z: np.c_[a * np.cos(t), b * np.sin(t), np.full(n, z)]
    loops(p, [ring(0.0031, 0.0031, long - 0.002), ring(0.0031, 0.0031, long + 0.008), ring(w / 2, 0.0023, long + 0.026)], "chrome", (0.44, 0.44, 0.43, 0.1))
    loops(p, [ring(w / 2 * 0.94, 0.0021, long + 0.026), ring(w / 2 * 1.05, 0.0025, long + 0.042), ring(w / 2 * 0.98, 0.0008, long + 0.068)], "cloth_plain", srgb(hair, "cloth_plain"), cap=True)


def jar(p: Mesh, r: float, h: float, tint: Tint, seed: int, many: int, mat: str = "glaze") -> None:
    p.lathe([(r * 0.93, 0), (r, 0.006), (r, h - 0.012), (r * 0.95, h - 0.006), (r * 0.98, h), (r * 0.9, h), (r * 0.9, h * 0.5)], mat, 22, tint=tint)
    p.lathe([(r * 0.9, h * 0.6), (0.0005, h * 0.6)], mat, 22, tint=dim(tint, 0.4))
    rng = np.random.default_rng(seed)
    for i in range(many):
        a = i * 2.4 + seed
        k = r * 0.62 * math.sqrt((i + 0.5) / many)
        with at(p, (k * math.cos(a), k * math.sin(a), 0.02), math.degrees(a) - 90, pitch=-float(rng.uniform(6, 13))):
            brush(p, float(rng.uniform(0.17, 0.215)), float(rng.uniform(0.006, 0.019)), ENAMELS[int(rng.integers(10))], ("#5a4632", "#8a6a3c", "#33291f")[i % 3])


def easel(p: Mesh) -> None:
    """A small one for the table: two uprights, a strut behind, a ledge. On it a board, and tacked to the board the tenth card. It stands where the light of a street lamp far down the road comes in at the window beside it, at the height of one's eyes."""
    lean = 9
    wood = dim(PINE, 0.9)
    with at(p, pitch=-lean):
        for s_ in (-1, 1):
            soft(p, (s_ * 0.115 - 0.011, 0, 0.004), (s_ * 0.115 + 0.011, 0.016, 0.76), 0.003, "oak", wood)
        for z in (0.09, 0.70):
            soft(p, (-0.104, 0.002, z), (0.104, 0.013, z + 0.028), 0.003, "oak", dim(wood, 0.94))
        soft(p, (-0.17, -0.034, 0.44), (0.17, 0.004, 0.456), 0.003, "oak", wood)
        soft(p, (-0.17, -0.040, 0.44), (0.17, -0.034, 0.468), 0.002, "oak", dim(wood, 1.06))
        with at(p, (0.004, -0.004, 0.4565), pitch=-1.5):
            soft(p, (-0.15, -0.012, 0), (0.15, 0, 0.32), 0.003, "oak", dim(PINE, 1.1))
            with at(p, (0, -0.0122, 0.165), roll=-0.8):
                cards.card(p, 0.21, 0.25, cards.himself, 0, 1.75, held="")
                for s_ in (-1, 1):
                    with at(p, (s_ * 0.094, -0.0009, 0.115), pitch=90):
                        p.lathe([(0.0046, 0), (0.0042, 0.0014), (0.002, 0.0022), (0.0005, 0.0024)], "metal", 12, tint=srgb("#a08a50", "metal"))
        pencil(p, 0.03, -0.022, 3, "#a8862e", 0.13, 0.4602)  # on the ledge: the pencil, a bit of eraser
        with at(p, (-0.10, -0.020, 0.4562), 12):
            soft(p, (-0.016, -0.007, 0), (0.016, 0.007, 0.009), 0.003, "plastic", srgb("#b98a80", "plastic"))
    top, back = 0.68, 0.30
    y = top * math.tan(math.radians(lean)) + 0.016
    p.tube([(0, y, top), (0, y + back * 0.5, top * 0.5), (0, y + back, 0.004)], 0.0085, "oak", 9, wood)


def bench(a: Asset) -> None:
    """Planks on a frame along the wall under the window, thick with thirty years of wiped knives, a sheet of glass let into it for a palette. Its front toward -y here, the wall at y 0, its middle at x 0."""
    p, w, d = a.near, 1.25, 0.62
    for i in range(4):
        y = -d + d * i / 4
        soft(p, (-w, y + 0.0015, TOP - 0.04), (w, y + d / 4 - 0.0015, TOP), 0.004, "oak", dim(PINE, (0.92, 1.0, 0.95, 0.88)[i]))
    for x in (-w + 0.07, 0.0, w - 0.07):
        for y in (-d + 0.06, -0.06):
            p.box((x - 0.035, y - 0.035, 0), (x + 0.035, y + 0.035, TOP - 0.04), "oak", dim(PINE, 0.85), skip="tb")
    p.box((-w + 0.04, -d + 0.03, TOP - 0.14), (w - 0.04, -d + 0.055, TOP - 0.04), "oak", dim(PINE, 0.88), skip="t")
    soft(p, (-w + 0.05, -d + 0.08, 0.20), (w - 0.05, -0.03, 0.225), 0.004, "oak", dim(PINE, 0.82))
    a.solid_box(-w, -d, w, 0, TOP)
    rng = np.random.default_rng(31)
    for i in range(70):  # where knives and brushes were wiped
        x, y, c = float(rng.normal(0.25, 0.5)), float(rng.uniform(-d + 0.03, -0.05)), srgb(ENAMELS[int(rng.integers(10))])
        if abs(x) > w - 0.06:
            continue
        with at(p, (x, y, TOP + 0.0005 + 0.00002 * i), float(rng.uniform(0, 180))):
            r, e = float(rng.uniform(0.004, 0.016)), float(rng.uniform(1.0, 3.6))
            p.poly([(r * e * math.cos(t), r * (1 + 0.35 * math.sin(3 * t + i)) * math.sin(t), 0) for t in np.arange(9) * 2 * math.pi / 9], "paint", (*c[:3], 0.15))
    # Under it: a roll of the yellow paper, cut, its last strip; tins in rows
    yellow = srgb("#d3c08c", "wallpaper_small")
    with at(p, (0.62, -0.30, 0.2275), 4):
        for z0, x0 in ((0.036, 0), (0.036, 0.078)):
            t = np.linspace(0, 6 * math.pi, 50)
            r = 0.012 + 0.0232 * t / t[-1]
            y = np.c_[x0 * 1.0 + r * np.cos(t), z0 + r * np.sin(t)]
            v = np.vstack([np.c_[np.full(50, s * 0.265), y] for s in (-1, 1)])
            f = [(i, 50 + i, 51 + i, i + 1) for i in range(49)]
            p.add(v, f, "paper", srgb("#c6bd9f", "paper"), smooth=True)
            p.add(v, [q[::-1] for q in f], "wallpaper_small", yellow, np.c_[np.repeat((0, 0.53), 50), np.tile(np.cumsum(np.r_[0, np.hypot(*np.diff(y, axis=0).T)]), 2)], smooth=True)
    for i, x in enumerate((-1.08, -0.90, -0.72, -0.54, -0.99, -0.80, -0.62)):
        with at(p, (x, -0.42 if i < 4 else -0.20, 0.2255), i * 50):
            tin(p, 0.075 if i != 2 else 0.06, 0.155 if i != 2 else 0.12, ENAMELS[(i * 3 + 1) % 10], i)
    # On it, from the left: jars of brushes, small tins in a row, the glass, the card he was at, knife, stick, rag
    with at(p, (-0.98, -0.16, TOP + 0.0015)):
        jar(p, 0.048, 0.12, srgb("#8a8d80", "glaze"), 1, 11)
    with at(p, (-0.84, -0.13, TOP + 0.0015)):
        jar(p, 0.04, 0.11, srgb("#4a5a70", "glaze"), 5, 8)
    with at(p, (-0.72, -0.17, TOP + 0.0015)):
        jar(p, 0.042, 0.10, TIN, 8, 6, "metal")
    for i in range(8):
        with at(p, (-0.52 + 0.083 * i, -0.085 - 0.01 * math.sin(i * 2), TOP + 0.0012), i * 70):
            tin(p, 0.033, 0.062, ENAMELS[i], i + 20)
    with at(p, (0.42, -0.36, TOP), -4):  # a palette of plate glass, white paper under it, last colours dried at its edge
        level(p, -0.15, -0.11, 0.15, 0.11, 0.0012, "glaze", srgb("#c4c4ba", "glaze"))
        p.box((-0.15, -0.11, 0.0012), (0.15, 0.11, 0.0055), "glaze", srgb("#b9c2bc", "glaze"), skip="b")
        for i, c in enumerate((3, 0, 4, 5, 1, 2)):
            with at(p, (-0.11 + 0.045 * i, 0.07 + 0.012 * math.sin(i * 3), 0.0055), i * 40):
                r = 0.011 + 0.003 * math.sin(i * 5)
                p.lathe([(r, 0), (r * 0.8, 0.0024), (r * 0.35, 0.0034), (0.0003, 0.003)], "paint", 14, tint=srgb(ENAMELS[c]))
        p.poly([(x, y, 0.0072) for x, y in ((-0.10, 0.035), (-0.07, 0.03), (-0.02, 0.0), (0.012, -0.022), (0.004, -0.03), (-0.04, -0.012), (-0.09, 0.02))][::-1], "paint", srgb("#5f7ea6"))
        p.box((0.06, -0.07, 0.0056), (0.145, -0.045, 0.0066), "chrome", (0.42, 0.42, 0.42, 0.1), skip="b")
        p.tube([(0.15, -0.0575, 0.012), (0.17, -0.0575, 0.012), (0.24, -0.0575, 0.0105)], [0.006, 0.0085, 0.0075], "oak", 10, (0.3, 0.28, 0.27, 0.1))
    with at(p, (-0.52, -0.33, TOP), 80):
        easel(p)
    with at(p, (0.22, -0.43, TOP + 0.0015), 100):  # the brush he laid down, across its tin; the blue has dried in it
        brush_lies = 0.0044
        with at(p, (0, 0, brush_lies), pitch=90):
            brush(p, 0.20, 0.012, "#8f2f24", "#2f4c74")
    with at(p, (-0.33, -0.33, TOP + 0.0015), 8):  # a hand glass on its stand, turned to where he sat
        chrome = (0.44, 0.44, 0.43, 0.1)
        p.lathe([(0.055, 0), (0.054, 0.004), (0.02, 0.012), (0.008, 0.02), (0.006, 0.09)], "chrome", 22, tint=chrome)
        with at(p, (0, 0, 0.185), 14, pitch=8), at(p, pitch=90):
            p.lathe([(0.082, 0.0), (0.0865, -0.004), (0.0865, 0.004), (0.082, 0.0055), (0.0805, 0.003)], "chrome", 32, tint=chrome)
            p.lathe([(0.0805, 0.003), (0.0005, 0.003)], "chrome", 32, tint=(0.5, 0.5, 0.5, 0))
            p.lathe([(0.0005, -0.0042), (0.0865, -0.004)], "metal", 32, tint=STEEL)
        p.tube(bend([(0, 0, 0.085), (0, 0.004, 0.10), (0, 0.006, 0.104)], 2), 0.0058, "chrome", 10, chrome)
    with at(p, (0.13, -0.17, TOP + 0.0012), 20):  # the pale tin, its lid off; the stencil he cut for it, five round holes, green at their edges
        tin(p, 0.041, 0.07, "#c3ccb0", 77)
        with at(p, (0, -0.0418, 0.036)):
            cards.card(p, 0.036, 0.032, cards.moon, 0, 0.27, held="")
    with at(p, (0.17, -0.30, TOP + 0.0012), -24):
        level(p, -0.05, -0.05, 0.05, 0.05, 0, "paper", srgb("#a38f68", "paper"))
        p.box((-0.05, -0.05, 0), (0.05, 0.05, 0.0009), "paper", srgb("#b29c72", "paper"), skip="b")
        with at(p, (0, 0, 0.0011), pitch=-90):
            b = cards.Brush(p, 1.5)
            b.y = 0
            for i in range(5):
                q = math.radians(90 + 72 * i)
                c = (0.0135 * math.cos(q), 0.0135 * math.sin(q))
                b.fill(cards.oval(*c, 0.0112 + 0.001 * math.sin(i * 3), 0.0112, 14), cards.LUMINOUS)
                b.fill(cards.oval(*c, 0.0096, 0.0096, 14), srgb("#4a3c2c", "paint"))
    with at(p, (0.86, -0.30, TOP + 0.001), 30):  # rags, folded; the top one used
        folded(p, 0.26, 0.2, 0.03, srgb("#a8a08a", "cloth_plain"), "cloth_plain", 3)
        with at(p, (0.01, 0.0, 0.032), 12):
            for i, c in enumerate((3, 0, 1, 4)):
                p.poly([(x, y, 0.0005 + 0.0001 * i) for x, y in blob(-0.06 + 0.04 * i, 0.03 * math.sin(i * 2), 0.022, i + 3, 12, 1.3)], "cloth_plain", srgb(ENAMELS[c], "cloth_plain"))
    # The mahlstick leans in the corner of bench and wall
    p.tube([(0.985, -0.40, TOP + 0.012), (1.13, -0.02, TOP + 0.78)], [0.0062, 0.0048], "oak", 10, PINE)
    with at(p, (1.133, -0.024, TOP + 0.79)):
        crumple(p, 0.019, srgb("#a89a7c", "cloth_plain"), 6)


def line(p: Mesh) -> None:
    """Nine cards on a cord, a peg to each, as he made them, from the left: with a word and gold, and what became of it. Against a wall at y 0."""
    n, gap = 9, 0.236
    at_ = lambda x: -0.045 * (1 - (x / (n * gap / 2 + 0.12)) ** 2)
    ends = n * gap / 2 + 0.10
    xs = np.linspace(-ends, ends, 40)
    p.tube(np.c_[xs, np.full(40, -0.03), at_(xs)], 0.0016, "cloth_plain", 5, srgb("#b3a888", "cloth_plain"), caps=False)
    for s in (-1, 1):
        p.tube([(s * ends, 0, at_(ends) + 0.004), (s * ends, -0.032, at_(ends)), (s * ends, -0.034, at_(ends) + 0.012)], 0.0024, "metal", 8, STEEL)
    rng = np.random.default_rng(3)
    for i, state in enumerate((0, 1, 3, 4, 5, 6, 7, 8, 9)):
        x = (i - 4) * gap
        with at(p, (x, -0.0325, at_(x) - 0.105), float(rng.uniform(-5, 5)), pitch=float(rng.uniform(-1, 2))):
            cards.card(p, 0.165, 0.19, lambda b, s=state: cards.cup(b, s), float(rng.uniform(-1.4, 1.4)), 1.3, held="", tint=dim(cards.CARD, 0.9 + 0.012 * i))
            for g in (-1, 1):  # a peg of two bits of wood and a spring
                soft(p, (-0.0055, -0.0055 if g < 0 else 0.001, 0.068), (0.0055, -0.0012 if g < 0 else 0.0055, 0.138), 0.0012, "oak", dim(PINE, 1.1))
            p.tube([(-0.0065, -0.004, 0.10), (0.0065, -0.004, 0.10)], 0.0028, "metal", 8, STEEL)


def sign(a: Asset) -> None:
    """A board seven feet long on two trestles, cream, ruled with chalk: FLOWERS, shaded in red. Five letters are done. The last two are chalk."""
    p, w, h = a.near, 0.86, 0.42
    for s in (-1, 1):
        with at(p, (s * 0.56, 0, 0)):
            for x in (-0.045, 0.045):
                for y in (-1, 1):
                    p.tube([(x * 1.5, y * 0.27, 0), (x, y * 0.03, 0.70)], 0.017, "oak", 8, dim(PINE, 0.86))
            soft(p, (-0.045, -0.31, 0.70), (0.045, 0.31, 0.745), 0.005, "oak", dim(PINE, 0.95))
            p.box((-0.06, -0.19, 0.24), (0.06, 0.19, 0.262), "oak", dim(PINE, 0.8))
    a.solid_box(-0.66, -0.31, 0.66, 0.31, 0.8)
    with at(p, (0, 0, 0.7455)):
        soft(p, (-w, -h / 2, 0), (w, h / 2, 0.022), 0.004, "trim", srgb("#cfc4a2", "trim"))
        with at(p, (0, 0, 0.0225), pitch=-90):
            b = cards.Brush(p)
            b.y = -0.0002
            chalk = srgb("#5f7f98", "paper")
            for z in (-0.122, 0.122):
                b.line([(-w + 0.04, z), (w - 0.04, z)], 0.0016, chalk, mat="paper")
            green, red = srgb("#2f5a3c"), srgb("#a82c22")
            tall = 0.215
            cards.lettered(b, "FLOWERS", 0.012, -tall / 2 - 0.010, tall, red, 0.15, range(5))
            cards.lettered(b, "FLOWERS", 0.0, -tall / 2, tall, green, 0.15, range(5))
            for off in (0.062, -0.062):  # of the others only their edges
                k = 1 + off
                cards.lettered(b, "FLOWERS", 0.0, -tall / 2 - tall * off / 2, tall * k, chalk, 0.02, range(5, 7), "paper")
            for x in (-w + 0.055, w - 0.055):
                for z in (-h / 2 + 0.045, h / 2 - 0.045):
                    for t in range(5):
                        q = math.radians(90 + 72 * t)
                        b.fill(cards.oval(x + 0.0115 * math.cos(q), z + 0.0115 * math.sin(q), 0.008, 0.008, 12), srgb("#c8641e") if x < 0 else chalk)
                    b.fill(cards.oval(x, z, 0.006, 0.006, 10), cards.GOLD)
        with at(p, (0.60, 0.13, 0.0226), 25):  # a stub of chalk, a string that snaps lines
            p.tube([(-0.022, 0, 0.0055), (0.02, 0, 0.0055), (0.024, 0, 0.0055)], [0.0052, 0.0052, 0.003], "plaster", 10, srgb("#d0d0ca", "plaster"))


def shelves(p: Mesh) -> None:
    """Boards of finished work he never sent for: leaned in a rack against the wall, faces inward, their edges in all his colours. Against a wall at y 0, facing -y."""
    for x in (-0.62, 0.0, 0.62):
        p.box((x - 0.02, -0.46, 0), (x + 0.02, 0, 0.05), "oak", dim(PINE, 0.8), skip="b")
        p.box((x - 0.02, -0.02, 0.05), (x + 0.02, 0, 1.25), "oak", dim(PINE, 0.85), skip="bk")
    rng = np.random.default_rng(14)
    y = -0.06
    for i in range(7):
        w, h, t = float(rng.uniform(0.3, 0.62)), float(rng.uniform(0.55, 1.08)), 0.012
        lean = 3.0 + 1.1 * i
        with at(p, (float(rng.uniform(-0.12, 0.12)), y, 0.051), pitch=-lean):
            soft(p, (-w, -t, 0), (w, 0, h), 0.002, "trim", srgb(("#b9b094", "#8f3a2c", "#c3bda8", "#3a5578", "#a89a6c", "#5f7462", "#b7ab8c")[i], "trim"))
        y -= 0.052


def apron(p: Mesh) -> None:
    """On a nail by the door: ticking, all colours of all signs down its front."""
    nu, nv = 14, 18
    u, v = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1))
    half = np.interp(v, [0, 0.08, 0.3, 0.42, 1], [0.045, 0.09, 0.115, 0.17, 0.19])
    y = -0.02 - 0.018 * np.sin(u * 5.5 + v * 2) * np.interp(v, [0, 0.2, 1], [0.2, 0.7, 1.2]) - 0.02 * v
    q = np.stack([u * half + 0.008 * np.sin(v * 5), y - 0.012, -0.10 - 0.80 * v], -1)[::-1]
    rest = np.stack([(u + 1) * 0.2, v * 0.8], -1)
    base, stripe = srgb("#8f8b7c", "cloth_plain"), srgb("#5d6470", "cloth_plain")
    rng = np.random.default_rng(5)
    spots = {(int(rng.integers(2, nu - 2)), int(rng.integers(5, nv - 2))): ENAMELS[int(rng.integers(10))] for _ in range(26)}
    show(p, q, rest, "cloth_plain", hue=lambda i, j: srgb(spots[i, j], "cloth_plain") if (i, j) in spots else stripe if i % 3 == 0 else base, thick=0.003)
    for s in (-1, 1):
        p.tube(bend([(s * 0.042, -0.034, -0.10), (s * 0.02, -0.03, -0.035), (0, -0.024, 0.002)], 3), 0.0035, "cloth_plain", 6, stripe, caps=False)
    with at(p, pitch=78):
        p.lathe([(0.003, 0), (0.003, 0.03), (0.0075, 0.031), (0.0005, 0.033)], "metal", 10, tint=STEEL)


def seat(a: Asset) -> None:
    """An office chair without arms, screwed high; a cushion of folded blanket on it worn to his shape."""
    p = a.near
    iron = srgb("#3a3d3c", "metal")
    for i in range(4):
        t = i * math.pi / 2 + 0.5
        c, s = math.cos(t), math.sin(t)
        p.tube([(0.03 * c, 0.03 * s, 0.135), (0.14 * c, 0.14 * s, 0.10), (0.235 * c, 0.235 * s, 0.05)], [0.017, 0.014, 0.011], "metal", 10, iron)
        p.lathe([(0.0004, 0), (0.014, 0.004), (0.02, 0.02), (0.014, 0.036), (0.0004, 0.042)], "rubber", 14, (0.235 * c, 0.235 * s, 0))
    p.lathe([(0.03, 0.12), (0.022, 0.17), (0.0145, 0.19), (0.0145, 0.52), (0.05, 0.54)], "metal", 16, tint=iron)
    o = lambda g, z: raise_(oblong(-0.2 + g, -0.19 + g, 0.2 - g, 0.19 - g, 0.06, 5), z)
    loops(p, [o(0.02, 0.535), o(0, 0.545), o(0.0, 0.562), o(0.012, 0.571), o(0.08, 0.566)], "oak", (0.33, 0.33, 0.35, 0.1), cap=True, first=True)
    with at(p, (0, 0, 0.569), 5):
        folded(p, 0.34, 0.32, 0.038, srgb("#5f4a3c", "wool"), "wool", 2)
    p.tube(bend([(0, 0.13, 0.54), (0, 0.225, 0.56), (0, 0.245, 0.65), (0, 0.235, 0.80)], 3), 0.011, "metal", 10, iron)
    with at(p, (0, 0.222, 0.83), pitch=-6):
        soft(p, (-0.16, -0.012, -0.07), (0.16, 0.008, 0.07), 0.009, "oak", (0.33, 0.33, 0.35, 0.1))
    a.solid_circle((0, 0), 0.21, 0.9)


def garage(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    # The far street lamp, as it comes in at the window over the bench: brought near, for from seventy metres nothing of it would be left; it lights nothing but this shop, and is not drawn
    # Of kind "fire", which the bake lays in the same picture as the street lamps' light, but without their hoods: a lamp so low would light only what lies under it, and end in a ragged line along the walls
    # It stands so far off that the window falls on the far wall as a window, bar and all, over the easel and the cards; the corners stay dark
    a.lamp("fire", (10.02, 3.44, 1.46), 0.55, (1, 0.26, 0), 0.07, room="only light")
    a.lamp("fire", (7.60, 5.50, 1.45), 0.007, (1, 0.26, 0), 0.30, room="only light")  # and what the panes, the sill and the snow before them scatter
    with at(p, (0, 0, DROP)):
        with on(p, "E", X1, 5.45):
            bench(a)
        with at(p, (6.52, 4.86, 0), -52):
            seat(a)
        with on(p, "N", 5.95, Y1, 1.74):
            line(p)
        with on(p, "N", 5.30, Y1):
            shelves(p)
            a.solid_box(-0.64, -0.46, 0.64, 0, 1.0)
        with at(p, (6.35, 2.75, 0), 264):
            sign(a)
        with on(p, "W", W0, 5.40, 1.78):
            apron(p)
        # A pan where the oil of some car dripped into, before there was a shop; the stain beside it, scrubbed
        disc(p, (5.75, 1.25, 0.0012), 0.24, "concrete", srgb("#6f6b64", "concrete"), 26)
        p.poly([(x, y, 0.0016) for x, y in blob(5.80, 1.20, 0.13, 7, 20, 1.3)], "concrete", srgb("#57534d", "concrete"))
        for i in range(46):  # drops of paint, most of them by the bench
            t = i * 2.399
            r = 0.16 * math.sqrt(i)
            x, y = 6.75 + r * math.cos(t) * 0.7, 5.3 + r * math.sin(t) * 1.5
            if x < 7.05 and 4.6 < x and y < 7.0:
                disc(p, (x, y, 0.0012), 0.004 + 0.007 * abs(math.sin(i * 7.7)), "paint", srgb(ENAMELS[i % 10]), 9)
        with on(p, "W", W0, 1.9):  # snow shovel, rake; a hose on its hook
            for x, lean in ((0.0, 5), (0.32, 4)):
                with at(p, (x, -0.12, 0.01), pitch=-lean):
                    p.tube([(0, 0, 0.36), (0, 0, 1.38)], 0.014, "oak", 12, PINE)
                    if x == 0.0:
                        nu = 9
                        u = np.linspace(-1, 1, nu)
                        v = np.vstack([np.c_[u * 0.22, -0.05 + 0.05 * u**2 - 0.02 * (1 - q), np.full(nu, z)] for q, z in ((0, 0.0), (0.5, 0.2), (1, 0.40))])
                        f = [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(2) for i in range(nu - 1)]
                        p.add(v, f, "metal", STEEL, smooth=True)
                        p.add(v + (0, 0.0015, 0), [q[::-1] for q in f], "metal", STEEL, smooth=True)
                    else:
                        p.tube([(-0.17, -0.012, 0.045), (0.17, -0.012, 0.045)], 0.008, "metal", 8, srgb("#5f7462", "metal"))
                        p.tube([(0, 0, 0.4), (0, -0.004, 0.2), (0, -0.012, 0.045)], 0.008, "metal", 8, srgb("#5f7462", "metal"), caps=False)
                        for i in range(12):
                            xx = -0.165 + 0.03 * i
                            p.tube([(xx, -0.012, 0.045), (xx, -0.03, 0.03), (xx, -0.034, 0.0)], [0.0036, 0.0034, 0.0016], "metal", 6, srgb("#5f7462", "metal"))
    woven(p, first)


__all__ = ["garage"]
