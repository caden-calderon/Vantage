"""The hall: dark, with one lamp at its end. A family on both walls, and how fast they grow."""

from __future__ import annotations

import math

import numpy as np
from drape import fall
from forms import loops
from girl import drawn, in_sight, lamp, seen_only, show
from kit import PLAIN, Asset, Mesh, Tint, srgb
from kitchen import write as pen
from layout import CEIL, FLOOR, L
from living import ball_of_paper, woven
from prints import framed
from small import carton, flex, ink, pad, pencil, photo, plugged, smoothed, write
from things import HEART, at, ball, dim, level, quad, rod
from walls import TRIM, on

GOLD = srgb("#a8843c", "metal")


def runner(p: Mesh) -> None:
    """Down the whole hall, wine red with two stripes, thin along its middle; somebody has run over it and it has gone up in a wave by the baby's door."""
    x0, x1, y0, y1 = -8.30, -4.74, 3.505, 4.105
    nu = 32
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.array([0, 0.09, 0.2, 0.5, 0.8, 0.91, 1.0]))
    x = x0 + (x1 - x0) * u + 0.0 * v
    off = 0.02 * np.sin(u * 5 + 1) - 0.012 * (u - 0.5)
    hill = 0.024 * np.exp(-(((x + 6.62 + 0.10 * v) / 0.055) ** 2)) + 0.012 * np.exp(-(((x + 6.42 + 0.16 * v) / 0.05) ** 2)) + 0.012 * np.exp(-(((x + 5.0 - 0.1 * v) / 0.05) ** 2))
    q = np.stack([x, y0 + (y1 - y0) * v + off, 0.012 + hill], -1)
    run = np.linspace(0, (x1 - x0) * 1.012, nu + 1)
    rest = np.stack([np.broadcast_to(run, u.shape), v * (y1 - y0)], -1)
    pins = (u < 1e-6) | (u > 1 - 1e-6)
    lies = fall(q, rest, pins, floor=0.0, seconds=0.5, stiff=0.7, rub=0.96, thick=0.004, seed=3)
    red, sand, dark = srgb("#6a2226", "wool"), srgb("#b89a64", "wool"), srgb("#3a1518", "wool")

    def hue(i: int, j: int) -> Tint:
        t = dark if j in (0, 5) else sand if j in (1, 4) and i not in (0, nu - 1) else red
        worn = 1 + (0.28 if j in (2, 3) else 0.1) * (0.6 + 0.4 * math.sin(i * 1.7))
        return dim((*(c * 0.86 + 0.05 * (worn - 1) for c in t[:3]), 0), worn)
    show(p, lies, rest, "wool", hue=hue, thick=0.009, back=False)
    for s, x in ((-1, x0), (1, x1)):  # its fringe
        o = float(off[0, 0 if s < 0 else -1])
        for k in range(28):  # knotted in bundles, combed by feet
            y = y0 + o + (y1 - y0) * (k + 0.5) / 28
            e, l = 0.011 * math.sin(k * 2.7) + 0.006 * math.sin(k * 0.9), 0.043 + 0.007 * math.sin(k * 1.9)
            p.tube([(x - s * 0.004, y, 0.0085), (x + s * 0.009, y + e * 0.15, 0.006), (x + s * l, y + e, 0.0032)], [0.0034, 0.0052, 0.0066], "wool", 5, dim(sand, (0.9, 1.1, 1.0)[k % 3]), caps=False)


def console(p: Mesh, w: float, d: float, h: float) -> None:
    """A narrow table with turned legs and a shelf low down, its varnish gone pale along the front."""
    t: Tint = (0.42, 0.33, 0.26, 0)
    p.bevel_box((-w / 2, -d / 2, h - 0.022), (w / 2, d / 2, h), 0.007, "oak", t)
    p.poly([(-w / 2 + 0.05, -d / 2 - 0.0002, h - 0.0165), (w / 2 - 0.08, -d / 2 - 0.0002, h - 0.0165), (w / 2 - 0.1, -d / 2 - 0.0002, h - 0.0105), (-w / 2 + 0.07, -d / 2 - 0.0002, h - 0.0085)], "oak", dim(t, 1.45))
    x, y = w / 2 - 0.045, d / 2 - 0.04
    p.box((-x, -y - 0.012, h - 0.1), (x, y + 0.012, h - 0.022), "oak", dim(t, 0.92), skip="btk")
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.lathe([(0.012, 0), (0.017, 0.02), (0.013, 0.05), (0.02, 0.1), (0.02, 0.17), (0.013, 0.2), (0.021, 0.34), (0.015, h - 0.16), (0.021, h - 0.12), (0.021, h - 0.03)], "oak", 14, (sx * x, sy * y, 0), t)
    p.bevel_box((-x - 0.015, -y - 0.015, 0.135), (x + 0.015, y + 0.015, 0.152), 0.004, "oak", t)


def album(p: Mesh) -> None:
    """The book their heights are copied into, shut on its ribbon: cloth boards, a round back, corners that have been dropped. Lies on z 0, its back toward -x."""
    cloth_, sheet = ink("#7a2f34"), ink("#d8cdb4")
    w, d, h = 0.085, 0.12, 0.03
    for z in (0.0, h - 0.0032):
        pad(p, (-w, -d, z), (w, d, z + 0.0032), 0.0015, "paper", dim(cloth_, 1.0 if z else 0.85), n=1, k=1)
    s = np.linspace(-1, 1, 7)
    rings = [np.array([(-w - 0.007 * math.sqrt(max(0.0, 1 - q * q)) - 0.001, y, h / 2 + q * h / 2) for q in s]) for y in (-d, d)]
    p.add(np.vstack(rings), [(i, i + 1, 8 + i, 7 + i)[::-1] for i in range(6)], "paper", dim(cloth_, 0.9), smooth=True)
    for y in (-d, d):
        k = rings[0 if y < 0 else 1]
        p.poly(k[:: -1 if y < 0 else 1], "paper", dim(cloth_, 0.5))
    p.box((-w + 0.002, -d + 0.004, 0.0032), (w - 0.005, d - 0.004, h - 0.0032), "paper", sheet, skip="btl")
    for i in range(6):  # its leaves, not all pushed back quite even
        z, t = 0.0062 + 0.0034 * i, dim(sheet, 0.72 + 0.05 * (i % 3))
        quad(p, -w + 0.004, z, w - 0.0052, z + 0.0005, "paper", t, -d + 0.0038)
        p.poly([(w - 0.0048, -d + 0.005, z), (w - 0.0048, d - 0.005, z), (w - 0.0048, d - 0.005, z + 0.0005), (w - 0.0048, -d + 0.005, z + 0.0005)], "paper", t)
    gold = srgb("#b08a40", "chrome")
    for g in (0.009, 0.0125):
        a, b = w - g, d - g
        for x0, y0, x1, y1 in ((-a, -b, a, -b + 0.0009), (-a, b - 0.0009, a, b), (-a, -b, -a + 0.0009, b), (a - 0.0009, -b, a, b)):
            level(p, x0, y0, x1, y1, h + 0.0002, "chrome", gold)
    p.poly([(x * 0.014, y * 0.014 + 0.03, h + 0.0003) for x, y in smoothed(HEART, 1)], "chrome", gold)
    p.tube([(0.012, -d + 0.01, 0.0165), (0.012, -d - 0.003, 0.0155), (0.015, -d - 0.012, 0.004), (0.023, -d - 0.034, 0.0022)], [0.0013, 0.0016, 0.0016, 0.0012], "cloth_plain", 4, srgb("#a8843c", "cloth_plain"), caps=False)


def small_car(p: Mesh) -> None:
    """Die-cast, a saloon as long as a finger, played with by a baby: red worn to the metal along its edges. Its nose toward +x, on z 0."""
    red, bare, dark = srgb("#a8322c", "enamel"), (0.4, 0.4, 0.41, 0), (0.05, 0.055, 0.065, 0)
    side = smoothed([(-0.046, 0.0095), (0.0455, 0.0095), (0.048, 0.016), (0.0465, 0.0235), (0.03, 0.0268), (0.0185, 0.028), (0.0095, 0.0398), (-0.0145, 0.0408), (-0.0275, 0.0295), (-0.043, 0.0272), (-0.0482, 0.019)], 1)
    c = np.array([0.0, 0.021])
    narrow = lambda z: 1 - 0.2 * np.clip((z - 0.0275) / 0.013, 0, 1)

    def ring(y: float, k: float) -> np.ndarray:
        q = c + (side - c) * k
        return np.c_[q[:, 0], y * narrow(q[:, 1]), q[:, 1]]
    loops(p, [ring(0.0205, 0.93), ring(0.0198, 0.965), ring(0.0175, 0.99), ring(0.0145, 1.0), ring(-0.0145, 1.0), ring(-0.0175, 0.99), ring(-0.0198, 0.965), ring(-0.0205, 0.93)], "enamel", [red, dim(red, 1.25), red, red, red, red, dim(red, 1.25), red], first=True, cap=True)
    for s in (-1, 1):  # its windows, two to a side
        for x0, x1, x2, x3 in ((-0.0215, -0.0065, -0.0065, -0.0125), (-0.004, 0.0132, 0.0072, -0.004)):
            q = [(x0, 0.0298), (x1, 0.0298), (x2, 0.0368), (x3, 0.0368)]
            p.poly([(x, s * (0.0207 * narrow(z) + 0.0003), z) for x, z in q][::-s], "glass_dark", dark)
        p.poly([(x, s * 0.0208, z) for x, z in ((-0.04, 0.0215), (0.041, 0.0215), (0.041, 0.0224), (-0.04, 0.0224))][::-s], "chrome", bare)
    for x0, z0, x1, z1, s in ((0.0178, 0.0295, 0.0106, 0.038, 1), (-0.0266, 0.0305, -0.0172, 0.0385, -1)):
        n = np.array([z1 - z0, 0, x0 - x1]) * s
        n = n / np.linalg.norm(n) * 0.0006
        p.poly([tuple(np.array(k) + n) for k in ((x0, -0.0152 * s, z0), (x0, 0.0152 * s, z0), (x1, 0.0132 * s, z1), (x1, -0.0132 * s, z1))], "glass_dark", dark)
    for s in (-1, 1):
        pad(p, (s * 0.0475 - 0.0022, -0.0185, 0.0105), (s * 0.0475 + 0.0022, 0.0185, 0.0142), 0.0015, "chrome", bare, n=1, k=1)
        for y in (-0.0128, 0.0128):
            with at(p, (0.0466, y, 0.0192), roll=90):
                p.lathe([(0.0033, 0), (0.003, 0.0012), (0.0004, 0.0018)], "chrome", 10, tint=dim(bare, 1.2)) if s > 0 else None
        for x in (-0.0285, 0.029):
            with at(p, (x, s * 0.0125, 0.0092), pitch=-90 * s):
                p.lathe([(0.0004, 0.0), (0.0092, 0.0), (0.0092, 0.0062), (0.0082, 0.0076), (0.0052, 0.0078), (0.005, 0.0068)], "rubber", 18)
                p.lathe([(0.0051, 0.0068), (0.0042, 0.0074), (0.0016, 0.0072), (0.0004, 0.0084)], "chrome", 12, tint=bare)
    p.box((-0.04, -0.014, 0.0072), (0.04, 0.014, 0.0098), "metal", bare, skip="t")


def hall(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(77)
    # --- Photographs, hung one at a time over ten years, by eye. From x: along the wall, as the plan has it
    back = ((-5.92, 1.62, 0.34, 0.27, "four", "oak", 0.4), (-6.17, 1.7, 0.13, 0.18, "school1", "metal", -1.4), (-5.67, 1.68, 0.13, 0.18, "nurse", "metal", 0.8), (-6.08, 1.36, 0.16, 0.2, "dog", "walnut", 1.0), (-5.8, 1.35, 0.2, 0.15, "camp", "walnut", -0.6),
            (-7.42, 1.6, 0.16, 0.21, "school1", "walnut", 0.6), (-7.64, 1.61, 0.16, 0.21, "school2", "walnut", -0.7), (-7.86, 1.595, 0.16, 0.21, "school3", "walnut", 3.6))
    for x, z, w, h, what, frame, lean in back:
        with on(p, "N", x, 4.30, z, roll=lean):
            photo(p, w, h, what, frame, GOLD if frame == "metal" else (0.44, 0.35, 0.28, 0) if frame == "oak" else (0.8, 0.7, 0.62, 0), 0.016, 0.014 if w > 0.25 else 0)
    with on(p, "N", -8.22, 4.30, 1.54, roll=-0.5):  # what her mother stitched
        framed(p, "prints", "stitch_house", 0.29, 0.34, "oak", (0.44, 0.35, 0.28, 0), 0.02)
    with on(p, "N", -8.02, 4.30, 1.2):  # where the fourth year goes: the nail is in, the paint paler round it
        quad(p, -0.08, -0.105, 0.08, 0.105, "plaster", (0.47, 0.42, 0.34, 0), -0.0012)
        p.tube([(0, 0, 0.09), (0, -0.018, 0.094)], 0.002, "metal", 4)
    for x, z, w, h, what, lean in ((-7.35, 1.58, 0.21, 0.27, "ladder_shoulders", -0.8), (-7.62, 1.64, 0.18, 0.14, "ladder_snowman", 0.5), (-7.63, 1.44, 0.18, 0.14, "ladder_newborn", -1.0), (-8.35, 1.6, 0.17, 0.21, "ladder_bike", 1.2)):
        with on(p, "S", x, 3.35, z, roll=lean):
            photo(p, w, h, what, "walnut", (0.8, 0.7, 0.62, 0), 0.016, 0.012 if w > 0.2 else 0)
    # --- Her door frame. A line a year; tonight's has no number yet, the book and the pencil lie where they were let fall
    lead, blue = srgb("#4a4640", "trim"), srgb("#2a4a8a", "trim")
    with on(p, "S", -7.071, 3.3655):
        for year, z in ((1, 0.755), (2, 0.873), (3, 0.962), (4, 1.035), (5, 1.102), (6, 1.166), (7, 1.224), (8, 1.281)):
            tilt = float(rng.uniform(-0.0015, 0.0015))
            p.poly([(-0.0175, -0.0006, z - 0.0012 - tilt), (0.005, -0.0006, z - 0.0012 + tilt), (0.005, -0.0006, z + 0.0012 + tilt), (-0.0175, -0.0006, z + 0.0012 - tilt)], "trim", lead)
            write(p, str(year), 0.0075, z - 0.0065, 0.013, lead, -0.0006, 0.14, 0.1, rng, "trim")
        p.poly([(-0.0175, -0.0006, 1.3205), (0.0175, -0.0006, 1.3195), (0.0175, -0.0006, 1.3225), (-0.0175, -0.0006, 1.3235)], "trim", lead)
        p.poly([(-0.0175, -0.0006, 0.7), (0.004, -0.0006, 0.7), (0.004, -0.0006, 0.7026), (-0.0175, -0.0006, 0.7026)], "trim", blue)
        write(p, "1", 0.0065, 0.694, 0.013, blue, -0.0006, 0.14, 0.1, rng, "trim")
    with at(p, (-7.225, 3.485, 0.0012), 14):
        album(p)
    pencil(p, -7.18, 3.67, -38, "#c89020", 0.15, 0.0165)
    # --- The end: a small table under the window, the one lamp of this side of the house
    a.solid_box(-8.82, 3.5, -8.48, 4.12)
    with on(p, "W", -8.80, 3.81), at(p, (0, -0.16, 0), 2):
        console(p, 0.58, 0.28, 0.7)
        t = np.arange(20) / 20 * 2 * math.pi
        ring = np.array([(0.118 * math.cos(q), 0.118 * math.sin(q)) for q in t])
        p.add(np.c_[ring + (0.03, 0), np.full(20, 0.7012)], [range(20)], "lace", PLAIN, ring + 0.06)
        with at(p, (0.03, 0, 0.702)):
            lamp(a, "hall", srgb("#b07a78", "glaze"), 0.5, 0.2)
            base = p.world((0.045, 0.03, 0.006))
        with at(p, (-0.19, -0.02, 0.7), 16):  # the frame that belongs on that nail, and its picture beside it
            level(p, -0.08, -0.1, 0.08, 0.1, 0.012, "paper", ink("#8a7a60"))
            for x0, y0, x1, y1 in ((-0.08, -0.105, 0.08, -0.089), (-0.08, 0.089, 0.08, 0.105), (-0.08, -0.089, -0.064, 0.089), (0.064, -0.089, 0.08, 0.089)):
                p.box((x0, y0, 0), (x1, y1, 0.018), "walnut", (0.8, 0.7, 0.62, 0), skip="b")
        with at(p, (0.17, -0.06, 0.702), -20), at(p, (0, 0, 0), pitch=-90):
            photo(p, 0.09, 0.12, "school4", "paper", ink("#e8e2d4"), 0.005)
        for i in range(2):  # last year's telephone books
            with at(p, (-0.1 + 0.02 * i, 0, 0.1525 + 0.0345 * i), 5 - 9 * i):
                p.box((-0.106, -0.092, 0.001), (0.108, 0.093, 0.033), "paper", (0.9, 0.86, 0.74, 0), skip="tb")
                for k in range(7):
                    quad(p, -0.104, 0.004 + 0.004 * k, 0.107, 0.0046 + 0.004 * k, "paper", (0.66, 0.62, 0.5, 0), -0.0923)
                for z in (0.0, 0.0325):
                    p.box((-0.11, -0.095, z), (0.11, 0.095, z + 0.0015), "paper", ink(("#c8a030", "#d8d0b8")[i]), skip="b")
                p.box((-0.112, -0.095, 0), (-0.106, 0.095, 0.034), "paper", ink(("#c8a030", "#d8d0b8")[i]), skip="bk")
    with on(p, "S", -8.5, 3.35, 0.3):
        end = plugged(p, True, "#c8bca0")
    flex(p, [base, (-8.785, 3.72, 0.704), (-8.79, 3.6, 0.66), (-8.79, 3.45, 0.2), (-8.74, 3.38, 0.012), (-8.56, 3.375, 0.02), (-8.505, 3.374, 0.12), end], "#c8bca0")
    with on(p, "W", -8.80, 3.825), at(p, (0, -0.05, 0)):  # thin curtains, not quite shut
        rod(p, -0.4, 0.4, 2.1, srgb("#a87c34", "metal"))
        thin = srgb("#cfc4a8", "curtain")
        for x0, x1, seed, lean in ((-0.43, -0.04, 2, 0.02), (0.04, 0.43, 7, -0.03)):
            drawn(p, x0, x1, 0.94, 2.1, thin, full=2.0, folds=4, seed=seed, lean=lean, cells_=(16, 3), frill=0.025)
    a.lamp("window", (L - 0.35, 3.825, 1.5), 0.16, size=0.3)
    # --- The box the lights came out of, down from the hatch over it
    with at(p, (-8.18, 4.1, 0), -5):
        a.solid_box(-0.24, -0.17, 0.24, 0.17, 0.4)
        carton(p, 0.46, 0.3, 0.3, open_=0.12, flaps=(70, 105, 128, 100))
        with at(p, (0, -0.1506, 0.12)):
            pen(p, "XMAS", 0, 0, 0.075, ink("#2a2420"), 0, 0.13, 0.05, rng, middle=True)
        for i, (x, y) in enumerate(((-0.13, 0.02), (0.02, -0.04), (0.13, 0.05))):
            with at(p, (x, y, 0.182)):
                ball_of_paper(p, 0.056, ink(("#d8d2c4", "#c8b888", "#a83a34")[i]), i + 3)
        for x, y, hue in ((-0.03, 0.08, "#a81418"), (0.08, -0.07, "#b8862c")):
            with at(p, (x, y, 0.2125), 40 * x, pitch=70, roll=25):  # two of last year's, off the tree
                ball(p, (0, 0, 0), 0.03, "chrome", srgb(hue, "chrome"), 16, 10)
                p.lathe([(0.0075, 0.0285), (0.0078, 0.0325), (0.0066, 0.0345), (0.0004, 0.0348)], "chrome", 12, tint=GOLD)
                p.tube([(0.0036 * math.cos(q), 0, 0.0375 + 0.0036 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 11)], 0.0007, "chrome", 4, GOLD, caps=False)
    with at(p, (-8.0, 3.83, CEIL)):  # the hatch: a frame of the same boards as the doors', a panel of plywood that never quite closes, its cord
        for x0, y0, x1, y1 in ((-0.4, -0.31, 0.4, -0.25), (-0.4, 0.25, 0.4, 0.31), (-0.4, -0.25, -0.34, 0.25), (0.34, -0.25, 0.4, 0.25)):
            p.box((x0, y0, -0.018), (x1, y1, 0), "trim", TRIM, skip="t")
        p.poly([(-0.34, -0.25, -0.001), (-0.34, 0.25, -0.001), (0.34, 0.25, -0.001), (0.34, -0.25, -0.001)], "paint", (0.02, 0.018, 0.016, 0))  # what is up there
        with at(p, (-0.334, 0, -0.004), roll=1.5):
            p.box((0, -0.245, -0.01), (0.665, 0.245, 0), "plaster", (0.46, 0.45, 0.42, 0))
            p.poly([(0.55, 0.05, -0.0103), (0.655, 0.05, -0.0103), (0.655, -0.07, -0.0103), (0.56, -0.05, -0.0103)][::-1], "plaster", (0.36, 0.33, 0.28, 0))  # hands
            p.lathe([(0.0004, -0.014), (0.009, -0.013), (0.012, -0.01)], "chrome", 7, (0.6, 0, 0), srgb("#a8843c", "chrome"))
            p.tube([(0.6, 0, -0.012), (0.602, 0.003, -0.16), (0.601, 0.002, -0.3)], 0.0019, "cloth_plain", 4, (0.8, 0.75, 0.65, 0), caps=False)
            p.lathe([(0.0004, -0.342), (0.009, -0.336), (0.0125, -0.322), (0.0085, -0.306), (0.004, -0.298), (0.0045, -0.292)], "oak", 14, (0.601, 0.002, 0), (0.4, 0.3, 0.2, 0))
        for y in (-0.16, 0.16):
            p.box((-0.345, y - 0.03, -0.02), (-0.325, y + 0.03, -0.0165), "metal", GOLD, skip="t")
    with at(p, (-6.75, 3.825, CEIL), pitch=180):  # the ceiling light, off
        p.lathe([(0.158, 0), (0.16, 0.009), (0.15, 0.014)], "chrome", 28, tint=srgb("#b08a40", "chrome"))
        p.lathe([(0.148, 0.012), (0.14, 0.04), (0.105, 0.07), (0.05, 0.088), (0.0005, 0.092)], "enamel", 28, tint=(0.8, 0.76, 0.66, 0))
        ball(p, (0, 0, 0.1), 0.012, "chrome", GOLD, 14, 8)
    # What one hears when standing still here: the furnace behind the wall, the kitchen clock
    a.sound("furnace", (-2.2, 6.6, 0.6))
    a.sound("clock", (1.70, 6.95, 2.27))
    # Something small and wheeled, for a bare foot to find
    with at(p, (-6.02, 4.16, 0), 34):
        small_car(p)
    runner(p)
    woven(p, first)
    seen_only(p, first, *((-8.7, 3.45, FLOOR + 1.0, -3.0, 4.2, FLOOR + 1.9), (-7.2, 2.0, FLOOR + 1.2, -5.0, 6.0, FLOOR + 1.9), (-14, 3.4, 1.2, -9.4, 4.3, 2.1)))
    in_sight(p, first, (-8.4, 3.55, FLOOR + 1.0, -3.5, 4.1, FLOOR + 1.8), (-7.0, 2.6, FLOOR + 1.2, -5.2, 3.2, FLOOR + 1.8), (-7.1, 4.5, FLOOR + 1.2, -4.8, 5.2, FLOOR + 1.8), (-12, 3.5, 1.3, -9.4, 4.2, 2.1), lamps=[k for k in a.lamps if k["room"] == "hall"])

