"""The hall: dark, with one lamp at its end. A family on both walls, and how fast they grow."""

from __future__ import annotations

import math

import numpy as np
from drape import fall
from girl import drawn, in_sight, lamp, seen_only, show
from kit import PLAIN, Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR, L
from living import woven
from prints import framed
from rooms import crumple
from small import carton, flex, ink, pencil, photo, plugged, write
from things import at, ball, dim, disc, level, quad, rod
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
        for k in range(20):
            y = y0 + o + (y1 - y0) * (k + 0.5) / 20
            e = 0.012 * math.sin(k * 2.7)
            w = 0.0085
            p.poly([(x, y - w, 0.006), (x + s * 0.045, y + e - w * 0.7, 0.003), (x + s * 0.045, y + e + w * 0.7, 0.003), (x, y + w, 0.006)][::s], "wool", dim(sand, (0.9, 1.1, 1.0)[k % 3]))


def console(p: Mesh, w: float, d: float, h: float) -> None:
    """A narrow table with turned legs and a shelf low down, its varnish gone pale along the front."""
    t: Tint = (0.42, 0.33, 0.26, 0)
    p.bevel_box((-w / 2, -d / 2, h - 0.022), (w / 2, d / 2, h), 0.007, "oak", t)
    p.poly([(-w / 2 + 0.05, -d / 2 - 0.0002, h - 0.0165), (w / 2 - 0.08, -d / 2 - 0.0002, h - 0.0165), (w / 2 - 0.1, -d / 2 - 0.0002, h - 0.0105), (-w / 2 + 0.07, -d / 2 - 0.0002, h - 0.0085)], "oak", dim(t, 1.45))
    x, y = w / 2 - 0.045, d / 2 - 0.04
    p.box((-x, -y - 0.012, h - 0.1), (x, y + 0.012, h - 0.022), "oak", dim(t, 0.92), skip="btk")
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.lathe([(0.012, 0), (0.017, 0.02), (0.013, 0.05), (0.02, 0.1), (0.02, 0.17), (0.013, 0.2), (0.021, 0.34), (0.015, h - 0.16), (0.021, h - 0.12), (0.021, h - 0.03)], "oak", 7, (sx * x, sy * y, 0), t)
    p.bevel_box((-x - 0.015, -y - 0.015, 0.135), (x + 0.015, y + 0.015, 0.152), 0.004, "oak", t)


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
    with at(p, (-7.22, 3.44, 0.001), 24, pitch=-1.5):
        p.box((-0.085, -0.12, 0.002), (0.085, 0.12, 0.028), "paper", ink("#7a2f34"), skip="b")
        p.box((-0.081, -0.122, 0.006), (0.088, 0.122, 0.024), "paper", ink("#d8cdb4"), skip="btl")
    pencil(p, -7.18, 3.67, -38, "#c89020", 0.15, 0.0165)
    # --- The end: a small table under the window, the one lamp of this side of the house
    a.solid_box(-8.82, 3.5, -8.48, 4.12)
    with on(p, "W", -8.80, 3.81), at(p, (0, -0.16, 0), 2):
        console(p, 0.58, 0.28, 0.7)
        t = np.arange(20) / 20 * 2 * math.pi
        ring = np.array([(0.118 * math.cos(q), 0.118 * math.sin(q)) for q in t])
        p.add(np.c_[ring + (0.03, 0), np.full(20, 0.7012)], [range(20)], "lace", PLAIN, ring + 0.06)
        with at(p, (0.03, 0, 0.702)):
            lamp(a, "hall", srgb("#b07a78", "glaze"), 0.5, 0.45)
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
            write(p, "XMAS", 0, 0, 0.075, ink("#2a2420"), 0, 0.15, 0.05, rng, middle=True)
        for i, (x, y) in enumerate(((-0.13, 0.02), (0.02, -0.04), (0.13, 0.05))):
            with at(p, (x, y, 0.182)):
                crumple(p, 0.06, ink(("#d8d2c4", "#c8b888", "#a83a34")[i]), i + 3)
        for x, y, hue in ((-0.03, 0.08, "#a81418"), (0.08, -0.07, "#b8862c")):
            ball(p, (x, y, 0.22), 0.03, "chrome", srgb(hue, "chrome"), 8, 5)
    with at(p, (-8.0, 3.83, CEIL)):  # the hatch: a frame of the same boards as the doors', a panel of plywood that never quite closes, its cord
        for x0, y0, x1, y1 in ((-0.4, -0.31, 0.4, -0.25), (-0.4, 0.25, 0.4, 0.31), (-0.4, -0.25, -0.34, 0.25), (0.34, -0.25, 0.4, 0.25)):
            p.box((x0, y0, -0.018), (x1, y1, 0), "trim", TRIM, skip="t")
        p.poly([(-0.34, -0.25, -0.001), (-0.34, 0.25, -0.001), (0.34, 0.25, -0.001), (0.34, -0.25, -0.001)], "paint", (0.02, 0.018, 0.016, 0))  # what is up there
        with at(p, (-0.334, 0, -0.004), roll=1.5):
            p.box((0, -0.245, -0.01), (0.665, 0.245, 0), "plaster", (0.46, 0.45, 0.42, 0))
            p.poly([(0.55, 0.05, -0.0103), (0.655, 0.05, -0.0103), (0.655, -0.07, -0.0103), (0.56, -0.05, -0.0103)][::-1], "plaster", (0.36, 0.33, 0.28, 0))  # hands
            p.lathe([(0.0004, -0.014), (0.009, -0.013), (0.012, -0.01)], "chrome", 7, (0.6, 0, 0), srgb("#a8843c", "chrome"))
            p.tube([(0.6, 0, -0.012), (0.602, 0.003, -0.16), (0.601, 0.002, -0.3)], 0.0019, "cloth_plain", 4, (0.8, 0.75, 0.65, 0), caps=False)
            p.lathe([(0.0004, -0.342), (0.009, -0.336), (0.0125, -0.322), (0.0085, -0.306), (0.004, -0.298), (0.0045, -0.292)], "oak", 8, (0.601, 0.002, 0), (0.4, 0.3, 0.2, 0))
        for y in (-0.16, 0.16):
            p.box((-0.345, y - 0.03, -0.02), (-0.325, y + 0.03, -0.0165), "metal", GOLD, skip="t")
    with at(p, (-6.75, 3.825, CEIL), pitch=180):  # the ceiling light, off
        p.lathe([(0.158, 0), (0.16, 0.009), (0.15, 0.014)], "chrome", 14, tint=srgb("#b08a40", "chrome"))
        p.lathe([(0.148, 0.012), (0.14, 0.04), (0.105, 0.07), (0.05, 0.088), (0.0005, 0.092)], "enamel", 14, tint=(0.8, 0.76, 0.66, 0))
        ball(p, (0, 0, 0.1), 0.012, "chrome", GOLD, 6, 3)
    # What one hears when standing still here: the furnace behind the wall, the kitchen clock
    a.sound("furnace", (-2.2, 6.6, 0.6))
    a.sound("clock", (1.70, 6.95, 2.27))
    # Something small and wheeled, for a bare foot to find
    with at(p, (-6.02, 4.16, 0), 34):
        p.bevel_box((-0.045, -0.02, 0.008), (0.045, 0.02, 0.028), 0.006, "paint", srgb("#a8322c"))
        p.bevel_box((-0.022, -0.017, 0.026), (0.02, 0.017, 0.042), 0.006, "paint", srgb("#a8322c"))
        for x in (-0.027, 0.027):
            for y in (-1, 1):
                with at(p, (x, 0.021 * y, 0.01), pitch=90):
                    disc(p, (0, 0, 0.001 * y), 0.0105, "rubber", sides=8)
                    disc(p, (0, 0, -0.001 * y), 0.0105, "rubber", sides=8)
    runner(p)
    woven(p, first)
    seen_only(p, first, *((-8.7, 3.45, FLOOR + 1.0, -3.0, 4.2, FLOOR + 1.9), (-7.2, 2.0, FLOOR + 1.2, -5.0, 6.0, FLOOR + 1.9), (-14, 3.4, 1.2, -9.4, 4.3, 2.1)))
    in_sight(p, first, (-8.4, 3.55, FLOOR + 1.0, -3.5, 4.1, FLOOR + 1.8), (-7.0, 2.6, FLOOR + 1.2, -5.2, 3.2, FLOOR + 1.8), (-7.1, 4.5, FLOOR + 1.2, -4.8, 5.2, FLOOR + 1.8), (-12, 3.5, 1.3, -9.4, 4.2, 2.1), lamps=[k for k in a.lamps if k["room"] == "hall"])

