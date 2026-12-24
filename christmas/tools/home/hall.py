"""The hall: dark, with one lamp at its end. A family on both walls, and how fast they grow."""

from __future__ import annotations

import math

import numpy as np
from kit import Asset, srgb
from layout import CEIL, L
from living import woven
from rooms import crumple
from small import backed, carton, ink, pencil, photo, write
from things import at, ball, disc, drape, lamp_table, level, quad, rod, table
from walls import TRIM, on

GOLD = srgb("#a8843c", "metal")


def hall(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(77)
    # --- Photographs, hung one at a time over ten years, by eye. From x: along the wall, as the plan has it
    back = ((-5.92, 1.62, 0.34, 0.27, "four", "oak", 0.4), (-6.17, 1.7, 0.13, 0.18, "school1", "metal", -1.4), (-5.67, 1.68, 0.13, 0.18, "nurse", "metal", 0.8), (-6.08, 1.36, 0.16, 0.2, "dog", "walnut", 1.0), (-5.8, 1.35, 0.2, 0.15, "camp", "walnut", -0.6),
            (-7.42, 1.6, 0.16, 0.21, "school1", "walnut", 0.6), (-7.64, 1.61, 0.16, 0.21, "school2", "walnut", -0.7), (-7.86, 1.595, 0.16, 0.21, "school3", "walnut", 3.6), (-8.2, 1.52, 0.27, 0.34, "old", "oak", -0.5))
    for x, z, w, h, what, frame, lean in back:
        with on(p, "N", x, 4.30, z, roll=lean):
            photo(p, w, h, what, frame, GOLD if frame == "metal" else (0.44, 0.35, 0.28, 0) if frame == "oak" else (0.8, 0.7, 0.62, 0), 0.016, 0.014 if w > 0.25 else 0)
    with on(p, "N", -8.02, 4.30, 1.2):  # where the fourth year goes: the nail is in, the paint paler round it
        quad(p, -0.08, -0.105, 0.08, 0.105, "plaster", (0.47, 0.42, 0.34, 0), -0.0012)
        p.tube([(0, 0, 0.09), (0, -0.018, 0.094)], 0.002, "metal", 4)
    for x, z, w, h, what, lean in ((-7.35, 1.58, 0.21, 0.27, "wedding", -0.8), (-7.62, 1.64, 0.18, 0.14, "camp", 0.5), (-7.63, 1.44, 0.18, 0.14, "baby", -1.0), (-8.35, 1.6, 0.17, 0.21, "nurse", 1.2)):
        with on(p, "S", x, 3.35, z, roll=lean):
            photo(p, w, h, what, "walnut", (0.8, 0.7, 0.62, 0), 0.016, 0.012 if w > 0.2 else 0)
    # --- Her door frame. A line a year; tonight's has no number yet, the book and the pencil lie where they were let fall
    lead, blue = srgb("#4a4640", "trim"), srgb("#2a4a8a", "trim")
    with on(p, "S", -7.071, 3.3655):
        for year, z in ((1, 0.755), (2, 0.873), (3, 0.962), (4, 1.035), (5, 1.102), (6, 1.166), (7, 1.224), (8, 1.281)):
            tilt = float(rng.uniform(-0.0015, 0.0015))
            p.poly([(-0.027, -0.0006, z - 0.0012 - tilt), (0.012, -0.0006, z - 0.0012 + tilt), (0.012, -0.0006, z + 0.0012 + tilt), (-0.027, -0.0006, z + 0.0012 - tilt)], "trim", lead)
            write(p, str(year), 0.016, z - 0.008, 0.015, lead, -0.0006, 0.14, 0.1, rng, "trim")
        p.poly([(-0.027, -0.0006, 1.3205), (0.024, -0.0006, 1.3195), (0.024, -0.0006, 1.3225), (-0.027, -0.0006, 1.3235)], "trim", lead)
        p.poly([(-0.027, -0.0006, 0.7), (0.008, -0.0006, 0.7), (0.008, -0.0006, 0.7026), (-0.027, -0.0006, 0.7026)], "trim", blue)
        write(p, "1", 0.013, 0.694, 0.014, blue, -0.0006, 0.14, 0.1, rng, "trim")
    with at(p, (-7.22, 3.49, 0), 24):
        p.box((-0.085, -0.12, 0.002), (0.085, 0.12, 0.028), "paper", ink("#7a2f34"), skip="b")
        p.box((-0.081, -0.122, 0.006), (0.088, 0.122, 0.024), "paper", ink("#d8cdb4"), skip="btl")
    pencil(p, -7.18, 3.67, -38, "#c89020", 0.15, 0.006)
    # --- The end: a small table under the window, the one lamp of this side of the house
    a.solid_box(-8.82, 3.5, -8.48, 4.12)
    with on(p, "W", -8.80, 3.81), at(p, (0, -0.16, 0), 2):
        table(p, 0.58, 0.28, 0.7, "oak", (0.42, 0.33, 0.26, 0), shelf=True, legs="turned", over=0.03)
        t = np.arange(24) / 24 * 2 * math.pi
        r = np.where(np.arange(24) % 2, 0.105, 0.122)
        p.poly([(0.03 + a_ * math.cos(q), a_ * math.sin(q), 0.7015) for a_, q in zip(r, t)], "cloth_plain", (0.95, 0.88, 0.74, 0))
        with at(p, (0.03, 0, 0.702)):
            lamp_table(a, "hall", "rose", 0.5, 0.45)
        with at(p, (-0.19, -0.02, 0.7), 16):  # the frame that belongs on that nail, and its picture beside it
            level(p, -0.08, -0.1, 0.08, 0.1, 0.012, "paper", ink("#8a7a60"))
            for x0, y0, x1, y1 in ((-0.08, -0.105, 0.08, -0.089), (-0.08, 0.089, 0.08, 0.105), (-0.08, -0.089, -0.064, 0.089), (0.064, -0.089, 0.08, 0.089)):
                p.box((x0, y0, 0), (x1, y1, 0.018), "walnut", (0.8, 0.7, 0.62, 0), skip="b")
        with at(p, (0.17, -0.06, 0.702), -20), at(p, (0, 0, 0), pitch=-90):
            photo(p, 0.09, 0.12, "school4", "paper", ink("#e8e2d4"), 0.005)
        for i in range(2):  # last year's telephone books
            with at(p, (-0.1 + 0.02 * i, 0, 0.167 + 0.036 * i), 5 - 9 * i):
                p.box((-0.11, -0.095, 0), (0.11, 0.095, 0.034), "paper", ink(("#c8a030", "#d8d0b8")[i]), skip="b")
    with on(p, "W", -8.80, 3.825), at(p, (0, -0.05, 0)):  # thin curtains, not quite shut
        rod(p, -0.4, 0.4, 2.1, srgb("#a87c34", "metal"))
        k = len(p.faces)
        drape(p, -0.42, -0.05, 0.94, 2.09, "curtain", srgb("#cfc4a8", "curtain"), 4, 0.018)
        drape(p, 0.03, 0.42, 0.94, 2.09, "curtain", srgb("#cfc4a8", "curtain"), 4, 0.018)
        backed(p, k, (-0.004, 0, 0))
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
    with at(p, (-8.0, 3.83, CEIL)):
        p.box((-0.4, -0.31, -0.016), (0.4, 0.31, 0), "trim", TRIM, skip="t")
        p.box((-0.34, -0.25, -0.02), (0.34, 0.25, -0.012), "plaster", (0.46, 0.45, 0.42, 0), skip="t")
        p.tube([(0.24, 0, -0.02), (0.243, 0.004, -0.3)], 0.0015, "cloth_plain", 3, (0.8, 0.75, 0.65, 0), caps=False)
        ball(p, (0.243, 0.004, -0.312), 0.014, "oak", (0.4, 0.3, 0.2, 0), 6, 4)
    with at(p, (-6.75, 3.825, CEIL), pitch=180):  # the ceiling light, off
        p.lathe([(0.15, 0), (0.15, 0.02), (0.13, 0.055), (0.07, 0.085), (0.001, 0.095)], "trim", 16, tint=(0.52, 0.5, 0.44, 0))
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
    woven(p, first)

