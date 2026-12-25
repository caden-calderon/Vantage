"""Rooms that belong to one house and nobody else, and what the stories in docs/STORIES.md add to the common ones. Used through rooms.furnish: kinds of ROOMS as `kind`, names of TALES as option `tale`.
Frames as in rooms.py: x 0..w, window wall at y 0, d deep, floor at z 0."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from borrow import borrow, put
from clutter import (
    bicycle,
    bird,
    biscuit,
    boots,
    bottle,
    bowl,
    brushed,
    cake,
    carrot,
    carton,
    cookie_tin,
    cot,
    cutlery,
    desk,
    doily,
    folding_chair,
    frames,
    frost,
    gift_in_newspaper,
    guitar,
    heap,
    helping,
    keyboard,
    lava,
    loco,
    machine,
    monitor,
    newspaper,
    pizza,
    rails,
    record,
    ribbon,
    scrawl,
    screwdriver,
    sheet_of_steps,
    sleeping_cat,
    spilt,
    steam_iron_lamp,
    string_of_letters,
    tangle,
    telephone,
    tin,
    tumbler,
    turntable,
    wagon,
    wall_clock,
)
from drape import shapes
from kit import PLAIN, Mesh, Tint, srgb
from pictures import drawing, paint, poster
from prints import hang
from things import (
    at,
    ball,
    bear,
    books,
    candle,
    cells,
    chair,
    cookies,
    crumple,
    dim,
    disc,
    dome,
    door,
    drape,
    flame_bulb,
    flex,
    glow,
    lamp_table,
    level,
    light_bulb,
    milk,
    mug,
    panel,
    picture,
    plate,
    present,
    puff,
    quad,
    rod,
    rounded,
    sheets,
    slab,
    slippers,
    sofa,
    star,
    table,
    television,
    vase_plant,
    window,
)
from trees import garland, wreath

if TYPE_CHECKING:
    from rooms import Room

WHITE: Tint = (0.62, 0.61, 0.58, 0)
WOOD: Tint = (0.44, 0.34, 0.27, 0)


def bulb_on_cord(c: Room, x: float, y: float, drop: float, much: float, hot: float = 6) -> None:
    """A bare one, a little off plumb."""
    p = c.p
    p.tube([(x, y, c.h), (x + 0.012, y, c.h - drop + 0.06)], 0.004, "rubber", 4, caps=False)
    p.lathe([(0.017, 0.03), (0.021, 0.036), (0.021, 0.08), (0.008, 0.095)], "plastic", 9, (x + 0.012, y, c.h - drop), srgb("#2a2420", "plastic"))
    light_bulb(p, (x + 0.012, y, c.h - drop), hot, 0.031)
    c.a.lamp("ceiling", (x + 0.012, y, c.h - drop - 0.045), much, room=c.name, size=0.03)


def rolls(p: Mesh, dyes: tuple[str, ...], long: float = 0.7) -> None:
    """Wrapping paper, lying side by side, one run out a little."""
    for i, t in enumerate(dyes):
        with at(p, (0.03 * i, 0.085 * i, 0), 5 * math.sin(i * 2.2)):
            p.tube([(-long / 2, 0, 0.032), (long / 2, 0, 0.032)], 0.03, "paper", 8, srgb(t, "paper"))


# --- Rooms of their own

def nest(c: Room) -> None:
    """couple: a living room that is still a list of things to buy. Folding chairs, a television on a moving box with a log fire on it, for they have no hearth."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    c.shell("cream", "beige")
    c.dress("tied", "#c8b8a0")
    # Three patches of paint tried out on the wall: they cannot agree. One is yellow, one is pink, one is blue.
    for i, t in enumerate(("#d8c070", "#d8a0a0", "#90a8c8")):
        with c.on("back", w * 0.2 + 0.4 * i, 1.5, 0.003):
            brushed(p, 0.36, 0.34, dim(srgb(t, "plaster"), 0.8), i)
    # The set on its box, the log burning in it, two folding chairs before it as in a cinema
    with at(p, (w * 0.5, d - 0.36, 0), -3):
        carton(p, 0.72, 0.5, 0.5, rng)
        with at(p, (0, -0.22, 0.5)):
            television(c.a, c.name, 0.66, c("tv", "fire"), much=0.14)
        with at(p, (-0.16, -0.05, 0.5 + 0.53), 8):  # two big stockings hang from it, and one the size of a thumb between them
            p.box((-0.14, -0.09, 0), (0.14, 0.09, 0.05), "plastic", srgb("#17171a", "plastic"), skip="b")
    from things import stocking
    for x, tall, t in ((-0.29, 0.34, "#7e1416"), (0.29, 0.36, "#17452a"), (0.0, 0.13, "#d8cdb0")):
        with at(p, (w * 0.5 + x, d - 0.62, 0.49)):
            stocking(p, srgb(t, "wool"), tall=tall, full=0.3)
    steel = srgb("#8a8070", "metal")
    for x, y, yaw in ((w * 0.36, d * 0.5, 168), (w * 0.52, d * 0.47, 196)):
        with at(p, (x, y, 0), yaw):
            folding_chair(p, steel)
    with at(p, (w * 0.36, d * 0.5, 0.46), 160):  # knitting on hers: something white, very small
        cells(p, lambda u, v: np.c_[-0.07 + 0.14 * u, -0.06 + 0.13 * v, 0.012 + 0.01 * np.sin(u * 6) * np.sin(v * 7)], 5, 5, "wool", lambda i, j: (0.95, 0.92, 0.84, 0))
        for s in (-1, 1):
            p.tube([(s * 0.11, -0.03, 0.026), (-s * 0.09, 0.07, 0.034)], 0.003, "metal", 5, srgb("#a8843c", "metal"))
        ball(p, (0.12, 0.05, 0.035), 0.035, "wool", (0.95, 0.92, 0.84, 0), 12, 7)
        for i in range(5):  # its thread, wound one way and the other
            with at(p, (0.12, 0.05, 0.035), 40 * i, pitch=30 + 25 * i):
                p.tube([(0.0355 * math.cos(q), 0.0355 * math.sin(q), 0) for q in np.linspace(0, 6.283, 13)], 0.0014, "wool", 3, (0.8, 0.77, 0.7, 0), caps=False)
    # A wedding present in its box does for a table: champagne, one glass of it, and one glass of milk
    with at(p, (w * 0.44, d * 0.66, 0), 12):
        present(p, 0.5, 0.4, 0.36, rng, 6, bow=False, pattern="plain")
        with at(p, (0.13, 0.06, 0.362)):
            bottle(p, "#1e3a26", 0.31, "#c8a850")
        with at(p, (-0.02, -0.08, 0.362)):
            tumbler(p, rng, 0.55, "#c89a40", 0.12)
        with at(p, (-0.16, -0.04, 0.362)):
            milk(p, 0.7)
    # The tree: two feet tall, on a box marked with a word, everything they own on it
    with at(p, (w * 0.8, d - 0.55, 0), -8):
        carton(p, 0.55, 0.45, 0.44, rng)
        with at(p, (0.02, 0.0, 0.44)):
            level(p, -0.25, -0.2, 0.25, 0.2, 0.002, "cloth_plain", srgb("#8c1c20", "cloth_plain"))
    c.xmas(w * 0.8, d - 0.55, "small", 1.15, z=0.442)
    c.gifts([(w * 0.8 - 0.5, d - 0.95, 1), (w * 0.8 + 0.12, d - 1.02, 1)], 0.6, 2)
    # Boxes nobody has opened since the move, higher than a man; the lamp stands on the lowest
    for x, y, bw, bh, z, o in ((0.36, d - 0.36, 0.6, 0.46, 0, False), (0.38, d - 0.35, 0.5, 0.4, 0.463, False), (0.36, d - 0.36, 0.42, 0.34, 0.866, False), (0.38, d * 0.62, 0.56, 0.42, 0, False), (w - 0.36, d * 0.6, 0.55, 0.5, 0, True)):
        with at(p, (x, y, z), float(rng.uniform(-9, 9)) + (90 if y < d - 0.5 else 0) * (1 if x < w / 2 else -1)):
            carton(p, bw, 0.46, bh, rng, o)
    with at(p, (0.4, d * 0.62, 0.42)):
        lamp_table(c.a, c.name, "white", 0.56, 0.55, c.lit("lamp"))
        with at(p, (0, 0, -0.42), 90):  # over the box's edge and along the wall
            flex(p, [(0.05, 0.05, 0.427), (0.24, 0.3, 0.424), (0.33, 0.34, 0.22), (0.4, 0.36, 0.02), (0.55, 0.36, 0.06), (0.62, 0.379, 0.3)])
    with at(p, (w - 0.36, d * 0.6, 0.38), 20):  # a lampshade, still in its cellophane, and newspaper round the plates
        crumple(p, 0.13, (0.75, 0.73, 0.68, 0), 3)
    # The wedding, framed, and nobody has a hammer: it leans on the wall it is meant for
    with at(p, (w * 0.27, d - 0.1, 0.31), pitch=-8):
        picture(p, 0.5, 0.62, "wedding", rng, "metal", srgb("#a8843c", "metal"), 0.05)
    with c.on("left", d * 0.3):
        door(p)
    with c.on("back", w * 0.78, 1.72):  # the calendar from the bank, a day in June with a ring round it
        quad(p, -0.16, -0.24, 0.16, 0.24, "paper", (1, 0.97, 0.9, 0), -0.004)
        with at(p, (0, -0.005, 0.12)):
            paint(p, 0.15, 0.11, "landscape", rng)
        for i in range(30):
            x, z = -0.126 + 0.042 * (i % 7), -0.03 - 0.042 * (i // 7)
            quad(p, x - 0.014, z - 0.013, x + 0.014, z + 0.013, "paper", srgb("#c8c0b0", "paper"), -0.0055)
        for q in np.arange(10) / 10 * 6.283:
            p.poly([(0.042 + r * math.cos(q + e), -0.0065, -0.114 + r * math.sin(q + e)) for r, e in ((0.021, 0), (0.026, 0), (0.026, 0.63), (0.021, 0.63))], "paper", srgb("#c02020", "paper"))
    with at(p, (w - 0.24, d - 0.26, 0), -30):  # a lamp without its shade: a wedding present for a house with more sockets. Its flex lies round its foot
        brass = srgb("#a87c34", "chrome")
        p.lathe([(0.135, 0), (0.137, 0.008), (0.12, 0.02), (0.05, 0.028), (0.016, 0.04), (0.0115, 0.06), (0.0115, 0.7), (0.019, 0.71), (0.019, 0.73), (0.0115, 0.74), (0.0115, 1.4), (0.024, 1.41), (0.024, 1.46), (0.0005, 1.462)], "chrome", 14, tint=brass)
        p.lathe([(0.0005, 1.462), (0.013, 1.463), (0.0135, 1.485), (0.022, 1.51), (0.029, 1.54), (0.027, 1.56), (0.014, 1.576), (0.0005, 1.58)], "glaze", 12, tint=(0.95, 0.93, 0.88, 0))
        for s in (-1, 1):  # the bow that waits for a shade
            p.tube([(s * 0.02, 0, 1.45), (s * 0.055, 0, 1.5), (s * 0.05, 0, 1.6), (0, 0, 1.655)], 0.002, "chrome", 4, brass, caps=False)
        p.tube([((0.17 + 0.012 * math.sin(q * 3)) * math.cos(q), (0.17 + 0.012 * math.sin(q * 3)) * math.sin(q), 0.005 + 0.002 * math.sin(q * 2)) for q in np.linspace(0.6, 9.5, 34)], 0.0035, "plastic", 4, srgb("#8a6a3a", "plastic"), caps=False)
    with at(p, (w * 0.72, d - 0.2, 0)):  # books on the floor along the wall, on end, held by a brick
        books(p, -0.5, 0.1, rng, 0.24)
        p.box((0.11, 0.0, 0), (0.2, 0.1, 0.06), "brick", PLAIN, skip="b")
    with at(p, (w * 0.62, d * 0.36, 0), 14):  # Chinese take-away on the carpet
        for dx, s in ((0, 1.0), (0.13, 0.85)):
            p.poly([(dx - 0.045 * s, -0.04, 0), (dx + 0.045 * s, -0.04, 0), (dx + 0.06 * s, -0.055, 0.1 * s), (dx - 0.06 * s, -0.055, 0.1 * s)], "paper", (0.95, 0.93, 0.88, 0))
            p.box((dx - 0.045 * s, -0.04, 0), (dx + 0.045 * s, 0.04, 0.1 * s), "paper", (0.95, 0.93, 0.88, 0), skip="bf")
            p.tube([(dx - 0.05, 0, 0.1 * s), (dx, 0, 0.16 * s), (dx + 0.05, 0, 0.1 * s)], 0.0015, "metal", 3, caps=False)
        for y in (-0.09, -0.1):
            p.tube([(-0.12, y, 0.004), (0.12, y - 0.03, 0.004)], 0.0035, "wood_raw", 4)
    with at(p, (w * 0.12, d * 0.36, 0), 80):  # his boots by the door, still wet: he went out to look, and came back in
        from rooms import boot
        for s in (-1, 1):
            with at(p, (s * 0.07, 0.02 * s, 0), 6 * s):
                boot(p, srgb("#3a3028", "plastic"))
        p.poly([(0.2 * math.cos(q) * (1 + 0.12 * math.sin(3 * q)), 0.17 * math.sin(q) * (1 + 0.1 * math.cos(2 * q)), 0.0015) for q in np.arange(18) / 18 * 6.283], "glass_dark", (1, 0.9, 0.8, 0))


def nursery(c: Room) -> None:
    """couple: the cot, half of it; the muffin tin with the screws; a rabbit that waits already."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("bare", "beige")
    c.dress("none", "")
    yellow = dim(srgb("#d8b040", "plaster"), 0.62)  # yellow won: as far as the roller got
    bare = (0.42, 0.41, 0.36, 0)
    # One sheet over the whole wall: the end of each stroke of the roller, a hand and a half wide, is higher or lower than the last, dry where it left the wall, and between two of them the old white shows through.
    strokes = ((0.0, w * 0.5, 0.0, h), (w * 0.5, w * 0.5 + 0.23, 0.0, h - 0.16), (w * 0.5 + 0.22, w * 0.5 + 0.45, 0.62, h - 0.42), (w * 0.5 + 0.47, w * 0.5 + 0.7, 0.85, 1.95), (w * 0.5 + 0.95, w * 0.5 + 1.17, 1.2, 1.72))
    xs = np.unique(np.round([0, w, *(x + e for a, b, *_ in strokes for x in (a, b) for e in (-0.006, 0.006) if 0 < x + e < w)], 4))
    zs = np.unique(np.round([0, h - 0.02, *np.linspace(0.3, h - 0.3, 9), *(z + e for *_, a, b in strokes for z in (a, b) for e in (-0.05, 0.03) if 0 < z + e < h - 0.02)], 4))
    gx, gz = np.meshgrid(xs, zs)
    paint_ = np.zeros(gx.shape)
    for k, (a, b, lo, hi) in enumerate(strokes):
        ragged = 0.035 * np.sin(gx * 31 + k * 2)
        much = np.clip((gz - lo - ragged) / 0.07 + 1, 0, 1) * np.clip((hi + ragged - gz) / 0.07 + 1, 0, 1)
        paint_ = np.maximum(paint_, ((gx > a - 0.001) & (gx < b + 0.001)) * much * (1 if k < 2 else 0.88 + 0.12 * np.sin(gz * 9 + k)))
    ink = np.array(bare[:3]) + paint_[..., None] * (np.array(yellow[:3]) - np.array(bare[:3]))
    n = len(xs)
    p.add(np.c_[gx.ravel(), np.full(gx.size, d - 0.003), gz.ravel()], [(b * n + a, b * n + a + 1, (b + 1) * n + a + 1, (b + 1) * n + a) for b in range(len(zs) - 1) for a in range(n - 1)], "plaster", np.c_[ink.reshape(-1, 3), np.zeros(gx.size)])
    with c.on("left", d / 2, 0, 0.003):
        quad(p, -d / 2 + 0.02, 0, d / 2, h - 0.02, "plaster", yellow)
    with at(p, (w * 0.5, d - 0.78, 0), -6):
        cot(p)
    # Tools on the floor in the order in which they went wrong
    with at(p, (w * 0.3, d - 1.72, 0), 12):
        sheet_of_steps(p)
        with at(p, (0.1, 0.02, 0.006), 34):
            screwdriver(p)
    with at(p, (w * 0.62, d - 1.78, 0), -14):
        tin(p, rng)
    with at(p, (w * 0.5, d - 2.0, 0), -100):
        screwdriver(p, "#2a5a9a")
    with at(p, (w * 0.42, d - 1.55, 0.0), 40):
        mug(p, srgb("#5a7a94", "trim"))
    # Ladder with the paint on it
    with at(p, (w - 0.42, d - 0.6, 0), -58):
        for s in (-1, 1):
            p.tube([(s * 0.2, -0.28, 0), (s * 0.15, 0, 1.3)], 0.017, "oak", 4, WOOD, caps=False)
            p.tube([(s * 0.2, 0.3, 0), (s * 0.15, 0.03, 1.28)], 0.013, "oak", 4, WOOD, caps=False)
        for i in range(4):
            z = 0.27 + 0.27 * i
            y = -0.28 + 0.28 * z / 1.3
            p.box((-0.18, y - 0.05, z), (0.18, y + 0.05, z + 0.022), "oak", WOOD)
        p.box((-0.19, -0.09, 1.3), (0.19, 0.12, 1.325), "oak", WOOD)
        p.lathe([(0.075, 1.325), (0.08, 1.46), (0.074, 1.46), (0.07, 1.42), (0.001, 1.42)], "chrome", 11, (0, 0.02, 0), srgb("#8a8a8e", "chrome"))
        p.lathe([(0.0805, 1.36), (0.081, 1.43)], "paint", 11, (0, 0.02, 0), srgb("#d8c070"))
    # The shelf that is finished: a rabbit, five books, a lamp like a moon
    with c.on("left", d * 0.62, 1.32):
        p.box((-0.55, -0.2, 0), (0.55, 0, 0.025), "trim", WHITE, skip="k")
        with at(p, (-0.3, -0.1, 0.025), 8):
            rabbit(p)
        with at(p, (0, -0.17, 0.025)):
            books(p, 0.0, 0.24, rng, 0.2)
        ball(p, (0.42, -0.1, 0.115), 0.09, "lit", glow("#ffd9a0", 1.5), 12, 8)
        c.a.lamp("table", (0.42, -0.22, 0.115), 0.16, room=c.name, size=0.08)
    with c.on("back", w * 0.3, 1.6):  # a height chart with nothing on it yet
        quad(p, -0.07, -0.95, 0.07, 0.35, "paper", srgb("#c8d8c0", "paper"), -0.006)
        for i in range(9):
            quad(p, -0.07, -0.85 + 0.13 * i, -0.02 if i % 2 else 0.02, -0.843 + 0.13 * i, "paper", srgb("#3a5a4a", "paper"), -0.0075)
    # The mobile, hung first of all, over a place where no bed is yet
    mx, my = w * 0.5, d - 0.95
    p.tube([(mx, my, h), (mx, my, h - 0.42)], 0.0015, "plastic", 3, caps=False)
    for i, t in enumerate(("#d8a030", "#5a80a8", "#c86a60", "#6a9a5a")):
        q = i * math.pi / 2 + 0.4
        x, y = mx + 0.22 * math.cos(q), my + 0.22 * math.sin(q)
        p.tube([(mx, my, h - 0.42), (x, y, h - 0.44)], 0.004, "wood_raw", 3, caps=False)
        p.tube([(x, y, h - 0.44), (x, y, h - 0.62 - 0.05 * (i % 2))], 0.0012, "plastic", 3, caps=False)
        with at(p, (x, y, h - 0.68 - 0.05 * (i % 2))):
            star(p, 0.065, "paper", srgb(t, "paper"), 0.015)
            with at(p, yaw=180):
                star(p, 0.065, "paper", srgb(t, "paper"), 0.015)
    bulb_on_cord(c, w * 0.42, d * 0.42, 0.34, 0.5)
    # Its mattress leans on the wall, still in its plastic; on the box beside it what has been knitted so far, folded, and a list of names with most of them struck out
    with at(p, (w * 0.13, d - 0.18, 0.012), 0, pitch=-9):
        puff(p, (-0.3, -0.1, 0), (0.3, 0.0, 1.12), 0.045, "plastic", (0.8, 0.82, 0.86, 0), 0.008, 2, skip="kb", wob=0.006)
        for i in range(5):
            for j in range(8):
                x, z = -0.23 + 0.115 * i, 0.12 + 0.125 * j
                p.poly([(x + 0.017 * math.cos(q), -0.113, z + 0.017 * math.sin(q)) for q in np.arange(6) / 6 * 6.283], "paint", srgb(("#7aa0c0", "#d8a0a0", "#d8c070")[(i + j) % 3]))
    with at(p, (w * 0.84, d - 1.35, 0), -16):
        carton(p, 0.46, 0.38, 0.4, rng)
        for i, t in enumerate(("#d8cdb0", "#c8d4dc", "#d8c070", "#dcc0bc")):
            puff(p, (-0.13, -0.1, 0.402 + 0.03 * i), (0.09, 0.08, 0.43 + 0.03 * i), 0.014, "wool", srgb(t, "wool"), 0.004, skip="b")
        for q in (-1, 1):  # and two shoes no longer than a thumb
            with at(p, (0.15 + 0.03 * q, -0.06, 0.402), 8 * q):
                puff(p, (-0.012, -0.032, 0), (0.012, 0.022, 0.02), 0.009, "wool", srgb("#d8cdb0", "wool"), 0.002, skip="b")
                ball(p, (0, -0.012, 0.024), 0.006, "wool", srgb("#8a1c20", "wool"), 5, 2)
    with c.on("back", w * 0.84, 1.42, 0.004), at(p, roll=-3):
        quad(p, -0.1, -0.15, 0.1, 0.15, "paper", (1, 0.97, 0.9, 0))
        for i in range(9):
            z, long = 0.12 - 0.03 * i, (0.11, 0.08, 0.13, 0.1, 0.07, 0.12, 0.09, 0.1, 0.08)[i]
            quad(p, -0.075, z, -0.075 + long, z + 0.009, "paper", srgb(("#28407a", "#8a2a3a")[i % 2], "paper"), -0.0012)
            if i not in (4, 7):
                quad(p, -0.085, z + 0.003, -0.065 + long, z + 0.006, "paper", srgb("#17171a", "paper"), -0.0022)
    with at(p, (0.42, 0.75, 0), 70):  # the big box it came in, open
        carton(p, 0.95, 0.3, 0.62, rng, True)


def rabbit(p: Mesh) -> None:
    """Of grey plush, sitting up, one ear fallen over, a stitched nose, paler inside its ears and down its front."""
    grey, pale = srgb("#b0a494", "wool"), srgb("#d8cdbc", "wool")
    p.lathe(rounded([(0.03, 0.0), (0.075, 0.015), (0.083, 0.06), (0.07, 0.115), (0.045, 0.155), (0.0005, 0.17)], 2), "wool", 14, tint=grey)
    ball(p, (0, -0.03, 0.082), 0.055, "wool", pale, 10, 6, 1.15)
    ball(p, (0, -0.012, 0.212), 0.055, "wool", grey, 13, 8, 0.95)
    ball(p, (0, -0.052, 0.198), 0.026, "wool", pale, 9, 5, 0.8)
    for s in (-1, 1):
        bend = [(s * 0.02, 0, 0.25), (s * 0.028, 0.006, 0.3), (s * 0.034, 0.008, 0.35), (s * 0.034, 0.006, 0.395)] if s < 0 else [(0.022, 0, 0.25), (0.036, 0.004, 0.3), (0.062, -0.004, 0.328), (0.095, -0.014, 0.306)]
        p.tube(bend, [0.013, 0.0195, 0.0185, 0.006], "wool", 9, grey)
        inner = np.array(bend) + (0, -0.0125, 0)
        p.tube(inner[:3], [0.006, 0.0098, 0.007], "wool", 6, pale)
        ball(p, (s * 0.023, -0.0615, 0.221), 0.0068, "plastic", srgb("#101010", "plastic"), 8, 4)
        p.tube([(s * 0.04, -0.02, 0.028), (s * 0.055, -0.08, 0.026), (s * 0.062, -0.132, 0.026)], [0.036, 0.03, 0.022], "wool", 9, grey)
        ball(p, (s * 0.063, -0.142, 0.026), 0.0195, "wool", pale, 8, 5)
        p.tube([(s * 0.052, -0.006, 0.142), (s * 0.078, -0.03, 0.105), (s * 0.07, -0.058, 0.072)], [0.019, 0.02, 0.015], "wool", 8, grey)
    p.lathe([(0.0065, 0.0), (0.0055, 0.003), (0.0005, 0.0045)], "paint", 7, (0, -0.074, 0.2035), srgb("#b06a68"))
    for s in (-1, 1):
        p.tube([(0, -0.0755, 0.201), (0, -0.0765, 0.193), (s * 0.009, -0.0735, 0.187)], 0.0009, "plastic", 3, srgb("#5a4038", "plastic"), caps=False)


def teen(c: Room) -> None:
    """icicles, upstairs: the one room of the house that matches nothing. He is not in it. The screen flies through stars, the headphones lie on the desk, still playing."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("navy", "grey", ceiling=(0.3, 0.3, 0.32, 0))
    c.dress("none", "")
    cx = c.o["window"][0]
    for i, (side, x, z, a, b, what) in enumerate((("back", 0.4, 1.86, 0.27, 0.4, "eclipse"), ("back", 1.02, 1.95, 0.25, 0.34, "guitar"), ("back", 1.64, 1.88, 0.28, 0.38, "wave"), ("left", d * 0.62, 1.9, 0.3, 0.4, "storm"), ("right", d * 0.5, 2.0, 0.4, 0.28, "car"), ("left", d * 0.34, 1.98, 0.22, 0.3, "peaks"))):
        if x < (w if side == "back" else d) - 0.3:
            with c.on(side, x, z, 0.004), at(p, roll=(-2, 3, -1.5, 2, -3, 4)[i]):
                poster(p, a, b, what, rng)
                for s in (-1, 1):  # one corner of tape for each
                    quad(p, s * a - 0.025, b - 0.02, s * a + 0.025, b + 0.012, "paper", (0.75, 0.72, 0.6, 0), -0.008)
    for i in range(7):  # and one on the ceiling, over the bed, with stickers that glow round it
        with at(p, (0.5 + 0.21 * i, d - 0.7 + 0.25 * math.sin(i * 2.1), h - 0.006), 40 * i, pitch=90):
            star(p, 0.035, "lit", glow("#7dff9a", 0.35))
    with at(p, (0.95, d - 1.05, h - 0.005), 10, pitch=90):
        poster(p, 0.3, 0.42, "eclipse", rng)
    # Desk under the right of the window's view: monitor, speakers, a can, the lamp clamped to its edge and off
    dx = min(w - 0.72, cx + 0.55)
    with at(p, (dx, d - 0.02, 0), -2):
        desk(p, 1.25, 0.62, 0.74, "oak", (0.3, 0.24, 0.2, 0))
        with at(p, (-0.08, -0.34, 0.74), 6):
            monitor(p, c("show", "stars"))
        with at(p, (-0.06, -0.52, 0.74), 4):
            keyboard(p)
        for s in (-1, 1):
            p.box((-0.08 + s * 0.31 - 0.055, -0.32, 0.74), (-0.08 + s * 0.31 + 0.055, -0.16, 0.98), "plastic", srgb("#1c1c20", "plastic"), skip="bk")
            for z, r in ((0.8, 0.038), (0.9, 0.022)):
                p.poly([(-0.08 + s * 0.31 + r * math.cos(t), -0.3215, z + 0.01 + r * math.sin(t)) for t in np.arange(10) / 10 * 6.283], "cloth_plain", srgb("#3a3a42", "cloth_plain"))
        for i in range(3):  # cans in a pyramid
            p.lathe([(0.03, 0), (0.033, 0.01), (0.033, 0.11), (0.027, 0.12), (0.001, 0.119)], "chrome", 8, (0.42 + 0.07 * (i % 2) - 0.03 * (i == 2), -0.52, 0.74 + 0.12 * (i == 2)), srgb(("#8a2030", "#2a5a8a", "#8a2030")[i], "chrome"))
        t = np.linspace(0.2, math.pi - 0.2, 9)  # headphones, put down
        p.tube(np.c_[-0.42 + 0.085 * np.cos(t), np.full(9, -0.46), 0.76 + 0.1 * np.sin(t)], 0.008, "plastic", 4, srgb("#17171a", "plastic"))
        for s in (-1, 1):
            with at(p, (-0.42 + s * 0.09, -0.46, 0.779), roll=s * 82):
                p.lathe([(0.0005, -0.012), (0.03, -0.012), (0.036, 0.0), (0.034, 0.013), (0.02, 0.016), (0.0005, 0.012)], "cloth_plain", 14, tint=srgb("#24242a", "cloth_plain"))
        p.box((0.05, -0.12, 0.74), (0.5, 0, 0.76), "paper", (0.5, 0.48, 0.44, 0), skip="bk")
    c.a.lamp("figure", (dx - 0.08, d - 0.75, 1.02), 0.16, (0.35, 0.5, 1.0), 0.16, c.name)
    # From the street one sees what is highest: the wardrobe's top with the slow red lamp on it, an aeroplane on a thread, a pennant of socks on the curtain rail
    wx = min(w - 0.3, dx + 0.62 + 0.36)
    if wx - 0.3 > dx + 0.6:
        p.box((wx - 0.3, d - 0.55, 0), (wx + 0.29, d - 0.01, 1.78), "oak", (0.3, 0.24, 0.2, 0), skip="bk")
    with at(p, (w - 0.32, d - 0.3, 1.78)):
        lava(p)
        c.a.lamp("figure", (0, -0.14, 0.24), 0.14, (1.0, 0.22, 0.12), 0.05, c.name)
    with at(p, (cx - 0.35, d * 0.36, h - 0.42), 38, roll=16, scale=1.6):
        grey = srgb("#8a8d92")
        p.tube([(0, -0.17, 0), (0, -0.1, 0.012), (0, 0.17, 0.008)], [0.012, 0.024, 0.008], "paint", 7, grey)
        p.box((-0.23, -0.08, 0.0), (0.23, -0.01, 0.008), "paint", grey)
        p.box((-0.08, 0.13, 0.006), (0.08, 0.17, 0.012), "paint", srgb("#a02820"))
        p.box((-0.004, 0.12, 0.01), (0.004, 0.17, 0.07), "paint", srgb("#a02820"))
        for s in (-1, 1):
            p.poly([(s * 0.15 + 0.028 * math.cos(t), -0.045 + 0.028 * math.sin(t), -0.0008) for t in -np.arange(9) / 9 * 6.283], "paint", srgb("#a02820"))
    p.tube([(cx - 0.35, d * 0.36, h - 0.4), (cx - 0.35, d * 0.36, h)], 0.0015, "plastic", 3, caps=False)
    c.a.sound("hum", (dx, d - 0.4, 0.4))
    # A shelf over it: games, trophies turned to the wall
    with c.on("back", dx, 1.62):
        p.box((-0.6, -0.22, 0), (0.6, 0, 0.025), "oak", (0.3, 0.24, 0.2, 0), skip="k")
        with at(p, (0, -0.19, 0.025)):
            books(p, -0.57, 0.08, rng, 0.25)
        for x, tall in ((0.22, 0.24), (0.36, 0.17), (0.48, 0.2)):
            p.lathe([(0.035, 0), (0.035, 0.03), (0.01, 0.04), (0.01, tall * 0.45), (0.04, tall * 0.7), (0.045, tall)], "chrome", 8, (x, -0.11, 0.025), srgb("#b08a40", "chrome"))
    # A string of red minis under the ceiling, his only concession
    pts = [(0.15 + (w - 0.3) * i / 16, d - 0.02, h - 0.14 - 0.06 * abs(math.sin(i * 0.8))) for i in range(17)]
    p.tube(pts, 0.0028, "rubber", 3, (0.3, 0.5, 0.3, 0), caps=False)
    for i, q in enumerate(pts):
        c.a.bulb("mini", "red", (q[0], q[1] - 0.012, q[2]), (0.2 * (-1) ** i, -0.6, -0.6), string=35)
    # Bed under the posters, never made; the guitar; what he wore
    with c.on("left", d - 0.55):
        from rooms import bed
        bed(c, 0.98, 1.95, "plain", "oak", (0.3, 0.24, 0.2, 0), slept=True, pillows=1)
    with at(p, (w - 0.06, d * 0.6, 0), -90):
        guitar(p)
    with at(p, (w * 0.45, d * 0.42, 0)):
        heap(p, rng, 0.26, ("#24304a", "#3a3a3e", "#7a2a2a", "#8a8478"), 4)
    with c.on("right", d * 0.22):  # shut, and his coat over the top of it
        door(p, dark=False)
        for i in range(3):
            quad(p, -0.16 + 0.02 * i, 1.32 + 0.09 * i, 0.16 - 0.03 * i, 1.39 + 0.09 * i, "paper", srgb("#d8b820" if i % 2 == 0 else "#17171a", "paper"), -0.03)


def foyer(c: Room) -> None:
    """icicles: two storeys of hall over the front door. A gallery runs across at the back with a garland on its rail; family portraits hang there in one kind of frame, three heads in each. h is to the upper ceiling."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    up = float(c("landing", 2.72))
    c.shell("cream", "wood")
    c.dress("none", "")
    white: Tint = (0.56, 0.55, 0.52, 0)
    gy = d - 1.35  # the gallery's edge
    p.box((0, gy, up - 0.28), (w, d, up), "plaster", (0.42, 0.4, 0.36, 0), skip="klrt")
    level(p, 0, gy, w, d, up, "carpet", (0.46, 0.45, 0.43, 0))
    p.box((0, gy - 0.02, up - 0.06), (w, gy, up + 0.03), "trim", white, skip="lr")
    # Rail and balusters, a post at each end of the stair's gap
    sx = w * 0.62
    top = up + 0.92
    for i in range(round(sx / 0.115)):
        x = 0.06 + 0.115 * i
        if x < sx:
            p.tube([(x, gy + 0.04, up), (x, gy + 0.04, up + 0.3), (x, gy + 0.04, up + 0.6), (x, gy + 0.04, top - 0.03)], [0.013, 0.019, 0.012, 0.014], "trim", 5, white, caps=False)
    p.tube([(0, gy + 0.04, top), (sx, gy + 0.04, top)], 0.032, "walnut", 7, (0.7, 0.6, 0.5, 0), caps=False)
    p.box((sx - 0.05, gy - 0.01, up - 0.3), (sx + 0.05, gy + 0.09, top + 0.08), "trim", white)
    ball(p, (sx, gy + 0.04, top + 0.13), 0.055, "walnut", (0.7, 0.6, 0.5, 0), 9, 5)
    # The flight comes up along the right wall toward the back
    n = 14
    rise, run = up / n, min(0.27, (gy - 0.35) / 11)
    x0 = sx + 0.07
    for i in range(n):
        z, y = i * rise, gy - (n - 1 - i) * run - 0.004
        if y < 0.1:
            continue
        quad(p, x0, z, w, z + rise, "trim", white, y)
        if i < n - 1:
            level(p, x0, y, w, y + run, z + rise, "carpet", (0.36, 0.09, 0.09, 0))
        p.poly([(x0, y + run, 0), (x0, y, 0), (x0, y, z + rise), (x0, y + run, z + rise)], "trim", white)
        for s in (0.25, 0.75):
            p.tube([(x0 + 0.03, y + run * s, z + rise), (x0 + 0.03, y + run * s, z + rise + 0.86 - rise * (1 - s))], 0.012, "trim", 4, white, caps=False)
    p.tube([(x0 + 0.03, gy - (n - 1) * run, rise + 0.86), (x0 + 0.03, gy + 0.02, up + 0.9)], 0.032, "walnut", 6, (0.7, 0.6, 0.5, 0), caps=False)
    garland(c.a, rng, [(sx * i / 20, gy - 0.02, top - 0.03 - 0.14 * abs(math.sin(i / 20 * 3 * math.pi))) for i in range(21)], "warm", every=0.1, thick=0.075, bows=(0.0, 1 / 3, 2 / 3, 1.0), step=0.07)
    # Portraits, year after year, all in one kind of frame: a father, a mother, a girl. One frame is gone from its nail; its place is paler.
    for i in range(5):
        with c.on("back", 0.3 + 0.52 * i, up + 1.52):
            if i == 3:
                quad(p, -0.16, -0.2, 0.16, 0.2, "plaster", (0.5, 0.47, 0.4, 0), -0.002)
                p.tube([(0, -0.02, 0.17), (0, 0, 0.17)], 0.004, "metal", 4)
            elif 0.3 + 0.52 * i < w - 0.2:
                picture(p, 0.36, 0.44, "family", rng, "metal", srgb("#a8843c", "metal"), 0.035)
    with c.on("left", d * 0.45, up + 0.95):
        picture(p, 0.95, 0.7, "abstract", rng, "metal", srgb("#a8843c", "metal"), 0.05)
    with c.on("left", d - 0.6, up):
        door(p, w=0.7)
    with c.on("back", w * 0.3):
        door(p, w=0.8)
    with at(p, (0.32, gy - 0.5, 0), 90):  # below, a table with a bowl of one colour of balls
        table(p, 0.9, 0.34, 0.78, "walnut", (0.75, 0.65, 0.55, 0), legs="turned")
        p.lathe([(0.05, 0.78), (0.055, 0.79), (0.11, 0.82), (0.142, 0.87), (0.15, 0.925), (0.145, 0.925), (0.13, 0.86)], "chrome", 22, tint=srgb("#a8843c", "chrome"))
        for i in range(9):
            ball(p, (0.08 * math.cos(i * 2.4), 0.08 * math.sin(i * 2.4), 0.92 + 0.02 * (i % 3)), 0.035, "chrome", srgb("#8a1c20", "chrome"), 11, 7)
    # The chandelier: brass, eight candles in two rings
    ch = up + 1.0
    with at(p, (w * 0.5, d * 0.34, ch)):
        brass = srgb("#b08a40", "chrome")
        p.lathe(rounded([(0.001, -0.12), (0.016, -0.1), (0.012, -0.08), (0.07, 0.0), (0.025, 0.06), (0.042, 0.12), (0.014, 0.2), (0.027, 0.42), (0.008, 0.5)], 2), "chrome", 10, tint=brass)
        p.tube([(0, 0, 0.5), (0, 0, h - ch)], 0.008, "chrome", 4, brass, caps=False)
        for i in range(8):
            q = i * math.pi / 4 + 0.2
            u = np.array([math.cos(q), math.sin(q), 0])
            p.tube([u * 0.04, u * 0.18 - (0, 0, 0.08), u * 0.27 - (0, 0, 0.075), u * 0.34 - (0, 0, 0.035), u * 0.38 + (0, 0, 0.03)], 0.008, "chrome", 7, brass, caps=False)
            with at(p, u * 0.38 + (0, 0, 0.03)):
                p.lathe([(0.008, -0.012), (0.026, -0.002), (0.038, 0.009), (0.0115, 0.006)], "chrome", 12, tint=brass)
                p.lathe([(0.0115, 0.006), (0.0105, 0.1)], "plastic", 9, tint=srgb("#d8ccb0", "plastic"))
                flame_bulb(p, 0.1, 1.08)
        for i in range(4):
            q = i * math.pi / 2 + 0.6
            c.a.lamp("ceiling", (0.33 * math.cos(q), 0.33 * math.sin(q), 0.16), 0.15, room=c.name, size=0.03)
    c.a.sound("clock", (0.4, d * 0.5, 1.6))


def alone(c: Room) -> None:
    """blue: one plate, two settings. A record that has run out. Her coat by the door, with snow on it that has not melted."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("slate", "wood")
    c.dress("none", "")
    tx, ty, tz = w * 0.5, d * 0.47, 0.75
    with at(p, (tx, ty, 0)):
        table(p, 1.05, 0.78, tz, "oak", WOOD, legs="turned")
        cells(p, lambda u, v: np.c_[(u - 0.5) * 0.74, (v - 0.5) * 0.74, tz + 0.002 + 0 * u], 6, 6, "cloth_plain", lambda i, j: srgb("#5a7aa0" if (i + j) % 2 else "#c8ccd0", "cloth_plain"), False)
    for s in (-1, 1):  # his to the left, eaten; hers to the right, laid and untouched
        with at(p, (tx + s * 0.32, ty, tz + 0.003), s * 90):
            for x_, long in ((-0.16, 0.19), (0.155, 0.21), (0.18, 0.18)):
                p.box((x_ - 0.006, -long / 2, 0.001), (x_ + 0.006, long / 2, 0.004), "chrome", skip="b")
            if s < 0:
                plate(p, 0.128, (0.6, 0.59, 0.56, 0), srgb("#4a6a94", "trim"), 14)
                for i in range(4):
                    ball(p, (0.03 * math.cos(i * 2), 0.03 * math.sin(i * 2), 0.012), 0.016, "paint", srgb(("#8a5a2a", "#4a6a2c", "#8a5a2a", "#c8a868")[i]), 5, 3, 0.5)
            else:
                with at(p, (0, 0, 0.002)):  # a napkin folded where the plate would be
                    p.poly([(-0.06, -0.09, 0.004), (0.06, -0.09, 0.004), (0.0, 0.09, 0.01)], "cloth_plain", srgb("#4a6a94", "cloth_plain"))
            with at(p, (0.13, 0.15, 0)):
                tumbler(p, rng, 0.3 if s < 0 else 0.75, "#7a1420", 0.12)
        with at(p, (tx + s * (0.86 if s < 0 else 0.66), ty + (0.12 if s < 0 else 0), 0), -s * 90 + (24 if s < 0 else 0)):
            chair(p, "ladder", "oak", WOOD, srgb("#40587f", "cloth_plain"))
    with at(p, (tx, ty + 0.12, tz + 0.003)):
        p.lathe([(0.04, 0), (0.04, 0.01), (0.012, 0.02), (0.014, 0.05)], "chrome", 8, tint=srgb("#a8a8ac", "chrome"))
        with at(p, (0, 0, 0.045)):
            candle(c.a, c.name, 0.13, 0.011, srgb("#3a5a90", "plastic"), 0.05)
    # The record player on its cabinet, the sleeves beside it, one leaning by itself
    with c.on("back", w * 0.64):
        p.box((-0.55, -0.44, 0.08), (0.55, 0, 0.66), "walnut", (0.8, 0.7, 0.6, 0), skip="kb")
        for x0, x1 in ((-0.54, -0.18), (0.18, 0.54)):  # cloth over the loudspeakers
            quad(p, x0 + 0.03, 0.13, x1 - 0.03, 0.62, "cloth_plain", srgb("#6a5a44", "cloth_plain"), -0.442)
        for i in range(11):
            x = -0.15 + 0.028 * i
            quad(p, x, 0.14, x + 0.02, 0.46, "paper", srgb(("#5a2420", "#23384f", "#8a7a5c", "#2e4632", "#c8b890")[i * 3 % 5], "paper"), -0.446)
        with at(p, (0.12, -0.23, 0.66)):
            turntable(p)
            c.a.sound("music", (0, 0, 0.1))
        with at(p, (-0.36, -0.11, 0.66), 5, pitch=-9):
            record(p, "lp_winter")
    with c.on("back", w * 0.64, 1.62):  # she, in that coat; and the one lamp that is always on beside it
        picture(p, 0.44, 0.56, "bluecoat", rng, "metal", srgb("#a8a8ac", "metal"), 0.04)
    with at(p, (w - 0.3, d - 0.3, 0)):
        table(p, 0.42, 0.42, 0.62, "walnut", (0.75, 0.65, 0.55, 0), legs="turned")
        with at(p, (0, 0, 0.62)):
            lamp_table(c.a, c.name, "ginger", 0.62, 0.42, c.lit("lamp"))
        flex(p, [(-0.03, 0.06, 0.627), (-0.1, 0.23, 0.622), (-0.24, 0.25, 0.4), (-0.27, 0.24, 0.12), (-0.29, 0.25, 0.14), (-0.3, 0.279, 0.3)])
    # The door on the left with the coat beside it
    with c.on("left", d * 0.62):
        door(p, w=0.76)
    from rooms import boot, coat
    with c.on("back", w * 0.21, 1.72):
        p.bevel_box((-0.36, -0.024, -0.055), (0.36, 0, 0.055), 0.008, "oak", WOOD)
        for x in (-0.24, 0.0, 0.24):
            p.tube([(x, -0.02, 0.0), (x, -0.075, -0.012), (x, -0.095, 0.0), (x, -0.1, 0.028)], 0.0065, "chrome", 7, srgb("#a87c34", "chrome"))
        with at(p, (0.0, -0.034, -0.012)):
            coat(p, srgb("#4a78c8", "cloth_plain"), 1.04, rng, 0.4)
            frost(p, 0.4, 1.04)  # it has not melted
        with at(p, (0.24, -0.09, 0.03), pitch=8):
            p.lathe(rounded([(0.098, -0.052), (0.104, -0.036), (0.104, -0.012), (0.098, 0.0), (0.09, 0.035), (0.06, 0.07), (0.0005, 0.086)], 2), "wool", 16, tint=srgb("#c8d0dc", "wool"))
            ball(p, (0, 0, 0.096), 0.026, "wool", srgb("#e0e4ea", "wool"), 10, 6)
    with at(p, (w * 0.21, d - 0.24, 0), 2):
        for q in (-1, 1):
            with at(p, (q * 0.062, 0, 0.002), 5 * q, scale=0.82):
                boot(p, srgb("#4a5a8a", "plastic"))
        for i in range(9):  # a little of it on the floor, before them
            r = 0.012 + 0.009 * (i % 3)
            ball(p, (0.17 * math.cos(i * 2.4) * (0.6 + 0.1 * (i % 4)), -0.2 + 0.07 * math.sin(i * 2.4), 0.0), r, "snow", (0.5, 0.5, 0.5, 0), 7, 4, 0.5)
    with c.on("right", d * 0.55, 1.55):
        picture(p, 0.72, 0.52, "sea", rng, "metal", srgb("#8a8a90", "metal"), 0.045)
    for i in range(12):  # blue here too, along the shelf of the window at the back
        x = w * 0.36 + (w * 0.58) * i / 11
        c.a.bulb("c7", "blue", (x, d - 0.03, h - 0.1 - 0.04 * abs(math.sin(i * 1.0))), (0, -0.5, -1), string=36)
    p.tube([(w * 0.34 + (w * 0.62) * i / 22, d - 0.025, h - 0.085 - 0.04 * abs(math.sin(i * 0.5))) for i in range(23)], 0.003, "rubber", 3, (0.3, 0.5, 0.3, 0), caps=False)


def tool_shape(kind: str, x: float, z: float, wide: float, tall: float) -> list[tuple[float, float]]:
    """The outline of a tool that hangs with its upper left corner at x, z, a finger's breadth outside it."""
    e, u = 0.008, x + wide / 2
    if kind in ("hammer", "gap"):
        w_ = wide if kind == "hammer" else 0.13
        a = u - w_ / 2
        return [(a - e, z + e), (a - e, z - 0.045 - e), (u - 0.016 - e, z - 0.05 - e), (u - 0.018 - e, z - tall - e), (u + 0.018 + e, z - tall - e), (u + 0.016 + e, z - 0.05 - e), (a + w_ + e, z - 0.04 - e), (a + w_ + e, z + e)]
    if kind == "saw":
        return [(x - e, z + e), (x - e, z - 0.13 - e), (x + 0.11, z - 0.13 - e), (x + 0.13, z - 0.105 - e), (x + wide + e, z - 0.04 - e), (x + wide + e, z + e)]
    if kind == "square":
        return [(x - e, z + e), (x - e, z - tall - e), (x + 0.03 + e, z - tall - e), (x + 0.03 + e, z - 0.03 - e), (x + wide + e, z - 0.03 - e), (x + wide + e, z + e)]
    k = 0.022 if kind == "driver" else 0.036
    return [(u - k, z + e), (u - k, z - tall * 0.45), (u - k * (0.5 if kind == "driver" else 1), z - tall - e), (u + k * (0.5 if kind == "driver" else 1), z - tall - e), (u + k, z - tall * 0.45), (u + k, z + e)]


def tool(p: Mesh, kind: str, x: float, z: float, wide: float, tall: float, i: int) -> None:
    """Hanging by its head or its grip, back at y 0."""
    u = x + wide / 2
    steel = (0.36, 0.36, 0.38, 0)
    if kind == "hammer":
        p.tube([(u, -0.016, z - 0.02), (u, -0.016, z - 0.1), (u, -0.016, z - tall * 0.6), (u, -0.016, z - tall)], [0.0095, 0.01, 0.0135, 0.0125], "oak", 10, (0.62, 0.5, 0.38, 0))
        p.tube([(x + 0.012, -0.016, z - 0.024), (x + 0.03, -0.016, z - 0.024), (x + 0.036, -0.016, z - 0.024), (u + 0.018, -0.016, z - 0.024)], [0.0165, 0.0165, 0.011, 0.0135], "metal", 12, steel)
        for s in (-1, 1):  # the claw
            p.tube([(u + 0.01, -0.016 + s * 0.005, z - 0.022), (x + wide - 0.03, -0.016 + s * 0.007, z - 0.02), (x + wide - 0.006, -0.016 + s * 0.009, z - 0.042)], [0.0115, 0.0085, 0.004], "metal", 7, steel)
    elif kind == "saw":
        blade = [(x + 0.09, -0.008, z - 0.112), (x + wide, -0.008, z - 0.036), (x + wide, -0.008, z - 0.004), (x + 0.09, -0.008, z - 0.002)]
        p.poly(blade, "chrome", (0.44, 0.44, 0.46, 0))
        n = 24
        for q in range(n):  # its teeth
            a, b = (np.array(blade[0]) + (np.array(blade[1]) - np.array(blade[0])) * e / n for e in (q, q + 1))
            p.poly([a, (a + b) / 2 - (0, 0, 0.0055), b], "chrome", (0.44, 0.44, 0.46, 0))
        slab_ = [(0.0, -0.02), (0.012, -0.004), (0.05, 0.0), (0.105, -0.002), (0.112, -0.03), (0.105, -0.108), (0.07, -0.13), (0.02, -0.126), (0.004, -0.1), (0.014, -0.06)]
        with at(p, (x, -0.02, z)):
            slab(p, slab_[::-1], 0.02, "oak", (0.62, 0.46, 0.32, 0))
            p.poly([(0.058 + 0.022 * math.cos(q), -0.0008, -0.064 + 0.034 * math.sin(q)) for q in np.arange(12) / 12 * 6.283], "paint", (0.05, 0.035, 0.025, 0))
    elif kind == "driver":
        dye = srgb(("#c8501c", "#c8a020", "#2a5a9a")[i % 3], "plastic")
        with at(p, (u, -0.016, z - tall * 0.45)):
            p.lathe([(0.0055, 0.0), (0.009, 0.006), (0.0105, 0.016), (0.0145, 0.03), (0.0148, tall * 0.36), (0.012, tall * 0.43), (0.0005, tall * 0.45)], "plastic", 12, tint=dye)
        p.tube([(u, -0.016, z - tall * 0.44), (u, -0.016, z - tall + 0.012)], 0.0034, "chrome", 7)
        p.box((u - 0.0045, -0.0172, z - tall), (u + 0.0045, -0.0148, z - tall + 0.014), "chrome")
    elif kind == "square":
        p.bevel_box((x, -0.02, z - tall), (x + 0.034, -0.002, z), 0.003, "oak", (0.55, 0.38, 0.26, 0))
        p.box((x + 0.03, -0.012, z - 0.036), (x + wide, -0.009, z - 0.002), "chrome", (0.44, 0.44, 0.46, 0))
        for q in range(9):
            quad(p, x + 0.045 + 0.017 * q, z - 0.014, x + 0.0462 + 0.017 * q, z - 0.003, "paint", (0.04, 0.04, 0.04, 0), -0.0125)
    elif kind == "pliers":
        grip = srgb("#a82820", "plastic")
        for s in (-1, 1):
            p.tube([(u - s * 0.006, -0.014, z - tall * 0.24), (u + s * 0.013, -0.014, z - tall * 0.42), (u + s * 0.021, -0.014, z - tall * 0.66), (u + s * 0.017, -0.014, z - tall)], [0.007, 0.0085, 0.009, 0.0085], "plastic", 9, grip)
            p.tube([(u + s * 0.008, -0.014, z - tall * 0.26), (u + s * 0.0075, -0.014, z - tall * 0.1), (u + s * 0.003, -0.014, z)], [0.009, 0.0075, 0.0035], "metal", 8, steel)
        with at(p, (u, -0.02, z - tall * 0.25), pitch=90):
            p.lathe([(0.0135, -0.008), (0.0135, 0.003), (0.005, 0.0045), (0.0005, 0.0045)], "metal", 12, tint=steel)
    else:  # wrench: a jaw, a flat shank, a ring
        with at(p, (0, -0.012, 0)):
            slab(p, [(u - 0.008, z - tall + 0.02), (u + 0.008, z - tall + 0.02), (u + 0.007, z - 0.036), (u + 0.019, z - 0.022), (u + 0.018, z), (u + 0.0075, z - 0.004), (u + 0.007, z - 0.018), (u - 0.007, z - 0.018), (u - 0.0075, z - 0.004), (u - 0.018, z), (u - 0.019, z - 0.022), (u - 0.007, z - 0.036)], 0.006, "chrome", (0.44, 0.44, 0.46, 0))
        with at(p, (u, -0.009, z - tall + 0.014), pitch=90):
            p.lathe([(0.008, -0.004), (0.017, -0.004), (0.0175, 0.0), (0.017, 0.004), (0.008, 0.004)], "chrome", 14, tint=(0.44, 0.44, 0.46, 0))


def bench(c: Room) -> None:
    """engineer: a lamp over a locomotive with its wires hanging out. Every tool has its outline on the board, and one outline is empty."""
    p, w, d, _h, _rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("bare", "lino")
    c.dress("none", "")
    bw, by, bz = w - 0.12, d - 0.68, 0.88
    p.box((0.06, by, bz - 0.06), (0.06 + bw, d, bz), "wood_raw", (0.62, 0.5, 0.36, 0), skip="kb")
    for x in (0.1, w - 0.2):
        p.box((x, by + 0.03, 0), (x + 0.09, by + 0.12, bz - 0.06), "wood_raw", (0.5, 0.4, 0.3, 0), skip="bt")
    p.box((0.1, by + 0.06, 0.2), (w - 0.1, d, 0.24), "wood_raw", (0.5, 0.4, 0.3, 0), skip="k")
    for i in range(4):  # boxes below, each with its label
        x = 0.24 + (w - 0.5) * i / 4
        p.box((x, by + 0.12, 0.24), (x + (w - 0.6) / 4.3, d - 0.1, 0.52), "paper", dim(srgb("#a88454", "paper"), 0.9 + 0.08 * (i % 3)), skip="kb")
        quad(p, x + 0.08, 0.34, x + 0.24, 0.42, "paper", (0.95, 0.93, 0.86, 0), by + 0.118)
        quad(p, x + 0.1, 0.375, x + 0.2, 0.383, "paper", srgb("#2a3a6a", "paper"), by + 0.117)
    # The board: pegs, tools, their outlines in white
    with c.on("back", w * 0.5):
        board = srgb("#8a6440", "paint")
        p.box((-w * 0.46, -0.012, 1.08), (w * 0.46, 0, 1.92), "paint", board, skip="k")
        for a, b in ((1.06, 1.085), (1.915, 1.94)):
            p.box((-w * 0.465, -0.02, a), (w * 0.465, 0, b), "oak", WOOD, skip="k")
        nx, nz = int(w * 0.9 / 0.0762), 11  # holes three inches apart, each a dark point
        for ix in range(nx):
            for iz in range(nz):
                x0, z0 = -w * 0.45 + 0.03 + ix * 0.0762, 1.12 + iz * 0.0762
                p.poly([(x0 - 0.0045, -0.0126, z0), (x0, -0.0126, z0 - 0.0045), (x0 + 0.0045, -0.0126, z0), (x0, -0.0126, z0 + 0.0045)], "paint", dim(board, 0.25))
        outline = (0.8, 0.78, 0.7, 0)
        x = -w * 0.42
        for i, (kind, tall) in enumerate((("hammer", 0.3), ("saw", 0.24), ("pliers", 0.2), ("gap", 0.27), ("driver", 0.24), ("driver", 0.2), ("driver", 0.17), ("square", 0.26), ("pliers", 0.17), ("hammer", 0.22), ("wrench", 0.26), ("wrench", 0.21))):
            z, wide = 1.78 - 0.4 * (i // 7), {"saw": 0.42, "hammer": 0.16, "square": 0.2}.get(kind, 0.075)
            if i == 7:
                x = -w * 0.42
            if x + wide > w * 0.45:
                continue
            u, y = x + wide / 2, -0.014
            shape = tool_shape(kind, x, z, wide, tall)
            for a, b in zip(shape, [*shape[1:], shape[0]]):  # drawn round once with a white pen
                way = np.array([b[1] - a[1], a[0] - b[0]]) / max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-6) * 0.0045
                p.poly([(a[0] + way[0], -0.0136, a[1] + way[1]), (b[0] + way[0], -0.0136, b[1] + way[1]), (b[0] - way[0], -0.0136, b[1] - way[1]), (a[0] - way[0], -0.0136, a[1] - way[1])][::-1], "paint", outline if kind == "gap" else dim(outline, 0.8))
            if kind != "gap":
                p.tube([(u, -0.012, z - 0.03), (u, y - 0.062, z - 0.03), (u, y - 0.066, z - 0.012)], 0.003, "chrome", 5)  # its peg
                with at(p, (0, y - 0.02, 0), scale=(1, 1.5, 1)):  # a finger's breadth off the board, so that each throws a shadow on it
                    tool(p, kind, x, z, wide, tall, i)
            x += wide + 0.055
    # What he is at
    lx = w * 0.46
    with at(p, (lx + 0.05, by + 0.26, bz), -4):
        level(p, -0.3, -0.19, 0.32, 0.17, 0.002, "linoleum", srgb("#3a6a54", "linoleum"))
        for i in range(5):
            level(p, -0.28 + 0.14 * i, -0.18, -0.278 + 0.14 * i, 0.16, 0.0027, "paint", (0.5, 0.6, 0.5, 0))
        with at(p, (0, -0.02, 0.0025), 8, scale=1.5):
            rails(p, 0.36)
            with at(p, (0, 0, 0.0062)):
                loco(p, 0.5)
        with at(p, (0.28, -0.1, 0.0), 40):  # the iron in its spring
            p.tube([(0, 0, 0.03), (0.03, 0, 0.05), (0.15, 0, 0.1)], [0.003, 0.008, 0.013], "metal", 6, srgb("#3a3a3e", "metal"))
            p.tube([(0.02 + 0.0045 * i, 0.018 * math.cos(i * 1.3), 0.05 + 0.002 * i + 0.018 * math.sin(i * 1.3)) for i in range(24)], 0.0016, "chrome", 3, caps=False)
            ball(p, (0, 0, 0.03), 0.0045, "lit", glow("#ff7a28", 2.5), 5, 3)
    with at(p, (lx - 0.42, by + 0.3, bz), 14):
        level(p, -0.15, -0.11, 0.15, 0.11, 0.003, "paper", srgb("#2a4a8a", "paper"))  # the drawing it is built from
        for q in ((-0.12, -0.02, 0.1, -0.015), (-0.12, 0.05, 0.1, 0.055), (-0.12, -0.02, -0.115, 0.055), (0.095, -0.02, 0.1, 0.055), (-0.08, -0.05, -0.04, -0.045), (0.02, -0.05, 0.06, -0.045)):
            level(p, *q, 0.0038, "paper", (0.8, 0.85, 0.95, 0))
    with at(p, (lx + 0.62, by + 0.2, bz), 30):
        mug(p, srgb("#2f5a44", "trim"))
    with at(p, (min(w - 0.3, lx + 0.95), d - 0.2, bz), -12):  # the radio, turned low
        p.box((-0.15, -0.06, 0), (0.15, 0.05, 0.17), "plastic", srgb("#5a2a20", "plastic"), skip="bk")
        quad(p, 0.0, 0.1, 0.13, 0.145, "lit", glow("#ffb050", 0.9), -0.0615)
        p.poly([(-0.075 + 0.055 * math.cos(t), -0.0615, 0.085 + 0.055 * math.sin(t)) for t in np.arange(12) / 12 * 6.283], "cloth_plain", srgb("#c8b890", "cloth_plain"))
        c.a.sound("music", (0, 0, 0.1))
    with at(p, (lx - 0.12, d - 0.16, bz)):
        k = steam_iron_lamp(p, 0.5, 0.56)
        c.a.lamp("table", k, 0.95, room=c.name, size=0.04)
    # Drawers for what is small, all labelled; the shelf of finished engines above; a clock
    with c.on("left", d - 0.36, bz):
        p.box((-0.25, -0.2, 0), (0.25, 0, 0.42), "metal", srgb("#4a5a68", "metal"), skip="kb")
        for i in range(20):
            x, z = -0.2 + 0.1 * (i % 5), 0.02 + 0.1 * (i // 5)
            quad(p, x - 0.045, z, x + 0.045, z + 0.088, "plastic", srgb("#8a8a80", "plastic") if i != 13 else srgb("#3a3a38", "plastic"), -0.202)
            quad(p, x - 0.025, z + 0.012, x + 0.025, z + 0.032, "paper", (0.95, 0.93, 0.86, 0), -0.204)
    with c.on("back", w * 0.5, 2.03):
        p.box((-w * 0.46, -0.16, 0), (w * 0.46, 0, 0.02), "oak", WOOD, skip="k")
        for i, (t, x) in enumerate((("#1f4a34", -0.36), ("#8a2420", -0.02), ("#24406e", 0.3))):
            with at(p, (w * x, -0.08, 0.02), scale=1.25):
                rails(p, 0.32)
                with at(p, (0, 0, 0.0062)):
                    loco(p, 1.0, t, both=False) if i != 1 else wagon(p, t, both=False)
    with c.on("right", d * 0.62, 1.75):
        wall_clock(p, 0.15, 11, 52)
    with c.on("right", d * 0.36, 1.5):  # the shift plan: nights marked, and tonight with a ring round it
        quad(p, -0.2, -0.28, 0.2, 0.28, "paper", (0.98, 0.95, 0.88, 0), -0.004)
        for i in range(28):
            x, z = -0.16 + 0.053 * (i % 7), 0.16 - 0.1 * (i // 7)
            quad(p, x - 0.021, z - 0.04, x + 0.021, z + 0.04, "paper", srgb("#3a5a94" if (i // 4) % 2 else "#c8c0ac", "paper"), -0.0055)
    with at(p, (w * 0.52, d - 1.05, 0), 196):
        table(p, 0.36, 0.36, 0.62, "oak", WOOD, over=0.02)
        puff(p, (-0.18, -0.18, 0.62), (0.18, 0.18, 0.67), 0.03, "cloth_plain", srgb("#6a3418", "cloth_plain"), 0.012, skip="b")
    c.a.sound("clock", (w - 0.1, d * 0.62, 1.75))


def hat(p: Mesh, tint: Tint) -> None:
    """Knitted, its brim turned up, slumped to one side, a bobble."""
    n = 14
    a = np.arange(n + 1) / n * 2 * math.pi
    rows = [np.c_[r * np.cos(a) + 0.03 * k, r * np.sin(a), np.full(n + 1, z) + 0.004 * np.sin(a * 3) * k] for r, z, k in ((0.088, 0.0, 0), (0.106, 0.008, 0), (0.108, 0.036, 0), (0.1, 0.044, 0), (0.093, 0.04, 0.05), (0.096, 0.07, 0.2), (0.08, 0.108, 0.6), (0.045, 0.13, 1.1), (0.001, 0.134, 1.3))]
    tone = np.repeat((0.6, 1.1, 1.15, 0.9, 0.6, 1.0, 1.05, 1.1, 1.1), n + 1) * np.tile(np.where(np.arange(n + 1) % 2, 1.06, 0.92), 9)
    p.add(np.vstack(rows), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(8) for i in range(n)], "wool", np.c_[np.clip(np.outer(tone, tint[:3]), 0, 1), np.zeros(len(tone))], smooth=True)
    ball(p, (0.04, 0, 0.148), 0.026, "wool", dim(tint, 1.5), 9, 6)


def coats_on_bed(c: Room) -> None:
    """party: the room where the coats are. Twenty of them, and not one has been fetched."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    c.shell("sage", "beige")
    c.dress("tied", "#b8a888")
    from rooms import bed, coat, drawers
    bx = w * 0.5
    with c.on("back", bx):
        bed(c, 1.5, 1.95, "stars", "oak", WOOD, slept=False)
    with at(p, (bx, d * 0.45, c.h)):  # the ceiling light, for whoever comes to look for theirs
        dome(p, [(0.0005, -0.132), (0.055, -0.127), (0.105, -0.108), (0.145, -0.075), (0.16, -0.045), (0.15, -0.015)], (0.05, 0, -0.06), "#ffcf94", 2.4, 18, inside=False)
        p.lathe([(0.012, -0.146), (0.014, -0.136), (0.0005, -0.13)][::-1], "chrome", 7, tint=srgb("#b08a40", "chrome"))
        c.a.lamp("ceiling", (0, 0, -0.17), 0.42, room=c.name, size=0.09)
    dyes = ("#a82428", "#34569a", "#c8b088", "#5a7050", "#c8823a", "#6a3a6a", "#3a3a40", "#d8cdb0", "#7a90a4", "#9a4a30", "#3a7a6c", "#c8a45a", "#8a8478", "#b05a6a")
    # Thrown on their backs one over another, hems and sleeves hanging over the foot and the sides
    for k in range(14):
        layer = k // 5
        a = (k * 137.5) % 360 if layer else (0, 24, -20, 176, 200)[k]
        x, y = bx + (-0.5, 0.05, 0.52, -0.3, 0.35)[k % 5] * (1 - 0.18 * layer), d - 1.0 + (0.0, 0.12, -0.06, -0.55, -0.5)[k % 5] * (1 - 0.2 * layer)
        long = float(rng.uniform(0.75, 1.0))
        q = math.radians(a)
        with at(p, (x - math.sin(q) * long * 0.45, y + math.cos(q) * long * 0.45, 0.6 + 0.085 * layer + 0.012 * (k % 5)), a, pitch=-90 + float(rng.uniform(-5, 5)), roll=float(rng.uniform(-6, 6))):
            coat(p, srgb(dyes[k], "cloth_plain"), long, rng, float(rng.uniform(0.4, 0.5)), k > 8)
    for i, (x, y, t) in enumerate(((-0.45, 0.62, "#8a1c20"), (0.3, 1.25, "#d8cdb0"), (0.5, 0.75, "#1e4a30"))):  # hats
        with at(p, (bx + x, d - y, 0.96 - 0.03 * i), 50 * i, pitch=14):
            hat(p, srgb(t, "wool"))
    # When the bed was full: a rail on wheels, lent by a neighbour, and that is full as well
    with at(p, (0.44, d * 0.42, 0), 72):
        for q, back in ((-0.55, 0.24), (0.55, 0.12)):
            p.tube([(q, 0, 0.06), (q, 0, 1.7)], 0.0145, "chrome", 10)
            p.tube([(q, -0.24, 0.056), (q, back, 0.056)], 0.0145, "chrome", 9)
            for yy in (-0.23, back - 0.01):  # its castors
                with at(p, (q, yy, 0.021), 90, pitch=90):
                    p.lathe([(0.0005, -0.009), (0.02, -0.009), (0.021, 0.0), (0.02, 0.009), (0.0005, 0.009)], "rubber", 12)
        p.tube([(-0.58, 0, 1.7), (0.58, 0, 1.7)], 0.014, "chrome", 6)
        for i in range(7):
            x = -0.45 + 0.15 * i
            p.tube([(x, 0, 1.7), (x, -0.01, 1.62)], 0.004, "chrome", 3, caps=False)
            with at(p, (x, 0.0, 1.62), 64 + float(rng.uniform(-12, 12))):
                coat(p, srgb(dyes[(i * 5 + 1) % 14], "cloth_plain"), float(rng.uniform(0.85, 1.15)), rng, 0.42, False)
        for x, t in ((-0.3, "#8a1c20"), (0.12, "#d8cdb0"), (0.4, "#34569a")):  # hats along the top
            with at(p, (x, 0, 1.712), 70 * x):
                hat(p, srgb(t, "wool"))
    for i in range(3):  # handbags on the floor against the bed
        with at(p, (bx - 0.45 + 0.42 * i, d - 2.12, 0), 12 * (i - 1)):
            t = srgb(("#5a2a20", "#17171a", "#8a6a3a")[i], "plastic")
            puff(p, (-0.14, -0.06, 0), (0.14, 0.06, 0.18), 0.03, "plastic", t, 0.01, skip="b")
            p.tube([(-0.08, 0, 0.17), (-0.05, 0, 0.3), (0.05, 0, 0.3), (0.08, 0, 0.17)], 0.007, "plastic", 4, dim(t, 0.8), caps=False)
    for x, on in ((bx - 1.0, True), (bx + 1.0, True)):
        if 0.22 < x < w - 0.22:
            with at(p, (x, d, 0)):
                drawers(p, 0.42, 0.58, "oak", WOOD, 2, 0.4, 1)
            with at(p, (x, d - 0.2, 0.58)):
                lamp_table(c.a, c.name, "white", 0.56, 0.36, on)
    with c.on("back", bx, 1.62):
        picture(p, 0.8, 0.54, "ducks", rng, "oak", border=0.045)
    with c.on("right", d * 0.36):  # hooks were full first
        door(p, w=0.7)
        with at(p, (0, -0.03, 1.72)):
            coat(p, srgb("#8a1c20", "cloth_plain"), 1.0, rng, 0.42)
            with at(p, (0.015, -0.05, -0.03)):
                coat(p, srgb("#c8b088", "cloth_plain"), 0.8, rng, 0.5)


def timer(c: Room) -> None:
    """dark: a kitchen nobody uses, a bare bulb on a timer at the wall, one cup on the board by the sink. It is clean."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("green", "lino")
    c.dress("none", "")
    old: Tint = (0.44, 0.45, 0.4, 0)
    y = d - 0.58
    quad(p, 0, 0.1, w, 0.86, "trim", dim(old, 0.8), y + 0.01)
    n = max(3, round(w / 0.5))
    for i in range(n):
        panel(p, w * i / n + 0.012, 0.13, w * (i + 1) / n - 0.012, 0.8, "trim", old, knob=1 if i % 2 == 0 else -1, y=y + 0.01)
    p.box((0, y - 0.03, 0.86), (w, d, 0.9), "linoleum", (0.36, 0.34, 0.28, 0), skip="bkl")
    quad(p, 0, 0.9, w, 1.05, "linoleum", (0.36, 0.34, 0.28, 0), d - 0.012)
    for x0, x1, ajar in ((0.0, w * 0.32, 0), (w * 0.68, w, 1)):
        p.box((x0, d - 0.32, 1.4), (x1, d, 2.1), "trim", dim(old, 0.8), skip="k")
        m = 2
        for i in range(m):
            if ajar and i == 0:  # one stands open on empty shelves
                quad(p, x0 + 0.02, 1.42, x0 + (x1 - x0) / 2, 2.08, "paint", (0.05, 0.045, 0.04, 0), d - 0.322)
                quad(p, x0 + 0.03, 1.72, x0 + (x1 - x0) / 2, 1.735, "trim", old, d - 0.323)
                with at(p, (x0 + 0.02, d - 0.32, 0), -72):
                    p.box((0, -0.018, 1.41), ((x1 - x0) / 2 - 0.02, 0, 2.09), "trim", old)
            else:
                panel(p, x0 + (x1 - x0) * i / m + 0.008, 1.415, x0 + (x1 - x0) * (i + 1) / m - 0.008, 2.085, "trim", old, knob=1 if i == 0 else -1, y=d - 0.32)
    with c.on("back", w * 0.5):
        window(p, 0.7, 1.12, 1.95, bars=(2, 2))
        p.tube([(0, -0.28, 0.9), (0, -0.28, 1.1), (0, -0.34, 1.16), (0, -0.42, 1.1)], 0.012, "chrome", 6)
        level(p, -0.3, -0.48, 0.3, -0.12, 0.902, "metal", (0.3, 0.3, 0.32, 0))
        with at(p, (0.44, -0.3, 0.9)):  # the board, and the cup
            level(p, -0.12, -0.16, 0.16, 0.16, 0.012, "oak", (0.4, 0.32, 0.26, 0))
            with at(p, (0.02, -0.04, 0.013), 30):
                mug(p, (0.62, 0.61, 0.58, 0), inside="#d8d4cc")
    # The calendar stopped in autumn; a paler square where a clock was
    with c.on("left", d * 0.62, 1.5):
        quad(p, -0.15, -0.26, 0.15, 0.2, "paper", (0.8, 0.76, 0.64, 0), -0.004)
        with at(p, (0, -0.005, 0.1)):
            paint(p, 0.14, 0.09, "barn", rng)
        for i in range(17):
            x, z = -0.115 + 0.038 * (i % 7), -0.03 - 0.05 * (i // 7)
            quad(p, x - 0.012, z - 0.014, x + 0.012, z + 0.014, "paper", srgb("#6a5a4a", "paper"), -0.0055)
    with c.on("right", d * 0.6, 1.72):
        p.poly([(0.13 * math.cos(t), -0.002, 0.13 * math.sin(t)) for t in np.arange(14) / 14 * 6.283], "plaster", (0.36, 0.46, 0.36, 0))
    # A table with its chairs upside down on it, post in a heap under the flap of the door
    with at(p, (w * 0.32, d * 0.42, 0), 5):
        table(p, 0.95, 0.7, 0.74, "oak", (0.34, 0.27, 0.22, 0))
        for s in (-1, 1):
            with at(p, (s * 0.23, 0.0, 1.2), 90 * s, pitch=180):
                chair(p, "ladder", "oak", (0.34, 0.27, 0.22, 0))
    with at(p, (w * 0.78, d * 0.42, 0), 20):
        for i in range(9):
            with at(p, (float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.16, 0.16)), 0.004 * i), float(rng.uniform(0, 180))):
                level(p, -0.11, -0.055, 0.11, 0.055, 0.002, "paper", ((0.95, 0.93, 0.86, 0), (0.7, 0.6, 0.42, 0), (0.85, 0.9, 0.95, 0))[i % 3])
    with c.on("right", d * 0.3, 0.32):  # the timer in its socket, its dial, a wire that goes up the wall
        p.box((-0.035, -0.05, -0.05), (0.035, 0, 0.05), "plastic", srgb("#d0c8b0", "plastic"), skip="k")
        p.poly([(0.027 * math.cos(t), -0.052, 0.027 * math.sin(t)) for t in np.arange(10) / 10 * 6.283], "plastic", srgb("#a83028", "plastic"))
        p.tube([(0, -0.02, 0.05), (0.01, -0.012, 1.0), (0, -0.012, h - 0.34)], 0.004, "plastic", 3, caps=False)
    bulb_on_cord(c, w * 0.55, d * 0.5, 0.42, 0.3, 4.5)


def canopy(p: Mesh, x: float, d: float, half: float) -> None:
    """A hood of hammered metal over a stove, as wide as the gap between two cupboards, up to the soffit."""
    t = srgb("#8a7a50", "metal")
    k = half - 0.05
    for q in ([(x - half, d - 0.47, 1.5), (x + half, d - 0.47, 1.5), (x + k, d - 0.34, 1.76), (x - k, d - 0.34, 1.76)], [(x - k, d - 0.34, 1.76), (x + k, d - 0.34, 1.76), (x + k, d - 0.34, 2.12), (x - k, d - 0.34, 2.12)],
              [(x + half, d - 0.47, 1.5), (x + half, d, 1.5), (x + k, d, 1.76), (x + k, d - 0.34, 1.76)], [(x - half, d, 1.5), (x - half, d - 0.47, 1.5), (x - k, d - 0.34, 1.76), (x - k, d, 1.76)]):
        p.poly(q, "metal", t)
    p.bevel_box((x - half, d - 0.482, 1.462), (x + half, d - 0.01, 1.5), 0.006, "metal", dim(t, 0.9))


def weekend_kitchen(c: Room) -> None:
    """den, upstairs: a kitchen of a man who cooks for two on every second weekend. The refrigerator is the only thing in it anybody has looked after."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("mustard", "lino")
    c.dress("none", "")
    brown: Tint = (0.8, 0.7, 0.6, 0)
    y = d - 0.6
    x0 = 1.0
    for i in range(n := max(3, round((w - x0) / 0.5))):
        a, b = x0 + (w - x0) * i / n, x0 + (w - x0) * (i + 1) / n
        panel(p, a + 0.01, 0.12, b - 0.01, 0.84, "walnut", brown, knob=1 if i % 2 == 0 else -1, y=y)
        if i != n // 2:
            panel(p, a + 0.01, 1.44, b - 0.01, 2.12, "walnut", brown, knob=1 if i % 2 == 0 else -1, y=d - 0.33)
    p.box((x0, y - 0.03, 0.87), (w, d, 0.91), "linoleum", (0.42, 0.36, 0.26, 0), skip="bkr")
    p.box((x0, d - 0.33, 1.42), (w, d, 1.44), "walnut", brown, skip="k")
    p.box((x0, d - 0.34, 2.12), (w, d, h), "plaster", (0.42, 0.36, 0.26, 0), skip="tkr")
    hood = x0 + (w - x0) * (n // 2 + 0.5) / n
    canopy(p, hood, d, (w - x0) / n / 2 - 0.004)
    quad(p, hood - 0.16, 1.47, hood + 0.16, 1.5, "lit", glow("#ffd8a0", 2.0), d - 0.44)
    c.a.lamp("ceiling", (hood, d - 0.36, 1.42), 0.12, (1, 0.5, 0.17), 0.05, c.name)
    with at(p, (hood + 0.02, d - 0.3, 0.91), 20):  # a pan nobody has washed
        p.lathe([(0.1, 0.0), (0.13, 0.05), (0.125, 0.05), (0.09, 0.008)], "metal", 12, tint=(0.12, 0.12, 0.13, 0))
        p.tube([(0.13, 0, 0.045), (0.32, 0.03, 0.06)], 0.01, "plastic", 4, srgb("#17171a", "plastic"))
    # The refrigerator
    fx, fy = 0.5, d - 0.74
    p.bevel_box((fx - 0.4, fy, 0.02), (fx + 0.4, d - 0.02, 1.74), 0.02, "trim", srgb("#c8b27c", "trim"))
    quad(p, fx - 0.39, 1.2, fx + 0.39, 1.21, "paint", (0.05, 0.05, 0.05, 0), fy - 0.002)
    for z0, z1 in ((0.75, 1.14), (1.26, 1.52)):
        p.box((fx + 0.31, fy - 0.035, z0), (fx + 0.335, fy, z1), "chrome", skip="k")
    # Four drawings of the same family. In the last one there is one more of them.
    for i, (x, z, a, b, kind) in enumerate(((-0.24, 1.0, 0.1, 0.075, 2), (0.03, 1.03, 0.095, 0.07, 2), (-0.2, 0.8, 0.105, 0.08, 6), (0.08, 0.8, 0.115, 0.085, 4), (-0.22, 1.42, 0.12, 0.09, 2), (0.1, 1.4, 0.1, 0.13, 3))):
        with at(p, (fx + x, fy - 0.004, z), roll=float(rng.uniform(-6, 6))):
            drawing(p, a, b, kind, rng)
            ball(p, (0, -0.02, b * 0.86), 0.011, "plastic", srgb(("#c02020", "#2050a0", "#20803a", "#c8a020")[i % 4], "plastic"), 5, 2)
    with at(p, (fx - 0.05, d - 0.4, 1.74), 10):  # a lunch box in the shape of a space ship, for Monday
        p.box((-0.14, -0.08, 0), (0.14, 0.08, 0.2), "plastic", srgb("#2a5a9a", "plastic"), skip="b")
        p.tube([(-0.05, 0, 0.2), (-0.04, 0, 0.24), (0.04, 0, 0.24), (0.05, 0, 0.2)], 0.007, "plastic", 4, caps=False)
    # On the counter by the window's side: the answering machine, blinking
    with at(p, (x0 + 0.3, d - 0.34, 0.91), 8):
        machine(p)
    with at(p, (x0 + 0.62, d - 0.32, 0.91), -10):
        telephone(p, "#17171a")
    for i in range(4):
        with at(p, (w - 0.25 - 0.13 * i, d - 0.28 + 0.05 * (i % 2), 0.91)):
            bottle(p, ("#4a2a14", "#1e3a26")[i % 2], 0.23, ("#c8b890", "#a82820")[i % 2])
    # The table at the glass, a paper hat on one of its two chairs
    tx, ty = w * 0.55, d * 0.42
    with at(p, (tx, ty, 0)):
        p.lathe([(0.48, 0.71), (0.495, 0.725), (0.48, 0.74)], "linoleum", 22, tint=(0.5, 0.45, 0.38, 0))
        disc(p, (0, 0, 0.74), 0.48, "linoleum", (0.5, 0.45, 0.38, 0), 22)
        p.lathe([(0.24, 0), (0.04, 0.05), (0.04, 0.71)], "chrome", 9)
        for s, yaw in ((-1, 78), (1, -100)):
            with at(p, (s * 0.68, 0.1, 0), yaw):
                chair(p, "ladder", "metal", (0.5, 0.5, 0.5, 0), srgb("#8a4a28", "cloth_plain"))
        with at(p, (-0.68, 0.1, 1.0)):
            p.lathe([(0.075, 0), (0.001, 0.2)], "paper", 9, tint=srgb("#b02838", "paper"))
        with at(p, (0.05, 0.05, 0.74), 18):
            newspaper(p, 0.32, 0.22, 0.006)
        with at(p, (-0.2, -0.1, 0.74)):
            mug(p, srgb("#c89030", "trim"))
    with at(p, (tx, ty, h - 0.62)):  # a lamp from the seventies, orange glass
        p.tube([(0, 0, 0.62), (0, 0, 0.26)], 0.006, "chrome", 4, caps=False)
        dome(p, [(0.205, -0.004), (0.216, 0.02), (0.218, 0.06), (0.195, 0.12), (0.145, 0.175), (0.085, 0.225), (0.04, 0.26)], (0, 0, 0.06), "#ff7a1c", 1.25, 18)  # one looks up into it
        p.lathe([(0.042, 0.255), (0.045, 0.265), (0.03, 0.285), (0.006, 0.3)], "chrome", 9)
        light_bulb(p, (0, 0, 0.05), 5, 0.032)
        c.a.lamp("ceiling", (0, 0, -0.03), 0.42, room=c.name, size=0.05)
    with c.on("right", d * 0.55, 1.55):  # a calendar, every second weekend filled in with crayon
        quad(p, -0.19, -0.3, 0.19, 0.3, "paper", (0.98, 0.95, 0.88, 0), -0.004)
        with at(p, (0, -0.005, 0.17)):
            paint(p, 0.18, 0.12, "boats", rng)
        for i in range(28):
            x, z = -0.15 + 0.05 * (i % 7), -0.01 - 0.07 * (i // 7)
            quad(p, x - 0.018, z - 0.026, x + 0.018, z + 0.026, "paper", srgb("#d04a28" if i % 7 > 4 and (i // 7) % 2 == 0 else "#c8c0ac", "paper"), -0.0055)


def bakery(c: Room) -> None:
    """kids: the end of the kitchen by the front door. Cookies for Santa, made by four people under ten: flour as far as they could reach."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    c.shell("peach", "lino")
    c.dress("valance", "#d8d0bc")
    from rooms import apron, art, paper_chain
    y, white = d - 0.58, (0.5, 0.49, 0.46, 0)
    n = max(3, round(w / 0.48))
    for i in range(n):
        panel(p, w * i / n + 0.01, 0.12, w * (i + 1) / n - 0.01, 0.84, "trim", white, knob=1 if i % 2 == 0 else -1, y=y)
    p.box((0, y - 0.03, 0.87), (w, d, 0.91), "linoleum", (0.5, 0.45, 0.38, 0), skip="bkl")
    for i in range(6):  # drawings on the cupboards instead of doors one can see
        a, b = w * i / 6, w * (i + 1) / 6
        panel(p, a + 0.008, 1.42, b - 0.008, 2.1, "trim", white, y=d - 0.32)
        if i != 2:
            art(p, (a + b) / 2, 1.72 + 0.05 * math.sin(i * 2), 0.26, 0.2, d - 0.345, (0, 7, 2, 6, 1, 5)[i], rng)
    p.box((0, d - 0.32, 1.4), (w, d, 1.42), "trim", white, skip="k")
    quad(p, w * 0.25, 1.385, w * 0.75, 1.4, "lit", glow("#ffd8a0", 2.0), d - 0.3)
    c.a.lamp("ceiling", (w * 0.5, d - 0.3, 1.36), 0.16, (1, 0.5, 0.17), 0.05, c.name)
    flour: Tint = (0.62, 0.6, 0.56, 0)
    # On the counter, in the light: the big bowl with the spoon standing in the dough, flour, sugar, eggs of which two are shells, a rack of finished ones, the book open at the page
    with at(p, (w * 0.5, d - 0.3, 0.91)):
        with at(p, (-0.3, -0.03, 0), 20):
            p.lathe(rounded([(0.06, 0.0), (0.065, 0.008), (0.1, 0.03), (0.148, 0.1), (0.152, 0.135), (0.158, 0.14), (0.15, 0.143), (0.14, 0.11), (0.1, 0.05)], 2), "glaze", 24, tint=srgb("#c8b088", "glaze"))
            p.lathe([(0.1525, 0.108), (0.1535, 0.122)], "glaze", 24, tint=srgb("#3f5f86", "glaze"))
            p.add(np.vstack([[(0.01, 0.01, 0.115)], [(0.128 * math.cos(q), 0.128 * math.sin(q), 0.088 + 0.012 * math.sin(3 * q)) for q in np.arange(16) / 16 * 6.283]]), [(0, 1 + i, 1 + (i + 1) % 16) for i in range(16)], "paint", srgb("#d0a868"), smooth=True)
            p.tube([(0.02, 0.0, 0.1), (0.09, 0.03, 0.19), (0.17, 0.055, 0.29)], [0.012, 0.0065, 0.0075], "oak", 8, (0.6, 0.48, 0.36, 0))
        with at(p, (0.02, 0.1, 0), -8):  # flour and sugar, their tops rolled down
            for x, name, bw, bh in ((-0.05, "flour", 0.13, 0.2), (0.11, "sugar", 0.11, 0.165)):
                with at(p, (x, 0, 0), 6 * math.sin(x * 40)):
                    puff(p, (-bw / 2, -0.04, 0), (bw / 2, 0.04, bh), 0.012, "paper", (0.95, 0.92, 0.84, 0), 0.004, skip="b")
                    with at(p, (0, 0, bh * 0.52)):
                        hang(p, "wares", name, bw * 0.86, bh * 0.8, -0.0465)
                    p.box((-bw / 2 + 0.004, -0.012, bh - 0.004), (bw / 2 - 0.004, 0.012, bh + 0.02), "paper", (0.85, 0.82, 0.74, 0), skip="b")
        with at(p, (0.0, -0.13, 0), 9):  # a carton for six
            p.bevel_box((-0.08, -0.052, 0), (0.08, 0.052, 0.034), 0.007, "paper", srgb("#8a8478", "paper"))
            for i in range(6):
                ex, ey = -0.052 + 0.052 * (i % 3), -0.024 + 0.048 * (i // 3)
                if i not in (1, 5):
                    ball(p, (ex, ey, 0.044), 0.0205, "glaze", srgb("#d8b898", "glaze"), 10, 6, 1.25)
            for ex, ey, r in ((0.13, -0.02, 20), (0.155, 0.02, -50)):
                with at(p, (ex, ey, 0.014), r, pitch=60):
                    p.lathe([(0.0005, -0.02), (0.013, -0.016), (0.0195, -0.002), (0.0185, 0.007)], "glaze", 9, tint=srgb("#d8b898", "glaze"))
                    p.lathe([(0.0185, 0.007), (0.0185, -0.002), (0.012, -0.015), (0.0005, -0.018)], "glaze", 9, tint=(1, 0.98, 0.94, 0))
        with at(p, (0.42, -0.06, 0), -4):  # the rack
            for i in range(9):
                p.tube([(-0.17 + 0.0425 * i, -0.12, 0.02), (-0.17 + 0.0425 * i, 0.12, 0.02)], 0.0016, "chrome", 4, caps=False)
            p.tube([(-0.175, -0.12, 0.02), (0.175, -0.12, 0.02), (0.175, 0.12, 0.02), (-0.175, 0.12, 0.02), (-0.175, -0.12, 0.02)], 0.0024, "chrome", 5, caps=False)
            for i in range(12):
                biscuit(p, (-0.13 + 0.085 * (i % 4), -0.08 + 0.08 * (i // 4), 0.0222), 30 * i, ("star", "round", "heart", "tree")[(i * 3 + i // 4) % 4], i)
        with at(p, (0.82, 0.05, 0), -12, pitch=-14):  # the cookery book, propped up
            for s in (-1, 1):
                p.poly([(0, 0.012, 0.0), (s * 0.13, -0.012, 0.0), (s * 0.13, -0.012, 0.23), (0, 0.012, 0.23)][::s], "paper", (0.95, 0.92, 0.84, 0))
                for i in range(7):
                    p.poly([(s * 0.02, 0.0065, 0.19 - 0.022 * i), (s * 0.11, -0.0095, 0.19 - 0.022 * i), (s * 0.11, -0.0095, 0.195 - 0.022 * i), (s * 0.02, 0.0065, 0.195 - 0.022 * i)][::s], "paper", srgb("#6a6460", "paper"))
    with at(p, (w * 0.08, d - 0.3, 0.91), 12):
        cookie_tin(p)
    # The table right behind the glass
    tx, ty, tz = w * 0.5, 1.0, 0.72
    with at(p, (tx, ty, 0)):
        table(p, 1.35, 0.85, tz, "oak", (0.44, 0.38, 0.32, 0))
    with at(p, (tx, ty, tz)):
        for i in range(16):
            spilt(p, (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.38, 0.38)), 0.001 + 0.0004 * i), float(rng.uniform(0.02, 0.08)), flour, i)
        q = np.arange(16) / 16 * 2 * math.pi  # dough, rolled out thick on one side, stars and firs already cut from it
        r = 0.23 + 0.025 * np.sin(q * 3 + 1) + 0.015 * np.sin(q * 5)
        p.poly([(-0.18 + a * math.cos(t), 0.02 + a * 0.75 * math.sin(t), 0.008) for a, t in zip(r, q)], "paint", srgb("#d0a868"))
        for i, (x, y_) in enumerate(((-0.28, 0.06), (-0.12, 0.1), (-0.2, -0.05), (-0.06, -0.03))):
            with at(p, (x, y_, 0.0095), 20 * i, pitch=-90):
                star(p, 0.034, "oak", (0.4, 0.34, 0.28, 0))
        with at(p, (0.1, 0.24, 0.032), -12):
            p.tube([(-0.172, 0, 0), (-0.166, 0, 0), (0.166, 0, 0), (0.172, 0, 0)], [0.024, 0.03, 0.03, 0.024], "oak", 16, (0.55, 0.45, 0.36, 0))
            for s in (-1, 1):
                p.tube([(s * 0.17, 0, 0), (s * 0.19, 0, 0), (s * 0.22, 0, 0), (s * 0.255, 0, 0), (s * 0.265, 0, 0)], [0.009, 0.0125, 0.0165, 0.015, 0.008], "oak", 10, (0.55, 0.45, 0.36, 0))
        level(p, 0.16, -0.26, 0.62, 0.1, 0.004, "metal", (0.35, 0.35, 0.37, 0))
        for i in range(12):  # on the sheet, no two alike
            biscuit(p, (0.215 + 0.112 * (i % 4) + float(rng.uniform(-0.01, 0.01)), -0.21 + 0.115 * (i // 4) + float(rng.uniform(-0.01, 0.01)), 0.0045), float(rng.uniform(0, 72)), ("star", "tree", "heart", "round", "star")[i % 5], i, float(rng.uniform(0.031, 0.04)))
        # For him, nearest the window, on the good cake stand so that he cannot miss it: cookies, milk, and the carrot, which somebody has tried
        with at(p, (-0.08, -0.2, 0.0)):
            p.lathe(rounded([(0.075, 0.0), (0.07, 0.008), (0.022, 0.03), (0.017, 0.09), (0.024, 0.14), (0.06, 0.158), (0.165, 0.164), (0.172, 0.172), (0.168, 0.18), (0.155, 0.17), (0.0005, 0.168)], 1), "glaze", 24, tint=(1, 0.99, 0.95, 0))
            with at(p, (-0.03, 0.02, 0.165)):
                cookies(p, rng, 5)
            with at(p, (0.115, 0.03, 0.17)):
                milk(p, 0.8)
            with at(p, (0.02, -0.115, 0.1865), 14):
                carrot(p)
        with at(p, (0.5, 0.26, 0)):  # the bag, fallen over
            with at(p, (0, 0, 0.06), 100, pitch=84):
                puff(p, (-0.07, -0.05, 0), (0.07, 0.05, 0.2), 0.012, "paper", (0.95, 0.92, 0.84, 0), 0.003, 2, wob=0.003)
                with at(p, (0, 0, 0.1)):
                    hang(p, "wares", "flour", 0.12, 0.155, -0.0555)
                with at(p, (0, 0, 0.1), 180):
                    hang(p, "wares", "flour", 0.12, 0.155, -0.0555)
                p.box((-0.062, -0.03, 0.198), (0.062, 0.03, 0.225), "paper", (0.7, 0.66, 0.58, 0), skip="b")
            spilt(p, (-0.14, -0.06, 0.003), 0.1, flour, 3)
            spilt(p, (-0.2, -0.1, 0.0036), 0.05, flour, 8)
    for i, (x, tall, t) in enumerate(((0.3, 0.24, "#2f5a80"), (0.52, 0.5, "#a83028"), (0.74, 0.36, "#c8a020"))):  # what they stood on
        with at(p, (w * x, ty + 0.72, 0), 12 * (i - 1)):
            table(p, 0.34, 0.3, tall, "paint", srgb(t), over=0.02)
            if i == 1:
                for s in (-1, 1):  # two white prints of small feet
                    disc(p, (s * 0.05, 0, tall + 0.002), 0.035, "trim", flour, 7)
    for i in range(9):  # and prints on the floor, going out of the door
        disc(p, (w * 0.62 + 0.05 * (-1) ** i - 0.13 * i, d * 0.62 + 0.03 * i, 0.004), 0.03, "trim", flour, 6)
    with c.on("left", d * 0.62):
        door(p, w=0.7)
        apron(p, "#d89a80")
    paper_chain(c, 0.08, w - 0.08, d - 0.36, h - 0.12, 22)
    with at(p, (tx, ty + 0.1, 0)):
        p.tube([(0, 0, h), (0, 0, 1.92)], 0.006, "plastic", 4, caps=False)
        p.lathe([(0.172, 1.74), (0.168, 1.752), (0.12, 1.82), (0.07, 1.885), (0.04, 1.905), (0.03, 1.93)], "enamel", 16, tint=srgb("#b03028", "enamel"))
        p.lathe([(0.069, 1.882), (0.118, 1.818), (0.168, 1.741)], "enamel", 16, tint=PLAIN)
        light_bulb(p, (0, 0, 1.785), 5, 0.032)
        c.a.lamp("ceiling", (0, 0, 1.75), 0.5, room=c.name, size=0.035)


def library(c: Room) -> None:
    """candles: retired, both of them. Books to the ceiling, a fire that is really burning, two chairs turned to each other, and the page they had got to."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    from rooms import armchair, fireplace, rug
    c.shell("sage", "green")
    c.dress("none", "")
    # Both long walls are shelves
    dark: Tint = (0.62, 0.52, 0.42, 0)
    runs = [("back", 0.08, w * 0.5 - 0.86), ("back", w * 0.5 + 0.86, w - 0.08), ("left", d * 0.42, d - 0.36), ("right", d * 0.42, d - 0.36)]
    for side, a, b in runs:
        n = max(1, round((b - a) / 0.72))
        for i in range(n + 1):
            x = a + (b - a) * i / n
            with c.on(side, x):
                p.box((-0.014, -0.28, 0), (0.014, 0, h - 0.06), "walnut", dark, skip="kb")
        with c.on(side, (a + b) / 2):
            half = (b - a) / 2
            quad(p, -half, 0.0, half, h - 0.06, "walnut", dim(dark, 0.4), -0.012)
            p.box((-half - 0.02, -0.31, h - 0.09), (half + 0.02, 0, h - 0.03), "walnut", dark, skip="k")
            for j in range(7):
                z = 0.08 + 0.325 * j
                if z > h - 0.25:
                    break
                p.box((-half, -0.276, z), (half, 0, z + 0.02), "walnut", dark, skip="klr")
                for i in range(n):
                    u0, u1 = -half + 2 * half * i / n + 0.02, -half + 2 * half * (i + 1) / n - 0.02
                    with at(p, (0, -0.25, z + 0.02)):
                        stop = u1 if (i + j) % 3 else u0 + (u1 - u0) * 0.72
                        books(p, u0, stop, rng, 0.29, 0.02)
                        if stop < u1:  # a few lying on their sides, or a small thing
                            for k in range(3):
                                p.box((stop + 0.02, 0.0, 0.035 * k), (u1 - 0.01, 0.16, 0.035 * k + 0.031), "paper", srgb(("#5a2420", "#8a7a5c", "#23384f")[k], "paper"), skip="kb")
    with c.on("back", w * 0.5):
        fireplace(c, 1.5, "brick_old", c("fire", "burning"), 2, "ducks", 0.36)
    # Two chairs by it, turned to each other; his glass, her glass, the book face down on the arm of hers
    for s, yaw, dye, throw in ((-1, 118, (0.75, 1.0, 0.8), "#8a4a28"), (1, -118, (1.4, 0.85, 0.7), "")):
        with at(p, (w * 0.5 + s * 0.98, d - 1.62, 0), yaw):
            armchair(c, dye, throw, ("#6a1a20", "#d8cdb0", "#2e4632", "#c89030") if s > 0 else ())
    with at(p, (w * 0.5, d - 1.72, 0)):
        p.lathe([(0.17, 0), (0.03, 0.05), (0.025, 0.5), (0.27, 0.53), (0.27, 0.555), (0.001, 0.556)], "walnut", 16, tint=(0.75, 0.65, 0.55, 0))
        with at(p, (-0.1, 0.05, 0.556)):
            tumbler(p, rng, 0.35, "#8a3a10", 0.09)
        with at(p, (0.12, 0.08, 0.556)):
            tumbler(p, rng, 0.25, "#8a3a10", 0.09)
        with at(p, (0.02, -0.12, 0.557), 20):
            for s in (-1, 1):
                p.poly([(0, -0.08, 0.032), (0, 0.08, 0.032), (s * 0.115, 0.08, 0.0), (s * 0.115, -0.08, 0.0)][:: -s], "paper", srgb("#6a1a20", "paper"))
            for e in (-0.028, 0.028):  # spectacles on it
                p.lathe([(0.02, 0.034), (0.02, 0.037)], "metal", 8, (0.03 + e, 0.02, 0), srgb("#a8843c", "metal"))
    with at(p, (w * 0.5 + 1.5, d - 1.12, 0)):
        put(p, borrow("plant_stand"), scale=(1.1, 1.1, 0.78))
        with at(p, (0, 0, 0.595)):
            lamp_table(c.a, c.name, "green", 0.7, 0.5, c.lit("lamp"))
    with at(p, (w * 0.5 - 1.5, d - 1.12, 0)):  # books that found no shelf
        z = 0.0
        for i in range(13):
            t, s = float(rng.uniform(0.025, 0.05)), float(rng.uniform(0.17, 0.24))
            with at(p, (float(rng.uniform(-0.02, 0.02)), 0, z), float(rng.uniform(-14, 14))):
                p.box((-s / 2, -0.09, 0), (s / 2, 0.08, t - 0.001), "paper", srgb(("#5a2420", "#23384f", "#7a6a48", "#2e4632", "#8a7a5c")[i % 5], "paper"), skip="b")
            z += t
        with at(p, (0, 0, z)):
            lamp_table(c.a, c.name, "brass", 0.5, 0.3, c.lit("second"))
    rug(p, w * 0.5, d - 1.75, 1.15, 0.75, ("#5a1a20", "#c8b890", "#23384f", "#5a1a20", "#c8b890"))
    # Letters on strings, where others hang cards
    with c.on("back", w * 0.5, h - 0.16, 0.36):
        string_of_letters(p, rng, 1.62, 9)
    for side in ("left", "right"):
        with c.on(side, d * 0.68, 2.02, 0.31):
            string_of_letters(p, rng, 1.5, 8)
    with at(p, (w * 0.5 + 0.55, d - 2.15, 0), 150):
        slippers(p, srgb("#4a3a5a", "wool"))
    c.a.sound("clock", (w * 0.5, d - 0.4, 1.5))


# --- What the stories add to common rooms

def untangle(c: Room) -> None:
    """show: the last string on the floor of the den, the boxes the figures came in, three pairs of boots less one."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    with at(p, (w * 0.5, d * 0.62, 0.005)):
        tangle(p, rng, c.a, 0.34)
    with at(p, (w * 0.4, d * 0.6, 0), 30):  # a tin of spare bulbs, tipped out
        p.box((-0.1, -0.07, 0), (0.1, 0.07, 0.05), "metal", srgb("#8a2420", "metal"), skip="bt")
        for i in range(9):
            with at(p, (0.16 + 0.03 * (i % 4), -0.05 + 0.035 * (i // 3), 0.01), 47 * i, pitch=85):
                p.lathe([(0.006, 0), (0.012, 0.012), (0.001, 0.036)], "plastic", 5, tint=srgb(("#a01c1c", "#1f6a30", "#c88a1c", "#24489a")[i % 4], "plastic"))
    # Boxes with a picture of what was in them: a snowman, a deer, a candle, a soldier. Four boxes.
    for i, (x, y, z, k) in enumerate(((0.36, 2.2, 0, 0), (0.38, 2.22, 0.52, 1), (0.36, 2.84, 0, 2), (0.98, 2.35, 0, 3))):
        with at(p, (x, y, z), 74 - 9 * i):
            carton(p, 0.52, 0.4, 0.5, rng, i == 3)
            quad(p, -0.17, 0.08, 0.17, 0.44, "paper", srgb("#2a4a7a", "paper"), -0.203)
            if k == 0:
                for r, q in ((0.085, 0.18), (0.06, 0.3), (0.042, 0.385)):
                    p.poly([(r * math.cos(t), -0.205 - 0.0005 * (q > 0.2), q + r * math.sin(t)) for t in np.arange(10) / 10 * 6.283], "paper", (0.95, 0.94, 0.9, 0))
            elif k == 1:
                p.poly([(-0.1, -0.205, 0.2), (0.07, -0.205, 0.2), (0.08, -0.205, 0.29), (0.12, -0.205, 0.38), (0.07, -0.205, 0.39), (0.04, -0.205, 0.3), (-0.1, -0.205, 0.29)], "paper", srgb("#c89a58", "paper"))
                for a in (-0.09, 0.04):
                    quad(p, a, 0.1, a + 0.02, 0.21, "paper", srgb("#c89a58", "paper"), -0.2055)
            elif k == 2:
                quad(p, -0.05, 0.11, 0.05, 0.33, "paper", srgb("#b02420", "paper"), -0.205)
                p.poly([(-0.02, -0.205, 0.34), (0.02, -0.205, 0.34), (0, -0.205, 0.42)], "paper", srgb("#e8b040", "paper"))
            else:
                quad(p, -0.05, 0.1, 0.05, 0.32, "paper", srgb("#b02420", "paper"), -0.205)
                quad(p, -0.04, 0.32, 0.04, 0.42, "paper", srgb("#17171a", "paper"), -0.2055)
    from rooms import boot
    with at(p, (w - 1.98, d - 0.24, 0)):
        boots(p, boot, (("#8a1c20", 0.62), ("#24406e", 0.74), ("#2f4a34", 0.88)), missing=3, gap=0.24)
    with c.on("back", w - 1.98, 1.3):  # and over them a list of who has been good, in crayon, three names, one crossed out
        quad(p, -0.14, -0.19, 0.14, 0.19, "paper", (1, 0.97, 0.9, 0), -0.003)
        for i, t in enumerate(("#c02020", "#2050a0", "#20803a")):
            with at(p, (-0.02 + 0.012 * i, 0, 0.095 - 0.098 * i)):
                scrawl(p, 0.17 + 0.02 * (i == 0), 0.05, srgb(t, "paper"), 31 + i, -0.0045)
        p.poly([(-0.115, -0.006, -0.012), (0.105, -0.006, 0.004), (0.105, -0.006, 0.01), (-0.115, -0.006, -0.006)], "paper", srgb("#17171a", "paper"))


def matching(c: Room) -> None:
    """icicles: everything in one red and one gold, ribbon curling over the table; beside the tree one present in newspaper. The cat has found the warm place over the television."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    with at(p, (w * 0.37 + 0.62, d - 1.95, 0), 20):
        gift_in_newspaper(p, 0.34, 0.25, 0.2)
    with at(p, (w * 0.695 + 0.22, d - 0.36, 1.765), -8):
        sleeping_cat(p, srgb("#4a3a30", "wool"))
    with at(p, (w * 0.5, 1.45, 0.43), 4):
        with at(p, (0.3, 0.02, 0.004), 62):
            rolls(p, ("#7a1418",), 0.5)
        level(p, -0.44, -0.2, 0.12, 0.2, 0.003, "paper", srgb("#7a1418", "paper"))
        with at(p, (-0.18, 0.02, 0.004), 8):
            present(p, 0.26, 0.2, 0.09, rng, 0, bow=False, pattern="plain")
        t = np.linspace(0, 1, 26)
        ribbon(p, np.c_[-0.05 + 0.3 * t + 0.035 * np.sin(t * 34), -0.17 + 0.05 * np.cos(t * 34), 0.012 + 0.012 * (1 + np.sin(t * 34))], 0.014, "#c8a24a")
        for s in (-1, 1):
            p.tube([(0.05, -0.2, 0.012), (0.05 + s * 0.035, -0.09, 0.012)], 0.004, "chrome", 3, caps=False)
    for i, (y, z) in enumerate(((0.3, 1.72), (0.43, 1.72), (0.56, 1.72))):  # one frame, one size, one distance
        with c.on("left", d * y, z):
            picture(p, 0.34, 0.42, ("family", "wedding", "girl")[i], rng, "metal", srgb("#a8843c", "metal"), 0.03)


def handmade(c: Room) -> None:
    """kids: a tent of blankets with a torch on in it, paper chains, drawings stuck up at the height of whoever drew them."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    from rooms import art, paper_chain
    paper_chain(c, 0.1, w - 0.6, d - 0.05, h - 0.12, 34)
    for i in range(6):
        with c.on("left", d * 0.3 + 0.34 * i, 0.95 + 0.17 * ((i * 3) % 4), 0.004):
            art(p, 0, 0, 0.27, 0.2, 0, (5, 2, 7, 6, 3, 0)[i], rng)
    # The tent: a quilt over the backs of two chairs, open toward the window, its light coming through it and out at us
    x, y = w * 0.655, d * 0.385
    first = len(p.faces)
    for s in (-1, 1):
        with at(p, (x + s * 0.8, y + 0.06, 0), 90 * s):
            chair(p, "ladder", "oak", WOOD)
    chairs = range(first, len(p.faces))
    from rooms import over
    dyes = [srgb(q, "curtain") for q in ("#a83a34", "#d8c8a0", "#4a6a94", "#c8903a", "#6a8a5a", "#d8c8a0")]
    nu, nv = 23, 20
    half, top = 0.84, 1.042
    path = np.array([(0.74, 0.02), (0.58, 0.5), (0.31, top), (0.1, top), (-0.17, top), (-0.24, top - 0.12), (-0.27, top - 0.3)])  # from the floor behind, over the backs, and down a hand or two in front
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] / np.hypot(*np.diff(path, axis=0).T).sum()
    start = lambda u, v: np.c_[x + half * (1 - 2 * u), y + np.interp(v, run, path[:, 0]), np.interp(v, run, path[:, 1]) + 0.01 * np.sin(u * 9)]
    pegs = lambda u, v: (np.abs(np.abs(half * (1 - 2 * u)) - 0.55) < half / nu) & (np.interp(v, run, path[:, 1]) > top - 1e-3) & ((np.abs(np.interp(v, run, path[:, 0]) + 0.1) < 0.045) | (np.abs(np.interp(v, run, path[:, 0]) - 0.21) < 0.045))
    q, rest = over(p, start, nu, nv, chairs, slack=1.08, seed=11, seconds=2.0, stiff=0.07, pins=pegs)  # old and washed soft: it hangs in a belly between the chairs, and in folds down their backs
    # Its cells are wider than a chair's posts: over and before those it is drawn out by hand, then evened.
    posts, _ = shapes(p, chairs)
    posts = posts[posts[:, 2] > top - 0.25]
    fore, high = float(posts[:, 1].min()), float(posts[:, 2].max())
    for turn in range(3):
        by = np.exp(-(((np.abs(q[..., 0] - x) - 0.57) / 0.13) ** 2))
        hangs = (q[..., 1] < fore + 0.12) & (q[..., 2] < high - 0.01)
        q[..., 1] = np.where(hangs, q[..., 1] + by * np.minimum(0, fore - 0.05 - q[..., 1]), q[..., 1])
        lies = (q[..., 1] > fore - 0.02) & (q[..., 1] < fore + 0.45) & (q[..., 2] > high - 0.12)
        q[..., 2] = np.where(lies, q[..., 2] + by * np.maximum(0, high + 0.016 - q[..., 2]), q[..., 2])
        if turn == 2:
            break
        q[1:-1, 1:-1] = (4 * q[1:-1, 1:-1] + q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 8
    tone = lambda a, b: dyes[0] if a in (0, nu - 1) or b in (0, nv - 1) else dim(dyes[1 + ((a - 1) // 3 * 2 + (b - 1) // 3 * 3) % 5], 1.0 if ((a - 1) % 3 == 1) == ((b - 1) % 3 == 1) else 0.9)
    sheets(p, q, rest, "curtain", tone)
    way = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0))
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
    sheets(p, (q - 0.015 * way)[:, ::-1], rest[:, ::-1], "curtain", dim(dyes[1], 0.8))  # its lining, plain
    c.a.lamp("table", (x + 0.12, y + 0.06, 0.36), 0.26, (1, 0.62, 0.25), 0.03, c.name)
    with at(p, (x, y - 0.1, 0)):  # in it: two pillows, a torch still on, a book open on its face, the bear, who was being read to
        for s, px in ((-1, -0.24), (1, 0.2)):
            with at(p, (px, 0.19, 0.055), 8 * s, pitch=-26):
                puff(p, (-0.21, -0.05, 0), (0.21, 0.05, 0.34), 0.05, "plaster", ((0.6, 0.59, 0.56, 0), (0.5, 0.42, 0.36, 0))[s > 0], 0.035, 3, wob=0.012, seed=5 + s)
        with at(p, (-0.24, 0.06, 0.0), 12):
            bear(p, srgb("#a87840", "wool"), 0.95, srgb("#1e4a30", "cloth_plain"))
        with at(p, (0.16, -0.06, 0.004), -24):
            for s in (-1, 1):
                p.poly([(0, -0.1, 0.034), (0, 0.1, 0.034), (s * 0.13, 0.1, 0.0), (s * 0.13, -0.1, 0.0)][:: -s], "paper", srgb("#2a4a8a", "paper"))
        with at(p, (0.3, 0.02, 0.03), 118):  # the torch
            p.tube([(-0.1, 0, 0), (0.03, 0, 0)], 0.018, "plastic", 12, srgb("#c8a020", "plastic"))
            p.tube([(0.03, 0, 0), (0.06, 0, 0), (0.075, 0, 0)], [0.018, 0.029, 0.03], "plastic", 14, srgb("#1c1c20", "plastic"))
            with at(p, (0.0755, 0, 0), 90, pitch=90):
                disc(p, (0, 0, 0), 0.026, "lit", glow("#ffe0a0", 7), 14)
    for i in range(12):
        ball(p, (float(rng.uniform(w * 0.4, w * 0.56)), float(rng.uniform(d * 0.24, d * 0.34)), 0.008), 0.011, "trim", srgb("#e0d4a8", "trim"), 5, 3)


def trains(c: Room) -> None:
    """engineer: a line runs round the tree and a second one along the wall under the ceiling. Five clocks agree. One does not."""
    p, w, d, h, _rng = c.p, c.w, c.d, c.h, c.rng
    from rooms import railway
    tx, ty = w * 0.74, 0.98  # where `living` puts its tree by the window
    railway(p, tx, ty, 1.0, 2.75)
    z = min(h - 0.42, 2.02)
    with c.on("back", w * 0.5, z):
        p.box((-w * 0.47, -0.14, -0.02), (w * 0.47, 0, 0), "oak", WOOD, skip="k")
        rails(p, w * 0.92)
        for i, t in enumerate(("#1f4a34", "#8a2420", "#8a2420", "#c8a850", "#24406e", "#24406e")):
            with at(p, (-0.95 + 0.36 * i, -0.07, 0.0062), scale=1.35):
                loco(p, 1.0, t, both=False) if i == 0 else wagon(p, t, both=False)
    for i in range(6):  # over the sofa, in a row, each with its label
        with c.on("back", w * 0.14 + (w * 0.72) * i / 5, z - 0.27):
            wall_clock(p, 0.142, *((11, 52) if i != 4 else (3, 17)), rim=("#5a3a20", "#26262a")[i % 2], dial="#a8a08a")  # big enough to be read from the pavement
            quad(p, -0.075, -0.215, 0.075, -0.175, "paper", (0.7, 0.68, 0.6, 0), -0.006)
            quad(p, -0.055, -0.2, 0.055 - 0.02 * (i % 3), -0.19, "paper", srgb("#28303a", "paper"), -0.0075)
    with at(p, (w * 0.4 + 0.1, d * 0.5 - 0.1, 0.42), -8):  # the timetable he wrote, and a signal lamp
        level(p, -0.12, -0.08, 0.12, 0.09, 0.004, "paper", (1, 0.97, 0.88, 0))
        for i in range(6):
            level(p, -0.1, 0.065 - 0.024 * i, 0.08, 0.072 - 0.024 * i, 0.005, "paper", srgb("#28407a", "paper"))


def forty_glasses(c: Room) -> None:
    """party, the living room: every flat thing has glasses on it. The cake is cut for all."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    drinks = ("#a84a18", "#c89a40", "#7a1420", "#c8b890", "#3a1a10")
    tx, ty, tz = w * 0.5, d * 0.42, 0.42
    with at(p, (tx, ty, tz), 3):
        with at(p, (0.0, 0.03, 0.002)):
            cake(p)
        for i in range(12):
            a = i * 0.55 + 0.2
            x, y = 0.43 * math.cos(a) * (1 + 0.12 * (i % 3)), 0.22 * math.sin(a)
            if math.hypot(x + 0.4, y - 0.19) < 0.13:  # the plates are there
                x, y = -0.22 - 0.07 * (i % 2), -0.02 + 0.1 * (i % 3)
            with at(p, (x, y, 0)):
                tumbler(p, rng, float(rng.uniform(0.1, 0.7)), drinks[i % 5], 0.09 + 0.03 * (i % 2))
        for i in range(4):
            with at(p, (-0.41 + 0.006 * i, 0.2 - 0.008 * i, 0.0065 * i)):
                plate(p, 0.08, sides=14)
    for i in range(9):  # along the mantel
        with at(p, (w * 0.52 - 0.72 + 0.165 * i, d - 0.46 + 0.03 * (i % 2), 1.39)):
            tumbler(p, rng, float(rng.uniform(0.0, 0.6)), drinks[(i * 2) % 5])
    for i in range(5):  # on the television
        with at(p, (w * 0.79 - 0.2 + 0.1 * i, d - 0.38 + 0.04 * (i % 2), 0.56 + 0.58 * 0.8)):
            tumbler(p, rng, float(rng.uniform(0.1, 0.6)), drinks[(i * 3) % 5])
    for i in range(6):  # and on the floor by the chair and the sofa
        with at(p, ((0.95 if i < 3 else w - 1.12) + 0.08 * (i % 3), d * (0.42 if i < 3 else 0.3) + 0.09 * (i % 2), 0)):
            tumbler(p, rng, float(rng.uniform(0.1, 0.6)), drinks[i % 5])
    # Streamers from corner to corner, a paper bell in the middle; some have come down
    for k, (a, b, t) in enumerate((((0.05, d - 0.05), (w - 0.05, 0.6), "#a82028"), ((w - 0.05, d - 0.05), (0.05, 0.6), "#1f6a38"))):
        n = 34
        s = np.linspace(0, 1, n)
        for i in range(n - 1):
            q = [np.array([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, h - 0.05 - 0.34 * math.sin(u * math.pi)]) for u in (s[i], s[i + 1])]
            tw = [np.array([0, 0, 1.0]) * math.cos(i_ * 0.9 + k) + np.array([0.6, 0.6, 0]) * math.sin(i_ * 0.9 + k) for i_ in (i, i + 1)]
            v = [q[0] - tw[0] * 0.028, q[1] - tw[1] * 0.028, q[1] + tw[1] * 0.028, q[0] + tw[0] * 0.028]
            p.poly(v, "paper", srgb(t, "paper")), p.poly(v[::-1], "paper", dim(srgb(t, "paper"), 0.8))
    for i in range(3):  # paper hats, left where their heads were
        with at(p, ((w * 0.36, w * 0.66, w - 0.55)[i], (d * 0.5, d * 0.36, d * 0.52)[i], (0, 0, 0.5)[i]), roll=(80, 0, 12)[i]):
            p.lathe([(0.07, 0), (0.001, 0.19)], "paper", 9, tint=srgb(("#c8a020", "#b02838", "#2a5a9a")[i], "paper"))
    for i in range(3):
        with at(p, (w * 0.36 + 0.09 * i, d - 0.62 + 0.03 * i, 0.3)):
            bottle(p, ("#1e3a26", "#2a1810", "#1e3a26")[i])
    c.a.sound("music", (w * 0.8, d - 0.3, 0.8))


def dishes(c: Room) -> None:
    """party, the kitchen: it has all been carried out here and left."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    cz = 0.9
    fx = 0.82  # as in `kitchen`: the counter begins there, the basin is at `sink`
    sink = fx + (w - fx) * 0.42
    china = (1, 1, 0.97, 0)
    for x, yy, z0, n in ((fx + 0.43, d - 0.21, cz, 8), (sink - 0.1, d - 0.33, cz - 0.168, 12), (w - 0.2, d - 0.3, cz, 11)):  # towers of plates, one of them in the sink; a fork between two, a crust on the last
        turn = 0.0
        for k in range(n):
            turn += float(rng.uniform(-1.2, 1.4))
            with at(p, (x + 0.006 * math.sin(turn), yy + 0.006 * math.cos(turn), z0 + 0.0105 * k), pitch=1.1 * math.sin(turn), roll=1.1 * math.cos(turn)):
                p.lathe([(0.07, 0.001), (0.118, 0.0135), (0.117, 0.0165)], "glaze", 14, tint=dim(china, 1.0 - 0.07 * (k % 2)))
                if k == n - 1:
                    p.lathe([(0.117, 0.0165), (0.085, 0.008), (0.07, 0.0055), (0.0005, 0.0055)], "glaze", 14, tint=china)
                    p.tube([(-0.09, 0.03, 0.02), (0.02, 0.01, 0.011), (0.13, -0.02, 0.024)], [0.0055, 0.0035, 0.0045], "chrome", 6)
                    ball(p, (0.03, -0.03, 0.012), 0.017, "paint", srgb("#8a5a2a"), 8, 4, 0.5)

    drinks = ("#a84a18", "#c89a40", "#7a1420", "#c8b890")
    for i in range(10):
        with at(p, (fx + 0.07 + 0.072 * i, d - 0.5 + 0.045 * (i % 2) - 0.03 * (i > 7), cz)):
            tumbler(p, rng, float(rng.uniform(0.0, 0.5)), drinks[i % 4])
    for i in range(6):
        with at(p, (sink + 0.42 + 0.083 * i, d - 0.12 - 0.05 * (i % 2), cz)):
            bottle(p, ("#1e3a26", "#4a2a14", "#2a1810")[i % 3], 0.27 + 0.03 * (i % 2), ("#d8ccb0", "#a82820", "#c8a850")[i % 3])
    with at(p, (w * 0.55 + 0.34, 1.12 + 0.12, 0.74)):  # punch, the ladle in it
        p.lathe(rounded([(0.055, 0.0), (0.062, 0.006), (0.045, 0.02), (0.1, 0.045), (0.145, 0.09), (0.152, 0.13), (0.158, 0.135), (0.15, 0.136), (0.142, 0.1)], 2), "chrome", 22, tint=(0.55, 0.56, 0.6, 0))
        disc(p, (0, 0, 0.1), 0.143, "glaze", srgb("#8a1420", "glaze"), 22)
        for i in range(4):  # slices of orange swimming in it, their rind brighter
            for r, tone, h in ((0.034, "#d87818", 0.1015), (0.029, "#e8b060", 0.1022)):
                disc(p, (0.075 * math.cos(i * 1.7), 0.075 * math.sin(i * 1.7), h), r, "paint", srgb(tone), 12)
        p.tube([(0.02, 0.0, 0.092), (0.09, 0.03, 0.13), (0.15, 0.045, 0.2), (0.17, 0.05, 0.19)], 0.0045, "chrome", 7)
        p.lathe([(0.001, 0.07), (0.02, 0.074), (0.031, 0.09), (0.031, 0.099)], "chrome", 12, (0.0, 0.0, 0.004))


def vigil(c: Room) -> None:
    """grandmother: a chair that faces the street, a lamp, the telephone on its longest cord. All of them look down from the walls."""
    p, w, d, h, rng = c.p, c.w, c.d, c.h, c.rng
    from rooms import afghanlet, armchair
    x = w * 0.5 + 0.82
    with at(p, (x, 0.95, 0), -14):
        armchair(c, (1.5, 0.95, 0.9))
        with at(p, (0.02, 0.02, 0.42)):
            afghanlet(p, ("#6a5a7a", "#d8cdb0", "#a86a70", "#7a94b0"))
    with at(p, (x + 0.72, 0.85, 0)):
        table(p, 0.44, 0.44, 0.58, "walnut", (0.75, 0.65, 0.55, 0), legs="turned")
        doily(p, 0.26, 0.583)
        with at(p, (0.06, 0.09, 0.584)):
            lamp_table(c.a, c.name, "rose", 0.56, 0.42, True)
        with at(p, (-0.08, -0.09, 0.584), -10):
            telephone(p, "#c8b890", [(0, 0.1, 0.01), (-0.12, 0.2, 0.0), (-0.25, 0.16, -0.3), (-0.3, 0.3, -0.57), (-0.5, 0.9, -0.575), (-0.3, 1.8, -0.575)])
        with at(p, (0.2, -0.17, 0.584)):
            p.lathe([(0.03, 0), (0.042, 0.035), (0.045, 0.06)], "trim", 9)  # tea, and its saucer
            disc(p, (0, 0, 0.05), 0.04, "paint", srgb("#6a3a14"), 9)
    # The walls: sixty of them, from the rail to the ceiling, hung as they came
    for side, a, b, n in (("back", 0.25, w - 0.25, 26), ("left", 0.5, d - 0.3, 18), ("right", 0.5, d - 0.3, 18)):
        spots, tries = [], 0
        while len(spots) < n and tries < 900:
            tries += 1
            q = (float(rng.uniform(a, b)), float(rng.uniform(1.18, h - 0.34)), float(rng.choice([0.13, 0.16, 0.2])))
            if all(abs(q[0] - o[0]) > (q[2] + o[2]) * 0.56 or abs(q[1] - o[1]) > (q[2] + o[2]) * 0.72 for o in spots):
                spots.append(q)
        for s in spots:
            with c.on(side, s[0], s[1]):
                frames(p, rng, [(0, 0, s[2])])


def half_wrapped(c: Room) -> None:
    """den: a bicycle for somebody who was that size last winter; pizza; a sleeping bag laid out on the sofa for him."""
    p, w, d, rng = c.p, c.w, c.d, c.rng
    with at(p, (w * 0.42, d * 0.42, 0), 10):
        bicycle(p, rng=rng)
    with at(p, (w * 0.65, d * 0.35, 0), -24):
        pizza(p, rng)
    for i in range(3):
        p.lathe([(0.03, 0), (0.033, 0.01), (0.033, 0.11), (0.027, 0.12), (0.001, 0.119)], "chrome", 8, (w * 0.77 + 0.09 * i, d * 0.42 + 0.05 * (i % 2), 0), srgb(("#2a5a8a", "#8a2030")[i % 2], "chrome"))
    f = lambda u, v: np.c_[w * 0.33 - 0.85 + 1.7 * u, d - 0.98 + 0.52 * v, 0.47 + 0.07 * np.sin(np.pi * v) ** 0.5 * (0.75 + 0.25 * np.sin(u * 24))]
    cells(p, f, 14, 4, "cloth_plain", lambda i, j: srgb("#2a4a8a" if i % 4 else "#a83a28", "cloth_plain"))
    with at(p, (w * 0.33 - 0.72, d - 0.72, 0.5), 8):
        puff(p, (-0.18, -0.13, 0), (0.18, 0.13, 0.1), 0.045, "trim", (0.52, 0.51, 0.48, 0), 0.02, 2, skip="b")
    with at(p, (w * 0.33 + 0.55, d - 0.75, 0.53), -20):
        from things import bear
        bear(p, srgb("#8a5a30", "wool"), 0.8)


def grace(c: Room) -> None:
    """dinner: food on the table and still hot. The eleventh chair came from the kitchen and stands where nobody has laid."""
    p, w, d = c.p, c.w, c.d
    y0, y1, tz = 0.85, min(d - 1.05, 3.3), 0.75
    my, tx = (y0 + y1) / 2, w * 0.5
    with at(p, (tx + 0.02, my + 0.66, tz + 0.005), 76):
        bird(p)
    for x, y, r, dish, band, dye, food in ((-0.13, -0.62, 0.105, "#d8d2c0", "#8c1a1c", "#d8cc98", "mash"), (0.15, -0.36, 0.085, "#5a78a0", "", "#7a1420", "berries"), (-0.15, 0.2, 0.1, "#d8d2c0", "#4a6a3a", "#3f6a28", "beans"), (0.15, 0.24, 0.095, "#a83a34", "", "#c86a20", "carrots")):
        with at(p, (tx + x, my + y, tz + 0.005)):
            bowl(p, r, 0.062, dish, band=band)
            helping(p, r * 0.9, 0.048, dye, food)
            with at(p, (0.035, 0.0, 0.062), -20, pitch=18), at(p, (0.0, -0.085, 0.012), 0, scale=1.25):  # a serving spoon stuck in it, its handle over the rim
                cutlery(p, "spoon", 0.2)
    with at(p, (tx - 0.13, my - 0.86, tz + 0.005), 62):  # rolls in a napkin
        p.lathe([(0.07, 0), (0.1, 0.03), (0.108, 0.045), (0.1, 0.045), (0.07, 0.012)], "wood_raw", 18, tint=(0.62, 0.48, 0.3, 0))
        for k in range(7):
            q = k * 1.047
            ball(p, (0.057 * math.cos(q) * (k < 6), 0.057 * math.sin(q) * (k < 6), 0.045 + 0.022 * (k == 6)), 0.033, "paint", dim(srgb("#b8742c"), 0.9 + 0.1 * (k % 3)), 10, 6, 0.72)
    with at(p, (w - 0.62, 0.72, 0), -112):  # by itself, the seat toward the table
        chair(p, "windsor", "oak", (0.46, 0.38, 0.3, 0))
    with at(p, (tx + 1.06, my - 0.2, 0.0), 30):  # a napkin that fell
        puff(p, (-0.1, -0.08, 0), (0.1, 0.08, 0.025), 0.012, "cloth_plain", srgb("#8c1a1c", "cloth_plain"), 0.008, wob=0.012, skip="b")


ROOMS = {"nest": nest, "nursery": nursery, "teen": teen, "foyer": foyer, "alone": alone, "bench": bench, "coats": coats_on_bed, "timer": timer, "weekend": weekend_kitchen, "bakery": bakery, "library": library}
TALES = {"untangle": untangle, "matching": matching, "handmade": handmade, "trains": trains, "glasses": forty_glasses, "dishes": dishes, "vigil": vigil, "bicycle": half_wrapped, "grace": grace}
__all__ = ["ROOMS", "TALES", "drape", "rod", "sofa", "vase_plant", "wreath"]
