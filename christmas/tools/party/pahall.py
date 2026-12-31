"""The hall of the party: a table with a glass that is full, a board with fourteen reels of ribbon, nineteen photographs of one picture, and at its end the open door with a fire in it. Axes of the plan, floor at 0."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from boots import boot
from cothings import newsprint
from forms import bend, loops, oblong, raise_, soft
from kit import Asset, Mesh, Tint, srgb
from lying import stamp
from paplan import CEIL, HOLES, Y1
from pathings import (
    RIBBONS,
    band,
    crown,
    glass,
    milk_bottle,
    streamer,
    tints,
    wire_carrier,
)
from prints import framed
from small import aimed, carton, flex, ink, plugged
from things import at, ball, dim, grained, lamp_table, level, puff, quad
from walls import on, outlet, switch

WALNUT: Tint = (0.56, 0.52, 0.48, 0.05)
BRASS, STEEL = srgb("#a88a4a", "chrome"), srgb("#a4a6a8", "chrome")
PINE: Tint = (0.58, 0.58, 0.56, 0.05)
TABLE = (0.86, 1.10, 0.33, 0.76)
"""The table by the door: the middle of it along the wall, how long, how deep, how high."""


def hall_table(a: Asset) -> None:
    """Narrow, on four thin legs, a drawer in it. What stands on it is there for whoever comes in."""
    p = a.near
    y, w, d, h = TABLE
    with on(p, "W", -1.45, y), at(p, (0, -0.014, 0)):
        first = len(p.faces)
        a.solid_box(-w / 2, -d, w / 2, 0)
        for x in (-w / 2 + 0.03, w / 2 - 0.03):
            for v in (-d + 0.03, -0.03):
                p.tube([(x, v, 0.0), (x, v, h - 0.02)], [0.0105, 0.0185], "walnut", 12, WALNUT)
        soft(p, (-w / 2, -d, h - 0.022), (w / 2, 0, h), 0.005, "walnut", WALNUT, "k")
        p.box((-w / 2 + 0.03, -d + 0.02, h - 0.12), (w / 2 - 0.03, -0.01, h - 0.022), "walnut", dim(WALNUT, 0.9), skip="kt")
        soft(p, (-0.20, -d + 0.008, h - 0.115), (0.20, -d + 0.022, h - 0.027), 0.003, "walnut", WALNUT, "k")
        ball(p, (0, -d - 0.004, h - 0.07), 0.010, "chrome", BRASS, 14, 8)
        grained(p, first)
        with at(p, (-0.43, -0.13, h)):
            lamp_table(a, "hall", "brass", 0.56, 0.18)
        # The glass that is full; a ribbon round it that is nobody's yet
        with at(p, (0.0, -0.225, h + 0.0005), 8):
            glass(p, "coupe", "", 0.86, "nog", 24, film=False)
            ball(p, (0.012, -0.010, 0.1212), 0.0022, "wool", srgb("#6a4020", "wool"), 6, 3, 0.4)
            for k in range(9):  # nutmeg
                b = k * 2.4
                ball(p, (0.0042 * k * math.cos(b), 0.0042 * k * math.sin(b), 0.1208), 0.0011, "wool", srgb("#6a4020", "wool"), 5, 2, 0.4)
        # Clean ones, upside down on a cloth
        level(p, 0.20, -0.30, 0.52, -0.05, h + 0.0012, "cloth_plain", srgb("#d8d0bc", "cloth_plain"))
        for i in range(5):
            u, v = 0.255 + 0.085 * (i % 3) + 0.03 * (i // 3), -0.235 + 0.115 * (i // 3)
            with at(p, (u, v, h + 0.0022 + 0.0855), 20 * i, pitch=180):
                glass(p, "rocks", None, -1.0, "water")
        with at(p, (-0.19, -0.115, h + 0.0004), 14):
            wire_carrier(p, 2, 1)
            for s in (-1, 1):
                with at(p, (s * 0.049, 0, 0.0085)):
                    milk_bottle(p, 0.86 if s < 0 else 0.4, cap=s < 0)
        # The ribbon that has just been cut from, over the edge and down; scissors on it
        one, two = tints("")
        q = bend([(0.125, -0.10, h + 0.003), (0.13, -0.18, h + 0.0022), (0.115, -0.27, h + 0.002), (0.12, -d - 0.004, h + 0.0015), (0.121, -d - 0.008, h - 0.03), (0.10, -d - 0.010, h - 0.16), (0.13, -d - 0.018, h - 0.31), (0.105, -d - 0.012, h - 0.43)], 4)
        n = len(q)
        side = np.tile((1.0, 0.0, 0.0), (n, 1)) * 0.0052
        band(p, q[::-1], side, one, two)
        with at(p, (0.115, -0.215, h + 0.0045), 118):
            scissors(p)
        with at(p, (-0.02, -0.105, h + 0.0004), -6):
            book(p)
    with on(p, "W", -1.45, 0.36, 0.3):
        w_ = plugged(p, hue="#4a3a28")
    flex(p, [w_, (-1.42, 0.36, 0.45), (-1.43, 0.37, 0.70), (-1.42, 0.385, 0.768), (-1.40, 0.41, 0.767)], "#4a3a28")
    outlet(p, "W", -1.45, 0.36)


def scissors(p: Mesh) -> None:
    """Dressmaker's, open a hand's breadth, flat on what they cut. Their points toward -y."""
    for s in (-1, 1):
        with at(p, (0, 0, 0.0008 * (s > 0)), 9 * s):
            v = [(-0.0045 * s, 0.012, 0.0), (0.0055 * s, 0.010, 0.0), (0.0016 * s, -0.098, 0.0), (-0.0002 * s, -0.099, 0.0)]
            up = [(x, y, 0.0028 if i < 2 else 0.0016) for i, (x, y, _) in enumerate(v)]
            f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
            p.add(np.array([*v, *up]), f if s < 0 else [q[::-1] for q in f], "chrome", STEEL)
            t = np.linspace(0, 2 * math.pi, 17)
            p.tube(np.c_[s * 0.017 + 0.0125 * np.cos(t), 0.058 + 0.019 * np.sin(t), np.full(17, 0.0040)], 0.0034, "plastic", 8, srgb("#1b1b1d", "plastic"), caps=False)
            p.tube([(s * 0.001, 0.008, 0.002), (s * 0.006, 0.026, 0.003), (s * 0.0085, 0.044, 0.004)], [0.0042, 0.0034, 0.0034], "plastic", 8, srgb("#1b1b1d", "plastic"))
    p.lathe([(0.0042, 0.003), (0.0036, 0.0046), (0.0005, 0.005)], "chrome", 12, tint=BRASS)


def book(p: Mesh) -> None:
    """The visitors' book, open: on the left signatures as scribbles, on the right one line with nothing on it yet, and a pen."""
    p.box((-0.150, -0.105, 0.0), (0.150, 0.105, 0.003), "cloth_plain", srgb("#5c1f24", "cloth_plain"), skip="b")
    for s in (-1, 1):
        lie = lambda u, v, s=s: np.c_[s * 0.145 * u, (v - 0.5) * 0.2, 0.0035 + 0.013 * np.sin(np.clip(u * 1.15, 0, 1) * math.pi) ** 0.8 * (1 - 0.35 * u)]
        if s > 0:
            p.grid(lie, 6, 1, "paper", (0.96, 0.93, 0.83, 0))
        else:
            p.grid(lambda u, v, f=lie: f(1 - u, v), 6, 1, "paper", (0.95, 0.92, 0.82, 0))
        own = np.random.default_rng(20 + s)
        for i in range(10 if s < 0 else 3):
            y, u0, u1 = 0.080 - 0.0175 * i, 0.18, float(own.uniform(0.5, 0.85))
            x = np.linspace(u0, u1, 15)
            z = 0.0035 + 0.013 * np.sin(np.clip(x * 1.15, 0, 1) * math.pi) ** 0.8 * (1 - 0.35 * x) + 0.0006
            w = 0.0032 * np.sin(np.arange(15) * 2.2 + i) * own.uniform(0.6, 1.2, 15)
            c = np.c_[s * 0.145 * x, y + w, z]
            v = np.vstack([c - (0, 0.0005, 0), c + (0, 0.0005, 0)])
            f = [(k, k + 1, 16 + k, 15 + k)[:: s] for k in range(14)]
            p.add(v, f, "paper", ink(("#1c2a5a", "#1a1a1c", "#6a1c20")[i % 3]))
    p.tube([(0.035, -0.055, 0.0195), (0.105, 0.015, 0.0205)], [0.0032, 0.0042], "plastic", 10, srgb("#1c2a5a", "plastic"))
    p.tube([(0.028, -0.062, 0.0188), (0.035, -0.055, 0.0195)], [0.0006, 0.003], "chrome", 10, BRASS)


# --- The board with the reels
def board(p: Mesh) -> None:
    """A field of her old switchboard, walnut and black, let go for five dollars when the exchange went automatic: two rows of jacks, a cord still in one; under it on brass pegs fourteen reels of ribbon, one for each house and one that has only just been begun."""
    with on(p, "W", -1.45, TABLE[0], 1.60):
        soft(p, (-0.46, -0.030, -0.215), (0.46, 0.0, 0.225), 0.005, "walnut", WALNUT, "k")
        p.bevel_box((-0.43, -0.034, 0.055), (0.43, -0.028, 0.200), 0.002, "plastic", srgb("#151517", "plastic"))
        for j in range(2):
            for i in range(20):
                x, z = -0.39 + 0.041 * i, 0.095 + 0.062 * j
                with at(p, (x, -0.0342, z), pitch=90):
                    p.lathe([(0.0088, 0.0), (0.0084, 0.0022), (0.0050, 0.0024)], "chrome", 9, tint=BRASS)
                    p.lathe([(0.0050, 0.0024), (0.0005, 0.0012)], "rubber", 9)
                quad(p, x - 0.009, z + 0.013, x + 0.009, z + 0.021, "paper", (0.86, 0.82, 0.68, 0), -0.0344)
        # One cord, plugged in at both ends: a call that is still up
        a, b = np.array((-0.39 + 0.041 * 4, -0.034, 0.095)), np.array((-0.39 + 0.041 * 13, -0.034, 0.157))
        q = bend([a - (0, 0.045, 0), a - (-0.01, 0.075, 0.02), a - (-0.09, 0.062, 0.11), (a + b) / 2 - (0, 0.055, 0.135), b - (0.06, 0.066, 0.14), b - (0.008, 0.075, 0.02), b - (0, 0.045, 0)], 4)
        p.tube(q, 0.0034, "cloth_plain", 8, srgb("#8a2a24", "cloth_plain"), caps=False)
        for e in (a, b):
            p.tube([e - (0, 0.0005, 0), e - (0, 0.012, 0), e - (0, 0.013, 0), e - (0, 0.047, 0)], [0.0042, 0.0042, 0.0066, 0.0052], "plastic", 12, srgb("#8a2a24", "plastic"))
        for j in range(2):  # two brass rods in brackets, seven reels on each
            z = -0.005 - 0.112 * j
            p.tube([(-0.435, -0.062, z), (0.435, -0.062, z)], 0.0036, "chrome", 10, BRASS)
            for x in (-0.425, 0.425):
                p.bevel_box((x - 0.0025, -0.070, z - 0.010), (x + 0.0025, -0.028, z + 0.008), 0.001, "chrome", BRASS)
                ball(p, (x + 0.012 * (1 if x > 0 else -1), -0.062, z), 0.0062, "chrome", BRASS, 10, 6)
            for i, house in enumerate(list(RIBBONS)[7 * j : 7 * j + 7]):
                k = i + 7 * j
                reel(p, -0.354 + 0.118 * i + 0.006 * math.sin(k * 2.1), z, house, 0.0195 if house == "" else 0.0340 - 0.0016 * ((k * 5) % 7), k)


def reel(p: Mesh, x: float, z: float, house: str, r: float, i: int) -> None:
    """Card flanges on a rod along x, ribbon wound between them three fingers wide, its end hanging before the board."""
    one, two = tints(house)
    card = srgb("#cfc4a8", "paper")
    w, big = 0.020, 0.0385
    with at(p, (x, -0.062, z), roll=90):
        for h in (-w - 0.0014, w):
            p.lathe([(0.0042, h), (big, h), (big, h + 0.0014), (0.0042, h + 0.0014)], "paper", 18, tint=card)
        for h0, h1, t in ((-w, w, one),) if one == two else ((-w, -w / 3, one), (-w / 3, w / 3, two), (w / 3, w, one)):
            p.lathe([(r, h0), (r, h1)], "cloth_plain", 18, tint=t)
    long = (0.060, 0.085, 0.050, 0.075, 0.066)[i % 5] if house else 0.10
    q = np.array([(x, -0.062 - r * 0.72, z + r * 0.72), (x, -0.062 - r - 0.0008, z), (x + 0.002, -0.063 - r, z - 0.6 * long), (x + 0.004 * math.sin(i * 2), -0.058 - r, z - long)])
    band(p, bend(q, 3), np.tile((w * 0.93, 0.0, 0.0), (10, 1)), one, two, 0.006)


# --- The photographs
YEARS = [f"party{y}" for y in range(77, 96)]
FRAMES = (("walnut", 0.013), ("oak", 0.012), ("metal", 0.009), ("walnut", 0.016), ("oak", 0.014))


def photographs(p: Mesh) -> None:
    """One a year at the height of one's eyes, ten on the left going in, nine on the right: the same corner, the same canvas, the street in front of it growing older. After the last a nail."""
    from prints import SNAPS
    own = np.random.default_rng(77)
    for i, name in enumerate(YEARS):
        left = i < 10
        y = 2.74 + 0.262 * i if left else 2.98 + 0.262 * (i - 10)
        frame, border = FRAMES[(i * 3 + i // 4) % 5]
        with on(p, "W" if left else "E", -1.45 if left else 0.95, y, 1.555 + float(own.normal(0, 0.004)), roll=float(own.normal(0, 0.7))):
            framed(p, "snaps", name if name in SNAPS else "friends", 0.236, 0.184, frame, srgb("#a88a4a", "metal") if frame == "metal" else (0.5, 0.5, 0.5, 0), border, thick=0.012)
    with on(p, "E", 0.95, 2.98 + 0.262 * 8.55 + 0.02, 1.64):
        p.tube([(0, 0, 0), (0, -0.017, 0.006)], 0.0012, "metal", 7, srgb("#8a867c", "metal"), caps=False)
        p.tube([(0, -0.017, 0.006), (0, -0.0182, 0.0064)], 0.0030, "metal", 9, srgb("#a8a498", "metal"))


# --- What came in from the snow, and what went out to it
KINDS = (("rubber", "#a8201f", 0.25, 0.62), ("fur", "#5d3a26", 0.235, 0.86), ("pac", "#80603a", 0.25, 1.0), ("moon", "#8a7cb4", 0.215, 0.7), ("work", "#96602e", 0.165, 1.0), ("rubber", "#1f4f94", 0.25, 0.56))
"""The last six pairs of twenty: fourteen stand on the step outside (party_step)."""


def wet_boots(a: Asset) -> None:
    p = a.near
    with at(p, (0.735, 1.36, 0), 88):
        newsprint(p, 0.60, 0.40, 4)
    with at(p, (-1.24, 0.80, 0), 91):
        newsprint(p, 0.86, 0.32, 9)
    for i, (x, y, turn) in enumerate(((0.80, 1.18, 92), (0.80, 1.37, 86), (0.79, 1.57, 95), (-1.27, 0.55, -88), (-1.27, 0.82, -93), (-1.26, 1.07, -84))):
        kind, colour, tall, size = KINDS[i]
        gap = 0.058 * size
        for s in (-1, 1):
            c, k = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            at_ = (x + s * gap * c + 0.012 * math.sin(i * 3 + s), y + s * gap * k, 0.0085)
            p.push(at_, yaw=turn + 180 * (i in (1, 4)) + 4 * s, scale=(s * size, size, size))
            stamp(p, boot(kind, colour, tall, 0.55 if i == 1 else 0.0, True, near=100))
            p.pop()


def way_out(a: Asset) -> None:
    """By the garden door: a crock with peeled sticks, a bag torn open, wet soles going out and none coming in."""
    p = a.near
    with at(p, (0.74, 7.36, 0)):
        p.lathe([(0.095, 0.0), (0.105, 0.004), (0.112, 0.05), (0.114, 0.30), (0.120, 0.318), (0.118, 0.328), (0.108, 0.328), (0.104, 0.31), (0.102, 0.06), (0.0005, 0.055)], "glaze", 30, tint=srgb("#b8a888", "glaze"))
        p.lathe([(0.1135, 0.20), (0.1140, 0.212)], "glaze", 36, tint=srgb("#2a4a7a", "glaze"))
        a.solid_circle((0, 0), 0.12)
        own = np.random.default_rng(6)
        for i in range(6):
            t = i * 1.1 + 0.4
            foot, top = np.array((0.05 * math.cos(t + 2.6), 0.05 * math.sin(t + 2.6), 0.062)), np.array((0.105 * math.cos(t), 0.105 * math.sin(t), 0.33))
            way = (top - foot) / np.linalg.norm(top - foot)
            long = float(own.uniform(0.86, 1.05))
            q = bend([foot, foot + way * long * 0.5 + (0.008 * math.sin(i), 0.006, 0), foot + way * long], 2)
            p.tube(q, np.linspace(0.0058, 0.0028, len(q)), "oak", 8, (0.80, 0.86, 0.90, 0.0) if i % 2 else (0.46, 0.44, 0.42, 0.0))
    with at(p, (0.60, 7.02, 0), 26):  # the marshmallows, on a small crate
        first = len(p.faces)
        for z in (0.03, 0.12, 0.21):
            for lo, hi in (((-0.17, -0.125, z), (0.17, -0.115, z + 0.065)), ((-0.17, 0.115, z), (0.17, 0.125, z + 0.065)), ((-0.18, -0.125, z), (-0.17, 0.125, z + 0.065)), ((0.17, -0.125, z), (0.18, 0.125, z + 0.065))):
                p.bevel_box(lo, hi, 0.002, "oak", dim(PINE, 0.9 + z))
        for lo, hi in (((-0.182, -0.128, 0.275), (-0.06, 0.128, 0.285)), ((-0.056, -0.128, 0.275), (0.06, 0.128, 0.285)), ((0.064, -0.128, 0.275), (0.182, 0.128, 0.285))):
            p.bevel_box(lo, hi, 0.002, "oak", PINE)
        grained(p, first)
        a.solid_box(-0.17, -0.12, 0.17, 0.12, 0.4)
        sack(p)
    # Soles, wet, from the room of the picture and the kitchen to the door
    own = np.random.default_rng(20)
    dark: Tint = (0.27, 0.27, 0.30, 0.75)
    for k in range(26):
        s = 1 if k % 2 else -1
        u = float(own.uniform(0, 1))
        y = 5.6 + 1.95 * u + 0.1 * float(own.normal())
        x = -0.35 - 0.42 * u + float(own.normal(0, 0.16)) + 0.09 * s
        if not (-1.15 < x < 0.5 and 5.4 < y < 7.55):
            continue
        with at(p, (x, y, 0.0010), float(own.normal(-10, 16)) + 180, scale=float(own.choice([0.72, 0.9, 1.0]))):
            sole = oblong(-0.042, -0.135, 0.042, 0.02, 0.04, 4)
            heel = oblong(-0.032, 0.05, 0.032, 0.12, 0.028, 4)
            for o in (sole, heel):
                p.poly(raise_(o, 0), "oak", dim(dark, float(own.uniform(0.85, 1.25))))
    with at(p, (-0.80, 7.22, 0.0), 2):  # the mat, pushed crooked by all of them
        puff(p, (-0.36, -0.22, 0.0), (0.36, 0.22, 0.016), 0.007, "wool", srgb("#5a4630", "wool"), 0.0, 3, skip="b")
        for x in (-0.31, 0.31):
            level(p, x - 0.012, -0.20, x + 0.012, 0.20, 0.0166, "wool", srgb("#8a2018", "wool"))


def sack(p: Mesh) -> None:
    """Of thin plastic, torn open at one side, white lumps, some of them on the crate."""
    white, film = srgb("#ece6da", "wool"), srgb("#c8d4dc", "plastic")
    rng = np.random.default_rng(3)
    lump = [(0.0005, 0.0), (0.0115, 0.0005), (0.0142, 0.004), (0.0146, 0.012), (0.0140, 0.021), (0.0112, 0.0245), (0.0005, 0.025)]
    for i in range(13):
        x, y, z = (float(rng.uniform(-0.07, 0.06)), float(rng.uniform(-0.05, 0.05)), 0.286 + 0.020 * (i % 3)) if i < 9 else (0.10 + 0.032 * (i - 9), -0.05 + 0.04 * ((i * 7) % 3), 0.2855)
        with at(p, (x, y, z), 40 * i, (0, 90, 70, 20)[i % 4] if i < 9 else 0):
            p.lathe(lump, "cloth_plain", 14, tint=dim(white, float(rng.uniform(0.92, 1.06))))
    n = 24
    t = np.arange(n) / n * 2 * math.pi
    ring = lambda r, z, k: np.c_[(r * 1.25 + 0.004 * np.sin(5 * t + k)) * np.cos(t) - 0.01, (r + 0.005 * np.sin(7 * t + k * 2)) * np.sin(t), np.full(n, z) + 0.006 * np.sin(3 * t + k) * (z > 0.30)]
    loops(p, [ring(0.066, 0.2862, 0), ring(0.082, 0.296, 1), ring(0.084, 0.312, 2), ring(0.078, 0.322, 3)], "plastic", film)
    with at(p, (-0.01, -0.0835, 0.303)):
        p.poly([(-0.03, 0, -0.011), (0.03, 0, -0.011), (0.03, 0, 0.011), (-0.03, 0, 0.011)], "paper", ink("#c8504a"))


def strung(a: Asset, q: np.ndarray, out: Callable[[np.ndarray], tuple[float, float, float]], string: int, every: float = 0.21, first: float = 0.06) -> None:
    """A green wire along the points, C7 bulbs in their sockets on it. out: which way one points, from where it is."""
    p, wire = a.near, srgb("#17351f", "plastic")
    p.tube(q, 0.0022, "plastic", 6, wire, caps=False)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    hues = ("red", "amber", "green", "orange", "blue")
    for i in range(int((run[-1] - first) / every) + 1):
        c = np.array([np.interp(first + every * i, run, q[:, k]) for k in range(3)])
        way = np.array(out(c)) + (0.12 * math.sin(i * 2.3), 0.12 * math.sin(i * 3.1), 0.1 * math.sin(i * 1.7))
        way /= np.linalg.norm(way)
        with aimed(p, tuple(c), tuple(way)):
            p.lathe([(0.0062, -0.004), (0.0080, -0.002), (0.0086, 0.012), (0.0098, 0.0205), (0.0080, 0.0215)], "plastic", 8, tint=wire)
        a.bulb("c7", hues[(i * 3 + i // 5) % 5], c + way * 0.020, way, string=string)


def over_the_years(a: Asset) -> None:
    """A string over each row of photographs, tacked up in shallow bows, and in the middle of the ceiling the bowl of pressed glass that came with the house."""
    p = a.near
    for x, s, y0, y1, string in ((-1.45, 1, 2.62, 5.15, 73), (0.95, -1, 2.85, 5.20, 74)):
        n = 5
        pts = []
        for k in range(n):
            a0, a1 = y0 + (y1 - y0) * k / n, y0 + (y1 - y0) * (k + 1) / n
            pts += [(x + s * 0.012, a0 + (a1 - a0) * u, 1.86 - 0.045 * 4 * u * (1 - u)) for u in (0, 0.25, 0.5, 0.75)]
            ball(p, (x + s * 0.006, a0, 1.862), 0.0045, "plastic", srgb("#d8d2c0", "plastic"), 7, 4)
        pts.append((x + s * 0.012, y1, 1.86))
        # on to a socket: down beside the casing
        end = 5.155 if s > 0 else 2.845
        tail = [(x + s * 0.010, end, 1.80), (x + s * 0.009, end + 0.004, 1.1), (x + s * 0.024, end, 0.93), (x + s * 0.022, end - 0.003, 0.42)]
        q = np.asarray(bend(pts, 2))
        strung(a, q, lambda c, s=s: (s * 0.55, 0.0, -0.8), string)
        side = "W" if s > 0 else "E"
        outlet(p, side, x, end - 0.0, 0.32)
        with on(p, side, x, end, 0.32):
            w = plugged(p, lower=False, hue="#17351f", turn=1)
        flex(p, [pts[-1] if s > 0 else pts[0], *tail, w], "#17351f", sides=6)
    x, y = -0.25, 4.0
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.062, 0), (0.060, 0.012), (0.03, 0.018)], "chrome", 24, tint=BRASS)
        hot = np.array([(1.0, 0.74, 0.42, k) for k in np.repeat((0.05, 0.10, 0.16, 0.24, 0.30, 0.30), 33)])
        p.lathe([(0.158, 0.028), (0.160, 0.034), (0.147, 0.052), (0.105, 0.074), (0.05, 0.086), (0.012, 0.088)], "lit", 32, tint=hot)  # type: ignore[arg-type]
        p.lathe([(0.158, 0.028), (0.03, 0.022)], "glaze", 32, tint=srgb("#d8d2c2", "glaze"))
        p.lathe([(0.010, 0.087), (0.011, 0.095), (0.006, 0.104), (0.0005, 0.106)], "chrome", 14, tint=BRASS)
    a.lamp("ceiling", (x, y, CEIL - 0.12), 0.20, size=0.08, room="hall")


def door_lights(a: Asset) -> None:
    """Round the frame of the garden door a string of C7, tacked up; its lead goes along the skirting to the socket."""
    p = a.near
    h = HOLES["back"]
    x0, x1, y, top = h.a - 0.085, h.b + 0.085, Y1 - 0.016, h.z1 + 0.085
    pts = [(x1, y, 0.62), *((x1 + 0.006 * math.sin(k), y, 0.62 + (top - 0.62) * k / 7) for k in range(1, 7)), (x1, y, top), *((x1 + (x0 - x1) * k / 5, y, top + 0.012 * math.sin(k * 2)) for k in range(1, 5)), (x0, y, top), *((x0, y, top - (top - 1.05) * k / 6) for k in range(1, 7))]
    q = np.asarray(bend(pts, 3))
    strung(a, q, lambda c: (0.35 if c[0] > -0.4 else -0.35 if c[0] < -1.2 else 0.0, -0.8, 0.45 if c[2] > 2.0 else 0.1), 72)
    outlet(p, "N", -0.12, Y1)
    with on(p, "N", -0.12, Y1, 0.3):
        w = plugged(p, hue="#17351f")
    flex(p, [w, (-0.14, Y1 - 0.02, 0.16), (-0.20, Y1 - 0.018, 0.30), (x1 + 0.004, Y1 - 0.016, 0.50), (x1, y, 0.62)], "#17351f")


def hall(a: Asset) -> None:
    p = a.near
    hall_table(a)
    board(p)
    photographs(p)
    wet_boots(a)
    way_out(a)
    door_lights(a)
    over_the_years(a)
    with at(p, (-1.27, 1.29, 0), 84):  # the crowns: a box of them under the table's end
        carton(p, 0.26, 0.24, 0.17, open_=0.03)
        for i, h in enumerate(("dinner", "", "show")):
            with at(p, (-0.05 + 0.05 * i, 0.02 * (-1) ** i, 0.142), 40 * i, 30 - 20 * i):
                crown(p, h, seed=40 + i, r=0.075, squash=0.6)
    streamer(p, (-1.42, 2.62, 2.40), (0.92, 5.24, 2.40), 0.16, "#a8222a", seed=4)
    streamer(p, (0.92, 2.90, 2.40), (-1.42, 5.20, 2.40), 0.18, "#1f6a3a", seed=5)
    switch(p, "W", -1.45, 1.42, 2, (1, 1))
    switch(p, "E", 0.95, 7.05, 1, (1,))
