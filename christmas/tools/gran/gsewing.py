"""The sewing room: a yard and a bit of floor, and forty years of everybody's clothes. The work lies under the needle, the lamp is on over it; the smallest stocking has half its name.
World axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from drape import fall
from gbedroom import BRASS, WOOD, clear, ground, lying, plaque
from gcloth import bulk, knob, layer, limp, panel, pole, show
from gplan import Y0
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import woven
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from prints import framed
from small import blob, cable, flatly, ink, spill, write
from things import at, ball, dim, disc, level, light_bulb, puff, quad
from walls import on

ROOM = "sewing"
OAK: Tint = (0.3, 0.315, 0.38, 0)
"""Older than the rest of the house: her mother's."""
IRON, JAPAN = srgb("#1d1c1d", "metal"), srgb("#101012", "glaze")
GOLD = srgb("#c09a48", "metal")
WHITE: Tint = (0.86, 0.82, 0.74, 0)
Stuffs = tuple[str, Tint, float]
CLOTHES: tuple[Stuffs, ...] = (
    ("cloth_plain", srgb("#4a5c7c", "cloth_plain"), 1), ("wallpaper_small", (0.5, 0.36, 0.36, 0), 1.6), ("plaid", (0.5, 0.42, 0.42, 0), 2.2), ("cloth_plain", srgb("#a8926e", "cloth_plain"), 1), ("wallpaper_small", (0.32, 0.4, 0.5, 0), 1.9),
    ("cloth_plain", srgb("#7c3a3a", "cloth_plain"), 1), ("floral", (0.62, 0.62, 0.6, 0), 2.6), ("cloth_plain", srgb("#8f9db0", "cloth_plain"), 1), ("cloth_plain", srgb("#c9bfa8", "cloth_plain"), 1), ("wallpaper_small", (0.52, 0.5, 0.34, 0), 1.6),
    ("cloth_plain", srgb("#5d6e52", "cloth_plain"), 1), ("wallpaper", (0.42, 0.3, 0.36, 0), 2.4), ("wool", srgb("#6a665e", "wool"), 1.4), ("wallpaper_small", (0.62, 0.62, 0.6, 0), 2.2), ("cloth_plain", srgb("#b48a5a", "cloth_plain"), 1),
)
"""His work shirts, their school dresses, a tablecloth, a coat: material, tint, how much finer it is woven or printed than on a wall."""


def redo(p: Mesh, face: int, stuff: Stuffs, k: float = 1.0) -> None:
    """Another cloth for a face that is already there."""
    p.mats[face] = stuff[0]
    p.tints[face] = np.tile(np.asarray(dim(stuff[1], k), float), (len(p.tints[face]), 1))
    p.uvs[face] = p.uvs[face] * stuff[2]


# --- The machine
def head(p: Mesh) -> None:
    """Black japan and gold leaf, half rubbed off where her left hand lay. The needle at x -0.15, its bed on z 0."""
    p.bevel_box((-0.19, -0.09, 0), (0.18, 0.09, 0.045), 0.012, "glaze", JAPAN)
    way = [(0.125, 0.0, 0.04), (0.125, 0, 0.085), (0.122, 0, 0.14), (0.1, 0, 0.186), (0.045, 0, 0.2), (-0.03, 0, 0.196), (-0.1, 0, 0.19), (-0.15, 0, 0.19)]
    p.tube(way, [0.056, 0.041, 0.036, 0.037, 0.034, 0.031, 0.033, 0.034], "glaze", 12, JAPAN)
    p.bevel_box((-0.176, -0.034, 0.088), (-0.126, 0.034, 0.224), 0.013, "glaze", JAPAN)
    with at(p, (-0.1765, 0, 0), -90):  # the plate at its end
        plaque(p, [(-0.025, 0.1), (0.025, 0.1), (0.027, 0.2), (0.014, 0.216), (-0.014, 0.216), (-0.027, 0.2)], 0.003, 0.0015, "chrome", PLAIN)
    for x, r in ((-0.118, 0.0345), (0.07, 0.0362)):  # bands of gold leaf
        p.tube([(x - 0.002, 0, 0.1908 if x < 0 else 0.1955), (x + 0.002, 0, 0.1912 if x < 0 else 0.1948)], r, "metal", 12, GOLD, caps=False)
    for y, x0, x1 in ((-0.0905, -0.17, 0.16),):
        for z in (0.014, 0.031):
            quad(p, x0, z, x1, z + 0.0016, "metal", GOLD, y)
        for k in range(6):  # a scroll between the lines
            c = x0 + 0.03 + k * 0.054
            p.poly([(c - 0.018, y, 0.0225), (c, y, 0.0185), (c + 0.018, y, 0.0225), (c, y, 0.0275)], "metal", dim(GOLD, 0.8 if k in (1, 2) else 1.1))
    for x0, y0, x1, y1 in ((-0.175, -0.078, 0.165, -0.0762), (-0.175, 0.0762, 0.165, 0.078)):
        level(p, x0, y0, x1, y1, 0.0456, "metal", GOLD)
    level(p, -0.178, -0.03, -0.12, 0.03, 0.0458, "chrome", PLAIN)
    # Needle bar, needle, foot, its lever; the tension; the wheel; a red spool on its pin and the thread's way down
    p.tube([(-0.15, 0, 0.095), (-0.15, 0, 0.074)], 0.0042, "chrome", 6)
    p.tube([(-0.15, 0, 0.076), (-0.15, 0, 0.046)], [0.0012, 0.0008], "chrome", 4, caps=False)
    p.tube([(-0.15, 0.016, 0.095), (-0.15, 0.014, 0.06), (-0.15, 0.004, 0.052)], 0.0034, "chrome", 5)
    p.box((-0.159, -0.018, 0.0485), (-0.141, 0.008, 0.0515), "chrome", skip="b")
    with at(p, (-0.15, -0.034, 0.168), pitch=90):
        p.lathe([(0.004, 0), (0.0125, 0.003), (0.0125, 0.006), (0.004, 0.009), (0.004, 0.018), (0.0004, 0.019)], "chrome", 9)
    with at(p, (0.158, 0, 0.186), roll=90):
        p.lathe([(0.018, 0), (0.024, 0.006), (0.058, 0.01), (0.066, 0.016), (0.066, 0.026), (0.058, 0.03), (0.026, 0.022), (0.022, 0.034), (0.0004, 0.036)], "chrome", 14, tint=(0.44, 0.44, 0.44, 0))
    p.tube([(0.05, 0, 0.225), (0.05, 0, 0.285)], 0.002, "chrome", 4)
    with at(p, (0.05, 0, 0.234)):
        spool(p, "#a02024", upright=True)
    red = srgb("#a02024", "cloth_plain")
    p.tube([(0.042, -0.012, 0.255), (-0.1, -0.02, 0.232), (-0.138, -0.036, 0.215), (-0.142, -0.046, 0.168), (-0.158, -0.04, 0.19), (-0.152, -0.036, 0.1), (-0.15, -0.004, 0.07), (-0.15, -0.002, 0.056)], 0.0007, "cloth_plain", 3, red, caps=False)


def spool(p: Mesh, dye: str, upright: bool = False) -> None:
    """Thread on a wooden reel, along z."""
    p.lathe([(0.0098, 0.004), (0.0112, 0.012), (0.0112, 0.028), (0.0098, 0.036)], "cloth_plain", 12, tint=srgb(dye, "cloth_plain"))
    for z0, z1 in ((0, 0.004), (0.036, 0.04)):
        p.lathe([(0.0138, z0), (0.0138, z1), (0.002, z1)] if z1 > 0.02 else [(0.0138, z0), (0.0138, z1), (0.01, z1 + 0.0005)], "oak", 12, tint=(0.62, 0.62, 0.6, 0))


def treadle(a: Asset) -> Mesh:
    """The table: an oak top on black iron, two little drawers at each end, the pedal and the wheel it drove. Gives what cloth may lie on; its back is at y 0."""
    p, w, d, h = a.near, 0.86, 0.42, 0.76
    a.solid_box(-w / 2, -d, w / 2, 0)
    p.bevel_box((-w / 2, -d, h - 0.028), (w / 2, -0.004, h), 0.008, "oak", OAK)
    for s in (-1, 1):
        x0, x1 = sorted((s * (w / 2 - 0.012), s * (w / 2 - 0.16)))
        p.box((x0, -d + 0.03, h - 0.215), (x1, -0.03, h - 0.028), "oak", dim(OAK, 0.92), skip="t")
        for k in range(2):
            z = h - 0.21 + 0.09 * k
            quad(p, x0 + 0.004, z, x1 - 0.004, z + 0.086, "oak", dim(OAK, 0.15), -d + 0.0296)
            p.bevel_box((x0 + 0.007, -d + 0.02, z + 0.003), (x1 - 0.007, -d + 0.034, z + 0.083), 0.004, "oak", dim(OAK, 1.08))
            knob(p, (x0 + x1) / 2, -d + 0.02, z + 0.043, 0.009, dim(IRON, 2), "metal", 6)
        # An end of iron: two legs that bow, a lyre between them, a rail at the floor
        x = s * (w / 2 - 0.09)
        for q in (-1, 1):
            y = lambda k, q=q: -d / 2 + q * k
            p.tube([(x, y(0.13), h - 0.215), (x, y(0.09), 0.42), (x, y(0.11), 0.2), (x, y(0.175), 0.05), (x, y(0.19), 0.012)], [0.012, 0.01, 0.01, 0.012, 0.016], "metal", 5, IRON)
            t = np.linspace(0, 1, 6)
            p.tube(np.c_[np.full(6, x), y(0) + q * (0.012 + 0.058 * np.sin(t * math.pi * 1.25)), 0.22 + 0.28 * t], 0.0055, "metal", 4, IRON, caps=False)
            p.tube([(x, y(0.0), 0.36), (x, y(0.045), 0.39), (x, y(0.088), 0.43)], 0.005, "metal", 4, IRON, caps=False)
        p.tube([(x, -d / 2 - 0.12, 0.17), (x, -d / 2, 0.2), (x, -d / 2 + 0.12, 0.17)], 0.0075, "metal", 5, IRON, caps=False)
    x = w / 2 - 0.09
    p.tube([(-x, -d / 2, 0.2), (x, -d / 2, 0.2)], 0.008, "metal", 6, IRON, caps=False)
    for s in (-1, 1):
        p.tube([(-s * x, -d / 2 + 0.09, 0.42), (0, -d / 2 + 0.03, 0.31), (s * x, -d / 2 - 0.0, 0.2)], 0.006, "metal", 4, IRON, caps=False)
    # The pedal, a grating worn bright by two soles; the wheel, its belt going up through the top
    with at(p, (-0.03, -d / 2 - 0.01, 0.1), pitch=-9):
        for k in range(8):
            y = -0.1 + 0.0275 * k
            p.box((-0.155, y, 0), (0.155, y + 0.013, 0.009), "metal", dim(IRON, 3.2 if k in (3, 4, 5) else 1.6), skip="b")
        for u in (-0.16, -0.05, 0.05, 0.15):
            p.box((u, -0.108, -0.006), (u + 0.012, 0.112, 0.004), "metal", IRON)
    c, r = np.array([0.225, -d / 2 + 0.0, 0.3]), 0.145
    t = np.linspace(0, 2 * math.pi, 17)
    p.tube(np.c_[np.full(17, c[0]), c[1] + r * np.cos(t), c[2] + r * np.sin(t)], 0.0085, "metal", 4, IRON, caps=False)
    for q in np.arange(5) * 2 * math.pi / 5:
        p.tube([c, c + (0, r * math.cos(q), r * math.sin(q))], 0.005, "metal", 4, IRON, caps=False)
    for s in (-1, 1):
        p.tube([c + (0.004, s * r, 0), (0.18, -0.19 + s * 0.028, h - 0.028)], 0.003, "plastic", 4, srgb("#5a3a20", "plastic"), caps=False)
    m = Mesh()
    puff(m, (-w / 2 - 0.008, -d - 0.014, h - 0.09), (w / 2 + 0.008, 0.03, h + 0.004), 0.026, "oak", PLAIN, 0.0, 2)  # a little larger and rounder than it is: cloth has a thickness to bend round
    m.box((-0.2, -0.28, h), (0.18, -0.1, h + 0.047), "oak", skip="b")
    return m


def work(p: Mesh, onto: Mesh, h: float) -> None:
    """A child's nightgown in flannel, a yard of it, half through: gathered under the foot, heaped at the left, its end over the front edge and down."""
    fine = lambda v: 0.02 - 0.7 * (1 - v)
    wide = lambda v: np.interp(v, [0, 0.45, 0.68, 0.76, 1], [0.44, 0.36, 0.17, 0.16, 0.3])

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        gather = np.interp(v, [0, 0.5, 0.72, 1], [0.012, 0.022, 0.004, 0.02])
        return np.c_[-0.16 + (u - 0.5) * wide(v) - 0.07 * (1 - v) ** 2 - 0.05 * (v > 0.8) * (v - 0.8) * 5, fine(v) + 0.01 * np.sin(u * 17), h + 0.062 + gather * np.sin(u * 29 + 3 * np.sin(v * 4)) + 0.015 * np.sin(v * 21) * (v < 0.6)]
    near = lambda u, v: (np.abs(u - 0.5) < 0.12) & (np.abs(fine(v) + 0.19) < 0.03)
    x, rest = lying(start, 17, 30, bulk(onto), flat=lambda u, v: np.c_[(u - 0.5) * 0.5, 0.86 * v], floor=0.004, held=near, seconds=1.1, stiff=0.1, rub=0.85, thick=0.006, seed=12)
    x[..., 2] = np.where(near(*np.meshgrid(np.linspace(0, 1, 18), np.linspace(0, 1, 31))), h + 0.0475, x[..., 2])
    tree = BVHTree.FromPolygons([Vector(q) for q in np.vstack(onto.verts)], onto.faces)
    x = clear(x, lambda a, b: hit[2] if (hit := tree.ray_cast(Vector((a, b, h + 0.1)), Vector((0, 0, -1)), 0.2)[0]) else -9.0, 0.003)
    high = ground(x)
    with at(p, (-0.33, -0.235, high(-0.33, -0.235) + 0.004), 152):
        shears(p)
    first = len(p.faces)
    show(p, x, rest, "wallpaper_small", (0.3, 0.41, 0.56, 0), thick=0.004, rim=False, back=False)
    for i in range(first, len(p.faces)):
        p.uvs[i] = p.uvs[i] * 1.7


def felt(p: Mesh, tall: float, tint: Tint) -> tuple[float, float]:
    """A small stocking cut from red felt, two halves already sewn, lying on z 0: its top edge at y 0, toe to the right. Gives where the name goes on."""
    k = tall / 0.42
    legs = ((-0.072, 0.0, 0.072, 0.0), (-0.07, -0.1, 0.07, -0.1), (-0.07, -0.2, 0.068, -0.19), (-0.074, -0.28, 0.072, -0.25), (-0.078, -0.34, 0.1, -0.278), (-0.05, -0.392, 0.148, -0.296), (0.02, -0.418, 0.19, -0.325), (0.1, -0.424, 0.208, -0.36), (0.16, -0.412, 0.2, -0.392))
    v, f = [], []
    n = 4
    for x0, y0, x1, y1 in legs:
        for i in range(n + 1):
            u = i / n
            v.append(((x0 + (x1 - x0) * u) * k, (y0 + (y1 - y0) * u) * k, 0.003 + 0.011 * math.sin(u * math.pi) ** 0.5 * (1 + 0.25 * math.sin(len(v) * 1.3))))
    m = len(legs)
    f = [((j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1, j * (n + 1) + i) for j in range(m - 1) for i in range(n)]
    p.add(np.array(v), f, "wool", tint, smooth=True)
    edge = [j * (n + 1) for j in range(m)] + [(m - 1) * (n + 1) + i for i in range(1, n + 1)] + [j * (n + 1) + n for j in range(m - 2, -1, -1)]
    q = np.array(v)[edge]
    e = len(edge)
    p.add(np.vstack([q, q * (1, 1, 0) + (0, 0, 0.0004)]), [(i, e + i, e + i + 1, i + 1) for i in range(e - 1)], "wool", dim(tint, 0.8), smooth=True)
    # its cuff, white, folded down over the top
    w, d = 0.084 * k, 0.1 * k
    puff(p, (-w, -d, 0.002), (w, 0.012 * k, 0.0195), 0.0085, "wool", WHITE, skip="b")
    p.tube([(-w * 0.8, 0.0, 0.009), (-w * 1.05, 0.03, 0.006), (-w * 0.75, 0.05, 0.004), (-w * 0.5, 0.028, 0.006), (-w * 0.6, 0.0, 0.009)], 0.0022, "wool", 4, tint, caps=False)
    return -w * 0.86, -d * 0.74


def smallest(p: Mesh) -> None:
    """For somebody who was not there last year. EMI is sewn; what is still to come stands there in pencil."""
    red, lead = srgb("#8c181c", "wool"), srgb("#6f6a64", "wool")
    x, y = felt(p, 0.3, red)
    with flatly(p, 0, 0, 0.0197):
        end = write(p, "EMI", x + 0.004, y + 0.012, 0.0285, red, pen=0.16, wob=0.03, rng=np.random.default_rng(2), mat="wool")
        write(p, "LY", end + 0.003, y + 0.012, 0.0285, lead, pen=0.06, wob=0.03, rng=np.random.default_rng(3), mat="wool")
    # The needle left in the I, its thread curling off over the table
    p.tube([(end - 0.012, y + 0.03, 0.0205), (end + 0.012, y + 0.052, 0.025)], [0.0011, 0.0005], "chrome", 4, caps=False)
    cable(p, [(end - 0.012, y + 0.03, 0.0205), (end - 0.03, y - 0.014, 0.022), (end - 0.004, y - 0.05, 0.016), (end + 0.034, y - 0.045, 0.006), (end + 0.05, y - 0.075, 0.0016), (end + 0.02, y - 0.095, 0.0016)], 0.0008, red, 3, 3, mat="wool")


def gooseneck(a: Asset, reach: tuple[float, float, float], much: float) -> None:
    """A foot of cast iron, a neck one can bend, an enamelled hood: it looks down at its own work and leaves the room to itself. reach: where its bulb is, from the foot."""
    p = a.near
    green = srgb("#2f5442", "paint")
    p.lathe([(0.062, 0), (0.063, 0.012), (0.05, 0.022), (0.014, 0.03), (0.012, 0.045)], "paint", 11, tint=green)
    c = np.array(reach)
    q = np.array([(0, 0, 0.04), (0, 0, 0.2), (c[0] * 0.1, c[1] * 0.1, 0.36), (c[0] * 0.45, c[1] * 0.45, c[2] + 0.17), (c[0] * 0.82, c[1] * 0.82, c[2] + 0.15), tuple(c + (0, 0, 0.07))])
    cable(p, q, 0.0062, (0.5, 0.49, 0.46, 0), 5, 3, mat="chrome")
    with at(p, c, math.degrees(math.atan2(c[1], c[0])), roll=-14):
        prof = [(0.082, -0.034), (0.078, -0.01), (0.058, 0.022), (0.03, 0.042), (0.021, 0.05), (0.02, 0.078), (0.0004, 0.082)]
        p.lathe(prof, "paint", 14, tint=green)
        n = 15  # white enamel inside, bright from the bulb
        t = np.linspace(0, 2 * math.pi, n)
        rows = [(r - 0.0025, z - 0.001, e) for r, z, e in ((0.082, -0.034, 0.7), (0.078, -0.01, 1.4), (0.058, 0.022, 2.4), (0.024, 0.044, 3.0))]
        p.add(np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)] for r, z, _ in rows]), [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(3) for i in range(n - 1)], "lit",
              np.vstack([np.tile((1.0, 0.5, 0.2, e / 8), (n, 1)) for _, _, e in rows]), smooth=True)
        light_bulb(p, (0, 0, 0.0), 6.0, 0.026, sides=7)
        a.lamp("table", (0, 0, -0.03), much, room=ROOM, size=0.026)


def on_table(a: Asset, h: float) -> None:
    p = a.near
    with at(p, (0, -0.19, h)):
        head(p)
    with at(p, (0.318, -0.17, h), -8):
        smallest(p)
    with at(p, (0.34, -0.075, h)):
        gooseneck(a, (-0.235, -0.13, 0.31), 0.17)
    with at(p, (0.235, -0.365, h), 0):  # a tomato of red velvet, pins with coloured heads
        p.lathe([(0.018, 0), (0.031, 0.01), (0.033, 0.022), (0.022, 0.036), (0.0004, 0.034)], "cloth_plain", 10, tint=srgb("#a02c24", "cloth_plain"))
        for k in range(5):
            q, r = k * 2.4, 0.006 + 0.004 * k
            c = np.array([r * math.cos(q), r * math.sin(q), 0.0335 - 0.0045 * (k / 6) ** 2])
            tip = c + (0.5 * r * math.cos(q), 0.5 * r * math.sin(q), 0.013)
            p.tube([c, tip], 0.0006, "chrome", 3, caps=False)
            ball(p, tip, 0.002, "plastic", srgb(("#d8d0b8", "#2a4a8a", "#c89a20", "#a01c20")[k % 4], "plastic"), 4, 2)


def shears(p: Mesh) -> None:
    """Black handles, long blades, a little open."""
    for s in (-1, 1):
        with at(p, (0, 0, 0.003 + 0.0025 * s), s * 7):
            p.poly([(-0.008, -0.005, 0.0015), (0.008, -0.005, 0.0015), (0.007, 0.06, 0.0015), (0.001 * s, 0.125, 0.0015), (-0.007, 0.06, 0.0015)], "chrome", (0.5, 0.5, 0.5, 0))
            c = np.array([-s * 0.02, -0.072, 0.003])
            p.tube([c + ((0.016 + 0.003 * (s > 0)) * math.cos(q), 0.03 * math.sin(q), 0) for q in np.linspace(0, 2 * math.pi, 9)], 0.0045, "glaze", 4, JAPAN, caps=False)
            p.tube([(0, -0.002, 0.002), (-s * 0.008, -0.043, 0.003)], [0.0065, 0.005], "glaze", 5, JAPAN, caps=False)
    p.lathe([(0.0055, 0.006), (0.0004, 0.0085)], "chrome", 7)


# --- Round about it
def jacket(p: Mesh, soft: np.ndarray) -> np.ndarray:
    """For somebody's going away: bottle green, the seams tacked with white thread, the left front still bare canvas, buttonholes in chalk; the first sleeve is pinned in, the second armhole waits. A closed skin round the form
    (soft: its rings, z, half wide, half deep, forward) that stands off it here and there. Gives its grid."""
    green, canvas, white = srgb("#2f5a41", "cloth_plain"), srgb("#b5a888", "cloth_plain"), (0.92, 0.9, 0.84, 0)
    nu, nv = 36, 15
    a0, a1 = -math.pi / 2 + 0.05, 1.5 * math.pi - 0.03  # from one front edge round the back to the other

    def skin(t: np.ndarray, z: np.ndarray, off: float | np.ndarray = 0.0) -> np.ndarray:
        t, z = np.asarray(t, float), np.asarray(z, float)
        a, b, f = (np.interp(np.maximum(z, 0.86), soft[:, 0], soft[:, k]) for k in (1, 2, 3))
        ease = np.interp(z, [0.7, 0.86, 1.06, 1.2, 1.36, 1.42], [0.034, 0.022, 0.016, 0.017, 0.011, 0.007])
        hang = 0.012 * np.clip((1.0 - z) / 0.3, 0, 1) * np.sin(t * 7 + 0.8) + 0.003 * np.sin(t * 5 + z * 23)
        r = ease + hang + off
        bust = np.exp(-(((z - 1.2) / 0.075) ** 2)) * np.clip(-np.sin(t), 0, 1) ** 2 * np.abs(np.sin(2 * t)) * 0.022
        return np.stack([(a + r) * np.cos(t), f + (b + r) * np.sin(t) * (1 + 0.05 * np.cos(2 * t)) - bust, z], -1)
    t = np.linspace(a0, a1, nu + 1)
    fore = np.clip(-np.sin(t), 0, 1)
    top = 1.418 - 0.165 * np.clip((fore - 0.72) / 0.28, 0, 1) ** 0.8  # the neck, cut to a V in front
    low = 0.725 + 0.008 * np.sin(t * 2)
    w = np.linspace(0, 1, nv + 1)[:, None] ** 0.92
    z = low + (top - low) * w
    x = skin(np.broadcast_to(t, z.shape), z)
    rest = np.stack([np.broadcast_to(t * 0.16, z.shape), z], -1)
    first = len(p.faces)
    for k, (i, _) in enumerate(layer(p, x, rest, "cloth_plain", green, edge=0.011, keep=np.broadcast_to(np.arange(nu) > nu - 5, (nv, nu))), first):
        if i > nu - 5:  # the last strip has not got its cloth yet
            p.tints[k] = np.tile(np.asarray(canvas, float), (len(p.tints[k]), 1))
    dash = lambda q0, q1: p.tube([q0, q1], 0.0011, "cloth_plain", 3, white, caps=False)
    for at_, z0, z1 in ((a0 + 0.10, 0.76, 1.26), (a1 - 0.62, 0.76, 1.33), (0.0, 0.76, 1.10), (math.pi, 0.76, 1.10), (math.pi / 2, 0.76, 1.38)):  # tacking, long stitches
        for q in np.arange(z0, z1, 0.034):
            c = skin([at_, at_ + 0.006], [q, q + 0.019], 0.0032)
            dash(c[0], c[1])
    for q in np.linspace(a0 + 0.12, a1 - 0.1, 44):
        c = skin([q, q + 0.075], [0.756, 0.757], 0.0032)
        dash(c[0], c[1])
    for q in (0.86, 0.98, 1.10):  # where the buttonholes come; a line for the pocket
        for t0, t1, z0, z1 in ((a0 + 0.07, a0 + 0.24, q, q), (a0 + 0.07, a0 + 0.07, q - 0.008, q + 0.008), (a0 + 0.24, a0 + 0.24, q - 0.008, q + 0.008)):
            c = skin([t0, t1], [z0, z1], 0.0034)
            p.tube([c[0], c[1]], 0.0013, "paper", 3, (0.95, 0.94, 0.9, 0), caps=False)
    p.tube(list(skin(np.linspace(a0 + 0.45, a0 + 1.05, 6), np.linspace(0.875, 0.89, 6), 0.0034)), 0.0014, "paper", 3, (0.95, 0.94, 0.9, 0), caps=False)
    # The sleeve that is in: set to the shoulder by five pins, its head a little full
    limp(p, [(0.122, 0.002, 1.352), (0.168, 0.0, 1.318), (0.196, -0.006, 1.22), (0.204, -0.018, 1.08), (0.2, -0.045, 0.94), (0.188, -0.075, 0.815)], [0.04, 0.062, 0.063, 0.057, 0.052, 0.047], "cloth_plain", green, 3, 16, 4, 0.8, lining=dim(canvas, 0.7))
    for q in np.linspace(-0.9, 0.95, 5):
        c = np.array([0.152 - 0.018 * abs(q), 0.052 * math.sin(q * 1.5), 1.372 - 0.05 * abs(q) ** 1.5])
        p.tube([c, c + (0.02, 0.0, -0.012)], 0.0007, "chrome", 3, caps=False)
        ball(p, c, 0.0032, "plastic", srgb(("#c89a20", "#a01c20", "#d8d0b8")[round(q * 10) % 3], "plastic"), 7, 4)
    # The other armhole: one looks through it at the buckram; its edge is stitched so that it does not stretch
    q = np.linspace(0, 2 * math.pi, 21)
    ring = lambda k, off: skin(math.pi + 0.36 * k * np.cos(q), 1.275 + 0.085 * k * np.sin(q), off)
    p.poly(ring(1.0, 0.004)[:-1][::-1], "cloth_plain", srgb("#a08f6c", "cloth_plain"))
    p.tube(ring(1.0, 0.005), 0.0042, "cloth_plain", 5, dim(green, 0.8), caps=False)
    return x


def form(p: Mesh) -> None:
    """Her own shape of 1960 in buckram, which the dresses stopped fitting. On it a jacket half sewn; the measure round its neck."""
    linen, n = srgb("#b7a47e", "cloth_plain"), 28
    #        z     half wide, half deep, forward
    rings = np.array(((0.80, 0.168, 0.118, 0.0), (0.86, 0.178, 0.125, 0.0), (0.93, 0.172, 0.12, 0.0), (1.04, 0.128, 0.092, -0.005), (1.1, 0.13, 0.095, -0.01), (1.2, 0.152, 0.122, -0.022), (1.27, 0.158, 0.112, -0.012), (1.35, 0.15, 0.082, 0.004), (1.395, 0.11, 0.066, 0.008), (1.42, 0.058, 0.055, 0.0), (1.47, 0.05, 0.05, -0.004)))
    k = np.linspace(0, len(rings) - 1, 18)  # one line through all of them, without corners
    e = np.arange(len(rings))
    soft = np.stack([np.interp(k, e, rings[:, c]) for c in range(4)], -1)
    soft[1:-1] = (soft[:-2] + 2 * soft[1:-1] + soft[2:]) / 4
    t = np.arange(n + 1) / n * 2 * math.pi
    bust = lambda z: np.exp(-(((z - 1.2) / 0.055) ** 2)) * np.clip(-np.sin(t), 0, 1) ** 2 * np.abs(np.sin(2 * t)) * 0.02
    v = np.vstack([np.c_[a * np.cos(t), f + b * np.sin(t) * (1 + 0.05 * np.cos(2 * t)) - bust(z), np.full(n + 1, z)] for z, a, b, f in soft])
    m, tall = n + 1, len(soft)
    p.add(v, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(tall - 1) for i in range(n)], "cloth_plain", linen, np.c_[np.tile(t * 0.16, tall), v[:, 2]], smooth=True)
    p.poly(v[: n][::-1], "cloth_plain", dim(linen, 0.35))
    for i in (4, 10, 18, 21, 24):  # its seams, taped; one down the front, one to each side of it, and behind
        line = v.reshape(tall, m, 3)[:, i]
        out = np.c_[np.cos(t[i]) * 1.0, np.sin(t[i]), 0]
        side = np.array([-math.sin(t[i]), math.cos(t[i]), 0]) * 0.0035
        p.add(np.vstack([line + out * 0.0012 - side, line + out * 0.0012 + side]), [(j, tall + j, tall + j + 1, j + 1) for j in range(tall - 1)], "cloth_plain", dim(linen, 0.72), smooth=True)
    p.lathe([(0.049, 1.462), (0.0545, 1.466), (0.055, 1.476), (0.047, 1.482), (0.016, 1.484), (0.0135, 1.492), (0.021, 1.504), (0.0225, 1.514), (0.019, 1.526), (0.009, 1.533), (0.0004, 1.534)], "walnut", 22, (0, -0.004, 0), WOOD)
    p.tube([(0, 0, 0.8), (0, 0, 0.3)], 0.012, "chrome", 10, dim(BRASS, 0.8), caps=False)
    p.lathe([(0.02, 0.24), (0.03, 0.28), (0.031, 0.31), (0.018, 0.35), (0.018, 0.365), (0.028, 0.39), (0.028, 0.41), (0.014, 0.44)], "walnut", 14, tint=WOOD)
    for c in range(3):
        q = 0.35 + c * 2.094
        p.tube([(0.01 * math.cos(q), 0.01 * math.sin(q), 0.28), (0.05 * math.cos(q), 0.05 * math.sin(q), 0.255), (0.095 * math.cos(q), 0.095 * math.sin(q), 0.175), (0.14 * math.cos(q), 0.14 * math.sin(q), 0.07), (0.17 * math.cos(q), 0.17 * math.sin(q), 0.022), (0.19 * math.cos(q), 0.19 * math.sin(q), 0.012)], [0.016, 0.0155, 0.013, 0.0105, 0.0115, 0.0125], "walnut", 8, WOOD)
    x = jacket(p, soft)
    # A yellow measure round the neck, both its ends in front; it lies on what is there
    onto = BVHTree.FromPolygons([Vector(q) for q in np.vstack([v, x.reshape(-1, 3)])], [*((j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(tall - 1) for i in range(n)),
                                 *((len(v) + j * x.shape[1] + i, len(v) + j * x.shape[1] + i + 1, len(v) + (j + 1) * x.shape[1] + i + 1, len(v) + (j + 1) * x.shape[1] + i) for j in range(x.shape[0] - 1) for i in range(x.shape[1] - 1))])
    a = np.linspace(-0.62, math.pi + 0.95, 17)
    line = np.vstack([[(-0.066 + 0.03 * (z - 1.02), -0.3, z) for z in (1.02, 1.08, 1.14, 1.2, 1.26, 1.32)], [(-0.034, -0.2, 1.385)], np.c_[0.062 * np.cos(a), 0.06 * np.sin(a), 1.448 + 0.012 * np.sin(a)], [(-0.075, -0.2, 1.385)], [(-0.112 - 0.004 * c, -0.3, z) for c, z in enumerate((1.33, 1.295, 1.262))]])
    k = np.linspace(0, len(line) - 1, 2 * len(line) - 1)
    line = np.stack([np.interp(k, np.arange(len(line)), line[:, c]) for c in range(3)], -1)
    out = []
    for q in line:
        core = np.array([0, 0, q[2]])
        way_ = (q - core) / np.linalg.norm(q - core)
        hit, normal, _, _ = onto.ray_cast(Vector(core + way_ * 0.5), Vector(-way_), 0.6)
        out.append((np.array(hit) if hit else q, np.array(normal) if hit and np.array(normal) @ way_ > 0 else way_))
    c, nrm = np.array([q for q, _ in out]), np.array([q for _, q in out])
    for _ in range(3):
        nrm[1:-1] = nrm[:-2] + nrm[1:-1] + nrm[2:]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    c = c + nrm * 0.0095
    c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4 + nrm[1:-1] * 0.001
    w = np.cross(np.gradient(c, axis=0), nrm)
    w = w / np.linalg.norm(w, axis=1, keepdims=True) * 0.0075
    k = len(c)
    yellow = srgb("#c9a83c", "plastic")
    f = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
    p.add(np.vstack([c - w, c + w]), [g[::-1] for g in f], "plastic", yellow, smooth=True)
    p.add(np.vstack([c - w, c + w]) - np.tile(nrm * 0.0012, (2, 1)), f, "plastic", dim(yellow, 0.8), smooth=True)


def quilt(p: Mesh) -> None:
    """On a rail along the wall: ten squares wide, one from everybody. Low at its right end seven are missing; three of those are pinned."""
    nx, nz, s = 9, 11, 0.12
    w, top = nx * s, 1.72
    p.tube([(-w / 2 - 0.05, -0.06, top), (w / 2 + 0.03, -0.06, top)], 0.012, "oak", 8, OAK)
    for x in (-w / 2 - 0.03, w / 2 + 0.012):
        p.box((x - 0.01, -0.075, top - 0.035), (x + 0.01, 0, top - 0.008), "oak", OAK, skip="k")
    sew = 2
    nu, nv = nx * sew, nz * sew + 2
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.r_[np.linspace(-nz * s, 0, nz * sew + 1), 0.03, 0.12])
    z = top + 0.004 + np.where(v < 0, v, np.where(v < 0.05, 0.013, 0.016 - v))
    y = np.where(v < 0, -0.075, np.where(v < 0.05, -0.06, -0.044)) + np.where(v < 0, -0.011 * np.sin(u * 11 + 1) * np.clip(-v, 0, 1) - 0.006 * np.sin(u * 23 + v * 3) * np.clip(-v * 2, 0, 1), 0)
    x = np.stack([(u - 0.5) * w + 0.006 * np.sin(v * 5), y, z + 0.004 * np.sin(u * 9) * (v < -0.2)], -1)
    gone = {(8, 0), (7, 0), (6, 0), (8, 1), (7, 1), (8, 2), (5, 0)}
    rng = np.random.default_rng(8)
    pick: dict[tuple[int, int], int] = {}
    for b in range(nz + 1):
        for a in range(nx):
            free = [k for k in range(len(CLOTHES)) if k not in (pick.get((a - 1, b)), pick.get((a, b - 1)), pick.get((a - 1, b - 1)), pick.get((a + 1, b - 1)))]
            pick[a, b] = int(rng.choice(free))
    first = len(p.faces)
    rest = np.stack([(u - 0.5) * w, v], -1)
    # It has its own weight: cut a little wider than it hangs, it falls into slow folds, more of them toward its hem
    x[..., 1] -= 0.014 * np.sin(u * 15 + 1.2 * np.sin(v * 2.5)) * np.clip(-v * 1.6, 0, 1)
    x = fall(x, rest * (1.045, 1), v > -0.02, wall=-0.012, seconds=1.3, stiff=0.5, thick=0.004, rounds=10, seed=4)
    squares = np.array([[-1 if (i // sew, min(j // sew, nz)) in gone else pick[i // sew, min(j // sew, nz)] for i in range(nu)] for j in range(nv)])
    for k, (i, j) in enumerate(show(p, x, rest, "cloth_plain", WHITE, thick=0.012, sewn=sew, puffed=0.0045, back=False, rim=False, keep=squares), first):
        if squares[j, i] >= 0:
            a, b = i // sew, min(j // sew, nz)
            redo(p, k, CLOTHES[squares[j, i]], float(1 + 0.12 * math.sin(a * 5 + b * 3)))
    for a, b, lean, k in ((5, 0, 3, 5), (6, 0, -4, 9), (7, 1, 6, 0)):  # pinned
        cx, cz = (a + 0.5) * s - w / 2, top - nz * s + (b + 0.5) * s
        with at(p, (cx, min(-0.1, float(x[(b * sew) : (b * sew) + 3, a * sew : a * sew + 3, 1].min()) - 0.011), cz), roll=lean):
            f0 = len(p.faces)
            p.grid(lambda q, r: np.c_[(q - 0.5) * s * 1.1, -0.004 * np.sin(q * 5 + r * 3), (r - 0.5) * s * 1.1], 2, 2, "cloth_plain", WHITE)
            for i in range(f0, len(p.faces)):
                redo(p, i, CLOTHES[k])
            for q, r in ((-0.03, 0.04), (0.035, 0.036)):
                p.tube([(q, -0.006, r), (q + 0.02, -0.008, r - 0.012)], 0.0007, "chrome", 3, caps=False)
                ball(p, (q, -0.007, r), 0.0024, "plastic", srgb("#d8d0b8", "plastic"), 4, 2)


def right_wall(p: Mesh) -> None:
    """Pegs for thread, a board for jars, a board for cloth. Wall at y 0, the window at the right."""
    # Forty reels, in the order of a rainbow somebody disturbed
    dyes = ("#8a1c22", "#b04038", "#c8783a", "#d0a23c", "#d8c890", "#7c8c4a", "#3f6a48", "#2c4f58", "#3f6494", "#27345e", "#5c3f6c", "#9a5a7c", "#e0d8c4", "#8a8a86", "#1c1c20", "#6a4a30")
    with at(p, (0.0, 0, 1.36)):
        p.bevel_box((-0.33, -0.014, -0.03), (0.33, 0, 0.225), 0.005, "oak", dim(OAK, 1.15))
        for r in range(4):
            for c in range(8):
                if (r, c) in ((1, 4), (3, 6), (0, 6), (2, 1)):
                    with at(p, (-0.287 + 0.082 * c, -0.014, 0.004 + 0.056 * r), pitch=20):  # an empty peg
                        p.tube([(0, 0, 0), (0, 0, 0.045)], 0.0028, "oak", 4, dim(OAK, 1.3))
                    continue
                with at(p, (-0.287 + 0.082 * c, -0.016, 0.004 + 0.056 * r), pitch=20):
                    reel(p, dyes[(c + r * 9 + (5 if (c * r) % 7 == 3 else 0)) % 16])
    for z, w, d in ((1.12, 0.72, 0.13), (1.8, 0.8, 0.2)):
        p.bevel_box((-w / 2, -d, z - 0.02), (w / 2, 0, z), 0.005, "trim", (0.47, 0.452, 0.4, 0.05))
        for x in (-w / 2 + 0.08, w / 2 - 0.08):
            p.poly([(x, 0, z - 0.02), (x, 0, z - 0.13), (x, -d + 0.03, z - 0.02)], "trim", (0.47, 0.452, 0.4, 0.05))
            p.poly([(x + 0.016, 0, z - 0.02), (x + 0.016, -d + 0.03, z - 0.02), (x + 0.016, 0, z - 0.13)], "trim", (0.47, 0.452, 0.4, 0.05))
            p.poly([(x, 0, z - 0.13), (x + 0.016, 0, z - 0.13), (x + 0.016, -d + 0.03, z - 0.02), (x, -d + 0.03, z - 0.02)], "trim", (0.44, 0.42, 0.37, 0.05))
    rng = np.random.default_rng(4)
    for x, r, h, kind in ((0.27, 0.047, 0.115, 0), (0.165, 0.04, 0.095, 1), (0.075, 0.044, 0.13, 2)):
        with at(p, (x, -0.065, 1.12)):
            jar(p, r, h, kind, rng)
    with at(p, (-0.16, -0.065, 1.12), 3):  # patterns in their envelopes, standing in a shoe box
        p.box((-0.13, -0.05, 0), (0.13, 0.05, 0.085), "paper", ink("#8f9c98"), skip="bt")
        for k in range(8):
            y = 0.042 - 0.0115 * k
            with at(p, (0.004 * math.sin(k * 5), y, 0.006), pitch=4):
                z = 0.155 + 0.012 * math.sin(k * 2.7)
                quad(p, -0.075 + 0.02 * (k % 2), 0, 0.075 + 0.02 * (k % 2), z, "paper", ink(("#d8cfb4", "#cdd2c4", "#dcc8b0")[k % 3]))
                if k == 7:
                    figure(p, -0.02, z - 0.07)
    with at(p, (0, -0.1, 1.8)):  # lengths she has not cut into yet
        for x, many, seed in ((-0.24, 3, 1), (0.02, 3, 2), (0.26, 3, 3)):
            z = 0.0
            for k in range(many):
                t = 0.026 + 0.014 * abs(math.sin(k * 2.3 + seed))
                with at(p, (x + 0.006 * math.sin(k * 3 + seed), 0.0, z), 2.5 * math.sin(k * 4 + seed)):
                    f0 = len(p.faces)
                    bolt(p, 0.112, 0.088, t)
                    for i in range(f0, len(p.faces)):
                        redo(p, i, CLOTHES[(k * 4 + seed * 7) % len(CLOTHES)])
                z += t


def reel(p: Mesh, dye: str) -> None:
    """spool, for thirty at once: thread, and the end one looks at."""
    wood: Tint = (0.5, 0.52, 0.56, 0)
    p.lathe([(0.0145, 0.004), (0.0112, 0.0325)], "cloth_plain", 8, tint=srgb(dye, "cloth_plain"))
    p.lathe([(0.0112, 0.0325), (0.0145, 0.036), (0.0145, 0.04), (0.0042, 0.0402)], "oak", 8, tint=wood)
    disc(p, (0, 0, 0.0385), 0.0043, "rubber", PLAIN, 6)


def bolt(p: Mesh, w: float, d: float, t: float) -> None:
    """Cloth folded over and over: a round back to the front, the layers at its ends."""
    prof = [(0.06, 0.001), (-d + t * 0.3, 0.001), (-d + 0.002, t * 0.28), (-d + 0.002, t * 0.74), (-d + t * 0.3, t - 0.001), (0.06, t - 0.003)]
    n = len(prof)
    v = np.array([(x, y, z) for x in (-w, w) for y, z in prof])
    p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], "cloth_plain", WHITE, smooth=True)
    p.poly(v[:n], "cloth_plain", WHITE)
    p.poly(v[n:][::-1], "cloth_plain", WHITE)


def jar(p: Mesh, r: float, h: float, kind: int, rng: np.random.Generator) -> None:
    """Buttons behind glass: white ones, brown ones, all the others."""
    hues = (("#e0d8c4", "#cfc6b0", "#ece6d8"), ("#6a4028", "#3a2418", "#8a6240"), ("#a02428", "#2f5a94", "#c89a2c", "#3a7048", "#d8d0bc", "#5a3a68"))[kind]
    base = srgb(hues[0], "ice")
    p.lathe([(r * 0.92, 0), (r, 0.008), (r, h * 0.8), (r * 0.8, h * 0.93)], "ice", 14, tint=dim(base, 0.55))
    p.lathe([(r * 0.84, h * 0.9), (r * 0.86, h * 0.93), (r * 0.86, h), (0.0004, h + 0.002)], "chrome", 14, tint=(0.4, 0.39, 0.36, 0) if kind else BRASS)
    for k in range(15):
        t, z, s = -math.pi / 2 + rng.uniform(-1.5, 1.5), rng.uniform(0.012, h * 0.74), rng.uniform(0.0055, 0.0095)
        way, side = np.array([math.cos(t), math.sin(t), 0]), np.array([-math.sin(t), math.cos(t), 0])
        c = way * (r * 0.985 + 0.0012 + 0.00006 * k) + (0, 0, z)
        p.poly([c + side * s * math.cos(q) + np.array([0, 0, s * math.sin(q)]) for q in np.arange(5) * 2 * math.pi / 5 + k], "plastic", dim(srgb(hues[k % len(hues)], "plastic"), float(rng.uniform(0.8, 1.15))))


def figure(p: Mesh, x: float, z: float) -> None:
    """The lady on a pattern envelope: a hat, a waist, a skirt."""
    for pts, hue in (([(-0.026, -0.05), (0.026, -0.05), (0.008, 0.004), (-0.008, 0.004)], "#8a4a58"), ([(-0.011, 0.004), (0.011, 0.004), (0.014, 0.03), (-0.014, 0.03)], "#8a4a58"), ([(-0.006, 0.033), (0.006, 0.033), (0.007, 0.047), (-0.007, 0.047)], "#c49676"), ([(-0.014, 0.046), (0.014, 0.046), (0.006, 0.055), (-0.006, 0.055)], "#3a3a48")):
        p.poly([(x + a, -0.0008, z + b) for a, b in pts], "paper", ink(hue))


def seat(a: Asset) -> None:
    """A low bentwood stool with a cushion tied on, half under the table."""
    p = a.near
    a.solid_circle((0, 0), 0.15, 0.47)
    p.lathe([(0.15, 0.415), (0.158, 0.425), (0.156, 0.438), (0.0004, 0.44)], "oak", 14, tint=OAK)
    for k in range(4):
        q = 0.785 + k * math.pi / 2
        p.tube([(0.11 * math.cos(q), 0.11 * math.sin(q), 0.42), (0.13 * math.cos(q), 0.13 * math.sin(q), 0.2), (0.165 * math.cos(q), 0.165 * math.sin(q), 0)], [0.014, 0.013, 0.01], "oak", 6, OAK, caps=False)
    t = np.linspace(0, 2 * math.pi, 10)
    p.tube(np.c_[0.125 * np.cos(t), 0.125 * np.sin(t), np.full(10, 0.2)], 0.006, "oak", 4, OAK, caps=False)
    f0 = len(p.faces)
    p.lathe([(0.12, 0.439), (0.15, 0.45), (0.152, 0.463), (0.12, 0.476), (0.05, 0.47), (0.0004, 0.466)], "wallpaper_small", 20, tint=(0.36, 0.42, 0.5, 0))
    for i in range(f0, len(p.faces)):
        p.uvs[i] = p.uvs[i] * 1.8


def window(p: Mesh) -> None:
    """A shade drawn a third of the way, a crocheted ring to pull it by; a gathered strip of gingham over it."""
    with on(p, "S", -1.5, Y0):
        blind = (0.5, 0.455, 0.36, 0)
        p.grid(lambda u, v: np.c_[-0.455 + 0.91 * u, 0.028 + 0.004 * np.sin(v * 3), 1.62 + 0.46 * v], 2, 3, "curtain", blind)
        p.tube([(-0.455, 0.022, 1.62), (0.455, 0.022, 1.62)], 0.006, "curtain", 5, dim(blind, 0.85), caps=False)
        p.tube([(0, 0.016, 1.615), (0.003, 0.014, 1.575)], 0.0012, "cloth_plain", 3, WHITE, caps=False)
        p.tube([(0.003 + 0.013 * math.sin(q), 0.014, 1.562 + 0.013 * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 11)], 0.0028, "cloth_plain", 4, WHITE, caps=False)
        # The gingham sits in front of its rod, a pocket sewn along it, a ruffle standing over that
        gingham = (0.5, 0.36, 0.33, 0)
        pole(p, -0.585, 0.585, 2.15, -0.062, 0.006)
        panel(p, -0.55, 0.55, 1.86, 2.178, gingham, y=-0.092, full=1.9, folds=15, deep=0.019, seed=6, cells=(44, 3), cell=0.03, band=(0.44, 0.2, 0.18, 0))


def sewing(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with on(p, "S", -1.53, Y0 + 0.03):
        top = treadle(a)
        work(p, top, 0.76)
        on_table(a, 0.76)

    with on(p, "S", -1.6, 0.86):
        seat(a)
    window(p)
    with at(p, (-1.965, 1.06, 0), 62):
        form(p)
        a.solid_circle((0, 0), 0.17)
    with on(p, "W", -2.20, 1.76):
        quilt(p)
    with on(p, "E", -0.95, 0.86):
        right_wall(p)
    with on(p, "W", -2.20, 0.72, 1.62, roll=-0.6):
        framed(p, "prints", "sampler", 0.27, 0.37, "walnut", WOOD, 0.022)
    # What fell: snippets, a curl of thread, a pin that will be found by a bare foot
    for x, y, r, k in ((-1.36, 0.95, 0.022, 0), (-1.22, 0.72, 0.016, 5), (-1.45, 1.2, 0.014, 4)):
        spill(p, blob(x, y, r, k + 2, 5), 0.0022, "cloth_plain", CLOTHES[k][1])
    cable(p, [(-1.3, 1.02, 0.002), (-1.25, 1.06, 0.002), (-1.3, 1.1, 0.002), (-1.34, 1.05, 0.002), (-1.27, 1.0, 0.002)], 0.0009, srgb("#a02024", "cloth_plain"), 3, 4, mat="cloth_plain")
    woven(p, first)



