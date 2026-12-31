"""The young couple's kitchen, which is the old couple's from end to end, and the dining room: a door on four boxes, supper out of paper pails at one end of it, and at the other a hundred and twelve thank-you cards."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from bliving import cutlery
from cofit import SHELF
from coplan import BACK, CEIL, HOLES, X1, Y1
from coradio import answering, bare_wall, deeds, hood, poured, radio
from cothings import (
    BLUEPEN,
    CARD,
    HARD,
    IRON,
    NICKEL,
    PAGE,
    Pen,
    crumpled,
    hers,
    his,
    layered,
    lead,
    lying_flat,
    moving_box,
    mug,
    upright,
    wedding_paper,
    woven,
)
from cowalls import BIRCH
from drape import fall, sheet
from forms import bend, loops, oblong, raise_, soft
from gkitchen import broom, over_rail
from kit import PLAIN, Asset, Mesh, Tint, srgb
from prints import hang
from shell import hue
from small import blob, cable, carton
from things import at, ball, dim, disc, level, quad, rounded
from walls import on

STEAM: list[list[float]] = []
OLDWHITE = srgb("#d6d0bd", "enamel")
WARE = srgb("#d8d5cb", "glaze")
"""Four plates, four bowls: an aunt's."""
YOLK = hue("#d2a648", "glaze")
SOAP = hue("#d9b03a", "plastic")


# --- Kitchen
def fridge(a: Asset) -> None:
    """Bought from a student who was moving out: one door, four feet tall, its chrome a little pitted, in the place of one that was taller than a man. It stands on a folded piece of card."""
    p = a.near
    a.sound("fridge", (4.68, 4.62, 0.25))
    w, d, h = 0.28, 0.56, 1.22
    with on(p, "S", 4.70, BACK), at(p, (0.0, -0.09, 0), 2.5):
        soft(p, (-w, -d + 0.055, 0.045), (w, 0, h), 0.028, "enamel", OLDWHITE, "k")
        ring = lambda g, y, r: np.array([(x, y, z) for x, z in oblong(-w + g, 0.115 + g, w - g, h - g - 0.004, r, 6)])
        f = -d + 0.053
        p.poly([(-w + 0.012, f + 0.001, 0.12), (w - 0.012, f + 0.001, 0.12), (w - 0.012, f + 0.001, h - 0.02), (-w + 0.012, f + 0.001, h - 0.02)], "rubber", (0.9, 0.88, 0.82, 0))
        rows = [ring(0.006, f - 0.002, 0.03), ring(0.0, f - 0.010, 0.034), ring(0.0, f - 0.036, 0.034), ring(0.006, f - 0.047, 0.030), ring(0.020, f - 0.053, 0.022), ring(0.10, f - 0.057, 0.02)]
        loops(p, rows, "enamel", OLDWHITE, cap=True)
        for s in (-1, 1):
            p.lathe([(0.02, 0), (0.018, 0.02), (0.014, 0.05)], "rubber", 14, (s * (w - 0.05), -d + 0.12, 0.003))
            p.lathe([(0.02, 0), (0.018, 0.02), (0.014, 0.05)], "rubber", 14, (s * (w - 0.05), -0.06, 0.0))
        p.bevel_box((w - 0.09, -d + 0.09, 0.0), (w - 0.01, -d + 0.15, 0.004), 0.001, "paper", CARD)
        for i in range(7):  # its grille
            p.box((-w + 0.05, -d + 0.066, 0.055 + 0.0075 * i), (w - 0.05, -d + 0.072, 0.0585 + 0.0075 * i), "metal", srgb("#77726a", "metal"), skip="k")
        y = f - 0.057
        soft(p, (-w + 0.018, y - 0.012, 0.86), (-w + 0.062, y + 0.004, 1.04), 0.005, "chrome", NICKEL, "k")  # the latch one pulls
        p.tube(bend([(-w + 0.040, y - 0.010, 1.022), (-w + 0.040, y - 0.036, 1.015), (-w + 0.040, y - 0.044, 0.95), (-w + 0.040, y - 0.036, 0.88), (-w + 0.040, y - 0.010, 0.873)], 4), 0.0075, "chrome", 12, NICKEL)
        with at(p, (0.045, y - 0.0012, 0.985), roll=-2.5):
            scan(p)
        with at(p, (0.055, y - 0.0042, 1.043), pitch=90):  # the one magnet: a slice of lemon
            p.lathe([(0.0165, 0.0), (0.0165, 0.0045), (0.0155, 0.0055)], "plastic", 28, tint=SOAP)
            p.lathe([(0.0155, 0.0055), (0.0005, 0.0055)], "plastic", 28, tint=srgb("#e6dfb8", "plastic"))
            for k in range(8):
                g = k * math.pi / 4
                o = [(0.0135 * math.cos(g + e), 0.0135 * math.sin(g + e), 0.0059) for e in (0.08, 0.27, 0.5, 0.70)]
                p.poly([(0.0025 * math.cos(g + 0.39), 0.0025 * math.sin(g + 0.39), 0.0059), *o], "plastic", SOAP)
        with at(p, (0.03, -d * 0.5, h)):  # and on top of it the one bright thing there is to eat
            fruit(p)
        a.solid_box(-w, -d, w, 0)
        lead(p, "S", 4.36, BACK, [(4.37, BACK + 0.04, 0.28), (4.43, BACK + 0.05, 0.20), (4.52, BACK + 0.06, 0.24)], z=0.45, hue="#a29d90")


def scan(p: Mesh) -> None:
    """From the hospital: a slip of shiny paper, black, a grey fan, and in it something the size of a plum. Middle at the origin, on whatever is at y 0."""
    w, h = 0.108, 0.086
    quad(p, -w / 2 - 0.004, -h / 2 - 0.004, w / 2 + 0.004, h / 2 + 0.004, "glaze", srgb("#d8d6d0", "glaze"), 0.0)
    n, m = 30, 24
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, n + 1), np.linspace(-0.5, 0.5, m + 1))
    x, z = u * w, v * h
    rng = np.random.default_rng(12)
    top = 0.050
    r, t = np.hypot(x, top - z), np.arctan2(x, top - z)
    fan = 1 / (1 + np.exp((np.abs(t) - 0.66) / 0.02)) / (1 + np.exp((r - 0.088) / 0.0011)) / (1 + np.exp((0.016 - r) / 0.0008))
    grain = 0.5 + 0.5 * rng.uniform(-1, 1, x.shape) * 0.55 + 0.2 * np.sin(r * 900) * np.sin(t * 13)
    tissue = 0.24 * grain
    sac = np.hypot((x + 0.002) / 0.030, (z + 0.006) / 0.0185)
    k = np.clip((1.05 - sac) / 0.12, 0, 1)
    tissue = tissue * (1 - k) + 0.02 * k + 0.30 * np.exp(-(((sac - 1.08) / 0.09) ** 2))
    body = np.maximum.reduce([np.exp(-((np.hypot((x - 0.0095) / 0.0078, (z + 0.0025) / 0.0072)) ** 4)), np.exp(-((np.hypot((x + 0.0065 - 0.2 * (z + 0.009)) / 0.0125, (z + 0.0105) / 0.0062)) ** 4)), 0.8 * np.exp(-((np.hypot((x - 0.001) / 0.0026, (z + 0.0025) / 0.0052)) ** 4))])
    tissue = np.maximum(tissue, body * (0.55 + 0.35 * grain) + 0.25 * np.exp(-((np.hypot((x - 0.0135) / 0.002, (z + 0.001) / 0.004)) ** 2)))
    c = np.clip(fan * tissue + 0.012, 0, 1).ravel()
    s = n + 1
    p.add(np.c_[x.ravel(), np.full(x.size, -0.0006), z.ravel()], [(j * s + i, j * s + i + 1, (j + 1) * s + i + 1, (j + 1) * s + i) for j in range(m) for i in range(n)], "glaze", np.c_[c, c * 0.99, c * 0.96, 0 * c], smooth=False)


def fruit(p: Mesh) -> None:
    """A bowl with five oranges and a pear."""
    p.lathe(rounded([(0.045, 0.0), (0.048, 0.006), (0.052, 0.012), (0.095, 0.030), (0.122, 0.062), (0.128, 0.075), (0.125, 0.078), (0.118, 0.066), (0.09, 0.036), (0.045, 0.020), (0.0005, 0.018)], 2), "glaze", 36, tint=srgb("#8fa9a2", "glaze"))
    orange = srgb("#c9701c", "plastic")
    for i, (x, y, z) in enumerate(((0.052, 0.012, 0.064), (-0.018, 0.053, 0.063), (-0.050, -0.022, 0.062), (0.018, -0.055, 0.064), (0.004, 0.002, 0.104))):
        with at(p, (x, y, z), 70 * i, pitch=20 * i):
            ball(p, (0, 0, 0), 0.0365, "plastic", dim(orange, 0.92 + 0.05 * (i % 3)), 18, 9, 0.94)
            p.lathe([(0.0034, 0.0338), (0.0026, 0.0350), (0.0005, 0.0350)], "plastic", 9, (0, 0, 0), srgb("#5a6a2c", "plastic"))


def rings_on(p: Mesh, spots: Sequence[tuple[float, float, float]], z: float, dark: Tint, light: Tint) -> None:
    """What stood on shelf paper for years has left its foot there."""
    for k, (x, y, r) in enumerate(spots):
        t = np.linspace(0, 2 * math.pi, 29)
        v = np.vstack([np.c_[x + q * np.cos(t), y + q * np.sin(t), np.full(29, z + 0.0001 * k)] for q in (r - 0.0022, r + 0.0022)])
        c = np.outer(np.clip(0.55 + 0.45 * np.sin(t * 2 + k), 0, 1), np.array(dark[:3]) - np.array(light[:3])) + np.array(light[:3])
        p.add(v, [(i, 29 + i, 30 + i, i + 1) for i in range(28)], "paper", np.c_[np.r_[c, c], np.zeros(58)])


def plate_(p: Mesh, z: float, r: float = 0.128) -> None:
    prof = [(r * 0.56, 0.0), (r * 0.58, 0.003), (r * 0.62, 0.0045), (r * 0.985, 0.0165), (r, 0.0185), (r * 0.985, 0.0195), (r * 0.70, 0.0095), (r * 0.62, 0.006), (0.0005, 0.0055)]
    p.lathe([(a, b + z) for a, b in prof], "glaze", 28, tint=WARE)
    p.lathe([(r * 0.93, 0.0178 + z), (r * 0.955, 0.0188 + z)], "glaze", 28, tint=YOLK)


def bowl_(p: Mesh, z: float, r: float = 0.074) -> None:
    prof = [(0.0005, 0.003), (r * 0.40, 0.003), (r * 0.42, 0.0), (r * 0.45, 0.0), (r * 0.47, 0.004), (r * 0.52, 0.006), (r * 0.86, 0.030), (r * 0.99, 0.056), (r, 0.060), (r * 0.965, 0.061), (r * 0.93, 0.052), (r * 0.78, 0.028), (r * 0.42, 0.012), (0.0005, 0.010)]
    p.lathe([(a, b + z) for a, b in prof], "glaze", 26, tint=WARE)


def cupboard(p: Mesh) -> None:
    """The one without a door. The old shelf paper, rings of forty years of plates on it; and on that four plates, four bowls, two glasses, close together as if for warmth."""
    w = (SHELF[1] - SHELF[0]) / 3
    x0, x1 = SHELF[0] + 2 * w + 0.013, SHELF[1] - 0.013
    paper_, stain = srgb("#cfc7a8", "paper"), srgb("#8f7a52", "paper")
    m = (x0 + x1) / 2
    with on(p, "N", 0, Y1):
        for z, spots in ((1.4325, ((m - 0.07, -0.16, 0.074), (m + 0.075, -0.17, 0.074), (m + 0.07, -0.08, 0.05), (m - 0.08, -0.09, 0.062), (m + 0.01, -0.12, 0.074), (m + 0.02, -0.22, 0.045))), (1.7825, ((m - 0.1, -0.1, 0.033), (m - 0.02, -0.1, 0.033), (m + 0.06, -0.1, 0.033), (m - 0.1, -0.19, 0.033), (m - 0.02, -0.19, 0.033), (m + 0.06, -0.19, 0.033), (m + 0.12, -0.15, 0.028), (m - 0.06, -0.25, 0.033)))):
            level(p, x0, -0.31, x1, -0.006, z, "paper", paper_)
            n = 12  # its edge hangs over the shelf, cut in scallops
            for i in range(n):
                a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
                t = np.linspace(0, math.pi, 8)
                front = -0.322 if z < 1.5 else -0.302
                p.poly([(a, front, z), *((a + (b - a) * (0.5 - 0.5 * math.cos(q)), front, z - 0.010 - 0.012 * math.sin(q)) for q in t), (b, front, z)], "paper", paper_)
                disc_ = [((a + b) / 2 + 0.0035 * math.cos(q), front - 0.0005, z - 0.011 + 0.0035 * math.sin(q)) for q in np.arange(10) / 10 * 2 * math.pi]
                p.poly(disc_, "paper", srgb("#a8584a", "paper"))
            level(p, x0, -0.322 if z < 1.5 else -0.302, x1, -0.31 if z < 1.5 else -0.30, z, "paper", paper_)
            rings_on(p, spots, z + 0.0005, stain, paper_)
        with at(p, (m - 0.055, -0.155, 1.434)):
            for i in range(4):
                plate_(p, 0.0066 * i, 0.112)
        with at(p, (m + 0.098, -0.205, 1.434)):
            for i in range(3):
                bowl_(p, 0.021 * i, 0.066)
        for x, y in ((m - 0.095, -0.19), (m - 0.015, -0.205)):
            with at(p, (x, y, 1.784)):
                p.clear([(0.026, 0.0), (0.031, 0.105), (0.0295, 0.105), (0.0245, 0.007), (0.0005, 0.006)], 24)
                p.lathe([(0.0304, 0.1042), (0.0312, 0.1052), (0.0296, 0.1056)], "glaze", 24, tint=srgb("#a9bcc4", "glaze"))
                p.lathe([(0.020, 0.0), (0.0262, 0.0006), (0.0265, 0.005)], "glaze", 24, tint=srgb("#8fa4ac", "glaze"))


def toaster(p: Mesh) -> None:
    """The first of three. Two slots, black at its ends, a room in its side."""
    s = lambda g, x: np.array([(x, y, z) for y, z in oblong(-0.075 + g, 0.018 + g, 0.075 - g, 0.182 - g, (0.018, 0.05, 0.05, 0.018), 5)])
    loops(p, [s(0.0, -0.105)[::1], s(0.0, 0.105)[::1]], "chrome", srgb("#bab7b0", "chrome"))
    black = srgb("#1b1b1d", "plastic")
    for k in (-1, 1):
        rows = [s(0.0, k * 0.105), s(-0.004, k * 0.106), s(-0.004, k * 0.122), s(0.004, k * 0.128), s(0.02, k * 0.130)]
        loops(p, rows if k > 0 else [r[::-1] for r in rows], "plastic", black, cap=True)
        for y in (-0.05, 0.05):
            p.lathe([(0.010, 0), (0.010, 0.02)], "rubber", 10, (k * 0.09, y, 0))
    for y in (-0.026, 0.026):
        p.box((-0.078, y - 0.012, 0.1826), (0.078, y + 0.012, 0.1834), "metal", (0.02, 0.02, 0.02, 0), skip="b")
        p.tube([(-0.078, y - 0.012, 0.183), (0.078, y - 0.012, 0.183), (0.078, y + 0.012, 0.183), (-0.078, y + 0.012, 0.183), (-0.078, y - 0.012, 0.183)], 0.0016, "chrome", 6, NICKEL, caps=False)
    p.bevel_box((0.130, -0.018, 0.112), (0.150, 0.018, 0.126), 0.004, "plastic", black)
    with at(p, (0.130, 0.0, 0.055), 90, pitch=90):
        p.lathe([(0.015, 0), (0.0145, 0.010), (0.0005, 0.011)], "plastic", 18, tint=srgb("#3a3a3c", "plastic"))


def toaster_box(p: Mesh, seed: int) -> None:
    """Its carton: white and blue, the toaster drawn on it with rays, as if it had just risen."""
    w, d, h = 0.32, 0.20, 0.225
    white, blue = srgb("#d9d6cc", "paper"), srgb("#3f6a8c", "paper")
    soft(p, (-w / 2, -d / 2, 0), (w / 2, d / 2, h), 0.003, "paper", white, "b")
    for x, yaw, wide in ((0, 0, w), (w / 2, 90, d)):
        with at(p, (x, -d / 2 if yaw == 0 else 0, 0), yaw):
            quad(p, -wide / 2 + 0.002, 0.004, wide / 2 - 0.002, 0.062, "paper", blue, -0.0008)
            if yaw:
                continue
            pen, thin = Pen(upright(-0.0012)), Pen(upright(-0.0012))
            o = oblong(-0.075, 0.082, 0.075, 0.172, (0.010, 0.028, 0.028, 0.010), 4)
            pen.line([*o, o[0]], 0.0030)
            pen.line([(-0.060, 0.172), (0.060, 0.172)], 0.0042)
            for x_ in (-0.034, 0.034):
                pen.line([(x_ - 0.024, 0.174), (x_ - 0.024, 0.190), (x_ + 0.024, 0.190), (x_ + 0.024, 0.174)], 0.0026)
            for t in np.linspace(0.35, math.pi - 0.35, 9):
                thin.line([(0.098 * math.cos(t) * 1.15, 0.128 + 0.072 * math.sin(t)), (0.128 * math.cos(t) * 1.15, 0.128 + 0.088 * math.sin(t))], 0.0022)
            layered(p, pen, blue)
            thin.into(p, SOAP_INK)
            words = Pen(upright(-0.0016))
            words.word("TWO SLICE", -0.112, 0.022, 0.026, 0.0042, 0.0, seed)
            words.into(p, white)
    level(p, -w / 2, -0.022, w / 2, 0.022, h + 0.0006, "plastic", srgb("#c9b48a", "plastic"))


SOAP_INK = hue("#d2a648", "paper")


def cocoa(a: Asset) -> None:
    """On the stove a small pan, steaming, a skin just forming; beside it two mugs. One is full, the other waits with the spoon in it. The tin, its lid off."""
    p = a.near
    from cofit import HIGH
    steel, brown = srgb("#a6a4a0", "metal"), srgb("#5a3520", "glaze")
    with on(p, "N", 4.91 - 0.19, Y1 - 0.46, HIGH - 0.01 + 0.0175):
        r, h = 0.078, 0.082
        p.lathe([(r * 0.94, 0.0), (r, 0.004), (r, h - 0.002), (r * 1.025, h), (r * 1.0, h + 0.0015), (r * 0.975, h - 0.002), (r * 0.975, 0.049)], "metal", 36, tint=steel)
        p.lathe([(r * 0.976, 0.0505), (r * 0.955, 0.0482), (r * 0.5, 0.0486), (r * 0.2, 0.0478), (0.0005, 0.048)], "glaze", 36, tint=brown)
        p.lathe([(r * 0.93, 0.0487), (r * 0.80, 0.0491), (r * 0.72, 0.0488)], "glaze", 36, tint=dim(brown, 1.6))
        p.tube(bend([(-r * 0.7, -r * 0.7, h - 0.012), (-0.085, -0.085, h - 0.006), (-0.15, -0.15, h + 0.004), (-0.195, -0.195, h + 0.002)], 4), np.linspace(0.0075, 0.0095, 13), "plastic", 14, srgb("#1c1b1c", "plastic"))
        STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.075))])
    with on(p, "N", 4.37, Y1 - 0.40, HIGH + 0.0005):
        with at(p, (0.075, -0.06, 0), 215):
            mug(p, YOLK, full=0.078, drink="#5a3520", inside=WARE)
            STEAM.append([round(float(q), 3) for q in p.world((0, 0, 0.092))])
        with at(p, (-0.045, 0.0, 0.0012), 20), answering(a, "empty_mug", "goes", "poured"):
            mug(p, YOLK, inside=WARE)
            with at(p, (0.006, 0.0, 0.012), 200, pitch=62):
                p.tube([(0, 0, 0), (0, 0.10, 0), (0, 0.135, 0.003)], [0.0024, 0.0026, 0.0040], "chrome", 10)
        with at(p, (0.055, 0.165, 0)):
            soft(p, (-0.042, -0.030, 0), (0.042, 0.030, 0.140), 0.008, "paint", srgb("#6e3b22"), "b")
            with at(p, (0, -0.0302, 0.071)):
                hang(p, "wares", "cocoa", 0.072, 0.094, -0.0006)
            p.lathe([(0.026, 0.1402), (0.026, 0.1425), (0.0235, 0.1425), (0.023, 0.110), (0.0005, 0.110)], "metal", 24, tint=NICKEL)
        with at(p, (-0.075, 0.13, 0)):
            p.lathe([(0.026, 0.0), (0.027, 0.002), (0.027, 0.010), (0.024, 0.012), (0.0005, 0.012)], "metal", 24, tint=NICKEL)
        for i, (x, y, r) in enumerate(((-0.01, -0.09, 0.0022), (0.012, -0.105, 0.0014), (0.02, -0.075, 0.0018))):
            disc(p, (x, y, 0.0005), r, "glaze", srgb("#5a3520", "glaze"), 10 + i)


def by_the_sink(p: Mesh) -> None:
    """One bowl turned over to dry on a tea towel; washing-up liquid, yellow; a brush in a jar."""
    from cofit import HIGH
    with on(p, "N", 0, Y1, HIGH):
        with at(p, (3.12, -0.33, 0.0008), 6):
            cloth_ = srgb("#c4c8c4", "cloth_plain")
            w, d = 0.25, 0.36
            p.grid(lambda u, v: np.c_[(u - 0.5) * w, (v - 0.5) * d, 0.0045 + 0.0016 * np.sin(u * 13 + 2 * np.sin(v * 9)) * np.sin(v * 17) - 0.004 * (np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) < 0.001)], 16, 22, "cloth_plain", cloth_)
            for y in (-0.145, 0.145):
                level(p, -w / 2 + 0.006, y - 0.007, w / 2 - 0.006, y + 0.007, 0.0068, "cloth_plain", hue("#d2a648", "cloth_plain"))
            with at(p, (0.01, 0.02, 0.0675), pitch=180):
                bowl_(p, 0.0, 0.074)
        with at(p, (4.21, -0.115, 0)):
            s = lambda g, z: raise_(oblong(-0.034 + g, -0.021 + g, 0.034 - g, 0.021 - g, 0.0185 - g * 0.5, 4), z)
            loops(p, [s(0.003, 0.0), s(0.0, 0.004), s(0.0, 0.135), s(0.006, 0.158), s(0.0115, 0.170), s(0.0125, 0.180)], "plastic", SOAP, cap=True)
            p.lathe([(0.0105, 0.178), (0.0105, 0.192), (0.005, 0.197), (0.0045, 0.208), (0.0005, 0.209)], "plastic", 18, tint=srgb("#d9d6cc", "plastic"))


def towel_(p: Mesh) -> None:
    """Over the oven's handle: from a set of six, ironed once, its fold still in it."""
    first = len(p.faces)
    with on(p, "N", 4.91 + 0.09, Y1 - 0.625 - 0.064, 0.786):
        a, b = hue("#d2a648", "cloth_plain"), srgb("#c9c4b6", "cloth_plain")
        over_rail(p, 0.30, 0.34, 0.20, 0.009, "cloth_plain", lambda i, j: a if (j > 14 or j < 2 or i in (0, 9)) else b, 10, 20, 3, 0.012)
    del first


def valance(p: Mesh) -> None:
    """Over the sink the old lady's short curtain, of a check that was red; the rod has always hung a finger too low on the left."""
    from drape import curtain, patched
    h = HOLES["w_sink"]
    with on(p, "N", 0, Y1):
        x0, x1 = h.a - 0.05, h.b + 0.05
        p.tube([(x0 - 0.02, -0.045, 2.036), (x1 + 0.02, -0.045, 2.046)], 0.0062, "metal", 12, srgb("#cfcabc", "metal"))
        for x, z in ((x0 - 0.015, 2.036), (x1 + 0.015, 2.046)):
            p.tube([(x, 0, z), (x, -0.045, z)], 0.005, "metal", 10, srgb("#cfcabc", "metal"))
        for k, (a, b) in enumerate(((x0, (x0 + x1) / 2 - 0.01), ((x0 + x1) / 2 + 0.01, x1))):
            with at(p, (0, -0.045, 0)):
                x = curtain(Mesh(), a, b, 1.83, 2.050, "curtain", PLAIN, full=1.9, folds=7, deep=0.018, seed=5 + k, cell=0.0165)
                rest = np.stack(np.meshgrid(np.linspace(0, (b - a) * 1.9, x.shape[1]), np.linspace(0, 0.22, x.shape[0])), -1)
                dye = [hue(c, "curtain") for c in ("#e2d8c4", "#d6b0a2", "#c9837a")]  # the check, bleached by the window
                patched(p, x, rest, "curtain", lambda i, j, dye=dye: dye[(i // 2) % 2 + (j % 2)], 0.002)


def unpacking(p: Mesh) -> None:
    """On the floor by the wall where the old couple had their table: KITCHEN 2, open, half of what is in it still in newspaper; two plates out, one of them in two pieces."""
    with on(p, "S", 2.92, BACK), at(p, (0, -0.36, 0), -7):
        carton(p, 0.50, 0.40, 0.34, CARD, 0.12, flaps=(126, 112, 104, 138))
        with at(p, (0, -0.2008, 0)):
            his(p, "KITCHEN 2", -0.205, 0.185, 0.058, -0.0004, 8)
            hers(p, "(YES. KITCHEN)", -0.19, 0.145, 0.021, -0.0004, 9)
        grey = srgb("#c9c3b2", "paper")
        for i, (x, y, wide) in enumerate(((-0.13, 0.06, 0.24), (0.10, 0.08, 0.26), (0.02, -0.07, 0.25), (-0.15, -0.09, 0.20))):
            with at(p, (x, y, 0.225 + 0.012 * i), 70 * i):
                crumpled(p, wide, 21 + i, grey)
    with on(p, "S", 3.42, BACK), at(p, (0, -0.42, 0), 12):
        with at(p, (0.0, 0.0, 0.0)):
            crumpled(p, 0.34, 31, srgb("#c9c3b2", "paper"))
        with at(p, (0.30, 0.10, 0)):
            crumpled(p, 0.26, 33, srgb("#c9c3b2", "paper"))


def scuffs(p: Mesh) -> None:
    """Where four chairs were pushed back three times a day: a grey band on the wall, and four dents in the tiles where the table stood."""
    rng = np.random.default_rng(4)
    with on(p, "S", 0, BACK):
        for _ in range(26):
            x = -float(rng.choice((2.35, 3.25))) + float(rng.normal(0, 0.10))
            z, long, up = 0.80 + float(rng.normal(0, 0.018)), float(rng.uniform(0.02, 0.07)), float(rng.uniform(-0.004, 0.004))
            q = [(x - long / 2, z), (x, z - 0.0016), (x + long / 2, z + up), (x, z + 0.0018)]
            p.poly([(a, -0.0009, b) for a, b in q], "plaster", srgb("#a59c88", "plaster"))
    for x in (2.30, 3.32):
        for y in (4.62, 5.34):
            disc(p, (x, y, 0.0008), 0.013, "linoleum", srgb("#6a6354", "linoleum"), 20)
            p.tube([(x + 0.0145 * math.cos(q), y + 0.0145 * math.sin(q), 0.0004) for q in np.linspace(0, 2 * math.pi, 21)], 0.0012, "linoleum", 4, srgb("#a89f88", "linoleum"), caps=False)


def key_board(p: Mesh) -> None:
    """Beside the side door, the old man's: a strip of oak, five brass hooks, under each a label ruled in pencil. One key hangs there now, on a new tag."""
    with on(p, "E", X1, 6.24, 1.48):
        p.bevel_box((-0.17, -0.014, -0.032), (0.17, 0, 0.032), 0.004, "oak", (0.40, 0.42, 0.45, 0.1))
        for i, word in enumerate(("FURNACE", "SHED", "ATTIC", "SIDE", "FRONT")):
            x = -0.132 + 0.066 * i
            p.tube(bend([(x, -0.013, 0.013), (x, -0.026, 0.012), (x, -0.032, 0.002), (x, -0.026, -0.006), (x, -0.019, -0.003)], 3), 0.0014, "chrome", 5, srgb("#b08e48", "chrome"))
            quad(p, x - 0.027, -0.027, x + 0.027, -0.014, "paper", srgb("#d6cdb0", "paper"), -0.0146)
            pen = Pen(upright(-0.0150))
            pen.word(word, x - 0.024, -0.0238, 0.0064, 0.0008, 0)
            layered(p, pen, HARD)
        x = -0.132 + 0.066 * 4
        with at(p, (x, -0.0285, -0.006), roll=4):
            p.tube([(0.011 * math.sin(q), 0, -0.011 + 0.011 * math.cos(q)) for q in np.linspace(0, 2 * math.pi, 19)], 0.0009, "chrome", 6, caps=False)
            o = oblong(-0.011, -0.046, 0.011, -0.022, 0.0095, 4)
            p.poly([(a, -0.0011, b) for a, b in o], "chrome", srgb("#b08e48", "chrome"))
            p.poly([(-0.0035, -0.0011, -0.074), (0.0010, -0.0011, -0.074), (0.0036, -0.0011, -0.070), (0.0036, -0.0011, -0.0455), (-0.0036, -0.0011, -0.0455), (-0.0036, -0.0011, -0.060), (-0.0018, -0.0011, -0.0625), (-0.0036, -0.0011, -0.066)], "chrome", srgb("#b08e48", "chrome"))
            tag = [(0.006, -0.0022, -0.020), (0.030, -0.0022, -0.030), (0.022, -0.0022, -0.062), (-0.004, -0.0022, -0.054)]
            p.poly([tag[3], tag[2], tag[1], tag[0]], "paper", hue("#dca83c", "paper"))


def kitchen(a: Asset) -> None:
    from cofit import HIGH
    p, first = a.near, len(a.near.faces)
    fridge(a)
    cupboard(p)
    with on(p, "N", 0, Y1, HIGH):
        with at(p, (2.17, -0.24, 0.0), -8):
            toaster(p)
        with at(p, (2.52, -0.17, 0.0), 5):
            toaster_box(p, 1)
        with at(p, (2.535, -0.165, 0.2262), -3):
            toaster_box(p, 2)
        cable(p, [(2.06, -0.21, 0.03), (2.02, -0.16, 0.0035), (2.05, -0.07, 0.0035), (2.12, -0.055, 0.0035), (2.17, -0.045, 0.02), (2.1, -0.05, 0.004), (2.02, -0.06, 0.0035)], 0.0024, srgb("#1b1b1d", "plastic"), 7, 5)
    cocoa(a)
    by_the_sink(p)
    towel_(p)
    valance(p)
    unpacking(p)
    scuffs(p)
    key_board(p)
    radio(a)
    hood(a)
    poured(a, YOLK, WARE)
    deeds(a)
    bare_wall(p)
    with on(p, "S", 6.46, BACK), at(p, (0.06, -0.115, 0), 90):
        broom(p)
    woven(p, first)


# --- The dining room
TABLE = (-0.98, 6.50, -2.0)
TOP = 0.725


def table(a: Asset) -> None:
    """The door that belonged in the way to the hall: birch, its knob still on one side, three halves of hinges along its edge; on four cartons packed to the same height."""
    p = a.near
    with at(p, (*TABLE[:2], 0), TABLE[2]):
        for i, (x, he, she) in enumerate(((-0.66, "BOOKS", ("(HEAVY)",)), (0.64, "STUFF", ("RECORDS, HIS TIES, THE GOOD SCISSORS",)))):
            for k in range(2):
                with at(p, (x + 0.012 * (-1) ** k, 0.006 * (-1) ** i, 0.3435 * k), 1.8 * (-1) ** (i + k)):
                    moving_box(p, 0.50, 0.52, 0.343, *((he, she) if k == 1 else ("KITCHEN" if i else "STUFF 2", ("OR SO HE SAYS",) if i else ("WINTER THINGS",))), seed=30 + 3 * i + k)
            a.solid_box(x - 0.25, -0.26, x + 0.25, 0.26, TOP)
        z = TOP - 0.0355
        soft(p, (-1.01, -0.405, z), (1.01, 0.405, TOP), 0.003, "oak", BIRCH)
        for x in (-0.80, -0.02, 0.76):
            soft(p, (x - 0.044, 0.4045, z + 0.004), (x + 0.044, 0.4065, TOP - 0.004), 0.0005, "metal", NICKEL)
            p.tube([(x - 0.044, 0.410, TOP - 0.004), (x + 0.044, 0.410, TOP - 0.004)], 0.0048, "metal", 10, NICKEL)
        with at(p, (0.94, -0.345, TOP)):
            p.lathe([(0.030, 0), (0.0295, 0.003), (0.0115, 0.010), (0.0105, 0.028), (0.020, 0.034), (0.0265, 0.043), (0.0265, 0.052), (0.021, 0.059), (0.0005, 0.061)], "chrome", 28, tint=NICKEL)


def bedsheet(p: Mesh) -> None:
    """Over the end they eat at: a flat sheet, single, its fold lines still in it. It hangs over three edges."""
    with at(p, (*TABLE[:2], 0), TABLE[2]):
        solid = Mesh()  # as deep as the boxes under it: cloth finds its way through a thin board
        solid.box((-1.01, -0.406, 0.2), (1.01, 0.414, TOP), "oak")
        nu, nv = 25, 28
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        q = np.stack([-1.32 + 1.20 * u + 0.02 * v, -0.68 + 1.36 * v, np.full(u.shape, TOP + 0.012)], -1)
        rest = np.stack([u * 1.20, v * 1.36], -1)
        x = fall(q, rest, np.zeros(u.shape, bool), onto=(np.vstack(solid.verts), solid.faces), thick=0.003, seconds=1.7, stiff=0.18, seed=2)
        x[..., 2] += 0.0012 * np.maximum(np.exp(-(((u - 0.5) / 0.02) ** 2)), np.exp(-(((v - 0.5) / 0.02) ** 2)))
        sheet(p, x, rest, "cloth_plain", srgb("#cfcdc4", "cloth_plain"), 0.0025, back=False, mm=1.6)


def pail(p: Mesh, k: float = 1.0, open_: bool = True, seed: int = 0) -> None:
    """Folded out of one piece of white card, waxed; its flaps up, a bail of wire; a red stamp of nothing in particular."""
    white, a, b, h = srgb("#dcdad2", "paper"), 0.036 * k, 0.052 * k, 0.092 * k
    lo, hi = [(-a, -a * 0.82), (a, -a * 0.82), (a, a * 0.82), (-a, a * 0.82)], [(-b, -b * 0.82), (b, -b * 0.82), (b, b * 0.82), (-b, b * 0.82)]
    v = np.array([(x, y, 0.001) for x, y in lo] + [(x, y, h) for x, y in hi])
    p.add(v, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "paper", white)
    p.add(v * (0.985, 0.985, 1), [(4 + i, 4 + (i + 1) % 4, (i + 1) % 4, i) for i in range(4)], "paper", dim(white, 0.85))
    for s in (-1, 1):  # the triangles its corners fold to
        for x in (-1, 1):
            q = [(x * b * 0.98, s * (b * 0.82 + 0.0008), h * 0.98), (x * b * 0.30, s * (b * 0.82 * 0.93 + 0.0010), h * 0.72), (x * a * 0.98, s * (a * 0.82 + 0.0010), h * 0.05)]
            p.poly(q if s * x > 0 else q[::-1], "paper", dim(white, 0.93))
    out = 58 if open_ else 8
    for yaw, wide, deep in ((0, b, 0.055 * k), (180, b, 0.055 * k), (90, b * 0.82, 0.032 * k), (-90, b * 0.82, 0.032 * k)):
        with at(p, (0, 0, h), yaw), at(p, (0, -(b * 0.82 if yaw in (0, 180) else b), 0), pitch=out - 8 * (yaw == 180)):
            o = [(-wide, 0, 0), (wide, 0, 0), (wide * 0.78, 0, deep), (-wide * 0.78, 0, deep)]
            p.poly(o, "paper", white)
            p.poly([(x, 0.0006, z) for x, _, z in o[::-1]], "paper", dim(white, 0.9))
    t = np.linspace(0, math.pi, 17)
    p.tube(np.c_[b * 1.01 * np.cos(t), -0.45 * b * np.sin(t) - 0.0, h * 0.80 + 0.066 * k * np.sin(t) * 0.55], 0.0009, "metal", 6, NICKEL, caps=False)
    with at(p, (0, -(a + b) / 2 * 0.82 - 0.0012, h * 0.46), pitch=-math.degrees(math.atan2((b - a) * 0.82, h))):
        red = srgb("#b03a2c", "paper")
        for r0, r1 in ((0.015 * k, 0.0175 * k),):
            q = np.arange(24) / 24 * 2 * math.pi
            p.add(np.r_[np.c_[r0 * np.cos(q), 0 * q, r0 * np.sin(q)], np.c_[r1 * np.cos(q), 0 * q, r1 * np.sin(q)]], [(i, 24 + i, 24 + (i + 1) % 24, (i + 1) % 24)[::-1] for i in range(24)], "paper", red)
        for x, z, w, h_ in ((0, 0.005, 0.016, 0.0022), (0, -0.002, 0.012, 0.0022), (0, 0.001, 0.0022, 0.018), (0, -0.008, 0.017, 0.0022)):
            quad(p, (x - w / 2) * k, (z - h_ / 2) * k, (x + w / 2) * k, (z + h_ / 2) * k, "paper", red, -0.0004)


def noodles(p: Mesh, r: float, z: float, seed: int, n: int = 18) -> None:
    rng = np.random.default_rng(seed)
    t = srgb("#b98a4c", "plastic")
    for _ in range(n):
        a, d = rng.uniform(0, 6.28), rng.uniform(0, r * 0.6)
        c, k = np.array([d * math.cos(a), d * math.sin(a), z]), rng.uniform(0.3, 0.75) * r
        q = np.linspace(rng.uniform(0, 3), rng.uniform(4, 8), 9)
        way = c + np.c_[k * np.cos(q), k * np.sin(q) * rng.uniform(0.5, 1), 0.0035 * np.sin(q * 2 + a) + rng.uniform(0, 0.006, 9) * 0.6]
        rad = np.hypot(way[:, 0], way[:, 1])
        way[:, :2] *= np.minimum(1, r / np.maximum(rad, 1e-6))[:, None]
        p.tube(way, 0.0014, "plastic", 4, dim(t, float(rng.uniform(0.85, 1.12))), caps=False)


def supper(a: Asset, high: float) -> None:
    """Two places at one corner, close enough for one candle. He has finished; she has eaten all the peas."""
    p = a.near
    with at(p, (*TABLE[:2], 0), TABLE[2]):
        z = high
        for x, y, yaw, left in ((-0.62, -0.20, 0, 9), (-0.80, 0.10, 90, 30)):
            with at(p, (x, y, z), yaw):
                plate_(p, 0.0, 0.118)
                if left > 9:
                    noodles(p, 0.052, 0.010, left, 16)
                for k, (dx, turn) in enumerate(((0.0, 2), (0.010, -3))):
                    with at(p, (0.128 + dx, -0.02, 0.0045), 90 + turn):
                        p.tube([(-0.115, 0, 0), (0.03, 0, 0), (0.115, 0, 0)], [0.0024, 0.0033, 0.0036], "oak", 8, (0.62, 0.86, 0.95, 0))
                    del k
        for i, (x, y, yaw, k, op) in enumerate(((-0.40, 0.10, 24, 1.15, True), (-0.52, 0.215, -15, 1.0, True), (-0.36, 0.265, 52, 0.85, False))):
            with at(p, (x, y, z), yaw):
                pail(p, k, op, i)
                if op:
                    noodles(p, 0.036 * k, 0.060 * k, 50 + i, 11)
        with at(p, (-0.60, 0.05, z)):  # in June there was champagne in it
            green = srgb("#1f3a26", "glaze")
            p.lathe(rounded([(0.036, 0.0), (0.041, 0.004), (0.0425, 0.02), (0.0425, 0.150), (0.038, 0.180), (0.022, 0.222), (0.0155, 0.250), (0.0145, 0.282)], 2) + [(0.0165, 0.283), (0.0165, 0.292), (0.0135, 0.293), (0.0125, 0.285)], "glaze", 24, tint=green)
            p.lathe([(0.0431, 0.055), (0.0431, 0.118)], "paper", 32, tint=srgb("#d9d0b4", "paper"))
            p.lathe([(0.0434, 0.062), (0.0434, 0.065)], "chrome", 32, tint=srgb("#b08e48", "chrome"))
            foil = srgb("#b59a5a", "chrome")
            p.lathe([(0.0232, 0.222), (0.0166, 0.250), (0.0156, 0.276), (0.0162, 0.279)], "chrome", 32, tint=foil)
            wax = srgb("#e2ddcf", "plastic")
            rng = np.random.default_rng(3)
            for q in np.arange(9) / 9 * 6.28:
                long = float(rng.uniform(0.02, 0.10))
                r = lambda h: float(np.interp(h, (0.150, 0.180, 0.222, 0.250, 0.282, 0.293), (0.0425, 0.038, 0.0232, 0.0166, 0.0165, 0.0165)))
                zs = [0.294, 0.288, 0.288 - long * 0.5, 0.288 - long]
                p.tube([((r(h) + 0.0008) * math.cos(q), (r(h) + 0.0008) * math.sin(q), h) for h in zs], [0.0022, 0.0026, 0.0024, 0.0036], "plastic", 8, wax)
            with at(p, (0, 0, 0.286)):
                p.lathe([(0.0115, 0.0), (0.0112, 0.080), (0.0118, 0.086), (0.0085, 0.088), (0.0008, 0.083)], "plastic", 24, tint=wax)
                p.tube([(0, 0, 0.083), (0.0006, 0, 0.095)], 0.0009, "plastic", 5, (0.02, 0.015, 0.01, 0), caps=False)
                a.lamp("candle", (0, 0, 0.112), 0.020, (1, 0.36, 0.06), 0.008, "dining")
        with at(p, (-0.71, -0.045, z), 30):  # a cookie that says something, and the slip it said it on
            cookie(p)


def cookie(p: Mesh) -> None:
    t = srgb("#b98848", "plastic")
    for s in (-1, 1):
        with at(p, (s * 0.021, 0.004 * s, 0.0), s * 25):
            n, m = 12, 6
            u, v = np.meshgrid(np.linspace(0, math.pi, n + 1), np.linspace(0, 1, m + 1))
            q = np.stack([0.021 * np.cos(u) * (0.55 + 0.45 * v), (v - 0.5) * 0.034 - 0.006 * np.sin(u), 0.020 * np.sin(u) * (0.6 + 0.4 * np.sin(v * math.pi))], -1).reshape(-1, 3)
            f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)]
            p.add(q, [r[::-1] for r in f], "plastic", t, smooth=True)
            p.add(q * (0.94, 1, 0.93), f, "plastic", dim(t, 1.15), smooth=True)
    p.grid(lambda u, v: np.c_[-0.004 + 0.056 * (u - 0.5), -0.040 + 0.011 * v, 0.0008 + 0.004 * (2 * u - 1) ** 2], 6, 1, "paper", PAGE)
    pen = Pen(lambda x, y: np.c_[x, y, 0.0012 + 0.004 * ((x + 0.004) / 0.028) ** 2])
    pen.line([(-0.024, -0.0345), (0.018, -0.0345)], 0.0012)
    pen.into(p, srgb("#a83a30", "paper"))


def thanks(p: Mesh) -> None:
    """Her end. A list ruled in two, ticked as far as the middle; envelopes in a row, a sheet of stamps with half of them gone; the picture that goes into each; one card open, begun, the pen on it."""
    with at(p, (*TABLE[:2], 0), TABLE[2]):
        z = TOP
        with at(p, (0.43, 0.10, z + 0.0006), 172):
            w, h = 0.20, 0.30
            p.poly([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], "paper", hue("#dcd092", "paper"))
            rule_, pen, tick = Pen(lying_flat(0.0005)), Pen(lying_flat(0.0008)), Pen(lying_flat(0.0011))
            rng = np.random.default_rng(112)
            for i in range(27):
                y = h / 2 - 0.022 - 0.0100 * i
                rule_.line([(-w / 2 + 0.002, y - 0.002), (w / 2 - 0.002, y - 0.002)], 0.0004)
                for c, x in enumerate((-w / 2 + 0.022, 0.012)):
                    many = "".join(rng.choice(list("AEIORNSTLM"), int(rng.integers(4, 9))))
                    pen.word(many, x, y, 0.0058, 0.0007, 0.26, i)
                    if c == 0 or i < 5:
                        tick.line([(x - 0.012, y + 0.002), (x - 0.0095, y - 0.0006), (x - 0.005, y + 0.0062)], 0.0010)
            rule_.into(p, srgb("#9fb0b8", "paper"))
            layered(p, pen, BLUEPEN, way=(0, 0, 1))
            layered(p, tick, srgb("#a83a30", "paper"), way=(0, 0, 1))
        cream = srgb("#ded8c6", "paper")
        for i in range(9):  # done: lying in a fan, their flaps shut
            with at(p, (0.79 - 0.011 * i, 0.215 - 0.013 * i, z + 0.0004 + 0.0021 * i), 176 + 3.1 * math.sin(i * 2.3)):
                p.box((-0.073, -0.0525, 0), (0.073, 0.0525, 0.0019), "paper", cream, skip="b")
                if i == 8:
                    pen = Pen(lying_flat(0.0024))
                    for k, long in enumerate((0.052, 0.064, 0.045)):
                        pen.word("MRSTAELNOI"[k : k + 6 + k % 2], -0.030, 0.008 - 0.013 * k, 0.0072, 0.0009, 0.26, k)
                        del long
                    layered(p, pen, BLUEPEN, way=(0, 0, 1))
                    with at(p, (0.057, 0.036, 0.0025), pitch=-90):
                        hang(p, "prints", "roses", 0.021, 0.025, 0)
        with at(p, (0.80, -0.045, z + 0.0006), 186), at(p, pitch=-90):
            hang(p, "wares", "stamps", 0.150, 0.115, 0)
        for i in range(6):  # them, on the day; six of a hundred
            with at(p, (0.615 + 0.004 * i, 0.265 - 0.003 * i, z + 0.0005 + 0.0006 * i), 180 + 11 * math.sin(i * 1.9)), at(p, pitch=-90):
                quad(p, -0.047, -0.062, 0.047, 0.062, "paper", srgb("#e0ddd4", "paper"), 0)
                if i == 5:
                    hang(p, "snaps", "firstdance", 0.088, 0.118, -0.0004)
        with at(p, (0.36, -0.215, z + 0.0008), 4):  # the one she is at: folded in the middle, standing a little open
            for s in (-1, 1):
                rise = 7 if s < 0 else 1.5
                with at(p, (0, 0, 0), roll=-rise * s):
                    a, b = sorted((0.0, s * 0.108))
                    p.poly([(a, -0.07, 0), (b, -0.07, 0), (b, 0.07, 0), (a, 0.07, 0)], "paper", srgb("#e2decf", "paper"))
                    if s > 0:
                        pen = Pen(lying_flat(0.0006))
                        pen.word("DEAR AUNT", 0.014, 0.047, 0.0085, 0.0009, 0.26, 1)
                        for k, text in enumerate(("THANK YOU SO", "MUCH FOR THE", "TOASTER. WE", "USE IT EVERY")):
                            pen.word(text, 0.014, 0.028 - 0.0155 * k, 0.0078, 0.0008, 0.26, k + 4)
                        layered(p, pen, BLUEPEN, way=(0, 0, 1))
            with at(p, (0.066, -0.046, 0.0075), 38):
                p.tube([(-0.070, 0, 0), (0.050, 0, 0), (0.062, 0, 0), (0.066, 0, 0)], [0.0038, 0.0038, 0.0016, 0.0005], "plastic", 12, srgb("#d9d6cc", "plastic"))
                p.tube([(-0.075, 0, 0), (-0.069, 0, 0)], [0.0030, 0.0038], "plastic", 12, srgb("#2c4a8c", "plastic"))
        from nineties import (
            disposable_camera,  # two more of the nine from the tables: to be brought to the drugstore
        )
        for x, y, yaw, left in ((0.13, 0.27, 158, 0), (0.245, 0.31, 204, 9)):
            with at(p, (x, y, z), yaw):
                disposable_camera(p, left)
        with at(p, (0.565, -0.29, z), -20):
            p.lathe([(0.030, 0.0), (0.033, 0.002), (0.033, 0.024), (0.030, 0.026), (0.0005, 0.026)], "plastic", 28, tint=srgb("#8a9a90", "plastic"))
            p.lathe([(0.028, 0.0262), (0.026, 0.030), (0.0005, 0.031)], "rubber", 28, tint=srgb("#c9a24a", "rubber"))


def seats(a: Asset) -> None:
    """A step stool with four families' paint on it, and a cooler; neither was bought to be sat on."""
    p = a.near
    with at(p, (-1.55, 5.70, 0), 172):
        wood: Tint = (0.48, 0.56, 0.62, 0.15)
        w, d, h = 0.20, 0.155, 0.43
        for s in (-1, 1):
            o = [(-d, 0.0), (-d * 0.45, 0.0), (-d * 0.2, 0.085), (d * 0.2, 0.085), (d * 0.45, 0.0), (d, 0.0), (d * 0.82, h - 0.022), (-d * 0.82, h - 0.022)]
            v = np.array([(s * (w - 0.02) + e, y, z) for e in (-0.010, 0.010) for y, z in o])
            n = len(o)
            f = [tuple(range(n))[::-1], tuple(range(n, 2 * n)), *((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))]
            p.add(v, f, "oak", wood)
        soft(p, (-w - 0.012, -d * 0.95, h - 0.022), (w + 0.012, d * 0.95, h), 0.006, "oak", wood)
        soft(p, (-w + 0.03, -0.010, 0.13), (w - 0.03, 0.010, 0.19), 0.004, "oak", wood)
        rng = np.random.default_rng(16)
        for i in range(26):
            c, r = (rng.uniform(-w, w), rng.uniform(-d * 0.85, d * 0.85)), float(rng.uniform(0.002, 0.008))
            dye = ("#cfa9a2", "#9dbab2", "#d9d4c6", "#e2be62", "#6d7350")[i % 5]
            p.poly([(c[0] + r * math.cos(t), c[1] + r * 0.8 * math.sin(t), h + 0.0006) for t in np.arange(12) / 12 * 2 * math.pi], "enamel", srgb(dye, "enamel"))
        a.solid_box(-w, -d, w, d, 0.45)
    with at(p, (-2.30, 6.50, 0), 86):
        blue, white = srgb("#3f6a8c", "plastic"), srgb("#d6d3c8", "plastic")
        s = lambda g, z: raise_(oblong(-0.25 + g, -0.155 + g, 0.25 - g, 0.155 - g, 0.035, 4), z)
        loops(p, [s(0.018, 0.0), s(0.014, 0.006), s(0.0, 0.285), s(-0.004, 0.290), s(-0.004, 0.300), s(0.004, 0.303)], "plastic", blue, first=True)
        loops(p, [s(0.002, 0.303), s(-0.007, 0.306), s(-0.007, 0.345), s(0.002, 0.356), s(0.03, 0.360), s(0.04, 0.356), s(0.05, 0.356)], "plastic", white, cap=True)
        p.tube(bend([(-0.262, 0.0, 0.26), (-0.272, -0.10, 0.262), (-0.262, -0.175, 0.262), (-0.10, -0.183, 0.262), (0.10, -0.183, 0.262), (0.262, -0.175, 0.262), (0.272, -0.10, 0.262), (0.262, 0.0, 0.26)], 4), 0.0075, "plastic", 12, white)
        for q in (-1, 1):
            with at(p, (q * 0.250, 0.0, 0.26), roll=90 * q):
                p.lathe([(0.020, 0), (0.018, 0.012), (0.0005, 0.014)], "plastic", 18, tint=white)
        a.solid_box(-0.25, -0.155, 0.25, 0.155, 0.45)


def let_down(a: Asset) -> None:
    """The old couple's lamp, let down on its spring over a table that is not theirs: a saucer of spun aluminium, white within, a frill of holes round its crown."""
    p, x, y, z = a.near, -1.18, 6.46, 1.33
    grey = srgb("#a9a8a2", "metal")
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.062, 0), (0.060, 0.022), (0.040, 0.044), (0.012, 0.050)], "metal", 32, tint=grey)
    # The cord goes down, round the pulley, and up again; a spring in a drum takes it in
    p.tube([(x - 0.012, y, CEIL - 0.048), (x - 0.012, y, z + 0.40)], 0.0023, "cloth_plain", 7, srgb("#8a7a58", "cloth_plain"), caps=False)
    p.tube([(x + 0.012, y, CEIL - 0.048), (x + 0.012, y, z + 0.40)], 0.0023, "cloth_plain", 7, srgb("#8a7a58", "cloth_plain"), caps=False)
    with at(p, (x, y, z + 0.385)):
        p.lathe([(0.016, -0.036), (0.028, -0.030), (0.034, -0.012), (0.034, 0.012), (0.026, 0.028), (0.018, 0.032)], "metal", 28, tint=grey)
    p.tube([(x, y, z + 0.35), (x, y, z + 0.16)], 0.0058, "metal", 12, srgb("#b08e48", "metal"), caps=False)
    with at(p, (x, y, z)):
        prof = rounded([(0.205, 0.0), (0.200, 0.012), (0.165, 0.045), (0.105, 0.078), (0.062, 0.094), (0.048, 0.110), (0.040, 0.145), (0.020, 0.160), (0.006, 0.163)], 3)
        p.lathe(prof, "metal", 36, tint=grey)
        inner = [(max(r - 0.004, 0.001), h - 0.0035) for r, h in prof[: round(len(prof) * 0.62)]]
        v = np.array(inner)
        n = 36
        t = np.arange(n + 1) / n * 2 * math.pi
        q = np.vstack([np.c_[r * np.cos(t), r * np.sin(t), np.full(n + 1, h)] for r, h in v])
        f = [((j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1, j * (n + 1) + i) for j in range(len(v) - 1) for i in range(n)]
        near = np.clip(1.1 - v[:, 0] / 0.26, 0.2, 1)
        p.add(q, f, "lit", np.repeat(np.c_[np.ones(len(v)), 0.60 + 0.06 * near, 0.27 + 0.08 * near, 0.17 * near], n + 1, 0), smooth=True)
        p.tube(np.c_[0.2055 * np.cos(t), 0.2055 * np.sin(t), np.full(n + 1, 0.0)], 0.0028, "metal", 8, grey, caps=False)
        for g in np.arange(16) / 16 * 2 * math.pi:  # light through the holes of its crown
            c = np.array([0.0456 * math.cos(g), 0.0456 * math.sin(g), 0.122])
            s_, u_ = np.array([-math.sin(g), math.cos(g), 0]), np.array([-0.18 * math.cos(g), -0.18 * math.sin(g), 0.98])
            p.poly([tuple(c + s_ * 0.0032 * math.cos(b) + u_ * 0.0032 * math.sin(b)) for b in np.arange(8) / 8 * 2 * math.pi], "lit", (1.0, 0.60, 0.25, 0.2))
        prof = [(0.0145, 0.086), (0.018, 0.070), (0.0262, 0.048), (0.0302, 0.028), (0.0272, 0.010), (0.0150, 0.000), (0.0004, -0.002)]
        hot = np.repeat((0.5, 0.65, 0.9, 1.0, 1.0, 0.95, 0.9), 25)
        w = np.vstack([np.c_[r * np.cos(b := np.arange(25) / 24 * 2 * math.pi), r * np.sin(b), np.full(25, h)] for r, h in prof])
        p.add(w, [((j + 1) * 25 + i, (j + 1) * 25 + i + 1, j * 25 + i + 1, j * 25 + i) for j in range(6) for i in range(24)], "lit", np.c_[np.ones(175), 0.72 + 0.1 * hot, 0.40 + 0.2 * hot, 0.7 * hot], smooth=True)
        p.lathe([(0.016, 0.082), (0.017, 0.11)], "chrome", 18, tint=srgb("#b08e48", "chrome"))
    a.lamp("table", (x, y, z - 0.03), 0.20, size=0.035, room="dining")


def unopened(a: Asset) -> None:
    """In the shadow a china cabinet left on the wall: what nobody has opened since November, as high as she can reach."""
    p = a.near
    for x, y, z, yaw, w, d, h, he, she, seed in ((-2.23, 5.14, 0.0, 88, 0.58, 0.46, 0.42, "STUFF", ("TAXES. DO NOT OPEN",), 41), (-2.235, 5.13, 0.424, 92, 0.50, 0.42, 0.36, "SMALL THINGS", ("(LAMPSHADE)",), 43), (-2.25, 5.16, 0.788, 85, 0.38, 0.34, 0.27, "HERS", ("MINE. LEAVE IT",), 47)):
        with at(p, (x, y, z), yaw):
            moving_box(p, w, d, h, he, she, seed)
            if z == 0:
                a.solid_box(-w / 2, -d / 2, w / 2, d / 2)
    with at(p, (0.20, 4.62, 0), -80):  # presents that nobody needs twice, still in their paper
        wedding_paper(p, 0.42, 0.34, 0.26, 7)
        with at(p, (0.02, 0.01, 0.262), 12):
            wedding_paper(p, 0.30, 0.24, 0.16, 8, base="#d2d6d6")
        a.solid_box(-0.21, -0.17, 0.21, 0.17, 0.46)


def bare_rod(p: Mesh) -> None:
    """At the window the old couple's rod, seven rings on it, and no curtain."""
    h = HOLES["w_dining"]
    with on(p, "N", (h.a + h.b) / 2, Y1):
        w, z = 0.68, 2.20
        brass = srgb("#a98d4e", "chrome")
        p.tube([(-w, -0.07, z), (w, -0.07, z)], 0.0095, "chrome", 16, brass)
        for s in (-1, 1):
            with at(p, (s * w, -0.07, z), roll=90 * s):
                p.lathe(rounded([(0.0095, 0), (0.016, 0.004), (0.009, 0.012), (0.018, 0.024), (0.020, 0.034), (0.012, 0.046), (0.0005, 0.050)], 2), "chrome", 18, tint=brass)
            p.tube(bend([(s * (w - 0.05), 0, z - 0.03), (s * (w - 0.05), -0.04, z - 0.028), (s * (w - 0.05), -0.07, z - 0.012)], 3), 0.0052, "chrome", 10, brass)
        for i, x in enumerate((-0.60, -0.572, -0.545, -0.522, -0.31, 0.18, 0.585)):
            t = np.linspace(0, 2 * math.pi, 15)
            tip = 0.10 * math.sin(i * 2.7)
            p.tube(np.c_[x + tip * 0.016 * np.sin(t), -0.07 + 0.0165 * np.cos(t), z - 0.0068 + 0.0165 * np.sin(t)], 0.0021, "chrome", 5, brass, caps=False)


def dining(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    table(a)
    bedsheet(p)
    supper(a, TOP + 0.0055)
    thanks(p)
    seats(a)
    let_down(a)
    unopened(a)
    bare_rod(p)
    woven(p, first)


__all__ = ["IRON", "blob", "cutlery", "dining", "kitchen"]
