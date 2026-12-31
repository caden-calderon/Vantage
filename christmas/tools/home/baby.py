"""The baby's room, the dimmest of the house and the tenderest. He is ten months old, and was here a moment ago. World axes of the plan, floor at 0."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from borrow import borrow, put
from forms import bend, flattened, loops, oblong, raise_
from girl import (
    body,
    bulk,
    cel,
    front,
    garment,
    give,
    in_sight,
    knob,
    lay,
    limp,
    lump,
    mattress,
    pleated,
    pressed,
    seen_only,
    shelved,
    show,
    sleeve,
    sticky,
    wired,
)
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import woven
from plush import rabbit
from small import cable, ink, write
from things import (
    at,
    ball,
    dim,
    disc,
    glow,
    quad,
    rod,
    stocking,
)
from walls import on, outlet

COT: Tint = (0.47, 0.44, 0.38, 0)
CHEST: Tint = srgb("#7f9a90")
CURTAIN = srgb("#b4bfa0", "curtain")
SHEET: Tint = (0.54, 0.525, 0.47, 0)
CX, CY = -8.43, 6.08
"""Middle of the cot; its long way runs along y."""


def cot(a: Asset) -> None:
    """With bars, seen from its near side: length along x, the room at -y. The near side is let down a hand's breadth, as one does to lift him out."""
    p = a.near
    w, d, h = 1.26, 0.66, 0.98
    turned = lambda x, y, z0, z1: p.tube([(x, y, z0), (x, y, (z0 + z1) / 2), (x, y, z1)], [0.0065, 0.0095, 0.0065], "trim", 7, COT, caps=False)
    for s in (-1, 1):  # ends: posts, an arched rail, bars
        x = s * w / 2
        for y in (-d / 2, d / 2):
            p.lathe([(0.015, 0), (0.0185, 0.02), (0.0205, 0.3), (0.0215, h - 0.058), (0.0200, h - 0.046), (0.0120, h - 0.038), (0.0130, h - 0.030), (0.0205, h - 0.020), (0.0245, h - 0.004), (0.0225, h + 0.010), (0.0140, h + 0.020), (0.0004, h + 0.0235)], "trim", 18, (x, y, 0), COT)
        t = np.linspace(-1, 1, 11)
        p.tube([(x, q * d / 2, h - 0.1 + 0.07 * math.cos(q * math.pi / 2)) for q in t], 0.018, "trim", 10, COT, caps=False)
        p.box((x - 0.013, -d / 2, 0.26), (x + 0.013, d / 2, 0.31), "trim", COT, skip="fk")
        for i in range(5):
            y = -d / 2 + d * (i + 1) / 6
            turned(x, y, 0.3, h - 0.1 + 0.07 * math.cos(y / d * math.pi))
    for y, up in ((d / 2, h - 0.1), (-d / 2, h - 0.24)):
        for z in (up - 0.6, up):
            if z == up:
                p.bevel_box((-w / 2 + 0.02, y - 0.014, z), (w / 2 - 0.02, y + 0.014, z + 0.04), 0.009, "trim", COT)
            else:
                p.box((-w / 2 + 0.02, y - 0.014, z), (w / 2 - 0.02, y + 0.014, z + 0.04), "trim", COT, skip="lr")
        for i in range(11):
            turned(-w / 2 + w * (i + 1) / 12, y, up - 0.565, up + 0.003)
    for x in (-0.2, 0.17, 0.31):  # where he has been at the paint with his new teeth
        p.poly([(x + r * math.cos(q) * 1.6, -d / 2 - 0.0095 - 0.0004, h - 0.2035 + r * 0.55 * math.sin(q)) for r, q in zip((0.009, 0.008, 0.0095, 0.007, 0.006, 0.0085, 0.009, 0.0065, 0.008, 0.0095, 0.006, 0.0075), np.arange(12) * 0.5236, strict=True)], "oak", (0.72, 0.68, 0.6, 0))
    # Mattress, a sheet stretched over it
    m = mattress(d - 0.03, w - 0.02, 0.32, 0.435, SHEET)
    with at(p, (-w / 2 + 0.01, 0, 0), 90):
        give(p, m, lambda c: c[2] > 0.39)
    # Bumper: a quilted band round the inside, tied to the bars with bows
    pale, dots = srgb("#c8d0b8", "cloth_plain"), srgb("#b8c4a4", "cloth_plain")
    x, y = w / 2 - 0.03, d / 2 - 0.03
    ways = (((-x, y), (x, y), 10), ((x, y), (x, -y), 5), ((x, -y), (-x, -y), 10), ((-x, -y), (-x, y), 5))
    for (ax, ay), (bx, by), n in ways:
        long, yaw = math.hypot(bx - ax, by - ay), math.degrees(math.atan2(by - ay, bx - ax))
        with at(p, (ax, ay, 0.425), yaw):
            for side in (1, -1):
                def band(u: np.ndarray, v: np.ndarray, side: int = side, n: int = n, long: float = long) -> np.ndarray:
                    fat = 0.017 * np.abs(np.sin(u * n * math.pi)) ** 0.5 * np.sin(v * math.pi) ** 0.5 + 0.002
                    sag = 0.012 * np.sin(u * n / 2.5 * math.pi) ** 2
                    return np.c_[(u if side > 0 else 1 - u) * long, -side * fat, v * 0.2 - sag * v]
                p.grid(band, n * 4, 3, "cloth_plain", pale if side > 0 else dots)
            p.tube([(0.01, 0, 0.198), (long / 2, 0, 0.19), (long - 0.01, 0, 0.198)], 0.0045, "cloth_plain", 4, srgb("#8aa0a8", "cloth_plain"), caps=False)
        for u in (0.03, 0.5) if n == 10 else ():
            with at(p, (ax + (bx - ax) * u, ay + (by - ay) * u, 0.6), yaw):
                for s in (-1, 1):
                    p.tube([(0, 0.05, 0), (s * 0.022, 0.056, 0.012), (s * 0.026, 0.056, -0.008), (0, 0.052, 0)], 0.0022, "cloth_plain", 3, srgb("#8aa0a8", "cloth_plain"), caps=False)
                    p.tube([(0, 0.052, 0), (s * 0.012, 0.057, -0.05)], 0.0022, "cloth_plain", 3, srgb("#8aa0a8", "cloth_plain"), caps=False)
    a.solid_box(-w / 2 - 0.03, -d / 2 - 0.03, w / 2 + 0.03, d / 2 + 0.03, 1.0)


def crescent(p: Mesh, r: float, thick: float, mat: str, tint: Tint, back: Tint | None = None, n: int = 23) -> None:
    """A moon on the wane, upright, its hollow to the right: middle at the origin, front at y -thick."""
    t = np.linspace(0.96, 2 * math.pi - 0.96, n)
    out = np.c_[r * np.cos(t), r * np.sin(t)]
    s = np.linspace(1.63, 2 * math.pi - 1.63, n)  # a second circle through the same two horns
    hollow = np.c_[r * (0.62 + 0.82 * np.cos(s)), r * 0.82 * np.sin(s)]
    hollow[[0, -1]] = out[[0, -1]]
    mid = (out + hollow) / 2
    ring = lambda q, y: np.c_[q[:, 0], np.full(n, y), q[:, 1]]
    v = np.vstack([ring(out, -thick * 0.25), ring(mid, -thick), ring(hollow, -thick * 0.25), ring(out, 0), ring(hollow, 0)])
    f = [(k * n + i + 1, k * n + i, (k + 1) * n + i, (k + 1) * n + i + 1) for k in (0, 1) for i in range(n - 1)]
    if mat == "lit":  # the little bulb stands behind its belly: hot there, dim and redder at the horns and rims
        near = np.exp(-(((v[:, 0] + 0.62 * r) / (0.7 * r)) ** 2) - ((v[:, 2] / (0.62 * r)) ** 2)) * np.where(np.arange(len(v)) // n == 1, 1.0, 0.5)
        tint = np.c_[np.tile(tint[:3], (len(v), 1)) * np.c_[near * 0 + 1, 0.6 + 0.4 * near, 0.4 + 0.6 * near], tint[3] * (0.12 + 0.88 * near)]
    p.add(v, [q[::-1] for q in f], mat, tint, smooth=True)
    p.add(v, [q for i in range(n - 1) for q in ((i, i + 1, 3 * n + i + 1, 3 * n + i), (2 * n + i + 1, 2 * n + i, 4 * n + i, 4 * n + i + 1), (3 * n + i, 3 * n + i + 1, 4 * n + i + 1, 4 * n + i))], mat, back or dim(tint, 0.8))


def felt(p: Mesh, outline: np.ndarray, tint: Tint, thread: Tint, fat: float = 0.012, every: int = 1) -> None:
    """Two pieces of felt cut alike, a little wadding between them, sewn together over the edge by hand in a thick thread. outline (n, 2): x and z, counterclockwise from the front (-y); the same from behind."""
    o, n = np.asarray(outline, float), len(outline)
    mid = o.mean(0)
    for s in (-1, 1):
        v = np.vstack([np.c_[mid + (o - mid) * k, np.full(n, y)][:, [0, 2, 1]] for k, y in ((1.0, 0.0012 * s), (0.66, fat * s))])
        f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in (0,) for i in range(n)] + [tuple(range(n, 2 * n))]
        p.add(v, f if s < 0 else [q[::-1] for q in f], "wool", tint, v[:, [0, 2]], smooth=True)
        for i in range(0, n, every):  # its stitches, each over the rim
            a, b = o[i], o[(i + 1) % n]
            c, t = (a + b) / 2, (b - a) / max(np.linalg.norm(b - a), 1e-9) * 0.0012
            e = c + (mid - c) * 0.2
            y = s * (fat * 0.42 + 0.0012)
            q = [(c[0] - t[0], s * 0.0024, c[1] - t[1]), (c[0] + t[0], s * 0.0024, c[1] + t[1]), (e[0] + t[0], y, e[1] + t[1]), (e[0] - t[0], y, e[1] - t[1])]
            p.poly(q if s < 0 else q[::-1], "wool", thread)


def sheep(p: Mesh, seed: int = 0) -> None:
    """Cut out of felt and stuffed, a thread out of its back; it looks to -x."""
    wool, dark, thread = (0.86, 0.83, 0.75, 0), srgb("#3a3438", "wool"), srgb("#8a5a4a", "wool")
    for x in (-0.026, -0.012, 0.018, 0.031):
        p.tube([(x, 0.004 * (-1) ** round(x * 999), -0.018), (x * 1.1, 0.006 * (-1) ** round(x * 999), -0.054)], [0.0055, 0.005], "wool", 7, dark)
    t = np.arange(24) / 24 * 2 * math.pi
    r = 1 + 0.045 * np.cos(t * 8 + seed)
    felt(p, np.c_[0.048 * r * np.cos(t), 0.033 * r * np.sin(t)], wool, thread, 0.017, 2)
    head = np.array(bend([(-0.036, 0.0), (-0.034, 0.024), (-0.046, 0.034), (-0.062, 0.024), (-0.071, 0.004), (-0.062, -0.008), (-0.048, -0.01), (-0.036, 0.0)], 2))[:-1][::-1]
    with at(p, (0, 0, 0.004), scale=(1, 1.55, 1)):
        felt(p, head, dark, dim(dark, 2.2), 0.012, 3)
    for s in (-1, 1):
        ear = [(-0.043, s * 0.014, 0.034), (-0.036, s * 0.032, 0.022), (-0.045, s * 0.031, 0.016), (-0.05, s * 0.016, 0.026)]
        p.poly(ear[::s], "wool", dark)
        p.poly([(x, y, z - 0.0006) for x, y, z in ear[::-s]], "wool", dark)
        p.poly([(-0.06 + 0.0028 * math.cos(q), s * 0.0186, 0.018 + 0.0028 * math.sin(q)) for q in np.arange(5) * 1.257][::-s], "plastic", (0.9, 0.88, 0.8, 0))


def mobile(p: Mesh, x: float, y: float) -> None:
    """Two crossed sticks from a hook in the ceiling; a moon, a star, three sheep, all of felt. It hangs a little askew, one side being heavier."""
    z, thread = 1.86, srgb("#c8c0ac", "plastic")
    line = lambda u, v: p.tube([u, (np.asarray(u) + v) / 2 + (0.002, 0.001, 0), v], 0.0006, "plastic", 3, thread, caps=False)
    line((x, y, CEIL - 0.03), (x, y, z))
    p.lathe([(0.012, 0.0), (0.011, -0.004), (0.003, -0.005)][::-1], "chrome", 7, (x, y, CEIL))
    p.tube([(x, y, CEIL), (x, y, CEIL - 0.016), (x + 0.007, y, CEIL - 0.024), (x, y, CEIL - 0.031), (x - 0.006, y, CEIL - 0.024)], 0.0016, "chrome", 4, caps=False)
    ends = []
    for k, (yaw, tip) in enumerate(((28, 0.018), (118, -0.012))):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        u, v = np.array([x - 0.24 * c, y - 0.24 * s, z - tip + 0.009 * k]), np.array([x + 0.24 * c, y + 0.24 * s, z + tip + 0.009 * k])
        p.tube([u, (u + v) / 2, v], [0.0045, 0.0058, 0.0045], "oak", 6, (0.7, 0.6, 0.48, 0))
        ends += [(u + (v - u) * 0.03, yaw), (u + (v - u) * 0.97, yaw + 180)]
    for t in (0.5, 2.1):  # wound round where they cross
        p.tube([(x - 0.009 * math.cos(t), y - 0.009 * math.sin(t), z + 0.013), (x, y, z + 0.0165), (x + 0.009 * math.cos(t), y + 0.009 * math.sin(t), z - 0.004)], 0.0016, "wool", 3, srgb("#a83a38", "wool"), caps=False)
    for k, ((q, yaw), drop) in enumerate(zip(ends, (0.17, 0.24, 0.21, 0.19), strict=True)):
        c = q - (0, 0, drop)
        p.tube([q + (0, 0, 0.0055), q - (0, 0, 0.007)], 0.0066, "plastic", 5, thread, caps=False)  # the knot round the stick
        line(q, c + (0, 0, 0.032))
        with at(p, c, yaw + 74 + 9 * k if k < 3 else -38, roll=(3, -4, 2, 5)[k]):
            if k < 3:
                sheep(p, k)
            else:
                t = np.arange(10) / 10 * 2 * math.pi + math.pi / 2
                r = np.where(np.arange(10) % 2, 0.019, 0.038)
                felt(p, np.c_[r * np.cos(t), r * np.sin(t)], srgb("#d8b040", "wool"), srgb("#8a4a2c", "wool"), 0.012)
    line((x, y, z), (x, y, z - 0.2))
    with at(p, (x, y, z - 0.262), 36):  # the moon in the middle, both sides stuffed
        for yaw in (0, 180):
            with at(p, yaw=yaw, scale=(1 if yaw == 0 else -1, 1, 1)):
                crescent(p, 0.066, 0.016, "wool", srgb("#e0cf90", "wool"))
                for t in np.linspace(1.15, 2 * math.pi - 1.15, 11):
                    c, s = math.cos(t), math.sin(t)
                    a, b = np.array([0.0655 * c, 0.0655 * s]), np.array([0.057 * c, 0.057 * s])
                    e = np.array([-s, c]) * 0.0011
                    p.poly([(a[0] - e[0], -0.0052, a[1] - e[1]), (b[0] - e[0], -0.0115, b[1] - e[1]), (b[0] + e[0], -0.0115, b[1] + e[1]), (a[0] + e[0], -0.0052, a[1] + e[1])], "wool", srgb("#8a6a34", "wool"))


def in_the_cot(p: Mesh) -> None:
    """In its frame. The blanket is thrown back to the foot, and he has left his rabbit."""
    pale, edge = srgb("#a8c0c4", "wool"), srgb("#e4dcc4", "wool")
    m = Mesh()
    with at(m, (-0.62, 0, 0), 90):
        give(m, mattress(0.63, 1.24, 0.32, 0.435))
    under, rest = lay(lambda u, v: np.c_[0.10 + 0.50 * v + 0.02 * u, 0.27 - 0.56 * u, 0.455 + 0.012 * np.sin(u * 9 + v * 6)], 10, 9, bulk(m), 1.04, seconds=1.3, stiff=0.2, rub=0.75, thick=0.008, seed=2)
    low, lip = body(under), under[0, ::-1]
    show(p, under, rest, "wool", dim(pale, 0.9), thick=0.009, back=False)
    # Folded over itself: up round its fold, and back toward the foot
    over = lambda u, v: np.stack([np.interp(u, np.linspace(0, 1, len(lip)), lip[:, k]) for k in range(3)], -1) + np.c_[-0.028 * np.sin(np.clip((1 - v) * 7, 0, 1) * math.pi) + 0.36 * np.clip(1 - v - 0.1, 0, 1) * (1 + 0.25 * u), 0.03 * (1 - v) * np.sin(u * 5), 0.05 * np.clip((1 - v) * 7, 0, 1) + 0.006]
    x, rest = lay(over, 10, 8, bulk(m, low), 1.1, lambda u, v: v > 1 - 1e-6, seconds=1.4, stiff=0.2, rub=0.75, thick=0.01, seed=6)
    show(p, x, rest, "wool", hue=lambda i, j: edge if j == 0 or i in (0, 9) else pale, thick=0.01, back=False)
    with at(p, (-0.30, 0.05, 0.4365), 118):  # on his back, one ear made anew
        rabbit(p, srgb("#b8a48c", "wool"), 0.62, pose="lie", worn=0.8, seed=2, fine=1, late=srgb("#8aa0a8", "cloth_plain"))


def night_light(a: Asset) -> None:
    """Plugged in low on the wall, by the socket at the cot's head: a moon asleep."""
    p = a.near
    with on(p, "W", -8.82, 5.2, 0.322):
        p.bevel_box((-0.017, -0.03, -0.026), (0.017, -0.006, 0.026), 0.005, "plastic", srgb("#cfc4a4", "plastic"))
        with at(p, (0, -0.032, 0.004), roll=-14):
            crescent(p, 0.074, 0.018, "lit", glow("#ffa040", 3.2), glow("#ff9030", 1.4))
            q = np.linspace(0.3, 2.84, 9)  # one shut eye
            p.tube([(-0.043 + 0.0125 * math.cos(t), -0.0192, 0.016 - 0.009 * math.sin(t)) for t in q], 0.0016, "paint", 5, srgb("#7a4a1c"), caps=False)
        a.lamp("figure", (0.02, -0.42, 0.2), 0.13, (1, 0.44, 0.27), 0.04, "baby")
    with on(p, "W", -8.82, 5.05, 0.94):  # over it a bracket for the monitor, its flex to the same socket
        p.bevel_box((-0.085, -0.115, -0.016), (0.085, 0, 0), 0.005, "trim", COT)
        p.box((-0.008, -0.08, -0.08), (0.008, 0, -0.016), "trim", COT, skip="kt")
        shell = srgb("#c8c4b4", "plastic")
        with at(p, (0.0, -0.055, 0), 14):
            p.bevel_box((-0.038, -0.026, 0), (0.038, 0.026, 0.115), 0.011, "plastic", shell)
            for k in range(4):
                quad(p, -0.02, 0.028 + 0.009 * k, 0.02, 0.032 + 0.009 * k, "plastic", srgb("#3a3a3c", "plastic"), -0.0265)
            quad(p, -0.02, 0.083, -0.0115, 0.0915, "lit", glow("#ff1c0c", 4), -0.0268)
            p.tube([(0.024, 0.008, 0.11), (0.027, 0.01, 0.235)], [0.0045, 0.0032], "rubber", 5)
        cable(p, [(0.03, -0.02, 0.02), (0.075, -0.012, -0.1), (0.09, -0.01, -0.35), (0.148, -0.012, -0.56), (0.15, -0.014, -0.655)], 0.0022, srgb("#c8c4b4", "plastic"), 3, 3)


def changing(p: Mesh) -> None:
    """The half-done thing, on top of the chest, back at y 0: his sleepsuit laid out, two pins open, the clean nappies beside it."""
    with at(p, (-0.115, -0.235, 0.84)):
        mat_ = srgb("#4c6a80", "plastic")
        rise = lambda x: 0.040 * float(np.clip((abs(x) - 0.215) / 0.075, 0, 1)) ** 2 * (3 - 2 * float(np.clip((abs(x) - 0.215) / 0.075, 0, 1)))
        us = np.array([-0.3, -0.297, -0.292, -0.280, -0.268, -0.257, -0.246, -0.234, -0.222, -0.15, 0.15, 0.222, 0.234, 0.246, 0.257, 0.268, 0.280, 0.292, 0.297, 0.3])
        vs = np.array([-0.206, -0.196, 0.0, 0.196, 0.206])
        up = np.array([[(x * (1 - 0.01 * (abs(y) > 0.2)), y, (0.012 + rise(x)) * (0.45 if abs(x) > 0.299 or abs(y) > 0.2 else 1.0)) for x in us] for y in vs])
        show(p, up, up[..., :2], "plastic", mat_, thick=0.002, back=False)
        for i, (u, v) in enumerate(((-0.17, 0.12), (-0.13, -0.15), (0.12, 0.16), (0.19, -0.14), (-0.2, -0.05), (0.2, 0.09))):  # ducks once, washed off by now
            p.poly([(u + 0.016 * (1 + 0.16 * math.sin(3 * t + i)) * math.cos(t), v + 0.012 * (1 + 0.12 * math.sin(2 * t + i)) * math.sin(t), 0.0135) for t in np.arange(16) / 16 * 2 * math.pi], "plastic", srgb("#c8b878" if i % 2 else "#8aa0a8", "plastic"))
        # His sleepsuit spread out for him, undone down the front, one arm up; a folded nappy lies in it already
        k, cream, blue, rib = 0.84, srgb("#cfc6ac", "cloth_plain"), srgb("#7f98a4", "cloth_plain"), srgb("#e4dcc4", "trim")
        with at(p, (-0.06, -0.012, 0), 96, scale=k):
            c, s_ = math.cos(math.radians(96)), math.sin(math.radians(96))
            ground = lambda x, y: (0.0135 + rise(-0.06 + k * (x * c - y * s_))) / k
            stripe = lambda i, j: blue if j % 3 == 1 else cream
            for s in (-1, 1):
                leg = ((s * 0.045, -0.1, 0.052), (s * 0.062, -0.18, 0.05), (s * (0.075 + 0.02 * (s > 0)), -0.265, 0.042), (s * (0.075 + 0.05 * (s > 0)), -0.325, 0.036))
                limp(p, leg, 0.013, "cloth_plain", stripe, ground, across=5, fine=3, seed=s + 2)
                x, y = leg[3][:2]
                limp(p, ((x - s * 0.004, y + 0.012, 0.032), (x + s * 0.006, y - 0.02, 0.034), (x + s * 0.018, y - 0.055, 0.03), (x + s * 0.024, y - 0.072, 0.016)), 0.015, "cloth_plain", blue, ground, seed=s + 5)
            for way in (((0.06, 0.15, 0.036), (0.125, 0.115, 0.037), (0.17, 0.05, 0.033), (0.185, 0.012, 0.028)), ((-0.06, 0.15, 0.036), (-0.12, 0.15, 0.037), (-0.178, 0.175, 0.033), (-0.198, 0.215, 0.028))):
                limp(p, way, 0.013, "cloth_plain", stripe, ground, across=5, fine=4, seed=4)
                (x0, y0, _), (x1, y1, _) = way[-2:]
                d = np.array([x1 - x0, y1 - y0]) / math.hypot(x1 - x0, y1 - y0) * 0.022
                limp(p, ((x1 - d[0] * 0.3, y1 - d[1] * 0.3, 0.023), (x1 + d[0], y1 + d[1], 0.022)), 0.014, "trim", rib, ground, seed=6)
            lies = limp(p, ((0, 0.192, 0.05), (0, 0.172, 0.098), (0, 0.1, 0.105), (0, 0.0, 0.1), (0, -0.08, 0.104), (0, -0.135, 0.08)), 0.02, "cloth_plain", stripe, ground, across=8, fine=3, seed=1)
            top = lambda x, y: float(lies[int(np.argmin(np.abs(lies[:, 4, 1] - y)))][int(np.argmin(np.abs(lies[0, :, 0] / 0.05 * 0.1 - x)))][2])
            p.tube([(0.05 * math.sin(q), 0.178 - 0.032 * math.cos(q) * (abs(q) < 1.4), top(0, 0.17) + 0.001) for q in np.linspace(-1.5, 1.5, 9)], 0.006, "trim", 6, rib, caps=False)  # its neck, ribbed
            ys = np.linspace(0.145, -0.125, 17)
            hs = np.array([top(0.0, y) for y in ys])
            hs = np.maximum(hs, np.convolve(np.pad(hs, 1, "edge"), (0.25, 0.5, 0.25), "valid"))
            band = [(0.012 + 0.003 * math.sin(y * 22), y, z_ + 0.0025) for y, z_ in zip(ys, hs, strict=True)]
            for (x0, y0, z0), (x1, y1, z1) in pairwise(band):  # what the poppers sit on
                p.poly([(x1 - 0.011, y1, z1), (x1 + 0.011, y1, z1), (x0 + 0.011, y0, z0), (x0 - 0.011, y0, z0)], "trim", rib)
            for x, y, z in band[1::3]:
                p.lathe([(0.0052, 0), (0.0048, 0.0018), (0.0004, 0.0026)], "chrome", 8, (x, y, z), tint=(0.5, 0.5, 0.5, 0))
        for x, y, yaw, open_ in ((0.252, -0.165, 78, 24), (0.236, -0.18, 64, 30)):  # two pins, open, a yellow head on each
            with at(p, (x, y, 0.0165 + rise(x)), yaw):
                p.tube([(-0.024, 0, 0), (0.026, 0, 0), (0.031, 0.003, 0), (0.029, 0.0065, 0)], 0.0011, "chrome", 4, caps=False)
                c, s = math.cos(math.radians(open_)), math.sin(math.radians(open_))
                p.tube([(0.029, 0.0065, 0), (0.029 - 0.052 * c, 0.0065 + 0.052 * s, 0.002)], [0.0011, 0.0003], "chrome", 4, caps=False)
                p.bevel_box((-0.036, -0.005, -0.004), (-0.021, 0.009, 0.005), 0.003, "plastic", srgb("#d8b030", "plastic"))
    for k in range(4):  # nappies of towelling, folded in four, one hem at the front
        with at(p, (0.315 + 0.004 * math.sin(k * 2.2), -0.135, 0.8405 + 0.0285 * k), 3 * math.sin(k * 1.9) + 180 * (k % 2)):
            pressed(p, 0.17, 0.21, 3, 0.0094, "trim", dim((0.64, 0.62, 0.58, 0), 1 - 0.08 * (k % 2)), seed=k + 1, ny=4, wob=0.002, droop=0.003)
    with at(p, (0.275, -0.36, 0.84)):  # powder, its lid off, a little spilled
        p.lathe([(0.026, 0), (0.028, 0.004), (0.028, 0.115), (0.027, 0.121), (0.021, 0.128), (0.0195, 0.1405), (0.0175, 0.143), (0.0004, 0.143)], "plastic", 20, tint=srgb("#d8c4b8", "plastic"))
        p.lathe([(0.0284, 0.035), (0.0284, 0.08)], "paper", 20, tint=ink("#7a9ab0"))
    p.poly([(0.335 + 0.02 * math.cos(t) * k, -0.39 + 0.014 * math.sin(t) * k, 0.8408) for t, k in zip(np.arange(8) * 0.785, (1, 0.7, 1.2, 0.8, 1, 0.6, 1.1, 0.8), strict=True)], "wool", (0.95, 0.94, 0.92, 0))
    for x, y, yaw in ((0.345, -0.325, 28), (0.372, -0.362, 41)):  # socks no longer than a thumb
        with at(p, (x, y, 0.841), yaw):
            hue = srgb("#c86a5a", "wool")
            p.tube([(0, 0.032, 0.008), (0, -0.004, 0.009), (0.006, -0.03, 0.008)], [0.0125, 0.0125, 0.0085], "wool", 6, hue)
            p.tube([(0, 0.03, 0.008), (0, 0.042, 0.008)], 0.0138, "wool", 6, (0.86, 0.82, 0.74, 0))


def snowsuit(p: Mesh) -> None:
    """On a peg over the chest, back to a wall at y 0, hung from the origin by the loop in its hood, flat and empty, his mittens on their cord: he would have needed it."""
    dye, fur, knit = srgb("#c89a3c", "cloth_plain"), (0.84, 0.8, 0.72, 0), srgb("#7a4a2c", "wool")
    p.bevel_box((-0.03, -0.016, -0.03), (0.03, 0, 0.03), 0.006, "trim", COT)
    p.tube([(0, -0.014, 0), (0, -0.04, 0.002), (0, -0.05, 0.012)], [0.006, 0.006, 0.006], "trim", 8, COT)
    ball(p, (0, -0.0525, 0.016), 0.0095, "trim", COT, 9, 5)
    p.tube([(-0.012, -0.036, -0.052), (-0.007, -0.043, -0.008), (0, -0.044, 0.0095), (0.007, -0.043, -0.008), (0.012, -0.036, -0.052)], 0.002, "cloth_plain", 4, dim(dye, 0.6), caps=False)
    # The hood has sunk in on itself: a flat pouch, its trimming a slack loop in front
    garment(p, ((-0.036, 0.03, 0.01, 0, -0.028), (-0.05, 0.062, 0.018, 0.002, -0.03), (-0.08, 0.078, 0.024, 0.004, -0.033), (-0.115, 0.07, 0.026, 0.004, -0.035), (-0.135, 0.055, 0.024, 0, -0.035)), "cloth_plain", dim(dye, 0.92), n=16, seed=4, wall=-0.003, neck=False)
    p.tube([(0.052 * math.sin(q), -0.062 + 0.004 * math.cos(q * 3), -0.092 + 0.032 * math.cos(q) - 0.006 * math.cos(q * 2)) for q in np.linspace(0, 2 * math.pi, 17)], np.where(np.arange(17) % 2, 0.0125, 0.0098), "wool", 9, fur, caps=False)
    p.poly([(0.045 * math.sin(q), -0.0625, -0.092 + 0.024 * math.cos(q)) for q in np.arange(10) * -0.6283], "cloth_plain", dim(dye, 0.2))
    # Quilted in bands as broad as two fingers, the wadding standing out between the seams
    seam, puff_ = 0.041, 0.0062
    plump_ = lambda z: np.abs(np.sin((np.asarray(z) + 0.118) / seam * math.pi)) ** 0.55 * puff_
    zs = -0.118 - np.arange(0, 0.2701, seam / 4)
    out = np.array(((-0.118, 0.056, 0.018, 0.0), (-0.128, 0.094, 0.022, 0.001), (-0.155, 0.122, 0.027, 0.002), (-0.21, 0.124, 0.029, 0.003), (-0.27, 0.120, 0.028, 0.004), (-0.33, 0.118, 0.028, 0.004), (-0.40, 0.116, 0.027, 0.003)))
    rows = [(z, *(float(np.interp(-z, -out[:, 0], out[:, c])) + float(plump_(z)) * (c < 3) for c in (1, 2, 3)), -0.038) for z in zs]
    skin = garment(p, rows, "cloth_plain", dye, n=20, fine=1, seed=2, drapes=4, wall=-0.003, tone=lambda i, j: dim(dye, 0.84 if j % 4 in (0, 3) else 1.04))
    for s in (-1, 1):
        for way, thick in ((((s * 0.082, -0.036, -0.146, 0.024), (s * 0.126, -0.036, -0.172, 0.038), (s * 0.157, -0.036, -0.25, 0.036), (s * 0.163, -0.040, -0.348, 0.030)), 0.60), (((s * 0.057, -0.030, -0.368, 0.036), (s * 0.062, -0.035, -0.41, 0.047), (s * 0.067, -0.037, -0.5, 0.045), (s * 0.069, -0.036, -0.588, 0.036)), 0.56)):
            q = np.array(bend(way, 8))
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]
            at_ = np.arange(0, run[-1], seam / 4)
            q = np.stack([np.interp(at_, run, q[:, c]) for c in range(4)], -1)
            q[:, 3] += np.abs(np.sin(at_ / seam * math.pi)) ** 0.55 * puff_
            sleeve(p, q[:, :3], q[:, 3], "cloth_plain", dye, 3 + s, 9, 1, thick)
        sleeve(p, [(s * 0.163, -0.04, -0.338), (s * 0.163, -0.041, -0.378)], [0.027, 0.025], "wool", knit, 0, 11, 2, 0.6, shut=True)
        sleeve(p, [(s * 0.069, -0.036, -0.578), (s * 0.069, -0.036, -0.618)], [0.033, 0.031], "wool", knit, 0, 12, 2, 0.6, shut=True)
        # Mittens, hanging out of the sleeves on the cord that runs through both
        x, z = s * 0.166, -0.455 - 0.018 * (s > 0)
        p.tube([(x - s * 0.002, -0.04, -0.365), (x, -0.04, z + 0.045)], 0.0018, "wool", 4, fur, caps=False)
        with at(p, (x, -0.036, z), 14 * s):
            lump(p, (0, 0, 0), (0.024, 0.011, 0.038), srgb("#a83a38", "wool"), 10, 7, seed=s)
            lump(p, (-s * 0.024, 0, 0.006), (0.009, 0.0085, 0.018), srgb("#a83a38", "wool"), 7, 4, roll=-s * 24)
            sleeve(p, [(0, 0, 0.028), (0, 0, 0.048)], [0.018, 0.02], "wool", fur, 0, 9, 1, 0.5)
    front_ = skin[1:, 10] - (0, 0.0030, 0)  # its zip, drawn up all the way but for a hand, on a strip of its own
    front_[:, 1] = np.minimum(front_[:, 1], front_[:, 1].mean() + 0.002)
    flat_ = [front_ + (x, y, 0) for x, y in ((-0.0125, 0.0030), (-0.0110, 0.0008), (0.0110, 0.0008), (0.0125, 0.0030))]
    m = len(front_)
    p.add(np.vstack(flat_), [((c + 1) * m + i, c * m + i, c * m + i + 1, (c + 1) * m + i + 1) for c in range(3) for i in range(m - 1)], "cloth_plain", dim(dye, 0.62), smooth=True)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(front_, axis=0), axis=1))]
    for k in range(int(run[-1] / 0.0052)):  # tooth by tooth
        c = [float(np.interp((k + 0.5) * 0.0052, run, front_[:, e])) for e in range(3)]
        p.box((c[0] - 0.0034, c[1] - 0.0016, c[2] - 0.0016), (c[0] + 0.0034, c[1] + 0.001, c[2] + 0.0016), "chrome", (0.42, 0.42, 0.42, 0), skip="kb")
    c = front_[4]
    p.bevel_box(tuple(c - (0.0050, 0.0052, 0.010)), tuple(c + (0.0050, 0.001, 0.003)), 0.002, "chrome")
    p.bevel_box(tuple(c - (0.0032, 0.0062, 0.030)), tuple(c + (0.0032, -0.0040, -0.008)), 0.0012, "chrome")


def rocking(a: Asset) -> None:
    p = a.near
    with at(p, (-6.70, 6.86, 0), -62), at(p, scale=0.95):  # a blanket in squares, over the seat and one arm
        dyes = [srgb(c, "wool") for c in ("#c8bea4", "#94584c", "#64808a", "#a8884a", "#74825e")]
        hard = Mesh()  # the chair, plain enough to lie on: seat, front edge, leaning back; a finger larger than it is
        with at(hard, (0, -0.36, 0.447), pitch=6.3):
            hard.bevel_box((-0.285, -0.012, -0.07), (0.285, 0.5, 0.006), 0.02, "walnut")
        with at(hard, (0, 0.118, 0.5), pitch=-9.5):
            hard.bevel_box((-0.25, 0.0, -0.04), (0.25, 0.06, 0.5), 0.02, "walnut")
        path = np.array([(0.172, 0.90), (0.145, 0.74), (0.09, 0.545), (0.0, 0.525), (-0.34, 0.487), (-0.402, 0.45), (-0.41, 0.20)])
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        start = lambda u, v: np.c_[-0.24 + 0.44 * u + 0.05 * v, np.interp((1 - v) * run[-1], run, path[:, 0]), np.interp((1 - v) * run[-1], run, path[:, 1])]
        x, rest = lay(start, 11, 20, bulk(hard), 1.05, lambda u, v: v > 0.97, floor=0.0, seconds=1.7, stiff=0.18, rub=0.8, thick=0.01, seed=3)
        show(p, x, rest, "wool", hue=lambda i, j: dyes[0] if i % 3 == 2 or j % 3 == 2 else dyes[1 + (i // 3 + 2 * (j // 3)) % 4], thick=0.01, back=False)
    with on(p, "E", -6.25, 6.40), at(p, (0.0, -0.19, 0.575)):
        with at(p, (0.045, 0.045, 0)):
            p.lathe([(0.044, 0), (0.044, 0.01), (0.035, 0.018), (0.058, 0.052), (0.063, 0.085), (0.05, 0.125), (0.026, 0.158), (0.009, 0.185), (0.008, 0.245)], "glaze", 24, tint=srgb("#c8d0bc", "glaze"))
            for k in (1, -1):  # its shade, from without and within
                p.lathe([(0.118 - 0.0015 * (k < 0), 0.225), (0.072 - 0.0015 * (k < 0), 0.38)][::k], "curtain", 40, tint=(0.5, 0.46, 0.38, 0))
            for z, r_ in ((0.225, 0.1184), (0.38, 0.0724)):  # braid along its rims
                p.lathe([(r_, z - 0.002), (r_ + 0.0012, z), (r_ + 0.0010, z + 0.006), (r_ - 0.0006, z + 0.0075)] if z < 0.3 else [(r_ + 0.0004, z - 0.0055), (r_ + 0.0012, z - 0.004), (r_ + 0.0010, z + 0.001), (r_ - 0.001, z + 0.002)], "cloth_plain", 40, tint=srgb("#a08a5c", "cloth_plain"))
        with at(p, (-0.085, -0.065, 0.001)):  # half of it drunk
            milky = (0.62, 0.60, 0.54, 0)
            body_ = [(0.0255, 0.0), (0.0285, 0.003), (0.0290, 0.010), (0.0290, 0.044), (0.0262, 0.056), (0.0262, 0.074), (0.0290, 0.086), (0.0290, 0.112), (0.0262, 0.122), (0.0225, 0.127), (0.0215, 0.133)]
            p.lathe([(r - 0.0012, z + 0.001) for r, z in body_[:6]], "trim", 20, tint=milky)
            disc(p, (0, 0, body_[5][1] + 0.001), body_[5][0] - 0.0012, "trim", dim(milky, 1.1), 20)
            if not p.clear(body_, 20):
                p.lathe(body_[5:], "ice", 20, tint=(0.52, 0.54, 0.54, 0))
            a = np.arange(40) / 40 * 2 * math.pi
            rib = lambda r, z, k=0.0007: np.c_[(r - k * (np.arange(40) % 2)) * np.cos(a), (r - k * (np.arange(40) % 2)) * np.sin(a), np.full(40, z)]
            loops(p, [rib(0.0246, 0.1285), rib(0.0252, 0.130), rib(0.0252, 0.1455), rib(0.0240, 0.1480, 0)], "plastic", srgb("#c8a040", "plastic"), smooth=False)
            p.lathe([(0.0240, 0.1480), (0.0165, 0.1488), (0.0150, 0.1480)], "plastic", 20, tint=srgb("#c8a040", "plastic"))
            p.lathe([(0.0155, 0.1478), (0.0158, 0.1505), (0.0135, 0.1545), (0.0092, 0.1585), (0.0066, 0.1630), (0.0062, 0.1690), (0.0072, 0.1745), (0.0066, 0.1795), (0.0040, 0.1822), (0.0004, 0.1828)], "plastic", 16, tint=srgb("#c0935a", "plastic"))
            for z in (0.024, 0.034, 0.044, 0.088, 0.098, 0.108):  # its marks
                p.poly([(0.0293 * math.sin(q), -0.0293 * math.cos(q), z + e) for q, e in ((-0.12, 0), (0.12, 0), (0.12, 0.0008), (-0.12, 0.0008))], "paper", ink("#8a4a3a"))


def duck(p: Mesh) -> None:
    """Of wood, turned and carved, on four wheels, looking to -x; its string runs off over the carpet."""
    yellow, red, bare = srgb("#c89c30"), srgb("#a83a2c"), (0.7, 0.58, 0.44, 0)
    loops(p, [raise_(oblong(-0.078 + s, -0.033 + s, 0.078 - s, 0.033 - s, 0.016 - s, 4), z) for s, z in ((0.002, 0.020), (0, 0.022), (0, 0.031), (0.0025, 0.0335))], "oak", bare, cap=True)
    for x in (-0.05, 0.05):
        p.tube([(x, -0.047, 0.021), (x, 0.047, 0.021)], 0.0035, "oak", 8, bare)
        for s in (-1, 1):
            with at(p, (x, s * 0.034, 0.021), pitch=-90 * s):
                p.lathe([(0.0186, 0.0), (0.0208, 0.0016), (0.0210, 0.008), (0.0192, 0.0102), (0.0125, 0.0104), (0.0110, 0.0092), (0.0004, 0.0094)], "paint", 24, tint=red)
    t = np.arange(16) / 16 * 2 * math.pi
    #        along, half its breadth, from, to: a ring of the body from its tail to its breast
    st = ((0.092, 0.0025, 0.0985, 0.1030), (0.080, 0.0090, 0.0835, 0.0975), (0.062, 0.0185, 0.0605, 0.0915), (0.036, 0.0262, 0.0410, 0.0915), (0.006, 0.0292, 0.0350, 0.0945), (-0.022, 0.0270, 0.0360, 0.0960), (-0.043, 0.0200, 0.0440, 0.0910), (-0.056, 0.0110, 0.0560, 0.0800), (-0.060, 0.0015, 0.0660, 0.0690))
    q = bend(st, 2)
    loops(p, [np.c_[np.full(16, x), w * np.cos(t), (lo + hi) / 2 + (hi - lo) / 2 * np.sin(t)] for x, w, lo, hi in q], "paint", yellow)
    neck = bend([(-0.026, 0.0, 0.082, 0.0195), (-0.036, 0.0, 0.098, 0.0165), (-0.0415, 0.0, 0.110, 0.0170), (-0.0445, 0.0, 0.121, 0.0218), (-0.046, 0.0, 0.133, 0.0222), (-0.046, 0.0, 0.1445, 0.0150), (-0.0455, 0.0, 0.1485, 0.0020)], 2)
    loops(p, [np.c_[x + r * 1.12 * np.cos(t), r * 0.94 * np.sin(t), z + 0.10 * r * np.cos(t)] for x, _, z, r in neck], "paint", yellow, cap=True)
    bill = bend([(-0.060, 0.0100, 0.0062, 0.1255), (-0.074, 0.0088, 0.0046, 0.1235), (-0.086, 0.0098, 0.0030, 0.1220), (-0.0945, 0.0078, 0.0020, 0.1222), (-0.0975, 0.0012, 0.0006, 0.1224)], 2)
    loops(p, [np.c_[np.full(12, x), w * np.cos(t[:12] * 4 / 3), z + h * np.sin(t[:12] * 4 / 3)] for x, w, h, z in bill][::-1], "paint", srgb("#c86a20"), first=True)
    for s in (-1, 1):
        ball(p, (-0.0580, s * 0.0172, 0.1370), 0.0036, "paint", srgb("#f0ead8"), 10, 5)
        ball(p, (-0.0592, s * 0.0186, 0.1373), 0.0024, "paint", srgb("#18140f"), 8, 4)
        wing = bend([(-0.020, 0.074), (-0.004, 0.086), (0.026, 0.0875), (0.056, 0.0885), (0.040, 0.070), (0.012, 0.058), (-0.012, 0.060), (-0.020, 0.074)], 2)[:-1]
        mid = wing.mean(0)
        side = lambda x, z, off, s=s: (x, s * (float(np.interp(-x, -q[:, 0], q[:, 1])) * math.sqrt(max(0.0, 1 - ((z - float(np.interp(-x, -q[:, 0], (q[:, 2] + q[:, 3]) / 2))) / max(1e-4, float(np.interp(-x, -q[:, 0], (q[:, 3] - q[:, 2]) / 2)))) ** 2)) + off), z)
        rings = [np.array([side(*(mid + (w - mid) * k), off) for w in wing]) for k, off in ((1.0, -0.001), (0.97, 0.0022), (0.75, 0.0036), (0.35, 0.0040))]
        loops(p, [g[:: -s] for g in rings], "paint", [dim(yellow, k) for k in (0.55, 0.8, 0.74, 0.72)], cap=True)
    p.lathe([(0.0022, 0), (0.0022, 0.006)], "chrome", 8, (-0.0772, 0, 0.024))


def brick(p: Mesh, hue: str, letters: str) -> None:
    """Of beech, its faces painted and rubbed at the edges, a letter cut into its top and into two of its sides."""
    p.bevel_box((-0.0225, -0.0225, 0), (0.0225, 0.0225, 0.045), 0.0042, "oak", (0.78, 0.66, 0.5, 0))
    face = lambda g: [(x, -0.0227 - g, z) for x, z in oblong(-0.0172, 0.0053, 0.0172, 0.0397, 0.003, 2)]
    for k, (yaw, up) in enumerate(((0, False), (90, False), (0, True), (180, False), (270, False))):
        with at(p, (0, -0.0225, 0.0225), pitch=-90) if up else at(p, yaw=yaw):
            p.poly(face(0.0), "paint", srgb(hue))
            if k < 3:
                write(p, letters[k], 0, 0.0125, 0.020, (0.9, 0.86, 0.76, 0), -0.0231, 0.17, middle=True)


def on_the_floor(p: Mesh, rng: np.random.Generator) -> None:
    with at(p, (-7.63, 5.62, 0.0150), 152):
        duck(p)
        end = cable(p, [(-0.077, 0, 0.0285), (-0.094, 0.006, 0.0190), (-0.118, 0.018, 0.0045), (-0.150, 0.022, 0.0022), (-0.2, -0.040, 0.0022), (-0.27, 0.030, 0.0022), (-0.33, 0.010, 0.0022), (-0.36, 0.0, 0.0022)], 0.0013, srgb("#c8bca0", "wool"), 5, 3, "wool")[-1]
        with at(p, tuple(end + (-0.008, -0.002, 0.0095))):
            p.lathe([(0.0014, -0.0118), (0.0075, -0.0096), (0.0112, -0.004), (0.0118, 0.0), (0.0112, 0.004), (0.0075, 0.0096), (0.0014, 0.0118)], "paint", 18, tint=srgb("#3a6a8a"))
    for x, y, z, yaw, hue, letters in ((-7.27, 6.19, 0.0150, 12, "#a83a34", "BOA"), (-7.215, 6.17, 0.0150, -9, "#3a6a8a", "KTM"), (-7.245, 6.182, 0.0602, 24, "#c8a030", "ESC"), (-7.36, 6.02, 0.0150, 48, "#4a7a5a", "HAU")):
        with at(p, (x, y, z), yaw):
            brick(p, hue, letters)
    with at(p, (-7.72, 6.12, 0.0152), -58):  # a book as wide as he can hold, open at the moon, of board as thick as a biscuit
        for s in (-1, 1):
            rise = lambda u: 0.0145 * np.sin(np.clip(u * 1.25 + 0.10, 0, 1) * math.pi) ** 0.8 * (1 - u) + 0.0052
            us = np.array([0, 0.05, 0.13, 0.25, 0.42, 0.62, 0.82, 0.96, 1.0])
            p.poly([(x * 0.136, y, 0.0006) for x, y in ((0, -0.104), (s, -0.104), (s, 0.104), (0, 0.104))][::s], "paper", ink("#8a3a34"))
            p.box((min(0, s * 0.136), -0.104, 0.0), (max(0, s * 0.136), 0.104, 0.0022), "paper", ink("#8a3a34"), skip="b")
            top = np.array([(s * 0.13 * u, y, float(rise(u))) for y in (-0.1, 0.1) for u in us])
            hue = ink("#30447a" if s < 0 else "#e0d8c0")
            p.add(top, [(i, i + 1, 10 + i, 9 + i)[::s] for i in range(8)], "paper", hue, smooth=True)
            for y, turn in ((-0.1, 1), (0.1, -1)):
                p.add(np.array([(s * 0.13 * u, y, z) for z in (0.0022, None) for u in us for z in [z if z else float(rise(u))]]), [(i, i + 1, 10 + i, 9 + i)[:: s * turn] for i in range(8)], "paper", (0.8, 0.76, 0.66, 0))
            p.poly([(s * 0.13, -0.1, 0.0022), (s * 0.13, 0.1, 0.0022), (s * 0.13, 0.1, 0.0052), (s * 0.13, -0.1, 0.0052)][::s], "paper", (0.8, 0.76, 0.66, 0))
            lies = lambda x, y, up, rise=rise: (x, y, float(rise(abs(x) / 0.13)) + up)
            if s < 0:
                p.poly([lies(-0.075 + 0.034 * math.cos(q), 0.030 + 0.034 * math.sin(q), 0.0011) for q in np.arange(24) / 24 * 2 * math.pi], "paper", ink("#e8d484"))
                for cx, cy, k in ((-0.084, 0.040, 0.006), (-0.064, 0.022, 0.0085), (-0.080, 0.014, 0.004)):
                    p.poly([lies(cx + k * math.cos(q), cy + k * math.sin(q), 0.0014) for q in np.arange(12) / 12 * 2 * math.pi], "paper", ink("#d0b868"))
                hill = [(-0.126, -0.096), (-0.095, -0.096), (-0.06, -0.096), (-0.03, -0.096), (-0.010, -0.096), (-0.010, -0.062), (-0.03, -0.050), (-0.055, -0.040), (-0.08, -0.038), (-0.105, -0.044), (-0.126, -0.056)]
                p.poly([lies(x, y, 0.0012) for x, y in hill], "paper", ink("#d8dce0"))
                for x, y in ((-0.030, 0.078), (-0.110, 0.080), (-0.022, 0.030), (-0.118, 0.010), (-0.045, 0.086)):
                    p.poly([lies(x + k * math.cos(q), y + k * math.sin(q), 0.0012) for i, q in enumerate(np.arange(10) / 10 * 2 * math.pi) for k in [0.0042 if i % 2 == 0 else 0.0017]], "paper", ink("#f0e8c8"))
            else:
                for k in range(3):
                    x1 = 0.108 - 0.022 * (k == 2)
                    p.add(np.array([lies(x, y, 0.0007) for y in (0.045 - 0.03 * k, 0.051 - 0.03 * k) for x in np.linspace(0.03, x1, 5)]), [(i, i + 1, 6 + i, 5 + i) for i in range(4)], "paper", ink("#6a6458"))


def plaited(p: Mesh, x: float, y: float, a: float, b: float, colours: tuple[str, ...], k: int = 72) -> None:
    """A rug of rags, plaited into a rope and coiled up oval: each turn stands up round, its three strands showing by turns."""
    n = len(colours)
    t = np.arange(k) / k * 2 * math.pi
    for j, hue in enumerate(colours):
        s0, s1 = 1 - j / (n + 0.45), 1 - (j + 1) / (n + 0.45)
        dye = srgb(hue, "wool")
        rows = [np.c_[x + a * s * np.cos(t), y + b * s * np.sin(t) * (1 + 0.012 * np.sin(t * 3 + 1)), np.full(k, z) + (0.0016 * np.sin(np.arange(k) * 2.0944 + (s != s0) * 2 + 0.6) + 0.0012 * np.sin(t * 2 + j)) * (z > 0.005)] for s, z in ((s0, 0.001 if j == 0 else 0.0085), ((s0 + s1) / 2, 0.0145), (s1, 0.0085))]
        first = len(p.faces)
        p.add(np.vstack(rows), [(r * k + i, r * k + (i + 1) % k, (r + 1) * k + (i + 1) % k, (r + 1) * k + i) for r in (0, 1) for i in range(k)], "wool", dye, smooth=True)
        for q in range(first, len(p.faces)):
            p.tints[q] = np.asarray(p.tints[q]) * (*[(0.84, 1.10, 0.96)[((q - first) % k + 2 * ((q - first) // k)) % 3]] * 3, 1)
        if j == n - 1:
            p.poly([tuple(v) for v in rows[-1]], "wool", dim(dye, 0.8))


def chest(p: Mesh, wide: float, tall: float, deep: float) -> None:
    """What he is changed on, its back at y 0: three drawers, the middle one not quite shut on a sleeve."""
    x, t = wide / 2, CHEST
    p.box((-x, -deep, 0.075), (x, 0, tall - 0.024), "paint", t, skip="btkf")
    p.bevel_box((-x - 0.016, -deep - 0.018, tall - 0.024), (x + 0.016, 0, tall), 0.007, "paint", dim(t, 1.06))
    for s in (-1, 1):
        a, b = sorted((s * x, s * (x - 0.035)))
        p.box((a, -deep - 0.002, 0.0), (b, -deep + 0.03, tall - 0.024), "paint", t, skip="bt")
        p.box((a, -0.04, 0), (b, 0, 0.075), "paint", dim(t, 0.8), skip="bk")
    rows = np.linspace(0.075, tall - 0.026, 4)
    for k, z in enumerate(rows):
        quad(p, -x + 0.035, z - (0.0 if k == 0 else 0.009), x - 0.035, z + (0.03 if k == 0 else 0.009 if k < 3 else 0.0), "paint", dim(t, 0.97), -deep)
    p.poly([(-x + 0.03, -deep + 0.02, 0.075), (-x + 0.03, -deep, 0.075), (x - 0.03, -deep, 0.075), (x - 0.03, -deep + 0.02, 0.075)], "paint", dim(t, 0.4))
    for k in range(3):
        z0, z1, out = rows[k] + (0.03 if k == 0 else 0.009), rows[k + 1] - (0.009 if k < 2 else 0.002), 0.022 * (k == 1)
        with at(p, (0, 0, 0), 1.2 if out else 0):
            front(p, -x + 0.035, z0, x - 0.035, z1, -deep - out, "paint", dim(t, 1.03))
            for sx in (-1, 1):
                knob(p, sx * wide * 0.24, -deep - out - 0.007, (z0 + z1) / 2, 0.017, srgb("#d8c8a0", "plastic"), "plastic")
        if out:
            quad(p, -x + 0.035, z1 - 0.0005, x - 0.035, z1 + 0.0025, "paint", dim(t, 0.1), -deep - 0.0003)
            y, top, red = -deep - out - 0.0064, z1 - 0.003, srgb("#a83a34", "wool")  # it comes out over the front's upper edge, and hangs
            q = bend([(0.046, y + 0.034, top + 0.002, 0.021, 0.0026), (0.049, y + 0.014, top + 0.0055, 0.022, 0.0028), (0.052, y - 0.0015, top + 0.0060, 0.0215, 0.0032), (0.054, y - 0.0085, top - 0.004, 0.0215, 0.0034), (0.057, y - 0.0075, top - 0.030, 0.0225, 0.0036), (0.0605, y - 0.0065, top - 0.062, 0.0205, 0.0036), (0.062, y - 0.0065, top - 0.080, 0.0185, 0.0034)], 3)
            flattened(p, q[:, :3], (1.0, 0.05, 0), q[:, 3], q[:, 4], "wool", red, n=12, creased=0.45, seed=2)
            flattened(p, np.array([(0.0617, y - 0.0066, top - 0.077), (0.0625, y - 0.0066, top - 0.090), (0.0632, y - 0.0066, top - 0.103)]), (1.0, 0.05, 0), 0.0165, np.array([0.0036, 0.0042, 0.0040]), "wool", (0.84, 0.8, 0.72, 0), n=12, creased=0.1)


def baby(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(83)
    with at(p, (CX, CY, 0), 90):
        cot(a)
    with on(p, "E", -6.25, 5.74):  # what he is changed on
        chest(p, 0.86, 0.84, 0.46)
        a.solid_box(-0.43, -0.46, 0.43, 0, 0.95)
    with at(p, (-6.70, 6.86, 0), -62):
        put(p, borrow("rocker_near"), scale=0.95)
        a.solid_circle((0, 0), 0.3, 1.0)
    with on(p, "E", -6.25, 6.4):
        with at(p, (0, -0.19, 0)):  # a round table on three feet
            p.lathe([(0.17, 0.552), (0.178, 0.56), (0.174, 0.573)], "walnut", 28, tint=(0.8, 0.7, 0.62, 0))
            disc(p, (0, 0, 0.573), 0.174, "walnut", (0.8, 0.7, 0.62, 0), 28)
            p.lathe([(0.012, 0.1), (0.026, 0.16), (0.014, 0.3), (0.024, 0.44), (0.05, 0.552)], "walnut", 14, tint=(0.7, 0.6, 0.52, 0))
            for k in range(3):
                q = k * 2.094 + 0.5
                p.tube([(0.01 * math.cos(q), 0.01 * math.sin(q), 0.17), (0.09 * math.cos(q), 0.09 * math.sin(q), 0.12), (0.155 * math.cos(q), 0.155 * math.sin(q), 0.012)], [0.017, 0.014, 0.012], "walnut", 8, (0.7, 0.6, 0.52, 0))
        a.solid_circle((0, -0.19), 0.15, 0.7)
    with on(p, "N", -7.50, 7.42):  # drawn, but not quite
        with at(p, (0, -0.1, 0)):
            rod(p, -0.8, 0.8, 2.115, srgb("#a87c34", "metal"))
            for x0, x1, seed, lean in ((-0.79, -0.06, 3, 0.012), (0.05, 0.79, 11, -0.01)):
                pleated(p, x0, x1, 0.80, 2.115, CURTAIN, folds=5, deep=0.06, seed=seed, lean=lean)
        a.lamp("window", (0, 0.53, 1.5), 0.012, (1, 0.42, 0.10), 0.3)
    outlet(p, "E", -6.25, 6.66)
    wired(p, "E", -6.25, 6.66, [(-6.395, 6.40, 0.59), (-6.33, 6.44, 0.5765), (-6.266, 6.47, 0.572), (-6.256, 6.50, 0.42), (-6.262, 6.6, 0.24)])
    plaited(p, -7.42, 5.95, 0.55, 0.78, ("#6a86a0", "#c8b890", "#a8604c", "#c8b890", "#6a8a78"))
    with on(p, "S", -8.22, 4.40):  # low shelves for what he pulls out again
        for z in (0.03, 0.32, 0.64):
            p.bevel_box((-0.402, -0.27, z), (0.402, -0.004, z + 0.018), 0.003, "trim", COT)
        for x in (-0.41, 0.41):
            p.box((x - 0.01, -0.28, 0), (x + 0.01, 0, 0.675), "trim", COT, skip="kb")
        quad(p, -0.4, 0.05, 0.4, 0.64, "trim", dim(COT, 0.7), -0.006)
        a.solid_box(-0.42, -0.28, 0.42, 0, 0.75)
        # Picture books: thin, tall, every colour, and none quite straight
        with at(p, (-0.385, -0.225, 0.338)):
            shelved(p, ((0.011, 0.17, 0.23, "#a8483c"), (0.014, 0.18, 0.21, "#d0a840"), (0.01, 0.16, 0.25, "#4a7a94"), (0.02, 0.15, 0.16, "#5a8a64"), (0.012, 0.17, 0.24, "#c8c0a4"), (0.01, 0.17, 0.2, "#7a6a9a"), (0.016, 0.16, 0.22, "#c87a4a"), (0.011, 0.17, 0.235, "#4a7a94"), (0.012, 0.17, 0.21, "#a8483c")), {5: 8, 6: 10, 7: 14, 8: 17}, 5, ("#e8dcb8", "#24406e", "#e0c040"))
        with at(p, (0.06, -0.21, 0.048)):
            shelved(p, ((0.02, 0.15, 0.17, "#d0a840"), (0.012, 0.17, 0.24, "#5a8a64"), (0.01, 0.17, 0.25, "#a8483c"), (0.014, 0.16, 0.2, "#3a5a84")), {2: 7, 3: 13}, 8, ("#e8dcb8", "#a83a34"))
        with at(p, (0.17, -0.13, 0.658)):  # a drum with its two sticks
            p.lathe([(0.083, 0.010), (0.083, 0.090)], "paint", 32, tint=srgb("#a8503c"))
            for z in (0.0, 0.088):  # its hoops, and the cord drawn to and fro between them
                p.lathe([(0.0845, z), (0.0882, z + 0.001), (0.0882, z + 0.011), (0.0845, z + 0.012)], "oak", 32, tint=(0.72, 0.58, 0.36, 0))
            p.tube([(0.0845 * math.cos(q), 0.0845 * math.sin(q), 0.0145 if i % 2 else 0.0855) for i, q in enumerate(np.arange(17) / 16 * 2 * math.pi)], 0.0013, "wool", 5, (0.85, 0.8, 0.68, 0), caps=False)
            p.lathe([(0.0845, 0.0995), (0.0800, 0.0985), (0.0004, 0.0975)], "paper", 32, tint=ink("#e0d8c0"))
            for k in (0, 1):
                u, v = np.array((-0.072, 0.03 - 0.05 * k, 0.1035)), np.array((0.060, -0.02 + 0.055 * k, 0.1045 + 0.0068 * k))
                p.tube([u, (u + v) / 2, v], [0.0032, 0.0036, 0.0042], "oak", 8, (0.7, 0.58, 0.44, 0))
                w = (v - u) / np.linalg.norm(v - u)
                p.tube([v - w * 0.004, v - w * 0.002, v + w * 0.003, v + w * 0.009, v + w * 0.0125], [0.0040, 0.0066, 0.0082, 0.0062, 0.0012], "oak", 10, (0.74, 0.62, 0.48, 0), caps=False)
        with at(p, (0.24, -0.14, 0.410), 20, roll=28):  # a ball of three colours, a white band between each two
            n_, m_ = 24, 12
            first = len(p.faces)
            ball(p, (0, 0, 0), 0.072, "plastic", srgb("#5a86a0", "plastic"), n_, m_)
            for q in range(first, len(p.faces)):
                i = (q - first) % n_
                p.tints[q] = np.tile(np.asarray((0.8, 0.78, 0.72, 0) if i % 4 == 3 else srgb(("#4a86b0", "#c84a38", "#d8b040")[i // 4 % 3], "plastic"), float), (len(p.tints[q]), 1))
    with on(p, "S", -8.22, 4.40, 1.32), at(p, (0.02, -0.002, 0), roll=-2.2):  # what his sister drew for him: both of them, and a snowman
        cel(p, 0.36, 0.27, man=(0.56, 0.1, 0.72), moon=(0.86, 0.8, 0.09), house=(0.16, 0.22), hill=0.28)
        for x, z, yaw in ((-0.168, 0.124, 42), (0.166, 0.126, -40), (0.17, -0.13, 47)):
            sticky(p, x, z, yaw, 0.04, -0.0088)
    with at(p, (CX, CY, 0), 90):
        in_the_cot(p)
    with at(p, (CX + 0.13, CY - 0.65, 0.868)):  # his stocking, on the bar at the cot's foot
        stocking(p, srgb("#a83a38", "wool"), tall=0.24, full=0.12)
    mobile(p, CX + 0.03, CY + 0.08)
    night_light(a)
    with on(p, "E", -6.25, 5.74):
        changing(p)
        with at(p, (0.0, 0, 1.66)):
            snowsuit(p)
    rocking(a)
    on_the_floor(p, rng)
    woven(p, first)
    in_sight(p, first, (-8.65, 4.55, FLOOR + 1.0, -6.4, 7.25, FLOOR + 1.8), (-7.1, 3.45, FLOOR + 1.2, -6.4, 4.3, FLOOR + 1.8), (-9.5, 7.9, 1.3, -5.5, 11, 2.1), lamps=[k for k in a.lamps if k["room"] == "baby"])
    seen_only(p, first, (-8.8, 4.4, FLOOR + 1.0, -6.25, 7.4, FLOOR + 1.9), (-8.0, 3.35, FLOOR + 1.2, -5.8, 4.4, FLOOR + 1.9), (-13, 7.6, 1.2, -3, 14, 2.1))
