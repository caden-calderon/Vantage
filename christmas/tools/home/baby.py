"""The baby's room, the dimmest of the house and the tenderest. He is ten months old, and was here a moment ago. World axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from borrow import borrow, put
from girl import cel, curtain_backs, seen_only
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL, FLOOR
from living import woven
from rooms import drawers, rug
from sills import cloth
from small import cable, ink
from things import (
    at,
    ball,
    cells,
    dim,
    disc,
    glow,
    level,
    quad,
    rod,
    star,
    stocking,
)
from walls import on

COT: Tint = (0.47, 0.44, 0.38, 0)
CHEST: Tint = srgb("#7f9a90")
CURTAIN = srgb("#b4bfa0", "curtain")
CX, CY = -8.43, 6.08
"""Middle of the cot; its long way runs along y."""


def cot(a: Asset) -> None:
    """With bars, seen from its near side: length along x, the room at -y. The near side is let down a hand's breadth, as one does to lift him out."""
    p = a.near
    w, d, h = 1.26, 0.66, 0.98
    for s in (-1, 1):  # ends: posts, an arched rail, bars
        x = s * w / 2
        for y in (-d / 2, d / 2):
            p.lathe([(0.017, 0), (0.021, h - 0.05), (0.014, h - 0.03), (0.024, h), (0.0005, h + 0.02)], "trim", 5, (x, y, 0), COT)
        t = np.linspace(-1, 1, 7)
        p.tube([(x, q * d / 2, h - 0.1 + 0.07 * math.cos(q * math.pi / 2)) for q in t], 0.017, "trim", 5, COT, caps=False)
        p.box((x - 0.012, -d / 2, 0.26), (x + 0.012, d / 2, 0.31), "trim", COT, skip="fk")
        for i in range(5):
            y = -d / 2 + d * (i + 1) / 6
            p.box((x - 0.007, y - 0.008, 0.3), (x + 0.007, y + 0.008, h - 0.1 + 0.07 * math.cos(y / d * math.pi)), "trim", COT, skip="bt")
    for y, up in ((d / 2, h - 0.1), (-d / 2, h - 0.24)):
        for z in (up - 0.6, up):
            if z == up:
                p.bevel_box((-w / 2 + 0.02, y - 0.014, z), (w / 2 - 0.02, y + 0.014, z + 0.04), 0.008, "trim", COT)
            else:
                p.box((-w / 2 + 0.02, y - 0.014, z), (w / 2 - 0.02, y + 0.014, z + 0.04), "trim", COT, skip="lr")
        for i in range(11):
            x = -w / 2 + w * (i + 1) / 12
            p.box((x - 0.008, y - 0.007, up - 0.565), (x + 0.008, y + 0.007, up + 0.003), "trim", COT, skip="bt")
    p.bevel_box((-w / 2 + 0.03, -d / 2 + 0.03, 0.32), (w / 2 - 0.03, d / 2 - 0.03, 0.435), 0.03, "cloth_plain", (0.86, 0.84, 0.78, 0))
    a.solid_box(-w / 2 - 0.03, -d / 2 - 0.03, w / 2 + 0.03, d / 2 + 0.03, 1.0)


def crescent(p: Mesh, r: float, thick: float, mat: str, tint: Tint, back: Tint | None = None, n: int = 9) -> None:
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
    p.add(v, [q[::-1] for q in f], mat, tint, smooth=True)
    p.add(v, [q for i in range(n - 1) for q in ((i, i + 1, 3 * n + i + 1, 3 * n + i), (2 * n + i + 1, 2 * n + i, 4 * n + i, 4 * n + i + 1), (3 * n + i, 3 * n + i + 1, 4 * n + i + 1, 4 * n + i))], mat, back or dim(tint, 0.8))


def sheep(p: Mesh) -> None:
    """Of felt, stuffed, a thread out of its back; it looks to -x."""
    wool, dark = (0.86, 0.83, 0.75, 0), srgb("#3a3438", "wool")
    with at(p, scale=(1.4, 0.95, 1)):
        ball(p, (0, 0, 0), 0.034, "wool", wool, 7, 4)
    ball(p, (-0.05, 0, 0.014), 0.017, "wool", dark, 6, 3, 1.25)
    for s in (-1, 1):
        p.poly([(-0.046, s * 0.012, 0.026), (-0.04, s * 0.034, 0.014), (-0.052, s * 0.03, 0.012)][::s], "wool", dark)
        for x in (-0.026, 0.026):
            p.tube([(x, s * 0.014, -0.02), (x * 1.1, s * 0.016, -0.056)], 0.0055, "wool", 4, dark)


def mobile(p: Mesh, x: float, y: float) -> None:
    """Two crossed sticks from a hook in the ceiling; a moon, stars, three sheep. It hangs a little askew, one side being heavier."""
    z, thread = 1.86, srgb("#c8c0ac", "plastic")
    line = lambda u, v: p.tube([u, v], 0.0007, "plastic", 3, thread, caps=False)
    line((x, y, CEIL), (x, y, z))
    p.tube([(x, y, CEIL), (x, y, CEIL - 0.02), (x + 0.012, y, CEIL - 0.028), (x, y, CEIL - 0.036)], 0.002, "metal", 4, caps=False)
    ends = []
    for k, (yaw, tip) in enumerate(((28, 0.018), (118, -0.012))):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        u, v = np.array([x - 0.24 * c, y - 0.24 * s, z - tip + 0.008 * k]), np.array([x + 0.24 * c, y + 0.24 * s, z + tip + 0.008 * k])
        p.tube([u, v], 0.0055, "oak", 6, (0.7, 0.6, 0.48, 0))
        ends += [(u + (v - u) * 0.03, yaw), (u + (v - u) * 0.97, yaw + 180)]
    for k, ((q, yaw), drop) in enumerate(zip(ends, (0.17, 0.24, 0.21, 0.19), strict=True)):
        c = q - (0, 0, drop)
        if k < 3:
            line(q, c + (0, 0, 0.032))
            with at(p, c, yaw + 74 + 9 * k):
                sheep(p)
        else:
            line(q, c + (0, 0, 0.03))
            with at(p, c, -38):
                star(p, 0.036, "wool", srgb("#d8b040", "wool"), 0.012)
                with at(p, yaw=180):
                    star(p, 0.036, "wool", srgb("#d8b040", "wool"), 0.012)
    line((x, y, z), (x, y, z - 0.2))
    with at(p, (x, y, z - 0.262), 36):  # the moon in the middle, both sides stuffed
        for yaw in (0, 180):
            with at(p, yaw=yaw, scale=(1 if yaw == 0 else -1, 1, 1)):
                crescent(p, 0.066, 0.016, "wool", srgb("#e0cf90", "wool"))


def in_the_cot(p: Mesh) -> None:
    """In its frame. The blanket is thrown back to the foot, and he has left his rabbit."""
    pale, edge = srgb("#a8c0c4", "wool"), srgb("#e4dcc4", "wool")
    path = np.array([(0.60, 0.438), (0.42, 0.452), (0.24, 0.462), (0.13, 0.486), (0.10, 0.508), (0.15, 0.522), (0.28, 0.505), (0.42, 0.492)])  # x and z, from the foot, folded back over itself
    run = np.linspace(0, 1, len(path))
    cells(p, lambda u, v: np.c_[np.interp(v, run, path[:, 0]) + 0.05 * (u - 0.4) * np.sin(v * 3), 0.27 - 0.54 * u, np.interp(v, run, path[:, 1]) + 0.007 * np.sin(u * 11 + v * 8) * np.sin(v * 3.1)], 7, 8, "wool",
          lambda i, j: edge if j in (0, 7) or i in (0, 6) else dim(pale, 1.0 if (i + j) % 2 else 0.86))
    with at(p, (-0.30, 0.05, 0.445), 118):
        fur = srgb("#b8a48c", "wool")
        with at(p, (0, 0, 0.045), pitch=74):  # on its back
            ball(p, (0, 0, 0), 0.05, "wool", fur, 7, 4, 1.3)
            ball(p, (0, -0.012, 0.092), 0.04, "wool", fur, 7, 4)
            ball(p, (0, -0.05, 0.086), 0.0055, "plastic", srgb("#5a3038", "plastic"), 4, 2)
            for s in (-1, 1):
                ball(p, (s * 0.017, -0.045, 0.102), 0.0045, "plastic", srgb("#141214", "plastic"), 4, 2)
                p.tube([(s * 0.018, 0, 0.12), (s * 0.032, 0.008, 0.17), (s * 0.075, 0.012 + 0.01 * s, 0.2)], [0.011, 0.016, 0.008], "wool", 5, fur)
                p.tube([(s * 0.038, -0.01, 0.036), (s * 0.085, -0.03, 0.02)], [0.016, 0.013], "wool", 5, fur)
                p.tube([(s * 0.025, -0.015, -0.045), (s * 0.04, -0.03, -0.115)], [0.021, 0.017], "wool", 5, fur)


def night_light(a: Asset) -> None:
    """Plugged in low on the wall, by the socket at the cot's head: a moon asleep."""
    p = a.near
    with on(p, "W", -8.82, 5.2, 0.322):
        p.bevel_box((-0.017, -0.03, -0.026), (0.017, -0.006, 0.026), 0.005, "plastic", srgb("#cfc4a4", "plastic"))
        with at(p, (0, -0.032, 0.004), roll=-14):
            crescent(p, 0.074, 0.018, "lit", glow("#ffa040", 3.2), glow("#ff9030", 1.4))
            q = np.linspace(0.3, 2.84, 5)  # one shut eye
            p.tube([(-0.043 + 0.0125 * math.cos(t), -0.0192, 0.016 - 0.009 * math.sin(t)) for t in q], 0.0016, "paint", 3, srgb("#7a4a1c"), caps=False)
        a.lamp("figure", (0.02, -0.42, 0.2), 0.17, (1, 0.45, 0.13), 0.04, "baby")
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
    """The half-done thing, on top of the chest, back at y 0: a clean nappy laid open and folded for him, two pins stuck ready."""
    with at(p, (-0.115, -0.235, 0.84)):
        mat_ = srgb("#4c6a80", "plastic")
        p.grid(lambda u, v: np.c_[(u - 0.5) * 0.60, (v - 0.5) * 0.42, 0.006 + 0.036 * np.clip(np.abs(u - 0.5) * 2 - 0.68, 0, 1) / 0.32 * (np.abs(u - 0.5) < 0.499)], 10, 1, "plastic", mat_)
        for s in (-1, 1):
            p.tube([(s * 0.29, -0.21, 0.018), (s * 0.29, 0.21, 0.018)], 0.017, "plastic", 6, mat_)
        for i, (u, v) in enumerate(((-0.17, 0.1), (-0.13, -0.11), (0.15, 0.12), (0.17, -0.08), (-0.2, -0.02), (0.2, 0.03))):  # ducks once, washed off by now
            p.poly([(u + r_ * math.cos(t), v + 0.7 * r_ * math.sin(t), 0.0075) for r_, t in ((0.018, 0.2), (0.014, 1.6), (0.018, 3.2), (0.015, 4.8))], "plastic", srgb("#c8b878" if i % 2 else "#8aa0a8", "plastic"))
        # A square of towelling folded to a kite: wide wings behind, a thick tongue toward us
        white, seam = (0.66, 0.64, 0.6, 0), (0.5, 0.485, 0.45, 0)
        half = lambda v: np.interp(v, [0, 0.3, 0.62, 0.86, 1], [0.062, 0.068, 0.105, 0.2, 0.205])
        cells(p, lambda u, v: np.c_[(u * 2 - 1) * half(v), -0.185 + 0.345 * v, 0.0105 + 0.004 * np.sin(u * 7 + v * 5) * np.sin(v * 9) + 0.010 * np.exp(-(((u - 0.5) / 0.2) ** 2)) + 0.02 * np.clip(np.abs(u - 0.5) * 2 - 0.75, 0, 1) * (v > 0.8)], 8, 8, "trim",
              lambda i, j: seam if i in (2, 5) or j == 0 else white)
        for x, y, yaw, open_ in ((0.232, -0.06, 78, 24), (0.236, -0.125, 64, 30)):  # the pins, open, a yellow head on each
            with at(p, (x, y, 0.016), yaw):
                p.tube([(-0.024, 0, 0), (0.026, 0, 0), (0.031, 0.003, 0), (0.029, 0.0065, 0)], 0.0011, "chrome", 3, caps=False)
                c, s = math.cos(math.radians(open_)), math.sin(math.radians(open_))
                p.tube([(0.029, 0.0065, 0), (0.029 - 0.052 * c, 0.0065 + 0.052 * s, 0.002)], [0.0011, 0.0003], "chrome", 3, caps=False)
                p.bevel_box((-0.036, -0.005, -0.004), (-0.021, 0.009, 0.005), 0.003, "plastic", srgb("#d8b030", "plastic"))
    for k in range(4):  # the clean ones
        with at(p, (0.315 + 0.004 * math.sin(k * 2.2), -0.135, 0.841 + 0.030 * k), 3 * math.sin(k * 1.9)):
            p.bevel_box((-0.085, -0.105, 0), (0.085, 0.105, 0.029), 0.0135, "trim", dim((0.64, 0.62, 0.58, 0), 1 - 0.12 * (k % 2)))
    with at(p, (0.275, -0.36, 0.84)):  # powder, its lid off, a little spilled
        p.lathe([(0.026, 0), (0.028, 0.004), (0.028, 0.115), (0.02, 0.128), (0.019, 0.142), (0.0004, 0.143)], "plastic", 8, tint=srgb("#d8c4b8", "plastic"))
        p.lathe([(0.0284, 0.035), (0.0284, 0.08)], "paper", 8, tint=ink("#7a9ab0"))
    p.poly([(0.335 + 0.02 * math.cos(t) * k, -0.39 + 0.014 * math.sin(t) * k, 0.8408) for t, k in zip(np.arange(8) * 0.785, (1, 0.7, 1.2, 0.8, 1, 0.6, 1.1, 0.8), strict=True)], "wool", (0.95, 0.94, 0.92, 0))
    for x, y, yaw in ((0.345, -0.325, 28), (0.372, -0.362, 41)):  # socks no longer than a thumb
        with at(p, (x, y, 0.841), yaw):
            hue = srgb("#c86a5a", "wool")
            p.tube([(0, 0.032, 0.008), (0, -0.004, 0.009), (0.006, -0.03, 0.008)], [0.0125, 0.0125, 0.0085], "wool", 6, hue)
            p.tube([(0, 0.03, 0.008), (0, 0.042, 0.008)], 0.0138, "wool", 6, (0.86, 0.82, 0.74, 0))


def snowsuit(p: Mesh) -> None:
    """On a peg over the chest, back to a wall at y 0, hung from the origin: he would have needed it."""
    dye, fur = srgb("#c89a3c", "cloth_plain"), (0.84, 0.8, 0.72, 0)
    p.bevel_box((-0.03, -0.016, -0.03), (0.03, 0, 0.03), 0.006, "trim", COT)
    p.tube([(0, -0.014, 0), (0, -0.05, 0.004), (0, -0.054, 0.018)], [0.006, 0.006, 0.009], "trim", 5, COT)
    p.bevel_box((-0.118, -0.118, -0.345), (0.118, -0.018, -0.08), 0.042, "cloth_plain", dye)
    ball(p, (0, -0.062, -0.052), 0.07, "cloth_plain", dim(dye, 0.92), 8, 4, 0.85)
    p.tube([(0.052 * math.cos(t), -0.112 - 0.006 * math.sin(t), -0.056 + 0.044 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)], 0.0125, "wool", 4, fur, caps=False)
    p.poly([(0.046 * math.cos(t), -0.112, -0.056 + 0.038 * math.sin(t)) for t in np.arange(8) * 0.785], "cloth_plain", dim(dye, 0.28))
    for s in (-1, 1):
        p.tube([(s * 0.085, -0.066, -0.1), (s * 0.158, -0.075, -0.2), (s * 0.15, -0.09, -0.27)], [0.042, 0.038, 0.03], "cloth_plain", 6, dye)
        p.tube([(s * 0.151, -0.09, -0.262), (s * 0.149, -0.094, -0.285)], 0.034, "wool", 6, fur)
        p.tube([(s * 0.056, -0.066, -0.32), (s * 0.066, -0.07, -0.44), (s * 0.068, -0.088, -0.5)], [0.052, 0.046, 0.041], "cloth_plain", 6, dye)
        ball(p, (s * 0.068, -0.105, -0.515), 0.037, "cloth_plain", dim(dye, 0.6), 7, 3, 0.8)
    p.box((-0.005, -0.126, -0.33), (0.005, -0.118, -0.11), "chrome", skip="k")


def rocking(a: Asset) -> None:
    p = a.near
    with at(p, (-6.70, 6.86, 0), -62), at(p, scale=0.95):  # a blanket in squares, over the seat and one arm
        dyes = [srgb(c, "wool") for c in ("#c8bea4", "#94584c", "#64808a", "#a8884a", "#74825e")]
        path = np.array([(0.18, 0.8), (0.165, 0.62), (0.13, 0.475), (0.0, 0.46), (-0.16, 0.468), (-0.245, 0.45), (-0.262, 0.3), (-0.255, 0.19)])
        run = np.linspace(0, 1, len(path))
        cells(p, lambda u, v: np.c_[-0.17 + 0.36 * u + 0.03 * np.sin(v * 4), np.interp(1 - v, run, path[:, 0]) - 0.012, np.interp(1 - v, run, path[:, 1]) + 0.012 + 0.006 * np.sin(u * 12 + v * 7)], 8, 14, "wool",
              lambda i, j: dyes[0] if i % 3 == 2 or j % 3 == 2 else dyes[1 + (i // 3 + 2 * (j // 3)) % 4])
    with on(p, "E", -6.25, 6.40), at(p, (0.0, -0.19, 0.575)):
        with at(p, (0.045, 0.045, 0)):
            p.lathe([(0.045, 0), (0.045, 0.012), (0.034, 0.02), (0.062, 0.075), (0.03, 0.165), (0.008, 0.19), (0.008, 0.25)], "trim", 9, tint=(0.48, 0.46, 0.42, 0))
            for k in (1, -1):  # its shade, from without and within
                p.lathe([(0.118 - 0.0015 * (k < 0), 0.225), (0.072 - 0.0015 * (k < 0), 0.38)][::k], "curtain", 14, tint=(0.5, 0.46, 0.38, 0))
        with at(p, (-0.085, -0.065, 0.001)):  # half of it drunk
            p.lathe([(0.026, 0), (0.028, 0.006), (0.028, 0.062)], "trim", 9, tint=(0.66, 0.63, 0.56, 0))
            disc(p, (0, 0, 0.0621), 0.0275, "trim", (0.74, 0.71, 0.64, 0), 9)
            p.lathe([(0.028, 0.062), (0.028, 0.118), (0.02, 0.13)], "ice", 9, tint=(0.52, 0.54, 0.54, 0))
            p.lathe([(0.0245, 0.128), (0.0245, 0.146), (0.014, 0.149)], "plastic", 9, tint=srgb("#c8a040", "plastic"))
            p.lathe([(0.014, 0.148), (0.0125, 0.156), (0.006, 0.162), (0.0055, 0.176), (0.0004, 0.18)], "rubber", 7, tint=(1.0, 0.72, 0.42, 0))


def duck(p: Mesh) -> None:
    """Of wood, on four wheels, looking to -x; its string runs off over the carpet."""
    yellow, red = srgb("#c89c30"), srgb("#a83a2c")
    p.bevel_box((-0.075, -0.032, 0.02), (0.075, 0.032, 0.034), 0.004, "oak", (0.7, 0.58, 0.44, 0))
    for x in (-0.05, 0.05):
        for s in (-1, 1):
            p.tube([(x, s * 0.034, 0.021), (x, s * 0.044, 0.021)], 0.021, "paint", 8, red)
    with at(p, (0.008, 0, 0.068), scale=(1.5, 0.75, 1)):
        ball(p, (0, 0, 0), 0.036, "paint", yellow, 8, 4)
    p.tube([(0.045, 0, 0.078), (0.085, 0, 0.1)], [0.018, 0.004], "paint", 5, yellow)
    ball(p, (-0.044, 0, 0.12), 0.025, "paint", yellow, 7, 4)
    p.tube([(-0.034, 0, 0.082), (-0.042, 0, 0.11)], [0.02, 0.016], "paint", 6, yellow, caps=False)
    p.tube([(-0.062, 0, 0.116), (-0.094, 0, 0.112)], [0.011, 0.005], "paint", 5, srgb("#c86a20"))
    for s in (-1, 1):
        ball(p, (-0.056, s * 0.0185, 0.128), 0.0034, "paint", srgb("#18140f"), 4, 2)
        p.poly([(-0.012, s * 0.0275, 0.074), (0.046, s * 0.021, 0.082), (0.03, s * 0.0265, 0.058)][::s], "paint", dim(yellow, 0.7))


def on_the_floor(p: Mesh, rng: np.random.Generator) -> None:
    with at(p, (-7.63, 5.62, 0.013), 152):
        duck(p)
        end = cable(p, [(-0.075, 0, 0.027), (-0.13, 0.02, 0.003), (-0.2, -0.05, 0.002), (-0.27, 0.03, 0.002), (-0.36, 0.0, 0.002)], 0.0016, srgb("#c8bca0", "wool"), 3, 3, "wool")[-1]
        ball(p, end + (0, 0, 0.01), 0.012, "paint", srgb("#3a6a8a"), 6, 3)
    for x, y, z, yaw, hue in ((-7.27, 6.19, 0.013, 12, "#a83a34"), (-7.215, 6.17, 0.013, -9, "#3a6a8a"), (-7.245, 6.182, 0.058, 24, "#c8a030"), (-7.36, 6.02, 0.013, 48, "#4a7a5a")):
        with at(p, (x, y, z), yaw):
            p.bevel_box((-0.0225, -0.0225, 0), (0.0225, 0.0225, 0.045), 0.004, "paint", srgb(hue))
    with at(p, (-7.72, 6.12, 0.014), -58):  # a book as wide as he can hold, open at the moon
        for s in (-1, 1):
            q = [(0, -0.1, 0.004), (s * 0.13, -0.1, 0.008), (s * 0.13, 0.1, 0.008), (0, 0.1, 0.004)][::s]
            p.poly([(x * 1.04, y * 1.04, z - 0.004) for x, y, z in q], "paper", ink("#8a3a34"))
            p.poly(q, "paper", ink("#30447a" if s < 0 else "#e0d8c0"))
        p.poly([(-0.068 + 0.036 * math.cos(t), 0.025 + 0.036 * math.sin(t), 0.0085) for t in np.arange(10) * 0.628], "paper", ink("#e8d484"))
        p.poly([(-0.126, -0.096, 0.0086), (-0.004, -0.096, 0.0052), (-0.004, -0.05, 0.0052), (-0.07, -0.034, 0.0075), (-0.126, -0.056, 0.0086)], "paper", ink("#d8dce0"))
        for k in range(3):
            level(p, 0.03, 0.045 - 0.03 * k, 0.108 - 0.02 * (k == 2), 0.052 - 0.03 * k, 0.0088, "paper", ink("#6a6458"))


def baby(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    rng = np.random.default_rng(83)
    with at(p, (CX, CY, 0), 90):
        cot(a)
    with on(p, "E", -6.25, 5.74):  # what he is changed on
        drawers(p, 0.86, 0.84, "paint", CHEST, 3, 0.46, 1)
        a.solid_box(-0.46, -0.49, 0.46, 0, 0.95)
    with at(p, (-6.70, 6.86, 0), -62):
        put(p, borrow("rocker"), scale=0.95)
        a.solid_circle((0, 0), 0.34, 1.0)
    with on(p, "E", -6.25, 6.4):
        with at(p, (0, -0.19, 0)):  # a round table on three feet
            p.lathe([(0.17, 0.552), (0.178, 0.56), (0.174, 0.573)], "walnut", 14, tint=(0.8, 0.7, 0.62, 0))
            disc(p, (0, 0, 0.573), 0.174, "walnut", (0.8, 0.7, 0.62, 0), 14)
            p.lathe([(0.012, 0.1), (0.026, 0.16), (0.014, 0.3), (0.024, 0.44), (0.05, 0.552)], "walnut", 7, tint=(0.7, 0.6, 0.52, 0))
            for k in range(3):
                q = k * 2.094 + 0.5
                p.tube([(0.01 * math.cos(q), 0.01 * math.sin(q), 0.17), (0.09 * math.cos(q), 0.09 * math.sin(q), 0.12), (0.155 * math.cos(q), 0.155 * math.sin(q), 0.012)], [0.017, 0.014, 0.012], "walnut", 5, (0.7, 0.6, 0.52, 0))
        a.solid_circle((0, -0.19), 0.17, 0.7)
    with on(p, "N", -7.50, 7.42):  # drawn, but not quite
        with at(p, (0, -0.1, 0)):
            rod(p, -0.8, 0.8, 2.115, srgb("#a87c34", "metal"))
        cloth(p, True, -0.8, -0.05, 0.72, 2.11, -0.1, CURTAIN, 3.0, 0.145, 0.034)
        cloth(p, True, 0.04, 0.8, 0.72, 2.11, -0.1, CURTAIN, 5.0, 0.145, 0.034)
        curtain_backs(p, ((-0.8, -0.05, 0), (0.04, 0.8, 0)), 0.72, 2.11, -0.1, CURTAIN)
        a.lamp("window", (0, 0.53, 1.5), 0.012, (1, 0.42, 0.10), 0.3)
    rug(p, -7.42, 5.95, 0.55, 0.78, ("#6a86a0", "#c8b890", "#a8604c", "#c8b890", "#6a8a78"))
    with on(p, "S", -8.22, 4.40):  # low shelves for what he pulls out again
        for z in (0.0, 0.3, 0.6):
            p.box((-0.4, -0.27, z + 0.02), (0.4, 0, z + 0.04), "trim", COT, skip="k")
        for x in (-0.41, 0.41):
            p.box((x - 0.012, -0.28, 0), (x + 0.012, 0, 0.66), "trim", COT, skip="kb")
        a.solid_box(-0.43, -0.29, 0.43, 0, 0.75)
        for k in range(15):  # picture books: thin, tall, every colour, and none quite straight
            low = k > 9
            x, tall, hue = -0.37 + 0.026 * k + (0.31 if low else 0), (0.23, 0.19, 0.25, 0.21, 0.16)[k * 3 % 5], ("#a8483c", "#d0a840", "#4a7a94", "#c8c0a4", "#5a8a64", "#c87a4a", "#7a6a9a")[k * 4 % 7]
            with at(p, (x, -0.235 + 0.012 * math.sin(k * 2.3), 0.04 if low else 0.34), roll=7 if k in (9, 14) else 0):
                p.box((-0.0085, 0, 0), (0.0085, 0.17, tall), "paper", ink(hue), skip="kb")
        with at(p, (0.17, -0.13, 0.66)):  # a drum with its two sticks
            p.lathe([(0.085, 0), (0.088, 0.008), (0.084, 0.012), (0.084, 0.088), (0.088, 0.092), (0.085, 0.1)], "paint", 10, tint=srgb("#a8503c"))
            disc(p, (0, 0, 0.0985), 0.085, "paper", ink("#e0d8c0"), 10)
            for k in (0, 1):
                p.tube([(-0.07, 0.03 - 0.05 * k, 0.104), (0.06, -0.02 + 0.055 * k, 0.106 + 0.006 * k)], [0.0035, 0.006], "oak", 5, (0.7, 0.58, 0.44, 0))
        ball(p, (0.24, -0.14, 0.415), 0.072, "plastic", srgb("#5a86a0", "plastic"), 9, 4)
    with on(p, "S", -8.22, 4.40, 1.32), at(p, (0.02, -0.002, 0), roll=-2.2):  # what his sister drew for him: both of them, and a snowman
        cel(p, 0.36, 0.27, man=(0.56, 0.1, 0.72), moon=(0.86, 0.8, 0.09), house=(0.16, 0.22), hill=0.28)
        for x, z in ((-0.165, 0.12), (0.165, 0.12)):
            quad(p, x - 0.02, z - 0.012, x + 0.02, z + 0.012, "paper", ink("#d8cca0"), -0.0085)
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
    seen_only(p, first, (-8.8, 4.4, FLOOR + 1.0, -6.25, 7.4, FLOOR + 1.9), (-8.0, 3.35, FLOOR + 1.2, -5.8, 4.4, FLOOR + 1.9), (-13, 7.6, 1.2, -3, 14, 2.1))
