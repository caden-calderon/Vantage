"""The tree in the grandmother's front window, on its round table under a red cloth: a small fir of the same growth as the big one in the ranch house, with nine bubble lights, a string of C7 and the glass balls that
did not go into the bowl. It belongs to the living room; gbuild.py calls it by itself, for it is seen from the street."""

from __future__ import annotations

import math

import numpy as np
from drape import fall, shapes
from kit import Asset, Mesh, srgb
from small import cable, draped
from things import at
from trees import tree as fir

AT = (2.65, 0.76)
"""Where its table stands: a hand clear of the radiator."""
HIGH = 0.55
BUBBLE = ("#a01818", "#1c6a30", "#c08a1c")


def cloth(p: Mesh) -> None:
    """Red cotton, square on a round table, so that its corners hang lowest; a white band near the hem. What it falls on is deeper than the board, or its hem would be drawn in under it; that goes again."""
    first = len(p.faces)
    p.lathe([(0.300, HIGH - 0.42), (0.302, HIGH - 0.012), (0.297, HIGH - 0.003), (0.285, HIGH), (0.0005, HIGH + 0.0005)], "walnut", 28)
    n, half = 20, 0.405
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    start = np.stack([u * half, v * half, np.full(u.shape, HIGH + 0.012)], -1)
    rest = np.stack([(u + 1) * half, (v + 1) * half], -1)
    x = fall(start, rest, np.zeros(u.shape, bool), onto=shapes(p, range(first, len(p.faces))), thick=0.006, seconds=2.2, stiff=0.05, rub=0.9, seed=3)
    for part in (p.faces, p.uvs, p.mats, p.tints, p.smooth):
        del part[first:]
    red, white = srgb("#8f1a1c", "cloth_plain"), srgb("#d8ccb4", "cloth_plain")
    draped(p, x, rest, "cloth_plain", lambda i, j: white if min(i, j, n - 1 - i, n - 1 - j) == 1 else red, mm=1.8)


def tree(a: Asset) -> None:
    p = a.near
    a.solid_circle(AT, 0.3)
    with at(p, (*AT, 0)):
        p.lathe([(0.155, 0), (0.15, 0.012), (0.06, 0.035), (0.03, 0.06), (0.028, 0.2), (0.04, 0.26), (0.03, 0.32), (0.034, 0.46), (0.06, HIGH - 0.03)], "walnut", 14)
        p.lathe([(0.27, HIGH - 0.035), (0.29, HIGH - 0.028), (0.291, HIGH - 0.014)], "walnut", 24)
        cloth(p)
        cable(p, [(0.02, -0.29, 0.40), (0.0, -0.31, 0.2), (-0.03, -0.33, 0.006), (-0.5, -0.45, 0.004), (-0.95, -0.47, 0.004), (-1.075, -0.52, 0.03), (-1.078, -0.555, 0.09)], 0.0026, srgb("#24402c", "plastic"), 4, 3)  # to the socket beside the drape
        rng = np.random.default_rng(1948)
        with at(p, (0, 0, HIGH + 0.008)):
            began = len(a.bulbs)
            with at(p, scale=0.47):  # the tall one's growth, in small: its twigs, stand and balls in measure
                fir(a, "living", rng, h=2.04, r=0.74, lights="multi", minis=0, c7=11, balls=22, tinsel=0, fronds=100, seen=90, string=60, stand=0.13, skirt="", whole=True, lean=1.2)
            for b in a.bulbs[began:]:
                b["blink"] = 0
            for k in range(9):  # bubble lights stand upright on their branches, clipped on
                t, q = 0.14 + 0.66 * (k + 0.5) / 9, k * 2.4 + float(rng.uniform(-0.2, 0.2))
                r, z = 0.348 * (1.04 - t) ** 0.86 * 0.86, 0.06 + 0.82 * t + 0.012
                c = np.array([r * math.cos(q), r * math.sin(q), z])
                p.lathe([(0.004, -0.022), (0.017, -0.014), (0.021, -0.002), (0.016, 0.006), (0.006, 0.009)], "plastic", 9, tuple(c), srgb(BUBBLE[k % 3], "plastic"))
                a.bulb("bubble", ("red", "amber", "green")[k % 3], c + (0, 0, 0.006), (0, 0, 1), string=66)

