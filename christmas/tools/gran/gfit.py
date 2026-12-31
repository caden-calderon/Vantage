"""What belongs to the walls of the grandmother's house and was there before her furniture: fireplace, corner cupboard, radiators, switches one pushes, sockets, lamps on ceilings, the milk door, the chime.
A function for each room, `hall`, `living`, ...; gbuild.py calls each after the room's walls."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from gplan import CEIL, HOLES, X0, X1, Y0, Y1
from gwalls import BRASS, BRASS_C, TRIM, china, frame, moulding, sunk
from kit import PLAIN, Asset, Mesh, Tint, srgb
from things import at, dim, quad
from walls import on

SILVER = srgb("#b4b0a4", "metal")
"""Bronzing paint on radiators, the same as in every school."""
IVORY, BROWN, INK = srgb("#d6cba8", "plastic"), srgb("#4a2e1a", "plastic"), srgb("#141210", "plastic")
GREEN = srgb("#6d8a78", "glaze")
GLASS: Tint = (0.62, 0.60, 0.52, 0)


# --- Pieces
def radiator(a: Asset, side: str, x: float, y: float, sections: int, h: float) -> None:
    """Cast iron, a hand off the wall: rounded columns side by side on two feet, a valve with a wooden wheel at one end."""
    p, pitch, deep = a.near, 0.078, 0.14
    with on(p, side, x, y):
        w = sections * pitch
        a.solid_box(-w / 2 - 0.02, -0.21, w / 2 + 0.05, 0)
        for i in range(sections):
            cx = -w / 2 + pitch * (i + 0.5)
            ring = lambda k, z, cx=cx: [(cx + u * k, -0.125 + v * (0.5 + 0.5 * k), z) for u, v in ((-0.015, -deep / 2), (0.015, -deep / 2), (0.034, 0), (0.015, deep / 2), (-0.015, deep / 2), (-0.034, 0))]
            v = [*ring(1, 0.085), *ring(1, h - 0.035), *ring(0.55, h)]
            f = [(6 * j + k, 6 * j + (k + 1) % 6, 6 * j + 6 + (k + 1) % 6, 6 * j + 6 + k) for j in (0, 1) for k in range(6) if k != 3 and not (k in (2, 4) and 0 < i < sections - 1)]
            p.add(np.array(v), [*f, tuple(range(12, 18))], "metal", SILVER, smooth=True)
        for cx in (-w / 2 + pitch / 2, w / 2 - pitch / 2):
            for q in (-0.05, 0.05):
                p.box((cx - 0.014, -0.125 + q - 0.014, 0), (cx + 0.014, -0.125 + q + 0.014, 0.1), "metal", SILVER, skip="bt")
        for z in (0.13, h - 0.07):  # what joins them, dark between the columns
            p.box((-w / 2 + 0.02, -0.15, z - 0.03), (w / 2 - 0.02, -0.1, z + 0.03), "metal", dim(SILVER, 0.55), skip="lrk")
        p.tube([(w / 2, -0.125, 0.13), (w / 2 + 0.052, -0.125, 0.125), (w / 2 + 0.055, -0.125, 0)], 0.013, "metal", 6, SILVER, caps=False)
        p.lathe([(0.018, 0.1), (0.016, 0.175), (0.026, 0.19), (0.0005, 0.204)], "metal", 6, (w / 2 + 0.05, -0.125, 0), SILVER)


def pushes(p: Mesh, side: str, x: float, y: float, on_: Sequence[bool] = (False,)) -> None:
    """Push-button switches in a brass plate: of each pair, the one with the pearl in it is pushed to have light."""
    with on(p, side, x, y, 1.22):
        w = 0.035 + 0.023 * (len(on_) - 1)
        moulding(p, -w, w, ((0.003, -0.057), (0.0045, -0.054), (0.0045, 0.054), (0.003, 0.057)), "chrome", BRASS_C)
        for i, lit in enumerate(on_):
            dx = (i - (len(on_) - 1) / 2) * 0.046
            for dz, tint, out in ((0.016, srgb("#d8d0c0", "glaze"), 0.006 if lit else 0.011), (-0.016, INK, 0.011 if lit else 0.006)):
                with at(p, (dx, -0.004, dz), pitch=90):
                    p.lathe([(0.0085, 0), (0.0085, out), (0.0005, out + 0.001)], "glaze", 6, tint=tint)


def socket(p: Mesh, side: str, x: float, y: float, z: float = 0.09) -> None:
    """In the skirting, where they were put in 1948, brown."""
    with on(p, side, x, y, z), at(p, (0, -0.019, 0)):
        p.box((-0.055, -0.005, -0.033), (0.055, 0, 0.033), "plastic", BROWN, skip="k")
        for dx in (-0.022, 0.022):
            quad(p, dx - 0.0075, -0.006, dx + 0.0075, 0.006, "plastic", INK, -0.0056)


def bowl(a: Asset, x: float, y: float, r: float = 0.15, much: float = 0.0, room: str = "", hang: float = 0.0, z: float = CEIL) -> None:
    """A lamp on the ceiling: a brass rose and a bowl of pressed milk glass, hottest where the bulb is. hang: by how long a rod."""
    p = a.near
    with at(p, (x, y, z), pitch=180):
        p.lathe([(0.062, 0), (0.06, 0.012), (0.03, 0.028), (0.03, 0.034)] if not hang else [(0.055, 0), (0.05, 0.015), (0.011, 0.028), (0.009, hang), (0.045, hang + 0.012), (0.05, hang + 0.03)], "chrome", 8, tint=BRASS_C)
        s = hang + 0.026
        prof = [(0.052, s), (r * 0.85, s + 0.014), (r, s + 0.05), (r * 0.8, s + 0.1), (0.018, s + 0.128)]
        q, hot = np.array(prof), np.array([0.35, 0.65, 0.9, 1.0, 0.8]) * min(0.9, 1.7 * much + 0.12)
        at_ = np.array([0, 1, 1.5, 2, 2.5, 3, 3.5, 4])  # its belly round, and not three cones on each other
        mid = lambda i: (9 * (q[i] + q[i + 1]) - q[max(i - 1, 0)] - q[min(i + 2, 4)]) / 16
        prof = [tuple(q[int(s_)] if s_ == int(s_) else mid(int(s_))) for s_ in at_]
        hot, n = np.interp(at_, np.arange(5), hot), 21 if much else 19
        if much:
            tint: np.ndarray | Tint = np.array([(1.0, 0.60 + 0.05 * k, 0.25 + 0.06 * k, k * 0.55) for k in np.repeat(hot, n)])
        else:
            tint = GLASS
        p.lathe(prof, "lit" if much else "glaze", n - 1, tint=tint)
        p.lathe([(0.02, s + 0.124), (0.0005, s + 0.15)], "chrome", 6, tint=BRASS_C)
    if much:
        a.lamp("ceiling", (x, y, z - s - 0.17), much, size=0.09, room=room)


def louvres(p: Mesh, side: str, x: float, y: float, z: float, w: float, h: float) -> None:
    """A cast grille in the wall, painted over with it."""
    with on(p, side, x, y, z):
        frame(p, -w / 2, -h / 2, w / 2, h / 2, 0.018, 0.009)
        quad(p, -w / 2 + 0.018, -h / 2 + 0.018, w / 2 - 0.018, h / 2 - 0.018, "trim", dim(TRIM, 0.25), -0.001)
        n = round((h - 0.04) / 0.026)
        for i in range(n):
            u = -h / 2 + 0.02 + (h - 0.04) * i / n
            p.poly([(-w / 2 + 0.018, -0.002, u), (w / 2 - 0.018, -0.002, u), (w / 2 - 0.018, -0.008, u + 0.014), (-w / 2 + 0.018, -0.008, u + 0.014)][::-1], "trim", TRIM)
            p.poly([(-w / 2 + 0.018, -0.008, u + 0.014), (w / 2 - 0.018, -0.008, u + 0.014), (w / 2 - 0.018, -0.002, u + 0.02), (-w / 2 + 0.018, -0.002, u + 0.02)], "trim", TRIM)


# --- Rooms
def hall(a: Asset) -> None:
    p = a.near
    bowl(a, -0.38, 2.55, 0.15, 0.3, "hall")
    bowl(a, -1.95, 4.35, 0.12)
    pushes(p, "W", -0.85, 1.28, (True, False))
    pushes(p, "S", -1.0, 3.87, (False,))
    socket(p, "W", -0.85, 2.7)
    socket(p, "N", -2.0, 4.82)
    louvres(p, "N", -1.35, 4.82, 0.32, 0.4, 0.24)  # cold air goes down here to the furnace that was, before the radiators
    with on(p, "W", -0.85, 0.62, 1.83):  # the chime: a box and two long tubes of brass
        p.bevel_box((-0.1, -0.055, -0.045), (0.1, 0, 0.045), 0.012, "plastic", IVORY)
        for dx, long in ((-0.045, 0.62), (0.045, 0.5)):
            p.tube([(dx, -0.032, -0.04), (dx, -0.032, -long)], 0.0145, "chrome", 8, BRASS_C)
    with on(p, "S", 0.70, Y0, 1.52):  # hooks for whoever comes in, on a board
        p.box((-0.17, -0.014, -0.045), (0.17, 0, 0.045), "trim", TRIM, skip="k")
        for dx in (-0.11, 0, 0.11):
            p.tube([(dx, -0.014, 0.012), (dx, -0.055, 0.0), (dx, -0.075, 0.03)], 0.0055, "chrome", 5, BRASS_C)
            p.tube([(dx, -0.014, -0.02), (dx, -0.04, -0.028), (dx, -0.045, -0.008)], 0.0045, "chrome", 5, BRASS_C)


def living(a: Asset) -> None:
    p = a.near
    hearth(p)
    radiator(a, "S", 2.9, Y0, 13, 0.46)
    pushes(p, "W", 1.05, 1.62, (True,))
    for side, x, y in (("W", 1.05, 3.6), ("S", 4.4, Y0), ("E", X1, 1.5), ("S", 1.55, Y0)):
        socket(p, side, x, y)


def hearth(p: Mesh) -> None:
    """Bricks inside, black at the back; green tiles round it and before it; an ivory mantelpiece with fluted posts. Cold and swept: the chimney's smoke is the boiler's."""
    h = HOLES["hearth"]
    m, half, top, deep = (h.a + h.b) / 2, (h.b - h.a) / 2, h.z1, h.hi - h.lo
    soot = lambda k: (*(0.5 * k * v for v in (1.0, 0.95, 0.9)), 0.0)
    with on(p, "E", h.lo, m):
        b = half - 0.13  # it narrows toward the back
        p.poly([(-b, deep, 0), (b, deep, 0), (b * 0.96, deep - 0.05, top + 0.06), (-b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.35))
        p.poly([(-half, 0, 0), (-b, deep, 0), (-b * 0.96, deep - 0.05, top + 0.06), (-half, 0, top + 0.06)], "brick_old", soot(0.55))
        p.poly([(b, deep, 0), (half, 0, 0), (half, 0, top + 0.06), (b * 0.96, deep - 0.05, top + 0.06)], "brick_old", soot(0.55))
        p.poly([(-half, 0, top + 0.05), (-b, deep, top + 0.05), (b, deep, top + 0.05), (half, 0, top + 0.05)], "rubber", dim(PLAIN, 0.4))
        p.poly([(-half, 0, 0.004), (half, 0, 0.004), (b, deep, 0.004), (-b, deep, 0.004)], "brick_old", soot(0.6))
        slip = 0.155  # tiles, on three sides and on the floor
        for x0, z0, x1, z1 in ((-half - slip, 0, -half, top), (half, 0, half + slip, top), (-half - slip, top, half + slip, top + slip)):
            quad(p, x0, z0, x1, z1, "tile", dim(GREEN, 0.62), -0.012)
        for x, s in ((-half, 1), (half, -1)):
            p.poly([(x, -0.012, 0), (x, 0.0, 0), (x, 0.0, top), (x, -0.012, top)][::s], "tile", dim(GREEN, 0.5))
        p.poly([(-half, 0, top), (half, 0, top), (half, -0.012, top), (-half, -0.012, top)], "tile", dim(GREEN, 0.4))
        w = half + slip + 0.13
        p.box((-w - 0.02, -0.42, 0), (w + 0.02, 0, 0.014), "tile", dim(GREEN, 0.62), skip="kb")
        for x in (-w, half + slip):  # posts, three flutes in each
            p.box((x, -0.045, 0.014), (x + 0.13, 0, 1.05), "trim", TRIM, skip="kbt")
            p.box((x - 0.008, -0.055, 0.014), (x + 0.138, 0, 0.14), "trim", TRIM, skip="kb")
            for i in range(3):
                quad(p, x + 0.027 + i * 0.031, 0.2, x + 0.041 + i * 0.031, 0.84, "trim", dim(TRIM, 0.7), -0.0456)
        p.box((-w + 0.13, -0.034, top + slip), (w - 0.13, 0, 1.05), "trim", TRIM, skip="klrt")
        with at(p, (0, -0.034, 0)):
            frame(p, -0.46, top + slip + 0.045, 0.46, 1.01, 0.02, 0.01)
        moulding(p, -w, w, ((0.0, 1.03), (0.05, 1.035), (0.055, 1.06), (0.075, 1.075), (0.115, 1.105), (0.125, 1.13), (0.0, 1.131)), "trim", TRIM)
        p.bevel_box((-w - 0.075, -0.185, 1.13), (w + 0.075, 0.0, 1.162), 0.009, "trim", TRIM)


def dining(a: Asset) -> None:
    p = a.near
    cupboard(a)
    radiator(a, "N", 3.1, Y1, 8, 0.62)
    pushes(p, "W", 1.90, 4.83, (False,))
    for side, x, y in (("E", X1, 6.0), ("W", 1.90, 6.6), ("S", 4.4, 4.55)):
        socket(p, side, x, y)
    chandelier(a, 3.35, 5.8)


def chandelier(a: Asset, x: float, y: float) -> None:
    """Five brass arms with small frosted shades like tulips, off. It hangs over where the table stands."""
    p = a.near
    with at(p, (x, y, CEIL), pitch=180):
        p.lathe([(0.06, 0), (0.055, 0.014), (0.01, 0.03), (0.007, 0.42), (0.03, 0.47), (0.045, 0.53), (0.016, 0.59), (0.0005, 0.62)], "chrome", 9, tint=BRASS_C)
        for k in range(5):
            with at(p, yaw=72 * k + 20):
                q = [(0.03, 0.55), (0.1, 0.605), (0.19, 0.58), (0.23, 0.5)]
                p.tube([(r, 0, z) for r, z in q], 0.0065, "chrome", 4, BRASS_C, caps=False)
                p.lathe([(0.052, 0.375), (0.041, 0.45), (0.012, 0.505)], "glaze", 7, (0.23, 0, 0), GLASS)
                p.lathe([(0.02, 0.485), (0.05, 0.375)], "glaze", 7, (0.23, 0, 0), dim(GLASS, 0.8))


def cupboard(a: Asset) -> None:
    """Built into the corner behind the arch, for the good china: an arched opening, shelves with a curved edge, blue-green inside, two small doors below. Empty here: the dining room's builder fills it."""
    p, d, half, inside = a.near, 0.50, 0.50, ("paint", srgb("#6f8c86", "paint"))
    with at(p, (X1, Y1, 0), -45):
        a.solid_poly([(-half, -d), (half, -d), (0, 0)])
        top, low, spring, w = 2.31, 0.92, 1.80, 0.405
        f = -d
        n = 12
        t = np.linspace(math.pi, 0, n + 1)
        x, z = w * np.cos(t), spring + 0.30 * np.sin(t)
        v = [*zip(x, z, strict=True), *((q, top) for q in x)]
        k = n + 1
        doors = [(-0.40, 0.17, -0.006, 0.82), (0.006, 0.17, 0.40, 0.82)]
        p.box((-half, f, 0), (half, f + 0.02, 0.17), "trim", TRIM, skip="kblr")
        for q in ((-half, 0.17, -0.40, low), (0.40, 0.17, half, low), (-0.40, 0.82, 0.40, low)):
            quad(p, *q, "trim", TRIM, f)
        p.add(np.array([(q, f, r) for q, r in v]), [(i, i + 1, k + i + 1, k + i) for i in range(n)], "trim", TRIM)
        for x0, x1 in ((-half, -w), (w, half)):
            quad(p, x0, low, x1, top, "trim", TRIM, f)
        for x0, z0, x1, z1 in doors:
            with at(p, (0, f - 0.014, 0)):
                p.box((x0, 0, z0), (x1, 0.014, z1), "trim", TRIM, skip="kf")
                for q in ((x0, z0, x0 + 0.06, z1), (x1 - 0.06, z0, x1, z1), (x0 + 0.06, z0, x1 - 0.06, z0 + 0.075), (x0 + 0.06, z1 - 0.065, x1 - 0.06, z1)):
                    quad(p, *q, "trim", TRIM)
                sunk(p, x0 + 0.06, z0 + 0.075, x1 - 0.06, z1 - 0.065, "trim", TRIM)
                with at(p, (-0.036 if x0 < -0.1 else 0.036, 0, 0.56)):
                    china(p, k=0.62)
        p.bevel_box((-half + 0.01, f - 0.035, low - 0.03), (half - 0.01, f + 0.05, low), 0.008, "trim", TRIM)
        # Inside: two walls that meet in the corner, a lid, shelves
        e = 0.012
        p.poly([(-w - 0.02, f + 0.02, low), (0, -e, low), (0, -e, 2.12), (-w - 0.02, f + 0.02, 2.12)], *inside)
        p.poly([(0, -e, low), (w + 0.02, f + 0.02, low), (w + 0.02, f + 0.02, 2.12), (0, -e, 2.12)], *inside)
        p.poly([(-w - 0.02, f + 0.02, 2.12), (0, -e, 2.12), (w + 0.02, f + 0.02, 2.12)], *inside)
        rim = [(q, f, r) for q, r in [(-w, low), *zip(x, z, strict=True), (w, low)]]
        g = len(rim)
        p.add(np.array([*rim, *((q, f + 0.022, r) for q, _, r in rim)]), [(i + 1, i, g + i, g + i + 1) for i in range(g - 1)], "trim", TRIM)
        for z_ in (low - 0.0, 1.24, 1.53, 1.80):
            u = np.linspace(-1, 1, 9)
            edge = [(0.405 * q, f + 0.03 + (0 if z_ == low else 0.10 * (1 - q * q) ** 1.0)) for q in u]
            shelf = [*edge, (0, -e - 0.002)]
            p.poly([(q, r, z_ + 0.001) for q, r in shelf], "trim", TRIM)
            if z_ > low:
                p.poly([(q, r, z_ - 0.018) for q, r in shelf[::-1]], "trim", TRIM)
                m = len(edge)
                p.add(np.array([*((q, r, z_ - 0.018) for q, r in edge), *((q, r, z_ + 0.001) for q, r in edge)]), [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "trim", TRIM, smooth=True)
        with at(p, (0, f, 0)):  # a cornice under the cove
            moulding(p, -half, half, ((0.0, 2.2), (0.02, 2.205), (0.025, 2.24), (0.06, 2.29), (0.065, top), (0.0, top)), "trim", TRIM)


def kitchen(a: Asset) -> None:
    p = a.near
    radiator(a, "E", 1.80, 6.62, 6, 0.66)
    bowl(a, -0.5, 6.0, 0.14, hang=0.2)
    pushes(p, "E", 1.80, 5.08, (False, False))
    socket(p, "S", 1.4, 4.55)
    socket(p, "W", -2.95, 5.36)  # the refrigerator's
    for x in (-0.55, -2.86):  # over the counter, on the tiles: no skirting to stand out from
        socket(p, "N", x, Y1 + 0.019, 1.12)
    # The milk door: he put two bottles in from outside, she took them out in here. Painted shut since he retired.
    with on(p, "N", 1.24, Y1, 1.02):
        frame(p, -0.19, -0.23, 0.19, 0.23, 0.05, 0.02)
        for q in ((-0.14, -0.18, -0.095, 0.18), (0.095, -0.18, 0.14, 0.18), (-0.095, -0.18, 0.095, -0.13), (-0.095, 0.13, 0.095, 0.18)):
            quad(p, *q, "trim", TRIM, -0.02)
        with at(p, (0, -0.02, 0)):
            sunk(p, -0.095, -0.13, 0.095, 0.13, "trim", TRIM)
        p.box((0.11, -0.034, -0.02), (0.135, -0.02, 0.02), "chrome", BRASS_C, skip="k")
        for z in (-0.12, 0.12):
            p.tube([(-0.143, -0.024, z - 0.02), (-0.143, -0.024, z + 0.02)], 0.005, "metal", 5, BRASS)


def bedroom(a: Asset) -> None:
    p = a.near
    radiator(a, "S", -3.45, Y0, 8, 0.6)
    bowl(a, -3.3, 1.95, 0.14)
    pushes(p, "E", -2.0, 2.76)
    for side, x, y in (("W", X0, 1.3), ("N", -4.42, 3.77), ("E", -2.30, 1.2)):
        socket(p, side, x, y)


def sewing(a: Asset) -> None:
    p = a.near
    p.tube([(-2.14, 0.25, 0), (-2.14, 0.25, CEIL)], 0.017, "metal", 8, SILVER, caps=False)  # the riser that warms the room upstairs, and this one with it
    p.lathe([(0.04, 0), (0.038, 0.01), (0.018, 0.012)], "metal", 10, (-2.14, 0.25, 0), SILVER)
    a.solid_circle((-2.14, 0.25), 0.04)
    bowl(a, -1.55, 1.2, 0.12)
    pushes(p, "E", -0.95, 1.32)
    socket(p, "W", -2.20, 0.9)


def bath(a: Asset) -> None:
    p = a.near
    radiator(a, "W", X0, 5.15, 6, 0.62)
    pushes(p, "S", -3.3, 3.87)
    # A bracket lamp by where the cabinet hangs: white china, a frosted shade, off
    with on(p, "E", -3.05, 5.35, 1.9), at(p, pitch=90):
        p.lathe([(0.055, 0), (0.05, 0.016), (0.022, 0.026), (0.02, 0.05)], "glaze", 9, tint=(0.75, 0.74, 0.7, 0))
    with on(p, "E", -3.05, 5.35, 1.9), at(p, (0, -0.075, 0)):
        p.lathe([(0.0005, -0.115), (0.042, -0.105), (0.052, -0.055), (0.022, 0.02), (0.02, 0.055)], "glaze", 8, tint=GLASS)


def linen(a: Asset) -> None:
    """Four shelves; the linen is the hall's builder's."""
    p = a.near
    for z in (0.5, 0.92, 1.32, 1.72):
        p.box((-1.85, 3.17, z - 0.02), (-1.05, 3.66, z), "trim", TRIM, skip="klr")

