"""What holds the house up: walls, floors, ceilings, doors, windows from within, and what is screwed to them. Everything stands on z 0 = the floor; build.py lifts it."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from kit import Asset, Mesh, Tint, srgb
from layout import CEIL, ENTRY, HOLES, PATHS, ROOMS, X0, X1, Y0, Y1, Hole, bands
from things import at, ball, dim, quad, wall

TRIM: Tint = (0.44, 0.425, 0.385, 0.1)
"""Enamel that was white in 1965."""
DOORS: Tint = (0.25, 0.44, 1.0, 0.12)
"""On `oak`, whose picture is as red as a fox: this takes it back to birch under old varnish, as far as a tint can (blue ends at 1). Any redder and, a step from a lamp that itself has hardly any blue, a door glows like a coal."""
BRASS = srgb("#a87c34", "metal")
BRASS_C = srgb("#b08a40", "chrome")
IVORY = srgb("#cfc4a4", "plastic")
YAW = {"N": 0, "W": 90, "E": -90, "S": 180}


def border(ground: str, *signs: str) -> list[Tint]:
    return [srgb(ground, "paper"), *(srgb(s, "paper") for s in signs)]


STYLE: dict[str, dict] = {
    "living": {"mat": "wallpaper", "tint": (0.47, 0.41, 0.33, 0), "border": border("#7a2f34", "#c8a878", "#5f7048"), "base": TRIM},
    "hall": {"mat": "plaster", "tint": (0.40, 0.345, 0.265, 0), "base": TRIM},
    "dining": {"mat": "wallpaper", "tint": (0.5, 0.42, 0.27, 0), "border": border("#5a7050", "#c8503c", "#e0d6b8"), "base": TRIM},
    "kitchen": {"mat": "wallpaper", "tint": (0.5, 0.42, 0.27, 0), "border": border("#5a7050", "#c8503c", "#e0d6b8"), "base": TRIM},
    "girl": {"mat": "plaster", "tint": (0.33, 0.30, 0.42, 0), "border": border("#34406e", "#d8b84a", "#d8d2c0"), "base": TRIM},
    "bath": {"mat": "plaster", "tint": (0.42, 0.44, 0.38, 0), "base": TRIM},
    "baby": {"mat": "plaster", "tint": (0.5, 0.45, 0.28, 0), "border": border("#d8cfb0", "#6a9a8a", "#d88a5a", "#6a86b0"), "base": TRIM},
    "parents": {"mat": "wallpaper", "tint": (0.44, 0.33, 0.34, 0), "base": TRIM, "crown": True},
    "": {"mat": "plaster", "tint": (0.36, 0.34, 0.3, 0.1), "base": TRIM},
}
CARPET: dict[str, Tint] = {"living": (0.19, 0.135, 0.095, 0), "hall": (0.19, 0.135, 0.095, 0), "girl": (0.2, 0.26, 0.38, 0), "baby": (0.34, 0.36, 0.3, 0), "parents": (0.40, 0.30, 0.27, 0), "girl_closet": (0.2, 0.26, 0.38, 0), "parents_closet": (0.40, 0.30, 0.27, 0)}
LINO: Tint = (0.46, 0.41, 0.32, 0)
SLATE = ("#5a5148", "#6a5c4c", "#4c4a46", "#74604a")


@contextmanager
def on(p: Mesh, side: str, x: float, y: float, z: float = 0, roll: float = 0) -> Iterator[Mesh]:
    """Against a wall, at a place in the plan: side is the wall's (N at the back, S to the street, W the gable, E the garage), its front into the room, x to the right as one looks at it."""
    with at(p, (x, y, z), YAW[side], roll=roll):
        yield p


@contextmanager
def along(p: Mesh, h: Hole) -> Iterator[Mesh]:
    """x along the hole's wall, y through it from its low face to its high one."""
    if h.along == "x":
        with at(p):
            yield p
    else:
        with at(p, (0, 0, 0), 90, scale=(1, -1, 1)):
            yield p


def holes_in(ax: float, ay: float, bx: float, by: float) -> list[tuple[float, float, float, float]]:
    """The holes in a stretch of wall seen from its room, x from its left end; the room lies to the left of the way from a to b, so its left end is b."""
    out, axis = [], "x" if ay == by else "y"
    face, lo, hi = (ay, *sorted((ax, bx))) if axis == "x" else (ax, *sorted((ay, by)))
    start = bx if axis == "x" else by
    for h in HOLES.values():
        if h.along == axis and min(abs(h.lo - face), abs(h.hi - face)) < 1e-6 and h.a > lo - 1e-6 and h.b < hi + 1e-6:
            u, v = sorted((abs(h.a - start), abs(h.b - start)))
            out.append((u, h.z0, v, h.z1))
    return out


def shell(a: Asset) -> None:
    p = a.near
    for name, room in ROOMS.items():
        style = STYLE.get(name, STYLE[""])
        for (ax, ay), (bx, by) in zip(room.poly, (*room.poly[1:], room.poly[0]), strict=True):
            wide = math.hypot(bx - ax, by - ay)
            yaw = math.degrees(math.atan2(ay - by, ax - bx))
            with at(p, (bx, by, 0), yaw):
                holes = holes_in(ax, ay, bx, by)
                wall(p, wide, CEIL, style, holes)
        q = room.poly
        n = len(p.faces)
        p.poly([(x, y, CEIL) for x, y in q[::-1]], "plaster", (0.42, 0.415, 0.385, 0))
        for i in range(n, len(p.faces)):
            p.uvs[i] = p.uvs[i] * 3.1  # sprayed on, and never painted since
        a.floor(q, 0, room.floor)
    for h in HOLES.values():
        hole(p, h)
        if h.kind in ("door", "back"):  # an open leaf stops a body too
            with along(p, h), at(p, *hinge(h)):
                a.solid_box(0.04, -0.02, h.b - h.a - 0.04, 0.02)
        if h.kind not in ("window", "shut"):
            lo, hi = {"front": (-0.06, h.hi), "back": (h.lo, 7.66)}.get(h.kind, (h.lo, h.hi))
            strip = [(h.a, lo), (h.b, lo), (h.b, hi), (h.a, hi)] if h.along == "x" else [(lo, h.a), (hi, h.a), (hi, h.b), (lo, h.b)]
            a.floor(strip, 0, "wood")
    x0, y0, x1, y1 = ENTRY
    a.floors[:] = [f for f in a.floors if f["poly"][0] != [ROOMS["living"].poly[0][0], ROOMS["living"].poly[0][1]]]
    lx0, ly0, lx1, ly1 = *ROOMS["living"].poly[0], *ROOMS["living"].poly[2]
    a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, "tile")
    a.floor([(lx0, ly0), (x0, ly0), (x0, ly1), (lx0, ly1)], 0, "carpet")
    a.floor([(x0, y1), (lx1, y1), (lx1, ly1), (x0, ly1)], 0, "carpet")
    floors(p)
    for axis, lo, hi, u, v in bands():
        a.solid_box(*((u, lo, v, hi) if axis == "x" else (lo, u, hi, v)))
    a.solid_box(-2.6, 6.3, -1.8, 7.6)  # the furnace, all of it


def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a sill board under a window, a leaf in a door."""
    seen = (1,) if h.hi in (X0, Y0) or (h.kind == "shut" and h.lo < 0) and h.along == "y" else (-1,) if h.lo in (X1, Y1) or h is HOLES["coats"] else (-1, 1)
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "window":
            for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)],
                      [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)]):
                p.poly(v, "trim", TRIM)
        else:
            t = 0.016
            p.box((a, lo, 0), (a + t, hi, z1), "trim", TRIM, skip="lbtfk")
            p.box((b - t, lo, 0), (b, hi, z1), "trim", TRIM, skip="rbtfk")
            p.box((a, lo, z1 - t), (b, hi, z1), "trim", TRIM, skip="lrtfk")
            for x0, x1 in ((a, a + t), (b - t, b)):  # the edges a casing leaves in sight
                for y, s in ((lo, 1), (hi, -1)):
                    p.poly([(x0, y, 0), (x1, y, 0), (x1, y, z1), (x0, y, z1)][::s], "trim", TRIM)
            if h.kind == "door":
                m = hi - 0.055 if h.into > 0 else lo + 0.055
                for box in ((a + t, 0, a + t + 0.011, z1 - t), (b - t - 0.011, 0, b - t, z1 - t), (a + t, z1 - t - 0.011, b - t, z1 - t)):
                    p.box((box[0], m - 0.018, box[1]), (box[2], m + 0.018, box[3]), "trim", TRIM, skip="b")
        # Casings
        w, k = 0.062, 0.015
        for y, s in ((lo, -1), (hi, 1)):
            if s not in seen:
                continue
            y0, y1 = sorted((y, y + s * k))
            back = "k" if s < 0 else "f"
            foot = z0 if h.kind == "window" else 0
            casing(p, a, b, foot, z1, y, s)
            if h.kind == "window":  # the stool, and the board under it
                y0, y1 = sorted((y - s * 0.02, y + s * 0.055))
                p.bevel_box((a - w - 0.03, y0, z0 - 0.022), (b + w + 0.03, y1, z0 + 0.003), 0.007, "trim", TRIM)
                y0, y1 = sorted((y, y + s * k))
                p.box((a - w, y0, z0 - 0.085), (b + w, y1, z0 - 0.022), "trim", TRIM, skip=back + "t")
        if h.kind in ("door", "shut", "back"):
            hang(p, h)
        if h.kind == "cased":  # the bar between two floors
            mat, tint = ("oak", DOORS) if h.along == "y" else ("metal", BRASS)
            q = [(lo - 0.008, 0.0), (lo + 0.004, 0.006), ((lo + hi) / 2, 0.008), (hi - 0.004, 0.006), (hi + 0.008, 0.0)]  # from floor to floor: beside a narrower one there was nothing
            p.add(np.array([(x, y, z) for y, z in q for x in (a, b)]), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(4)], mat, tint, smooth=True)
        elif h.kind in ("door", "shut", "sliding", "bifold", "back"):
            p.box((a, lo, 0), (b, hi, 0.006), "oak", dim(DOORS, 0.8), skip="blr")


CASING = ((-0.002, 0.0), (-0.002, 0.021), (0.004, 0.0245), (0.009, 0.022), (0.0125, 0.015), (0.051, 0.015), (0.055, 0.019), (0.061, 0.0145), (0.066, 0.013))
"""A board round a hole, from its outer edge in: how far, and how far off the wall. A raised band, a flat, a bead."""


def casing(p: Mesh, a: float, b: float, foot: float, top: float, y: float, s: int, w: float = 0.062) -> None:
    """Up one side of a hole, over it and down the other, mitred; darker where hands and feet come by. s: which way from y the room lies."""
    n, m = len(CASING), 6 if foot == 0 else 4
    way = lambda i: ((a - w + i, foot), (a - w + i, foot + 0.35), (a - w + i, top + w - i), (b + w - i, top + w - i), (b + w - i, foot + 0.35), (b + w - i, foot))
    v = np.array([(x, y + s * d, z) for i, d in CASING for k, (x, z) in enumerate(way(i)) if m == 6 or k not in (1, 4)])
    dirt = np.array([dim(TRIM, 0.78 if m == 6 and k in (0, 5) else 1) for k in range(m)] * n)
    f = [(j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1, j * m + i + 1) for j in range(n - 1) for i in range(m - 1)]
    p.add(v, f if s < 0 else [q[::-1] for q in f], "trim", dirt, smooth=True)


def hinge(h: Hole) -> tuple[tuple[float, float, float], float]:
    """Where a leaf turns, and which way it points."""
    turn = {(-1, 1): h.swing, (-1, -1): -h.swing, (1, 1): 180 - h.swing, (1, -1): 180 + h.swing}[(h.hinge, h.into)]
    return (h.a + 0.02 if h.hinge < 0 else h.b - 0.02, (h.hi if h.into > 0 else h.lo) - h.into * 0.022, 0), turn


def hang(p: Mesh, h: Hole) -> None:
    """A leaf on its hinges, in the hole's own frame."""
    face = h.hi if h.into > 0 else h.lo
    turn = {(-1, 1): h.swing, (-1, -1): -h.swing, (1, 1): 180 - h.swing, (1, -1): 180 + h.swing}[(h.hinge, h.into)]
    pivot = h.a + 0.02 if h.hinge < 0 else h.b - 0.02
    if h.swing == 0:
        face = h.lo if h.lo in (X1, Y1) or h is HOLES["coats"] else h.hi  # shut: near the face of the room it is seen from
        s = 1 if face == h.lo else -1
        with at(p, (pivot, face + s * 0.03, 0), turn):
            leaf(p, h.b - h.a - 0.04, h.z1 - 0.025, louvred=(h.a, h.b) == (6.40, 7.10), sides=(s if turn % 360 else -s,))  # its other side nobody sees
        return
    with at(p, (pivot, face - h.into * 0.022, 0), turn):
        (back_leaf if h.kind == "back" else leaf)(p, h.b - h.a - 0.04, h.z1 - 0.025)
        for z in (0.2, 1.72):  # its hinges
            p.tube([(-0.002, h.into * (-1 if h.hinge > 0 else 1) * 0.02, z), (-0.002, h.into * (-1 if h.hinge > 0 else 1) * 0.02, z + 0.09)], 0.006, "metal", 5, BRASS)


def leaf(p: Mesh, w: float, h: float, louvred: bool = False, tint: Tint = DOORS, mat: str = "oak", t: float = 0.0175, sides: tuple[int, ...] = (-1, 1)) -> None:
    """A flush door of 1965 from its hinge along x, birch veneer gone the colour of tea; knobs on both sides."""
    if louvred:
        m = 0.075
        for x0, z0, x1, z1 in ((0, 0.012, m, h), (w - m, 0.012, w, h), (m, 0.012, w - m, 0.16), (m, 0.98, w - m, 1.08), (m, h - 0.1, w - m, h)):
            p.box((x0, -t, z0), (x1, t, z1), mat, tint)
        for a, b in ((0.16, 0.98), (1.08, h - 0.1)):
            # Something dark behind the slats: there is no furnace, and from above one would see through them and out of the house.
            p.box((m, -0.002, a), (w - m, 0.002, b), "rubber", srgb("#0c0b0a", "rubber"))
            n = round((b - a) / 0.042)
            for i in range(n):
                z = a + (b - a) * i / n
                p.poly([(m, t * 0.7, z), (w - m, t * 0.7, z), (w - m, -t * 0.7, z + 0.045), (m, -t * 0.7, z + 0.045)], mat, dim(tint, 0.95))
                p.poly([(m, t * 0.7, z), (m, -t * 0.7, z + 0.045), (w - m, -t * 0.7, z + 0.045), (w - m, t * 0.7, z)], mat, dim(tint, 0.95))
    else:
        p.box((0, -t, 0.012), (w, t, h), mat, tint, skip="fk")
        # What hands, shoulders and a tricycle have done to it in thirty years: pale where it is rubbed, grey round the knob, dark at its foot
        x, z = np.meshgrid(np.array((0, 0.06, 0.22, 0.40, 0.56, 0.68, 0.76, 0.84, 0.92, 1.0)) * w, (0.012, 0.05, 0.16, 0.34, 0.60, 0.80, 0.90, 0.98, 1.08, 1.24, 1.60, h))
        n, m = x.shape[1], x.shape[0]
        for s in sides:
            hand = np.exp(-(((x - w + 0.09) / 0.085) ** 2 + ((z - 1.02) / 0.15) ** 2))
            low = np.clip((0.20 - z) / 0.19, 0, 1)
            k = (1 - 0.34 * hand - 0.26 * low) * (1 + 0.07 * np.sin(x * 7 + s + w * 20) * np.sin(z * 2.3 + s * 2) + 0.05 * np.clip(z - 1.1, 0, 1))
            hue = np.stack([tint[0] * k, tint[1] * k * (1 - 0.04 * hand), tint[2] * k * (1 - 0.10 * hand), np.full(x.shape, tint[3]) + 0.25 * hand + 0.1 * low], -1)
            f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[::-s] for j in range(m - 1) for i in range(n - 1)]
            p.add(np.stack([x, np.full(x.shape, s * t), z], -1).reshape(-1, 3), f, mat, hue.reshape(-1, 4))
    knobs(p, w - 0.06, 0.94, t)


def back_leaf(p: Mesh, w: float, h: float, t: float = 0.0215) -> None:
    """The kitchen's door to the yard: nine panes over two sunk panels, painted as often as the kitchen was; a bolt, a chain, a rubber lip along its foot, and round the knob the paint gone to wood."""
    paint = srgb("#c9c4ae", "trim")
    st, mid, low, top = 0.105, 0.98, 0.21, h - 0.115
    for x0, z0, x1, z1 in ((0, 0.012, st, h), (w - st, 0.012, w, h), (st, 0.012, w - st, low), (st, mid - 0.075, w - st, mid + 0.055), (st, top, w - st, h), (w / 2 - 0.045, low, w / 2 + 0.045, mid - 0.075)):
        p.box((x0, -t, z0), (x1, t, z1), "trim", dim(paint, 0.82 if z1 < 0.3 else 1.0))
    for x0, x1 in ((st, w / 2 - 0.045), (w / 2 + 0.045, w - st)):  # panels: a sunk field, its edge falling in
        a, b, c, e = x0, x1, low, mid - 0.075
        for s in (-1, 1):
            q = [(a, s * t, c), (b, s * t, c), (b, s * t, e), (a, s * t, e)] + [(a + 0.014, s * (t - 0.013), c + 0.014), (b - 0.014, s * (t - 0.013), c + 0.014), (b - 0.014, s * (t - 0.013), e - 0.014), (a + 0.014, s * (t - 0.013), e - 0.014)]
            f = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]
            p.add(np.array(q), f if s < 0 else [k[::-1] for k in f], "trim", np.array([paint] * 4 + [dim(paint, 0.9)] * 4))
    a, b, c, e = st, w - st, mid + 0.055, top
    for k in (1, 2):
        x, z = a + (b - a) * k / 3, c + (e - c) * k / 3
        p.box((x - 0.011, -t * 0.8, c), (x + 0.011, t * 0.8, e), "trim", paint, skip="bt")
        p.box((a, -t * 0.7, z - 0.011), (b, t * 0.7, z + 0.011), "trim", paint, skip="lr")
    p.clear(points=[(a, 0, c), (b, 0, c), (b, 0, e), (a, 0, e)])
    p.box((0.01, -t - 0.004, 0.004), (w - 0.01, -t, 0.04), "rubber")
    raw = srgb("#8a6a48", "trim")
    for s in (-1, 1):  # paint worn through where a hand goes
        q = np.arange(16) / 16 * 2 * math.pi
        p.poly([(w - 0.055 + (0.040 + 0.006 * math.sin(3 * v)) * math.cos(v), s * (t + 0.0004), 0.95 + (0.062 + 0.01 * math.sin(2 * v + 1)) * math.sin(v)) for v in q[::-s]], "trim", raw)
        with at(p, (w - 0.055, s * t, 1.12), pitch=90 if s < 0 else -90):
            p.lathe([(0.028, 0), (0.0275, 0.005), (0.024, 0.011), (0.0004, 0.0125)], "chrome", 18, tint=BRASS_C)
    knobs(p, w - 0.055, 0.94, t)
    with at(p, (0, -t, 0)):  # its chain, let down
        p.bevel_box((w - 0.09, -0.008, 1.335), (w - 0.012, 0, 1.36), 0.003, "chrome", BRASS_C)
        p.tube([(w - 0.082, -0.012, 1.345), (w - 0.084, -0.011, 1.27), (w - 0.080, -0.011, 1.19)], 0.0032, "chrome", 6, BRASS_C)


def knobs(p: Mesh, x: float, z: float, t: float, sides: Sequence[int] = (-1, 1)) -> None:
    for s in sides:
        with at(p, (x, s * t, z), pitch=90 if s < 0 else -90):
            p.lathe([(0.032, 0), (0.0295, 0.0045), (0.0118, 0.0085), (0.0112, 0.027), (0.0245, 0.0365), (0.0275, 0.0465), (0.0215, 0.0575), (0.0005, 0.0625)], "chrome", 14, tint=BRASS_C)


def tread(x: float, y: float) -> float:
    """0 to 1: how worn the floor is there."""
    best = 9.0
    for way in PATHS:
        for (ax, ay), (bx, by) in pairwise(way):
            d = np.array([bx - ax, by - ay])
            s = float(np.clip(((x - ax) * d[0] + (y - ay) * d[1]) / (d @ d), 0, 1))
            best = min(best, math.hypot(x - ax - d[0] * s, y - ay - d[1] * s))
    return float(np.exp(-((best / 0.34) ** 2)))


def floors(p: Mesh) -> None:
    for name, room in ROOMS.items():
        xs, ys = [q[0] for q in room.poly], [q[1] for q in room.poly]
        for x0, y0, x1, y1 in cut(name):
            if room.floor == "carpet":
                nx, ny = max(1, round((x1 - x0) / 0.3)), max(1, round((y1 - y0) / 0.3))
                gx, gy = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
                t = CARPET[name]
                tints = []
                for x, y in zip(gx.ravel(), gy.ravel()):
                    worn = tread(float(x), float(y))
                    edge = min(x - min(xs), max(xs) - x, y - min(ys), max(ys) - y)  # the pile stands up by the walls
                    k = (1 + 0.32 * worn) * (0.86 + 0.14 * min(1, max(0, edge) / 0.35))
                    tints.append((min(1, t[0] * k * (1 + 0.05 * worn)), min(1, t[1] * k), min(1, t[2] * k * (1 - 0.05 * worn)), 0.1 + 0.35 * worn))
                n = nx + 1
                p.add(np.c_[gx.ravel(), gy.ravel(), gx.ravel() * 0], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(ny) for i in range(nx)], "carpet", np.array(tints), smooth=False)
            elif name == "coats":
                quadrat(p, x0, y0, x1, y1, "oak", dim(DOORS, 0.8))
            elif name == "bath":  # small white hexagons, by now: a plain ground and rows of darker ones
                quadrat(p, x0, y0, x1, y1, "linoleum", (0.42, 0.42, 0.4, 0.1))
                n = 0
                for j in range(int((y1 - y0) / 0.15)):
                    for i in range(int((x1 - x0) / 0.15)):
                        if (i + j) % 2 == 0:
                            x, y = x0 + 0.075 + i * 0.15, y0 + 0.075 + j * 0.15
                            p.poly([(x + 0.03 * math.cos(q), y + 0.03 * math.sin(q), 0.0012) for q in np.arange(4) * math.pi / 2], "linoleum", srgb("#a86a68", "linoleum"))
                            n += 1
            else:  # squares pressed to look like tiles, laid by himself: one row does not run true
                nx, ny = max(1, round((x1 - x0) / 0.305)), max(1, round((y1 - y0) / 0.305))
                gx, gy = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
                for j in range(ny):
                    for i in range(nx):
                        worn = tread((gx[i] + gx[i + 1]) / 2, (gy[j] + gy[j + 1]) / 2)
                        k = (1.0 if (i + j) % 2 else 0.78) * (1 - 0.1 * worn) * (1 + 0.04 * math.sin(i * 7.1 + j * 3.3))
                        p.poly([(gx[i], gy[j], 0), (gx[i + 1], gy[j], 0), (gx[i + 1], gy[j + 1], 0), (gx[i], gy[j + 1], 0)], "linoleum", (*dim(LINO, k)[:3], 0.1 + 0.3 * worn))


def quadrat(p: Mesh, x0: float, y0: float, x1: float, y1: float, mat: str, tint: Tint) -> None:
    p.poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], mat, tint)


def cut(name: str) -> list[tuple[float, float, float, float]]:
    """A room's floor in rectangles."""
    if name == "living":
        (x0, y0), (x1, y1) = ROOMS[name].poly[0], ROOMS[name].poly[2]
        ex, _, _, ey = ENTRY
        return [(x0, y0, ex, ey), (x0, ey, x1, y1)]
    if name == "dining":
        q = ROOMS[name].poly
        return [(q[0][0], q[0][1], q[1][0], q[4][1]), (q[4][0], q[4][1], q[2][0], q[2][1])]
    if name == "girl":
        q = ROOMS[name].poly
        return [(q[0][0], q[0][1], q[1][0], q[4][1]), (q[4][0], q[4][1], q[2][0], q[2][1])]
    return [(*ROOMS[name].poly[0], *ROOMS[name].poly[2])]


# --- Screwed to the walls
def outlet(p: Mesh, side: str, x: float, y: float, z: float = 0.3) -> None:
    dark, wear = srgb("#1a1814", "plastic"), dim(IVORY, 0.9)
    with on(p, side, x, y, z):
        p.bevel_box((-0.035, -0.006, -0.057), (0.035, 0.001, 0.057), 0.0022, "plastic", IVORY)
        for dz in (-0.022, 0.022):
            t = np.arange(12) / 12 * 2 * math.pi
            o = np.c_[0.0165 * np.cos(t), np.clip(0.0165 * np.sin(t), -0.0142, 0.0142)]
            p.poly([(u, -0.0064, dz + v) for u, v in o * 1.06], "plastic", dim(IVORY, 0.45))
            p.poly([(u, -0.0068, dz + v) for u, v in o], "plastic", wear)
            for dx, h in ((-0.0064, 0.0052), (0.0064, 0.0042)):
                quad(p, dx - 0.0012, dz + 0.0015 - h, dx + 0.0012, dz + 0.0015 + h, "plastic", dark, -0.0071)
            p.poly([(0.0024 * math.cos(q), -0.0071, dz - 0.0095 + 0.0024 * math.sin(q)) for q in np.arange(6) * math.pi / 3], "plastic", dark)
        p.poly([(0.003 * math.cos(q), -0.0066, 0.003 * math.sin(q)) for q in np.arange(7) * math.pi / 3.5], "metal", srgb("#8a8270", "metal"))


def switch(p: Mesh, side: str, x: float, y: float, n: int = 1, up: Sequence[int] = (1,)) -> None:
    with on(p, side, x, y, 1.18):
        w = 0.035 + 0.023 * (n - 1)
        p.bevel_box((-w, -0.006, -0.057), (w, 0.001, 0.057), 0.0022, "plastic", IVORY)
        for i in range(n):
            s = 1 if up[i % len(up)] else -1
            dx = (i - (n - 1) / 2) * 0.046
            quad(p, dx - 0.0052, -0.0122, dx + 0.0052, 0.0122, "plastic", dim(IVORY, 0.4), -0.0064)
            v = [(dx + a * 0.0042 * k, yy, zz * s + b * 0.0058 * k) for k, yy, zz in ((1.0, -0.0055, 0.0), (0.82, -0.0185, 0.0085)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            p.add(np.array(v), [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], "plastic", dim(IVORY, 1.08))
            for dz in (-0.03, 0.03):
                p.poly([(dx + 0.003 * math.cos(q), -0.0066, dz + 0.003 * math.sin(q)) for q in np.arange(7) * math.pi / 3.5], "metal", srgb("#8a8270", "metal"))


def register(p: Mesh, side: str, x: float, y: float, w: float = 0.3, floor: bool = True) -> None:
    """Where the furnace breathes out: a grille in the floor by the wall, or low in it."""
    tint = srgb("#8a7a60", "metal")
    with on(p, side, x, y, 0):
        if floor:
            p.box((-w / 2, -0.24, 0), (w / 2, -0.13, 0.006), "metal", tint, skip="b")
            n = round(w / 0.022)
            for i in range(1, n):
                u = -w / 2 + w * i / n
                p.poly([(u - 0.004, -0.23, 0.0066), (u + 0.004, -0.23, 0.0066), (u + 0.004, -0.14, 0.0066), (u - 0.004, -0.14, 0.0066)], "metal", (0.02, 0.02, 0.02, 0))
        else:
            p.box((-w / 2, -0.012, 0.12), (w / 2, 0, 0.36), "metal", tint, skip="k")
            for i in range(9):
                quad(p, -w / 2 + 0.02, 0.14 + 0.023 * i, w / 2 - 0.02, 0.15 + 0.023 * i, "metal", (0.03, 0.03, 0.03, 0), -0.0125)


def fittings(p: Mesh) -> None:
    """Sockets where the code of 1965 wanted them, switches by the doors, grilles under the windows, a thermostat, a smoke alarm of later date."""
    for side, x, y in (("W", -4.40, 1.98), ("S", -0.85, 0.18), ("N", -3.95, 4.30), ("N", -1.0, 4.30), ("E", 0.95, 1.80), ("W", -8.82, 1.7), ("E", -6.10, 1.2), ("N", -5.5, 7.42), ("W", -8.82, 5.2), ("E", 3.72, 1.0), ("N", -7.6, 4.30), ("S", 3.4, 0.18), ("S", -6.4, 0.18)):
        outlet(p, side, x, y)
    outlet(p, "N", 0.98, 7.42, 1.12)
    outlet(p, "E", 3.716, 6.93, 1.13)
    outlet(p, "S", -8.5, 3.35)
    switch(p, "E", 0.95, 2.32, 3, (0, 1, 0))
    switch(p, "N", 0.42, 4.30, 1, (0,))
    switch(p, "S", -0.62, 0.18, 2, (1, 0))  # porch and stoop, by the door's latch
    switch(p, "S", 1.785, 4.40, 1, (0,))
    switch(p, "S", -4.75, 3.35, 1, (0,))
    switch(p, "E", -6.10, 2.38, 1, (0,))
    switch(p, "E", -4.50, 3.06, 1, (0,))
    switch(p, "S", -4.50, 4.40, 1, (0,))
    switch(p, "S", -7.30, 4.40, 1, (0,))
    register(p, "S", -2.9, 0.18, 0.36)
    register(p, "S", 2.5, 0.18, 0.3)
    register(p, "N", -3.5, 7.42, 0.3)
    register(p, "N", -7.5, 7.42, 0.3)
    register(p, "S", -7.4, 0.18, 0.3)
    register(p, "S", -7.9, 3.35, 0.5, floor=False)  # the cold air goes back here
    with on(p, "S", -6.07, 3.35, 1.45), at(p, pitch=90):  # thermostat, round and gold
        p.lathe([(0.042, 0), (0.042, 0.02), (0.034, 0.03), (0.0005, 0.032)], "metal", 14, tint=BRASS)
    with at(p, (-5.6, 3.83, CEIL), pitch=180):
        p.lathe([(0.07, 0), (0.068, 0.025), (0.05, 0.035), (0.0005, 0.036)], "plastic", 14, tint=(0.85, 0.84, 0.78, 0))
        ball(p, (0.03, 0, 0.036), 0.003, "lit", (1, 0.02, 0.01, 0.4), 4, 2)
