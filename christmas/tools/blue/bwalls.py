"""What holds the quiet man's house up: walls with their paint, paper and mouldings, floors, ceilings, windows from within, doors. As tools/gran/gwalls.py, for a cape of 1952 that a couple made theirs in 1978 and that has been kept
so since: off-white walls, the woodwork of the living room in the grey blue that was in every magazine that year, six-panelled doors, moulded casings with mitred corners.
Everything stands on z 0 = the floor; bbuild.py lifts it. `room` builds one room, so that no two need the same style."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from bplan import (
    CEIL,
    HOLES,
    LIP,
    PATHS,
    ROOMS,
    X0,
    Y0,
    Hole,
    open_,
    rects,
    solid,
    way,
    within,
)
from kit import Asset, Mesh, Tint, srgb
from shell import coat, lay
from things import at, dim, patch, quad

WHITE: Tint = (0.47, 0.467, 0.445, 0)
"""Ceilings."""
TRIM: Tint = (0.475, 0.465, 0.43, 0.04)
"""Enamel, off-white, touched up every few years with what was left in the tin."""
COLONIAL = srgb("#6f8191", "trim")
"""The blue of the living room's woodwork and of the kitchen's cupboards. She mixed it."""
STEEL, STEEL_C = srgb("#a9a79f", "metal"), srgb("#b9b6ab", "chrome")
"""Hinges, and the knobs: brushed, one kind in the whole house."""
BRASS_C = srgb("#a98d4e", "chrome")
OAK: Tint = (0.43, 0.47, 0.54, 0.04)
BLUE_DOOR = coat("#1c2c4c")
"""As the front door is painted in `blue()`."""
CASING = 0.07

# Mouldings: how far they stand out of the wall and how high, from the bottom up
SKIRT = ((0.015, 0.0), (0.015, 0.072), (0.011, 0.078), (0.0125, 0.084), (0.0065, 0.096), (0.0, 0.1))
CHAIR = ((0.0, 0.795), (0.008, 0.8), (0.011, 0.815), (0.022, 0.83), (0.025, 0.845), (0.02, 0.855), (0.0, 0.857))
CROWN = ((0.0, CEIL - 0.078), (0.009, CEIL - 0.076), (0.013, CEIL - 0.064), (0.026, CEIL - 0.045), (0.047, CEIL - 0.027), (0.056, CEIL - 0.014), (0.056, CEIL))
BEAD = ((0.0, 1.245), (0.01, 1.247), (0.013, 1.258), (0.008, 1.268), (0.0, 1.27))
CASE = ((-0.005, 0.0), (-0.005, 0.009), (0.002, 0.0125), (0.008, 0.0095), (0.04, 0.013), (0.05, 0.0185), (0.064, 0.0185), (0.07, 0.013), (0.07, 0.0))
"""A casing across: from its edge at the opening outward, and how far it stands out."""
AROUND = 0.29
"""How far the brick goes round the fire's opening."""
LOW = 0.085
"""Walls begin behind the skirting."""

PALE: Tint = srgb("#dcd8cb", "plaster")
STYLE: dict[str, dict] = {
    # bands: what covers the wall from where to where, the later over the earlier; mould: (profile, material, tint); trim: the woodwork's colour
    "living": {"bands": [(0, 9, "plaster", PALE)], "mould": [(SKIRT, "trim", COLONIAL), (CHAIR, "trim", COLONIAL), (CROWN, "trim", COLONIAL)], "trim": COLONIAL},
    "hall": {"bands": [(0, 9, "plaster", srgb("#d3d0c5", "plaster"))], "mould": [(SKIRT, "trim", TRIM)]},
    "music": {"bands": [(0, 9, "wallpaper_small", srgb("#9fb3c8", "wallpaper_small"))], "mould": [(SKIRT, "trim", TRIM), (CROWN, "trim", TRIM)]},
    "bedroom": {"bands": [(0, 9, "plaster", srgb("#cfd0cc", "plaster"))], "mould": [(SKIRT, "trim", TRIM)], "W": {"bands": [(0, 9, "wallpaper", srgb("#93a3b4", "wallpaper"))]}},
    "kitchen": {"bands": [(0, 9, "plaster", srgb("#ddd6c0", "plaster"))], "mould": [(SKIRT, "trim", TRIM)]},
    "bath": {"bands": [(0, 9, "plaster", srgb("#d2d5d3", "plaster")), (0, 1.25, "tile", (0.515, 0.52, 0.53, 0)), (0.99, 1.098, "glaze", srgb("#5f7c98", "glaze"))], "mould": [(BEAD, "glaze", srgb("#dcdcd6", "glaze"))], "low": 0.0},
    "closet": {"bands": [(0, 9, "plaster", srgb("#c4bfb0", "plaster"))], "mould": [(SKIRT, "trim", TRIM)]},
}
FINER = {"tile": 1.39}
"""Tiles are 108 mm here (four and a quarter inches) and not 150."""


@contextmanager
def along(p: Mesh, h: Hole) -> Iterator[Mesh]:
    """x along the hole's wall, y through it from its low face to its high one."""
    with at(p) if h.along == "x" else at(p, (0, 0, 0), 90, scale=(1, -1, 1)):
        yield p


def holes_in(ax: float, ay: float, bx: float, by: float) -> list[tuple[float, float, float, float]]:
    """The holes in a stretch of wall seen from its room, x from its left end; the room lies to the left of the way from a to b, so its left end is b."""
    out, axis = [], "x" if ay == by else "y"
    face, lo, hi = (ay, *sorted((ax, bx))) if axis == "x" else (ax, *sorted((ay, by)))
    start = bx if axis == "x" else by
    for h in HOLES.values():
        if h.along == axis and min(abs(h.lo - face), abs(h.hi - face)) < 1e-6 and h.a > lo - 1e-6 and h.b < hi + 1e-6:
            if h.kind == "shut" and abs((h.hi if h.into > 0 else h.lo) - face) > 1e-6:
                continue  # nothing to see from this side
            u, v = sorted((abs(h.a - start), abs(h.b - start)))
            out.append((u, h.z0, v, h.z1))
    return out


def facing(h: Hole, s: int) -> str:
    """The room on one side of a hole, "" for the street and the voids."""
    m, q = (h.a + h.b) / 2, h.hi + 0.02 if s > 0 else h.lo - 0.02
    return next((n for n, r in ROOMS.items() if within(r.poly, *((m, q) if h.along == "x" else (q, m)))), "")


def trim_of(name: str) -> Tint:
    return STYLE.get(name, {}).get("trim", TRIM)


# --- Walls
def moulding(p: Mesh, x0: float, x1: float, prof: Sequence[tuple[float, float]], mat: str, tint: Tint, e0: int = 0, e1: int = 0) -> None:
    """A profile drawn along a wall. e0, e1: what happens at its ends: 1 mitred into a corner of the room, -1 round a corner that juts out, 0 sawn off."""
    n = len(prof)
    v = [(x0 + e0 * d, -d, z) for d, z in prof] + [(x1 - e1 * d, -d, z) for d, z in prof]
    p.add(np.array(v), [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], mat, tint)
    for e, turn, base in ((e0, 1, 0), (e1, -1, n)):
        if e == 0 and prof is not SKIRT:  # that one ends against a casing thicker than it is
            q = v[base : base + n]
            p.poly((q if prof[0][0] == 0 else [*q, (q[0][0], 0, prof[0][1])])[::turn], mat, tint)


def dress(p: Mesh, wide: float, style: dict, holes: Sequence[tuple[float, float, float, float]], e0: int = 1, e1: int = 1, side: str = "", top: float = CEIL) -> None:
    """One wall along x at y 0, seen from -y: what it is covered with, and the mouldings on it, which stop at the casings of doors and windows."""
    style = style | style.get(side, {})
    first = len(p.faces)
    skins = [(-1e9, a, 1e9, b, mat, tint) for a, b, mat, tint in style["bands"]]
    low = 0.0 if any(h[1] < 0.01 for h in holes) else style.get("low", LOW if style["mould"] else 0.0)
    lay(p, low, [(0, top), (wide, top)], holes, skins)
    for i in range(first, len(p.faces)):
        if k := FINER.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k
    w = CASING
    for prof, mat, tint in style["mould"]:
        z0, z1 = min(q[1] for q in prof), max(q[1] for q in prof)
        wide_ = lambda d: AROUND if d < 0.8 else w  # the fire's bricks
        gaps = sorted((a - wide_(d), b + wide_(d)) for a, c, b, d in holes if c - (0.09 if c > 0 else 0) < z1 - 0.002 and (d + w if d > 0.8 else 1.09) > z0 + 0.002)
        x, e = 0.0, e0
        for a, b in [*gaps, (wide, wide)]:
            last = a == wide
            if a - x > 0.012:
                moulding(p, x, a, prof, mat, tint, e, e1 if last else 0)
            x, e = b, 0


def frame(p: Mesh, x0: float, z0: float, x1: float, z1: float, w: float, out: float, mat: str = "trim", tint: Tint = TRIM) -> None:
    """A thin moulding laid as a frame: rises to its middle, falls again."""
    v = [(x, -d, z) for q, d in ((0, 0.0), (w * 0.45, out), (w, 0.0)) for x, z in ((x0 + q, z0 + q), (x1 - q, z0 + q), (x1 - q, z1 - q), (x0 + q, z1 - q))]
    p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in (0, 1) for i in range(4)], mat, tint)


def corner(poly: Sequence[tuple[float, float]], i: int) -> int:
    """1 where the walls meet in a corner of the room, -1 where they jut into it."""
    (ax, ay), (bx, by), (cx, cy) = (poly[(i + k) % len(poly)] for k in (-1, 0, 1))
    return 1 if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) > 0 else -1


def room(a: Asset, name: str) -> None:
    """Walls, ceiling, floor of one room, and the holes that belong to it."""
    p, q, style = a.near, ROOMS[name].poly, STYLE[name]
    n = len(q)
    for i in range(n):
        (ax, ay), (bx, by) = q[i], q[(i + 1) % n]
        yaw = round(math.degrees(math.atan2(ay - by, ax - bx)))
        with at(p, (bx, by, 0), yaw):
            dress(p, math.hypot(bx - ax, by - ay), style, holes_in(ax, ay, bx, by), corner(q, (i + 1) % n), corner(q, i), {0: "N", 90: "W", -90: "E"}.get(yaw, "S"))
    sheet(p, rects(q), CEIL, "plaster", WHITE, down=True)
    under(p, name)
    a.floor(q, 0, ROOMS[name].floor)
    for h in HOLES.values():
        if mine(h) == name:
            hole(p, h)
            if h.kind in ("door", "front", "back"):  # an open leaf stops a body too
                with along(p, h), at(p, *hinge(h)):
                    a.solid_box(0.04, -0.02, h.b - h.a - 0.04, 0.02)
            if open_(h):
                x0, y0, x1, y1 = way(h)
                a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, "wood")


def mine(h: Hole) -> str:
    """The room a hole is built with: the one its leaf opens into, else the one its high face looks into, else the other."""
    if h is HOLES["to_living"] or h is HOLES["to_table"]:
        return "living"
    return facing(h, h.into) if h.kind in ("door", "shut") else facing(h, 1) or facing(h, -1)


def walls(a: Asset) -> None:
    """What stops a body, all rooms together."""
    for b in solid():
        a.solid_box(*b)
    a.solid_box(0.53, 0.2, 0.95, 0.98)  # the pocket behind the leaf that stands open: a body got in there and did not come out


# --- Floors
def sheet(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], z: float, mat: str, tint: Tint, down: bool = False) -> None:
    for x0, y0, x1, y1 in boxes:
        p.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)][:: -1 if down else 1], mat, tint)


def tread(x: float, y: float) -> float:
    """0 to 1: how worn the floor is there."""
    best = 9.0
    for road in PATHS:
        for (ax, ay), (bx, by) in pairwise(road):
            d = np.array([bx - ax, by - ay])
            s = float(np.clip(((x - ax) * d[0] + (y - ay) * d[1]) / (d @ d), 0, 1))
            best = min(best, math.hypot(x - ax - d[0] * s, y - ay - d[1] * s))
    return float(np.exp(-((best / 0.34) ** 2)))


def strips(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], seed: int, tint: Tint = OAK, wide: float = 0.0572) -> None:
    """Oak strips of two inches and a quarter along x: boards of all lengths, joints staggered, no two of one colour. They share their corners, so that the light on them has no seams."""
    rng = np.random.default_rng(seed)
    for x0, y0, x1, y1 in boxes:
        n = max(1, round((y1 - y0) / wide))
        rows: list[list[float]] = []
        for _ in range(n):
            cuts, x = [x0], x0 + rng.uniform(0.3, 2.6)
            while x < x1 - 0.2:
                if not (rows and min(abs(x - c) for c in rows[-1]) < 0.14):
                    cuts.append(round(float(x), 4))
                x += rng.uniform(1.1, 2.9)
            rows.append([*cuts, x1])
        index: dict[tuple[float, int], int] = {}
        faces, tints, uvs = [], [], []
        for j, cuts in enumerate(rows):
            lines = [sorted({*(rows[k] if k >= 0 else []), *(rows[k + 1] if k + 1 < n else [])}) for k in (j - 1, j)]
            for a, b in pairwise(cuts):
                corners = [(x, j) for x in lines[0] if a <= x <= b] + [(x, j + 1) for x in lines[1][::-1] if a <= x <= b]
                faces.append([index.setdefault(c, len(index)) for c in corners])
                k, warm, du, dv = rng.normal(1, 0.1), rng.normal(0, 0.03), rng.uniform(0, 5), rng.uniform(0, 5)
                pos = [(x, y0 + (y1 - y0) * i / n) for x, i in corners]
                tints.append(np.array([(tint[0] * k * (1 + warm) * (1 + 0.07 * w), tint[1] * k * (1 + 0.055 * w), tint[2] * k * (1 - warm) * (1 + 0.03 * w), 0.04 + 0.16 * w) for w in (tread(*q) for q in pos)]))
                uvs.append(np.array([(y + du, x + dv) for x, y in pos]))
        first = len(p.faces)
        patch(p, np.array([(x, y0 + (y1 - y0) * i / n, 0) for x, i in index]), faces, "oak", tints, smooth=False)
        p.uvs[first:] = uvs


def pile(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], tint: Tint, swath: float = 0.0, along_x: bool = False, step: float = 0.36) -> None:
    """Carpet from wall to wall, flatter where one walks. swath: he has been over it with the vacuum cleaner, up and down, so wide each time, and nobody has walked on it since but him."""
    for x0, y0, x1, y1 in boxes:
        nx, ny = (max(1, round((v - u) / (swath if swath and k else step))) for u, v, k in ((x0, x1, not along_x), (y0, y1, along_x)))
        gx, gy = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
        spots = np.c_[gx.ravel(), gy.ravel()]
        worn = np.array([tread(*q) for q in spots])
        cells = [(i, j) for j in range(ny) for i in range(nx)]
        faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for i, j in cells]
        lean = lambda i, j: 1 + 0.045 * (-1) ** (j if along_x else i) if swath else 1.0
        tints = [np.array([(*(c * lean(*cell) * (1 - 0.1 * worn[k]) for c in tint[:3]), 0.12 * worn[k]) for k in f]) for cell, f in zip(cells, faces, strict=True)]
        patch(p, np.c_[spots, 0 * worn], faces, "carpet", tints, smooth=False)


def dotted(p: Mesh, boxes: Sequence[tuple[float, float, float, float]], size: float = 0.3048, dot: float = 0.043) -> None:
    """Vinyl of 1978: a foot square, cream, its corners cut off, a small blue square standing on its point where four of them meet. Counted from the middle of the room, cut at the walls."""
    cream, blue = srgb("#d2cbb6", "linoleum"), srgb("#5f7890", "linoleum")
    ox, oy = min(b[0] for b in boxes) - 0.12, min(b[1] for b in boxes) - 0.09

    def cut(q: list[tuple[float, float]], b: tuple[float, float, float, float]) -> list[tuple[float, float]]:
        for ax, lim, s in ((0, b[0], 1), (0, b[2], -1), (1, b[1], 1), (1, b[3], -1)):
            out: list[tuple[float, float]] = []
            for i, u in enumerate(q):
                v = q[(i + 1) % len(q)]
                du, dv = s * (u[ax] - lim), s * (v[ax] - lim)
                if du >= 0:
                    out.append(u)
                if (du > 1e-9 and dv < -1e-9) or (du < -1e-9 and dv > 1e-9):
                    t = du / (du - dv)
                    out.append((u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t))
            q = out
            if len(q) < 3:
                return []
        return q

    for b in boxes:
        for j in range(int((b[3] - oy) / size) + 1):
            for i in range(int((b[0] - ox) / size) - 1, int((b[2] - ox) / size) + 2):
                x, y, d = ox + i * size, oy + j * size, dot
                whole = [(x + d, y), (x + size - d, y), (x + size, y + d), (x + size, y + size - d), (x + size - d, y + size), (x + d, y + size), (x, y + size - d), (x, y + d)]
                k = 1 + 0.035 * math.sin(i * 7.1 + j * 3.3)
                for q, tint in ((cut(whole, b), cream), (cut([(x, y - d), (x + d, y), (x, y + d), (x - d, y)], b), blue)):
                    if len(q) > 2:
                        w = np.array([tread(*v) for v in q])
                        p.add(np.array([(u, v, 0) for u, v in q]), [range(len(q))], "linoleum", np.array([(*(c * k * (1 - 0.05 * v) for c in tint[:3]), 0.04 + 0.16 * v) for v in w]))


CARPET: dict[str, Tint] = {"living": srgb("#8d8473", "carpet"), "bedroom": srgb("#6d7b8a", "carpet")}


def under(p: Mesh, name: str) -> None:
    """What the room stands on."""
    q = ROOMS[name].poly
    if name == "kitchen":
        dotted(p, rects(q))
    elif name == "bath":  # two-inch squares, a blue that has gone a little green
        first = len(p.faces)
        p.poly([(*c, 0) for c in q], "tile", srgb("#8fa3ad", "tile"))
        p.uvs[first] = p.uvs[first] * 2.95
    elif name in CARPET:
        pile(p, rects(q), CARPET[name], swath=0.3 if name == "living" else 0.0)
    else:
        strips(p, rects(q), len(name) * 7)


# --- Holes
def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a stool under a window, a leaf in a door."""
    out = 0 if h.kind not in ("window", "front", "back") else -1 if (h.lo < Y0 and h.along == "x") or h.lo < X0 else 1
    """on which side the street is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    if h.kind == "hearth":
        return
    tint = trim_of(facing(h, seen[-1]))
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "window":
            lay4(p, a, lo, z0, b, hi, z1, tint)
            sashes(p, h, out)
        else:
            t = 0.018
            deep = (lo, hi) if h.kind != "shut" else (hi - 0.075, hi) if h.into > 0 else (lo, lo + 0.075)
            lay4(p, a + t, deep[0], z0, b - t, deep[1], z1 - t, tint, sill=False)
            for y, s in ((lo, 1), (hi, -1)):  # the edges a casing leaves in sight
                if (-s in seen) or h.kind in ("front", "back"):
                    c = trim_of(facing(h, -s))
                    for x0, x1, c0, c1 in ((a, a + t, 0, z1), (b - t, b, 0, z1), (a + t, b - t, z1 - t, z1)):
                        p.poly([(x0, y, c0), (x1, y, c0), (x1, y, c1), (x0, y, c1)][::s], "trim", c)
            if h.kind == "door":
                m = hi - 0.055 if h.into > 0 else lo + 0.055
                for box in ((a + t, 0, a + t + 0.011, z1 - t), (b - t - 0.011, 0, b - t, z1 - t), (a + t, z1 - t - 0.011, b - t, z1 - t)):
                    p.box((box[0], m - 0.018, box[1]), (box[2], m + 0.018, box[3]), "trim", tint, skip="b")
        for y, s in ((lo, -1), (hi, 1)):
            if s in seen:
                casing(p, h, y, s, trim_of(facing(h, s)))
        if h.kind == "shut":  # it stands near the face it is seen from, a finger back
            face, s = (hi, -1) if h.into > 0 else (lo, 1)
            with at(p, ((a if s > 0 else b) + s * 0.018, face + s * 0.042, 0), 0 if s > 0 else 180):
                p.box((-0.018, -0.042, 0), (b - a - 0.018, 0.0, 0.0125), "oak", dim(OAK, 0.86), skip="blrk")  # a sill, or one sees out under it
                leaf(p, b - a - 0.036, z1 - 0.022, sides=(-1,), knob=h.hinge * s < 0)
        elif h.kind == "door":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03, plain=-h.hinge * h.into if h.swing > 60 else 0)
                hinges(p, h.hinge * h.into)
        elif h.kind == "back":  # it leads to her garden
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03)
                hinges(p, h.hinge * h.into)
        elif h.kind == "front":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.03, 2.03, outer=h.hinge * h.into)
                hinges(p, h.hinge * h.into)
        if open_(h):  # the saddle between two floors, hollowed where one steps
            p.box((a, lo if h.kind != "front" else 0.09, 0), (b, hi, 0.007), "oak", dim(OAK, 0.84), skip="blr")


def lay4(p: Mesh, a: float, lo: float, z0: float, b: float, hi: float, z1: float, tint: Tint, sill: bool = True) -> None:
    """The four inner faces of a hole."""
    for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)], [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)])[: 4 if sill else 3]:
        p.poly(v, "trim", tint)


def casing(p: Mesh, h: Hole, y: float, s: int, tint: Tint) -> None:
    """One moulded board up, over and down again, its corners mitred; under a window a stool with a round nose and an apron cut from the same board. s: which way the room lies."""
    a, b, z0, z1, n = h.a, h.b, h.z0, h.z1, len(CASE)
    foot = z0 if h.kind == "window" else 0.0
    ring = lambda x, z, i, j: [(x + i * u, y + s * d, z + j * u) for u, d in CASE]
    v = np.array([*ring(a, foot, -1, 0), *ring(a, z1, -1, 1), *ring(b, z1, 1, 1), *ring(b, foot, 1, 0)])
    f = [(k * n + i, k * n + i + 1, k * n + n + i + 1, k * n + n + i) for k in range(3) for i in range(n - 1)]
    p.add(v, f if s > 0 else [q[::-1] for q in f], "trim", tint)
    if h.kind == "window":
        y0, y1 = sorted((y - s * 0.02, y + s * 0.055))
        p.bevel_box((a - CASING - 0.022, y0, z0 - 0.022), (b + CASING + 0.022, y1, z0 + 0.003), 0.008, "trim", tint)
        q = np.array([(x, y + s * d, z0 - 0.022 - u) for x in (a - CASING, b + CASING) for u, d in ((0, 0.016), (0.012, 0.016), (0.02, 0.012), (0.05, 0.01), (0.062, 0.006), (0.066, 0))])
        g = [(i, i + 1, 7 + i, 6 + i) for i in range(5)]
        p.add(q, g if s < 0 else [w[::-1] for w in g], "trim", tint)
        for k, turn in ((0, -1), (6, 1)):
            p.poly([*q[k : k + 6], (q[k][0], y, z0 - 0.022)][:: turn * (1 if s < 0 else -1)], "trim", tint)


def sashes(p: Mesh, h: Hole, out: int) -> None:
    """A window's sashes as one sees them from within: `blue` only has their outsides. Upper sash behind the lower, small panes, a catch where they meet, two lifts below."""
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    y = lambda d: outer - out * d
    face = lambda x0, c0, x1, c1, d: p.poly([(x0, y(d), c0), (x1, y(d), c0), (x1, y(d), c1), (x0, y(d), c1)][:: 1 if out > 0 else -1], "trim", TRIM)
    m, mid = (h.a + h.b) / 2, (h.z0 + h.z1) / 2
    pair = h is HOLES["w_living"]
    if pair:
        face(m - 0.02, h.z0, m + 0.02, h.z1, 0.0675)
    grid = (1, 1) if h is HOLES["w_bath"] else (3, 1) if h is HOLES["w_sink"] else (3, 2)
    for x0, x1 in ((h.a, m - 0.02), (m + 0.02, h.b)) if pair else ((h.a, h.b),):
        for c0, c1, d, t in ((mid - 0.018, h.z1, 0.0445, 0.04), (h.z0, mid + 0.018, 0.0675, 0.045)):
            for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
                face(*q, d)
            for i in range(1, grid[0]):
                g = x0 + t + (x1 - x0 - 2 * t) * i / grid[0]
                face(g - 0.01, c0 + t, g + 0.01, c1 - t, d - 0.004)
            for j in range(1, grid[1]):
                g = c0 + t + (c1 - c0 - 2 * t) * j / grid[1]
                face(x0 + t, g - 0.01, x1 - t, g + 0.01, d - 0.0045)
        u, y0, y1 = (x0 + x1) / 2, *sorted((y(0.0675), y(0.092)))
        p.box((u - 0.022, y0, mid + 0.018), (u + 0.022, y1, mid + 0.027), "metal", STEEL, skip="b")
        p.tube([(u + 0.004, (y0 + y1) / 2, mid + 0.027), (u + 0.004, (y0 + y1) / 2, mid + 0.033), (u - 0.028, (y0 + y1) / 2 + 0.004, mid + 0.036)], 0.0045, "metal", 6, STEEL)
        for k in (-1, 1):
            q = sorted((y(0.0675), y(0.082)))
            p.bevel_box((u + k * (x1 - x0) * 0.27 - 0.022, q[0], h.z0 + 0.012), (u + k * (x1 - x0) * 0.27 + 0.022, q[1], h.z0 + 0.024), 0.004, "metal", STEEL)


# --- Doors
def hinge(h: Hole) -> tuple[tuple[float, float, float], float]:
    """Where a leaf turns, and which way it points."""
    turn = {(-1, 1): h.swing, (-1, -1): -h.swing, (1, 1): 180 - h.swing, (1, -1): 180 + h.swing}[(h.hinge, h.into)]
    return (h.a + 0.022 if h.hinge < 0 else h.b - 0.022, (h.hi if h.into > 0 else h.lo) - h.into * 0.022, 0), turn


def hinges(p: Mesh, s: int) -> None:
    """Three knuckles beside the leaf's edge, on the side it opens to. s: 1 if that is -y."""
    for z in (0.18, 0.98, 1.76):
        p.tube([(-0.003, -s * 0.021, z), (-0.003, -s * 0.021, z + 0.088)], 0.006, "metal", 8, STEEL)


def leaf(p: Mesh, w: float, h: float, tint: Tint = TRIM, mat: str = "trim", t: float = 0.0175, sides: Sequence[int] = (-1, 1), knob: bool = True, plain: int = 0, outer: int = 0) -> None:
    """Six panels, raised in the middle, from the hinge along x; a round knob on a rose. plain: the side that lies against a wall, where nobody looks (-1 is -y). outer: the side to the street, if it is the front door:
    dark blue, with a lock, a letter flap and a plate for the feet, as `House.door` draws it."""
    k = h / 2.02
    c, g = 0.112, 0.052
    holes = [(x0, z0 * k, x1, z1 * k) for x0, x1 in ((c, w / 2 - g), (w / 2 + g, w - c)) for z0, z1 in ((0.2, 0.75), (0.93, 1.57), (1.68, 1.9))]
    for s in sides:
        m, col = BLUE_DOOR if s == outer else (mat, tint)
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            if s == plain:
                quad(p, 0, 0.012, w, h, m, col)
            else:
                lay(p, 0.012, [(0, h), (w, h)], holes, [(-1e9, -1e9, 1e9, 1e9, m, col)])
                for q in holes:
                    raised(p, *q, m, col)
            u = (w - 0.06 if knob else 0.06) if s < 0 else 0.06
            for z in (0.95, *((1.13,) if outer else ())):
                with at(p, (u, 0, z), pitch=90):
                    prof = [(0.031, 0), (0.03, 0.004), (0.0115, 0.012), (0.0115, 0.028), (0.022, 0.036), (0.0262, 0.047), (0.022, 0.0585), (0.0005, 0.063)] if z < 1 else [(0.024, 0), (0.0225, 0.011), (0.0005, 0.0125)]
                    p.lathe(prof, "chrome", 14, tint=BRASS_C if outer else STEEL_C)
            if s == outer:
                p.box((0.04, -0.003, 0.03), (w - 0.04, 0, 0.17), "metal", (*dim(STEEL, 0.6)[:3], 0.2), skip="k")
    m, col = BLUE_DOOR if outer else (mat, tint)
    p.poly([(0, -t, h), (w, -t, h), (w, t, h), (0, t, h)], mat, tint)
    if len(sides) > 1:
        p.poly([(w, -t, 0.012), (w, t, 0.012), (w, t, h), (w, -t, h)], mat, tint)
        p.poly([(0, t, 0.012), (0, -t, 0.012), (0, -t, h), (0, t, h)], mat, tint)
        p.poly([(0, t, 0.012), (w, t, 0.012), (w, -t, 0.012), (0, -t, 0.012)], mat, tint)
        p.box((w - 0.0005, -0.011, 0.92), (w + 0.0012, 0.011, 0.985), "metal", STEEL, skip="l")  # the plate the latch comes out of


def raised(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str, tint: Tint, deep: float = 0.01) -> None:
    """A panel: down from the frame, a flat, up again to a field a little lower than the frame."""
    v, k = [], min(1.0, (z1 - z0) / 0.16)
    for q, y in ((0, 0.0), (0.011 * k, deep), (0.022 * k, deep), (0.05 * k, deep * 0.25)):
        v += [(x0 + q, y, z0 + q), (x1 - q, y, z0 + q), (x1 - q, y, z1 - q), (x0 + q, y, z1 - q)]
    p.add(np.array(v), [*((j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in range(3) for i in range(4)), (12, 13, 14, 15)], mat, tint)


Fn = Callable[[Asset], None]
