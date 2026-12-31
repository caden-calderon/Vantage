"""What holds the house up whose people are away: walls with what is paler on them, floors, ceilings, windows from within, doors. As tools/blue/bwalls.py, for a ranch of 1962 painted for the last time in 1978: plaster without mouldings
but the skirting, windows without casings but a board to put things on, flush doors with round knobs. Where something hung or stood for thirty years and hangs there no longer, the wall is cleaner: PALE says where.
Everything stands on z 0 = the floor, the garage's on DROP; build_dark.py lifts it. `room` builds one room."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from daplan import (
    CEIL,
    DROP,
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
from kit import PLAIN, Asset, Mesh, Tint, srgb
from shell import coat, lay
from things import at, dim, patch, quad

WHITE: Tint = (0.47, 0.467, 0.445, 0)
"""Ceilings."""
TRIM: Tint = (0.475, 0.465, 0.43, 0.04)
"""Enamel, off-white, touched up every few years with what was left in the tin."""
STEEL, STEEL_C = srgb("#96948c", "metal"), srgb("#a8a59a", "chrome")
"""Sashes of the sliding windows; nothing has been polished."""
BRASS_C = srgb("#94804e", "chrome")
OAK: Tint = (0.44, 0.49, 0.57, 0.14)
"""Dust on it: greyer than next door, and duller."""
BROWN_DOOR = coat("#4b3a2c")
"""As the front door is painted in `dark()`."""
CASING = 0.058

# Mouldings: how far they stand out of the wall and how high, from the bottom up
SKIRT = ((0.015, 0.0), (0.015, 0.072), (0.011, 0.078), (0.0125, 0.084), (0.0065, 0.096), (0.0, 0.1))
CASE = ((-0.004, 0.0), (-0.004, 0.009), (0.004, 0.013), (0.03, 0.014), (0.05, 0.011), (0.058, 0.007), (0.058, 0.0))
"""A casing across: from its edge at the opening outward, and how far it stands out."""
LOW = 0.085
"""Walls begin behind the skirting."""

Rect = tuple[float, float, float, float]
WARM, SAGE, BUFF, ROSE = (srgb(c, "plaster") for c in ("#c2b8a4", "#b3b79c", "#c9bb9b", "#cfc2b4"))
YELLOW = srgb("#d3c08c", "wallpaper_small")
BLOCK, BLOCK_LOW = srgb("#77756e", "concrete"), srgb("#b3b1a6", "concrete")
STYLE: dict[str, dict] = {
    # bands: what covers the wall from where to where, the later over the earlier; mould: (profile, material, tint)
    "living": {"bands": [(0, 9, "plaster", WARM)], "mould": [(SKIRT, "trim", TRIM)]},
    "hall": {"bands": [(0, 9, "plaster", srgb("#cbc2ac", "plaster"))], "mould": [(SKIRT, "trim", TRIM)]},
    "back": {"bands": [(0, 9, "plaster", BUFF)], "mould": [(SKIRT, "trim", TRIM)]},
    "hers": {"bands": [(0, 9, "wallpaper_small", YELLOW)], "mould": [(SKIRT, "trim", TRIM)]},
    "bedroom": {"bands": [(0, 9, "plaster", ROSE)], "mould": [(SKIRT, "trim", TRIM)]},
    "kitchen": {"bands": [(0, 9, "plaster", SAGE)], "mould": [(SKIRT, "trim", TRIM)]},
    "bath": {"bands": [(0, 9, "plaster", srgb("#cdc8b4", "plaster")), (0, 1.25, "tile", srgb("#cdbf8c", "tile")), (1.25, 1.29, "glaze", srgb("#3c3a34", "glaze"))], "mould": [], "low": 0.0},
    "garage": {"bands": [(-9, 9, "concrete", BLOCK), (-9, 0.95, "concrete", BLOCK_LOW)], "mould": [], "low": DROP},
}
PALE: dict[str, dict[str, list[Rect]]] = {
    # Where pictures hung, by room and side; x from the left end of the wall as one looks at it. Their nails are still there (dafit.nails). The picture she liked best was the largest.
    "living": {"W": [(0.62, 1.12, 1.52, 1.78), (1.72, 1.30, 2.06, 1.72), (1.72, 0.94, 2.06, 1.22), (2.20, 1.10, 2.62, 1.66)], "N": [(1.70, 1.22, 2.14, 1.76), (2.30, 1.36, 2.62, 1.76)]},
    "hers": {"N": [(0.30, 1.25, 0.68, 1.73)], "W": [(1.62, 1.30, 1.98, 1.74), (2.12, 1.38, 2.36, 1.68), (0.44, 1.02, 1.14, 1.86)], "E": [(1.30, 1.18, 1.86, 1.62)]},
    "bedroom": {"W": [(0.98, 1.36, 1.46, 1.74)]},
    "hall": {"N": [(2.62, 1.34, 2.92, 1.74), (4.36, 1.34, 4.66, 1.74)]},
}
LESS: dict[str, list[Rect]] = {
    # The same on the floors, x0, y0, x1, y1: her chair and its table went from the window, the rug is rolled up; in her room the bed, the night table, the chest, a chair and the rug before the bed
    "living": [(-2.9, 0.98, -0.95, 2.36)],
    "hers": [(-6.80, 1.32, -4.92, 2.30), (-6.80, 2.38, -6.38, 2.80), (-4.56, 1.10, -4.12, 2.16)],
    "bedroom": [(-6.80, 6.78, -6.38, 7.20)],
}
FINER = {"tile": 1.39}
"""Tiles are 108 mm here (four and a quarter inches) and not 150."""
PURE = 1.17
"""How much cleaner a wall is where something kept the years off it."""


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
    return STYLE.get(name, {}).get("trim", TRIM) if name != "garage" else dim(TRIM, 0.82)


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


def dress(p: Mesh, wide: float, style: dict, holes: Sequence[tuple[float, float, float, float]], e0: int = 1, e1: int = 1, side: str = "", top: float = CEIL, pale: Sequence[Rect] = ()) -> None:
    """One wall along x at y 0, seen from -y: what it is covered with, and the mouldings on it, which stop at the casings of doors and windows."""
    first = len(p.faces)
    skins = [(-1e9, a, 1e9, b, mat, tint) for a, b, mat, tint in style["bands"]]
    ground = style["bands"][0]
    for q in pale:  # a rim where smoke and dust went round the frame, then the wall as it was once
        for g, k in ((0.012, 0.9), (0.0, PURE)):
            skins.append((q[0] - g, q[1] - g, q[2] + g, q[3] + g, ground[2], dim(ground[3], k)))
    low = style["low"] if style.get("low", 0) < 0 else 0.0 if any(h[1] < 0.01 for h in holes) else style.get("low", LOW)
    lay(p, low, [(0, top), (wide, top)], holes, skins)
    for i in range(first, len(p.faces)):
        if k := FINER.get(p.mats[i]):
            p.uvs[i] = p.uvs[i] * k
    w = CASING
    for prof, mat, tint in style["mould"]:
        z0, z1 = min(q[1] for q in prof), max(q[1] for q in prof)
        gaps = sorted((a - w, b + w) for a, c, b, d in holes if c < z1 - 0.002 and d + w > z0 + 0.002)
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
            side = {0: "N", 90: "W", -90: "E"}.get(yaw, "S")
            dress(p, math.hypot(bx - ax, by - ay), style, holes_in(ax, ay, bx, by), corner(q, (i + 1) % n), corner(q, i), side, pale=PALE.get(name, {}).get(side, ()))
    sheet(p, rects(q), CEIL, "plaster", WHITE, down=True)
    under(p, name)
    a.floor(q, ROOMS[name].low, ROOMS[name].floor)
    for h in HOLES.values():
        if mine(h) == name:
            hole(p, h)
            if h.kind in ("door", "front", "back"):  # an open leaf stops a body too
                with along(p, h), at(p, *hinge(h)):
                    a.solid_box(0.04, -0.02, h.b - h.a - 0.04, 0.02)
            if open_(h):
                x0, y0, x1, y1 = way(h)
                in_snow = h.kind == "front"  # the drift lies there
                a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0.07 if in_snow else 0, "snow" if in_snow else "wood")


def mine(h: Hole) -> str:
    """The room a hole is built with: the one its leaf opens into, else the one its high face looks into, else the other."""
    return facing(h, h.into) if h.kind in ("door", "shut") else facing(h, 1) or facing(h, -1)


def walls(a: Asset) -> None:
    """What stops a body, all rooms together."""
    for b in solid():
        a.solid_box(*b)
    a.solid_box(3.65, 3.66, 4.36, 4.09)  # the pocket behind the leaf that stands open: a body got in there and did not come out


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


def lino(p: Mesh, boxes: Sequence[Rect], a: Tint, b: Tint, size: float = 0.2286) -> None:
    """Asphalt tiles of nine inches, two colours in turn as in every kitchen of that year, the marbling of each turned against its neighbours'; dull with dust but where one walked last."""
    ox, oy = min(q[0] for q in boxes), min(q[1] for q in boxes)
    for x0, y0, x1, y1 in boxes:
        for j in range(int((y1 - oy) / size) + 1):
            for i in range(int((x1 - ox) / size) + 1):
                u0, v0, u1, v1 = max(x0, ox + i * size), max(y0, oy + j * size), min(x1, ox + (i + 1) * size), min(y1, oy + (j + 1) * size)
                if u1 - u0 < 1e-4 or v1 - v0 < 1e-4:
                    continue
                v = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                k = 1 + 0.045 * math.sin(i * 7.1 + j * 3.3) + 0.03 * math.sin(i * 2.7 - j * 5.9)
                c = a if (i + j) % 2 else b
                w = [tread(*q) for q in v]
                p.add(np.array([(*q, 0) for q in v]), [range(4)], "linoleum", np.array([(*(t * k * (1 - 0.06 * e) for t in c[:3]), 0.1 + 0.12 * e) for e in w]), np.array(v)[:, :: 1 if (i + j) % 2 else -1] + (i * 0.37, j * 0.53))


def slab(p: Mesh, q: Sequence[tuple[float, float]], z: float) -> None:
    """The garage's: poured in four fields, joints between them; where a car stood in the first years an old stain, scrubbed; paint of thirty years by the bench."""
    grey = srgb("#8c8a84", "concrete")
    for x0, y0, x1, y1 in rects(q):
        for i in range(2):
            for j in range(3):
                a, b, c, d = x0 + (x1 - x0) * i / 2, y0 + (y1 - y0) * j / 3, x0 + (x1 - x0) * (i + 1) / 2, y0 + (y1 - y0) * (j + 1) / 3
                p.poly([(a, b, z), (c, b, z), (c, d, z), (a, d, z)], "concrete", dim(grey, 1 + 0.05 * math.sin(i * 3 + j * 5)))
        for i in range(1, 3):
            y = y0 + (y1 - y0) * i / 3
            p.poly([(x0, y - 0.005, z + 0.0006), (x1, y - 0.005, z + 0.0006), (x1, y + 0.005, z + 0.0006), (x0, y + 0.005, z + 0.0006)], "concrete", dim(grey, 0.42))
        x = (x0 + x1) / 2
        p.poly([(x - 0.005, y0, z + 0.0008), (x + 0.005, y0, z + 0.0008), (x + 0.005, y1, z + 0.0008), (x - 0.005, y1, z + 0.0008)], "concrete", dim(grey, 0.42))


CARPET: dict[str, Tint] = {"living": srgb("#6d6251", "carpet"), "hers": srgb("#8b8066", "carpet")}


def under(p: Mesh, name: str) -> None:
    """What the room stands on."""
    q, out = ROOMS[name].poly, LESS.get(name, [])
    if name == "kitchen":
        lino(p, rects(q), srgb("#a8a48e", "linoleum"), srgb("#6f7a68", "linoleum"))
    elif name == "garage":
        slab(p, q, DROP)
    elif name == "bath":  # two-inch squares
        first = len(p.faces)
        p.poly([(*c, 0) for c in q], "tile", srgb("#8d8a7c", "tile"))
        p.uvs[first] = p.uvs[first] * 2.95
    elif name in CARPET:
        sheet(p, rects(q), -0.003, "carpet", CARPET[name])  # or one saw through the seams round what is paler
        pile(p, rects(q, out), CARPET[name])
        pile(p, out, dim(CARPET[name], 1.3), step=0.6)
    else:
        sheet(p, rects(q), -0.003, "oak", dim(OAK, 0.6))
        strips(p, rects(q, out), len(name) * 7)
        if out:
            strips(p, out, 91, dim(OAK, 1.22))


# --- Holes
def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a board under a window, a leaf in a door."""
    out = 0 if h.kind not in ("window", "front", "back", "garage") else -1 if (h.lo < Y0 and h.along == "x") or h.lo < X0 else 1
    """on which side the street is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    if h.kind == "garage":
        overhead(p, h)
        return
    tint = trim_of(facing(h, seen[-1]))
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "window":  # the plaster goes round the corner to the sash; a board below
            inner = lo if out < 0 else hi  # where the outer casing ends
            wall_ = STYLE[facing(h, -out)]["bands"][0]
            face = hi if out < 0 else lo
            lay4(p, a, min(inner, face), z0, b, max(inner, face), z1, dim(wall_[3], 0.98), mat="plaster" if wall_[2] != "concrete" else "concrete")
            if facing(h, -out) != "garage":
                y0, y1 = sorted((inner, face - out * 0.045))
                p.bevel_box((a - 0.035, y0, z0 - 0.02), (b + 0.035, y1, z0 + 0.003), 0.007, "trim", tint)
            sashes(p, h, out)
            return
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
                louvred(p, b - a - 0.036, z1 - 0.022, h.hinge * s < 0)
        elif h.kind == "door":
            with at(p, *hinge(h)):
                hers = h is HOLES["hers"]  # it moves (danight.hers): clear of its stop, its knuckles on the frame
                leaf(p, b - a - 0.044, z1 - (0.045 if hers else 0.03), plain=-h.hinge * h.into if h.swing > 60 and not hers else 0)
                if not hers:
                    hinges(p, h.hinge * h.into)
        elif h.kind == "back":  # he had both hands full when he came in from the greenhouse
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03, outer=h.hinge * h.into)
                hinges(p, h.hinge * h.into)
        elif h.kind == "front":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.03, 2.03, outer=h.hinge * h.into)
                hinges(p, h.hinge * h.into)
        if open_(h):  # the saddle between two floors, hollowed where one steps
            p.box((a, lo if h.kind != "front" else 0.09, 0), (b, hi, 0.007), "oak", dim(OAK, 0.84), skip="blr" if h is not HOLES["garage"] else "b")


def lay4(p: Mesh, a: float, lo: float, z0: float, b: float, hi: float, z1: float, tint: Tint, sill: bool = True, mat: str = "trim") -> None:
    """The four inner faces of a hole."""
    for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)], [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)])[: 4 if sill else 3]:
        p.poly(v, mat, tint)


def casing(p: Mesh, h: Hole, y: float, s: int, tint: Tint) -> None:
    """One board up, over and down again, rounded, its corners mitred. s: which way the room lies."""
    a, b, z1, n = h.a, h.b, h.z1, len(CASE)
    foot = DROP if h is HOLES["garage"] and s > 0 else 0.0
    ring = lambda x, z, i, j: [(x + i * u, y + s * d, z + j * u) for u, d in CASE]
    v = np.array([*ring(a, foot, -1, 0), *ring(a, z1, -1, 1), *ring(b, z1, 1, 1), *ring(b, foot, 1, 0)])
    f = [(k * n + i, k * n + i + 1, k * n + n + i + 1, k * n + n + i) for k in range(3) for i in range(n - 1)]
    p.add(v, f if s > 0 else [q[::-1] for q in f], "trim", tint)


def sashes(p: Mesh, h: Hole, out: int) -> None:
    """A window's sashes as one sees them from within: `dark` only has their outsides. Two that slide past each other, or one large pane between two that go up; a catch, two pulls."""
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    y = lambda d: outer - out * d
    face = lambda x0, c0, x1, c1, d, mat="metal", tint=STEEL: p.poly([(x0, y(d), c0), (x1, y(d), c0), (x1, y(d), c1), (x0, y(d), c1)][:: 1 if out > 0 else -1], mat, tint)

    def sash(x0: float, c0: float, x1: float, c1: float, d: float, t: float, mat: str = "trim", tint: Tint = TRIM) -> None:
        for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
            face(*q, d, mat, tint)

    if h is HOLES["w_living"] or h is HOLES["w_hall"]:
        w = h.b - h.a
        cuts = (h.a, h.a + w / 4, h.a + w * 3 / 4, h.b) if h is HOLES["w_living"] else (h.a, h.b)
        mid = (h.z0 + h.z1) / 2
        for i, (x0, x1) in enumerate(pairwise(cuts)):
            u0, u1 = x0 + (0.02 if i else 0), x1 - (0.02 if i < len(cuts) - 2 else 0)
            if i < len(cuts) - 2:
                face(x1 - 0.02, h.z0, x1 + 0.02, h.z1, 0.0675, "trim", TRIM)
            if i == 1:
                sash(u0, h.z0, u1, h.z1, 0.052, 0.028)
                continue
            sash(u0, mid - 0.018, u1, h.z1, 0.0445, 0.04)
            sash(u0, h.z0, u1, mid + 0.018, 0.0675, 0.045)
            c = (u0 + u1) / 2
            q = sorted((y(0.0675), y(0.09)))
            p.bevel_box((c - 0.024, q[0], mid + 0.012), (c + 0.024, q[1], mid + 0.026), 0.004, "metal", STEEL)
        return
    m = (h.a + h.b) / 2
    sash(h.a, h.z0, m + 0.02, h.z1, 0.0445, 0.04)
    sash(m - 0.02, h.z0, h.b, h.z1, 0.0675, 0.04)
    q = sorted((y(0.0675), y(0.079)))
    c = (h.z0 + h.z1) / 2
    p.bevel_box((m - 0.008, q[0], c - 0.05), (m + 0.012, q[1], c + 0.05), 0.004, "metal", dim(STEEL, 0.8))


def overhead(p: Mesh, h: Hole) -> None:
    """The garage door from within: four sections of plywood in their frames, hinges between them, a track on either side that turns back under the ceiling, a spring over it, a bolt pushed home. Four small panes in the third."""
    a, b, z0, z1, y = h.a, h.b, h.z0, h.z1, 0.135
    raw, iron = srgb("#8d7a5c", "trim"), srgb("#77756e", "metal")
    lay4(p, a + 0.002, y - 0.03, z0, b - 0.002, Y0, z1 - 0.002, dim(BLOCK_LOW, 0.9), sill=False, mat="concrete")  # not level with the frame outside: the two fought
    tall, c = 2.13 / 4, (b - a) / 4
    for j in range(4):
        lo, hi = h.z0 - 0.0 + j * tall, h.z0 + (j + 1) * tall
        lo, hi = max(lo, DROP - 0.03), min(hi, z1)
        cells = [(a + i * c + 0.05, h.z0 + j * tall + 0.085, a + (i + 1) * c - 0.05, h.z0 + (j + 1) * tall - 0.085) for i in range(4)]
        lay_in = lambda q: [(b + a - q[2], q[1], b + a - q[0], q[3])]
        holes = [r for q in cells for r in lay_in(q)]
        with at(p, (a + b, y, 0), 180):  # x runs the other way as one looks at it from within
            lay(p, lo + 0.002, [(a, hi - 0.002), (b, hi - 0.002)], holes, [(-1e9, -1e9, 1e9, 1e9, "trim", dim(raw, 1 + 0.04 * math.sin(j * 4)))])
            for q in holes:
                if j == 2:
                    lay4(p, q[0], 0, q[1], q[2], 0.045, q[3], raw)
                else:
                    p.poly([(q[0], 0.022, q[1]), (q[2], 0.022, q[1]), (q[2], 0.022, q[3]), (q[0], 0.022, q[3])], "oak", (0.42, 0.43, 0.42, 0.1))
                    lay4(p, q[0], 0, q[1], q[2], 0.022, q[3], raw)
        if j:
            for x in (a + 0.05, a + c, (a + b) / 2, b - c, b - 0.05):
                p.box((x - 0.035, y, lo - 0.035), (x + 0.035, y + 0.004, lo + 0.035), "metal", iron, skip="f")
                p.tube([(x - 0.035, y + 0.006, lo), (x + 0.035, y + 0.006, lo)], 0.006, "metal", 8, iron)
    for x in (a - 0.035, b + 0.035):  # tracks
        n = 21
        turn = [(x, Y0 + 0.045 + 0.24 * (1 - math.cos(t)), z1 + 0.03 + 0.24 * math.sin(t)) for t in np.linspace(0, math.pi / 2, n)]
        way = np.array([(x, Y0 + 0.045, DROP + 0.05), *turn, (x, Y0 + 2.3, z1 + 0.27)])
        p.tube(way, 0.017, "metal", 12, iron)
        for z in (0.2, 0.9, 1.5):
            p.box((x - 0.02, Y0 - 0.002, z), (x + 0.02, Y0 + 0.032, z + 0.03), "metal", iron, skip="f")
        p.tube([(x, Y0 + 2.28, z1 + 0.27), (x, Y0 + 2.28, CEIL)], 0.008, "metal", 6, iron)
    z = z1 + 0.33
    p.tube([(a - 0.03, Y0 + 0.09, z), (b + 0.03, Y0 + 0.09, z)], 0.0125, "metal", 10, iron)
    k = np.linspace(0, 1, 2 * 46 + 1)
    for s, x0 in ((1, a + 0.12), (-1, b - 0.12)):
        p.tube(np.c_[x0 + s * 0.95 * k, np.full(len(k), Y0 + 0.09), np.full(len(k), z)], np.where(np.arange(len(k)) % 2, 0.031, 0.026), "metal", 10, dim(iron, 0.7))
    for x in (a - 0.02, (a + b) / 2, b + 0.02):
        p.box((x - 0.03, Y0 - 0.001, z - 0.05), (x + 0.03, Y0 + 0.11, z + 0.05), "metal", dim(iron, 0.85), skip="f")
    m = (a + b) / 2
    p.box((m - 0.36, y + 0.0, 0.42), (m + 0.02, y + 0.014, 0.445), "metal", iron, skip="f")
    p.tube([(m - 0.17, y + 0.012, 0.432), (m - 0.17, y + 0.05, 0.432), (m - 0.17, y + 0.052, 0.40)], 0.007, "metal", 8, iron)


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
    """Flush, hollow, painted; a round knob on a rose, hand-worn round it. plain: the side that lies against a wall, where nobody looks (-1 is -y). outer: the side to the street, if it is the front door, brown, three small panes stepping up
    toward the lock, as `House.door` draws it; 9: the back door, which has them too, and shows only its inside."""
    lights = [(q0, 1.28 + k * 0.13, q0 + 0.16, 1.5 + k * 0.13) for k in range(3) for q0 in (w / 2 - 0.27 + k * 0.19,)] if outer else []
    step = [(w - c, b, w - a, d) for a, b, c, d in lights]
    for s in sides:
        m, col = BROWN_DOOR if s == outer else (mat, tint)
        holes = lights if s < 0 else step
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            if s == plain or not outer:
                quad(p, 0, 0.012, w, h, m, col)
            else:
                lay(p, 0.012, [(0, h), (w, h)], holes, [(-1e9, -1e9, 1e9, 1e9, m, col)])
                for q in holes:
                    frame(p, q[0] - 0.018, q[1] - 0.018, q[2] + 0.018, q[3] + 0.018, 0.018, 0.008, m, col)
                    lay4(p, q[0], 0, q[1], q[2], t, q[3], col, mat=m)
                    if s != outer or len(sides) == 1:
                        p.clear(points=[(q[0], t * 0.9, q[1]), (q[2], t * 0.9, q[1]), (q[2], t * 0.9, q[3]), (q[0], t * 0.9, q[3])])
                        if len(sides) == 1:
                            quad(p, q[0], q[1], q[2], q[3], "glass_dark", PLAIN, t)
            u = (w - 0.06 if knob else 0.06) if s < 0 else 0.06
            for z in (0.95, *((1.13,) if outer else ())):
                with at(p, (u, 0, z), pitch=90):
                    prof = [(0.031, 0), (0.03, 0.004), (0.0115, 0.012), (0.0115, 0.028), (0.022, 0.036), (0.0262, 0.047), (0.022, 0.0585), (0.0005, 0.063)] if z < 1 else [(0.024, 0), (0.0225, 0.011), (0.0005, 0.0125)]
                    p.lathe(prof, "chrome", 16, tint=BRASS_C)
    m, col = BROWN_DOOR if outer else (mat, tint)
    p.poly([(0, -t, h), (w, -t, h), (w, t, h), (0, t, h)], mat, tint)
    if len(sides) > 1:
        p.poly([(w, -t, 0.012), (w, t, 0.012), (w, t, h), (w, -t, h)], mat, tint)
        p.poly([(0, t, 0.012), (0, -t, 0.012), (0, -t, h), (0, t, h)], mat, tint)
        p.poly([(0, t, 0.012), (w, t, 0.012), (w, -t, 0.012), (0, -t, 0.012)], mat, tint)
        p.box((w - 0.0005, -0.011, 0.92), (w + 0.0012, 0.011, 0.985), "metal", STEEL, skip="l")  # the plate the latch comes out of


def louvred(p: Mesh, w: float, h: float, knob: bool) -> None:
    """The boiler has to breathe: slats in a frame, one side of it, dark behind."""
    c, t = 0.075, 0.0175
    with at(p, (0, -t, 0)):
        holes = [(c, 0.13, w - c, 0.98), (c, 1.06, w - c, h - 0.1)]
        lay(p, 0.012, [(0, h), (w, h)], holes, [(-1e9, -1e9, 1e9, 1e9, "trim", TRIM)])
        for a, z0, b, z1 in holes:
            quad(p, a, z0, b, z1, "paint", (0.03, 0.028, 0.025, 0), 0.03)
            lay4(p, a, 0, z0, b, 0.03, z1, dim(TRIM, 0.9))
            n = round((z1 - z0) / 0.034)
            for i in range(n):
                z = z0 + (z1 - z0) * (i + 0.15) / n
                p.poly([(a, 0.002, z), (b, 0.002, z), (b, 0.026, z + 0.034), (a, 0.026, z + 0.034)], "trim", dim(TRIM, 1 - 0.03 * (i % 3)))
        with at(p, (w - 0.036 if knob else 0.036, 0, 0.95), pitch=90):
            p.lathe([(0.024, 0), (0.0095, 0.008), (0.0095, 0.02), (0.019, 0.028), (0.021, 0.036), (0.0005, 0.045)], "chrome", 16, tint=BRASS_C)
