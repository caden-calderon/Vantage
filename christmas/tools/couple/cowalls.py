"""What holds the young couple's house up: walls with the old couple's papers and what is left on them of thirty-eight years, floors, ceilings, windows from within, doors. As tools/blue/bwalls.py, whose tools it uses, for a ranch of 1958:
thin clamshell casings, flush doors of birch the colour of honey, only a thin cove at the ceiling. All woodwork has just been painted white, but for one door frame.
Everything stands on z 0 = the floor; build_couple.py lifts it."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
from bwalls import along, corner, hinge, hinges, lay4, moulding, sheet
from coplan import (
    CEIL,
    HOLES,
    LIP,
    PATHS,
    ROOMS,
    X0,
    Y0,
    Y1,
    D,
    Hole,
    L,
    R,
    open_,
    rects,
    solid,
    way,
    within,
)
from kit import Asset, Mesh, Tint, srgb
from shell import coat, lay
from small import blob
from things import at, cells, dim, patch, quad
from walls import on

Box = tuple[float, float, float, float]
CEILING: Tint = (0.47, 0.465, 0.44, 0)
WHITE: Tint = (0.5, 0.495, 0.47, 0)
"""Enamel out of a new tin, on every casing, sill and skirting."""
VARNISH: Tint = (0.86, 0.94, 0.98, 0.10)
"""On `oak`: the frame they left as it was."""
BIRCH: Tint = (0.55, 0.70, 0.80, 0.05)
"""On `oak`: the flush doors, honey by now."""
OAK: Tint = (0.44, 0.475, 0.55, 0.04)
BROWN = coat("#6a4a2c")
"""As the front door is painted in `couple()`."""
NICKEL = srgb("#a9a498", "chrome")
CASING = 0.057
CASE = ((-0.004, 0.0), (-0.004, 0.007), (0.002, 0.0095), (0.024, 0.0135), (0.046, 0.0165), (0.053, 0.0155), (0.057, 0.0105), (0.057, 0.0))
"""A casing across, from its edge at the opening outward, and how far it stands out."""
CROWN = ((0.0, CEIL - 0.034), (0.004, CEIL - 0.0325), (0.0065, CEIL - 0.027), (0.0125, CEIL - 0.017), (0.0215, CEIL - 0.0095), (0.026, CEIL - 0.0055), (0.027, CEIL))
"""A thin cove where the paper ends."""
SKIRT = ((0.012, 0.0), (0.012, 0.052), (0.0095, 0.064), (0.005, 0.0725), (0.0, 0.075))
YELLOW = srgb("#e6c673", "plaster")
"""Whatever is new in this house."""
PRIMED = srgb("#d9d6ca", "plaster")

PAPER: dict[str, tuple[str, Tint, Tint]] = {
    # What hangs on the walls: the material, as the light has left it, and as it still is where something hung before it
    "living": ("wallpaper_small", srgb("#c4bd9c", "wallpaper_small"), srgb("#aaa67e", "wallpaper_small")),
    "hall": ("plaster", srgb("#d8ceb6", "plaster"), srgb("#e6dfca", "plaster")),
    "empty": ("wallpaper_small", srgb("#a3b2a8", "wallpaper_small"), srgb("#71908c", "wallpaper_small")),
    "dining": ("wallpaper", srgb("#c8ae86", "wallpaper"), srgb("#ab8450", "wallpaper")),
    "bedroom": ("wallpaper", srgb("#c6b0a4", "wallpaper"), srgb("#ab857c", "wallpaper")),
    "nursery": ("plaster", PRIMED, YELLOW),
    "kitchen": ("plaster", srgb("#ddd6c0", "plaster"), srgb("#e6e1d0", "plaster")),
    "bath": ("plaster", srgb("#ddd0c6", "plaster"), srgb("#ddd0c6", "plaster")),
    "closet": ("plaster", srgb("#c4bda8", "plaster"), srgb("#c4bda8", "plaster")),
    "wardrobe": ("plaster", srgb("#c4bda8", "plaster"), srgb("#c4bda8", "plaster")),
}
PAPER = {k: (m, a, tuple(x + 0.42 * (y - x) for x, y in zip(a, b, strict=True)) if m.startswith("wallpaper") else b) for k, (m, a, b) in PAPER.items()}
"""It is only just to be seen: one notices it, and then sees them everywhere."""
TILE, MAROON = srgb("#cf9f98", "tile"), srgb("#5e2430", "glaze")


def rect(w: float, h: float) -> list[tuple[float, float]]:
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


def round_(w: float, h: float, n: int = 40) -> list[tuple[float, float]]:
    return [(w / 2 * math.cos(t), h / 2 * math.sin(t)) for t in np.arange(n) / n * 2 * math.pi]


HEADBOARD = [(-0.74, 0.0), (0.74, 0.0), (0.74, 0.46), (0.70, 0.50), *((0.70 * math.cos(t), 0.50 + 0.17 * math.sin(t)) for t in np.linspace(0.12, math.pi - 0.12, 17)), (-0.70, 0.50), (-0.74, 0.46)]
"""Its lower edge at the skirting: a bow between two posts."""
CABINET = [(-0.62, 0.0), (0.62, 0.0), (0.62, 0.82), (0.55, 0.82), (0.55, 1.86), (0.59, 1.90), (0.2, 1.90), (0.0, 2.02), (-0.2, 1.90), (-0.59, 1.90), (-0.55, 1.86), (-0.55, 0.82), (-0.62, 0.82)]

GHOSTS: dict[str, tuple[tuple[str, float, float, list[tuple[float, float]], bool], ...]] = {
    # The wall, where along it (in the plan), how high the middle of the shape, the shape, whether the nail is still in
    "living": (("N", 4.05, 1.62, rect(1.06, 0.70), False), ("N", 5.62, 1.72, rect(0.40, 0.50), True), ("N", 6.16, 1.60, rect(0.40, 0.50), False), ("W", 2.42, 1.62, round_(0.46, 0.62), True),
               ("E", 3.30, 1.62, rect(0.62, 0.48), True), ("S", 1.95, 1.60, rect(0.34, 0.44), True), ("S", 6.10, 1.62, rect(0.52, 0.66), False), ("N", 2.0, 1.86, round_(0.33, 0.33), True)),
    "hall": (*(("N", x, z, rect(w, h), nail) for x, z, w, h, nail in ((-2.52, 1.72, 0.26, 0.32, True), (-2.52, 1.32, 0.26, 0.20, False))), *(("S", x, z, rect(w, h), nail) for x, z, w, h, nail in (
        (-2.42, 1.70, 0.22, 0.28, True), (-2.74, 1.70, 0.22, 0.28, False), (-3.06, 1.70, 0.22, 0.28, True), (-3.38, 1.70, 0.22, 0.28, True), (-2.42, 1.32, 0.28, 0.22, True), (-2.90, 1.32, 0.40, 0.30, False), (-3.38, 1.32, 0.28, 0.22, True)))),
    "empty": (("N", -3.55, 0.50, [(-0.5, -0.42), (0.5, -0.42), (0.5, 0.30), (0.44, 0.36), (-0.44, 0.36), (-0.5, 0.30)], False), ("N", -3.55, 1.62, [(-0.36, -0.13), (0.36, 0.0), (-0.36, 0.13)], False), ("E", 1.35, 1.52, rect(0.62, 0.92), False),
              ("W", 1.05, 1.60, rect(0.46, 0.36), True), ("S", -1.75, 1.62, rect(0.42, 0.30), False)),
    "dining": (("W", 6.55, 0.0, CABINET, False), ("E", 6.90, 1.60, rect(0.44, 0.56), True), ("N", -0.35, 1.62, rect(0.72, 0.54), True)),
    "bedroom": (("N", -7.45, 0.075, HEADBOARD, False), ("N", -7.45, 1.62, rect(0.30, 0.42), True), ("E", 6.40, 1.38, round_(0.62, 0.86), False), ("W", 4.65, 1.62, rect(0.30, 0.36), True), ("S", -6.9, 1.6, rect(0.66, 0.48), True)),
}


# --- Walls
def holes_in(ax: float, ay: float, bx: float, by: float) -> list[tuple[Box, Hole]]:
    """The holes in a stretch of wall seen from its room, x from its left end, which is b."""
    out, axis = [], "x" if ay == by else "y"
    face, lo, hi = (ay, *sorted((ax, bx))) if axis == "x" else (ax, *sorted((ay, by)))
    start = bx if axis == "x" else by
    for h in HOLES.values():
        if h.along == axis and min(abs(h.lo - face), abs(h.hi - face)) < 1e-6 and h.a > lo - 1e-6 and h.b < hi + 1e-6:
            if h.kind in ("shut", "niche") and abs((h.hi if h.into > 0 else h.lo) - face) > 1e-6:
                continue
            u, v = sorted((abs(h.a - start), abs(h.b - start)))
            out.append(((u, h.z0, v, h.z1), h))
    return out


def facing(h: Hole, s: int) -> str:
    """The room on one side of a hole, "" for the street and the voids."""
    m, q = (h.a + h.b) / 2, h.hi + 0.02 if s > 0 else h.lo - 0.02
    return next((n for n, r in ROOMS.items() if within(r.poly, *((m, q) if h.along == "x" else (q, m)))), "")


def wood_of(h: Hole) -> tuple[str, Tint]:
    return ("oak", VARNISH) if h is HOLES["nursery"] else ("trim", WHITE)


def dress(p: Mesh, wide: float, name: str, side: str, holes: Sequence[tuple[Box, Hole]], e0: int, e1: int) -> None:
    """One wall along x at y 0, seen from -y: its paper, tiles, and the skirting, which stops at the casings."""
    mat, tint, _ = PAPER[name]
    first, bands = len(p.faces), [(-1e9, -1e9, 1e9, 1e9, mat, tint)]
    low = 0.055
    if name == "bath":
        low = 0.0
        bands += [(-1e9, 0, 1e9, 1.22, "tile", TILE), (-1e9, 1.22, 1e9, 1.262, "glaze", MAROON)]
        if side in "NEW":  # round the tub up to a hand over one's head
            a, b = {"N": (0, 9), "W": (Y1 - 0.86 - 4.25, 9), "E": (-1, 0.86)}[side]
            bands += [(a, 1.2, b, 1.80, "tile", TILE), (a, 1.80, b, 1.842, "glaze", MAROON)]
    if name == "nursery" and side == "W":
        bands = [(-1e9, -1e9, 1e9, 1e9, "plaster", YELLOW)]
    if any(b[1] < 0.01 for b, _ in holes):
        low = 0.0
    if name == "nursery" and side == "N":
        rolled(p, wide)
    else:
        lay(p, low, [(0, CEIL), (wide, CEIL)], [b for b, _ in holes], bands)
    for i in range(first, len(p.faces)):
        if p.mats[i] == "tile":
            p.uvs[i] = p.uvs[i] * 1.39  # four and a quarter inches
    if name == "bath":
        return
    if name not in ("kitchen", "closet", "wardrobe"):
        moulding(p, 0, wide, CROWN, "trim", WHITE, e0, e1)
    x, e = 0.0, e0
    for (a, z0, b, _), h in [*sorted(holes, key=lambda q: q[0][0]), ((wide, 0, wide, 0), None)]:
        w = CASING if h is not None and h.kind != "arch" else 0.0
        if z0 > 0.2:
            continue
        if a - w - x > 0.012:
            moulding(p, x, a - w, SKIRT, "trim", WHITE, e, e1 if h is None else 0)
        x, e = b + w, 0


STROKES = ((0.0, 1.20, 0.0, CEIL), (1.20, 1.44, 0.0, CEIL - 0.15), (1.43, 1.66, 0.60, CEIL - 0.40), (1.68, 1.91, 0.84, 1.97), (2.10, 2.32, 1.18, 1.72))


def rolled(p: Mesh, wide: float) -> None:
    """The nursery's back wall, yellow as far as the roller got: strokes a hand and a half wide, each ending higher or lower than the last, dry where it left the wall."""
    xs = np.unique(np.round([0, wide, *(x + e for a, b, *_ in STROKES for x in (a, b) for e in (-0.007, 0.007) if 0 < x + e < wide)], 4))
    zs = np.unique(np.round([0.05, CEIL, *np.linspace(0.3, CEIL - 0.3, 13), *(z + e for *_, a, b in STROKES for z in (a, b) for e in (-0.06, -0.015, 0.035) if 0.05 < z + e < CEIL)], 4))
    gx, gz = np.meshgrid(xs, zs)
    much = np.zeros(gx.shape)
    for k, (a, b, lo, hi) in enumerate(STROKES):
        ragged = 0.03 * np.sin(gx * 31 + k * 2)
        full = np.clip((gz - lo - ragged) / 0.08 + 1, 0, 1) * np.clip((hi + ragged - gz) / 0.08 + 1, 0, 1)
        much = np.maximum(much, ((gx > a - 0.001) & (gx < b + 0.001)) * full * (1 if k < 2 else 0.86 + 0.14 * np.sin(gz * 9 + k)))
    dye = np.array(PRIMED[:3]) + much[..., None] * (np.array(YELLOW[:3]) - np.array(PRIMED[:3]))
    n = len(xs)
    p.add(np.c_[gx.ravel(), 0 * gx.ravel(), gz.ravel()], [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(zs) - 1) for i in range(n - 1)], "plaster", np.c_[dye.reshape(-1, 3), np.zeros(gx.size)])


def scraps(p: Mesh) -> None:
    """What the steam did not get off: the children's old paper, pink sprigs, in corners and over the skirting."""
    old = srgb("#c9aaa0", "wallpaper_small")
    for k, (side, x, y, z, r, flat_) in enumerate((("E", -5.55, 0.42, 2.30, 0.12, 0.7), ("E", -5.55, 1.1, 0.16, 0.09, 0.45), ("E", -5.55, 2.35, 2.36, 0.10, 0.4), ("E", -5.55, 2.9, 1.42, 0.05, 1.3), ("S", -5.95, Y0, 2.33, 0.14, 0.5), ("S", -6.12, Y0, 0.55, 0.06, 1.2), ("S", -8.4, Y0, 2.34, 0.09, 0.6),
                                                   ("S", -8.86, Y0, 0.30, 0.07, 1.5), ("E", -5.55, 1.72, 1.86, 0.045, 0.8), ("N", -6.55, 4.15, 2.33, 0.11, 0.55))):
        with on(p, side, x, y, z):
            o = [(u * (1 + 0.14 * math.sin(i * 2.7 + k)), v * (1 + 0.18 * math.sin(i * 1.9 + k * 3))) for i, (u, v) in enumerate(blob(0, 0, r, k * 7 + 3, 22, flat_))]
            top = CEIL - z - 0.002
            p.poly([(u * 1.05, -0.0009, min(v * 1.05, top)) for u, v in o], "paper", srgb("#b8ad98", "paper"))  # its torn white edge
            p.poly([(u, -0.0016, min(v, top)) for u, v in o], "wallpaper_small", old)


def ghost(p: Mesh, side: str, x: float, y: float, z: float, shape: Sequence[tuple[float, float]], mat: str, fresh: Tint, nail: bool, dust: Tint) -> None:
    """Where something hung: the wall as it was before the sun, a line of dust along its edge, darkest above, and perhaps the nail."""
    with on(p, side, x, y, z):
        q = np.asarray(shape, float)
        n, c = len(q), (q.min(0) + q.max(0)) / 2
        half = np.maximum(np.ptp(q, axis=0) / 2, 1e-3)
        out = c + (q - c) * (1 + 0.007 / half)
        p.poly([(u, -0.0012, v) for u, v in q], mat, fresh)
        up = np.clip((q[:, 1] - c[1]) / half[1], -1, 1)
        k = 0.80 - 0.10 * up
        ink = np.vstack([np.c_[np.outer(k, dust[:3]), np.zeros(n)], np.c_[np.outer(0 * k + 1, dust[:3]), np.zeros(n)]])
        p.add(np.array([(u, -0.0014, v) for u, v in q] + [(u, -0.0004, v) for u, v in out]), [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], mat, ink)
        if nail:
            h = c[1] + half[1] - min(0.07, half[1] * 0.3)
            p.tube([(c[0], 0.0, h), (c[0], -0.016, h + 0.005)], 0.0011, "metal", 6, srgb("#6a665e", "metal"), caps=False)
            p.tube([(c[0], -0.016, h + 0.005), (c[0], -0.0172, h + 0.0054)], 0.0027, "metal", 8, srgb("#8a867c", "metal"))
        elif len(shape) < 41 and half[0] < 0.6:  # only its hole
            h = c[1] + half[1] - min(0.07, half[1] * 0.3)
            p.poly([(c[0] + 0.0022 * math.cos(t), -0.0017, h + 0.0022 * math.sin(t)) for t in np.arange(8) / 8 * 2 * math.pi], "rubber", (0.4, 0.4, 0.4, 0))


def ghosts(p: Mesh, name: str) -> None:
    mat, faded, fresh = PAPER[name]
    xs, ys = [q[0] for q in ROOMS[name].poly], [q[1] for q in ROOMS[name].poly]
    for side, where, z, shape, nail in GHOSTS.get(name, ()):
        x, y = {"N": (where, max(ys)), "S": (where, min(ys)), "W": (min(xs), where), "E": (max(xs), where)}[side]
        ghost(p, side, x, y, z, shape, mat, fresh, nail, dim(faded, 0.86))


def room(a: Asset, name: str) -> None:
    """Walls, ceiling, floor of one room, and the holes that belong to it."""
    p, q = a.near, ROOMS[name].poly
    n = len(q)
    for i in range(n):
        (ax, ay), (bx, by) = q[i], q[(i + 1) % n]
        yaw = round(math.degrees(math.atan2(ay - by, ax - bx)))
        with at(p, (bx, by, 0), yaw):
            dress(p, math.hypot(bx - ax, by - ay), name, {0: "N", 90: "W", -90: "E"}.get(yaw, "S"), holes_in(ax, ay, bx, by), corner(q, (i + 1) % n), corner(q, i))
    sheet(p, rects(q), CEIL, "plaster", CEILING, down=True)
    ghosts(p, name)
    if name == "nursery":
        scraps(p)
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
    return facing(h, h.into) if h.kind in ("door", "shut", "niche") else facing(h, 1) or facing(h, -1)


def walls(a: Asset) -> None:
    """What stops a body, all rooms together."""
    for b in solid():
        a.solid_box(*b)


# --- Floors
def tread(x: float, y: float) -> float:
    """0 to 1: how worn the floor is there."""
    best = 9.0
    for road in PATHS:
        for (ax, ay), (bx, by) in pairwise(road):
            d = np.array([bx - ax, by - ay])
            s = float(np.clip(((x - ax) * d[0] + (y - ay) * d[1]) / (d @ d), 0, 1))
            best = min(best, math.hypot(x - ax - d[0] * s, y - ay - d[1] * s))
    return float(np.exp(-((best / 0.32) ** 2)))


RUGS: dict[str, Box] = {"living": (2.24, 0.98, 5.72, 3.38), "hall": (-5.0, 3.36, -1.5, 3.99), "nursery": (-8.75, 0.95, -6.75, 2.30), "dining": (-2.05, 4.85, 0.05, 7.05)}
"""Where a rug lay for thirty-eight years: nobody walked on these boards, and no sun came to them."""
FRESH = np.array([1.34, 1.36, 1.38])
"""How much lighter they are there: varnish that never yellowed."""


def boards(p: Mesh, boxes: Sequence[Box], seed: int, rug: Box | None, wide: float = 0.0572) -> None:
    """Oak strips of two inches and a quarter along x, boards of all lengths, joints staggered, no two of one colour. They share their corners, so that the light on them has no seams. A pale field where the rug was, a dark line of old wax round it."""
    rng = np.random.default_rng(seed)
    for x0, y0, x1, y1 in boxes:
        n = max(1, round((y1 - y0) / wide))
        line = lambda j, y0=y0, y1=y1, n=n: y0 + (y1 - y0) * j / n
        in_rug = [rug is not None and rug[1] < line(j + 0.5) < rug[3] for j in range(n)]
        at_rim = [rug is not None and not in_rug[j] and (in_rug[max(j - 1, 0)] or in_rug[min(j + 1, n - 1)]) for j in range(n)]
        rows: list[list[float]] = []
        ends: list[set[float]] = []
        for j in range(n):
            cuts, x = [x0], x0 + rng.uniform(0.3, 2.6)
            while x < x1 - 0.2:
                if not (rows and min(abs(x - c) for c in rows[-1]) < 0.14):
                    cuts.append(round(float(x), 4))
                x += rng.uniform(1.1, 2.9)
            ends.append(set(cuts))
            if in_rug[j] and rug:
                cuts += [v for v in (rug[0] - 0.03, rug[0], rug[2], rug[2] + 0.03) if x0 < v < x1]
            steps = sorted({*cuts, x1})
            rows.append(steps)
        index: dict[tuple[float, int], int] = {}
        faces, tints, uvs = [], [], []
        for j, cuts in enumerate(rows):
            lines = [sorted({*(rows[k] if k >= 0 else []), *(rows[k + 1] if k + 1 < n else [])}) for k in (j - 1, j)]
            for a, b in pairwise(cuts):
                if a in ends[j]:  # a new board; else the same one runs on under where the rug began
                    k, warm, du, dv = rng.normal(1, 0.085), rng.normal(0, 0.03), rng.uniform(0, 5), rng.uniform(0, 5)
                corners = [(x, j) for x in lines[0] if a <= x <= b] + [(x, j + 1) for x in lines[1][::-1] if a <= x <= b]
                faces.append([index.setdefault(c, len(index)) for c in corners])
                pos = [(x, line(i)) for x, i in corners]
                m = (a + b) / 2
                pale = in_rug[j] and rug is not None and rug[0] < m < rug[2]
                rim = (in_rug[j] and not pale and rug is not None and rug[0] - 0.031 < m < rug[2] + 0.031) or (at_rim[j] and rug is not None and rug[0] < m < rug[2])
                hue = np.array([OAK[0] * (1 + warm), OAK[1], OAK[2] * (1 - warm)]) * k * (FRESH if pale else 0.80 if rim else 1.0)
                worn = [0.0 if pale else tread(*q) for q in pos]
                tints.append(np.array([(*(hue * (1 + np.array([0.10, 0.11, 0.13]) * w)), 0.02 if pale else 0.06 + 0.2 * w) for w in worn]))
                uvs.append(np.array([(y + du, x + dv) for x, y in pos]))
        first = len(p.faces)
        patch(p, np.array([(x, line(i), 0) for x, i in index]), faces, "oak", tints, smooth=False)
        p.uvs[first:] = uvs
        gaps, w = [], 0.0007  # wax and dust of all those years between the boards, wider here and there
        for j in range(1, n):
            for a, b in pairwise(np.r_[x0, np.sort(rng.uniform(x0, x1, max(1, round((x1 - x0) / 1.3)))), x1]):
                k = w * rng.uniform(0.45, 1.35)
                gaps.append([(a, line(j) - k), (b, line(j) - k), (b, line(j) + k), (a, line(j) + k)])
        for j in range(n):
            for x in ends[j] - {x0}:
                k = w * rng.uniform(0.5, 1.5)
                gaps.append([(x - k, line(j)), (x + k, line(j)), (x + k, line(j + 1)), (x - k, line(j + 1))])
        p.add(np.array([(*q, 0.0005) for g in gaps for q in g]), [range(4 * i, 4 * i + 4) for i in range(len(gaps))], "oak", (0.10, 0.09, 0.08, 0.0))


def pile(p: Mesh, boxes: Sequence[Box], tint: Tint, fresh: Sequence[Box] = (), step: float = 0.36) -> None:
    """Carpet from wall to wall, flatter where one walked; deep and unfaded where something stood on it."""
    for x0, y0, x1, y1 in boxes:
        cut = lambda a, b, more: np.array(sorted({*np.round(np.linspace(a, b, max(1, round((b - a) / step)) + 1), 4), *(v for v in more if a < v < b)}))
        xs, ys = cut(x0, x1, [v for f in fresh for v in f[::2]]), cut(y0, y1, [v for f in fresh for v in f[1::2]])
        nx = len(xs)
        gx, gy = np.meshgrid(xs, ys)
        spots = np.c_[gx.ravel(), gy.ravel()]
        worn = np.array([tread(*q) for q in spots])
        faces, tints = [], []
        for j in range(len(ys) - 1):
            for i in range(nx - 1):
                f = (j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
                m = spots[list(f)].mean(0)
                k = 0.80 if any(a < m[0] < c and b < m[1] < d for a, b, c, d in fresh) else 1.0
                faces.append(f)
                tints.append(np.array([(*(c * k * (1 + 0.10 * worn[q]) for c in tint[:3]), 0.05 + 0.2 * worn[q]) for q in f]))
        patch(p, np.c_[spots, 0 * worn], faces, "carpet", tints, smooth=False)


def dent(p: Mesh, x: float, y: float, tint: Tint, r: float = 0.028) -> None:
    """Where a foot stood: the pile pressed flat, a ring of it leaning in."""
    t = np.arange(14) / 14 * 2 * math.pi
    ring = lambda q, z: np.c_[x + q * np.cos(t), y + q * np.sin(t), np.full(14, z)]
    v = np.vstack([ring(r * 1.5, 0.0005), ring(r, 0.0012), ring(r * 0.86, 0.001)])
    ink = np.repeat([dim(tint, 0.96), dim(tint, 0.62), dim(tint, 0.50)], 14, 0)
    p.add(v, [*((k * 14 + i, k * 14 + (i + 1) % 14, (k + 1) * 14 + (i + 1) % 14, (k + 1) * 14 + i) for k in range(2) for i in range(14)), tuple(range(28, 42))], "carpet", ink)


FRIDGE: Box = (4.26, 4.25, 5.14, 4.99)
"""Where the old couple's refrigerator stood."""


def nine_inch(p: Mesh, boxes: Sequence[Box], size: float = 0.2286) -> None:
    """Asphalt tiles of 1958, cream and a brown grey by turns, streaked; laid by himself, and true. Waxed for thirty-eight years, but not under the refrigerator."""
    cream, grey = srgb("#c3b99c", "linoleum"), srgb("#80796a", "linoleum")
    for b in boxes:
        ox, oy = 0.60, 4.25
        cut = lambda o, lo, hi, more: sorted({lo, hi, *(o + size * i for i in range(-1, 40) if lo < o + size * i < hi), *(v for v in more if lo < v < hi)})
        for (u0, u1), (v0, v1) in ((u, v) for u in pairwise(cut(ox, b[0], b[2], FRIDGE[::2])) for v in pairwise(cut(oy, b[1], b[3], FRIDGE[1::2]))):
            x, y = (u0 + u1) / 2, (v0 + v1) / 2
            i, j = math.floor((x - ox) / size + 1e-6), math.floor((y - oy) / size + 1e-6)
            clean = FRIDGE[0] < x < FRIDGE[2] and FRIDGE[1] < y < FRIDGE[3]
            k = (1 + 0.05 * math.sin(i * 7.1 + j * 3.3)) * (1.22 if clean else 1.0)
            c = cream if (i + j) % 2 else grey
            q = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            p.add(np.array([(*w, 0) for w in q]), [range(4)], "linoleum", np.array([(*(s * k * (1 - (0 if clean else 0.07 * tread(*w))) * (1.0 if clean or n < 2 else 0.93) for n, s in enumerate(c[:3])), 0.0 if clean else 0.05 + 0.2 * tread(*w)) for w in q]))
            p.uvs[-1] = np.array([((x_ - ox) / size * 0.3, (y_ - oy) / size * 0.3) for x_, y_ in q])  # the joints of the picture on ours


MOSS, BEIGE = srgb("#6d7350", "carpet"), srgb("#a8937c", "carpet")


def under(p: Mesh, name: str) -> None:
    """What the room stands on."""
    q = ROOMS[name].poly
    if name == "kitchen":
        nine_inch(p, rects(q))
    elif name == "bath":  # one inch hexagons would be too many; two inch squares, pink and white
        cells(p, lambda u, v: np.c_[-4.2 + 1.6 * u, 4.25 + 3.37 * v, 0 * u], 15, 32, "tile", lambda i, j: srgb("#cbbdb2", "tile") if (i + j) % 2 else srgb("#b78f88", "tile"), smooth=False, metres=(1.6 * 1.39, 3.37 * 1.39))
    elif name in ("empty", "closet"):
        pile(p, rects(q), MOSS, ((-4.05, 1.05, -3.05, 3.10),) if name == "empty" else ())
        if name == "empty":
            for x, y in ((-4.0, 1.12), (-3.1, 1.12), (-4.0, 3.02), (-3.1, 3.02), (-1.62, 0.95), (-1.62, 1.85), (-1.14, 0.95), (-1.14, 1.85)):
                dent(p, x, y, MOSS, 0.030 if x < -3 else 0.017)
    elif name in ("bedroom", "wardrobe"):
        pile(p, rects(q), BEIGE)
        if name == "bedroom":
            for x in (-8.42, -8.14, -6.62, -6.34):
                for y in (7.25, 7.55):
                    dent(p, x, y, BEIGE, 0.017)
    else:
        boards(p, rects(q), len(name) * 7, RUGS.get(name))


# --- Holes
def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a stool under a window, a leaf in a door."""
    out = 0 if h.kind not in ("window", "front", "back", "bay") else -1 if (h.lo < Y0 and h.along == "x") or h.lo < X0 else 1
    """on which side the street is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    mat, tint = wood_of(h)
    if h.kind == "bay":
        bay(p, h)
        return
    if h.kind == "niche":  # for the telephone, as every house of that year had one: a hollow in the plaster, a board
        c, k = PAPER["hall"][1], h.lo + 0.084
        lay4(p, h.a, h.lo, h.z0, h.b, k, h.z1, c)
        for i in range(len(p.mats) - 4, len(p.mats)):
            p.mats[i] = "plaster"
        quad(p, h.a, h.z0, h.b, h.z1, "plaster", dim(c, 0.95), k)
        p.bevel_box((h.a - 0.03, h.lo - 0.105, h.z0 - 0.02), (h.b + 0.03, k, h.z0), 0.006, "trim", WHITE)
        return
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "arch":  # plastered round, no wood
            c = PAPER["hall"][1]
            p.poly([(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], "plaster", c)
            p.poly([(a, lo, 0), (a, hi, 0), (a, hi, z1), (a, lo, z1)], "plaster", c)
            p.poly([(b, lo, z1), (b, hi, z1), (b, hi, 0), (b, lo, 0)], "plaster", c)
            boards_under(p, h)
            return
        if h.kind == "window":
            lay4(p, a, lo, z0, b, hi, z1, WHITE)
            sashes(p, h, out)
        else:
            t = 0.018
            deep = (lo, hi) if h.kind != "shut" else (hi - 0.075, hi) if h.into > 0 else (lo, lo + 0.075)
            first = len(p.mats)
            lay4(p, a + t, deep[0], z0, b - t, deep[1], z1 - t, tint, sill=False)
            for y, s in ((lo, 1), (hi, -1)):  # the edges a casing leaves in sight
                if (-s in seen) or h.kind in ("front", "back"):
                    for x0, x1, c0, c1 in ((a, a + t, 0, z1), (b - t, b, 0, z1), (a + t, b - t, z1 - t, z1)):
                        p.poly([(x0, y, c0), (x1, y, c0), (x1, y, c1), (x0, y, c1)][::s], "trim", tint)
            if h.kind == "door" or h is HOLES["dining"]:
                m = hi - 0.055 if h.into > 0 else lo + 0.055
                for box in ((a + t, 0, a + t + 0.011, z1 - t), (b - t - 0.011, 0, b - t, z1 - t), (a + t, z1 - t - 0.011, b - t, z1 - t)):
                    p.box((box[0], m - 0.018, box[1]), (box[2], m + 0.018, box[3]), "trim", tint, skip="b")
            if mat != "trim":
                p.mats[first:] = [mat] * (len(p.mats) - first)
            if h is HOLES["dining"]:  # three halves of hinges, and nothing on them
                for z in (0.18, 0.98, 1.76):
                    p.box((a + t, hi - 0.034, z), (a + t + 0.002, hi - 0.004, z + 0.088), "metal", NICKEL, skip="l")
                    p.tube([(a + t + 0.004, hi - 0.001, z), (a + t + 0.004, hi - 0.001, z + 0.088)], 0.005, "metal", 10, NICKEL)
        for y, s in ((lo, -1), (hi, 1)):
            if s in seen:
                casing(p, h, y, s, mat, tint)
        if h.kind == "shut":  # it stands near the face it is seen from, a finger back
            face, s = (hi, -1) if h.into > 0 else (lo, 1)
            with at(p, ((a if s > 0 else b) + s * 0.018, face + s * 0.042, 0), 0 if s > 0 else 180):
                p.box((-0.018, -0.042, 0), (b - a - 0.018, 0.0, 0.0125), "oak", dim(OAK, 0.86), skip="blrk")  # a sill, or one sees out under it
                if h is HOLES["furnace"]:
                    louvred(p, b - a - 0.036, z1 - 0.022)
                else:
                    leaf(p, b - a - 0.036, z1 - 0.022, sides=(-1,), knob=h.hinge * s < 0, paint=BROWN if h is HOLES["side"] else None, lights=h is HOLES["side"], glass=False)
        elif h.kind == "door":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03)
                hinges(p, h.hinge * h.into)
        elif h.kind == "back":  # he is in and out tonight, with a lead over the threshold
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03, paint=BROWN, outer=h.hinge * h.into, lights=True)
                hinges(p, h.hinge * h.into)
        elif h.kind == "front":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.03, 2.03, paint=BROWN, outer=h.hinge * h.into, lights=True)
                hinges(p, h.hinge * h.into)
        if open_(h):
            boards_under(p, h)


def boards_under(p: Mesh, h: Hole) -> None:
    """The saddle between two floors, hollowed where one steps; where oak meets oak only a board across."""
    p.box((h.a, h.lo if h.kind != "front" else 0.09, 0), (h.b, h.hi, 0.002 if h.kind == "arch" else 0.007), "oak", dim(OAK, 0.88), skip="blr")


def casing(p: Mesh, h: Hole, y: float, s: int, mat: str, tint: Tint) -> None:
    """One thin board up, over and down again, its corners mitred; under a window a stool with a round nose and an apron. s: which way the room lies."""
    a, b, z0, z1, n = h.a, h.b, h.z0, h.z1, len(CASE)
    foot = z0 if h.kind in ("window", "bay") else 0.0
    ring = lambda x, z, i, j: [(x + i * u, y + s * d, z + j * u) for u, d in CASE]
    v = np.array([*ring(a, foot, -1, 0), *ring(a, z1, -1, 1), *ring(b, z1, 1, 1), *ring(b, foot, 1, 0)])
    f = [(k * n + i, k * n + i + 1, k * n + n + i + 1, k * n + n + i) for k in range(3) for i in range(n - 1)]
    p.add(v, f if s > 0 else [q[::-1] for q in f], mat, tint)
    if h.kind in ("window", "bay"):
        y0, y1 = sorted((y - s * 0.02, y + s * 0.045))
        p.bevel_box((a - CASING - 0.02, y0, z0 - 0.02), (b + CASING + 0.02, y1, z0 + 0.003), 0.008, "trim", tint)
        q = np.array([(x, y + s * d, z0 - 0.02 - u) for x in (a - CASING, b + CASING) for u, d in ((0, 0.012), (0.046, 0.0105), (0.054, 0.006), (0.057, 0))])
        g = [(i, i + 1, 5 + i, 4 + i) for i in range(3)]
        p.add(q, g if s < 0 else [w[::-1] for w in g], "trim", tint)
        for k, turn in ((0, -1), (4, 1)):
            p.poly([*q[k : k + 4], (q[k][0], y, z0 - 0.02)][:: turn * (1 if s < 0 else -1)], "trim", tint)


def sash(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: Callable[[float], float], turn: int, whole: bool = False) -> None:
    """Two sashes as one sees them from within, one pane each, the upper behind the lower, a catch and two lifts; whole: one pane that does not open. y: from a depth in the wall to where that is; turn: 1 if one looks toward -y."""
    face = lambda a, c, b, d, deep: p.poly([(a, y(deep), c), (b, y(deep), c), (b, y(deep), d), (a, y(deep), d)][::-turn], "trim", WHITE)
    mid = (z0 + z1) / 2
    for c0, c1, d, t in ((z0, z1, 0.0525, 0.028),) if whole else ((mid - 0.018, z1, 0.0445, 0.04), (z0, mid + 0.018, 0.0675, 0.045)):
        for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
            face(*q, d)
        a, b, c, e, g = x0 + t, c0 + t, x1 - t, c1 - t, 0.010  # putty: a slope from the sash down to the pane
        v = [(x, y(q), z) for q, h in ((d, 0.0), (d - 0.009, g)) for x, z in ((a + h, b + h), (c - h, b + h), (c - h, e - h), (a + h, e - h))]
        p.add(np.array(v), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i)[::-turn] for i in range(4)], "trim", dim(WHITE, 0.94))
    near = 0.0705 if not whole else 0.056  # the stops: a thin strip round the frame that keeps them in
    v = [(x, y(near + q), z) for h, q in ((0.0, 0.012), (0.009, 0.012), (0.012, 0.009), (0.012, 0.0)) for x, z in ((x0 + h, z0 + h), (x1 - h, z0 + h), (x1 - h, z1 - h), (x0 + h, z1 - h))]
    p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i)[::-turn] for k in range(3) for i in range(4)], "trim", WHITE)
    if whole:
        return
    u, y0, y1 = (x0 + x1) / 2, *sorted((y(0.0675), y(0.092)))
    p.bevel_box((u - 0.022, y0, mid + 0.017), (u + 0.022, y1, mid + 0.027), 0.002, "metal", NICKEL)
    p.tube([(u + 0.004, (y0 + y1) / 2, mid + 0.026), (u + 0.004, (y0 + y1) / 2, mid + 0.033), (u - 0.028, (y0 + y1) / 2 + 0.004, mid + 0.036)], 0.0045, "metal", 8, NICKEL)
    for k in (-1, 1):
        q = sorted((y(0.0675), y(0.082)))
        p.bevel_box((u + k * (x1 - x0) * 0.27 - 0.022, q[0], z0 + 0.012), (u + k * (x1 - x0) * 0.27 + 0.022, q[1], z0 + 0.024), 0.004, "metal", NICKEL)


def sashes(p: Mesh, h: Hole, out: int) -> None:
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    sash(p, h.a, h.z0, h.b, h.z1, lambda d: outer - out * d, 1 if out < 0 else -1)


BAY = 0.07
"""How far within its outside the bay is lined."""


def bay_plan() -> tuple[list[tuple[float, float]], list[tuple[tuple[float, float], float, float, float, float]]]:
    """Its inner corners from left to right, and for each of its three sides: where its outside begins, how it is turned, its length, and from where to where its lining goes."""
    h = HOLES["w_bay"]
    side, out = 0.8, 0.8 * math.sqrt(0.5)
    l, r, e = h.a + out, h.b - out, BAY * math.tan(math.radians(22.5))
    inner = [(h.a, BAY * math.sqrt(2)), (l + e, -out + BAY), (r - e, -out + BAY), (h.b, BAY * math.sqrt(2))]
    return inner, [((h.a, 0.0), -45, side, -BAY, side - e), ((l, -out), 0, r - l, e, r - l - e), ((r, -out), 45, side, e, side + BAY)]


def bay(p: Mesh, h: Hole) -> None:
    """The bay window from within: its lining of boards, one large pane between two that open, and the deep board one could sit on."""
    inner, sides = bay_plan()
    for (at_, yaw, long, a, b), whole in zip(sides, (False, True, False), strict=True):
        with at(p, (*at_, 0), yaw):
            x0, x1 = 0.1, long - 0.1
            lay(p, h.z0, [(a, h.z1), (b, h.z1)], [(x0, h.z0 - 0.001, x1, h.z1 + 0.001)], [(-1e9, -1e9, 1e9, 1e9, "trim", WHITE)], y=BAY, flip=True)
            lay4(p, x0, LIP, h.z0, x1, BAY, h.z1, WHITE)
            sash(p, x0, h.z0, x1, h.z1, lambda d: d, 1, whole)
    ring = [(h.a, Y0), *inner, (h.b, Y0)]
    p.poly([(x, y, h.z1) for x, y in ring[::-1]], "trim", WHITE)
    for x, turn in ((h.a, 1), (h.b, -1)):
        p.poly([(x, inner[0][1], h.z0), (x, Y0, h.z0), (x, Y0, h.z1), (x, inner[0][1], h.z1)][::turn], "trim", WHITE)
    casing(p, h, Y0, 1, "trim", WHITE)
    p.poly([(x, y, h.z0 + 0.003) for x, y in ring], "trim", dim(WHITE, 0.97))


# --- Doors
def leaf(p: Mesh, w: float, h: float, *, sides: Sequence[int] = (-1, 1), knob: bool = True, paint: tuple[str, Tint] | None = None, outer: int = 0, lights: bool = False, glass: bool = True, t: float = 0.0175) -> None:
    """A flush door from its hinge along x: birch, or the front door's brown outside (`outer`) and white within. lights: three small panes that step up toward the knob."""
    panes = [(w / 2 - 0.27 + 0.19 * k, 1.28 + 0.13 * k, w / 2 - 0.11 + 0.19 * k, 1.5 + 0.13 * k) for k in range(3)] if lights else []
    skin = lambda s: ("oak", BIRCH) if paint is None else paint if s == outer else ("trim", WHITE)
    for s in sides:
        m, col = skin(s)
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            q = [(a, b, c, d) if s < 0 else (w - c, b, w - a, d) for a, b, c, d in panes]
            lay(p, 0.012, [(0, h), (w, h)], q, [(-1e9, -1e9, 1e9, 1e9, m, col)])
            for a, b, c, d in q:
                bead(p, a, b, c, d, m, col)
                lay4(p, a, 0, b, c, t, d, col)
                if not glass:
                    quad(p, a, b, c, d, "glass_dark", y=t * 0.6)
            for z in (0.95, *((1.13,) if outer else ())) if knob or outer else (0.95,):
                with at(p, (w - 0.06 if (s < 0) == knob else 0.06, 0, z), pitch=90):
                    prof = [(0.030, 0), (0.0295, 0.003), (0.0115, 0.010), (0.0105, 0.028), (0.020, 0.034), (0.0265, 0.043), (0.0265, 0.052), (0.021, 0.059), (0.0005, 0.061)] if z < 1 else [(0.024, 0), (0.0225, 0.011), (0.0005, 0.0125)]
                    p.lathe(prof, "chrome", 18, tint=NICKEL)
    if glass:
        for a, b, c, d in panes:
            p.clear(points=[(a, 0, b), (c, 0, b), (c, 0, d), (a, 0, d)])
    m, col = skin(-1 if paint is None else 9)
    p.poly([(0, -t, h), (w, -t, h), (w, t, h), (0, t, h)], m, col)
    if len(sides) > 1:
        p.poly([(w, -t, 0.012), (w, t, 0.012), (w, t, h), (w, -t, h)], m, col)
        p.poly([(0, t, 0.012), (0, -t, 0.012), (0, -t, h), (0, t, h)], m, col)
        p.poly([(0, t, 0.012), (w, t, 0.012), (w, -t, 0.012), (0, -t, 0.012)], m, col)
        p.box((w - 0.0005, -0.011, 0.92), (w + 0.0012, 0.011, 0.985), "metal", NICKEL, skip="l")  # the plate the latch comes out of


def bead(p: Mesh, x0: float, z0: float, x1: float, z1: float, mat: str, tint: Tint) -> None:
    """A thin round moulding round a pane."""
    v = [(x, -d, z) for g, d in ((0.016, 0.0), (0.011, 0.006), (0.004, 0.0065), (0.0, 0.0)) for x, z in ((x0 - g, z0 - g), (x1 + g, z0 - g), (x1 + g, z1 + g), (x0 - g, z1 + g))]
    p.add(np.array(v), [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(3) for i in range(4)], mat, tint, smooth=True)


def louvred(p: Mesh, w: float, h: float, t: float = 0.0175) -> None:
    """Before the furnace, which wants air: slats in a frame, white, dark behind them."""
    m = 0.07
    for x0, z0, x1, z1 in ((0, 0.012, m, h), (w - m, 0.012, w, h), (m, 0.012, w - m, 0.16), (m, 0.98, w - m, 1.07), (m, h - 0.09, w - m, h)):
        p.box((x0, -t, z0), (x1, t, z1), "trim", WHITE, skip="k")
    for a, b in ((0.16, 0.98), (1.07, h - 0.09)):
        quad(p, m, a, w - m, b, "rubber", (0.3, 0.3, 0.3, 0), 0.012)
        n = round((b - a) / 0.036)
        for i in range(n):
            z = a + (b - a) * i / n
            p.box((m, -0.0145, z), (w - m, -0.0145 + 0.004, z + 0.006), "trim", WHITE, skip="klr")
            p.poly([(m, -0.0145, z + 0.006), (w - m, -0.0145, z + 0.006), (w - m, 0.008, z + 0.034), (m, 0.008, z + 0.034)], "trim", WHITE)
    with at(p, (0.045, -t, 0.95), pitch=90):
        p.lathe([(0.012, 0), (0.009, 0.01), (0.017, 0.02), (0.015, 0.027), (0.0005, 0.029)], "chrome", 16, tint=NICKEL)


__all__ = ["BAY", "BEIGE", "BIRCH", "BROWN", "CASING", "FRIDGE", "GHOSTS", "MOSS", "NICKEL", "OAK", "PAPER", "RUGS", "WHITE", "YELLOW", "D", "L", "R", "bay_plan", "ghost", "leaf", "room", "walls"]
