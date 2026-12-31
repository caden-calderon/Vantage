"""What holds the house up where the party is: walls, floors, ceilings, windows from within, doors. As tools/dark/dawalls.py, for a brick ranch of 1959 on whose woodwork no paint has ever come: birch doors and thin casings gone the colour of
honey, pine boards in the hall, mustard paper, a room in rust, and a garage of studs with its joists bare.
Everything stands on z 0 = the floor, the garage's on DROP; build_party.py lifts it. `room` builds one room."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
from kit import Asset, Mesh, Tint, srgb
from paplan import (
    CEIL,
    DROP,
    HOLES,
    LIP,
    PATHS,
    ROOMS,
    X0,
    Y0,
    Y1,
    G,
    Hole,
    open_,
    rects,
    solid,
    way,
    within,
)
from shell import coat, lay
from things import at, dim, patch, quad

WHITE: Tint = (0.47, 0.462, 0.43, 0)
"""Ceilings: nineteen years of cigars."""
WOOD, HONEY = "oak", (0.52, 0.545, 0.56, 0.05)
"""All woodwork: birch, varnished once in 1959."""
TRIM: Tint = HONEY
STEEL, STEEL_C = srgb("#a9a79f", "metal"), srgb("#b9b6ab", "chrome")
BRASS_C = srgb("#ab8c48", "chrome")
OAK: Tint = (0.45, 0.47, 0.50, 0.05)
GREEN_DOOR, WHITE_DOOR = coat("#1f3c34"), coat("#d8d4c8")
"""As the two outer doors are painted in `party()`."""
CASING = 0.057

# Mouldings: how far they stand out of the wall and how high, from the bottom up
SKIRT = ((0.013, 0.0), (0.013, 0.058), (0.0105, 0.070), (0.0055, 0.079), (0.0, 0.082))
CAP = ((0.012, 0.905), (0.020, 0.909), (0.024, 0.918), (0.022, 0.929), (0.012, 0.936), (0.0, 0.938))
"""On top of the hall's boards."""
CASE = ((-0.004, 0.0), (-0.004, 0.007), (0.002, 0.0095), (0.024, 0.0135), (0.046, 0.0165), (0.053, 0.0155), (0.057, 0.0105), (0.057, 0.0))
"""A casing across: from its edge at the opening outward, and how far it stands out."""
LOW = 0.07
"""Walls begin behind the skirting."""

Rect = tuple[float, float, float, float]
MUSTARD: Tint = (0.5, 0.39, 0.2, 0)
"""On `wallpaper`, as the room behind the picture window always had it."""
CREAM, RUST, YOLK, PALE_Y = srgb("#d9cba6", "plaster"), srgb("#bf8a5e", "plaster"), srgb("#e2cf96", "plaster"), srgb("#ddd2ac", "plaster")
PINE: Tint = (0.62, 0.66, 0.60, 0.05)
SAGE = srgb("#b4bb9c", "wallpaper_small")
PLY: Tint = srgb("#8d8068", "oak")
_SKIRT = [(SKIRT, WOOD, HONEY)]
STYLE: dict[str, dict] = {
    # bands: what covers the wall from where to where, the later over the earlier; mould: (profile, material, tint)
    "hall": {"bands": [(0, 9, "plaster", CREAM), (0, 0.92, "panelling", PINE)], "mould": [(SKIRT, WOOD, HONEY), (CAP, WOOD, HONEY)]},
    "living": {"bands": [(0, 9, "wallpaper", MUSTARD)], "mould": _SKIRT},
    "picture": {"bands": [(0, 9, "plaster", RUST)], "mould": _SKIRT},
    "kitchen": {"bands": [(0, 9, "plaster", YOLK)], "mould": _SKIRT},
    "garage": {"bands": [(-9, 9, "oak", PLY)], "mould": [], "low": DROP},
    "wing": {"bands": [(0, 9, "plaster", CREAM)], "mould": _SKIRT},
    "coats": {"bands": [(0, 9, "wallpaper_small", SAGE)], "mould": _SKIRT},
    "bath": {"bands": [(0, 9, "plaster", PALE_Y), (0, 1.25, "tile", srgb("#d3c48e", "tile")), (1.25, 1.29, "glaze", srgb("#5a3a24", "glaze"))], "mould": [], "low": 0.0},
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
    return HONEY if name != "garage" else dim(HONEY, 0.86)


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
    first = len(p.faces)
    skins = [(-1e9, a, 1e9, b, mat, tint) for a, b, mat, tint in style["bands"]]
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


def frame(p: Mesh, x0: float, z0: float, x1: float, z1: float, w: float, out: float, mat: str = WOOD, tint: Tint = TRIM) -> None:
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
            dress(p, math.hypot(bx - ax, by - ay), style, holes_in(ax, ay, bx, by), corner(q, (i + 1) % n), corner(q, i), side, top=CEIL if name != "garage" else CEIL + 0.19)
    if name == "garage":
        joists(p)
    else:
        sheet(p, rects(q), CEIL, "plaster", WHITE, down=True)
    under(p, name)
    a.floor(q, ROOMS[name].low, ROOMS[name].floor)
    for h in HOLES.values():
        if mine(h) == name:
            hole(p, h)
            if h.kind in ("door", "front") and h.swing < 150:  # an open leaf stops a body too
                with along(p, h), at(p, *hinge(h)):
                    a.solid_box(0.04, -0.02, h.b - h.a - 0.04, 0.02)
            if open_(h):
                x0, y0, x1, y1 = way(h)
                a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 0, "wood")
    if name == "garage":
        steps(a)


def mine(h: Hole) -> str:
    """The room a hole is built with: the one its leaf opens into, else the one its high face looks into, else the other."""
    return facing(h, h.into) if h.kind in ("door", "shut") else facing(h, 1) or facing(h, -1)


def walls(a: Asset) -> None:
    """What stops a body, all rooms together."""
    for b in solid():
        a.solid_box(*b)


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
    """The garage's: poured in fields of a car's width, joints between them, sealed once and polished by feet since; where the car stands on other days a stain."""
    grey = srgb("#8a8379", "concrete")
    for x0, y0, x1, y1 in rects(q):
        nx, ny = 8, 16
        spot = lambda x, y: 1 - 0.34 * math.exp(-(((x + 8.25) / 0.42) ** 2 + ((y - 3.9) / 0.8) ** 2)) - 0.2 * math.exp(-(((x + 8.9) / 0.2) ** 2 + ((y - 4.9) / 0.3) ** 2))
        gx, gy = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
        ink = np.array([(*(c * spot(x, y) * (1 + 0.04 * math.sin(3 * x + y * 1.7)) for c in grey[:3]), 0.12) for x, y in zip(gx.ravel(), gy.ravel(), strict=True)])
        p.add(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)], [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)], "concrete", ink)
        for y in (y0 + (y1 - y0) / 3, y0 + (y1 - y0) * 2 / 3):
            p.poly([(x0, y - 0.005, z + 0.0006), (x1, y - 0.005, z + 0.0006), (x1, y + 0.005, z + 0.0006), (x0, y + 0.005, z + 0.0006)], "concrete", dim(grey, 0.42))


def joists(p: Mesh) -> None:
    """No ceiling in the garage: joists of two by eight from the gable to the house, sixteen inches apart, and boards laid over them up there, dark."""
    raw: Tint = (0.40, 0.42, 0.44, 0.0)
    z0, z1 = CEIL, CEIL + 0.19
    p.poly([(X0, Y0, z1), (X0, Y1, z1), (G, Y1, z1), (G, Y0, z1)], "panelling", (0.30, 0.30, 0.30, 0))
    n = 18
    for i in range(n + 1):
        y = Y0 + 0.02 + (Y1 - Y0 - 0.04) * i / n
        k = 1 + 0.08 * math.sin(i * 2.3)
        p.box((X0, y - 0.019, z0), (G, y + 0.019, z1), "oak", dim(raw, k), skip="lrt")
    for a, b in pairwise([Y0 + 0.039 + (Y1 - Y0 - 0.04) * i / n for i in range(n + 1)]):  # the blocks between them, in the middle
        p.box(((X0 + G) / 2 - 0.019, a, z0 + 0.02), ((X0 + G) / 2 + 0.019, b - 0.038, z1), "oak", dim(raw, 0.9), skip="fkt")


def steps(a: Asset) -> None:
    """One step of planks before the kitchen's door, half as high as the garage is lower."""
    p, h = a.near, HOLES["garage"]
    x0, x1, y0, y1, z = G - 0.34, G - 0.002, h.a - 0.12, h.b + 0.12, DROP / 2
    wood: Tint = (0.42, 0.43, 0.44, 0.1)
    for k in range(3):
        u = x0 + (x1 - x0) * k / 3
        p.bevel_box((u + 0.002, y0, z - 0.032), (u + (x1 - x0) / 3 - 0.003, y1, z), 0.004, "oak", dim(wood, 1 + 0.07 * math.sin(k * 5)))
    for y in (y0 + 0.03, (y0 + y1) / 2, y1 - 0.03 - 0.036):
        p.box((x0 + 0.02, y, DROP), (x1, y + 0.036, z - 0.032), "oak", dim(wood, 0.85), skip="bkt" if y > y0 + 0.5 else "bt")
    a.floor([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z, "wood")


GOLD = srgb("#a5803c", "carpet")


def under(p: Mesh, name: str) -> None:
    """What the room stands on."""
    q = ROOMS[name].poly
    if name == "kitchen":
        lino(p, rects(q), srgb("#c0b48e", "linoleum"), srgb("#a4814c", "linoleum"))
    elif name == "garage":
        slab(p, q, DROP)
    elif name == "bath":  # two-inch squares
        first = len(p.faces)
        p.poly([(*c, 0) for c in q], "tile", srgb("#a89c78", "tile"))
        p.uvs[first] = p.uvs[first] * 2.95
    elif name in ("picture", "coats"):
        pile(p, rects(q), GOLD if name == "picture" else srgb("#8d8a6c", "carpet"), step=0.3)
    else:
        sheet(p, rects(q), -0.003, "oak", dim(OAK, 0.4))
        strips(p, rects(q), len(name) * 7)


# --- Holes
def hole(p: Mesh, h: Hole) -> None:
    """Jambs, casings on the sides one sees, a stool under a window, a leaf in a door."""
    out = 0 if h.kind not in ("window", "front", "garage") else -1 if (h.lo < Y0 and h.along == "x") or h.lo < X0 else 1
    """on which side the outside is, if on any"""
    seen = (-out,) if out else (h.into,) if h.kind == "shut" else (-1, 1)
    if h.kind == "garage":
        overhead(p, h)
        return
    tint = trim_of(facing(h, seen[-1]))
    with along(p, h):
        a, b, lo, hi, z0, z1 = h.a, h.b, h.lo, h.hi, h.z0, h.z1
        if h.kind == "window":
            lay4(p, a, lo, z0, b, hi, z1, tint)
            sashes(p, h, out)
            if h is HOLES["w_side"]:  # beside the front door, in one frame with it: a panel under the pane
                with at(p, (0, hi, 0), 180):
                    quad(p, -b, 0.0, -a, z0, WOOD, tint)
                    frame(p, -b + 0.045, 0.12, -a - 0.045, z0 - 0.07, 0.022, 0.009, WOOD, tint)
                    quad(p, -a, 0.0, -HOLES["front"].b, z1, WOOD, tint)
            else:
                casing(p, h, hi if out < 0 else lo, 1 if out < 0 else -1, tint)
            return
        t = 0.018
        deep = (lo, hi) if h.kind != "shut" else (hi - 0.075, hi) if h.into > 0 else (lo, lo + 0.075)
        lay4(p, a + t, deep[0], z0, b - t, deep[1], z1 - t, tint, sill=False)
        for y, s in ((lo, 1), (hi, -1)):  # the edges a casing leaves in sight
            if (-s in seen) or h.kind == "front":
                c = trim_of(facing(h, -s))
                for x0, x1, c0, c1 in ((a, a + t, 0, z1), (b - t, b, 0, z1), (a + t, b - t, z1 - t, z1)):
                    p.poly([(x0, y, c0), (x1, y, c0), (x1, y, c1), (x0, y, c1)][::s], WOOD, c)
        if h.kind == "door":
            m = hi - 0.055 if h.into > 0 else lo + 0.055
            for box in ((a + t, 0, a + t + 0.011, z1 - t), (b - t - 0.011, 0, b - t, z1 - t), (a + t, z1 - t - 0.011, b - t, z1 - t)):
                p.box((box[0], m - 0.018, box[1]), (box[2], m + 0.018, box[3]), WOOD, tint, skip="b")
        for y, s in ((lo, -1), (hi, 1)):
            if s in seen:
                casing(p, h, y, s, trim_of(facing(h, s)))
        if h.kind == "shut":  # it stands near the face it is seen from, a finger back
            face, s = (hi, -1) if h.into > 0 else (lo, 1)
            with at(p, ((a if s > 0 else b) + s * 0.018, face + s * 0.042, 0), 0 if s > 0 else 180):
                p.box((-0.018, -0.042, 0), (b - a - 0.018, 0.0, 0.0125), "oak", dim(OAK, 0.86), skip="blrk")  # a sill, or one sees out under it
                if h is HOLES["furnace"]:
                    louvred(p, b - a - 0.036, z1 - 0.022, h.hinge * s < 0)
                else:
                    leaf(p, b - a - 0.036, z1 - 0.022, sides=(-1,), knob=h.hinge * s < 0)
        elif h.kind == "door":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.044, z1 - 0.03)
                hinges(p, h.hinge * h.into)
        elif h.kind == "front":
            with at(p, *hinge(h)):
                leaf(p, b - a - 0.03, 2.03, outer=h.hinge * h.into, style="oval" if h is HOLES["front"] else "fan")
                hinges(p, h.hinge * h.into)
        if open_(h):  # the saddle between two floors, hollowed where one steps
            y0, y1 = (lo, hi) if h.kind != "front" else (0.09, hi) if out < 0 else (lo, hi - 0.0)
            p.box((a, y0, 0), (b, y1, 0.007), "oak", dim(OAK, 0.84), skip="blr" if h is not HOLES["garage"] else "b")


def casing(p: Mesh, h: Hole, y: float, s: int, tint: Tint) -> None:
    """One thin board up, over and down again, its corners mitred; under a window a stool with a round nose and an apron. s: which way the room lies. The front door's goes round the pane beside it as well."""
    a, b, z0, z1, n = h.a, h.b if h is not HOLES["front"] else HOLES["w_side"].b, h.z0, h.z1, len(CASE)
    foot = z0 if h.kind == "window" else DROP if h is HOLES["garage"] and s < 0 else 0.0
    ring = lambda x, z, i, j: [(x + i * u, y + s * d, z + j * u) for u, d in CASE]
    v = np.array([*ring(a, foot, -1, 0), *ring(a, z1, -1, 1), *ring(b, z1, 1, 1), *ring(b, foot, 1, 0)])
    f = [(k * n + i, k * n + i + 1, k * n + n + i + 1, k * n + n + i) for k in range(3) for i in range(n - 1)]
    p.add(v, f if s > 0 else [q[::-1] for q in f], WOOD, tint)
    if h.kind == "window":
        y0, y1 = sorted((y - s * 0.02, y + s * 0.045))
        p.bevel_box((a - CASING - 0.02, y0, z0 - 0.02), (b + CASING + 0.02, y1, z0 + 0.003), 0.008, WOOD, tint)
        q = np.array([(x, y + s * d, z0 - 0.02 - u) for x in (a - CASING, b + CASING) for u, d in ((0, 0.012), (0.046, 0.0105), (0.054, 0.006), (0.057, 0))])
        g = [(i, i + 1, 5 + i, 4 + i) for i in range(3)]
        p.add(q, g if s < 0 else [w[::-1] for w in g], WOOD, tint)
        for k, turn in ((0, -1), (4, 1)):
            p.poly([*q[k : k + 4], (q[k][0], y, z0 - 0.02)][:: turn * (1 if s < 0 else -1)], WOOD, tint)


UNITS = {"w_living": (("dh", 1), ("fix", 2), ("dh", 1)), "w_picture": (("dh", 1), ("dh", 1)), "w_ice": (("dh", 1),), "w_side": (("fix", 1),)}
"""How the windows of `party()` are divided; what is not named slides."""


def sashes(p: Mesh, h: Hole, out: int) -> None:
    """A window's sashes as one sees them from within: `party` only has their outsides. A catch, two pulls."""
    outer = h.lo - LIP if out < 0 else h.hi + LIP
    y = lambda d: outer - out * d
    face = lambda x0, c0, x1, c1, d: p.poly([(x0, y(d), c0), (x1, y(d), c0), (x1, y(d), c1), (x0, y(d), c1)][:: 1 if out > 0 else -1], WOOD, HONEY)

    def sash(x0: float, c0: float, x1: float, c1: float, d: float, t: float) -> None:
        for q in ((x0, c0, x0 + t, c1), (x1 - t, c0, x1, c1), (x0 + t, c0, x1 - t, c0 + t), (x0 + t, c1 - t, x1 - t, c1)):
            face(*q, d)
        i, b0, e, b1, g = x0 + t, c0 + t, x1 - t, c1 - t, 0.009  # putty: a slope from the sash down to the pane
        v = [(x, y(q), z) for q, w in ((d, 0.0), (d - 0.009, g)) for x, z in ((i + w, b0 + w), (e - w, b0 + w), (e - w, b1 - w), (i + w, b1 - w))]
        p.add(np.array(v), [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k)[:: 1 if out > 0 else -1] for k in range(4)], WOOD, dim(HONEY, 0.92))

    name = next(n for n, q in HOLES.items() if q is h)
    if name in UNITS:
        units, x, mid = UNITS[name], h.a, (h.z0 + h.z1) / 2
        for i, (kind, share) in enumerate(units):
            wide = (h.b - h.a) * share / sum(k for _, k in units)
            u0, u1 = x + (0.02 if i else 0), x + wide - (0.02 if i < len(units) - 1 else 0)
            x += wide
            if i < len(units) - 1:
                face(u1, h.z0, u1 + 0.04, h.z1, 0.0675)
            if kind == "fix":
                sash(u0, h.z0, u1, h.z1, 0.052, 0.028)
                if name == "w_side":  # four lights one over another
                    for k in range(1, 4):
                        z = h.z0 + 0.028 + (h.z1 - h.z0 - 0.056) * k / 4
                        face(u0 + 0.028, z - 0.01, u1 - 0.028, z + 0.01, 0.05)
                continue
            sash(u0, mid - 0.018, u1, h.z1, 0.0445, 0.04)
            sash(u0, h.z0, u1, mid + 0.018, 0.0675, 0.045)
            c = (u0 + u1) / 2
            q = sorted((y(0.0675), y(0.09)))
            p.bevel_box((c - 0.024, q[0], mid + 0.012), (c + 0.024, q[1], mid + 0.026), 0.004, "metal", BRASS_C)
            for k in (-1, 1):
                q = sorted((y(0.0675), y(0.082)))
                p.bevel_box((c + k * wide * 0.27 - 0.022, q[0], h.z0 + 0.012), (c + k * wide * 0.27 + 0.022, q[1], h.z0 + 0.024), 0.004, "metal", BRASS_C)
        return
    m = (h.a + h.b) / 2
    sash(h.a, h.z0, m + 0.02, h.z1, 0.0445, 0.04)
    sash(m - 0.02, h.z0, h.b, h.z1, 0.0675, 0.04)
    q = sorted((y(0.0675), y(0.079)))
    c = (h.z0 + h.z1) / 2
    p.bevel_box((m - 0.008, q[0], c - 0.05), (m + 0.012, q[1], c + 0.05), 0.004, "metal", dim(STEEL, 0.8))


def lay4(p: Mesh, a: float, lo: float, z0: float, b: float, hi: float, z1: float, tint: Tint, sill: bool = True, mat: str = WOOD) -> None:
    """The four inner faces of a hole."""
    for v in ([(a, lo, z0), (a, hi, z0), (a, hi, z1), (a, lo, z1)], [(b, lo, z1), (b, hi, z1), (b, hi, z0), (b, lo, z0)], [(a, hi, z1), (b, hi, z1), (b, lo, z1), (a, lo, z1)], [(a, lo, z0), (b, lo, z0), (b, hi, z0), (a, hi, z0)])[: 4 if sill else 3]:
        p.poly(v, mat, tint)


def overhead(p: Mesh, h: Hole) -> None:
    """The garage door from within: four sections of plywood in their frames, hinges between them, a track on either side that turns back under the ceiling, a spring over it, a bolt pushed home."""
    a, b, z0, z1, y = h.a, h.b, h.z0, h.z1, 0.135
    raw, iron = srgb("#8d7a5c", "trim"), srgb("#77756e", "metal")
    lay4(p, a, y - 0.03, z0, b, Y0, z1, dim(PLY, 0.75), sill=False)
    tall, c = 2.1 / 4, (b - a) / 5
    for j in range(4):
        lo, hi = h.z0 - 0.0 + j * tall, h.z0 + (j + 1) * tall
        lo, hi = max(lo, DROP - 0.03), min(hi, z1)
        cells = [(a + i * c + 0.05, h.z0 + j * tall + 0.085, a + (i + 1) * c - 0.05, h.z0 + (j + 1) * tall - 0.085) for i in range(5)]
        lay_in = lambda q: [(b + a - q[2], q[1], b + a - q[0], q[3])]
        holes = [r for q in cells for r in lay_in(q)]
        with at(p, (a + b, y, 0), 180):  # x runs the other way as one looks at it from within
            lay(p, lo + 0.002, [(a, hi - 0.002), (b, hi - 0.002)], holes, [(-1e9, -1e9, 1e9, 1e9, "trim", dim(raw, 1 + 0.04 * math.sin(j * 4)))])
            for q in holes:
                p.poly([(q[0], 0.022, q[1]), (q[2], 0.022, q[1]), (q[2], 0.022, q[3]), (q[0], 0.022, q[3])], "oak", (0.42, 0.43, 0.42, 0.1))
                lay4(p, q[0], 0, q[1], q[2], 0.022, q[3], raw)
        if j:
            for x in (a + 0.05, a + c, a + 2 * c, b - 2 * c, b - c, b - 0.05):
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
    k = np.linspace(0, 1, 2 * 24 + 1)
    for s, x0 in ((1, a + 0.12), (-1, b - 0.12)):
        p.tube(np.c_[x0 + s * 0.95 * k, np.full(len(k), Y0 + 0.09), np.full(len(k), z)], np.where(np.arange(len(k)) % 2, 0.031, 0.026), "metal", 8, dim(iron, 0.7))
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


def leaf(p: Mesh, w: float, h: float, tint: Tint = HONEY, mat: str = WOOD, t: float = 0.0175, sides: Sequence[int] = (-1, 1), knob: bool = True, outer: int = 0, style: str = "") -> None:
    """A flush door of birch from its hinge along x, a round knob on a rose, hand-worn round it. outer: the side to the outside of the two that have one, painted there; style: what its glass is like, `oval` or `fan`, as `House.door` draws them."""
    if style:  # the glass, as an outline from its rightmost point round; a joint at the lock's height keeps the faces simple
        n = 32
        cz, rx, rz, turn = (1.18, 0.21, 0.52, 2 * math.pi) if style == "oval" else (1.62, 0.30, 0.24, math.pi)
        ang = np.arange(n) / n * turn if style == "oval" else np.linspace(0, math.pi, n)
        rim = np.c_[w / 2 + rx * np.cos(ang), cz + rz * np.sin(ang)]
    for s in sides:
        m, col = (GREEN_DOOR if style == "oval" else WHITE_DOOR) if s == outer else (mat, tint)
        with at(p, (0, -t, 0)) if s < 0 else at(p, (w, t, 0), 180):
            if not style:
                quad(p, 0, 0.012, w, h, m, col)
            else:
                box = (w / 2 - rx - 0.05, (cz - rz if style == "oval" else cz) - 0.05, w / 2 + rx + 0.05, cz + rz + 0.05)
                lay(p, 0.012, [(0, h), (w, h)], [box], [(-1e9, -1e9, 1e9, 1e9, m, col)])
                edge = []  # each point of the glass's outline pushed out to the box round it
                mid = np.array([w / 2, (box[1] + box[3]) / 2])
                for q in rim:
                    d = q - mid
                    k = min((box[2] - mid[0]) / max(abs(d[0]), 1e-9), (box[3] - mid[1]) / max(abs(d[1]), 1e-9))
                    edge.append(mid + d * k)
                corners = [np.array(c) for c in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))]
                for c in corners:  # one of them falls on each corner
                    edge[int(np.argmin([np.hypot(*(e - c)) for e in edge]))] = c
                k = len(rim)
                p.add(np.array([(x, 0, z) for x, z in [*edge, *rim]]), [(i, (i + 1) % k, k + (i + 1) % k, k + i)[::-1] for i in range(k)], m, col)
                bead = [(1 + e / rx, 1 + e / rz, -d) for e, d in ((0.034, 0.0), (0.026, 0.010), (0.010, 0.0125), (0.0, 0.004), (0.0, -t))]
                c0 = np.array([w / 2, cz])
                rings = [np.c_[c0[0] + (rim[:, 0] - c0[0]) * kx, np.full(k, y), c0[1] + (rim[:, 1] - c0[1]) * kz - (0.03 * (kz - 1) / 0.14 if style == "fan" else 0) * (np.sin(ang) < 0.02)] for kx, kz, y in bead]
                p.add(np.vstack(rings), [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(len(rings) - 1) for i in range(k)], m, col, smooth=True)
                for q in np.linspace(0, math.pi, 6)[1:-1] if style == "fan" else ():  # its bars
                    p.tube([(w / 2, 0.012, cz), (w / 2 + rx * math.cos(q), 0.012, cz + rz * math.sin(q))], 0.005, m, 6, col, caps=False)
                x0, x1 = 0.115, w - 0.115
                for q in ((x0, 0.18, w / 2 - 0.055, 0.5), (w / 2 + 0.055, 0.18, x1, 0.5)) if style == "oval" else ((x0, 0.2, w / 2 - 0.055, 0.75), (w / 2 + 0.055, 0.2, x1, 0.75), (x0, 0.93, w / 2 - 0.055, 1.5), (w / 2 + 0.055, 0.93, x1, 1.5)):
                    frame(p, *q, 0.03, 0.009, m, col)
            u = (w - 0.06 if knob else 0.06) if s < 0 else 0.06
            for z in (0.95, *((1.13,) if outer else ())):
                with at(p, (u, 0, z), pitch=90):
                    prof = [(0.031, 0), (0.03, 0.004), (0.0115, 0.012), (0.0115, 0.028), (0.022, 0.036), (0.0262, 0.047), (0.022, 0.0585), (0.0005, 0.063)] if z < 1 else [(0.024, 0), (0.0225, 0.011), (0.0005, 0.0125)]
                    p.lathe(prof, "chrome", 18, tint=BRASS_C)
    if style:
        p.clear(points=[(x, 0, z) for x, z in rim])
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
        lay(p, 0.012, [(0, h), (w, h)], holes, [(-1e9, -1e9, 1e9, 1e9, WOOD, TRIM)])
        for a, z0, b, z1 in holes:
            quad(p, a, z0, b, z1, "paint", (0.03, 0.028, 0.025, 0), 0.03)
            lay4(p, a, 0, z0, b, 0.03, z1, dim(TRIM, 0.9))
            n = round((z1 - z0) / 0.034)
            for i in range(n):
                z = z0 + (z1 - z0) * (i + 0.15) / n
                p.poly([(a, 0.002, z), (b, 0.002, z), (b, 0.026, z + 0.034), (a, 0.026, z + 0.034)], "trim", dim(TRIM, 1 - 0.03 * (i % 3)))
        with at(p, (w - 0.036 if knob else 0.036, 0, 0.95), pitch=90):
            p.lathe([(0.024, 0), (0.0095, 0.008), (0.0095, 0.02), (0.019, 0.028), (0.021, 0.036), (0.0005, 0.045)], "chrome", 16, tint=BRASS_C)
