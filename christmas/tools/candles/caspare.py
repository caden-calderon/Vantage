"""The room without a candle. For forty years this bed was for whichever pupil could not go home that night, and it is made up tonight as on every other: an iron bed out of the school's sick room, a quilt, the corner turned back, a warm bottle,
pyjamas, a toothbrush in its paper. Five coats from five decades that nobody came back for. On the desk a ship that several children have worked on, each a little differently: the thing half done.
Exactly thirteen are the houses on the quilt; one of them has dark windows."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from cabooks import CLOTH, book
from caplan import FLOOR, UP, Y0
from casmall import CREAM_, PAGE, cloth_panel, his
from cawalls import BRASS, BRASS_C, TRIM
from drape import shapes
from forms import bend, loops, oblong
from gbedroom import clear, creases, cushion, ground, lying
from gcloth import body, bulk, layer, mattress, outward, spot
from girl import in_sight
from gready import pajamas
from kit import PLAIN, Asset, Mesh, Tint, srgb
from living import bracket, woven
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from prints import framed, hang
from small import aimed, cable, loft, pencil, plugged
from things import at, dim, glow, lean, level, quad, rounded
from walls import on, outlet
from wear import front_of, parka

ROOM = "spare"
WEST, EAST, NORTH = 1.25, 4.10, 4.00
BED = (3.55, 3.955)
"""The middle of its head, against the back wall."""
W, LONG, TOP = 0.92, 1.92, 0.50
OLDOAK: Tint = (0.52, 0.50, 0.52, 0.08)
IRON = srgb("#39433f", "enamel")
LINEN: Tint = (0.96, 0.94, 0.88, 0.0)
Flat = tuple[float, float]


def spare(a: Asset) -> None:
    p = a.near
    first = len(p.faces)
    window(a)
    inside = len(p.faces)
    bed(a)
    by_the_bed(a)
    coats(a)
    heights(p)
    desk(a)
    over_the_bed(p)
    rug(p)
    woven(p, first)
    # From the room, and through its door from the landing: what no eye and no lamp reaches is left out
    in_sight(p, inside, eyes(1.42, 0.35, 3.05, 3.90), eyes(2.10, 0.35, 3.95, 1.80), eyes(-0.55, 1.60, 1.15, 4.60), lamps=[q for q in a.lamps if q["room"] == ROOM])


# --- What is needed more than once
def eyes(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float, float, float]:
    """Where heads may be on this storey, in the asset's own axes, for girl.in_sight."""
    return x0, y0, FLOOR + UP + 1.36, x1, y1, FLOOR + UP + 1.72


def onto(p: Mesh, first: int) -> Callable[[float, float], float]:
    """How high the faces built since `first` lie at a place, in the frame that is current now."""
    v, f = shapes(p, range(first, len(p.faces)))
    tree = BVHTree.FromPolygons([Vector(q) for q in v], f)

    def high(x: float, y: float) -> float:
        hit = tree.ray_cast(Vector((x, y, 9.0)), Vector((0, 0, -1)))[0]
        return float(hit[2]) if hit else 0.0
    return high


def drop(p: Mesh, first: int, hidden: Callable[[np.ndarray], bool]) -> None:
    """Takes away faces built since `first` whose middle nobody can see, plan axes."""
    v, f = shapes(p, range(first, len(p.faces)))
    keep = [i for i, q in enumerate(f) if not hidden(v[list(q)].mean(0))]
    for name in ("faces", "uvs", "mats", "tints", "smooth"):
        old = getattr(p, name)
        setattr(p, name, old[:first] + [old[first + i] for i in keep])


def cut(poly: Sequence[Flat], x0: float, y0: float, x1: float, y1: float) -> list[Flat]:
    """What of a flat shape lies in a rectangle."""
    out = list(poly)
    for ax, lim, s in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        was, out = out, []
        for i, b in enumerate(was):
            a = was[i - 1]
            da, db = s * (a[ax] - lim), s * (b[ax] - lim)
            if da * db < -1e-14:
                t = da / (da - db)
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            if db >= -1e-9:
                out.append(b)
        if len(out) < 3:
            return []
    clean = [q for i, q in enumerate(out) if math.dist(q, out[i - 1]) > 1e-6]
    return clean if len(clean) > 2 else []


# --- The window: the only one to the street without a light
def window(a: Asset) -> None:
    p, x, z = a.near, 2.75, 0.77
    with on(p, "S", x, Y0), at(p, (0, -0.075, 0)):
        wide, top, low = 0.545, 2.275, 0.60
        for s in (-1, 1):
            c0, c1 = sorted((s * wide, s * 0.335))
            cloth_panel(p, c0, c1, low, top - 0.035, "plaid", (1.0, 0.86, 0.66, 0.0), seed=41 + s, full=1.9, mm=2.4, cell=0.055, fold=0.075, deep=0.021)
            for k in range(4):
                u = c0 + (c1 - c0) * (k + 0.5) / 4
                q = np.linspace(0, 2 * math.pi, 8)
                p.tube(np.c_[np.full(8, u) + 0.003 * np.sin(q), 0.0165 * np.sin(q), top + 0.0165 * np.cos(q) - 0.004], 0.0019, "chrome", 3, BRASS_C, caps=False)
        p.tube([(-wide - 0.03, 0, top), (wide + 0.03, 0, top)], 0.0095, "chrome", 12, BRASS_C, caps=False)
        for s in (-1, 1):
            with aimed(p, (s * (wide + 0.03), 0, top), (s, 0, 0)):
                p.lathe(lean(rounded([(0.0095, 0), (0.013, 0.003), (0.009, 0.007), (0.0165, 0.017), (0.0165, 0.025), (0.009, 0.034), (0.0004, 0.036)], 2), 0.0018), "chrome", 10, tint=BRASS_C)
            p.tube([(s * (wide + 0.012), 0.073, top - 0.014), (s * (wide + 0.012), 0.03, top - 0.018), (s * (wide + 0.012), 0, top - 0.010)], 0.005, "chrome", 6, BRASS_C, caps=False)
    # Forty days of dust on the sill; where the candle stood it is clean, and so is a line where its flex lay
    c, r = (x + 0.010, 0.142), 0.0385
    x0, x1, y0, y1, e = x - 0.424, x + 0.424, 0.098, 0.232, z + 0.0012
    dust = np.array(dim((0.40, 0.385, 0.355, 0.0), 1.0))
    q = np.linspace(0, 2 * math.pi, 41)[:-1]
    o = np.c_[np.cos(q), np.sin(q)]
    far = np.min(np.stack([np.where(o[:, 0] > 0, (x1 - c[0]), (c[0] - x0)) / np.maximum(np.abs(o[:, 0]), 1e-9), np.where(o[:, 1] > 0, (y1 - c[1]), (c[1] - y0)) / np.maximum(np.abs(o[:, 1]), 1e-9)]), 0)
    box = np.array([(x1, y1), (x0, y1), (x0, y0), (x1, y0)])  # its corners as well, or the dust would end on a slant there
    for b in box:
        k = int(np.argmin(np.abs((q - math.atan2(b[1] - c[1], b[0] - c[0]) + math.pi) % (2 * math.pi) - math.pi)))
        far[k], o[k] = math.dist(b, c), (b - c) / math.dist(b, c)
    v, t = [], []
    for s, k in ((r, 1.12), (r + 0.004, 1.0), (0.066, 0.98)):
        v.append(np.c_[c[0] + o[:, 0] * s, c[1] + o[:, 1] * np.minimum(s, far), np.full(40, e)])
        t.append(np.tile(dust * k, (40, 1)))
    v.append(np.c_[c[0] + o[:, 0] * far, c[1] + o[:, 1] * far, np.full(40, e)])
    t.append(np.tile(dust * 1.08, (40, 1)))
    p.add(np.vstack(v), [(j * 40 + i, (j + 1) * 40 + i, (j + 1) * 40 + (i + 1) % 40, j * 40 + (i + 1) % 40) for j in range(3) for i in range(40)], "trim", np.clip(np.vstack(t), 0, 1))
    lay_ = bend([(c[0] + 0.036, c[1] + 0.006), (c[0] + 0.10, c[1] + 0.030), (c[0] + 0.20, c[1] + 0.026), (c[0] + 0.29, c[1] + 0.055), (c[0] + 0.33, c[1] + 0.089)], 4)
    w = np.gradient(lay_, axis=0)
    w = np.c_[-w[:, 1], w[:, 0]] / np.linalg.norm(w, axis=1, keepdims=True) * 0.0034
    n = len(lay_)
    p.add(np.vstack([np.c_[lay_ - w, np.full(n, e + 0.0005)], np.c_[lay_ + w, np.full(n, e + 0.0005)]]), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "trim", TRIM)
    # The lead it was plugged into: still at the socket, its other end on the sill, with nothing on it
    sx, hue = x + 0.62, "#5a4632"
    outlet(p, "S", sx, Y0, 0.36)
    with on(p, "S", sx, Y0, 0.36):
        plugged(p, hue=hue)
    brown = srgb(hue, "plastic")
    with aimed(p, (x + 0.352, 0.206, z + 0.0112), (-0.86, -0.50, 0.0)):
        p.lathe(lean(rounded([(0.0030, -0.024), (0.0048, -0.020), (0.0046, -0.008), (0.0098, 0.000), (0.0104, 0.012), (0.0100, 0.026), (0.0086, 0.0275)], 2)), "plastic", 14, tint=brown)
        p.poly([(0.0086 * math.cos(g), 0.0086 * math.sin(g), 0.0275) for g in np.arange(14) / 14 * 2 * math.pi], "plastic", dim(brown, 1.15))
        for g in (-1, 1):
            p.poly([(g * 0.004 - 0.0011, -0.0032, 0.0278), (g * 0.004 + 0.0011, -0.0032, 0.0278), (g * 0.004 + 0.0011, 0.0032, 0.0278), (g * 0.004 - 0.0011, 0.0032, 0.0278)], "plastic", srgb("#0c0a08", "plastic"))
    with at(p):
        cable(p, [(x + 0.372, 0.2175, z + 0.0095), (x + 0.41, 0.236, z + 0.006), (x + 0.455, 0.262, z - 0.006), (x + 0.505, 0.262, z - 0.09), (x + 0.54, 0.222, 0.56), (x + 0.585, 0.206, 0.40), (sx - 0.012, 0.2035, 0.312), (sx, 0.2025, 0.322)], 0.0023, brown, 5, 3)


# --- The bed
SCRAPS = ("#8a2f2a", "#39506e", "#5d6e4c", "#a06a34", "#6a4256", "#7d8f9c", "#96483a", "#2f4a4a", "#b08a4c", "#4a4f72", "#7c3a34", "#66743f", "#8c6248")
"""Thirteen, each out of something a child has grown out of."""
MUSLIN, PALE, NAVY = srgb("#d6cab0", "cloth_plain"), srgb("#93a7b6", "cloth_plain"), srgb("#2a3750", "cloth_plain")
BLOCK, FOOT = 0.195, 0.055


def bed(a: Asset) -> None:
    """Out of the school's sick room, where it stood for thirty years: grey green enamel on iron. Made up this evening; the corner turned back toward the door."""
    p = a.near
    first = len(p.faces)
    with at(p, (*BED, 0), scale=(-1, 1, 1)):  # as in a mirror: +x is the side one gets in at
        frame(p)
        covers(p)
    with at(p, (*BED, 0)):
        high = onto(p, first)
        for_the_night(p, high)
    drop(p, first, lambda c: (c[0] > BED[0] + W / 2 + 0.012 and c[2] < TOP - 0.10) or c[1] > NORTH - 0.004)
    a.solid_box(BED[0] - W / 2 - 0.02, BED[1] - LONG - 0.06, EAST, NORTH, 0.62)


def frame(p: Mesh) -> None:
    x = W / 2 + 0.024
    for y, tall in ((-0.02, 1.06), (-LONG - 0.055, 0.76)):
        r, q = 0.15, np.linspace(0, math.pi / 2, 5)
        hoop = [(-x, y, 0.035), *((-x + r - r * math.cos(t), y, tall - r + r * math.sin(t)) for t in q), *((x - r + r * math.sin(t), y, tall - r + r * math.cos(t)) for t in q), (x, y, 0.035)]
        p.tube(hoop, 0.0145, "enamel", 9, IRON, caps=False)
        low = 0.40
        p.tube([(-x, y, low), (x, y, low)], 0.0105, "enamel", 8, IRON, caps=False)
        p.tube([(-x, y, tall - 0.20), (x, y, tall - 0.20)], 0.0085, "enamel", 8, IRON, caps=False)
        for k in range(1, 7):
            u = -x + 2 * x * k / 7
            p.tube([(u, y, low), (u, y, tall - 0.20)], 0.0052, "enamel", 6, IRON, caps=False)
        for s in (-1, 1):
            for z in (low, tall - 0.20):  # cast collars where the bars meet
                p.lathe([(0.0145, -0.020), (0.0205, 0.0), (0.0145, 0.020)], "enamel", 9, (s * x, y, z), dim(IRON, 0.92))
            p.lathe([(0.019, 0.0), (0.022, 0.014), (0.0145, 0.040)], "rubber", 9, (s * x, y, 0))
    for s in (-1, 1):
        p.box((s * x - 0.004, -LONG - 0.055, 0.27), (s * x + 0.004, -0.02, 0.315), "enamel", dim(IRON, 0.85))


def fold(s: np.ndarray | float) -> np.ndarray:
    """Where the covers are turned back, across the bed."""
    return -0.505 - 0.30 * np.clip((np.asarray(s, float) + W / 2) / W, 0, 1.4)


def covers(p: Mesh) -> None:
    """Mattress, sheet, pillow, the quilt; what is turned back shows the blanket and over it the sheet. As gready.made, with a quilt whose patches are cut to a pattern."""
    x, seed = W / 2, 4
    soft, hard = mattress(W, LONG, 0.28, TOP), Mesh()
    v = soft.verts[0]
    v[:, 2] -= (v[:, 2] > 0.43) * 0.012 * np.exp(-((v[:, 0] / 0.26) ** 4) - (((v[:, 1] + 0.24) / 0.18) ** 4))
    for s in (-1, 1):
        hard.box((s * (x + 0.02) - 0.014, -LONG - 0.05, 0.2), (s * (x + 0.02) + 0.014, -0.03, 0.33), "oak")
    hard.box((-x - 0.03, -LONG - 0.09, 0.2), (x + 0.03, -LONG - 0.035, 0.6), "oak")
    under, rest = lying(lambda u, w: np.c_[-x - 0.12 + (2 * x + 0.24) * u, -1.12 + 1.07 * w, TOP + 0.022 + 0.01 * np.sin(u * 9 + w * 6 + seed)], 16, 16, bulk(soft, hard), slack=1.02, seconds=1.3, stiff=0.25, rub=0.75, thick=0.004, seed=seed)
    under = under + (0, 0, 1) * creases(under, 0.0026, seed)[..., None]
    layer(p, under, rest, "cloth_plain", LINEN, 0.0, lambda i, j: under[j + 1, i, 1] > fold(under[j, i, 0]) - 0.07, rims="rt", mm=1.8)
    cushion(p, ground(under), 0.0, -0.262, 1.2, 0.66, 0.42, 0.088, LINEN, None, seed, fine=(11, 8))
    x0, x1, y0, nu, nv = -x - 0.24, x + 0.24, -LONG - 0.03, 20, 24
    place = lambda u, w: (x0 + (x1 - x0) * u, y0 + (fold(x0 + (x1 - x0) * u) - y0) * w)

    def start(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        s, y = place(u, w)
        return np.c_[s, y, TOP + 0.04 + 0.012 * np.sin(s * 9 + y * 6 + seed) * np.sin(y * 8 - s * 5)]
    lies, _ = lying(start, nu, nv, bulk(soft, hard, body(under)), flat=lambda u, w: np.c_[place(u, w)], slack=1.025, seconds=1.5, stiff=0.3, rub=0.72, thick=0.012, seed=seed)
    quilt(p, lies, (x0, x1, y0))
    # What is turned back: blanket, over it the sheet, limp over the edge of the bed
    s = np.r_[x0, x0 + 0.045, np.linspace(x0 + 0.045, x1 - 0.045, 19)[1:-1], x1 - 0.045, x1]
    far = np.minimum(-0.36 - fold(s), 0.235)
    w = np.array([far, far - 0.03, *((far - 0.03) * k for k in np.linspace(1, 0, 5)[1:])])
    rest = np.stack([np.broadcast_to(s, w.shape), fold(s) + w], -1)
    along = np.array([1, -0.30 / W]) / math.hypot(1, 0.30 / W)
    root = np.array([0, fold(0.0)])
    d = rest - root
    back = root + 2 * (d @ along)[..., None] * along - d
    out = outward(lies)
    i, j = (back[..., 0] - x0) / (x1 - x0) * nu, (back[..., 1] - y0) / (fold(back[..., 0]) - y0) * nv
    past = np.maximum(0, -i) + np.maximum(0, i - nu)
    flap = spot(lies, i, j) + spot(out, i, j) * (0.0125 + 0.004 * np.clip(w / 0.05, 0, 1) * (1 + np.sin(s * 11 + w * 17 + seed)))[..., None]
    flap[..., 2] -= past * (x1 - x0) / nu
    n = w.shape[1]
    high = ground(lies)
    flap = clear(flap, lambda a_, b_: high(a_, b_) + 0.004 if abs(a_) < x - 0.03 else -9.0, 0.010)
    layer(p, flap, rest, "wool", srgb("#7b8a92", "wool"), 0.0, lambda i, j: j < 2 or i < 2 or i > n - 4, 0.007, "blr", mm=2.0)
    core, flat = flap[1:, 1:-1], rest[1:, 1:-1]
    core = core + outward(core) * creases(core, 0.0026, seed + 4)[..., None]
    ahead = lies[-1] - lies[-3]
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    c = (s[1:-1] - x0) / (x1 - x0) * nu
    e, o, h = (spot(np.stack([k, k]), c, c * 0) for k in (lies[-1], out[-1], ahead))
    turn = np.array([e + o * a_ + h * b_ for a_, b_ in ((0.0135, 0.009), (0.003, 0.0135), (-0.009, 0.005))])
    core = np.concatenate([core + outward(core) * 0.0062, turn])
    flat = np.concatenate([flat, [flat[-1] + (0, 0.012 * k) for k in (1, 2, 3)]])
    layer(p, core, flat, "cloth_plain", LINEN, 0.0, edge=0.004, rims="blr", mm=1.8)


def house(wall: Tint, roof: Tint, light: Tint) -> list[tuple[Tint, list[Flat]]]:
    """The block every schoolmistress of the last century could sew: a gable, a door, two windows, two chimneys; pieces that fill a square of 1 by 1."""
    b = MUSLIN
    r = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [
        (b, r(0, 0, 1, 0.09)), (b, r(0, 0.09, 0.07, 0.50)), (b, r(0.93, 0.09, 1, 0.50)), (b, r(0.39, 0.09, 0.43, 0.50)),
        (wall, r(0.07, 0.09, 0.17, 0.50)), (light, r(0.17, 0.09, 0.29, 0.38)), (wall, r(0.17, 0.38, 0.29, 0.50)), (wall, r(0.29, 0.09, 0.39, 0.50)),
        (wall, r(0.43, 0.09, 0.93, 0.20)), (wall, r(0.43, 0.20, 0.50, 0.38)), (light, r(0.50, 0.20, 0.63, 0.38)), (wall, r(0.63, 0.20, 0.73, 0.38)), (light, r(0.73, 0.20, 0.86, 0.38)), (wall, r(0.86, 0.20, 0.93, 0.38)), (wall, r(0.43, 0.38, 0.93, 0.50)),
        (b, [(0, 0.50), (0.07, 0.50), (0.23, 0.80), (0, 0.80)]), (wall, [(0.07, 0.50), (0.39, 0.50), (0.23, 0.80)]), (roof, [(0.39, 0.50), (0.93, 0.50), (0.80, 0.80), (0.23, 0.80)]), (b, [(0.93, 0.50), (1, 0.50), (1, 0.80), (0.80, 0.80)]),
        (b, r(0, 0.80, 0.33, 0.92)), (roof, r(0.33, 0.80, 0.42, 0.92)), (b, r(0.42, 0.80, 0.63, 0.92)), (roof, r(0.63, 0.80, 0.72, 0.92)), (b, r(0.72, 0.80, 1, 0.92)), (b, r(0, 0.92, 1, 1)),
    ]


def quilt(p: Mesh, lies: np.ndarray, span: tuple[float, float, float]) -> None:
    """Five blocks by five, a house in every other one: that makes thirteen, each of another cloth. Twelve have light in their windows. Sewn through along the seams, the wadding standing up between them; a navy border all round."""
    (x0, x1, y0), out = span, outward(lies)
    nv, nu = lies.shape[0] - 1, lies.shape[1] - 1
    side, b0 = 2.5 * BLOCK, y0 + FOOT
    cols = [x0, x0 + 0.05, x0 + 0.115, -side, *(k * BLOCK - side + f * BLOCK for k in range(5) for f in ((0.28, 0.5, 0.74, 1) if k in (0, 4) else (1 / 3, 2 / 3, 1))), x1 - 0.115, x1 - 0.05, x1]
    rows = [y0, b0, *(b0 + k * BLOCK + f * BLOCK for k in range(5) for f in (1 / 3, 2 / 3, 1)), b0 + 5 * BLOCK + 0.10, b0 + 5 * BLOCK + 0.22, b0 + 5 * BLOCK + 0.33, b0 + 5 * BLOCK + 0.43]
    seam = lambda s, y: any(abs(s + side - k * BLOCK) < 1e-6 for k in range(6)) and b0 - 1e-6 < y < b0 + 5 * BLOCK + 1e-6 or any(abs(y - b0 - k * BLOCK) < 1e-6 for k in range(6)) and abs(s) < side + 1e-6
    where = np.zeros((len(rows), len(cols), 3))
    for j, y in enumerate(rows):
        for i, s in enumerate(cols):
            a_, b_ = np.array([(s - x0) / (x1 - x0) * nu]), np.array([min(1.0, (y - y0) / (float(fold(s)) - y0)) * nv])
            where[j, i] = (spot(lies, a_, b_) + spot(out, a_, b_) * (0.003 if seam(s, y) else 0.0085))[0]
    index: dict[tuple[int, int], int] = {}
    v, uv, f, dyes = [], [], [], []

    def corner(s: float, y: float, i: int, j: int) -> int:
        key = (round(s * 1e5), round(y * 1e5))
        if key not in index:
            a_, b_ = (s - cols[i]) / (cols[i + 1] - cols[i]), (y - rows[j]) / (rows[j + 1] - rows[j])
            index[key] = len(v)
            v.append((where[j, i] * (1 - a_) + where[j, i + 1] * a_) * (1 - b_) + (where[j + 1, i] * (1 - a_) + where[j + 1, i + 1] * a_) * b_)
            uv.append((s, y))
        return index[key]
    rng = np.random.default_rng(13)
    count = 0
    blocks: dict[tuple[int, int], list[tuple[Tint, list[Flat]]]] = {}
    for r in range(5):
        for c in range(5):
            if (r + c) % 2 == 0:
                wall = srgb(SCRAPS[count], "cloth_plain")
                blocks[r, c] = house(wall, dim(srgb(SCRAPS[(count * 5 + 3) % 13], "cloth_plain"), 0.72), dim(wall, 0.42) if count == 8 else srgb("#dcae58", "cloth_plain"))
                count += 1
            else:
                blocks[r, c] = [(dim(PALE, float(rng.uniform(0.93, 1.05))), [(0, 0), (1, 0), (1, 1), (0, 1)])]
    assert count == 13
    for j in range(len(rows) - 1):
        for i in range(len(cols) - 1):
            if all(rows[j] >= float(fold(s)) - 0.004 for s in cols[i : i + 2]):
                continue
            mid = ((cols[i] + cols[i + 1]) / 2 + side) / BLOCK, ((rows[j] + rows[j + 1]) / 2 - b0) / BLOCK
            c, r = math.floor(mid[0]), math.floor(mid[1])
            edges = (cols[i], rows[j], cols[i + 1], rows[j + 1])
            for dye, shape in blocks.get((r, c), [(NAVY, [(-99.0, -99.0), (99.0, -99.0), (99.0, 99.0), (-99.0, 99.0)])]):
                bit = cut([(q[0] * BLOCK - side + c * BLOCK, q[1] * BLOCK + b0 + r * BLOCK) for q in shape], *edges)
                if bit:
                    g = list(dict.fromkeys(corner(s, y, i, j) for s, y in bit))
                    if len(g) > 2:
                        f.append(g)
                        dyes.append(dye)
    first = len(p.faces)
    p.add(np.array(v), f, "cloth_plain", PLAIN, np.array(uv), True)
    for k, dye in enumerate(dyes):
        p.tints[first + k] = np.tile(np.asarray(dye, float), (len(p.tints[first + k]), 1))
    for line in (where[0], where[::-1, 0], where[:, -1]):  # its edge, bound
        way = line[-1] - line[0]
        low = line + np.array([0, 0, -0.012])
        n = len(line)
        g = [(k, n + k, n + k + 1, k + 1) for k in range(n - 1)]
        p.add(np.vstack([line, low]), g, "cloth_plain", dim(NAVY, 0.8), smooth=True)
        del way


def bottle(p: Mesh) -> None:
    """Of rubber, in a cover knitted out of what was left of other things, its neck in ribs: lying on its back, middle at the origin, neck toward +y; full, and warm."""
    n = 18
    t = np.arange(n) / n * 2 * math.pi
    c, s = np.cos(t), np.sin(t)
    ring = lambda y, a, b, z: np.c_[a * np.sign(c) * np.abs(c) ** 0.72, np.full(n, y), z + b * np.sign(s) * np.abs(s) ** 0.8]
    red, cream, blue = srgb("#8f3a30", "wool"), srgb("#cfc0a0", "wool"), srgb("#40566a", "wool")
    prof = [(-0.130, 0.060, 0.006), (-0.128, 0.080, 0.013), (-0.115, 0.093, 0.020), (-0.085, 0.097, 0.025), (-0.045, 0.097, 0.027), (0.0, 0.096, 0.027), (0.045, 0.095, 0.026), (0.078, 0.088, 0.024), (0.098, 0.068, 0.021), (0.110, 0.045, 0.018), (0.120, 0.034, 0.0165), (0.145, 0.031, 0.016), (0.150, 0.033, 0.0170), (0.151, 0.027, 0.013)]
    dye = [red, red, red, red, cream, blue, cream, red, red, red, dim(red, 0.86), dim(red, 0.86), red, dim(red, 0.5)]
    loops(p, [ring(y, a, b, 0.027)[::-1] for y, a, b in prof], "wool", dye, first=True, round_=True)
    rubber = srgb("#7c3026", "plastic")
    loops(p, [ring(y, a, b, 0.027)[::-1] for y, a, b in ((0.148, 0.021, 0.011), (0.166, 0.019, 0.011), (0.170, 0.026, 0.015), (0.178, 0.029, 0.018), (0.181, 0.026, 0.016))], "plastic", rubber, cap=True)
    with aimed(p, (0, 0.180, 0.027), (0, 1, 0)):
        p.lathe([(0.010, 0), (0.0115, 0.003), (0.0115, 0.010), (0.009, 0.012), (0.0035, 0.0125), (0.0035, 0.017), (0.0004, 0.0175)], "plastic", 10, tint=srgb("#1c1a18", "plastic"))


def towel(p: Mesh, w: float, d: float, leaves: int, thick: float, tint: Tint) -> float:
    """Folded, its fat round edge toward -y, the leaves to be counted at the sides. Gives how high it is."""
    rings, dyes = [], []
    n = 12
    for k in range(leaves):
        for z, e, c in ((0.08, 0.0035, 0.55), (0.5, 0.0, 1.0), (0.92, 0.0035, 0.75)):
            o = oblong(-w / 2 + e, -d / 2 + (e if k in (0, leaves - 1) else 0.0) * 0.8, w / 2 - e + 0.002 * math.sin(k * 2.4), d / 2 - e - 0.002 * k, 0.014, 2)
            rings.append(np.c_[o, (k + z) * thick - 0.003 * (np.abs(o[:, 0]) > w * 0.44) * (k + z) / leaves])
            dyes.append(dim(tint, c))
    high = leaves * thick
    loops(p, rings, "wool", dyes)
    v = np.vstack([rings[-1], np.c_[rings[-1][:, :2] * 0.965, np.full(n, high)]])
    p.add(v, [*((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)), range(n, 2 * n)], "wool", tint, smooth=True)
    return high


def for_the_night(p: Mesh, high: Callable[[float, float], float]) -> None:
    """What was laid out this evening. Plan axes from the bed's head: -x is the side by the door."""
    z = max(high(-0.27 + u, -0.615 + w) for u in (-0.09, 0, 0.09) for w in (-0.06, 0, 0.06))
    with at(p, (-0.265, -0.612, z - 0.004), 82, pitch=-1.5):
        bottle(p)
    z = np.median([high(0.02 + u, -0.265 + w) for u in (-0.10, 0, 0.10) for w in (-0.07, 0.07)])
    with at(p, (0.02, -0.262, z - 0.004), 176):
        pajamas(p, 0.27, 0.215, ("wallpaper_small", srgb("#9fb0c0", "wallpaper_small"), 2.6), srgb("#8c2f2a", "cloth_plain"))
    # At the foot a towel, a cake of soap, a toothbrush still in its paper
    x, y = -0.20, -1.60
    z = np.median([high(x + u, y + w) for u in (-0.12, 0, 0.12) for w in (-0.08, 0.08)]) - 0.003
    with at(p, (x, y, z), 97):
        tall = towel(p, 0.33, 0.22, 3, 0.017, (0.95, 0.93, 0.86, 0))
        for k in (0.118, 0.130):
            p.poly([(k, -0.106, tall + 0.0022), (k + 0.007, -0.106, tall + 0.0022), (k + 0.007, 0.104, tall + 0.0022), (k, 0.104, tall + 0.0022)], "cloth_plain", srgb("#8c3a32", "cloth_plain"))
        with at(p, (-0.01, 0.022, tall + 0.0015), 14):
            loft(p, [(0.055, 0, 0.0065), (0.085, 0, 0.0062), (0.105, 0, 0.0062), (0.112, 0, 0.0062)], [0.0050, 0.0056, 0.0058, 0.0030], [0.0045, 0.0045, 0.0042, 0.0030], "plastic", srgb("#a8302a", "plastic"), sides=10, fine=2)
            loops(p, [np.c_[np.full(12, q), a_ * np.cos(np.arange(12) / 12 * 2 * math.pi), 0.0065 + b_ * np.sin(np.arange(12) / 12 * 2 * math.pi)] for q, a_, b_ in ((-0.088, 0.0125, 0.0012), (-0.080, 0.0125, 0.0050), (-0.045, 0.0120, 0.0072), (0.02, 0.0115, 0.0058), (0.066, 0.0120, 0.0056), (0.067, 0.0105, 0.0046))], "trim", PAGE, first=True, cap=True)
            for q in (-0.072, 0.052):
                p.box((q, -0.0126, 0.0122), (q + 0.0025, 0.0126, 0.0128), "trim", srgb("#3a5a7a", "trim"), skip="bfk")
        with at(p, (-0.05, -0.052, tall + 0.001), -9):  # soap in its wrapper
            loops(p, [np.c_[oblong(-0.036 + e, -0.022 + e, 0.036 - e, 0.022 - e, 0.007, 2), np.full(12, h)] for e, h in ((0.002, 0.0), (0.0, 0.004), (0.0, 0.017), (0.003, 0.0205))], "trim", srgb("#b9c4a8", "trim"), cap=True)
            p.box((-0.010, -0.0224, 0.001), (0.010, 0.0224, 0.0212), "trim", CREAM_, skip="blr")


# --- Beside the bed
def by_the_bed(a: Asset) -> None:
    """A chair for somebody of seven, out of the school too; on it the night lamp and a glass of water."""
    p, x, y = a.near, 2.80, 3.70
    h = 0.40
    with at(p, (x, y, 0), 4):
        wood: Tint = (0.60, 0.58, 0.56, 0.12)
        p.bevel_box((-0.165, -0.160, h - 0.017), (0.165, 0.155, h), 0.006, "oak", wood)
        for s in (-1, 1):
            p.tube([(s * 0.150, -0.150, 0.0), (s * 0.138, -0.135, h - 0.012)], [0.0115, 0.0145], "oak", 10, wood, caps=False)
            p.tube(bend([(s * 0.150, 0.170, 0.0), (s * 0.140, 0.140, h * 0.6), (s * 0.140, 0.140, h), (s * 0.143, 0.165, 0.60), (s * 0.145, 0.185, 0.70)], 1), [0.0115, 0.0135, 0.0140, 0.0130, 0.0105], "oak", 8, wood)
            p.tube([(s * 0.146, -0.143, 0.13), (s * 0.147, 0.158, 0.13)], 0.0075, "oak", 8, wood, caps=False)
        p.tube([(-0.146, 0.0, 0.13), (0.146, 0.0, 0.13)], 0.0075, "oak", 8, wood, caps=False)
        p.bevel_box((-0.140, -0.150, h - 0.050), (0.140, -0.134, h - 0.016), 0.004, "oak", dim(wood, 0.95))
        for z0, z1, d in ((0.545, 0.595, 0.156), (0.635, 0.695, 0.178)):  # two slats, bent to a back
            u = np.linspace(-1, 1, 7)
            f, g = np.c_[0.140 * u, d + 0.016 * (1 - u**2) - 0.006], np.c_[0.140 * u, d + 0.016 * (1 - u**2) + 0.005]
            v = np.vstack([np.c_[q, np.full(7, z)] for q, z in ((f, z0), (f, z1), (g, z1), (g, z0), (f, z0))])
            p.add(v, [(r * 7 + i, r * 7 + i + 1, r * 7 + 8 + i, r * 7 + 7 + i) for r in range(4) for i in range(6)], "oak", wood)
        a.solid_box(-0.15, -0.15, 0.15, 0.17, 0.7)
        with at(p, (-0.035, 0.040, h)):
            night_lamp(a)
        with at(p, (0.092, -0.075, h)):
            tumbler(p)
    sx = 2.44
    outlet(p, "N", sx, NORTH, 0.36)
    with on(p, "N", sx, NORTH, 0.36):
        plugged(p, hue="#5a4632")
    with at(p):
        cable(p, [(x - 0.10, y + 0.062, h + 0.0065), (x - 0.135, y + 0.10, h + 0.005), (x - 0.175, y + 0.135, h - 0.012), (x - 0.205, y + 0.16, 0.20), (x - 0.225, y + 0.19, 0.012), (x - 0.30, y + 0.215, 0.006), (sx + 0.03, NORTH - 0.030, 0.10), (sx + 0.004, NORTH - 0.024, 0.27), (sx, NORTH - 0.0225, 0.322)], 0.0023, srgb("#5a4632", "plastic"), 5, 3)


def night_lamp(a: Asset) -> None:
    """A foot turned at school, a shade of parchment paper, and round it a chain of children cut out of black paper, hand in hand."""
    p, hue = a.near, "#ffb862"
    p.lathe(lean(rounded([(0.050, 0.0), (0.052, 0.005), (0.047, 0.012), (0.030, 0.017), (0.014, 0.026), (0.012, 0.040), (0.019, 0.052), (0.012, 0.064), (0.0095, 0.072)], 2), 0.0011), "walnut", 18, tint=(0.62, 0.50, 0.45, 0.12))
    p.lathe([(0.0135, 0.070), (0.0145, 0.074), (0.0145, 0.098), (0.0125, 0.102)], "metal", 10, tint=BRASS)
    p.lathe(lean(rounded([(0.010, 0.100), (0.0125, 0.110), (0.0170, 0.128), (0.0150, 0.143), (0.0004, 0.150)], 2), 0.001), "lit", 10, tint=glow("#ffd49a", 4.0))
    r0, r1, z0, tall, n = 0.080, 0.070, 0.082, 0.112, 36
    q = np.arange(n + 1) / n * 2 * math.pi
    at_ = lambda k, h, off=0.0: ((r0 + (r1 - r0) * h + off) * math.cos(k), (r0 + (r1 - r0) * h + off) * math.sin(k), z0 + tall * h)
    rgb = np.array(glow(hue, 1)[:3])
    levels = (0.0, 0.18, 0.42, 0.68, 1.0)
    v, t = [], []
    for h in levels:
        m = 1 / (1 + ((h - 0.42) * 1.55) ** 2 * 1.6)
        v += [at_(k, h) for k in q]
        t += [(*(rgb * [1, 0.82 + 0.18 * m, 0.55 + 0.45 * m]), 0.95 * m / 8)] * (n + 1)
    f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)]
    p.add(np.array(v), f, "lit", np.array(t), smooth=True)
    m_ = n + 1
    p.add(np.array(v) * (0.985, 0.985, 1), [(i + 1, i, 4 * m_ + i, 4 * m_ + i + 1) for i in range(n)], "lit", np.array(t), smooth=True)
    for h, r in ((0.0, r0), (1.0, r1)):
        p.tube([(r * math.cos(k), r * math.sin(k), z0 + tall * h) for k in q[::3]], 0.0014, "paper", 3, srgb("#5a4028", "paper"), caps=False)
    for s in range(3):  # what carries it
        k = s * 2.094 + 0.3
        p.tube([(0.0135 * math.cos(k), 0.0135 * math.sin(k), z0 + 0.016), (0.077 * math.cos(k), 0.077 * math.sin(k), z0 + 0.016)], 0.0010, "metal", 4, BRASS, caps=False)
    black, step = srgb("#1c1a1e", "paper"), 2 * math.pi / 10
    for who in range(10):
        girl, mid = who % 2 == 0, who * step + 0.35
        put = lambda x, z, mid=mid, off=0.0009: at_(mid + x / 0.076, 0.10 + z / tall, off)
        k = 0.94 + 0.10 * math.sin(who * 2.7)  # no two of one size
        shape = lambda pts, k=k, put=put: p.poly([put(x, z * k) for x, z in pts], "paper", black)
        shape([(0.0062 * math.cos(g), 0.0565 + 0.0070 * math.sin(g)) for g in np.arange(8) / 8 * 2 * math.pi])
        if girl:
            shape([(-0.0100, 0.016), (0.0100, 0.016), (0.0042, 0.034), (0.0042, 0.050), (-0.0042, 0.050), (-0.0042, 0.034)])
            for s in (-1, 1):
                shape([(s * 0.0045 - 0.0015, 0.002), (s * 0.0045 + 0.0015, 0.002), (s * 0.0045 + 0.0015, 0.016), (s * 0.0045 - 0.0015, 0.016)])
        else:
            shape([(-0.0052, 0.024), (0.0052, 0.024), (0.0050, 0.050), (-0.0050, 0.050)])
            for s in (-1, 1):
                shape([(s * 0.0032 - 0.0021, 0.002), (s * 0.0032 + 0.0021, 0.002), (s * 0.0027 + 0.0024, 0.024), (s * 0.0027 - 0.0024, 0.024)])
        half = step * 0.076 / 2
        shape([(0.0040, 0.0425), (half, 0.0300), (half, 0.0340), (0.0044, 0.0490)])
        shape([(-half, 0.0300), (-0.0040, 0.0425), (-0.0044, 0.0490), (-half, 0.0340)])
    a.lamp("table", (0, 0, 0.130), 0.09, room=ROOM, size=0.03)


def tumbler(p: Mesh) -> None:
    """Water, set out fresh, under a saucer's worth of paper against the dust."""
    r, h = 0.029, 0.098
    p.clear([(r * 0.86, 0.0), (r, h)], 18)
    p.lathe([(0.0004, 0.004), (r * 0.84, 0.0045), (r * 0.94, h * 0.74), (0.0004, h * 0.74)], "ice", 18, tint=(0.55, 0.60, 0.60, 0))
    q = np.arange(20) / 20 * 2 * math.pi
    rim = np.c_[0.036 * np.cos(q), 0.036 * np.sin(q)] * (1 + 0.03 * (np.arange(20) % 2))[:, None]
    p.poly(np.c_[rim, np.full(20, h + 0.001)], "trim", PAGE)


def rug(p: Mesh) -> None:
    """A strip of rags, woven at school on a loom for beginners: its edges wander a little."""
    x0, x1, y0, y1, h = 2.36, 2.96, 2.00, 3.24, 0.0070
    n = 22
    rng = np.random.default_rng(6)
    dyes = [srgb(c, "carpet") for c in ("#8a8478", "#5c6c7a", "#8a8478", "#8a4a3c", "#a89a7c", "#4c5a50", "#a89a7c")]
    ys = np.linspace(y0, y1, n + 1)
    off = 0.006 * np.cumsum(rng.normal(0, 1, (n + 1, 2)), 0) / np.sqrt(np.arange(1, n + 2))[:, None]
    for k in range(n):
        c = dyes[(k * 3) % 7] if 3 < k < n - 4 else dyes[(0, 1, 3, 1)[k if k < 4 else n - 1 - k]]
        a, b = (x0 + off[k, 0], x1 + off[k, 1]), (x0 + off[k + 1, 0], x1 + off[k + 1, 1])
        p.poly([(a[0], ys[k], h), (a[1], ys[k], h), (b[1], ys[k + 1], h), (b[0], ys[k + 1], h)], "carpet", c)
        p.poly([(a[0] - 0.004, ys[k], 0.0005), (a[0], ys[k], h), (b[0], ys[k + 1], h), (b[0] - 0.004, ys[k + 1], 0.0005)][::-1], "carpet", dim(c, 0.7))
        p.poly([(a[1], ys[k], h), (a[1] + 0.004, ys[k], 0.0005), (b[1] + 0.004, ys[k + 1], 0.0005), (b[1], ys[k + 1], h)], "carpet", dim(c, 0.7))
    for y, s in ((y0, -1), (y1, 1)):  # its fringe, knotted
        for k in range(15):
            x = x0 + 0.02 + (x1 - x0 - 0.04) * k / 14
            w = 0.0045
            p.poly([(x - w, y, h), (x + w, y, h), (x + w * 1.5 + 0.004 * math.sin(k * 2.1), y + s * 0.045, 0.0022), (x - w * 1.5 + 0.004 * math.sin(k * 2.1), y + s * 0.045, 0.0022)][:: -s], "carpet", dyes[4])


# --- Coats
def flat_on(p: Mesh, front: Callable[[float, float, float], np.ndarray], shape: Sequence[Flat], mat: str, tint: Tint, off: float = 0.006, edge: float = 0.004) -> None:
    """A piece of cloth sewn on a coat: shape (x, down), clockwise from its upper left; and its lower edge, in shadow."""
    v = np.array([front(x, d, off) for x, d in shape])
    p.add(np.vstack([v, v.mean(0)]), [(len(v), (i + 1) % len(v), i) for i in range(len(v))], mat, tint, smooth=True)
    low = np.array([front(x, d + edge, off * 0.2) for x, d in shape])
    p.add(np.vstack([v, low]), [(i, (i + 1) % len(v), len(v) + (i + 1) % len(v), len(v) + i) for i in range(len(v))], mat, dim(tint, 0.5))


SIGNS = ("boat", "star", "apple", "fish", "moon")
"""Over each hook a picture instead of a name, for those who could not read yet."""


HOOKS = (-0.745, -0.445, -0.105, 0.270, 0.665)
"""Where along the rail: a grown child's parka takes more of it than a duffle, and no coat grows into the next."""


def coats(a: Asset) -> None:
    """The rail from the corridor of the lower school. Smallest first, as a class lines up: a duffle of the fifties, a red one of the sixties, sheepskin of the seventies, nylon of the eighties, a parka of the nineties. Nobody has collected them.
    All five hang by the loop in the collar, as tools/home/wear.py has it: shoulders slipped, sleeves clear of the body, a hood behind."""
    p, z = a.near, 1.47
    with on(p, "W", WEST, 1.57, z):
        p.bevel_box((-0.83, -0.021, -0.055), (0.83, 0.0, 0.085), 0.006, "oak", OLDOAK)
        for x, sign in zip(HOOKS, SIGNS, strict=True):
            with at(p, (x, 0, 0)):
                iron = srgb("#3a3834", "metal")
                p.bevel_box((-0.013, -0.026, -0.045), (0.013, -0.019, 0.030), 0.003, "metal", iron)
                p.tube(bend([(0, -0.024, -0.030), (0, -0.045, -0.034), (0, -0.064, -0.020), (0, -0.066, 0.002)], 2), 0.0042, "metal", 8, iron)
                p.tube(bend([(0, -0.024, 0.016), (0, -0.056, 0.020), (0, -0.088, 0.040), (0, -0.094, 0.062)], 2), 0.0042, "metal", 8, iron)
                p.lathe([(0.0042, 0.060), (0.0075, 0.067), (0.0004, 0.074)], "metal", 10, (0, -0.0945, 0), iron)
                with at(p, (0.048, -0.0215, 0.040)):
                    badge(p, sign)
    hung_at = lambda k: at(p, (HOOKS[k], -0.049, -0.034))
    with on(p, "W", WEST, 1.57, z):
        # 1954
        camel = srgb("#c08c66", "cloth_plain")
        with hung_at(0):
            long, wide = 0.50, 0.215
            parka(p, camel, long, wide, 3, srgb("#7a3a30", "cloth_plain"), quilt=0.0, zip_=False, hooded=True, fine=1.5)
            f = front_of(long, wide)
            rope, horn = srgb("#c8b48a", "cloth_plain"), (0.95, 0.74, 0.46, 0.1)
            for k in range(3):
                d = 0.200 + 0.085 * k
                c = f(0.012, d, 0.014)
                p.tube([f(-0.040, d, 0.008), f(-0.018, d - 0.006, 0.012), c + (0.010, 0, 0), f(-0.018, d + 0.006, 0.012), f(-0.040, d, 0.008)], 0.0018, "cloth_plain", 6, rope, caps=False)
                p.tube([f(0.044, d - 0.004, 0.008), c], 0.0018, "cloth_plain", 6, rope, caps=False)
                p.tube([c + (-0.003, -0.002, -0.019), c + (-0.001, -0.004, -0.009), c + (0.001, -0.004, 0.009), c + (0.003, -0.002, 0.019)], [0.0030, 0.0066, 0.0066, 0.0030], "wood_raw", 10, horn)
        # 1963
        red = srgb("#bc4a40", "cloth_plain")
        with hung_at(1):
            long, wide = 0.61, 0.235
            parka(p, red, long, wide, 7, srgb("#6a4038", "cloth_plain"), quilt=0.0, zip_=False, collar=srgb("#2a1418", "cloth_plain"), hooded=False, fine=0.75)
            f = front_of(long, wide)
            for k in range(3):
                button(p, f(-0.010, 0.255 + 0.105 * k, 0.010), 0.0125, dim(red, 0.55))
        # 1974
        skin, fleece = srgb("#ad7f50", "cloth_plain"), srgb("#e0d4b6", "wool")
        with hung_at(2):
            long, wide = 0.64, 0.265
            parka(p, skin, long, wide, 11, srgb("#a89878", "cloth_plain"), quilt=0.0, zip_=False, collar=fleece, pile="wool", hooded=False, fine=0.75)
            f = front_of(long, wide)
            for k in range(3):
                button(p, f(-0.010, 0.270 + 0.115 * k, 0.010), 0.0115, srgb("#3a2414", "cloth_plain"))
        # 1985
        blue, white, orange = srgb("#4c70ac", "cloth_plain"), srgb("#dcd7c8", "cloth_plain"), srgb("#cc6a40", "cloth_plain")
        with hung_at(3):
            long, wide = 0.62, 0.285
            parka(p, blue, long, wide, 5, srgb("#3a4a6a", "cloth_plain"), None, 7, hue=lambda z: orange if z > -0.185 else white if z > -0.262 else blue, hooded=False, fine=0.8)
            ticket(p, front_of(long, wide)(0.014, 0.35 * long + 0.022, 0.020))
        # 1993
        olive = srgb("#7a8268", "cloth_plain")
        with hung_at(4):
            long, wide = 0.90, 0.325
            parka(p, olive, long, wide, 9, srgb("#8a4a2a", "cloth_plain"), srgb("#b09a76", "wool"), 7, quilt=0.0, fine=0.9, welts=False)
            f = front_of(long, wide)
            for s in (-1, 1):
                w = 0.046
                flat_on(p, f, [(s * 0.080 - w, 0.57), (s * 0.080, 0.57), (s * 0.080 + w, 0.57), (s * 0.080 + w, 0.70), (s * 0.080, 0.70), (s * 0.080 - w, 0.70)], "cloth_plain", olive, 0.012)
                flat_on(p, f, [(s * 0.080 - w - 0.002, 0.55), (s * 0.080, 0.55), (s * 0.080 + w + 0.002, 0.55), (s * 0.080 + w + 0.002, 0.595), (s * 0.080, 0.606), (s * 0.080 - w - 0.002, 0.595)], "cloth_plain", dim(olive, 1.14), 0.017)
            p.tube([f(-0.13 + 0.026 * k, 0.47, 0.010) for k in range(11)], 0.0040, "cloth_plain", 6, dim(olive, 0.7), caps=False)
            for s in (-1, 1):  # the cord of its waist, one end longer
                e = f(0.012 + s * 0.016, 0.47, 0.013)
                p.tube([e, e + (s * 0.006, -0.004, -0.05), e + (s * 0.004, -0.002, -0.09 - 0.03 * (s > 0))], 0.0021, "cloth_plain", 6, srgb("#1e1c18", "cloth_plain"))


def button(p: Mesh, c: np.ndarray, r: float, tint: Tint, mat: str = "plastic") -> None:
    with aimed(p, tuple(c), (0, -1, 0.05)):
        p.lathe([(r, -0.001), (r * 0.9, 0.0038), (r * 0.6, 0.0030)], mat, 8, tint=tint)
        p.poly([(r * 0.6 * math.cos(g), r * 0.6 * math.sin(g), 0.0030) for g in np.arange(8) / 8 * 2 * math.pi], mat, dim(tint, 0.85))


def ticket(p: Mesh, c: np.ndarray) -> None:
    """A lift pass of some winter, on its wire: no place on it that one could read."""
    with at(p, tuple(c + (0, 0, -0.05)), roll=9):
        quad(p, -0.018, -0.030, 0.018, 0.022, "trim", srgb("#c8b04a", "trim"))
        quad(p, -0.014, -0.004, 0.014, 0.002, "trim", srgb("#5a5a5a", "trim"), -0.0005)
        p.tube([(0, 0, 0.020), (0.003, 0.004, 0.046)], 0.0007, "chrome", 4, caps=False)


def badge(p: Mesh, sign: str) -> None:
    """Enamel, oval, a screw at either end: middle at the origin, facing -y."""
    q = np.arange(14) / 14 * 2 * math.pi
    o = np.c_[0.024 * np.cos(q), 0.0165 * np.sin(q)]
    v = np.vstack([np.c_[o[:, 0], np.zeros(14), o[:, 1]], np.c_[o[:, 0] * 0.95, np.full(14, -0.0022), o[:, 1] * 0.94]])
    p.add(v, [(i, (i + 1) % 14, 14 + (i + 1) % 14, 14 + i) for i in range(14)] + [range(14, 28)], "enamel", srgb("#e0d8c2", "enamel"), smooth=False)
    dye = {"boat": "#2f4a70", "star": "#b0812c", "apple": "#a02a22", "fish": "#2f6458", "moon": "#4a4478"}[sign]
    ink, y = srgb(dye, "enamel"), -0.0026
    draw = lambda pts: p.poly([(a, y, b) for a, b in pts], "enamel", ink)
    if sign == "boat":
        draw([(-0.011, -0.004), (-0.007, -0.009), (0.007, -0.009), (0.011, -0.004)])
        draw([(-0.0005, -0.0025), (0.009, -0.0025), (-0.0005, 0.011)])
        draw([(-0.008, -0.0025), (-0.002, -0.0025), (-0.002, 0.008)])
    elif sign == "star":
        pts = [(r * math.cos(k), r * math.sin(k)) for k, r in ((math.pi / 2 + i * math.pi / 5, 0.012 if i % 2 == 0 else 0.005) for i in range(10))]
        for i in range(0, 10, 2):
            draw([pts[i - 1], pts[i], pts[i + 1]][::1])
        draw([pts[i] for i in range(1, 10, 2)])
    elif sign == "apple":
        draw([(0.0095 * math.cos(k) * (1 + 0.08 * math.sin(k)), -0.0015 + 0.0088 * math.sin(k) - 0.0014 * math.exp(-((k - math.pi / 2) / 0.3) ** 2)) for k in np.arange(16) / 16 * 2 * math.pi])
        draw([(-0.0006, 0.006), (0.0008, 0.006), (0.0030, 0.0115), (0.0016, 0.0118)])
    elif sign == "fish":
        draw([(0.0095 * math.cos(k) - 0.002, 0.0055 * math.sin(k)) for k in np.arange(14) / 14 * 2 * math.pi])
        draw([(0.0055, 0.0), (0.0135, -0.0055), (0.0135, 0.0055)])
    else:
        k = np.linspace(-1.25, 1.25, 9)
        out, in_ = [(-0.010 * math.cos(t) + 0.003, 0.010 * math.sin(t)) for t in k], [(-0.0065 * math.cos(t) + 0.0055 - 0.0018, 0.0095 * math.sin(t)) for t in k]
        for i in range(8):
            draw([out[i], in_[i], in_[i + 1], out[i + 1]])


# --- The frame of the door
def heights(p: Mesh) -> None:
    """Pencil on the flat of the casing, from the height of a child of five up: more lines than one can count, no name, no date, every hand pressed down differently. The highest is as high as whoever stands before it; it is the freshest."""
    rng = np.random.default_rng(1953)
    with on(p, "W", WEST, 2.4915, 0):
        y = -0.0130
        z = np.sort(np.r_[rng.normal(1.19, 0.115, 52), rng.uniform(0.93, 1.56, 30), rng.normal(1.46, 0.05, 9)])
        v, f, dyes = [], [], []

        def stroke(q: Sequence[Sequence[float]], dye: Tint) -> None:
            n = len(v)
            v.extend(q)
            f.append((n, n + 1, n + 2, n + 3))
            dyes.append(dye)
            if n:  # a hair from one to the next, in the colour of the wood: they are one piece for the light
                f.append((n - 1, n, n + 3))
                dyes.append(TRIM)
        for k, h in enumerate(z):
            w = float(rng.uniform(0.014, 0.044))
            x = float(rng.uniform(-0.0215, 0.0265 - w))
            tip = float(rng.normal(0, 0.0014))
            thick = float(rng.uniform(0.0005, 0.0011))
            c = float(rng.uniform(0.20, 0.40))
            dye = (0.30, 0.13, 0.12, 0) if k % 17 == 5 else (0.16, 0.20, 0.34, 0) if k % 23 == 9 else (c, c * 0.98, c * 0.96, 0)
            stroke([(x, y, h - thick), (x + w, y, h + tip - thick * 0.5), (x + w, y, h + tip + thick * 0.5), (x, y, h + thick)], dye)
        fresh = (0.10, 0.10, 0.105, 0)
        stroke([(-0.0205, y, 1.7340), (0.0235, y, 1.7352), (0.0235, y, 1.7366), (-0.0205, y, 1.7362)], fresh)
        first = len(p.faces)
        p.add(np.array(v), f, "trim", TRIM)
        for i, dye in enumerate(dyes):
            p.tints[first + i] = np.tile(np.asarray(dye, float), (len(p.tints[first + i]), 1))


# --- The desk
def desk(a: Asset) -> None:
    """From a classroom: an oak table with one drawer, a hole for ink, forty years of elbows. A lamp that is out, books in their strap as somebody carried them here, and the ship."""
    p, w, d, h = a.near, 0.89, 0.50, 0.725
    with on(p, "S", WEST + 0.035 + w / 2, Y0 + 0.022):
        a.solid_box(-w / 2 + 0.02, -d + 0.02, w / 2 - 0.02, 0, h)
        p.bevel_box((-w / 2, -d, h - 0.024), (w / 2, 0, h), 0.007, "oak", OLDOAK)
        for lo, hi, skip in (((-w / 2 + 0.035, -d + 0.045, h - 0.128), (w / 2 - 0.035, -d + 0.062, h - 0.024), "tk"), ((-w / 2 + 0.040, -d + 0.05, h - 0.128), (-w / 2 + 0.055, -0.03, h - 0.024), "tkr"), ((w / 2 - 0.055, -d + 0.05, h - 0.128), (w / 2 - 0.040, -0.03, h - 0.024), "tkl")):
            p.box(lo, hi, "oak", dim(OLDOAK, 0.93), skip=skip)
        p.bevel_box((-0.20, -d + 0.036, h - 0.116), (0.20, -d + 0.048, h - 0.034), 0.004, "oak", dim(OLDOAK, 1.05))
        with at(p, (0, -d + 0.036, h - 0.075), pitch=90):
            p.lathe(lean(rounded([(0.008, 0), (0.0065, 0.006), (0.0135, 0.014), (0.0135, 0.020), (0.0004, 0.025)], 2)), "walnut", 16, tint=(0.5, 0.42, 0.4, 0.2))
        for sx in (-1, 1):
            for y in (-d + 0.055, -0.045):
                q, g = 0.0235, 0.0145
                v = [(sx * (w / 2 - 0.052) + a_ * k, y + b_ * k, z) for z, k in ((0.0, g), (h - 0.13, q), (h - 0.024, q)) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                p.add(np.array(v), [(j * 4 + i, j * 4 + (i + 1) % 4, j * 4 + 4 + (i + 1) % 4, j * 4 + 4 + i) for j in range(2) for i in range(4)], "oak", dim(OLDOAK, 0.97))
        with at(p, (0.0, -0.055, h)):  # the well for ink, dry
            p.lathe([(0.0235, 0.0), (0.0235, 0.0022), (0.0185, 0.0030), (0.0170, 0.0010)], "metal", 18, tint=BRASS)
            level(p, -0.012, -0.012, 0.012, 0.012, 0.0012, "plastic", srgb("#14161c", "plastic"))
        with at(p, (0.355, -0.105, h)):
            desk_lamp(p)
        with at(p, (0.315, -0.355, h), -13):
            strapped(p)
        drawing(p, h)
        with at(p, (-0.105, -0.215, h + 0.0012), 184):
            ship(p)
        litter(p, h)
        with at(p, (0.02, 0.022, 1.52)):
            framed(p, "prints", "poster_space", 0.40, None, "walnut", (0.60, 0.50, 0.44, 0.1), 0.022)
    # The cord of the lamp goes down behind and along the skirting to the wall with the coats
    sy = 0.735
    outlet(p, "W", WEST, sy, 0.30)
    with on(p, "W", WEST, sy, 0.30):
        plugged(p, hue="#17171a")
    with at(p):
        cable(p, [(1.40, 0.240, h + 0.005), (1.385, 0.214, h + 0.004), (1.375, 0.194, h - 0.04), (1.33, 0.205, 0.45), (1.300, 0.40, 0.215), (1.2765, 0.62, 0.20), (1.2725, 0.725, 0.245), (1.2725, sy, 0.262)], 0.0025, sides=5, fine=3)
    with at(p, (WEST + 0.035 + w / 2 + 0.03, 0.80, 0), 172):
        seat(p)
        a.solid_box(-0.19, -0.02, 0.19, 0.20, 0.85)


def seat(p: Mesh) -> None:
    """Pushed in: bent beech, a hole in its back to carry it by."""
    wood: Tint = (0.62, 0.62, 0.62, 0.1)
    h = 0.435
    for s in (-1, 1):
        p.tube(bend([(s * 0.180, -0.185, 0.0), (s * 0.166, -0.165, h * 0.5), (s * 0.158, -0.150, h - 0.012)], 1), [0.0125, 0.0150, 0.0165], "oak", 10, wood, caps=False)
        p.tube(bend([(s * 0.180, 0.225, 0.0), (s * 0.166, 0.178, h * 0.55), (s * 0.166, 0.176, h), (s * 0.170, 0.205, 0.66), (s * 0.170, 0.238, 0.83)], 1), [0.0120, 0.0150, 0.0165, 0.0150, 0.0110], "oak", 9, wood)
        p.tube([(s * 0.172, -0.175, 0.17), (s * 0.172, 0.205, 0.17)], 0.0085, "oak", 8, wood, caps=False)
    p.tube([(-0.170, 0.0, 0.17), (0.170, 0.0, 0.17)], 0.0085, "oak", 8, wood, caps=False)
    n = 24
    q = np.arange(n) / n * 2 * math.pi
    rim = np.c_[0.198 * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.55, 0.190 * np.sign(np.sin(q)) * np.abs(np.sin(q)) ** 0.55]
    v = np.vstack([*(np.c_[rim * k, np.full(n, h + z)] for k, z in ((0.95, -0.022), (1.0, -0.014), (0.985, -0.003), (0.93, 0.0), (0.55, -0.007))), [(0, 0, h - 0.009)]])
    p.add(v, [*((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(4) for i in range(n)), *((4 * n + i, 4 * n + (i + 1) % n, 5 * n) for i in range(n))], "oak", wood, v[:, :2], True)
    for z0, z1 in ((0.60, 0.655), (0.735, 0.825)):
        u = np.linspace(-1, 1, 9)
        d = 0.170 + (z0 - 0.45) * 0.17
        f, g = np.c_[0.166 * u, d + 0.022 * (1 - u**2) - 0.007], np.c_[0.166 * u, d + 0.022 * (1 - u**2) + 0.006]
        v = np.vstack([np.c_[o, np.full(9, z)] for o, z in ((f, z0), (f, z1), (g, z1), (g, z0), (f, z0))])
        p.add(v, [(r * 9 + i, r * 9 + i + 1, r * 9 + 10 + i, r * 9 + 9 + i) for r in range(4) for i in range(8)], "oak", wood)


def desk_lamp(p: Mesh) -> None:
    """A jointed one of green enamel, out: a heavy foot, two arms, a wing nut at each joint, its head let down over the ship."""
    green, steel = srgb("#2f4a3c", "paint"), (0.50, 0.49, 0.46, 0.0)
    p.lathe(lean(rounded([(0.066, 0.0), (0.068, 0.006), (0.062, 0.015), (0.030, 0.021), (0.015, 0.027), (0.012, 0.045)], 2), 0.0014), "paint", 20, tint=green)
    a0, a1, a2 = np.array((0.0, 0.0, 0.052)), np.array((0.055, 0.035, 0.300)), np.array((-0.135, -0.055, 0.425))
    for u, v_, r in ((a0, a1, 0.0052), (a1, a2, 0.0046)):
        side = np.cross(v_ - u, (0, 0, 1.0))
        side = side / np.linalg.norm(side) * 0.0085
        for s in (-1, 1):
            p.tube([u + side * s, v_ + side * s], r, "chrome", 6, steel, caps=False)
    side = np.array((0.28, 0.96, 0.0))
    for c in (a0, a1, a2):
        with aimed(p, tuple(c - side * 0.015), tuple(side)):
            p.lathe([(0.0004, 0.0), (0.0115, 0.001), (0.0115, 0.029), (0.0045, 0.0305), (0.0040, 0.036)], "metal", 9, tint=srgb("#4a4a46", "metal"))
    with at(p, tuple(a2 + (-0.022, -0.012, -0.012)), roll=26):
        prof = lean(rounded([(0.074, -0.090), (0.073, -0.080), (0.062, -0.050), (0.040, -0.022), (0.024, -0.008), (0.021, 0.024), (0.014, 0.032), (0.0004, 0.033)], 2), 0.0016)
        p.lathe(prof, "paint", 20, tint=green)
        p.lathe([(0.0004, -0.012), (0.038, -0.026), (0.060, -0.052), (0.072, -0.089)], "trim", 20, tint=(0.80, 0.78, 0.70, 0))
        p.lathe(lean(rounded([(0.0004, -0.078), (0.014, -0.074), (0.024, -0.060), (0.021, -0.044), (0.012, -0.030)], 2), 0.001), "trim", 12, tint=(0.92, 0.90, 0.86, 0))


def strapped(p: Mesh) -> None:
    """Four schoolbooks one on the other in a leather strap with a buckle, as nobody has carried them for forty years; an end of it stands off."""
    z, sizes = 0.0, ((0.155, 0.215, 0.034, 5), (0.148, 0.205, 0.026, 2), (0.140, 0.200, 0.030, 9), (0.130, 0.185, 0.019, 0))
    for k, (w, d, t, c) in enumerate(sizes):
        with at(p, (0.003 * math.sin(k * 2.2), 0.004 * math.cos(k * 1.7), z), (1.5, -2, 1, -1)[k]):
            dye = srgb(CLOTH[c], "paper")
            for z0, z1 in ((0, 0.0026), (t - 0.0026, t)):
                p.box((-w / 2, -d / 2, z0), (w / 2, d / 2, z1), "paper", dye, skip="b" if z0 else "")
            p.box((-w / 2 + 0.002, -d / 2 + 0.003, 0.0026), (w / 2 - 0.003, d / 2 - 0.003, t - 0.0026), "paper", (0.80, 0.73, 0.57, 0), skip="bt")
            u = np.linspace(-1, 1, 5)
            v = np.array([(-w / 2 - 0.004 * (1 - e * e), y, t / 2 + t / 2 * e) for y in (-d / 2, d / 2) for e in u])
            p.add(v, [(5 + i, i, i + 1, 6 + i) for i in range(4)], "paper", dye, smooth=True)
        z += t
    hide, w = srgb("#5c3820", "plastic"), 0.0105
    x = 0.0815
    loop = [(-x - 0.002, 0.0), (x, 0.0), (x + 0.002, z * 0.3), (x - 0.004, z * 0.7), (x - 0.012, z + 0.001), (0.0, z + 0.0028), (-x + 0.010, z + 0.001), (-x - 0.001, z * 0.7), (-x - 0.006, z * 0.3)]
    for y in (0.012,):
        n = len(loop)
        v = np.array([(a_, y + s * w, b_) for s in (-1, 1) for a_, b_ in loop])
        p.add(v, [(i, n + i, n + (i + 1) % n, (i + 1) % n)[::-1] for i in range(1, n)], "plastic", hide, smooth=False)
        p.bevel_box((0.018, y - 0.0165, z + 0.0020), (0.044, y + 0.0165, z + 0.0058), 0.0014, "chrome", BRASS_C)
        p.box((0.0235, y - 0.0115, z + 0.0056), (0.0385, y + 0.0115, z + 0.0063), "plastic", hide, skip="b")
        tail = bend([(0.012, y, z + 0.0060), (-0.018, y + 0.002, z + 0.0085), (-0.050, y + 0.006, z + 0.0200), (-0.078, y + 0.012, z + 0.0290)], 3)
        n = len(tail)
        v = np.vstack([tail + (0, s * w, 0) for s in (-1, 1)])
        p.add(v, [(i, i + 1, n + i + 1, n + i)[::-1] for i in range(n - 1)], "plastic", hide, smooth=True)
        p.add(v - (0, 0, 0.0018), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "plastic", dim(hide, 1.3), smooth=True)


def drawing(p: Mesh, h: float) -> None:
    """The plan he drew for them, a scale of one to a hundred, held flat by the ship: hull, masts, and small figures."""
    ink = srgb("#5a6a86", "paper")
    with at(p, (-0.115, -0.255, h + 0.0007), 3):
        level(p, -0.255, -0.170, 0.255, 0.175, 0, "trim", PAGE)
        with at(p, (0, 0, 0.0004), pitch=-90):  # drawn upright, laid on its back
            s = lambda x0, z0, x1, z1, w=0.0006: p.poly([(x0, 0, z0 - w), (x1, 0, z1 - w), (x1, 0, z1 + w), (x0, 0, z0 + w)] if abs(x1 - x0) > abs(z1 - z0) else [(x0 - w, 0, z0), (x0 + w, 0, z0), (x1 + w, 0, z1), (x1 - w, 0, z1)], "paper", ink)
            for q in ((-0.235, -0.150, 0.235, -0.150), (-0.235, 0.155, 0.235, 0.155), (-0.235, -0.150, -0.235, 0.155), (0.235, -0.150, 0.235, 0.155), (-0.20, -0.125, 0.16, -0.125), (-0.21, -0.105, 0.18, -0.105), (0.16, -0.125, 0.18, -0.105)):
                s(*q)
            his(p, "1 : 100", 0.150, -0.143, 0.0105, y=-0.0003, seed=3)
            his(p, "37 + 28 + 25", -0.225, -0.143, 0.0095, y=-0.0003, seed=4)


# --- The ship
KEEL, HALF = 0.050, 0.185


def ship(p: Mesh) -> None:
    """Three masts, two spans long, planked in matches, bow toward +x. Whoever was at the bow glued every one flush; amidships somebody left gaps and drops of glue; at the stern another forgot to cut the heads off; the top strake was painted by the
    smallest, and not to the end. The foremast is rigged and carries a sail of squared paper, the main has its yards, one of them crooked; the third lies on the desk."""
    match, dark = srgb("#c9a56c", "wood_raw"), srgb("#4a3420", "wood_raw")
    beam = lambda u: 0.040 * (1 - max(0.0, u) ** 2.4) ** 0.9 * (1 - 0.34 * max(0.0, -u) ** 3)
    deck = lambda u: 0.103 + 0.020 * u * u + 0.004 * u

    def skin(u: float, q: float, s: int, off: float = 0.0) -> tuple[float, float, float]:  # q: 0 at the rail, 1 at the keel
        x = u * HALF * (1 - 0.13 * q * max(0.0, u) - 0.05 * q * max(0.0, -u))
        y = (beam(u) + off) * max(0.0, 1 - q**2.6) ** 0.62
        return x, s * y, deck(u) * (1 - q) + KEEL * q - 0.002 * off
    us = np.linspace(-1, 1, 9)
    for s in (-1, 1):  # what shows between them
        v = np.array([skin(u, q, s, -0.0016) for q in (0.0, 0.5, 0.85, 1.0) for u in us])
        p.add(v, [(j * 9 + i, (j + 1) * 9 + i, (j + 1) * 9 + i + 1, j * 9 + i + 1)[::s] for j in range(3) for i in range(8)], "wood_raw", dark, smooth=True)
        rng = np.random.default_rng(20 + s)
        n = 9
        for k in range(n):
            q0, q1 = k / n * 0.985, (k + 1) / n * 0.985
            u = -1.0 + (0.0 if k % 2 else -0.13)
            v, dyes = [], []  # one strip from stern to bow, so that the light on it is one piece: match, gap, match
            while u < 0.995:
                e = u + 0.262
                a_, b_ = max(u, -1.0), min(e, 1.0)
                m = (a_ + b_) / 2
                u = e
                if b_ - a_ < 0.05:
                    continue
                gap, wob = (0.003, 0.0) if m > 0.28 else (0.014, 0.10) if m > -0.42 else (0.008, 0.03)
                lift = 0.0004 + (0.0 if m > 0.28 else float(rng.uniform(-0.0006, 0.0012)))
                tip = float(rng.normal(0, wob)) / n
                c = dim(match, float(rng.uniform(0.94, 1.03)) if m > 0.28 else float(rng.uniform(0.72, 1.12)))
                if k == 0 and m < 0.55:
                    c = srgb("#33557c", "wood_raw") if s < 0 or m < -0.1 else c
                at_, dye = [(a_ + gap / 2, tip), (b_ - gap / 2, -tip)], [c]
                if m < -0.45 and k and rng.random() < 0.6:  # a head, still on
                    at_, dye = [at_[0], (b_ - 0.030, -tip * 0.7), at_[1]], [c, srgb("#8a2a20", "wood_raw")]
                for u_, w in at_:
                    v += [skin(float(np.clip(u_, -1, 1)), float(np.clip(q_ + w, 0, 1)), s, lift) for q_ in (q1 - 0.005, q0 + 0.005)]
                dyes += [*dye, srgb("#d8b87a", "wood_raw") if -0.42 < m < 0.28 and rng.random() < 0.25 else dark]
            p.add(np.array(v), [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1)[::-s] for i in range(len(v) // 2 - 1)], "wood_raw", match)
            for i, dye_ in enumerate(dyes[: len(v) // 2 - 1]):
                p.tints[i - (len(v) // 2 - 1)] = np.tile(np.asarray(dye_, float), (4, 1))
    # Stem, keel, rudder; the transom; the deck in planks
    p.tube(bend([(HALF + 0.004, 0, deck(1) + 0.004), (HALF * 0.985, 0, 0.085), (HALF * 0.88, 0, KEEL + 0.002), (0, 0, KEEL - 0.003), (-HALF * 0.94, 0, KEEL - 0.003)], 2), 0.0032, "wood_raw", 7, dim(match, 0.7))
    p.box((-HALF - 0.010, -0.0016, KEEL - 0.004), (-HALF * 0.95, 0.0016, deck(-1) - 0.012), "wood_raw", dim(match, 0.75))
    end = [skin(-1, q, 1) for q in (0, 0.25, 0.5, 0.75, 0.98)] + [skin(-1, q, -1) for q in (0.98, 0.75, 0.5, 0.25, 0)]
    p.poly(end, "wood_raw", dim(match, 0.8))
    rng = np.random.default_rng(3)
    ud = np.linspace(-1, 0.97, 10)
    for k in range(7):
        f0, f1 = -0.94 + 1.88 * k / 7 + 0.02, -0.94 + 1.88 * (k + 1) / 7 - 0.02
        v = np.array([(u * HALF, beam(u) * f, deck(u) - 0.007) for f in (f0, f1) for u in ud])
        p.add(v, [(i, i + 1, 11 + i, 10 + i) for i in range(9)], "wood_raw", dim(match, float(rng.uniform(0.80, 1.05))))
    for s in (-1, 1):
        p.tube([skin(u, 0.0, s) for u in np.linspace(-1, 1, 10)], 0.0021, "wood_raw", 5, dim(match, 0.68), caps=False)
    for x, w, t in ((-0.135, 0.026, 0.017), (0.0, 0.012, 0.007), (0.115, 0.013, 0.006)):  # a cabin, hatches
        z = deck(x / HALF) - 0.007
        p.box((x - w, -0.015, z), (x + w, 0.015, z + t), "wood_raw", dim(match, 0.9), skip="b")
        p.box((x - w - 0.002, -0.017, z + t), (x + w + 0.002, 0.017, z + t + 0.0022), "wood_raw", dim(match, 0.6), skip="b")
    # The cradle
    for x in (-0.095, 0.095):
        o = [(-0.045, 0.0), (0.045, 0.0), (0.043, 0.074), (0.034, 0.074), (0.024, 0.060), (0.0, KEEL - 0.004), (-0.024, 0.060), (-0.034, 0.074), (-0.043, 0.074)]
        tri = [(0, 1, 5), (1, 2, 3), (1, 3, 4), (1, 4, 5), (0, 5, 6), (0, 6, 7), (0, 7, 8)]
        for e, turn in ((x - 0.005, -1), (x + 0.005, 1)):
            p.add(np.array([(e, y, z) for y, z in o]), [f[::turn] for f in tri], "oak", dim(OLDOAK, 0.8))
        v = np.array([(x + e, y, z) for e in (-0.005, 0.005) for y, z in o])
        p.add(v, [(i, (i + 1) % 9, 9 + (i + 1) % 9, 9 + i)[::-1] for i in range(1, 9)], "oak", dim(OLDOAK, 0.86))
    p.tube([(-0.10, 0, 0.012), (0.10, 0, 0.012)], 0.004, "oak", 6, dim(OLDOAK, 0.8), caps=False)
    rigging(p, match, deck, beam)


def rigging(p: Mesh, match: Tint, deck: Callable[[float], float], beam: Callable[[float], float]) -> None:
    spar, thread = dim(match, 0.86), srgb("#3a2e22", "cloth_plain")
    line = lambda *q, r=0.00055: p.tube(q, r, "cloth_plain", 4, thread, caps=False)
    fore, main, top = 0.108, 0.004, {0.108: 0.355, 0.004: 0.392}
    sprit = (HALF + 0.082, 0.0, deck(1) + 0.034)
    p.tube([(HALF - 0.030, 0, deck(1) - 0.002), sprit], [0.0028, 0.0015], "wood_raw", 8, spar)
    for x, z in top.items():
        p.tube([(x, 0, deck(x / HALF) - 0.008), (x - 0.003, 0, z * 0.62), (x - 0.006, 0, z)], [0.0036, 0.0028, 0.0015], "wood_raw", 9, spar)
        p.box((x - 0.011, -0.010, z * 0.60), (x + 0.007, 0.010, z * 0.60 + 0.0022), "wood_raw", dim(match, 0.6))
    for x, z, half, tilt in ((fore, 0.180, 0.066, 0), (fore, 0.238, 0.054, 0), (fore, 0.290, 0.042, 0), (fore, 0.330, 0.030, 0), (main, 0.190, 0.072, 1.0), (main, 0.262, 0.058, -9.0), (main, 0.318, 0.044, 2.0)):
        t = math.radians(tilt)
        p.tube([(x + 0.005, -half * math.cos(t), z - half * math.sin(t)), (x + 0.005, 0, z), (x + 0.005, half * math.cos(t), z + half * math.sin(t))], [0.0011, 0.0021, 0.0011], "wood_raw", 7, spar)
    for x, z, sides in ((fore, 0.222, (-1, 1)), (main, 0.240, (-1,))):  # shrouds; on the main on one side so far, and no ratlines yet
        for s in sides:
            y = s * (beam(x / HALF) + 0.0015)
            foot = [(x - 0.024 + 0.012 * k, y, deck(x / HALF)) for k in range(4)]
            for f in foot:
                line(f, (x - 0.003, s * 0.002, z))
            for k in range(1, 8) if x == fore else ():
                e = k / 9
                a_, b_ = (tuple(np.array(f) * (1 - e) + np.array((x - 0.003, s * 0.002, z)) * e) for f in (foot[0], foot[3]))
                line(a_, b_, r=0.0004)
    line((fore - 0.006, 0, 0.353), sprit)
    line((fore - 0.004, 0, 0.225), (HALF + 0.045, 0, deck(1) + 0.018))
    line((fore - 0.006, 0, 0.350), (main - 0.004, 0, 0.250))
    line((main - 0.006, 0, 0.390), (fore - 0.004, 0, 0.226))
    # One that was begun: it hangs from the main top over the side, and its end lies on the plan
    p.tube(bend([(main - 0.006, 0, 0.388), (main - 0.020, 0.026, 0.27), (main - 0.030, 0.052, 0.13), (main - 0.034, 0.070, 0.030), (main - 0.026, 0.092, 0.0010), (main + 0.014, 0.112, 0.0010), (main + 0.044, 0.098, 0.0010)], 4), 0.00055, "cloth_plain", 4, thread, caps=False)
    # The sail, out of an exercise book for sums: it bellies forward
    z0, z1, w0, w1, n = 0.184, 0.236, 0.058, 0.048, 6
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(0, 1, 5))
    x = fore + 0.0085 + 0.011 * np.cos(u * math.pi / 2) ** 0.8 * np.sin(np.pi * (0.12 + 0.80 * v))
    q = np.stack([x, u * (w0 + (w1 - w0) * v), z0 + (z1 - z0) * v], -1).reshape(-1, 3)
    f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(4) for i in range(n)]
    p.add(q, f, "trim", PAGE, smooth=True)
    p.add(q - (0.0006, 0, 0), [g[::-1] for g in f], "trim", PAGE, smooth=True)
    pale = srgb("#8fa3bd", "paper")
    for j in range(1, 4):  # its squares, faint
        r = q.reshape(5, n + 1, 3)[j] + (0.0005, 0, 0)
        for off in (0.0006, -0.0014):
            p.add(np.vstack([r - (0, 0, 0.0003), r + (0, 0, 0.0003)]) + (off, 0, 0), [(i, i + 1, n + 2 + i, n + 1 + i)[:: 1 if off > 0 else -1] for i in range(n)], "paper", pale)


def litter(p: Mesh, h: float) -> None:
    """What they work with: a drawer of matches spilt, the heads cut off beside, glue, thread, a knife with a cork on its point, the third mast."""
    match = srgb("#c9a56c", "wood_raw")
    rng = np.random.default_rng(8)
    with at(p, (-0.352, -0.415, h + 0.0016), 24):  # the sleeve, and the drawer half out of it
        hang_ = ((-0.026, -0.018, 0.0), (0.026, 0.018, 0.0145))
        p.box(*hang_, "paper", srgb("#8a3026", "paper"), skip="b")
        with at(p, (0, 0, 0.0149), pitch=-90):
            hang(p, "wares", "matches", 0.050, 0.034, 0.0)
        p.box((0.020, -0.0165, 0.001), (0.056, 0.0165, 0.0035), "wood_raw", dim(match, 0.8))
        for lo, hi in (((0.020, -0.0165, 0.0035), (0.056, -0.0150, 0.013)), ((0.020, 0.0150, 0.0035), (0.056, 0.0165, 0.013)), ((0.0545, -0.0150, 0.0035), (0.056, 0.0150, 0.013))):
            p.box(lo, hi, "wood_raw", match)
    sticks = [(-0.285 + float(rng.normal(0, 0.030)), -0.455 + float(rng.normal(0, 0.014)), float(rng.normal(20, 34)), k % 3 == 0) for k in range(9)]
    for k, (x, y, yaw, head) in enumerate(sticks):
        with at(p, (x, y, h + 0.0008 + 0.0011 * (k % 3)), yaw):
            p.box((-0.021, -0.0011, 0), (0.021, 0.0011, 0.0021), "wood_raw", dim(match, float(rng.uniform(0.9, 1.1))), skip="b")
            if head:
                p.lathe([(0.0011, -0.0004), (0.0019, 0.0010), (0.0002, 0.0032)], "plastic", 6, (0.0215, 0, 0), srgb("#8a2a20", "plastic"))
    with at(p, (-0.395, -0.300, h)):  # glue, in a stone bottle with a brush through its cork
        p.lathe(lean(rounded([(0.0195, 0.0), (0.0215, 0.003), (0.0215, 0.036), (0.0185, 0.045), (0.0105, 0.050), (0.0110, 0.058)], 1), 0.0008), "glaze", 16, tint=srgb("#a88a5c", "glaze"))
        p.lathe([(0.0092, 0.056), (0.0098, 0.066), (0.0004, 0.067)], "wood_raw", 12, tint=(0.62, 0.46, 0.30, 0))
        p.tube([(0, 0, 0.066), (0.004, 0.001, 0.125)], [0.0022, 0.0030], "paint", 8, srgb("#7a2a22"))
    with at(p, (0.150, -0.440, h + 0.0072)), aimed(p, (0, 0, 0), (0.8, 0.6, 0)):  # thread on its reel
        p.lathe([(0.0004, -0.014), (0.0098, -0.014), (0.0098, -0.011), (0.0068, -0.010), (0.0074, 0.0), (0.0068, 0.010), (0.0098, 0.011), (0.0098, 0.014), (0.0004, 0.014)], "cloth_plain", 10, tint=srgb("#3a2e22", "cloth_plain"))
    # The mizzen, two of its yards on, lying until its turn comes
    spar = dim(match, 0.86)
    with at(p, (-0.055, -0.440, h + 0.0040), 4):
        p.tube([(-0.105, 0, 0), (0.02, 0, 0), (0.105, 0, 0.0002)], [0.0034, 0.0026, 0.0013], "wood_raw", 9, spar)
        for x, w in ((0.0, 0.036), (0.052, 0.026)):
            p.tube([(x, -w, 0.0036), (x + 0.002, 0, 0.0040), (x + 0.004, w, 0.0036)], [0.0009, 0.0016, 0.0009], "wood_raw", 6, spar)
    pencil(p, 0.205, -0.462, 12, "#b8862a", 0.11, h + 0.0036)


# --- Over the bed
def over_the_bed(p: Mesh) -> None:
    """A board on two brackets, low enough to reach out of bed: a wooden plane that has landed often, and picture books whose backs are mended with tape."""
    wood: Tint = (0.62, 0.52, 0.46, 0.1)
    with on(p, "E", EAST, 2.72, 1.30):
        p.bevel_box((-0.52, -0.205, 0.0), (0.52, 0.0, 0.020), 0.005, "walnut", wood)
        p.bevel_box((-0.49, -0.018, -0.060), (0.49, 0.0, 0.0), 0.004, "walnut", dim(wood, 0.94))
        for x in (-0.36, 0.36):
            with at(p, (x, 0, 0)):
                bracket(p, 0.165, 0.150, dim(wood, 0.92))
        with at(p, (0.235, -0.108, 0.020), 28):
            plane(p)
        x = -0.485
        rng = np.random.default_rng(12)
        tall = (0.262, 0.235, 0.285, 0.250, 0.222, 0.270, 0.240, 0.255, 0.215)
        for k, h in enumerate(tall):
            w = float(rng.uniform(0.010, 0.019))
            with at(p, (x, -0.178 + 0.012 * math.sin(k * 2.3), 0.0203), roll=0 if k < 7 else 7 + 3 * (k - 7)):
                dye = srgb(("#a8483a", "#3c6a7c", "#c09a48", "#5a7a56", "#7a4a62", "#d0c09a", "#2f4a6a", "#b86a3c", "#6a7a8a")[k], "paper")
                near, far = tall[k - 1] if k else 0.0, tall[k + 1] if k + 1 < len(tall) else 0.0
                book(p, w - 0.0008, h, 0.165, dye, "", top=True, left=0.0 if k > 6 else near, right=0.0 if k > 5 else far, bands=0)
                if k % 3 != 1:  # mended
                    for z0, z1 in ((0.0, 0.052), (h - 0.048, h)):
                        p.box((-0.0004, -0.0012, z0), (w - 0.0004, 0.014, z1), "cloth_plain", srgb(("#3a3430", "#6a5a44", "#8a7a5a")[k // 3 % 3], "cloth_plain"), skip="kbt" if z0 else "kb")
            x += w + (0.0 if k < 6 else 0.026 if k == 6 else 0.034)
        with at(p, (-0.055, -0.060, 0.0205), pitch=-13):  # the one that is asked for most, its face to the room
            w, h = 0.185, 0.185
            p.box((-w / 2, -0.0085, 0), (w / 2, 0.0, h), "paper", srgb("#2a3a5c", "paper"))
            with at(p, (0, 0, h / 2)):
                hang(p, "wares", "cover_child", w - 0.002, h - 0.002, -0.0090)
    with on(p, "N", BED[0] - 0.02, NORTH, 1.56):
        framed(p, "prints", "ducks", 0.42, 0.31, "walnut", (0.58, 0.50, 0.45, 0.1), 0.022, 0.035)


def plane(p: Mesh) -> None:
    """Two decks, whittled and painted red a long time ago: bare wood wherever a hand holds it. Nose to -x, on its wheels; a dowel for a pilot."""
    red, bare, cream = srgb("#96302a", "paint"), srgb("#a8804e", "paint"), srgb("#cbb98e", "paint")
    prof = [(-0.092, 0.013, 0.013, 0.046), (-0.088, 0.0165, 0.017, 0.046), (-0.060, 0.018, 0.0195, 0.047), (-0.015, 0.0175, 0.019, 0.048), (0.040, 0.012, 0.0145, 0.050), (0.090, 0.006, 0.010, 0.053), (0.105, 0.0035, 0.007, 0.054)]
    n = 12
    t = np.arange(n) / n * 2 * math.pi + math.pi / n
    ring = lambda x, a, b, z: np.c_[np.full(n, x), a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.75, z + b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.75]
    loops(p, [ring(*q) for q in prof], "paint", [bare, red, red, dim(red, 1.05), red, red, bare], cap=True, first=True)

    def wing(x: float, z: float, half: float, chord: float, thick: float, tip: Tint) -> None:
        u = np.array([-1, -0.985, -0.90, 0, 0.90, 0.985, 1.0])
        k = np.array([0.45, 0.72, 0.98, 1.0, 0.98, 0.72, 0.45])
        o = ((-0.5, 0.0), (-0.38, 0.5), (0.0, 0.62), (0.5, 0.08), (0.5, -0.08), (-0.38, -0.42))
        rings = [np.array([(x + a * chord * c, e * half, z + b * thick) for a, b in o]) for e, c in zip(u, k, strict=True)]
        loops(p, rings, "paint", [tip, tip, red, dim(red, 1.06), red, tip, tip], cap=True, first=True)
    wing(-0.044, 0.030, 0.118, 0.050, 0.0065, bare)
    wing(-0.050, 0.088, 0.126, 0.052, 0.0065, bare)
    for s in (-1, 1):
        for x in (-0.062, -0.030):
            p.tube([(x, s * 0.088, 0.032), (x - 0.005, s * 0.088, 0.087)], 0.0021, "wood_raw", 7, (0.80, 0.66, 0.46, 0), caps=False)
        p.tube([(-0.050, s * 0.014, 0.060), (-0.052, s * 0.022, 0.086)], 0.0018, "wood_raw", 6, (0.80, 0.66, 0.46, 0), caps=False)
        p.tube([(-0.058, s * 0.010, 0.034), (-0.062, s * 0.030, 0.0135)], 0.0021, "wood_raw", 6, (0.80, 0.66, 0.46, 0), caps=False)
        with aimed(p, (-0.062, s * 0.030, 0.0130), (0, s, 0)):
            p.lathe([(0.0004, 0.0), (0.0122, 0.0004), (0.0130, 0.0035), (0.0122, 0.007), (0.0004, 0.0080)], "paint", 14, tint=srgb("#2a2624"))
        p.box((0.080, s * 0.004, 0.0535), (0.104, s * 0.042, 0.0565), "paint", red) if s > 0 else p.box((0.080, -0.042, 0.0535), (0.104, -0.004, 0.0565), "paint", red)
    p.box((0.082, -0.0016, 0.056), (0.106, 0.0016, 0.084), "paint", cream)
    p.box((0.092, -0.003, 0.0), (0.100, 0.003, 0.0485), "wood_raw", (0.80, 0.66, 0.46, 0))
    with aimed(p, (-0.093, 0, 0.046), (-1, 0, 0)):
        p.lathe([(0.0060, 0.0), (0.0062, 0.005), (0.0035, 0.009), (0.0003, 0.010)], "wood_raw", 12, tint=(0.80, 0.66, 0.46, 0))
        for g in (0.6, 0.6 + math.pi):
            c, s = math.cos(g), math.sin(g)
            loft(p, [(0.003 * c, 0.003 * s, 0.004), (0.022 * c, 0.022 * s, 0.004), (0.040 * c, 0.040 * s, 0.004)], [0.0030, 0.0056, 0.0030], [0.0026, 0.0020, 0.0014], "paint", cream, up=(0.35 * s, -0.35 * c, 1), sides=8, fine=2)
    p.lathe([(0.0055, 0.064), (0.0055, 0.072), (0.0075, 0.077), (0.0070, 0.084), (0.0004, 0.087)], "wood_raw", 12, (0.008, 0, 0), (0.80, 0.66, 0.46, 0))


__all__ = ["eyes", "seat", "spare"]
