"""The Seventeen-Arch Bridge's carved railing, after photographs of the real one: a post, a bay between two posts, the ledge outside.

Metres, +x side of the bridge: deck toward -x, lake toward +x, y up with the deck at 0, z along the bridge.
One bay runs from post centre (z = 0) to post centre (z = BAY) and tiles exactly, whatever its seed. `whole` is a post,
the bay after it and the ledge in one skin with nothing buried; it starts at the post's near face, where the join is hidden.

    s = sculpt("bay", seed=1)          # pts (n, 3), quads (m, 4), snow (n,): 0 stone, 1 snow

To build what the page draws, baked/stone/rail_SEED.glb and .png (rail_SEED_near and _far, origin at the post's foot):
    blender -b --factory-startup -P rail.py -- SEED [SIZE] [SAMPLES] [OUT_DIR]
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lions"))
from clay import Array, Clay, blur, rotation, smooth  # noqa: E402

BAY = 150 / 63
RAIL_X = 3.42
FINE = BAY / 952                    # about 2.5 mm; a bay must be a whole number of cells
POST = 0.15                         # half width
SLAB = BAY / 2 - POST               # half length of the slab between two posts
STILE = SLAB - 0.105                # where the openings end
LEDGE, UNDER, TOP = 0.61, 0.862, 1.0
SILL_IN, SILL_OUT, SILL_Y = 3.238, 3.60, 0.13
LAMP_X, LIP_X = 3.78, 4.10
PIECE = 1 << 16                     # points worked on at once, so they stay in the cache
SHARED = 977                        # seed of everything that crosses from one bay into the next


@dataclass
class Sculpt:
    pts: Array
    quads: Array
    snow: Array


# Noise -----------------------------------------------------------------------------------------------------------------

@lru_cache(None)
def _tables(seed: int) -> tuple[Array, Array]:
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(256, 3))
    return rng.permutation(256).astype(np.int32), (g / np.linalg.norm(g, axis=1)[:, None]).astype(np.float32).T.copy()


@lru_cache(None)
def _layers(size: float, seed: int) -> tuple[int, Array]:
    """The number of noise cells in a bay, and a scramble for each: the same for all seeds close to the bay's ends."""
    n = max(4, round(BAY / size))
    i = np.arange(n + 1) % n
    seam = max(1, int(np.ceil(0.06 * n / BAY)))
    return n, np.where((i <= seam) | (i >= n - seam), _tables(SHARED)[0][i & 255], _tables(seed)[0][i & 255])


def grain(x: Array, y: Array, z: Array, size: float, seed: int, wrap: bool = True) -> Array:
    """Gradient noise, about -1..1, with features `size` across. With `wrap` it repeats every bay, and close to the ends of a bay it is the same for all seeds."""
    n, layer = _layers(size, seed)
    perm, grad = _tables(SHARED)
    z = np.asarray(z, np.float32) + np.float32(POST if wrap else 0)                       # the ends are at the post's near face
    p = [np.asarray(v, np.float32) / np.float32(s) for v, s in ((x, size), (y, size), (z, BAY / n if wrap else size))]
    i = [np.floor(v).astype(np.int32) for v in p]
    f = [v - k.astype(np.float32) for v, k in zip(p, i)]
    w = [v * v * v * (v * (v * 6 - 15) + 10) for v in f]
    iz = i[2] % n if wrap else None
    out = 0
    for c in range(2):
        hz = layer[iz + c] if wrap else _tables(seed)[0][(i[2] + c) & 255]
        for b in range(2):
            hy = perm[(hz + i[1] + b) & 255] + i[0]
            part = 0
            for a in range(2):
                k = perm[(hy + a) & 255]
                d = grad[0][k] * (f[0] - a) + grad[1][k] * (f[1] - b) + grad[2][k] * (f[2] - c)
                part = part + d * (w[0] if a else 1 - w[0])
            out = out + part * (w[1] if b else 1 - w[1]) * (w[2] if c else 1 - w[2])
    return out * np.float32(1.7)


# Small shape helpers ---------------------------------------------------------------------------------------------------

def smin(a: Array, b: Array, k: float) -> Array:
    e = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - e * e * k * 0.25


def smax(a: Array, b: Array, k: float) -> Array:
    return -smin(-a, -b, k)


def step(a: float, b: float, v: Array) -> Array:
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rect(u: Array, v: Array, a: float, b: float, notch: float = 0.0, r: float = 0.0) -> Array:
    """Distance to a rectangle, its corners rounded, or bitten out in a quarter circle as on Chinese panels."""
    qu, qv = np.abs(u) - (a - r), np.abs(v) - (b - r)
    d = np.hypot(np.maximum(qu, 0), np.maximum(qv, 0)) + np.minimum(np.maximum(qu, qv), 0) - r
    return np.maximum(d, notch - np.hypot(np.abs(u) - a, np.abs(v) - b)) if notch else d


def line(d: Array, at: float, w: float) -> Array:
    return np.exp(-(((d - at) / w) ** 2))


def curl(u: Array, v: Array, at: tuple[float, float], r: float, hand: float, spin: float) -> Array:
    """A carved spiral, 0..1 high, that fades out at its rim."""
    du, dv = u - at[0], v - at[1]
    rho, th = np.hypot(du, dv), np.arctan2(dv, du * hand)
    return (0.5 + 0.5 * np.cos(2 * np.pi * (rho / r * 1.7) - th + spin)) * step(r, r * 0.75, rho)


# The slab between two posts --------------------------------------------------------------------------------------------

def relief_in(y: Array, w: Array) -> Array:
    """Deck side of the solid panel: a line all round, then broad fields with bitten-out corners between narrow ones."""
    v = y - 0.372
    h = -0.0075 * line(rect(w, v, 0.985, 0.214, r=0.035), 0, 0.0050) - 0.0050 * line(rect(w, v, 0.962, 0.189, notch=0.022), 0, 0.0044)
    for at, half in ((0.0, 0.030), (0.90, 0.030), (0.4675, 0.385)):
        d = rect(np.abs(w) - at, v, half, 0.150, notch=0.026 if half > 0.1 else 0.013)
        h += -0.0080 * line(d, 0, 0.0052) + 0.0045 * line(d, -0.0120, 0.0056)
        if half > 0.1:
            h += -0.0060 * line(d, -0.029, 0.0046) - 0.0070 * step(-0.029, -0.039, d)
    return h


def relief_out(y: Array, w: Array) -> Array:
    """Lake side: one long field inside lines that echo one another."""
    v = y - 0.372
    h = np.float32(0)
    for a, b, deep in ((0.985, 0.214, 0.0050), (0.955, 0.188, 0.0048), (0.915, 0.154, 0.0055)):
        h = h - deep * line(rect(w, v, a, b, notch=0.024 if b < 0.2 else 0.0, r=0.0 if b < 0.2 else 0.03), 0, 0.0042)
    d = rect(w, v, 0.915, 0.154, notch=0.024)
    return h + 0.0028 * line(d, -0.011, 0.005) - 0.0040 * step(-0.018, -0.028, d)


VASE = smooth([(0.590, 0.083, 0), (0.614, 0.084, 0), (0.626, 0.080, 0), (0.631, 0.070, 0), (0.645, 0.062, 0), (0.668, 0.059, 0), (0.686, 0.071, 0), (0.704, 0.092, 0),
               (0.722, 0.109, 0), (0.740, 0.113, 0), (0.754, 0.104, 0), (0.764, 0.084, 0), (0.770, 0.074, 0), (0.776, 0.074, 0)], 90)


def vase(x: Array, y: Array, w: Array) -> Array:
    """Bottle, pinched neck, and the bowl that spreads under the handrail."""
    r = np.interp(y, VASE[:, 0], VASE[:, 1]).astype(np.float32)
    d = np.maximum((np.hypot(x, w) - r) * 0.75, y - 0.778)
    t = np.clip((y - 0.768) / 0.095, 0, 1)
    swell = np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1)).astype(np.float32)
    a, b = 0.070 + 0.044 * swell, 0.078 + 0.102 * swell
    rho = (np.abs(x / a) ** 2.6 + np.abs(w / b) ** 2.6) ** (1 / 2.6)
    bowl = np.maximum((rho - 1) * a * 0.8, np.maximum(0.768 - y, y - 0.93))
    return smin(d, bowl, 0.004)


LOBES = ((0.132, 0.872, 0.036), (0.098, 0.836, 0.036), (0.052, 0.811, 0.037))


def leaf(y: Array, w: Array) -> tuple[Array, Array]:
    """The cloud-edged leaf that hangs over each face of the bowl: its outline, and the height of its carving."""
    q = np.abs(w)
    s = np.maximum(q - 0.132 + np.clip(0.872 - y, 0, 1) * 0.95, 0.815 - y)              # the body the lobes sit on
    for cu, cv, r in LOBES:
        s = np.minimum(s, np.hypot(q - cu, y - cv) - r)
    tip = np.hypot(q + 0.030, y - 0.820) - 0.062                                         # two arcs meet in a point
    s = np.minimum(s, tip)
    s = np.maximum(s, y - 0.945)
    h = 0.0045 * line(s, -0.0055, 0.0045) - 0.0050 * line(s, -0.0145, 0.0036)
    for i, (cu, cv, r) in enumerate(LOBES[:2]):
        c = curl(q, y, (cu - 0.004, cv + 0.004), r * 0.72, 1.0, 1.1 + i)
        h += 0.0085 * (c - 0.45) * (np.hypot(q - cu, y - cv) < r * 0.72)
    fan = np.arctan2(w, 0.985 - y)                                                        # veins run down from behind the rail
    inner = step(-0.017, -0.024, s) * step(0.092, 0.07, q)
    h += -0.0048 * inner * np.exp(-(((np.abs(((fan / 0.17) + 0.5) % 1 - 0.5)) / 0.16) ** 2)) * step(0.93, 0.89, y)
    return s, 1.6 * h                                                                     # cut deep: weather takes a third of it


def rail_section(x: Array, y: Array) -> Array:
    """The handrail across: a broad round band between two narrower ones, flat below."""
    q = np.abs(x)
    a = np.hypot(q / 0.092, (y - 0.928) / 0.072)
    top = (a - 1) * 0.072
    side = np.hypot(q - 0.0815, y - 0.9115) - 0.0525
    d = np.minimum(top, side)
    d = np.minimum(d, np.maximum(q - 0.085, np.abs(y - 0.90) - 0.04)) + 0.0035 * np.exp(-((top - side) / 0.007) ** 2) * (y > 0.94)
    return np.maximum(d, UNDER - y)


def stile_section(x: Array, y: Array) -> Array:
    """The slab's end: the rail's outline without its bands, and straight sides below."""
    half = 0.122 + 0.010 * step(0.84, 0.90, y)
    arch = (np.hypot(x / 0.132, np.maximum(y - 0.905, 0) / 0.0945) - 1) * 0.0945
    return np.where(y > 0.905, arch, np.abs(x) - half)


def slab(x: Array, y: Array, z: Array) -> Array:
    """x is measured from the middle of the rail, z from the middle of the bay."""
    q, w = np.abs(x), np.abs(z)
    face = np.where(x < 0, relief_in(y, z), relief_out(y, z)).astype(np.float32)
    panel = smax(q - 0.114 - face, y - LEDGE, 0.010)
    section = stile_section(x, y)
    # Openings have soft corners, so the stile spreads a little where it meets rail and ledge.
    fillet = 0.028 * (np.clip(1 - (UNDER - y) / 0.028, 0, 1) ** 2 + np.clip(1 - (y - LEDGE) / 0.02, 0, 1) ** 2 * 0.6) * (y < UNDER + 0.01)
    stile = smax(section, STILE - fillet - w, 0.007)
    rail = np.maximum(rail_section(x, y), w - STILE - 0.02)
    band = np.maximum(np.maximum(q - 0.086, np.abs(y - 0.858) - 0.016), w - STILE - 0.02)
    d = np.minimum(smin(panel, stile, 0.004), smin(rail, band, 0.003))
    for at in (0.0, STILE - 0.018):
        v = w - at if at else z
        d = smin(d, vase(x, y, v), 0.005)
        s, h = leaf(y, v)
        skin = 0.1335 - 0.017 * step(0.90, 0.80, y) + 0.005 * step(0.012, 0.0, -s) + h
        d = smin(d, smax(np.maximum(s, q - skin), 0.075 - q, 0.012), 0.003)
    return np.maximum(np.maximum(d, w - SLAB - 0.012), 0.10 - y)


def joints(z: Array, seed: int, n: int, wide: float, least: float) -> tuple[Array, Array]:
    """Distance to the nearest of `n` cuts a bay (one always at the bay's end), and which block z is in."""
    rng = np.random.default_rng(seed)
    cuts = np.linspace(0, BAY, n + 1)
    cuts[1:-1] += rng.uniform(-1, 1, n - 1) * least
    at = (z + POST) % BAY
    d = np.min([np.abs(at - c) for c in cuts], 0) - wide / 2
    return d, np.clip(np.searchsorted(cuts, at, side="right") - 1, 0, n - 1)


def slot(d: Array, cut: Array, deep: float = 0.03) -> Array:
    """Saw a joint into a shape, `deep` in from its surface."""
    return smax(d, np.minimum(-cut, d + deep), 0.006)


def sill(x: Array, y: Array, z: Array, seed: int, foot: float = -0.056) -> Array:
    cut, block = joints(z, seed + 40, 2, 0.0035, 0.22)
    lift = np.random.default_rng(seed + 41).uniform(-0.003, 0.003, 2)[block] * step(0.02, 0.12, cut)
    out = np.random.default_rng(seed + 42).uniform(-0.003, 0.003, 2)[block] * step(0.02, 0.12, cut)
    d = smax(np.maximum(SILL_IN + out - x, x - SILL_OUT), y - SILL_Y - lift, 0.016)
    return np.maximum(slot(d, cut), foot - y)


# Post and ledge --------------------------------------------------------------------------------------------------------

def post(x: Array, y: Array, z: Array) -> Array:
    """x and z from the post's middle."""
    ax, az = np.abs(x), np.abs(z)
    side = ax > az
    u = np.where(side, z, x)
    wide = POST - 0.0055 * step(0.985, 1.03, y) - 0.0045 * line(y, 0.968, 0.0042)
    # Faces toward deck and lake: two lines, one in the other, with a cusped head.
    def head(a: float, top: float, low: float) -> Array:
        v = y - (top + low) / 2
        d = rect(u, v, a, (top - low) / 2, notch=0.020)
        crown = np.maximum(np.hypot(np.abs(u) + a * 0.36, y - (top - 0.012)) - a * 0.95, top - 0.03 - y)
        return np.where(y > low + 0.05, np.minimum(d, crown), d)
    outer, inner = head(0.098, 0.850, 0.185), head(0.070, 0.815, 0.215)
    carve = 0.0058 * line(outer, 0, 0.0043) + 0.0045 * line(inner, 0, 0.0040) - 0.0025 * line(outer, -0.012, 0.0055)
    # Faces toward the rail: a shallow bed cut for the slab.
    bed = stile_section(u * 0.985, np.minimum(y - 0.006, 1.2)) - 0.009
    dig = 0.011 * step(0.0, -0.003, bed)
    wide = wide - np.where(side, carve, dig)
    # The arris is a small round moulding between two fine lines.
    arris = 0.0040 * line(np.minimum(ax, az), POST - 0.017, 0.0032) * step(0.955, 0.945, y) * side
    d = np.maximum(ax - np.where(side, wide, POST - 0.0055 * step(0.985, 1.03, y) - 0.0045 * line(y, 0.968, 0.0042)) + arris,
                   az - np.where(side, POST - 0.0055 * step(0.985, 1.03, y) - 0.0045 * line(y, 0.968, 0.0042), wide))
    corner = (ax + az - (2 * POST - 0.013)) * 0.7071
    return smax(np.maximum(smax(d, corner, 0.006), y - 1.03), -0.05 - y, 0.004)


LIP = smooth([(-0.330, 3.965, 0), (-0.305, 3.968, 0), (-0.300, 3.985, 0), (-0.280, 3.990, 0), (-0.255, 4.000, 0), (-0.225, 4.022, 0), (-0.200, 4.052, 0), (-0.178, 4.072, 0), (-0.160, 4.076, 0)], 60)


def cornice(x: Array, y: Array, z: Array, seed: int) -> Array:
    cut, block = joints(z, seed + 50, 3, 0.004, 0.16)
    rng = np.random.default_rng(seed + 51)
    calm = step(0.02, 0.14, cut)
    lift, out = (rng.uniform(-0.004, 0.004, 3)[block] * calm for _ in range(2))
    lip = smax(np.maximum(x - LIP_X - out, 3.585 - x), y - lift + 0.02 * (x - 3.6) / 0.5, 0.012)
    lip = np.maximum(slot(lip, cut), -0.150 - y)
    cut2, _ = joints(z + 0.41, seed + 52, 3, 0.004, 0.16)
    low = np.maximum(np.maximum((x - np.interp(y, LIP[:, 0], LIP[:, 1]).astype(np.float32)) * 0.8, y + 0.148), np.maximum(-0.325 - y, 3.585 - x))
    low = slot(low, cut2)
    return np.minimum(lip, low)


def tray(x: Array, y: Array, z: Array) -> Array:
    """The lamp's housing: a slim metal channel on small feet. The glowing strip itself is not part of it."""
    u = np.abs(x - LAMP_X)
    d = np.maximum(np.maximum(u - 0.030, y - 0.015), -0.03 - y)
    d = np.maximum(d, -np.maximum(u - 0.0225, 0.004 - y))
    return np.minimum(d, np.maximum(np.maximum(u - 0.046, y - 0.006), np.abs(z % (BAY / 4) - BAY / 8) - 0.02))


# Wear ------------------------------------------------------------------------------------------------------------------

def chips(c: Clay, part: str, seed: int) -> None:
    """Pieces knocked off the long edges."""
    if part == "whole":
        for each in ("bay", "cornice", "post"):
            chips(c, each, seed)
        return
    rng = np.random.default_rng(seed + 7)
    # Edge: x, y, how many, largest size; each runs along z.
    edges = {"bay": [(SILL_IN, SILL_Y, 11, 0.032), (SILL_OUT, SILL_Y, 7, 0.028), (RAIL_X - 0.114, LEDGE, 7, 0.022), (RAIL_X + 0.114, LEDGE, 9, 0.022),
                     (RAIL_X - 0.13, 0.895, 4, 0.016), (RAIL_X + 0.13, 0.895, 4, 0.016), (RAIL_X - 0.114, SILL_Y + 0.004, 4, 0.016)],
             "cornice": [(LIP_X, -0.010, 13, 0.045), (LIP_X, -0.150, 9, 0.035), (4.072, -0.165, 5, 0.02)], "post": []}[part]
    for x, y, n, big in edges:
        for z in rng.uniform(0.2, BAY - 0.2, n):
            r = big * rng.uniform(0.3, 1) ** 1.5 * np.array([rng.uniform(0.3, 0.5), rng.uniform(0.35, 0.7), rng.uniform(0.7, 1.7)])
            out = np.sign(x - (RAIL_X if part == "bay" else 3.8))
            up = 1 if y > -0.1 else -1
            c.blob((x + out * r[0] * 0.35, y + up * r[1] * 0.35, z), r, rotation(*rng.uniform(-28, 28, 3)), 0.0, "carve")
    if part == "post":
        for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            for y in rng.uniform(0.16, 1.0, 5):
                r = 0.026 * rng.uniform(0.3, 1) ** 1.5 * np.array([0.5, rng.uniform(0.8, 1.8), 0.5])
                e = POST - 0.006 + 0.3 * r[0]
                c.blob((RAIL_X + sx * e, y, sz * e), r, rotation(*rng.uniform(-28, 28, 3)), 0.0, "carve")


def weather(f: Array, ax: list[Array], h: float, part: str, seed: int) -> Array:
    """Softened edges, uneven faces, pits. Only the cells near the surface are worked on."""
    f = blur(f, max(1, round((0.0024 / h) ** 2 * 2)))
    coarse = np.clip(f[::2, ::2, ::2], -0.03, 0.03)
    bump = blur(coarse, max(2, round((0.007 / (2 * h)) ** 2 * 2))) - coarse              # above 0 along outward edges
    near = np.nonzero(np.abs(f) < 0.018)
    move = np.zeros(len(near[0]), np.float32)
    axes = [a.ravel() for a in ax]
    for k in range(0, len(move), PIECE):
        i = [v[k:k + PIECE] for v in near]
        edge = np.clip(bump[tuple(np.minimum((v + 1) // 2, n - 1) for v, n in zip(i, bump.shape))], 0, 0.01)
        move[k:k + PIECE] = _wear(*(a[v] for a, v in zip(axes, i)), edge, part, seed)
    f[near] += move
    return f


def _wear(x: Array, y: Array, z: Array, edge: Array, part: str, seed: int) -> Array:
    """How much stone is gone at each point."""
    g = lambda size, k: grain(x, y, z, size, seed * 31 + k, part != "post")
    rough = np.clip(0.45 + 0.9 * g(0.31, 1), 0, 1)                                       # some stretches have weathered worse than others
    fine, mid, broad = g(0.0095, 2), g(0.024, 3), g(0.06, 7)
    sore = np.clip(0.35 + 1.3 * g(0.10, 10) + 0.5 * broad, 0, 1)                             # pits come in patches
    pits = np.clip(fine * 0.6 + mid * 0.5 - 0.40 + 0.17 * sore, 0, 1)
    holes = np.clip(g(0.017, 4) - 0.50, 0, 1) * np.clip(g(0.12, 5) + 0.15, 0, 1)
    move = 0.0013 * g(0.19, 6) + 0.0006 * broad + (0.0002 + 0.0004 * rough) * mid + (0.0002 + 0.0006 * sore) * fine
    move += (0.0035 + 0.0045 * rough) * pits + 0.013 * holes
    move += edge * (0.15 + 1.6 * np.clip(broad + 0.5 * mid - 0.12, 0, 1) + 0.5 * np.clip(mid, 0, 1))
    if part != "post":
        # Hair cracks right through a slab.
        rng = np.random.default_rng(seed + 90)
        for at in rng.uniform(0.35, BAY - 0.35, 1 + seed % 2):
            path = at + rng.uniform(-0.35, 0.35) * (y - 0.4) + 0.022 * g(0.16, 9) + 0.005 * mid
            move = move + 0.0042 * np.exp(-(((z - path) / 0.0022) ** 2)) * np.where(x < SILL_OUT + 0.004, y > SILL_Y, part == "cornice")
    return move


# Snow ------------------------------------------------------------------------------------------------------------------

def snow(x: Array, y: Array, z: Array, part: str, seed: int) -> Array:
    """What has settled: a field of its own, above everything that faces the sky or lies sheltered from the wind."""
    n = lambda size, k, sx=1.0: grain(x * sx, np.float32(0.37), z, size, seed * 17 + 300 + k)
    along = lambda size, k: grain(np.float32(0.21), np.float32(0.37), z, size, seed * 17 + 300 + k)
    swell, lumps, crumbs = n(0.34, 1, 0.5), n(0.085, 2), n(0.024, 3)
    skin = 0.0085 * swell + 0.0036 * lumps + 0.0013 * crumbs
    zc = z % BAY - BAY / 2
    w = np.abs(zc)

    def bank(top: Array, sides: list[Array], base: Array | float, soft: float) -> Array:
        d = y - top
        for s in sides:
            d = smax(d, s, soft)
        return smax(d, base - y, 0.008)

    if part == "whole":
        return np.minimum(snow(x, y, z, "bay", seed), snow(x, y, z, "cornice", seed))
    if part == "bay":
        u = x - RAIL_X
        cap = _loaf(u, y, zc, along, lambda size, k: grain(x, y, z, size, seed * 17 + 300 + k), seed)
        # Between the vases, sheltered by the rail.
        foot = np.minimum(np.hypot(u, zc), np.hypot(u, w - STILE + 0.018)) - 0.08
        lay = LEDGE + 0.024 + 0.7 * skin + 0.020 * np.exp(-np.maximum(foot, 0) / 0.035) + 0.012 * np.exp(-np.maximum(STILE - w, 0) / 0.05) + 0.010 * u / 0.11
        ledge = bank(lay, [np.abs(u) - 0.113 - 0.004 * n(0.05, 10), w - STILE - 0.02], LEDGE - 0.012, 0.022)
        # On the sill, banked against the slab, and the drift that leans on the sill from the deck.
        reach = np.clip((x - 3.02) / (SILL_IN - 3.02), 0, 1)
        drift = -0.030 + (0.105 + 0.030 * along(0.7, 11) + 0.016 * along(0.23, 12)) * reach ** 1.7 + 0.5 * skin * reach
        shelf = SILL_Y + 0.020 + 0.7 * skin + 0.026 * np.clip((x - SILL_IN) / 0.066, 0, 1) ** 1.5 + 0.006 * along(0.3, 13)
        inner = np.minimum(bank(shelf, [SILL_IN - 0.005 - x + 0.004 * n(0.04, 14), x - 3.36], SILL_Y - 0.012, 0.020), np.maximum(y - drift, x - 3.30) * 0.85)
        back = bank(SILL_Y + 0.016 + 0.6 * skin + 0.02 * np.clip((SILL_OUT - x) / 0.066, 0, 1), [x - SILL_OUT - 0.002, 3.48 - x], SILL_Y - 0.012, 0.016)
        return np.minimum(np.minimum(cap, ledge), np.minimum(inner, back))
    # On the ledge: melted back from the lamp, banked against the sill, a soft lip over the drop.
    gap = 0.052 + 0.012 * along(0.16, 15) + 0.006 * n(0.04, 16)
    top = 0.032 + skin + 0.030 * np.exp(-np.maximum(x - 3.60, 0) / 0.045) - 0.010 * step(3.98, 4.10, x)
    sheet = bank(top, [x - LIP_X - 0.006 - 0.006 * along(0.12, 17), 3.55 - x], -0.026 + 0.006 * n(0.05, 18), 0.030)
    return smax(sheet, gap - np.abs(x - LAMP_X), 0.030)


@dataclass
class Cap:
    """How the snow lies on one handrail, and what has happened to it since it fell. Places are metres along the bay from its middle."""
    deep: float                                      # over the crown
    lean: float                                      # which way the wind has driven it, and how far: below 0 toward the deck
    swept: tuple[tuple[float, float], ...] = ()      # where a hand went across: middle and width
    bites: tuple[tuple[float, float, float], ...] = ()          # fallen out of an edge: place, side and size
    slid: tuple[float, float] | None = None          # a stretch whose deck side has let go, from and to
    slumps: int = 1                                  # tongues that have crept down over the edge


# Two have come through whole. The bridge stands them so that most lean with the wind on either side: see bays.ts.
CAPS = {1: Cap(0.066, -0.9, slumps=2), 2: Cap(0.058, -0.6, swept=((0.19, 0.13),)), 3: Cap(0.042, 0.8, bites=((-0.36, -1, 1.0), (0.55, 1, 0.8)), slumps=0),
        4: Cap(0.074, 0.7, slumps=1), 5: Cap(0.060, -1.0, slid=(0.02, 0.44)), 6: Cap(0.050, 0.6, swept=((-0.28, 0.24),), bites=((0.47, -1, 0.75),), slumps=1)}


def crown(u: Array) -> Array:
    """Height of the bare handrail, `u` from its middle."""
    q = np.abs(u)
    return np.maximum(0.928 + 0.072 * np.sqrt(np.clip(1 - (q / 0.092) ** 2, 0, 1)), 0.9115 + np.sqrt(np.clip(0.0525 ** 2 - (q - 0.0815) ** 2, 0, 1)))


def _loaf(u: Array, y: Array, z: Array, along: Callable[[float, int], Array], g: Callable[[float, int], Array], seed: int) -> Array:
    """Snow on the handrail stands like a loaf the wind has pushed at: a crest that wanders, full on one side and scoured on the other, its
    lower edge clear of the stone. Where some has gone the walls have crumbled: nothing about it is straight. z is from the bay's middle."""
    c, rng = CAPS.get(seed, CAPS[1]), np.random.default_rng(seed + 60)
    # Slow swells of a centimetre or three. The wind blows toward +z: a short drift behind the first post, a longer hollow scoured before the next.
    deep = c.deep + 0.024 * along(0.46, 4) + 0.015 * along(0.25, 5) + 0.004 * grain(u, np.float32(0.37), z, 0.11, seed * 17 + 321)
    deep = deep * (1 - 0.60 * np.exp(-np.maximum(SLAB + z, 0) / 0.07) - 0.62 * np.exp(-np.maximum(SLAB - z, 0) / 0.21)) + 0.010 * np.exp(-(((z + SLAB - 0.17) / 0.09) ** 2))
    deep = np.clip(deep, 0.012, 0.112)
    half, base = 0.116 + 0.009 * along(0.37, 6) + 0.005 * along(0.11, 7) + 0.003 * along(0.045, 26), 0.943 + 0.006 * along(0.16, 9) + 0.004 * along(0.06, 27) + 0.030 * np.clip(g(0.075, 28) + 0.4 * g(0.03, 29) - 0.25, 0, 0.6)
    # The two edges have worn back each in its own way.
    half = half + 0.011 * grain(np.where(u < 0, np.float32(0.21), np.float32(0.83)), np.float32(0.61), z, 0.19, seed * 17 + 330)
    for _ in range(c.slumps):
        at, wide, side = rng.uniform(-0.75, 0.75), rng.uniform(0.05, 0.12), rng.choice((-1, -1, 1))
        bulge = np.exp(-(((z - at + 0.03 * g(0.12, 33)) / wide) ** 2)) * step(-0.02, 0.05, u * side)
        half, base = half + 0.013 * bulge, base - 0.026 * bulge
    blown = c.lean * np.clip(0.75 + 0.8 * along(0.52, 8), 0.1, 1.4)
    high = (1.0 + deep - base) * (1 + 0.20 * blown * np.clip(u / 0.12, -1, 1))
    up = np.clip((y - base) / high, 0, 1)
    v = u - 0.034 * blown * up                                                # the crest is carried over, the foot stays on the stone
    lee = step(-0.02, 0.02, u * np.sign(c.lean))
    power = 2.05 + 0.5 * lee
    rho = ((np.abs(v) / (half + 0.006 * lee)) ** power + (np.maximum(y - base, 0) / high) ** power) ** (1 / power)
    d = (rho - 1) * np.minimum(high, half) * 0.85 + 0.0014 * g(0.03, 22)
    d = smax(d, base + 0.003 * g(0.04, 19) - y, 0.005)
    d = np.maximum(d, np.abs(z) - SLAB - 0.012)
    stone = rail_section(u, y)
    if not (c.swept or c.bites or c.slid):
        return d
    # Every break is pushed out of shape by noise from hand's width to crumb, and its rim has slumped.
    warp = 0.030 * g(0.150, 25) + 0.017 * g(0.070, 34) + 0.008 * g(0.032, 35) + 0.0035 * g(0.016, 20)
    left = np.clip(0.0025 + 0.009 * g(0.075, 23) + 0.005 * g(0.025, 31), -0.01, 0.014)          # a skin frozen to the stone, in patches
    gone, spots = np.full(np.broadcast_shapes(u.shape, y.shape, z.shape), 1, np.float32), []
    for at, long in c.swept:
        # Wider at the top, where more has fallen in, and toward the deck, where the hand came from.
        gone = smin(gone, np.abs(z - at + 0.25 * u + 0.030 * g(0.09, 37)) - long / 2 - 1.3 * (y - 0.965) - 0.8 * np.maximum(y - 1.02, 0) + 0.45 * u + 0.022 * g(0.055, 38), 0.03)
        spots += [(at + rng.normal() * long * 0.45, rng.uniform(-0.10, 0.11)) for _ in range(int(7 + 50 * long))]
    for at, side, big in c.bites:
        q = np.sqrt(((u - side * 0.135) / 0.075) ** 2 + ((y - 1.0) / 0.085) ** 2 + ((z - at) / 0.085) ** 2)
        gone = smin(gone, (q - big) * 0.075, 0.02)
        spots += [(at + rng.normal() * 0.06, side * rng.uniform(0.07, 0.115)) for _ in range(7)]
    if c.slid:
        a, b = c.slid
        ends = np.maximum(a - z, z - b)
        gone = smin(gone, smax(0.030 + u + 0.55 * (y - 1.0) + 0.020 * along(0.23, 24), ends, 0.08), 0.02)
        spots += [(rng.uniform(a, b), rng.uniform(-0.115, -0.03)) for _ in range(16)]
    d = smax(d, -np.maximum(gone + warp, left - stone), 0.026 if c.swept else 0.016)
    # Crumbs where it broke.
    for at, w in spots:
        r = 0.006 + 0.010 * rng.uniform() ** 2.5
        d = np.minimum(d, np.sqrt((u - w) ** 2 + ((y - crown(np.float32(w)) - 0.35 * r) * 1.15) ** 2 + (z - at) ** 2) - r + 0.006 * g(0.022, 36))
    return d


def _crumble(x: Array, y: Array, z: Array, up: Array, seed: int) -> Array:
    """Snow is grains and clots, not a skin: soft where it fell, rough where it has broken. `up` is 1 on a level surface."""
    g = lambda size, k: grain(x, y, z, size, seed * 13 + 700 + k)
    raw = 1 - step(0.45, 0.85, up)
    d = (0.0008 + 0.0014 * raw) * g(0.030, 1) + (0.0004 + 0.0007 * np.clip(g(0.11, 2) + 0.2, 0, 1) + 0.0010 * raw) * g(0.0105, 3)
    return d + raw * 0.007 * np.clip(g(0.018, 4) - 0.35, 0, 1)


def _dust(pts: Array, quads: Array, flag: Array, seed: int) -> Array:
    """A thin powdering, too thin to have a shape, on stone that looks up; ragged where the deeper snow ends."""
    a, b, c = (pts[quads[:, i]] for i in (0, 1, 2))
    n = np.cross(b - a, c - a)
    up = np.zeros(len(pts))
    size = np.zeros(len(pts))
    for i in range(4):
        up += np.bincount(quads[:, i], n[:, 1], len(pts))
        size += np.bincount(quads[:, i], np.linalg.norm(n, axis=1), len(pts))
    up = up / np.maximum(size, 1e-12)
    x, y, z = pts.T
    g = lambda s, k: grain(x, y, z, s, seed * 13 + 800 + k)
    # How likely, not where: the page breaks it up by the grain of the snow.
    cover = step(0.30, 0.95, up) * np.clip(0.60 + 0.35 * g(0.13, 1) + 0.25 * g(0.045, 2), 0, 1)
    warm = np.where(x > 3.61, step(0.035, 0.07, np.abs(x - LAMP_X)), 1.0)             # none on the lamp or just beside it
    warm = np.where((y > 1.0) & (np.abs(z) < 0.17) & (np.abs(x - RAIL_X) < 0.17), 0.0, warm)      # nor on the post's rim: the lion's seat keeps it off
    return np.maximum(flag, (0.62 * cover * warm).astype(np.float32))


# Assembly --------------------------------------------------------------------------------------------------------------

BOX = {"post": ((3.25, -0.062, -0.17), (3.59, 1.045, 0.17)), "bay": ((3.02, -0.06, 0.0), (3.625, 1.125, BAY)), "cornice": ((3.575, -0.34, 0.0), (4.135, 0.085, BAY)),
       "whole": ((3.02, -0.34, 0.0), (4.135, 1.125, BAY))}


def _nets(f: Array, first: tuple[int, int, int], full: tuple[int, ...]) -> tuple[Array, Array, Array]:
    """Surface nets on a slice: cell numbers in the whole grid, vertices in grid units, quads of cell numbers."""
    s = f < 0
    n = [d - 1 for d in f.shape]
    code = s[:-1, :-1, :-1].astype(np.uint8)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in corners[1:]:
        code = code + s[i:n[0] + i, j:n[1] + j, k:n[2] + k]
    cell = np.argwhere((code > 0) & (code < 8))
    v = np.stack([f[tuple((cell + c).T)] for c in corners], 1)
    total, hits = np.zeros((len(cell), 3), np.float32), np.zeros(len(cell), np.float32)
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") != 1:
                continue
            cross = (v[:, a] < 0) != (v[:, b] < 0)
            t = np.where(cross, v[:, a] / np.where(cross, v[:, a] - v[:, b], 1), 0)
            total += (np.array(corners[a], np.float32) + t[:, None] * np.float32(np.subtract(corners[b], corners[a]))) * cross[:, None]
            hits += cross
    number = lambda c: ((c[:, 0] + first[0]).astype(np.int64) * full[1] + c[:, 1] + first[1]) * full[2] + c[:, 2] + first[2] + full[2] // 4
    quads = []
    for ax in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        e = np.argwhere(s[tuple(lo)] != s[tuple(hi)])
        u, w = (ax + 1) % 3, (ax + 2) % 3
        e = e[(e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < n[u]) & (e[:, w] < n[w])]
        if ax == 2:
            e = e[e[:, 2] > 0]                      # the slice before owns these
        q = []
        for du, dw in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = e.copy()
            c[:, u] -= du
            c[:, w] -= dw
            q.append(number(c))
        q = np.stack(q, 1)
        flip = ~s[tuple(e.T)]
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    return number(cell), cell + total / hits[:, None] + np.array(first), np.vstack(quads)


def _fill(fn: Callable[..., Array], ax: list[Array], h: float, band: float) -> Array:
    """The field on the whole grid, exact only within `band` of the surface: a coarse look first says which bricks matter."""
    shape = [a.size for a in ax]
    ax = [a.ravel() for a in ax]
    view = lambda p: [p[0][:, None, None], p[1][None, :, None], p[2][None, None, :]]
    look = [np.append(a[::4], a[-1]) for a in ax]
    rough = np.broadcast_to(fn(*view(look)), [len(a) for a in look])
    out = np.empty(shape, np.float32)
    far = band + 4.5 * h
    for i in range(0, shape[0], 32):
        for j in range(0, shape[1], 32):
            for k in range(0, shape[2], 32):
                near = rough[i // 4:i // 4 + 10, j // 4:j // 4 + 10, k // 4:k // 4 + 10]
                w = (slice(i, i + 32), slice(j, j + 32), slice(k, k + 32))
                least = np.abs(near).min()
                out[w] = near.flat[0] if least > far and (near.min() > 0 or near.max() < 0) else fn(*view([a[v] for a, v in zip(ax, w)]))
    return out


def _whole_pieces(count: int, quads: Array, pts: Array, least: float = 0.06) -> Array:
    """Which vertices belong to something at least that large: wear and crumbling leave specks in the air and bubbles in the stone."""
    a, b = np.concatenate([quads[:, :2], quads[:, 1:3], quads[:, 2:4]]).T
    root = np.arange(count)
    while True:
        ra, rb = root[a], root[b]
        apart = ra != rb
        if not apart.any():
            break
        a, b, ra, rb = a[apart], b[apart], ra[apart], rb[apart]
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            up = root[root]
            if np.array_equal(up, root):
                break
            root = up
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, root, pts)
    np.maximum.at(hi, root, pts)
    return ((hi - lo).max(1) > least)[root]


def _slice(part: str, seed: int, h: float, shape: tuple[int, ...], a: int, b: int, snowy: bool, soft: int) -> tuple[Array, ...]:
    """Sculpt the grid's planes a - 1 .. b along z; planes a .. b - 1 are the slice's own."""
    pad = 14
    lo = np.array(BOX[part][0])
    c = Clay((0, 0, 0), (h, h, h), h)
    c.lo = lo + np.array([0, 0, (a - 1 - pad) * h])
    c.shape = (shape[0], shape[1], b - a + 2 + 2 * pad)
    ax = c.axes()
    make: dict[str, Callable[..., Array]] = {
        "post": lambda x, y, z: post(x - np.float32(RAIL_X), y, z),
        "bay": lambda x, y, z: smin(slab(x - np.float32(RAIL_X), y, z % np.float32(BAY) - np.float32(BAY / 2)), sill(x, y, z, seed, -1 if part == "whole" else -0.056), 0.003),
        "cornice": lambda x, y, z: cornice(x, y, z, seed)}
    make["whole"] = lambda x, y, z: np.minimum(np.minimum(make["bay"](x, y, z), make["cornice"](x, y, z)), make["post"](x, y, (z + np.float32(BAY / 2)) % np.float32(BAY) - np.float32(BAY / 2)))
    c.f = _fill(make[part], ax, h, 0.022)
    chips(c, part, seed)
    edge = 4                                 # planes kept at each end until the last blur, so neighbouring slices agree to the bit
    keep = slice(pad - edge, edge - pad)
    f = weather(c.f, ax, h, part, seed)[:, :, keep]
    if part in ("cornice", "whole"):
        f = np.minimum(f, _fill(tray, [*ax[:2], ax[2][:, :, keep]], h, 0.0))
    both = f
    if snowy and part != "post":
        s = blur(_fill(lambda x, y, z: snow(x, y, z, part, seed), ax, h, 0.012), 1)[:, :, keep]
        near = np.nonzero(np.abs(s) < 0.016)
        whole = s.copy()
        flat = [a.ravel() for a in ax[:2]] + [ax[2].ravel()[keep]]
        for k in range(0, len(near[0]), PIECE):
            i = tuple(v[k:k + PIECE] for v in near)
            slope = []
            for d in range(3):
                lo_, hi_ = list(i), list(i)
                lo_[d], hi_[d] = np.maximum(i[d] - 1, 0), np.minimum(i[d] + 1, s.shape[d] - 1)
                slope.append((whole[tuple(hi_)] - whole[tuple(lo_)]) / ((hi_[d] - lo_[d]) * np.float32(h)))
            steep = np.maximum(np.sqrt(slope[0] ** 2 + slope[1] ** 2 + slope[2] ** 2), 0.5)
            s[i] += _crumble(*(a[v] for a, v in zip(flat, i)), slope[1] / steep, seed) * np.minimum(steep, 4)
        both = np.minimum(f, s)
    if soft:
        both = blur(both, soft)
    f, both = f[:, :, edge:-edge], both[:, :, edge:-edge]
    ids, pts, quads = _nets(both, (0, 0, a - 1), (shape[0], shape[1], shape[2] * 2))       # room for a span that runs past the bay
    i = tuple(np.clip(np.round(pts - [0, 0, a - 1]).astype(int), 0, np.array(f.shape) - 1).T)
    return ids, pts, quads, np.clip((f[i] - both[i]) / (0.6 * h), 0, 1).astype(np.float32)


def sculpt(part: str, seed: int = 1, h: float = FINE, snowy: bool = True, jobs: int = 9, soft: int = 0, span: tuple[float, float] | None = None) -> Sculpt:
    """`part` is post, bay, cornice or whole. `h` is the cell size; BAY / h must be whole. `span` keeps only a stretch of z, for close looks.
    `soft` melts creases away, for a mesh that will be cut down to few triangles."""
    lo, hi = (np.array(v) for v in BOX[part])
    whole = round(BAY / h)
    assert part == "post" or abs(whole * h - BAY) < 1e-9, "a bay must be a whole number of cells"
    shape = tuple(int(np.ceil((b - a) / h - 1e-6)) + 1 for a, b in zip(lo, hi))
    ends = (0, shape[2] - 1 if part == "post" else whole)
    if part == "whole" and not span:
        span = (-POST - 0.005, BAY - POST + 0.005)                # a sliver over, so neighbours overlap instead of leaving cracks
    if span and part != "post":
        ends = (round(span[0] / h), round(span[1] / h))
    n = max(1, round((ends[1] - ends[0]) / max(80, 9e6 / (shape[0] * shape[1]))))
    cuts = np.linspace(*ends, n + 1).astype(int)
    cuts[1:-1] += (cuts[1:-1] - cuts[0]) % 2                       # the half-size grid in weather() must fall on the same planes in every slice
    with ProcessPoolExecutor(min(jobs, n), get_context("fork")) as pool:
        got = [t.result() for t in [pool.submit(_slice, part, seed, h, shape, int(p), int(q), snowy, soft) for p, q in zip(cuts[:-1], cuts[1:])]]
    ids, first = np.unique(np.concatenate([g[0] for g in got]), return_index=True)
    pts = np.concatenate([g[1] for g in got])[first] * h + lo
    quads = np.searchsorted(ids, np.concatenate([g[2] for g in got]))
    flag = np.concatenate([g[3] for g in got])[first]
    assert np.ptp(pts[quads], axis=1).max() < 3 * h, "a face joins cells that do not touch"
    quads = quads[_whole_pieces(len(pts), quads, pts)[quads[:, 0]]]
    used = np.zeros(len(pts), bool)
    used[quads] = True
    pts, quads, flag = pts[used], (np.cumsum(used) - 1)[quads], flag[used]
    return Sculpt(pts, quads, _dust(pts, quads, flag, seed) if snowy else flag)


# What the page draws ---------------------------------------------------------------------------------------------------

NEAR, FAR = 26000, 1100                  # triangles


def _spare(ob, tris: int, keep: Callable[[Array], Array]):
    """Fewer triangles, all taken from where `keep` (points in the page's axes to true or false) says no."""
    import bpy

    p = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3)
    g = ob.vertex_groups.new(name="keep")
    g.add(np.flatnonzero(keep(np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1))).tolist(), 1.0, "REPLACE")
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio, m.vertex_group, m.invert_vertex_group, m.vertex_group_factor = tris / len(ob.data.polygons), "keep", True, 1.0
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="d")
    ob.vertex_groups.clear()
    ob.data.validate()


def _vases(p: Array) -> Array:
    w = np.abs((p[:, 2] % BAY) - BAY / 2)
    return (np.minimum(w, np.abs(w - STILE + 0.018)) < 0.19) & (np.abs(p[:, 0] - RAIL_X) < 0.15) & (np.abs(p[:, 1] - 0.77) < 0.17) & (w < STILE)


def build(seed: int, size: int, samples: int, out: Path) -> None:
    import time

    import bpy

    import bake as b

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    # The fine one runs on a little at both ends, so no ray at the join misses it.
    fine, plain = sculpt("whole", seed, BAY / 816, span=(-POST - 0.02, BAY - POST + 0.02)), sculpt("whole", seed, BAY / 640, soft=1)
    print(f"rail_{seed}: sculpt {time.time() - t0:.1f}s, {len(fine.quads)} quads", flush=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    matt = b.matt()
    # The light meshes are cut from a coarser sculpt of the same stone, the light is taken from the fine one.
    rough = b.add_mesh("rough", plain.pts, plain.quads)
    low, far = b.reduce(rough, int(NEAR * 2.0), f"rail_{seed}_near"), b.reduce(rough, FAR, f"rail_{seed}_far")
    # The round vases need more than their share; the side toward the lake, which the walker hardly sees, less.
    _spare(low, int(NEAR * 1.3), _vases)
    _spare(low, NEAR, lambda p: _vases(p) | (p[:, 0] < RAIL_X) | ((p[:, 1] > 0.9) & (p[:, 0] < 3.6)))
    middle = plain.pts[plain.quads, 2].mean(1)
    clear = b.add_mesh("clear", plain.pts, plain.quads[(middle > 0.021 - POST) & (middle < BAY - POST - 0.021)])
    around = b.reduce(clear, 40000, "around")
    bpy.data.objects.remove(clear)
    bpy.data.objects.remove(rough)
    b.unwrap(low, size, lambda p: np.where((p[:, 0] > RAIL_X + 0.09) & (p[:, 1] < 0.9) | (p[:, 0] > 3.6), 0.5, np.where(p[:, 1] < 0.12, 0.7, 1.0)))
    high = b.add_mesh("high", fine.pts, fine.quads, fine.snow)
    for o in (high, around):
        o.data.materials.append(matt)
    far.hide_render = around.hide_render = True
    for i in (-3, -2, -1, 1, 2, 3):
        o = bpy.data.objects.new("neighbour", around.data)
        o.location = (0, -i * BAY, 0)
        bpy.context.scene.collection.objects.link(o)
    b.slab("deck", (-4, -0.3, -12), (3.2, -0.004, 12), matt)
    b.slab("far rail", (-3.55, 0, -12), (-3.3, 1, 12), matt)
    for i in range(-3, 4):
        b.slab("seat", (3.25, 1.035, i * BAY - 0.17), (3.59, 1.225, i * BAY + 0.17), matt)
        b.slab("lion", (3.29, 1.225, i * BAY - 0.12), (3.55, 1.60, i * BAY + 0.12), matt)
    print(f"meshes {time.time() - t0:.1f}s", flush=True)
    low.data.shade_flat()                    # rays leave straight from each face; smooth ones would slant across the big flat ones and miss
    px = b.bake(high, low, size, (2.9, 0.75, BAY / 2), out / f"rail_{seed}.png", samples, 0.012)
    b.tint(far, low, px)
    for o in (low, far):
        o.data.shade_smooth()
        o.data.set_sharp_from_angle(angle=0.7)
        o.location = (-RAIL_X, 0, 0)
    b.export([low, far], out / f"rail_{seed}.glb")
    print(f"near {len(low.data.polygons)}, far {len(far.data.polygons)} triangles, total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    build(int(a[0]), int(a[1]) if len(a) > 1 else 2048, int(a[2]) if len(a) > 2 else 96, Path(a[3]) if len(a) > 3 else Path(__file__).resolve().parents[2] / "baked" / "stone")
