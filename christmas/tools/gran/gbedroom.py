"""Her bedroom. A walnut suite bought in 1948 for two; the bed is slept in on the door's side only, and tomorrow's dress lies on the other. She was filling the grandchildren's envelopes when she got up.
World axes of the plan, floor at 0. The pieces at the top (`plaque`, `swept`, `pull`, `drawer`, `lying`, `lace_on`) serve the sewing room and the hall as well."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from drape import fall
from forms import bend
from gcloth import (
    BRASS,
    body,
    bulk,
    height,
    knob,
    layer,
    mattress,
    outward,
    panel,
    plump,
    pole,
    spot,
)
from gplan import X0, Y0
from kit import Asset, Mesh, Tint, srgb
from living import woven
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from prints import framed
from small import blob, flatly, ink, pencil, write
from things import at, ball, dim, disc, level, quad, rounded, shade
from walls import on

ROOM = "bedroom"
WOOD: Tint = (0.6, 0.545, 0.5, 0)
"""The suite: walnut veneer, polished every Saturday."""
GILT = srgb("#a8843c", "metal")
SILVER: Tint = (0.56, 0.55, 0.52, 0)
LINEN: Tint = (0.94, 0.9, 0.83, 0)
LACE: Tint = (0.52, 0.5, 0.46, 0)
ROSE, TUFT = srgb("#b3968e", "wool"), (0.98, 0.9, 0.8, 0)
BLANKET = srgb("#8296a0", "wool")


# --- Joinery and brass
def plaque(p: Mesh, outline: Sequence[tuple[float, float]], thick: float, r: float, mat: str, tint: Tint, face: tuple[str, Tint] | None = None, back: bool = False) -> None:
    """A board of any convex outline (x, z; counterclockwise as seen), its back at y 0, its front edge rounded by r. face: another material for its front."""
    o = np.asarray(outline, float)
    n = len(o)
    way = np.roll(o, -1, 0) - o
    out = np.c_[way[:, 1], -way[:, 0]] / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    mitre = out + np.roll(out, 1, 0)
    mitre /= np.maximum((mitre * out).sum(1, keepdims=True), 0.35)
    ring = lambda q, y: np.c_[o[:, 0] - mitre[:, 0] * q, np.full(n, y), o[:, 1] - mitre[:, 1] * q]
    rows = [ring(0, 0), ring(0, -thick + r), ring(0.3 * r, -thick + 0.3 * r), ring(r, -thick)]
    p.add(np.vstack(rows), [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)], mat, tint, smooth=True)
    p.poly(rows[-1], *(face or (mat, tint)))
    if back:
        p.poly(rows[0][::-1], mat, tint)


def swept(p: Mesh, prof: Sequence[tuple[float, float]], x0: float, x1: float, mat: str, tint: Tint, ends: bool = True) -> None:
    """An outline (y, z) drawn along x, seen from -y and from above: front low point first, back last. Smooth, as veneer goes round an edge."""
    q = np.asarray(prof, float)
    n = len(q)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    v = np.vstack([np.c_[np.full(n, x), q] for x in (x0, x1)])
    p.add(v, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], mat, tint, np.c_[np.repeat((x0, x1), n), np.tile(run, 2)], smooth=True)
    if ends:
        p.poly(v[:n], mat, dim(tint, 0.92))
        p.poly(v[n:][::-1], mat, dim(tint, 0.92))


def fallen(w: float, d: float, h: float, r: float = 0.06, lip: float = 0.03) -> list[tuple[float, float]]:
    """The front edge every bedroom suite had that year: the top runs forward and falls over in a quarter round."""
    t = np.linspace(0, math.pi / 2, 5)
    return [(-d, h - r - lip), *((-d + r - r * math.cos(q), h - r + r * math.sin(q)) for q in t), (0.0, h), (0.0, h - r - lip)]


def pull(p: Mesh, x: float, y: float, z: float, wide: float = 0.075) -> None:
    """A brass bail that hangs from two rosettes, on a front that looks toward -y."""
    for s in (-1, 1):
        with at(p, (x + s * wide / 2, y, z), pitch=90):
            p.lathe([(0.011, 0), (0.0004, 0.008)], "chrome", 6, tint=BRASS)
    q = [(-wide / 2, -0.007, 0.001), (-wide / 2 + 0.004, -0.013, -0.016), (0, -0.015, -0.021), (wide / 2 - 0.004, -0.013, -0.016), (wide / 2, -0.007, 0.001)]
    p.tube([(x + a, y + b, z + c) for a, b, c in q], [0.0026, 0.003, 0.0038, 0.003, 0.0026], "chrome", 4, BRASS, caps=False)


def drawer(p: Mesh, x0: float, z0: float, x1: float, z1: float, y: float, out: float = 0.0, pulls: int = 1, tint: Tint = WOOD) -> None:
    """A front with a dark line round it, veneered in halves that mirror each other. out: how far somebody left it open."""
    quad(p, x0, z0, x1, z1, "walnut", dim(tint, 0.1), y - 0.0004)
    p.bevel_box((x0 + 0.003, y - out - 0.012, z0 + 0.003), (x1 - 0.003, y - out + 0.008, z1 - 0.003), 0.004, "walnut", tint)
    if out:
        for x, s in ((x0 + 0.012, 1), (x1 - 0.012, -1)):
            p.poly([(x, y, z0 + 0.012), (x, y - out, z0 + 0.012), (x, y - out, z1 - 0.02), (x, y, z1 - 0.02)][::-s], "oak", (0.42, 0.36, 0.3, 0))
    for k in range(pulls):
        pull(p, x0 + (x1 - x0) * (k + 0.5) / pulls if pulls == 1 else x0 + (x1 - x0) * (0.25 + 0.5 * k), y - out - 0.012, (z0 + z1) / 2 + 0.008)


# --- Cloth
def lying(start: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int, nv: int, onto: tuple[np.ndarray, list], *, flat: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, slack: float = 1.0,
          held: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, **how) -> tuple[np.ndarray, np.ndarray]:
    """A sheet of any cut let fall on something: girl.lay, but each corner knows its own place in the flat cloth (`flat`, or where it starts), so that it need not be a rectangle."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    q = np.asarray(start(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 3)
    rest = (np.asarray(flat(u.ravel(), v.ravel()), float).reshape(nv + 1, nu + 1, 2) if flat else q[..., :2]) * slack
    return fall(q, rest, np.zeros(u.shape, bool) if held is None else np.asarray(held(u, v), bool), onto=onto, **how), rest


def ground(*sheets: np.ndarray) -> Callable[[float, float], float]:
    """How high cloth that has come to rest lies at a place, straight from above and not guessed from the nearest corners."""
    v, f = bulk(*(body(x) for x in sheets))
    tree = BVHTree.FromPolygons([Vector(q) for q in v], f)

    def high(a: float, b: float) -> float:
        hit = tree.ray_cast(Vector((a, b, 9.0)), Vector((0, 0, -1)))[0]
        return float(hit[2]) if hit else min(height(x, a, b) for x in sheets)
    return high


def clear(x: np.ndarray, high: Callable[[float, float], float], gap: float, most: float = 0.05, held: int = 0) -> np.ndarray:
    """Cloth with coarse cells cuts through what it lies on: its corners are lifted until the middles of its cells are free as well. held: so many rows at its far end stay."""
    x = x.copy()
    for _ in range(4):
        up = np.zeros(x.shape[:2])
        for j in range(x.shape[0] - 1):
            for i in range(x.shape[1] - 1):
                for u, v in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5), (1, 1)):
                    q = (x[j, i] * (1 - u) + x[j, i + 1] * u) * (1 - v) + (x[j + 1, i] * (1 - u) + x[j + 1, i + 1] * u) * v
                    low = high(q[0], q[1]) + gap - q[2]
                    if 0 < low < 0.2:
                        up[j : j + 2, i : i + 2] = np.maximum(up[j : j + 2, i : i + 2], min(low, most))
        if held:
            up[-held:] = 0
        x[..., 2] += up
    return x


def lace_on(p: Mesh, x0: float, y0: float, x1: float, y1: float, z: float, drop: float = 0.0, front: float = 0.0, tint: Tint = LACE) -> None:
    """A runner of crochet on a flat top, falling over its two ends by `drop`, or over its front by `front`; its rim ripples."""
    r = 0.012
    if drop:
        path = np.array([(x0 - r, z - drop), (x0 - r * 0.9, z - 0.01), (x0, z + 0.002), (x0 + 0.05, z + 0.002), ((x0 + x1) / 2, z + 0.002), (x1 - 0.05, z + 0.002), (x1, z + 0.002), (x1 + r * 0.9, z - 0.01), (x1 + r, z - drop)])
        n, m = len(path), 4
        v = [(a + 0.004 * math.sin(j * 2.1) * (i in (0, n - 1)), y0 + (y1 - y0) * j / m, b + 0.006 * math.sin(j * 1.9 + i) * (i in (0, n - 1))) for j in range(m + 1) for i, (a, b) in enumerate(path)]
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        uv = np.array([(run[i], (y1 - y0) * j / m) for j in range(m + 1) for i in range(n)])
    else:
        path = np.array([(y0 - r, z - max(front, 0.001)), (y0 - r, z - 0.01), (y0, z + 0.002), (y1, z + 0.002)] if front else [(y0, z + 0.002), (y1, z + 0.002)])
        n, m = max(4, round((x1 - x0) / 0.1)) + 1, len(path) - 1
        v = [(x0 + (x1 - x0) * i / (n - 1), a - 0.004 * math.sin(i * 2.3) * (j == 0 and front > 0), b + 0.005 * math.sin(i * 1.7) * (j == 0 and front > 0)) for j, (a, b) in enumerate(path) for i in range(n)]
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        uv = np.array([((x1 - x0) * i / (n - 1), run[j]) for j in range(m + 1) for i in range(n)])
    p.add(np.array(v), [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m) for i in range(n - 1)], "lace", tint, uv, smooth=True)


def doily(p: Mesh, r: float, z: float = 0.0015, tint: Tint = LACE) -> None:
    """One round of the same crochet, cut from its middle."""
    n = 16
    t = np.arange(n) / n * 2 * math.pi
    k = min(r, 0.112)
    o = np.c_[np.cos(t), np.sin(t)]
    p.add(np.c_[o * r, np.full(n, z)], [range(n)], "lace", tint, o * k + 0.06)


# --- The bed. Its middle, its width over all; head at the back wall. x < 0 is his side, by the wall
BED, WIDE, LONG, TOP = -3.68, 1.19, 1.9, 0.56


def bow(x: float, z: float, rise: float, n: int = 25, r: float = 0.09) -> list[tuple[float, float]]:
    """A board's outline: straight sides, a top that swells in the middle and turns down at its corners."""
    q = np.linspace(-1, 1, n)
    u = np.sign(q) * np.abs(q) ** 0.62  # more of them where it turns
    top = [(x * k, z + rise * max(0.0, math.cos(k * math.pi / 2)) ** 1.1 - r + r * math.sqrt(max(0.0, 1 - max(0.0, (abs(k) - 1 + r / x) / (r / x)) ** 2))) for k in u]
    return [(-x, 0.0), (x, 0.0), *top[::-1]]


def creases(x: np.ndarray, deep: float, seed: int) -> np.ndarray:
    """What ironing and one evening leave in a sheet: long shallow pulls that run together, none at its rim."""
    a, b = x[..., 0], x[..., 1]
    turn = 0.7 * np.sin(a * 2.6 + seed) + 0.5 * np.sin(b * 3.1 + seed * 2)
    way = a * np.cos(turn) + b * np.sin(turn)
    ridge = 1 - 2 * np.abs(np.sin(way * 13 + 1.7 * np.sin(b * 5 + seed) + seed))
    calm = 0.5 + 0.5 * np.sin(a * 4.3 + b * 5.7 + seed * 3)
    out = deep * (ridge * calm + 0.5 * np.sin(a * 21 + b * 9 + seed) * np.sin(b * 17 - a * 6))
    out[[0, -1]] = 0
    out[:, [0, -1]] = 0
    return out


def cushion(p: Mesh, high: Callable[[float, float], float], x: float, y: float, yaw: float, w: float, d: float, fill: float, tint: Tint, dent: tuple[float, float, float, float] | None, seed: int, lace: bool = False, fine: tuple[int, int] = (18, 12)) -> None:
    """A pillow in its case, on whatever lies there (`high`): the feathers in the middle, a flat border sewn round them that sinks to the sheet and ripples; `lace`: crochet along the border's open end."""
    wide = 0.045
    top = plump(Mesh(), w - 2 * wide, d - 2 * wide, tint, fill, *fine, dent, seed)
    # Blown up on its own it has wandered and turned a little: back to where it was sewn
    nv, nu = top.shape[:2]
    sewn = np.stack(np.meshgrid(np.linspace(-1, 1, nu) * (w / 2 - wide), np.linspace(-1, 1, nv) * (d / 2 - wide)), -1).reshape(-1, 2)
    lies_ = top.reshape(-1, 3)[:, :2]
    mid = lies_.mean(0)
    m = (lies_ - mid).T @ sewn
    turn = math.atan2(m[0, 1] - m[1, 0], m[0, 0] + m[1, 1])
    k, e = math.cos(turn), math.sin(turn)
    back = lambda q: np.c_[(q[:, 0] - mid[0]) * k - (q[:, 1] - mid[1]) * e, (q[:, 0] - mid[0]) * e + (q[:, 1] - mid[1]) * k, q[:, 2]]
    top = back(top.reshape(-1, 3)).reshape(nv, nu, 3)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    out_ = lambda q: np.c_[x + q[:, 0] * c - q[:, 1] * s, y + q[:, 0] * s + q[:, 1] * c]
    low = np.median([high(*k) for k in out_(top[::3, ::3].reshape(-1, 3))])
    with at(p, (x, y, low - 0.006), yaw):
        with at(p, (mid[1] * e - mid[0] * k, -mid[0] * e - mid[1] * k, 0), math.degrees(turn)):
            plump(p, w - 2 * wide, d - 2 * wide, tint, fill, *fine, dent, seed)
        rim = np.array([*top[0], *top[1:, -1], *top[-1, -2::-1], *top[-2:0:-1, 0]])
        n = len(rim)
        a, b = np.arctan2(rim[:, 1] / (d / 2 - wide), rim[:, 0] / (w / 2 - wide)), np.arange(n)
        way = np.c_[np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.12, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.12]
        way /= np.maximum(np.abs(way).max(1, keepdims=True), 1e-9)
        way *= np.clip((np.abs(way) - 0.55) / 0.45, 0, 1) ** 0.4  # square at its corners
        rings = [rim]
        for k in (0.45, 1.0):
            q = rim[:, :2] + way * wide * k + 0.0018 * k * np.sin(b * 2.3 + seed)[:, None]
            g = np.array([high(*e) for e in out_(q)]) - low + 0.006 + 0.006
            z = np.maximum(g, rim[:, 2] * (1 - k) ** 1.5 + g * (1 - (1 - k) ** 1.5) + 0.004 * k * (1 + np.sin(b * 1.7 + seed * 2)))
            rings.append(np.c_[q, z])
        rings.append(rings[-1] - (0, 0, 0.004))
        v = np.vstack(rings)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rim, axis=0), axis=1))]
        tone = np.repeat((0.74, 1.0, 1.02, 0.8), n)  # the seam is a line of shade
        p.add(v, [(j * n + (i + 1) % n, j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n) for j in range(3) for i in range(n)], "cloth_plain", np.c_[np.clip(np.outer(tone, tint[:3]), 0, 1), np.zeros(4 * n)], np.c_[np.tile(run, 4), np.repeat((0, 0.02, 0.045, 0.049), n)], True)
        if lace:
            e = [*range(nu - 1, nu + nv - 1)]
            q = rings[2][e]
            far = q + (0.034, 0, 0)
            far[:, 2] = [high(*k) - low + 0.006 + 0.0045 + 0.002 * (i % 2) for i, k in enumerate(out_(far))]
            k = len(e)
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            p.add(np.vstack([q + (-0.004, 0, 0.001), far]), [(i, k + i, k + i + 1, i + 1) for i in range(k - 1)], "lace", LACE, np.c_[np.r_[t, t], np.repeat((0, 0.036), k)], True)


def bed(p: Mesh) -> np.ndarray:
    """Gives how the spread lies, for what lies on it."""
    x = WIDE / 2
    dark = dim(WOOD, 0.62)
    for y, tall, rise, yaw in ((0.0, 0.9, 0.13, 0), (-LONG - 0.055, 0.56, 0.075, 0)):  # head and foot: a swelling board, a lighter field let into it
        with at(p, (0, y, 0.07), yaw):
            plaque(p, bow(x + 0.002, tall, rise), 0.036, 0.012, "walnut", WOOD, back=y < 0)
            with at(p, (0, -0.0362, 0)):
                o = np.array(bow(x - 0.075, tall - 0.09, rise * 0.86, r=0.06))
                o[:2, 1] = 0.12 if y else 0.5
                p.poly(np.c_[o[:, 0], np.full(len(o), -0.0004), o[:, 1]], "walnut", dark)
                o = (o - (0, tall * 0.7)) * (0.984, 0.975) + (0, tall * 0.7)
                p.poly(np.c_[o[:, 0], np.full(len(o), -0.0008), o[:, 1]], "walnut", dim(WOOD, 1.16))
        for s in (-1, 1):
            p.lathe([(0.02, 0), (0.028, 0.03), (0.028, 0.075)], "walnut", 12, (s * (x - 0.05), y - 0.018, 0), dark)
    p.bevel_box((x - 0.022, -LONG - 0.06, 0.2), (x + 0.004, -0.03, 0.34), 0.005, "walnut", WOOD)
    hard = Mesh()
    hard.box((-x, -LONG - 0.1, 0.05), (x, -LONG - 0.05, 0.62), "walnut")
    hard.box((x - 0.022, -LONG, 0.1), (x + 0.006, 0, 0.34), "walnut")
    hard.box((-x - 0.25, -0.4, 0), (-x - 0.02, 0, 0.6), "walnut")
    soft = mattress(WIDE - 0.01, LONG, 0.3, TOP)
    v = soft.verts[0]
    up = v[:, 2] > 0.5
    v[:, 2] -= up * 0.024 * np.exp(-(((v[:, 0] - 0.3) / 0.17) ** 2) - (((v[:, 1] + 0.95) / 0.5) ** 2))  # forty years on this side
    for c in (-0.295, 0.295):  # and what the pillows weigh
        v[:, 2] -= up * 0.011 * np.exp(-(((v[:, 0] - c) / 0.24) ** 4) - (((v[:, 1] + 0.25) / 0.18) ** 4))
    fold = lambda s: -0.545 - 0.235 * (s + x)  # where the covers are turned back: see below
    # The sheet under everything: over the mattress and down behind the rail
    under, rest = lying(lambda u, v: np.c_[-x - 0.05 + (2 * x + 0.31) * u, -1.5 + 1.445 * v, TOP + 0.025 + 0.012 * np.sin(u * 9 + v * 6) * np.sin(v * 8 - u * 3)], 23, 26, bulk(soft, hard), slack=1.022, seconds=1.6, stiff=0.25, rub=0.75, thick=0.004, seed=3)
    under = under + (0, 0, 1) * creases(under, 0.0032, 1)[..., None]
    layer(p, under, rest, "cloth_plain", LINEN, 0.0, lambda i, j: under[j + 1, i, 1] > fold(under[j, i, 0]) - 0.07, rims="t")
    high = ground(under)
    cushion(p, high, -0.3, -0.262, 1.0, 0.565, 0.415, 0.092, dim(LINEN, 0.97), None, 1)
    cushion(p, high, 0.285, -0.272, -2.5, 0.545, 0.415, 0.082, LINEN, (0.015, -0.015, 0.19, 0.155), 6, True)
    # Spread, blanket and top sheet are one thing until they are turned back: from the foot up to a fold that runs aslant, a hand's breadth under his pillow, a forearm under hers
    x0, x1, y0, head, lean = -x - 0.2, x + 0.31, -LONG - 0.035, -0.37, 0.235
    nu, nv = 36, 30
    place = lambda u, v: (x0 + (x1 - x0) * u, y0 + (fold(x0 + (x1 - x0) * u) - y0) * v)

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s, y = place(u, v)
        return np.c_[s, y, TOP + 0.045 + 0.016 * np.sin(s * 9 + y * 6) * np.sin(y * 8 - s * 5)]
    lies, rest = lying(start, nu, nv, bulk(soft, hard, body(under)), flat=lambda u, v: np.c_[place(u, v)], slack=1.028, seconds=1.9, stiff=0.32, rub=0.72, thick=0.013, seed=7)
    hidden = lambda s, y: y > fold(s) - 0.6 * (head - fold(s)) or (abs(s + 0.3175 + 0.05 * y) < 0.075 and -1.70 < y < -1.12)  # what is turned back lies on it, or the dress
    layer(p, lies, rest, "wool", ROSE, 0.004, lambda i, j: i > nu - 4 or not hidden(*place((i + 0.5) / nu, j / nv)), 0.012, "r")
    chenille(p, lies, lambda s, y: ((s - x0) / (x1 - x0) * nu, (y - y0) / (fold(s) - y0) * nv), (x0, x1, y0), lambda s: fold(s) - 0.6 * (head - fold(s)))
    # What is turned back: at the fold the top sheet comes round, and lies uppermost; past its crochet hem the blanket shows, past that the spread's wrong side
    s = np.r_[x0, x0 + 0.022, x0 + 0.055, np.linspace(x0 + 0.055, x1 - 0.055, 25)[1:-1], x1 - 0.055, x1 - 0.022, x1]
    far = head - fold(s)
    w = np.array([*(far - 0.0, far - 0.022, far - 0.06), *(((far - 0.06) * k) for k in np.linspace(1, 0, 8)[1:])])  # metres from the fold, the free end first
    rest = np.stack([np.broadcast_to(s, w.shape), fold(s) + w], -1)
    along = np.array([1, -lean]) / math.hypot(1, lean)
    root = np.array([0, fold(0.0)])
    d = rest - root
    back = root + 2 * (d @ along)[..., None] * along - d
    out = outward(lies)
    i, j = (back[..., 0] - x0) / (x1 - x0) * nu, (back[..., 1] - y0) / (fold(back[..., 0]) - y0) * nv
    near = np.clip(w / 0.05, 0, 1)
    q = spot(lies, i, j) + spot(out, i, j) * (0.016 + 0.018 * near + 0.006 * np.sin(s * 8 + w * 9) * near)[..., None]
    held = np.zeros(w.shape, bool)
    held[-1] = True
    flap = fall(q, rest * 1.012, held, onto=bulk(soft, hard, body(lies)), seconds=1.1, stiff=0.32, rub=0.8, thick=0.018, seed=9)
    n = w.shape[1]
    layer(p, flap, rest, "wool", dim(ROSE, 0.86), -0.004, lambda i, j: j < 2 or i < 2 or i > n - 4, 0.01, "blr")
    layer(p, flap[1:, 1:-1], rest[1:, 1:-1], "wool", BLANKET, 0.003, lambda i, j: j < 2 or i < 2 or i > n - 6, 0.007, "blr")
    core, flat = flap[2:, 2:-2], rest[2:, 2:-2]
    core = core + outward(core) * creases(core, 0.0036, 5)[..., None]
    # Round the fold: from under the spread's edge out toward the pillows and over
    ahead = lies[-1] - lies[-3]
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    c = (s[2:-2] - x0) / (x1 - x0) * nu
    e, o, h = (spot(np.stack([k, k]), c, c * 0) for k in (lies[-1], out[-1], ahead))
    turn = np.array([e + o * a + h * b for a, b in ((0.021, 0.008), (0.011, 0.016), (0.0, 0.014), (-0.009, 0.004))])
    core = np.concatenate([core + outward(core) * 0.008, turn])
    flat = np.concatenate([flat, [flat[-1] + (0, 0.012 * k) for k in (1, 2, 3, 4)]])
    layer(p, core, flat, "cloth_plain", LINEN, 0.0, edge=0.004, rims="blr")
    k = core.shape[1]
    hem = np.stack([core[0], core[1]])
    a = hem[0] + outward(core)[0] * 0.002
    b = flap[1, 2:-2] + outward(flap)[1, 2:-2] * 0.0065
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    p.add(np.vstack([a + (b - a) * 0.82, a]), [(g, g + 1, k + g + 1, k + g) for g in range(k - 1)], "lace", LACE, np.c_[np.r_[run, run], np.repeat((0.034, 0.0), k)], True)
    return lies


def chenille(p: Mesh, x: np.ndarray, cell: Callable, span: tuple[float, float, float], fold: Callable) -> None:
    """Cotton pile sewn into the spread in cords that cross in lozenges, a knot in the middle of each; it is fuller here and thinner there."""
    out, (x0, x1, y0), step, tall = outward(x), span, 0.21, 0.27
    rng = np.random.default_rng(4)
    lift = lambda s, y, k: spot(x, *cell(s, y)) + spot(out, *cell(s, y)) * np.asarray(k)[..., None]
    for sign in (-1, 1):
        for c in range(-14, 15):
            y = np.arange(y0 + 0.02, -0.4, 0.048)
            s = c * step + sign * (y - y0) / tall * step
            on_ = (s > x0 + 0.01) & (s < x1 - 0.008) & (y < fold(s) - 0.02)
            if on_.sum() < 2:
                continue
            s, y = s[on_], y[on_]
            n = len(s)
            across = np.array([tall, -sign * step]) / math.hypot(tall, step) * 0.0085
            pile = 0.0095 * rng.uniform(0.75, 1.15, n)
            v = np.vstack([lift(s - across[0], y - across[1], np.full(n, 0.0035)), lift(s, y, 0.004 + pile), lift(s + across[0], y + across[1], np.full(n, 0.0035))])
            tone = np.r_[np.full(n, 0.72), rng.uniform(0.9, 1.05, n), np.full(n, 0.72)]
            p.add(v, [f for i in range(n - 1) for f in ((i, n + i, n + i + 1, i + 1), (n + i, 2 * n + i, 2 * n + i + 1, n + i + 1))], "wool", np.c_[np.clip(np.outer(tone, TUFT[:3]), 0, 1), np.zeros(3 * n)], np.c_[np.tile(y, 3), np.repeat((0, 0.01, 0.02), n)], True)
    for a in range(-10, 11):
        for b in range(8):
            s, y = a * step, y0 + (b + 0.5) * tall
            if x0 + 0.03 < s < x1 - 0.03 and y < fold(s) - 0.04:
                t = np.arange(7) / 7 * 2 * math.pi
                v = np.vstack([lift(s + 0.017 * np.cos(t), y + 0.017 * np.sin(t), np.full(7, 0.0035)), lift(s + 0.009 * np.cos(t), y + 0.009 * np.sin(t), np.full(7, 0.0125)), lift(np.array([s]), np.array([y]), [0.0145])])
                p.add(v, [*((i, (i + 1) % 7, 7 + (i + 1) % 7, 7 + i) for i in range(7)), *((7 + i, 7 + (i + 1) % 7, 14) for i in range(7))], "wool", np.vstack([np.tile(dim(TUFT, 0.75), (7, 1)), np.tile(TUFT, (8, 1))]), smooth=True)


def empty(p: Mesh, x: np.ndarray, rest: np.ndarray, full: Callable[[np.ndarray, np.ndarray], np.ndarray], mat: str, tint: Tint | Callable[[int, int], Tint]) -> np.ndarray:
    """A garment with nobody in it: two cloths, one on the other, joined at their sides. x: how the lower one lies; full(u, v): how far the upper stands off it. Gives the upper."""
    (nv, nu), out = x.shape[:2], outward(x)
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    top = x + (out * 0.4 + (0, 0, 0.6)) * full(u, v)[..., None]
    first = len(p.faces)
    dyes = np.array([[tint(i, j) for i in range(nu - 1)] for j in range(nv - 1)], float) if callable(tint) else None
    cut = layer(p, top, rest, mat, tint(0, 0) if callable(tint) else tint, edge=0.007, keep=dyes)
    for k, (i, j) in enumerate(cut if dyes is not None else [], first):
        p.tints[k] = np.tile(dyes[j, i], (len(p.tints[k]), 1))
    return top


def dress(p: Mesh, lies: np.ndarray) -> None:
    """Blue crepe with a collar she crocheted herself, laid out for the morning on the side where nobody sleeps: one sleeve beside it, one across its waist."""
    navy = srgb("#46527c", "cloth_plain")
    cx, y1, long, lean = -0.27, -0.93, 0.87, 0.05
    onto = bulk(body(lies))
    half = lambda v: np.interp(v, [0, 0.3, 0.55, 0.62, 0.66, 0.86, 0.95, 1.0], [0.285, 0.225, 0.155, 0.145, 0.15, 0.19, 0.185, 0.165])
    # Shoulders fall away to the sides; the neck is cut out round
    brim = lambda s: -0.035 * np.clip((np.abs(s) - 0.06) / 0.11, 0, 1) - 0.062 * np.clip(1 - (s / 0.068) ** 2, 0, 1) ** 0.5
    gather = lambda v: np.clip((0.6 - v) / 0.25, 0, 1)
    nu, nv = 30, 17

    def flat(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = (u * 2 - 1) * half(v)
        return np.c_[s * (1 + 0.04 * gather(v)), y1 - long * (1 - v) + brim(s) * np.clip((v - 0.86) / 0.14, 0, 1)]

    def start(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q, s = flat(u, v), (u * 2 - 1) * half(v)
        fold = np.sin(u * 40 + 1.3 * np.sin(u * 7) + 1.2 * v)
        return np.c_[cx + s + lean * (y1 - q[:, 1]) + 0.004 * np.sin(v * 9), q[:, 1] - 0.05 * s + 0.012 * (1 - v) * np.sin(u * 8), 0.632 + 0.012 * fold * gather(v) + 0.008 * np.sin(u * 11 + v * 13)]
    x, rest = lying(start, nu, nv, onto, flat=flat, seconds=1.0, stiff=0.08, rub=0.93, thick=0.009, seed=21)
    waist = lambda v: np.exp(-(((v - 0.63) / 0.03) ** 2))
    j0 = round(0.61 * nv)
    # Gathered into the waist: folds that begin close together, run into each other and open toward the hem
    pleat = lambda u, v: (0.5 + 0.5 * np.sin(u * 47 + 2.2 * np.sin(u * 6 + v * 1.5) + 0.9 * np.sin(v * 5 + u * 9))) ** 1.4 * np.clip((0.61 - v) / 0.05, 0, 1) * (0.014 + 0.026 * np.clip(0.6 - v, 0, 1)) * (0.6 + 0.4 * np.sin(u * 5 + 1))
    top = empty(p, x, rest, lambda u, v: pleat(u, v) + 0.003 + np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) * (0.030 - 0.017 * waist(v) + 0.014 * np.exp(-(((v - 0.83) / 0.09) ** 2)) * np.abs(np.sin(u * 2 * math.pi)) ** 1.5) + 0.004 * np.sin(u * 13 + v * 21) * np.sin(u * 3.14) * (v > 0.66), "cloth_plain", lambda i, j: dim(navy, 0.7) if j == j0 else navy)
    put = lambda s, y: spot(top, (np.asarray(s) / half(1 - (y1 - np.asarray(y)) / long) + 1) / 2 * nu, (1 - (y1 - np.asarray(y)) / long) * nv)
    # The back of the neck shows inside, with a loop to hang it by
    s = np.linspace(-0.064, 0.064, 7)
    rim = spot(top, (s / half(1.0) + 1) / 2 * nu, np.full(7, float(nv)))
    behind = np.c_[rim[:, 0], y1 + 0.004 - 0.02 * (1 - (s / 0.064) ** 2) + 0.05 * -s, [height(lies, *k) + 0.015 for k in rim[:, :2]]]
    p.add(np.vstack([rim - (0, 0, 0.004), behind]), [(k, k + 1, 8 + k, 7 + k) for k in range(6)], "cloth_plain", dim(navy, 0.5), smooth=True)
    # Sleeves, set in at the shoulder: a strip each, doubled; its cuff the collar's own crochet
    under = bulk(body(lies), body(top + (0, 0, 0.004)))
    for sign, way in ((-1, [(-0.15, -0.075), (-0.215, -0.19), (-0.262, -0.33), (-0.275, -0.5)]), (1, [(0.15, -0.075), (0.222, -0.19), (0.212, -0.3), (0.10, -0.355), (-0.03, -0.385)])):
        q = np.array(way)
        t = np.linspace(0, len(q) - 1, 15)
        c = np.stack([np.interp(t, range(len(q)), q[:, k]) for k in (0, 1)], -1)
        for _ in range(2):
            c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        d = np.gradient(c, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        side = np.c_[d[:, 1], -d[:, 0]]
        wide = np.interp(run / run[-1], [0, 0.2, 0.85, 1], [0.074, 0.066, 0.052, 0.05])
        k = len(c)

        def begin(u: np.ndarray, v: np.ndarray, c: np.ndarray = c, side: np.ndarray = side, wide: np.ndarray = wide, k: int = k) -> np.ndarray:
            r = np.rint((1 - v) * (k - 1)).astype(int)
            o = c[r] - side[r] * ((u * 2 - 1) * wide[r])[:, None]
            return np.c_[cx + o[:, 0] - lean * o[:, 1], y1 + o[:, 1], 0.655 + 0.006 * np.sin(u * 5 + v * 19)]
        cloth, r2 = lying(begin, 7, k - 1, under, seconds=0.7, stiff=0.1, rub=0.95, thick=0.009, seed=22 + sign)
        cloth[-3:, :, 2] -= np.array([0.004, 0.014, 0.022])[:, None]  # its head goes in under the shoulder
        crease = lambda u, v, sign=sign: 0.003 + np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) * (0.026 + 0.008 * np.sin(v * 26 + 3 * u + sign) * np.sin(v * 9 + 1))
        arm = empty(p, cloth, r2, crease, "cloth_plain", dim(navy, 0.97))
        cuff = np.stack([arm[0] + (arm[0] - arm[1]) * 0.35, arm[0], arm[1]]) + (0, 0, 0.004)
        e = np.linspace(0, 0.1, 8)
        p.add(cuff.reshape(-1, 3), [(8 * j + i, 8 * j + i + 1, 8 * j + 9 + i, 8 * j + 8 + i) for j in (0, 1) for i in range(7)], "lace", LACE, np.c_[np.tile(e, 3), np.repeat((0, 0.013, 0.05), 8)], True)
    # The collar's two halves round the neck, a brooch where they meet; covered buttons; a belt of the same stuff with a buckle
    for g in (-1, 1):
        t = np.linspace(0, 1, 9)
        inner = np.c_[g * 0.069 * np.sin(t * math.pi / 2) ** 0.8, -0.066 + 0.07 * t**1.5]
        outer = np.c_[g * (0.012 + 0.118 * np.sin(t * 1.62)), -0.128 + 0.125 * t**1.35]
        rows = [inner, inner * 0.45 + outer * 0.55, outer]
        q = np.vstack([put(np.clip(r[:, 0], -0.155, 0.155), y1 + np.minimum(r[:, 1], -0.002)) * (1, 1, 1) + np.c_[0 * t, np.maximum(r[:, 1], 0), 0 * t + h] for r, h in zip(rows, (0.005, 0.009, 0.0055), strict=True)])
        p.add(q, [(9 * j + i, 9 * j + i + 1, 9 * j + 10 + i, 9 * j + 9 + i)[::-g] for j in (0, 1) for i in range(8)], "lace", LACE, smooth=True)
    c = put(0.0, y1 - 0.082)
    p.lathe([(0.012, 0), (0.0145, 0.004), (0.009, 0.0085), (0.0004, 0.0105)], "chrome", 12, c + (0, 0, 0.006), BRASS)
    p.lathe([(0.0062, 0.008), (0.0055, 0.0115), (0.0004, 0.013)], "glaze", 8, c + (0, 0, 0.003), srgb("#7c1f2c", "glaze"))
    for k in range(4):
        q = put(0.0, y1 - 0.135 - 0.058 * k)
        ball(p, q + (0, 0, 0.002), 0.0068, "cloth_plain", dim(navy, 0.8), 8, 3, 0.7)
    t = np.linspace(-0.98, 0.98, 13)
    y = y1 - long * (1 - 0.632)
    band = [put(t * half(0.632), y + k) + (0, 0, h) for k, h in ((-0.0135, 0.001), (-0.011, 0.0055), (0.011, 0.0055), (0.0135, 0.001))]
    p.add(np.vstack(band), [(13 * j + i, 13 * j + i + 1, 13 * j + 14 + i, 13 * j + 13 + i) for j in range(3) for i in range(12)], "cloth_plain", dim(navy, 0.78), smooth=True)
    q = put(0.02, y)
    with at(p, q + (0, 0, 0.0085), 90 * 0):
        p.tube([(-0.014, -0.017, 0), (0.014, -0.017, 0), (0.014, 0.017, 0), (-0.014, 0.017, 0), (-0.014, -0.017, 0)], 0.0022, "chrome", 5, BRASS, caps=False)
        p.tube([(-0.014, 0, 0.001), (0.014, 0, 0.001)], 0.0015, "chrome", 4, BRASS, caps=False)


# --- What stands beside it
def lamp(a: Asset, foot: Sequence[tuple[float, float]], mat: str, tint: Tint, z: float, r0: float, r1: float, tall: float, much: float, pleats: int = 12, hue: str = "#ffc070") -> None:
    """foot: its outline up to the shade, which begins at z. Its light sits where the bulb does."""
    p = a.near
    p.lathe(rounded(foot, 2), mat, 12, tint=tint)
    p.tube([(0, 0, foot[-1][1] - 0.01), (0, 0, z + tall * 0.3)], 0.006, "chrome", 5, BRASS, caps=False)
    shade(p, z, r0, r1, tall, hue, pleats=pleats)
    a.lamp("table", (0, 0, z + tall * 0.3), much, room=ROOM, size=0.03)


def hers(a: Asset) -> None:
    """A candle stand on three feet: no more than that fits between the bed and the door. The lamp is on; a glass of water, the tablets for tonight."""
    p, top = a.near, 0.66
    a.solid_circle((0, 0), 0.08)
    p.lathe(rounded([(0.03, 0.16), (0.022, 0.2), (0.034, 0.27), (0.017, 0.36), (0.022, 0.5), (0.03, 0.6), (0.05, top - 0.018)], 2), "walnut", 8, tint=WOOD)
    p.lathe([(0.05, top - 0.02), (0.108, top - 0.018), (0.114, top - 0.008), (0.108, top), (0.0004, top)], "walnut", 16, tint=WOOD)
    for k in range(3):
        q = 0.5 + k * 2.094
        p.tube([(0.02 * math.cos(q), 0.02 * math.sin(q), 0.2), (0.07 * math.cos(q), 0.07 * math.sin(q), 0.13), (0.1 * math.cos(q), 0.1 * math.sin(q), 0.03), (0.115 * math.cos(q), 0.115 * math.sin(q), 0.008)], [0.016, 0.013, 0.01, 0.012], "walnut", 5, WOOD)
    with at(p, (0, 0, top)):
        doily(p, 0.1)
        with at(p, (0.0, 0.022, 0)):
            lamp(a, [(0.042, 0), (0.044, 0.01), (0.03, 0.02), (0.052, 0.06), (0.056, 0.1), (0.03, 0.155), (0.012, 0.175), (0.009, 0.2)], "glaze", srgb("#c9a3a0", "glaze"), 0.2, 0.115, 0.065, 0.17, 0.25)
        p.lathe([(0.02, 0.002), (0.023, 0.05), (0.022, 0.05), (0.0004, 0.048)], "ice", 8, (-0.055, -0.065, 0), (0.7, 0.72, 0.68, 0))
        with at(p, (0.035, -0.075, 0.002)):  # two white tablets on a saucer
            p.lathe([(0.012, 0), (0.026, 0.006), (0.025, 0.0075), (0.0004, 0.003)], "glaze", 9, tint=(0.8, 0.78, 0.72, 0))
            for x, y in ((-0.006, 0.002), (0.006, -0.004)):
                p.lathe([(0.0045, 0.004), (0.004, 0.0075), (0.0004, 0.0078)], "trim", 6, (x, y, 0), (0.75, 0.74, 0.7, 0))


def his(p: Mesh) -> None:
    """Between the bed and the wall, where no one goes: the wristwatch, stopped; reading glasses folded on a novel of the sea, a ribbon in it two thirds through; the lamp's twin, dark."""
    w, d, h = 0.205, 0.36, 0.62
    p.box((-w / 2, -d + 0.01, 0.08), (w / 2, 0, h - 0.06), "walnut", WOOD, skip="kbt")
    swept(p, fallen(w, d, h, 0.03, 0.02), -w / 2, w / 2, "walnut", WOOD)
    drawer(p, -w / 2 + 0.012, h - 0.22, w / 2 - 0.012, h - 0.055, -d + 0.01)
    with at(p, (0, 0, h)):
        doily(p, 0.1)
        with at(p, (0.0, -0.072, 0)):
            p.lathe(rounded([(0.042, 0), (0.044, 0.01), (0.03, 0.02), (0.052, 0.06), (0.056, 0.1), (0.03, 0.155), (0.012, 0.175), (0.009, 0.24)], 2), "glaze", 12, tint=srgb("#c9a3a0", "glaze"))
            p.lathe([(0.108, 0.2), (0.063, 0.37)], "curtain", 16, tint=(0.5, 0.46, 0.4, 0))
            p.lathe([(0.062, 0.37), (0.107, 0.2)], "curtain", 16, tint=(0.4, 0.37, 0.32, 0))
        with at(p, (-0.02, -0.248, 0.001), 6):  # the book
            t, x, y = 0.03, 0.068, 0.1
            p.box((-x, -y, 0.003), (x - 0.003, y, t - 0.003), "paper", (0.9, 0.82, 0.64, 0), skip="tbl")
            for z in (0, t - 0.003):
                p.box((-x, -y - 0.003, z), (x, y + 0.003, z + 0.003), "paper", ink("#22485a"))
            p.tube([(-x, -y - 0.002, t / 2), (-x, y + 0.002, t / 2)], t / 2, "paper", 6, ink("#1b3a4a"), caps=False)
            with flatly(p, 0.004, 0, t + 0.0002):
                write(p, "THE SEA", 0.0, 0.05, 0.014, ink("#c0a050"), pen=0.16, middle=True)
                quad(p, -0.035, -0.055, 0.035, 0.03, "paper", ink("#5d8090"), -0.0003)
            p.poly([(0.012, -y - 0.03, 0.001), (0.02, -y - 0.028, 0.001), (0.02, -y, 0.019), (0.012, -y, 0.019)], "cloth_plain", srgb("#8a1c20", "cloth_plain"))
            with at(p, (0.006, 0.012, t), 24):
                specs(p)
        with at(p, (0.082, -0.262, 0.0), 5):
            watch(p)


def specs(p: Mesh) -> None:
    """Gold wire, folded, on their backs."""
    for s in (-1, 1):
        p.tube([(s * 0.032 + 0.021 * math.cos(q), 0.016 * math.sin(q), 0.008 + 0.002 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 10)], 0.0013, "chrome", 3, BRASS, caps=False)
        p.tube([(s * 0.053, 0.004, 0.008), (s * 0.05, 0.02, 0.004), (-s * 0.03, 0.024 + 0.003 * s, 0.003), (-s * 0.05, 0.014, 0.003)], 0.0012, "chrome", 3, BRASS, caps=False)
        disc(p, (s * 0.032, 0, 0.0085), 0.0195, "ice", (0.42, 0.42, 0.4, 0), 9)
    p.tube([(-0.011, 0.004, 0.009), (0, 0.008, 0.01), (0.011, 0.004, 0.009)], 0.0013, "chrome", 3, BRASS, caps=False)


def watch(p: Mesh) -> None:
    """Its strap still bent to his wrist."""
    hide = srgb("#3a2012", "plastic")
    p.lathe([(0.0155, 0.007), (0.0165, 0.01), (0.015, 0.0135), (0.0145, 0.0135)], "chrome", 12, tint=BRASS)
    disc(p, (0, 0, 0.0133), 0.0148, "paper", (0.95, 0.9, 0.76, 0), 12)
    for q, k in ((2.62, 0.007), (0.52, 0.0115)):
        p.poly([(0.0006 * math.sin(q), -0.0006 * math.cos(q), 0.0137), (k * math.cos(q), k * math.sin(q), 0.0137), (-0.0006 * math.sin(q), 0.0006 * math.cos(q), 0.0137)], "paper", ink("#141414"))
    for s in (-1, 1):
        path = [(0.012, 0.009), (0.03, 0.006), (0.05, 0.0015), (0.072, 0.004)]
        v = np.array([(q * 0.0072 * (1 - 0.15 * k), s * y, z + 0.001) for k, (y, z) in enumerate(path) for q in (-1, 1)])
        p.add(v, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2)[::s] for k in range(3)], "plastic", hide, smooth=True)


NAMES = ("ANNA", "MARK", "SUSAN", "JOAN", "RAY")
"""The four on the stairs, and those who married in; David's is the one left open."""


def vanity(a: Asset) -> None:
    """Two pedestals, a lower middle, a round glass that tilts; the stool pushed back. At the left what belongs there; at the right she has cleared a place and is at the sixth envelope of eight."""
    p, w, d, h, low = a.near, 1.04, 0.42, 0.73, 0.6
    a.solid_box(-w / 2, -d, w / 2, 0)
    ped = 0.3
    for s in (-1, 1):
        x0, x1 = sorted((s * w / 2, s * (w / 2 - ped)))
        p.box((x0 + 0.004, -d + 0.012, 0.055), (x1 - 0.004, 0, h - 0.07), "walnut", WOOD, skip="kbt")
        p.box((x0 + 0.02, -d + 0.03, 0), (x1 - 0.02, 0, 0.056), "walnut", dim(WOOD, 0.35), skip="kbt")
        swept(p, fallen(ped, d, h, 0.055, 0.02), x0, x1, "walnut", WOOD)
        for k in range(3):
            z = 0.075 + 0.194 * k
            drawer(p, x0 + 0.014, z, x1 - 0.014, z + 0.185, -d + 0.012, 0.045 if (s, k) == (1, 2) else 0)
    c = w / 2 - ped
    swept(p, fallen(2 * c, d - 0.05, low, 0.03, 0.02), -c, c, "walnut", WOOD, ends=False)
    drawer(p, -c + 0.008, low - 0.13, c - 0.008, low - 0.052, -d + 0.062, tint=dim(WOOD, 1.1))
    p.box((-c, -0.02, 0.1), (c, 0, low - 0.05), "walnut", dim(WOOD, 0.7), skip="kblrt")
    # The glass, on two posts
    r, cz = 0.36, low + 0.47
    for s in (-1, 1):
        p.tube([(s * (r + 0.03), -0.04, h - 0.004), (s * (r + 0.032), -0.04, cz - 0.1), (s * (r + 0.026), -0.04, cz + 0.03)], [0.016, 0.013, 0.01], "walnut", 6, WOOD)
        knob(p, s * (r + 0.028), -0.048, cz, 0.012)
    p.box((-c, -0.055, low), (c, -0.022, low + 0.05), "walnut", WOOD, skip="b")
    with at(p, (0, -0.045, cz), pitch=5):
        t = np.arange(32) / 32 * 2 * math.pi
        o = np.c_[np.cos(t), np.sin(t)]
        plaque(p, o * r, 0.018, 0.007, "walnut", WOOD, back=True)
        ring = lambda k, y: np.c_[o[:, 0] * k, np.full(32, y), o[:, 1] * k]
        p.add(np.vstack([ring(r - 0.009, -0.0182), ring(r - 0.026, -0.0205)]), [(i, (i + 1) % 32, 32 + (i + 1) % 32, 32 + i) for i in range(32)], "chrome", (0.62, 0.63, 0.62, 0))  # its edge ground on the slant
        p.poly(ring(r - 0.026, -0.0205), "chrome", (0.5, 0.51, 0.5, 0))
        for q, k in ((4.5, 0.02), (4.9, 0.012), (3.9, 0.009)):
            p.poly([(0.32 * math.cos(q) + x, -0.0209, 0.32 * math.sin(q) + z) for x, z in blob(0, 0, k * 0.7, round(q * 7), 8)], "chrome", (0.16, 0.13, 0.09, 0))
    # Left: a runner, the tray, what she does her hair with
    with at(p, (-w / 2 + ped / 2, 0, h)):
        lace_on(p, -ped / 2 + 0.03, -d + 0.055, ped / 2 - 0.02, -0.065, 0, front=0.075)
        with at(p, (0.005, -0.15, 0.003)):
            tray(p)
        with at(p, (-0.04, -0.31, 0.003), 62):
            brush(p)
        with at(p, (0.085, -0.31, 0.003), 80):  # a comb with a tooth gone
            p.box((-0.07, 0.006, 0), (0.07, 0.016, 0.004), "plastic", srgb("#6a3a1c", "plastic"), skip="b")
            for k in range(13):
                if k != 9:
                    level(p, -0.066 + 0.0105 * k, -0.012, -0.061 + 0.0105 * k, 0.006, 0.003, "plastic", srgb("#6a3a1c", "plastic"))
    # Right: a small lamp, him in a silver frame
    with at(p, (w / 2 - 0.08, -0.165, h)):
        doily(p, 0.08)
        lamp(a, [(0.05, 0), (0.05, 0.008), (0.018, 0.02), (0.012, 0.06), (0.026, 0.09), (0.024, 0.12), (0.01, 0.15), (0.008, 0.17)], "glaze", srgb("#e2dccb", "glaze"), 0.17, 0.09, 0.05, 0.13, 0.17, 10)
    with at(p, (w / 2 - 0.225, -0.125, h), 20):
        framed(p, "snaps", "soldier", 0.11, 0.145, "chrome", SILVER, 0.012, stand=True)
    # The middle, a hand lower: finished ones in a row, each half over the last; the next one open, a new note half in it; the pen where she let go of it
    with at(p, (0, 0, low)):
        white, green = (0.98, 0.94, 0.84, 0), srgb("#8fa386", "paper")
        for k, name in enumerate(NAMES):
            with at(p, (-0.145 + 0.026 * k, -0.105 - 0.031 * k, 0.001 + 0.0016 * k), (4, -3, 2, 6, -2, 3)[k]):
                p.box((-0.0825, -0.046, 0), (0.0825, 0.046, 0.0014), "paper", dim(white, 0.98 - 0.02 * (k % 2)), skip="b")
                with flatly(p, 0, 0, 0.0016):
                    write(p, name, -0.07, 0.021, 0.0125, ink("#26356e"), pen=0.1, wob=0.06, rng=np.random.default_rng(k))
        with at(p, (0.13, -0.285, 0.002), -9):  # the seventh
            p.box((-0.0825, -0.046, 0), (0.0825, 0.046, 0.0012), "paper", white, skip="b")
            p.poly([(-0.0825, 0.046, 0.0014), (0.0825, 0.046, 0.0014), (0.02, 0.086, 0.007), (-0.02, 0.086, 0.007)], "paper", dim(white, 0.9))
            p.poly([(-0.075, 0.02, 0.0024), (0.078, 0.026, 0.0024), (0.076, 0.066, 0.009), (-0.077, 0.06, 0.009)], "paper", green)
            p.poly([(-0.02, 0.031, 0.0046), (0.02, 0.032, 0.0046), (0.019, 0.055, 0.0083), (-0.021, 0.054, 0.0083)], "paper", dim(green, 0.72))
            pencil(p, 0.018, -0.02, 28, "#1c2030", 0.135, 0.006)
        for k in range(2):  # two to go, and the notes from the bank under their paper band
            with at(p, (0.125, -0.115, 0.001 + 0.0014 * k), 2 + 4 * k):
                p.box((-0.0825, -0.046, 0), (0.0825, 0.046, 0.0012), "paper", white, skip="b")
        with at(p, (0.122, -0.122, 0.004), 9):
            p.box((-0.078, -0.033, 0), (0.078, 0.033, 0.0025), "paper", green, skip="b")
            level(p, -0.012, -0.0335, 0.012, 0.0335, 0.0029, "paper", ink("#b08a4a"))


def tray(p: Mesh) -> None:
    """An oval looking glass in a brass rail; scent he gave her, a bottle for each good year."""
    t = np.arange(20) / 20 * 2 * math.pi
    o = np.c_[0.115 * np.cos(t), 0.082 * np.sin(t)]
    p.poly(np.c_[o, np.full(20, 0.004)], "chrome", (0.5, 0.5, 0.48, 0))
    p.tube(np.vstack([np.c_[o * 1.02, np.full(20, 0.009)], [(0.1173, 0, 0.009)]]), 0.0042, "chrome", 4, BRASS, caps=False)
    amber, clear = (1, 0.55, 0.2, 0), (0.62, 0.62, 0.58, 0)
    with at(p, (0, 0, 0.004)):
        with at(p, (-0.06, 0.016, 0), 20):  # square shoulders, a glass stopper
            p.bevel_box((-0.021, -0.013, 0), (0.021, 0.013, 0.055), 0.005, "ice", srgb("#a8803a", "ice"))
            p.lathe([(0.007, 0.053), (0.007, 0.062), (0.013, 0.066), (0.013, 0.076), (0.0004, 0.08)], "ice", 7, tint=clear)
        with at(p, (0.0, 0.032, 0)):
            p.lathe([(0.016, 0), (0.026, 0.02), (0.022, 0.042), (0.008, 0.052), (0.008, 0.062), (0.011, 0.066), (0.003, 0.088), (0.0004, 0.09)], "glass_dark", 9, tint=amber)
        with at(p, (0.058, 0.012, 0)):  # the atomizer, its bulb gone soft
            p.lathe([(0.02, 0), (0.024, 0.012), (0.02, 0.04), (0.009, 0.05)], "ice", 9, tint=srgb("#b87a80", "ice"))
            p.lathe([(0.0095, 0.05), (0.0095, 0.062), (0.0004, 0.066)], "chrome", 7, tint=BRASS)
            p.tube([(0, 0, 0.058), (-0.012, -0.02, 0.056), (-0.022, -0.036, 0.03), (-0.024, -0.042, 0.016)], [0.003, 0.0035, 0.005, 0.0135], "cloth_plain", 6, srgb("#8a3a48", "cloth_plain"))
        with at(p, (-0.018, -0.035, 0)):  # powder
            p.lathe([(0.028, 0), (0.03, 0.022), (0.031, 0.023), (0.031, 0.031), (0.02, 0.038), (0.0004, 0.039)], "glaze", 12, tint=srgb("#d3b2ac", "glaze"))
        with at(p, (0.03, -0.045, 0), 12):  # a lipstick
            p.tube([(0, 0, 0), (0, 0, 0.026), (0, 0, 0.05)], [0.008, 0.008, 0.0078], "chrome", 7, BRASS)


def brush(p: Mesh) -> None:
    """Silver, given with the mirror in 1936; grey hairs in it."""
    p.lathe([(0.026, 0.0), (0.03, 0.007), (0.026, 0.015), (0.0004, 0.019)], "chrome", 12, tint=SILVER)
    p.lathe([(0.024, -0.011), (0.0255, 0.003)], "plastic", 10, (0, 0, 0.012), (0.5, 0.42, 0.3, 0))
    p.tube([(0, -0.026, 0.008), (0, -0.05, 0.007), (0, -0.1, 0.007), (0, -0.13, 0.007)], [0.011, 0.007, 0.0095, 0.005], "chrome", 6, SILVER)


def stool(a: Asset) -> None:
    """Low, skirted in the chintz of a curtain that is no more; pushed back when she rose."""
    p = a.near
    n, r = 66, 0.185  # eleven folds, six points to each
    a.solid_circle((0, 0), 0.17, 0.47)
    t = np.arange(n + 1) / n * 2 * math.pi
    wave = np.sin(t * 11 + 0.5 * np.sin(t * 3))
    rows = [np.c_[(r + 0.012 * (1 - k)) * (1 + 0.05 * wave * k_) * np.cos(t), (r + 0.012 * (1 - k)) * (1 + 0.05 * wave * k_) * np.sin(t), np.full(n + 1, z) + 0.004 * np.sin(t * 4) * (1 - k)] for k, z, k_ in ((0, 0.02, 1.0), (0.5, 0.2, 0.7), (1, 0.39, 0.2))]
    chintz = (0.52, 0.33, 0.32, 0)
    tone = 0.91 + 0.21 * wave
    p.add(np.vstack(rows), [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(2) for i in range(n)], "wallpaper_small", np.c_[np.clip(np.outer(np.tile(tone, 3), chintz[:3]), 0, 1), np.zeros(3 * (n + 1))],
          np.c_[np.tile(t * r * 1.3, 3), np.repeat((0.0, 0.18, 0.37), n + 1)], smooth=True)
    p.lathe([(r * 1.0, 0.385), (r * 1.03, 0.41), (r * 0.98, 0.44), (r * 0.7, 0.456), (0.0004, 0.45)], "wallpaper_small", 24, tint=chintz)
    p.tube([(r * 1.02 * math.cos(q), r * 1.02 * math.sin(q), 0.392) for q in np.linspace(0, 2 * math.pi, 25)], 0.005, "cloth_plain", 4, srgb("#7a3f40", "cloth_plain"), caps=False)


def chest(a: Asset) -> None:
    """Five drawers, the left top one is still his. On it a clock that is wound every night, her hat in its box."""
    p, w, d, h = a.near, 0.82, 0.42, 1.14
    a.solid_box(-w / 2, -d, w / 2, 0)
    p.box((-w / 2, -d + 0.012, 0.06), (w / 2, 0, h - 0.07), "walnut", WOOD, skip="kbt")
    p.box((-w / 2 + 0.03, -d + 0.035, 0), (w / 2 - 0.03, 0, 0.061), "walnut", dim(WOOD, 0.35), skip="kbt")
    swept(p, fallen(w, d, h, 0.055, 0.02), -w / 2, w / 2, "walnut", WOOD)
    for x0, x1 in ((-w / 2 + 0.015, -0.004), (0.004, w / 2 - 0.015)):
        drawer(p, x0, 0.86, x1, 1.058, -d + 0.012)
    for k in range(4):
        drawer(p, -w / 2 + 0.015, 0.08 + 0.194 * k, w / 2 - 0.015, 0.266 + 0.194 * k, -d + 0.012, pulls=2)
    with at(p, (0, 0, h)):
        lace_on(p, -0.37, -0.31, 0.37, -0.09, 0)
        with at(p, (-0.2, -0.17, 0.002), 6):
            clock(p)
            a.sound("clock", (0, 0, 0.12))
        with at(p, (0.215, -0.2, 0.002), -8):  # a round box from a shop that closed, its lid not quite on
            r = 0.15
            p.lathe([(r * 0.97, 0), (r * 0.97, 0.15)], "wallpaper_small", 30, tint=(0.42, 0.45, 0.52, 0))
            with at(p, (0.004, 0, 0.115), roll=2):
                p.lathe([(r, 0), (r * 1.01, 0.045), (r * 0.985, 0.05), (0.0004, 0.052)], "paper", 30, tint=ink("#b9a9b8"))
            p.tube([(0.151 * math.cos(q), 0.151 * math.sin(q), 0.112) for q in np.linspace(0, 2 * math.pi, 31)], 0.003, "cloth_plain", 3, srgb("#6a4a68", "cloth_plain"), caps=False)
        with at(p, (0.0, -0.13, 0.002), -4):
            framed(p, "snaps", "fair", 0.15, 0.2, "metal", GILT, 0.015, 0.008, stand=True)
        with at(p, (-0.04, -0.28, 0.003), 20):  # pearls out of their dish already
            p.lathe([(0.02, 0), (0.045, 0.012), (0.043, 0.014), (0.0004, 0.004)], "glaze", 10, tint=srgb("#9fb0a4", "glaze"))
            t = np.linspace(0, 1, 34)
            c = np.c_[0.03 * np.cos(t * 9) * (1 + 1.6 * t**3) + 0.03 * t**3, 0.022 * np.sin(t * 9) - 0.04 * t**3, 0.012 + 0.012 * np.sin(t * 3.1) * (t < 0.8) - 0.009 * np.clip(t - 0.7, 0, 0.3) * 3]
            p.tube(c, np.where(np.arange(34) % 2, 0.0044, 0.0018), "glaze", 4, (0.85, 0.8, 0.7, 0), caps=False)


def clock(p: Mesh) -> None:
    """A tambour: a round dial in a wooden wave. Ten to twelve."""
    u = np.linspace(-1, 1, 13)
    top = [(0.17 * q, max(0.108 + 0.083 * math.sqrt(max(0.0, 1 - (q / 0.49) ** 2)) - 0.025 * (abs(q) > 0.45), 0.03 + 0.075 * (1 - abs(q)) ** 1.6) if abs(q) < 0.5 else 0.03 + 0.09 * (1 - abs(q)) ** 1.35) for q in u]
    plaque(p, [(-0.17, 0.012), (0.17, 0.012), *top[::-1]], 0.075, 0.008, "walnut", dim(WOOD, 0.85), back=True)
    p.bevel_box((-0.182, -0.085, 0), (0.182, 0.006, 0.016), 0.005, "walnut", dim(WOOD, 0.75))
    with at(p, (0, -0.075, 0.108), pitch=90):
        p.lathe([(0.066, 0), (0.066, 0.006), (0.058, 0.008), (0.056, 0.004)], "chrome", 18, tint=BRASS)
        disc(p, (0, 0, 0.0042), 0.0565, "paper", (0.98, 0.93, 0.8, 0), 18)
    with at(p, (0, -0.0796, 0.108)):
        for k in range(12):
            with at(p, roll=30 * k):
                quad(p, -0.0016, 0.041, 0.0016, 0.051 if k % 3 else 0.053, "paper", ink("#201a14"), -0.0002)
        for q, long, wide in ((-5, 0.03, 0.0026), (-60, 0.046, 0.0018)):
            with at(p, roll=q):
                p.poly([(-wide, -0.0006, -0.006), (wide, -0.0006, -0.006), (0.0004, -0.0006, long), (-0.0004, -0.0006, long)], "paper", ink("#141010"))


def window(p: Mesh) -> None:
    """Crochet before the panes; faded rose at the sides, on rings, drawn back with a cord each. As one sees them from the room."""
    with on(p, "S", -3.45, Y0):
        rose = srgb("#b9968c", "curtain")
        high, y = 2.19, -0.085
        pole(p, -0.68, 0.68, high, y)
        for g, seed in ((-1, 4), (1, 9)):
            x0, x1 = sorted((g * 0.24, g * 0.645))
            x = panel(p, x0, x1, 0.64, high - 0.03, rose, y=y, full=2.0, folds=7, seed=seed, tied=1.16, tie_to=g * 0.575, sill=0.70, rings=0.008, cells=(17, 9))
            # The cord goes round it to a hook in the wall, its tassel hangs in front
            j = int(np.argmin(np.abs(x[:, x.shape[1] // 2, 2] - 1.16)))
            lo, hi, fore, rear = x[j, :, 0].min() - 0.008, x[j, :, 0].max() + 0.008, x[j, :, 1].min() - 0.01, x[j, :, 1].max() + 0.012
            z, gold = float(x[j, :, 2].mean()), srgb("#a88a58", "cloth_plain")
            out, near = (lo, hi) if g < 0 else (hi, lo)
            hook = (out + g * 0.02, 0.0, z + 0.05)
            p.tube(bend([hook, (out, (rear + fore) / 2, z + 0.02), ((lo + hi) / 2, fore, z - 0.004), (near, (rear + fore) / 2, z - 0.002), ((lo + hi) / 2, min(rear, -0.004), z + 0.012), hook], 4), 0.0052, "cloth_plain", 6, gold, caps=False)
            with at(p, ((lo + hi) / 2 + g * 0.012, fore - 0.003, z - 0.012)):
                p.lathe([(0.013, -0.1), (0.0115, -0.05), (0.0085, -0.028), (0.0105, -0.018), (0.0085, -0.006), (0.0004, 0.0)], "cloth_plain", 9, tint=gold)
            with at(p, hook, pitch=90):
                p.lathe([(0.004, 0), (0.004, 0.012), (0.0095, 0.016), (0.0004, 0.022)], "chrome", 8, tint=BRASS)
        t = np.linspace(0, 1, 46)  # the lace: one width, hardly gathered, on a thin rod of its own, stopping at the sill
        a = 2 * math.pi * 6.5 * t + 0.8 * np.sin(t * 9)
        rows = [np.c_[-0.44 + 0.88 * t, -0.036 - 0.011 * np.sin(a) * k, np.full(46, z) + 0.004 * np.sin(a) * (k > 1.2)] for z, k in ((0.725, 1.35), (1.4, 1.0), (2.088, 0.45))]
        p.add(np.vstack(rows), [(j * 46 + i, j * 46 + i + 1, (j + 1) * 46 + i + 1, (j + 1) * 46 + i) for j in range(2) for i in range(45)], "lace", dim(LACE, 1.0), np.c_[np.tile(t * 1.05, 3), np.repeat((0, 0.675, 1.375), 46)], smooth=True)
        p.tube([(-0.452, -0.03, 2.095), (0.452, -0.03, 2.095)], 0.0035, "chrome", 5, BRASS, caps=False)


def pump(p: Mesh, tint: Tint, left: bool, long: float = 0.235, heel: float = 0.042) -> None:
    """A court shoe, its toe to -y: open to the instep, lined in tan, on a stacked heel."""
    s = -1 if left else 1
    st = ((-0.5, 0.0012, 0.012), (-0.46, 0.024, 0.026), (-0.37, 0.036, 0.034), (-0.25, 0.041, 0.04), (-0.08, 0.037, 0.04), (0.14, 0.03, 0.046), (0.34, 0.031, 0.054), (0.46, 0.024, 0.058), (0.5, 0.001, 0.058))
    up = lambda y: 0.004 + heel * float(np.interp(y, [-0.2, -0.05, 0.12, 0.3], [0, 0.18, 0.72, 1]))
    bend = lambda y: s * 0.01 * math.sin(max(0.0, -y) * 5)
    rows = [[(bend(y) + q * w * k, y * long, up(y) + h * z) for q, k, z in ((1, 0.94, 0), (1, 1.03, 0.45), (1, 0.93, 1), (-1, 0.93, 1), (-1, 1.03, 0.45), (-1, 0.94, 0))] for y, w, h in st]
    f = [(6 * j + a, 6 * j + 6 + a, 6 * j + 7 + a, 6 * j + 1 + a) for j in range(len(st) - 1) for a in range(5) if a != 2 or j < 3]
    p.add(np.array(rows).reshape(-1, 3), f, "plastic", tint, smooth=True)
    f = [(6 * j + a, 6 * j + 1 + a, 6 * j + 7 + a, 6 * j + 6 + a) for j in range(2, len(st) - 1) for a in (0, 1, 3, 4)]  # its lining, a hair inside
    m = np.array(rows).reshape(-1, 3)
    mid = np.repeat(np.array([bend(y) for y, _, _ in st]), 6)
    tan = srgb("#a88862", "cloth_plain")
    p.add(np.c_[mid + (m[:, 0] - mid) * 0.95, m[:, 1] * 0.985, m[:, 2]], f, "cloth_plain", dim(tan, 0.8), smooth=True)
    in_ = [(bend(y) + q * w * 0.9, y * long * 0.985, up(y) + 0.003) for q in (1, -1) for y, w, _ in st[2:]]
    n = len(st) - 2
    p.add(np.array(in_), [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "cloth_plain", tan, smooth=True)
    ring = lambda k, y0, y1, z: [(-0.021 * k, y0, z), (0.021 * k, y0, z), (0.021 * k, y1, z), (-0.021 * k, y1, z)]
    p.add(np.array(ring(0.72, long * 0.33, long * 0.47, 0) + ring(1.15, long * 0.26, long * 0.49, heel + 0.006)), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "plastic", dim(tint, 0.8))


def rug(p: Mesh, rx: float, ry: float, dyes: Sequence[str], n: int = 44) -> None:
    """Braided from strips of worn-out coats, in rounds, each a little proud of the floor."""
    t = np.arange(n) / n * 2 * math.pi
    k = len(dyes)
    ring = lambda s, z: np.c_[(rx - s) * np.cos(t), (ry - s) * np.sin(t), np.full(n, z) + 0.0012 * np.sin(t * 3)]
    wide = min(rx, ry) / (k + 0.4)
    p.add(np.vstack([ring(0, 0.001), ring(0.006, 0.009)]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "wool", dim(srgb(dyes[0], "wool"), 0.8), smooth=True)
    for j, hue in enumerate(dyes):
        a, b = ring(0.006 + wide * j, 0.009), ring(0.006 + wide * (j + 1), 0.009)
        p.add(np.vstack([a, b]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], "wool", srgb(hue, "wool"), smooth=False)
        for i in range(n):  # three strands: light, dark, light
            p.tints[i - n] = np.clip(p.tints[i - n] * (1.1 if (i + j) % 2 else 0.84), 0, 1)
    p.poly(ring(0.006 + wide * k, 0.0092), "wool", srgb(dyes[0], "wool"))


def bedroom(a: Asset) -> None:
    p, first = a.near, len(a.near.faces)
    with on(p, "N", BED, 3.77 - 0.022):
        lies = bed(p)
        dress(p, lies)
        a.solid_box(-WIDE / 2 - 0.25, -LONG - 0.09, WIDE / 2 + 0.03, 0.02, TOP)
    with on(p, "N", -3.68 + WIDE / 2 + 0.12, 3.77 - 0.14):
        hers(a)
    with on(p, "N", X0 + 0.024 + 0.103, 3.77 - 0.022):
        his(p)
    with on(p, "W", X0 + 0.02, 1.06):
        vanity(a)
    with at(p, (-3.87, 1.03, 0), 8):
        stool(a)
    with on(p, "E", -2.30 - 0.02, 0.86):
        chest(a)
    window(p)
    with at(p, (-2.74, 2.32, 0), 90):
        rug(p, 0.52, 0.3, ("#6a3f44", "#8f8478", "#4c5668", "#a08a68", "#7a4a4c"))
    for x, y, yaw, left in ((-2.92, 1.5, 172, False), (-3.02, 1.51, 176, True)):  # her good shoes, side by side, their toes to the room
        with at(p, (x, y, 0), yaw):
            pump(p, srgb("#38405c", "plastic"), left)
    # On the walls: over the bed, over the chest, by the window
    for side, x, y, z, lean, sheet, name, w, h, frame, tint, border, mount in (("N", BED, 3.77, 1.62, 0.5, "prints", "angel", 0.33, 0.45, "metal", GILT, 0.035, 0), ("E", -2.30, 0.86, 1.72, -0.7, "prints", "botanical", 0.3, 0.42, "walnut", WOOD, 0.02, 0.035),
                                                                             ("W", X0, 2.3, 1.55, 0.6, "snaps", "lake", 0.31, 0.25, "walnut", dim(WOOD, 0.8), 0.028, 0.02), ("E", -2.30, 1.75, 1.6, 0.4, "snaps", "hay", 0.32, 0.25, "walnut", WOOD, 0.02, 0.02)):
        with on(p, side, x, y, z, roll=lean):
            framed(p, sheet, name, w, h, frame, tint, border, mount)
    woven(p, first)

